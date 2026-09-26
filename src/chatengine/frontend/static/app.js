const TOKEN_KEY = 'stratiq:chatengine-token';
const HISTORY_LIMIT = 30;
const HISTORY_FALLBACK_LIMIT = 10;
const TITLE_LENGTH = 46;
const COMPOSER_MAX_HEIGHT = 160;
const TOAST_MS = 3200;
const CODE_LINE = /^(?:def\s|class\s|print\(|help\(|[A-Za-z_]\w*\([^)]*\)|[$>]\s)/;

const $ = (selector) => document.querySelector(selector);
const health = $('#health');
const messages = $('#messages');
const snapshot = $('#snapshot');
const historyList = $('#history-list');
const titleNode = $('#conversation-title');

// The portal hands over its token in the URL fragment; keep it for this tab only.
const hashToken = new URLSearchParams(location.hash.replace(/^#/, '')).get('authToken');
if (hashToken) {
  sessionStorage.setItem(TOKEN_KEY, hashToken);
  history.replaceState(null, '', location.pathname + location.search);
}

function basePath() {
  const path = location.pathname;
  return path.endsWith('/') ? path : path.substring(0, path.lastIndexOf('/') + 1);
}

async function call(path, options = {}) {
  const token = sessionStorage.getItem(TOKEN_KEY);
  const headers = { ...(options.headers || {}), ...(token ? { Authorization: `Bearer ${token}` } : {}) };
  const response = await fetch(`${basePath()}api/${path}`, { ...options, headers });
  const type = response.headers.get('content-type') || '';
  const body = type.includes('json') ? await response.json() : await response.text();
  if (!response.ok) throw new Error(body.detail || body || `HTTP ${response.status}`);
  return body;
}

function escapeHtml(value) {
  const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(value).replace(/[&<>"']/g, (char) => entities[char]);
}

function decodeJwtPayload(token) {
  const part = token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/');
  const bytes = atob(part).split('').map((char) => `%${char.charCodeAt(0).toString(16).padStart(2, '0')}`);
  return JSON.parse(decodeURIComponent(bytes.join('')));
}

function userScope() {
  try {
    const payload = decodeJwtPayload(sessionStorage.getItem(TOKEN_KEY) || '');
    const user = payload.sub || payload.username || payload.email || 'portal-user';
    return String(user).replace(/[^A-Za-z0-9_.@-]/g, '_');
  } catch {
    return 'portal-session';
  }
}

const HISTORY_KEY = `stratiq:chatengine:history:v2:${userScope()}`;
const ACTIVE_KEY = `${HISTORY_KEY}:active`;

function loadHistory() {
  try {
    const value = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
    return Array.isArray(value) ? value.slice(0, HISTORY_LIMIT) : [];
  } catch {
    return [];
  }
}

function initialActiveId() {
  const stored = localStorage.getItem(ACTIVE_KEY);
  if (stored === null) return conversations[0]?.id || null;
  return conversations.some((item) => item.id === stored) ? stored : null;
}

let conversations = loadHistory();
let activeId = initialActiveId();
let working = false;

function writeHistory(items) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items));
    return true;
  } catch {
    return false;
  }
}

function saveHistory() {
  conversations.sort((a, b) => b.updatedAt - a.updatedAt);
  conversations = conversations.slice(0, HISTORY_LIMIT);
  if (!writeHistory(conversations)) {
    // Storage is full: keep the most recent chats rather than losing everything.
    conversations = conversations.slice(0, HISTORY_FALLBACK_LIMIT);
    writeHistory(conversations);
  }
  renderHistory();
}

function setActive(id) {
  activeId = id;
  localStorage.setItem(ACTIVE_KEY, id || '');
}

function activeConversation() {
  return conversations.find((item) => item.id === activeId) || null;
}

function makeId() {
  return globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function titleFrom(question) {
  const clean = question.replace(/\s+/g, ' ').trim();
  return clean.length > TITLE_LENGTH ? `${clean.slice(0, TITLE_LENGTH).trim()}…` : clean;
}

function newConversation(question) {
  const now = Date.now();
  const item = {
    id: makeId(),
    title: titleFrom(question),
    createdAt: now,
    updatedAt: now,
    snapshotId: snapshot.value || '',
    items: [],
  };
  conversations.unshift(item);
  setActive(item.id);
  saveHistory();
  return item;
}

function renderHistory() {
  if (!conversations.length) {
    historyList.innerHTML =
      '<div class="history-empty">Your conversations will appear here after you ask a question.</div>';
    return;
  }
  historyList.innerHTML = conversations
    .map((item) => {
      const title = escapeHtml(item.title);
      return `<div class="history-item ${item.id === activeId ? 'active' : ''}" data-id="${escapeHtml(item.id)}">
        <button type="button" class="history-open" title="${title}">${title}</button>
        <button type="button" class="history-delete" aria-label="Delete ${title}" title="Delete chat">×</button>
      </div>`;
    })
    .join('');
  historyList.querySelectorAll('.history-open').forEach((button) => {
    button.onclick = () => openConversation(button.parentElement.dataset.id);
  });
  historyList.querySelectorAll('.history-delete').forEach((button) => {
    button.onclick = (event) => {
      event.stopPropagation();
      deleteConversation(button.parentElement.dataset.id);
    };
  });
}

function openConversation(id) {
  setActive(id);
  const item = activeConversation();
  if (item?.snapshotId) snapshot.value = item.snapshotId;
  renderHistory();
  renderConversation();
  closeSidebar();
}

function deleteConversation(id) {
  conversations = conversations.filter((item) => item.id !== id);
  if (activeId === id) setActive(conversations[0]?.id || null);
  saveHistory();
  renderConversation();
}

function startNewChat() {
  setActive(null);
  renderHistory();
  renderConversation();
  clearQuestion();
  closeSidebar();
}

function renderAnswer(blocks, fallback = '') {
  const values = Array.isArray(blocks) && blocks.length
    ? blocks
    : String(fallback).split(/\n+/).filter(Boolean).map((text) => ({ format: 'paragraph', text }));
  let html = '';
  let bullets = [];
  const flushBullets = () => {
    if (!bullets.length) return;
    html += `<ul class="answer-bullets">${bullets.map((value) => `<li>${escapeHtml(value)}</li>`).join('')}</ul>`;
    bullets = [];
  };
  for (const block of values) {
    const format = block.format || 'paragraph';
    const text = String(block.text || '');
    if (format === 'bullet') {
      bullets.push(text);
      continue;
    }
    flushBullets();
    // Only render as code when the text really looks like code; models sometimes
    // label prose as "code".
    const isCode = format === 'code' && CODE_LINE.test(text.trim());
    html += isCode ? `<pre class="answer-code"><code>${escapeHtml(text)}</code></pre>` : `<p>${escapeHtml(text)}</p>`;
  }
  flushBullets();
  return html;
}

function sourceHtml(source) {
  return `<div class="source">
    <a href="${escapeHtml(source.url)}" target="_blank" rel="noopener">${escapeHtml(source.title)}</a>
    · v${escapeHtml(source.version)} · ${escapeHtml(source.passage_id)}
    <em>“${escapeHtml(source.evidence_quote)}”</em>
  </div>`;
}

function assistantHtml(response) {
  if (typeof response === 'string') return `<p>${escapeHtml(response)}</p>`;
  const sources = response.sources || [];
  const limitation = response.not_covered
    ? `<p><strong>Source limitation:</strong> ${escapeHtml(response.not_covered)}</p>`
    : '';
  const sourceList = sources.length
    ? `<details class="sources"><summary>${sources.length} verified source${sources.length === 1 ? '' : 's'}</summary>${sources.map(sourceHtml).join('')}</details>`
    : '';
  const meta = response.metadata || {};
  return `${renderAnswer(response.answer_blocks, response.answer)}${limitation}${sourceList}
    <div class="response-meta">Snapshot ${escapeHtml(meta.snapshot_id || '')} · ${escapeHtml(meta.model || '')}</div>`;
}

function messageRow(role, content, extra = '') {
  return `<article class="message-row ${role} ${extra}">
    <div class="message-inner">
      <div class="message-avatar">${role === 'user' ? 'You' : 'AI'}</div>
      <div class="message-content">${content}</div>
    </div>
  </article>`;
}

function renderConversation() {
  const conversation = activeConversation();
  titleNode.textContent = conversation?.title || 'New conversation';
  if (!conversation || !conversation.items.length) {
    messages.innerHTML = `<section class="welcome"><div>
      <div class="welcome-mark">S</div>
      <h1>How can I help?</h1>
      <p>Ask a question about your synced Confluence knowledge. ChatEngine answers from verified source content.</p>
    </div></section>`;
    return;
  }
  messages.innerHTML = conversation.items
    .map((item) => (item.role === 'user'
      ? messageRow('user', escapeHtml(item.content))
      : messageRow('assistant', assistantHtml(item.response))))
    .join('');
  if (working) {
    messages.innerHTML += messageRow('assistant', '<span class="thinking"><i></i><i></i><i></i></span>', 'pending');
  }
  requestAnimationFrame(() => {
    messages.scrollTop = messages.scrollHeight;
  });
}

// Replacing the textarea (rather than clearing it) stops browsers and extensions
// from restoring a previous question after navigation.
function clearQuestion() {
  const current = $('#question');
  if (!current) return;
  const clean = current.cloneNode(false);
  clean.value = '';
  clean.defaultValue = '';
  clean.style.height = 'auto';
  current.replaceWith(clean);
  bindComposerInput();
}

function bindComposerInput() {
  const input = $('#question');
  input.oninput = () => {
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight, COMPOSER_MAX_HEIGHT)}px`;
  };
  input.onkeydown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      $('#ask-form').requestSubmit();
    }
  };
}

function setWorking(value) {
  working = value;
  $('#send').disabled = value;
  $('#sync').disabled = value;
  const input = $('#question');
  if (input) input.disabled = value;
}

let toastTimer;
function toast(text) {
  const node = $('#toast');
  node.textContent = text;
  node.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.remove('show'), TOAST_MS);
}

function setHealth(text, state = '') {
  health.textContent = text;
  health.className = `status-pill ${state}`.trim();
}

async function load() {
  try {
    const [status, items] = await Promise.all([call('health'), call('snapshots')]);
    const configured = status.confluence_configured && status.vector_database_configured;
    $('#sync').disabled = !configured;
    if (!configured) setHealth('Configuration required', 'bad');
    else setHealth(status.latest_snapshot ? 'Knowledge ready' : 'Sync required', 'ok');

    const options = items.map((item) => {
      const label = `${escapeHtml(item.snapshot_id.slice(0, 12))} · ${item.page_count} documents · ${item.chunk_count} chunks`;
      return `<option value="${escapeHtml(item.snapshot_id)}">${label}</option>`;
    });
    snapshot.innerHTML = `<option value="">Latest snapshot</option>${options.join('')}`;
    const conversation = activeConversation();
    if (conversation?.snapshotId) snapshot.value = conversation.snapshotId;
  } catch {
    setHealth('Service unavailable', 'bad');
  }
}

async function syncNow() {
  setWorking(true);
  try {
    const result = await call('sync', { method: 'POST' });
    await load();
    snapshot.value = result.snapshot_id;
    toast(`Confluence synced · ${result.chunk_count} chunks indexed`);
  } catch (error) {
    toast(error.message || String(error));
  } finally {
    setWorking(false);
  }
}

function errorResponse(error) {
  const message = error.message || String(error);
  return {
    answer: message,
    answer_blocks: [{ format: 'paragraph', text: message }],
    not_covered: '',
    sources: [],
    metadata: {},
  };
}

async function submitQuestion(event) {
  event.preventDefault();
  const question = $('#question').value.trim();
  if (!question || working) return;

  const conversation = activeConversation() || newConversation(question);
  if (conversation.title === 'New conversation') conversation.title = titleFrom(question);
  conversation.snapshotId = snapshot.value || '';
  conversation.items.push({ role: 'user', content: question });
  conversation.updatedAt = Date.now();
  clearQuestion();
  setWorking(true);
  saveHistory();
  renderConversation();

  try {
    const response = await call('ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, snapshot_id: snapshot.value || null }),
    });
    conversation.items.push({ role: 'assistant', response });
  } catch (error) {
    conversation.items.push({ role: 'assistant', response: errorResponse(error), error: true });
  } finally {
    conversation.updatedAt = Date.now();
    saveHistory();
    setWorking(false);
    clearQuestion();
    renderConversation();
  }
}

function openSidebar() {
  $('#history-sidebar').classList.add('open');
  $('#sidebar-backdrop').classList.add('open');
}

function closeSidebar() {
  $('#history-sidebar').classList.remove('open');
  $('#sidebar-backdrop').classList.remove('open');
}

$('#sync').onclick = syncNow;
$('#ask-form').onsubmit = submitQuestion;
$('#new-chat').onclick = startNewChat;
$('#sidebar-toggle').onclick = openSidebar;
$('#sidebar-backdrop').onclick = closeSidebar;
addEventListener('pageshow', clearQuestion);

bindComposerInput();
renderHistory();
renderConversation();
clearQuestion();
load();
