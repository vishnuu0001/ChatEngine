# StratIQ ChatEngine

Deterministic question answering over one Confluence Cloud folder. Pages and their text
PDFs are crawled into immutable snapshots, passages are found with exact whole-word regular
expressions, and a local Ollama model writes an answer that is checked sentence by sentence
against the cited passages. Embeddings, query rewriting, stemming and fuzzy matching are
never used.

## Services

ChatEngine runs as five independently deployable FastAPI services sharing only
`chatengine.common`. `tests/test_architecture.py` enforces the boundary: a service may import
from `common`, never from another service.

### Frontend Services

| Service | Local port | Type | Owns | Talks to |
|---|---:|---|---|---|
| `frontend` | 8097 | Micro UI | Browser assets, UI composition, same-origin API adapter | gateway |

### Backend Services

| Service | Local port | Type | Owns | Talks to |
|---|---:|---|---|---|
| `gateway` | 8100 | Async API | Portal authentication and public API composition | all domain APIs |
| `ingestion` | 8101 | Async API | Confluence crawl, normalisation, SQLite snapshot catalogue, sync | Confluence, retrieval |
| `retrieval` | 8102 | Async API | PostgreSQL/pgvector chunk index, query words, regex ranking | PostgreSQL |
| `answer` | 8103 | Async API | Ollama generation, model lock, verification, byte cache | retrieval, Ollama |

All HTTP route handlers are asynchronous. Ingestion delegates its blocking Confluence and
SQLite workflow to a worker thread so long-running syncs do not block its event loop.

```
browser -> IIS -> frontend (Micro UI) -> gateway (Async API)
                                            |-> ingestion -> Confluence
                                            |        `----> retrieval -> PostgreSQL/pgvector
                                            |-> retrieval
                                            `-> answer -> retrieval / Ollama
```

Only the frontend micro UI is meant to be reachable from outside. Browser calls under `/api`
are forwarded to the gateway; all backend services remain private. Internal calls carry an
`X-Request-ID` (logged by every service, so one question can be followed end to end) and,
when `CHATENGINE_INTERNAL_TOKEN` is set, an `X-Internal-Token` that every internal endpoint
except `/health` and `/ready` requires.

### Sync flow

1. `POST /sync` on the gateway goes to ingestion. Concurrent requests are serialised and a
   result from the last 30 seconds is reused (`SYNC_REUSE_SECONDS`).
2. Ingestion crawls the folder tree breadth first, reusing stored bodies for unchanged page
   versions, and writes a snapshot whose id is a hash of every page id, version and text hash.
3. Ingestion sends the passages to retrieval (`PUT /snapshots/{id}/chunks`), activates the
   snapshot (`POST /snapshots/{id}/activate`) and then drops older snapshots from its catalogue.

### Question flow

1. `POST /ask` on the gateway goes to the answer service.
2. Answer asks retrieval to `POST /search`. Retrieval extracts the query words, runs the
   whole-word patterns inside PostgreSQL, and ranks the candidates in Python with a stable tuple.
3. Answer checks the Ollama model digest against `model.lock`, looks up the byte cache, and
   otherwise generates, verifies, allows one correction attempt, and renders the cited response.

## Running on Windows

```powershell
cd E:\vindivvis\SearchEngine\ChatEngine
Copy-Item .env.example .env   # then fill it in
.\install.ps1
.\start_backend.ps1
```

`start_backend.ps1` loads `.env`, starts the five services on loopback and stops all of them
when any one exits. Use `-Port 8098` to move the frontend, or `-Service retrieval` to start a
single service while working on it. The launcher only runs in standalone mode and refuses to
start unless `CHATENGINE_AUTH_REQUIRED=false`.

Behind the portal and IIS (`web.config` proxies to 8097), set `CHATENGINE_AUTH_REQUIRED=true`.
Data endpoints then validate the signed portal bearer token against the live session at
`CHATENGINE_PORTAL_SESSION_URL` and require the `CHATENGINE` application permission or the
administrator role.

## Running with Docker

```powershell
docker compose --env-file .env -f deploy/docker-compose.yml up --build
```

The compose file builds one image and runs it five times with a different `SERVICE`, plus
`pgvector/pgvector:pg16`. It needs `CHATENGINE_INTERNAL_TOKEN` and `POSTGRES_PASSWORD` in
`.env`. Ollama is expected on the host; only the frontend port is published.

## Configuration

All settings come from environment variables; nothing is read from files at import time.
`.env.example` lists every variable with its default. The ones that matter most:

| Variable | Used by | Purpose |
|---|---|---|
| `CONFLUENCE_BASE_URL`, `CONFLUENCE_EMAIL`, `CONFLUENCE_API_TOKEN`, `CONFLUENCE_ROOT_FOLDER_ID` | ingestion | Required for sync. |
| `CHATENGINE_VECTOR_DATABASE_URL` | retrieval | PostgreSQL DSN. `memory://` keeps chunks in process memory for tests and quick local runs. |
| `OLLAMA_HOST`, `OLLAMA_MODEL`, `CHATENGINE_MODEL_LOCK` | answer | Model and its locked digest. |
| `CHATENGINE_INTERNAL_TOKEN` | all | Shared secret for service-to-service calls. |
| `CHATENGINE_*_URL` | all | Service locations, including frontend-to-gateway. Launchers set these. |

Keep `.env` out of source control, command arguments and logs. `/health` reports whether
Confluence and the vector database are configured without revealing any values.

## API

Public through the frontend's same-origin `/api/*` adapter (implemented by the gateway):

| Route | Auth | Description |
|---|---|---|
| `GET /services` | – | Frontend/Backend service catalogue and service types. |
| `GET /health` | – | Combined status, including which services are reachable. |
| `GET /ready` | – | 503 unless every service is ready (database and Ollama reachable). |
| `GET /rag/manifest` | – | Pipeline description; reports `vector_similarity_used: false`. |
| `GET /snapshots` | portal | Snapshots with page and chunk counts. |
| `POST /sync` | portal | Crawl Confluence into a new snapshot. |
| `POST /ask` | portal | `{"question", "snapshot_id"?, "allow_model_change"?}` |
| `GET /explain` | portal | Query words, patterns and ranked passages for `?question=`. |

Each service also serves its own OpenAPI document at `/docs`.

Errors keep the `{"detail": "..."}` shape. Status codes: 409 when no snapshot exists yet or the
model digest differs from `model.lock`, 404 for an unknown snapshot, 422 for a rejected or
timed-out advanced regex, 503 when a dependency (a service, PostgreSQL, Ollama or the portal)
is unreachable.

## Command line

The CLI is a client for the running services and uses the same environment variables.

```powershell
.\.venv\Scripts\chatengine.exe snapshots
.\.venv\Scripts\chatengine.exe sync
.\.venv\Scripts\chatengine.exe ask "What is the Priority 1 SLA?"
.\.venv\Scripts\chatengine.exe ask "re:^SLA.*45$" --snapshot <snapshot-id>
.\.venv\Scripts\chatengine.exe explain "Priority 1 SLA"
.\.venv\Scripts\chatengine.exe show-page <page-id>
```

## Determinism

- Snapshots are immutable and named by content hash. Passage ids are `page_id:version:ordinal`.
- Query words are extracted, deduplicated and sorted with fixed rules; ranking ties break on
  title, page id and ordinal.
- Ollama runs with `stream=false`, a JSON schema, `temperature=0`, `top_k=1`, `top_p=1`,
  `seed=42`, `repeat_penalty=1.0` and `num_ctx=8192`, and answers are refused if the model
  digest differs from `model.lock`. Review a replacement model, then pass `allow_model_change`
  once to update the lock.
- Responses are serialised with sorted keys and compact separators. The cache key covers the
  normalised question, snapshot, model digest, retrieval settings, system prompt and verifier
  settings. A hit returns the stored bytes unchanged, which is why `metadata.cache` always
  reads `"miss"`.

## Confluence endpoints

Checked against Atlassian's Confluence Cloud REST documentation on 23 September 2026.

| Purpose | Endpoint | Notes |
|---|---|---|
| Root or nested folder | `GET /wiki/api/v2/folders/{id}` | |
| Folder children | `GET /wiki/api/v2/folders/{id}/direct-children?limit=250` | Follows `Link: rel="next"` or `_links.next`. |
| Page children | `GET /wiki/api/v2/pages/{id}/direct-children?limit=250` | The older `/pages/{id}/children` is deprecated. |
| Page body | `GET /wiki/api/v2/pages/{id}?body-format=storage` | `version.createdAt` is stored as last modified. |
| Attachments | `GET /wiki/api/v2/pages/{id}/attachments` | PDFs only, capped by `MAX_ATTACHMENT_BYTES`. |
| Fallback children | `GET /wiki/rest/api/search?cql=ancestor%20%3D%20{id}` | Returns all descendants; direct children are recovered from expanded ancestors. |

References: [Children v2](https://developer.atlassian.com/cloud/confluence/rest/v2/api-group-children/),
[Folder v2](https://developer.atlassian.com/cloud/confluence/rest/v2/api-group-folder/),
[Page v2](https://developer.atlassian.com/cloud/confluence/rest/v2/api-group-page/),
[Search v1](https://developer.atlassian.com/cloud/confluence/rest/v1/api-group-search/),
[CQL ancestor](https://developer.atlassian.com/cloud/confluence/advanced-searching-using-cql/).

## Assumptions and limits

- The Confluence account must be able to view every page that should be searchable.
- A single sentence longer than 1,200 characters stays whole rather than being cut mid-sentence;
  ordinary passages are capped at 1,200 characters.
- Scanned or image-only PDFs have no extractable text. OCR is deliberately not run.
- Whole-word matching finds exact wording only. Synonyms or rephrased questions can miss
  relevant pages; `explain` shows what was searched for.
- The verifier checks citations, exact quotes, numbers, identifiers and word overlap. A subtle
  misreading that passes those checks is still possible, so consult the cited source for
  critical decisions.

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m ruff format --check src tests
.\.venv\Scripts\python.exe -m mypy
```

Code style is enforced by the tools rather than by review: ruff (lint and format, 110
columns), mypy in strict mode with the pydantic plugin, and the architecture test. Tests run
without Confluence, PostgreSQL or Ollama; HTTP dependencies are replaced with
`httpx.MockTransport` and the in-memory chunk repository.

### Automatic GitHub publishing

This repository uses the versioned `.githooks/post-commit` hook. Every completed commit is
automatically pushed to the same branch on `origin`; temporary working-tree changes are not
published. `install.ps1` enables the hook for new clones. To enable it manually, run:

```powershell
git config core.hooksPath .githooks
```

For an intentionally local-only commit, set `CHATENGINE_SKIP_AUTO_PUSH=1` for that Git process.
If authentication or the network is unavailable, the commit remains local and the hook prints
the exact manual `git push` command.

```
src/chatengine/
  common/      shared models, text rules, settings base, HTTP plumbing
  frontend/    independently deployable micro UI and same-origin async API adapter
  gateway/     async public API and portal authentication
  ingestion/   Confluence client, crawler, normaliser, snapshot catalogue, sync
  retrieval/   query words, ranking, chunk repositories
  answer/      Ollama client, verifier, response cache, answer pipeline
  cli.py
tests/         mirrors src/chatengine
deploy/        Dockerfile and docker-compose.yml
```

## Upgrading from 1.x

- The `confluence_rag` package is now `chatengine`; the CLI entry point is still `chatengine`.
- The existing SQLite catalogue and PostgreSQL schema are reused as they are, so no re-sync is
  needed. Cached answers moved from the catalogue to `CHATENGINE_CACHE_PATH`; the old
  `response_cache` table is dropped on first start of the ingestion service and the new cache
  fills again on use.
- The framework version is now 2.0.0, which is part of the cache key, so all earlier cached
  answers are regenerated once.
- The CLI no longer crawls in-process; `chatengine sync` asks the ingestion service to do it.
