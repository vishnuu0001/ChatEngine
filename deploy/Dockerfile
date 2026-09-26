# One image for every frontend/backend service; compose picks the process with SERVICE.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
RUN useradd --create-home --uid 10001 chatengine

COPY requirements.txt ./
RUN pip install --requirement requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

RUN mkdir -p /app/data && chown chatengine /app/data
USER chatengine

ENV SERVICE=frontend
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn --factory chatengine.${SERVICE}.app:create_app --host 0.0.0.0 --port 8000 --proxy-headers"]
