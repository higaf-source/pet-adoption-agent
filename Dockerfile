FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[gcp]" \
    && useradd --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/.pet_adoption_data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

CMD ["adk", "api_server", "--host", "0.0.0.0", "--port", "8080", "src"]
