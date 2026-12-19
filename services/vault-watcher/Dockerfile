# aclarai Vault Watcher Service - Monitors vault for file changes
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

# Set working directory
WORKDIR /app

# Set environment variables for Python
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    inotify-tools \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Use the same frozen workspace and verified inputs as legacy CI.
COPY release/locks/uv.txt /tmp/uv.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: --require-hashes -r /tmp/uv.txt
COPY pyproject.toml uv.lock ./
COPY release/stage.py release/revisions.json ./release/
COPY release/vendor/ ./release/vendor/
COPY shared/ ./shared/
COPY services/ ./services/
RUN python -I release/stage.py && uv sync --frozen --no-dev --no-editable --package aclarai-vault-watcher
ENV PATH="/app/.venv/bin:$PATH"

# Create a non-root user for security
RUN useradd -m -u 1000 aclarai && chown -R aclarai:aclarai /app
USER aclarai

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD python -c "import aclarai_vault_watcher; print('OK')" || exit 1

# Run the application
CMD ["python", "-m", "aclarai_vault_watcher.main"]
