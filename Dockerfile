# A reproducible environment for specsearch.
#
#   docker build -t specsearch .                 # the offline check: lint, types, tests, demo
#   docker run --rm specsearch
#
#   docker build -t specsearch-full --build-arg EXTRAS=dev,embeddings,llm .
#   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/app --env-file .env \
#       specsearch-full python -m specsearch.cli report
#
# Manufacturer documents are downloadable but not redistributable, so they are never copied into
# the image (see .dockerignore): the second form mounts the working copy, documents and caches
# included, over /app.
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

ARG EXTRAS=dev
WORKDIR /app
COPY . .
# CPU-only PyTorch when embeddings are wanted: the default wheel bundles GPU libraries
RUN if echo "$EXTRAS" | grep -q embeddings; then \
        pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; \
    fi \
    && pip install --no-cache-dir -e ".[$EXTRAS]"

# models downloaded at run time land in the (mounted) project cache, not in a home directory
ENV HF_HOME=/app/.cache/huggingface
RUN useradd --create-home specsearch && chown -R specsearch /app
USER specsearch
CMD ["make", "check"]
