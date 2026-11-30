.PHONY: demo test lint typecheck check docker-check pg-up pg-down

demo:
	python -m specsearch.cli demo

test:
	pytest

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy

check: lint typecheck test demo

# the same check inside the Docker image
docker-check:
	docker build -t specsearch .
	docker run --rm specsearch

# a local Postgres with pgvector, for the vector-database runs (SPECSEARCH_PG_DSN)
pg-up:
	docker run -d --name specsearch-pg -e POSTGRES_PASSWORD=specsearch -p 5433:5432 pgvector/pgvector:pg17

pg-down:
	docker rm -f specsearch-pg
