.PHONY: demo test lint typecheck check docker-check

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
