.PHONY: demo test lint typecheck check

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
