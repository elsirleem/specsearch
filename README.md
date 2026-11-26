# specsearch

Where does retrieval over raw device documents match or beat a structured parser, and where does
it fail? The deliverable is the measurement, not an application.

- Results, generated from saved runs: [docs/results.md](docs/results.md)
- Test plan, fixed before the test set was scored: [docs/test-plan.md](docs/test-plan.md)
- Decisions and known limits: [docs/decisions.md](docs/decisions.md)
- Original design: [docs/design.md](docs/design.md)

## Findings

To be written by the author from docs/results.md.

## Setup

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,embeddings]"
make check
python -m specsearch.cli demo      # offline, synthetic data, not a result
```

## Reproduce

The manufacturer documents are downloadable but not redistributable, so this repository holds
their URLs (inside the Boavizta dataset) and a fetcher, not the documents.

```bash
python -m specsearch.cli fetch     --corpus boavizta   # robots.txt-aware, slow, about 600 MB
python -m specsearch.cli questions --corpus boavizta   # parse and build the question set
python -m specsearch.cli run       --split dev --chunkers fixed --retrievers minilm
python -m specsearch.cli answers   row_header+title rrf-bge+rerank --split dev
python -m specsearch.cli report
```

Link rot means a fresh download will not reproduce the exact corpus. The manifest records what
was fetched and its hash. Saved rankings (`results/*/predictions.jsonl`) are not committed;
scores, metrics and answers are.

## Data

`data/boavizta/` is an unmodified copy of the Boavizta environmental footprint dataset under the
Open Database License; see its NOTICE.md.
