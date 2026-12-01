# specsearch

Where does retrieval over raw device documents match or beat a structured parser, and where does
it fail? specsearch builds a RAG (retrieval-augmented generation) pipeline over manufacturers'
product carbon footprint PDFs and measures it against rule-based parsers on the same questions.
The deliverable is the measurement, not an application.

```
PDFs → parse → chunk → retrieve (BM25 + BGE, fused, reranked) → read (extractive, LLM, agent) ┐
PDFs → parse → rule-based parser → lookup ────────────────────────────────────────────────────┴→ scored against the same answer key
```

- Results, generated from saved runs: [docs/results.md](docs/results.md)
- Test plan, fixed before the test set was scored: [docs/test-plan.md](docs/test-plan.md)
- Every design decision, with its context and consequences: [docs/architecture.md](docs/architecture.md)

## Results at a glance

Test set: 2,438 questions about 374 devices from eight vendors, scored once. The parsers, and the
last row, are given the correct document; retrieve-then-read has to find it.

| System | Correct | Wrong |
|---|---:|---:|
| Parser with per-vendor rules (6 vendors, 40 patterns) | 98.9% | 0.0% |
| Parser with no vendor detection (19 patterns) | 98.7% | 0.7% |
| Retrieve-then-read, LLM reader escalating to an agent when it declines | 96.6% | 1.6% |
| Retrieve-then-read, LLM reader (Claude Haiku 5.5) | 92.0% | 1.4% |
| Retrieve-then-read, extractive reader | 61.3% | 19.8% |
| LLM reader given the correct document | 98.2% | 1.6% |

Retrieval finds the evidence for 95.4% of questions. A small extractive reader cannot read it;
an LLM reader can, and then retrieval is again the larger cost. An agent that searches again
where the LLM reader declines closes most of that gap. A parser still wins on these documents,
by 2.1 points. The [findings](#findings) explain each step.

## Quickstart

```bash
git clone https://github.com/elsirleem/specsearch && cd specsearch
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
make check      # lint, types, the test suite, and an offline demo on synthetic data
```

This needs no documents, no model downloads and no API key. To rerun the measurement itself, see
[Reproduce](#reproduce).

## How it works

The RAG system retrieves passages, then reads an answer from them:

1. **Parse.** PyMuPDF extracts each page's text, its text sorted by position, and its tables.
2. **Chunk.** Page text is cut into 800-character windows with 150 characters of overlap, and
   every table row becomes a chunk of its own, each cell prefixed by its column header:
   `Element: Product Weight | Unit: kg | Input: 1.546`. The document's title is prefixed to
   every chunk, so a row on page 2 still names the device. Four other chunking strategies were
   compared ([results](docs/results.md)).
3. **Retrieve.** Hybrid search: BM25 with a tokenizer that keeps numbers, and dense embeddings
   (`BAAI/bge-small-en-v1.5`), merged by reciprocal rank fusion and reranked by a cross-encoder
   (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
4. **Read.** An extractive question-answering model (`deepset/roberta-base-squad2`) takes the
   top-ranked chunks up to 4,000 characters and returns one answer span, or declines below a
   confidence threshold. An LLM reader (Claude Haiku 5.5, `specsearch llm-answers`) reads the
   same chunks and returns the value as structured output, or `NOT_STATED`.
5. **Escalate.** Where the LLM reader replies `NOT_STATED`, an agent (`specsearch
   agent-answers`) starts again from the same chunks with two tools, `search` (a new query of
   its own) and `read_page`, in a loop of at most 6 calls written by hand.

The parsers read the same PDFs with label-and-value rules and answer by lookup. Both are scored
against an answer key that neither system sees.

## Findings

Test set, scored once. Every number is in [results.md](docs/results.md), generated from saved
runs; intervals are 95% paired bootstrap intervals resampled by device, and p-values are
Holm-adjusted.

| Finding | Evidence |
|---|---|
| **Retrieval finds the evidence** | Within the first 4,000 characters for 95.4% of questions [94.3, 96.5], against 20.1% for the baseline (fixed windows, MiniLM) |
| **A small extractive reader cannot read it** | 61.3% right, 19.8% wrong. 834 of its 944 misses had the evidence in front of it: it copies labels ("Location" 78 times, "Unit: kg" 69) instead of the values beside them |
| **An LLM reader can** | 92.0% right, 1.4% wrong: +30.8 points [26.9, 34.7]. Lenovo goes from 9.0% to 87.3% |
| **An agent that searches again closes most of the rest** | Run only where the LLM reader declines: 96.6% right, 1.6% wrong, +4.5 points [3.4, 5.6]. Of the 159 questions the reader declined, it answered 110 correctly and 4 wrongly |
| **A parser still wins, with no per-vendor rules** | The vendor-independent parser (98.7%) is 2.1 points [1.5, 2.9] ahead of the agent; per-vendor rules add nothing (+0.2, p = 0.69) |
| **A vector database adds nothing at this scale** | pgvector's approximate (HNSW) index costs dense search 3.7 points [2.7, 4.7] and the full pipeline nothing (−0.1, p = 0.53) |

Correct answers by vendor:

| | Dell (1,450) | Lenovo (763) | Other six vendors (225) |
|---|---:|---:|---:|
| Extractive reader | 96.2% | 9.0% | 13.3% |
| LLM reader | 97.9% | 87.3% | 70.2% |
| LLM reader, then agent | 99.3% | 95.2% | 83.6% |
| Vendor-independent parser | 100% | 100% | 85.8% |

Worth knowing:

- **Most of the LLM reader's 35 wrong answers follow the dataset's conventions, not misreadings.**
  13 give Google's energy at 115 V where the dataset has 230 V, and 11 give Lenovo's headline
  footprint where it has the mean from a footnote. The vendor-independent parser makes the same
  Google error.
- **Tools on every question made the model careless.** On development questions it then skipped
  the rule to give Lenovo's mean, so the agent runs only when the reader declines
  ([test plan](docs/test-plan.md)).
- **An HNSW setting chosen on development failed on test.** Searching the index wider
  (ef_search 1000) lost 10.0 points: on these near-identical table rows, each index build
  differs more than the setting matters.
- **Cost:** $1.64 for the LLM reader's test run (5,511 calls) and $1.28 for the agent's, the
  reader's calls included; $6.54 for all LLM work.

### What these results do not show

- **The answer key favours parsers that read labels.** A value becomes a question only if it
  sits near a field label in the document text; 961 values were dropped because they do not.
- **The answer key is not an independent reading.** Its values come from the Boavizta dataset,
  which labels all but 20 of the 2,438 test values as extracted by parsing. Agreement with it
  shows that two extractions match.
- **The answer key has had a first-pass check, not an independent one.** Of 60 sampled entries,
  59 were right; in the other, the located evidence was a coincidental match in an unrelated
  chart ([results.md](docs/results.md)).
- **The later parsers were built after the first test scores were seen,** from development
  documents only, with their comparisons fixed in the test plan before scoring.
- **The LLM reader was added after the first test scores were seen,** and its prompt was tuned
  in three development runs: a rule to give the mean when an estimate is also given as a
  percentile, which both parsers already apply, and structured output so that no explanation
  sits beside the value. The changes and the reasons are in the
  [test plan](docs/test-plan.md) addendum. One model at one effort level was tried.
- **Each vector-database result is one index build.** The HNSW graph differs between builds,
  so another build would give other figures; the settings were fixed, or chosen on
  development questions, before the single test run.
- **The agent was added after the LLM reader's test scores were seen,** and changed twice on
  development questions: a sentence removed from its prompt, then the switch to escalation,
  once a small test showed that tools on every question made the model skip the mean rule. The
  [test plan](docs/test-plan.md) addendum records both, before the test run.

## Design decisions (the short why)

The full record, with context and consequences, is in [architecture.md](docs/architecture.md).

| Decision | Why |
|---|---|
| Measure RAG against a parser, not build an application | The question is when retrieval is worth it; a parser is the cheaper alternative |
| Split by device; tune on development; score test once | Questions about one device are not independent, and tuning on test would inflate every result |
| A value counts only with its field's label nearby | A matching number can be a coincidence |
| Primary metric: evidence within 4,000 characters, not within k chunks | Equal k favours long chunks; a character budget is what a reader is actually given |
| One table row per chunk, with the document title | Keeps a label beside its value, and names the device on every chunk |
| Hybrid search (BM25 and BGE, fused, reranked) | Keyword search matches model names and numbers; embeddings match paraphrase |
| Exact search in memory, not a vector database | At 11,420 chunks it is fast enough, and pgvector's approximate index lost 3.7 points on its own (measured) |
| Declining is scored (+1 right, −1 wrong, 0 declined) | A wrong figure is worse than no figure |
| Paired bootstrap resampled by device, Holm-adjusted | Questions cluster by device, and there are many planned comparisons |
| The LLM reader reads the same chunks as the extractive one | The difference between them is the reader and nothing else |
| The agent runs only where the LLM reader declines | With tools offered on every question, the model got careless on questions it could already answer |
| The agent loop is written by hand and stops at 6 calls | Small, bounded and testable with a scripted client; every call passes the spend check |
| LLM replies cached, with a hard spend cap checked before each call | Reruns and the report cost nothing, and spending cannot run away |
| `docs/results.md` is generated, never edited | No number in it is typed by hand |

## Project layout

```
specsearch/
  cli.py                every stage as a command: fetch, questions, run, answers, llm-answers, report
  ingest/               fetch.py (robots.txt-aware), parse.py (PDF to text and tables), corpus.py
  fields.py             the fields asked about: wording, units, and the labels documents use
  chunking/chunkers.py  five chunking strategies, each with or without the document title
  retrievers/           BM25, dense embeddings (in memory or in pgvector), fusion, reranking
  structured/           parser.py (per-vendor rules, SQLite), generic.py (no vendor detection)
  eval/
    questions.py        builds the question set and counts every exclusion
    harness.py          runs one retrieval configuration over a split, writes results/
    reader.py           the extractive reader
    llm_reader.py       the LLM reader: prompt, structured output, reply cache, spend cap
    agent_reader.py     the agentic reader: tools, a bounded loop, the same cache and cap
    answer_run.py       every system answers the same questions
    answers.py          grading: is an answer the same value as the key?
    bootstrap.py        paired bootstrap resampled by device
    failures.py         one cause for each question retrieve-then-read misses
    keycheck.py         the sample for checking the answer key by hand
    report.py           writes docs/results.md from results/
  demo.py               a synthetic corpus for the offline check
configs/floors.json     regression floor for the demo; CI fails below it
Dockerfile              the same environment in a container; documents are mounted, not copied
data/                   the Boavizta dataset, the question set, the fetch manifest, the hand check
results/                every saved run: configuration, scores and answers
docs/                   results.md (generated), test-plan.md, architecture.md
tests/                  the test suite
```

## Testing

```bash
make check          # ruff, mypy, the test suite, and the demo against its regression floor
make docker-check   # the same inside the Docker image
```

The suite runs offline: no documents, no model downloads, no network. The LLM readers' tests use
fake clients, so they need no key and spend nothing. The pgvector tests need a Postgres server:
they are skipped unless `SPECSEARCH_PG_DSN` is set, and CI runs them against a Postgres service. GitHub Actions runs both checks on every
push to `main` and every pull request.

## Reproduce

The manufacturer documents are downloadable but not redistributable, so this repository holds
their URLs (inside the Boavizta dataset) and a fetcher, not the documents.

```bash
pip install -e ".[embeddings]"
python -m specsearch.cli fetch     --corpus boavizta   # robots.txt-aware, slow, about 600 MB
python -m specsearch.cli questions --corpus boavizta   # parse and build the question set
python -m specsearch.cli run       --split dev --chunkers fixed --retrievers minilm
python -m specsearch.cli answers   row_header+title rrf-bge+rerank --split dev
python -m specsearch.cli report
```

The LLM readers need the optional extra and an Anthropic API key, and they cost money (capped at
$25 across all runs in `specsearch/eval/llm_reader.py`):

```bash
pip install -e ".[llm]"
cp .env.example .env    # then put your key after ANTHROPIC_API_KEY= ; git ignores .env
python -m specsearch.cli llm-answers   --split dev    # C: reads the retrieved chunks
python -m specsearch.cli agent-answers --split dev    # D: may also search and read pages
```

The same in Docker, with the working copy (documents and caches included) mounted:

```bash
docker build -t specsearch-full --build-arg EXTRAS=dev,embeddings,llm .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/app --env-file .env \
    specsearch-full python -m specsearch.cli report
```

The vector-database comparison needs the `vectordb` extra and Postgres with pgvector, which
`make pg-up` starts in Docker on port 5433 (`make pg-down` removes it):

```bash
pip install -e ".[vectordb]"
make pg-up
python -m specsearch.cli run --split dev --chunkers row_header+title \
    --retrievers pg-exact-bge,pg-bge,pg-ef1000-bge,rrf-pg-bge+rerank
```

Link rot means a fresh download will not reproduce the exact corpus. The manifest records what
was fetched and its hash. Saved rankings (`results/*/predictions.jsonl`) are not committed;
scores, metrics and answers are.

## Next steps

Not done, and what each would answer:

- **What the agent still misses.** Given the correct document the LLM reader is right 98.2% of
  the time, against 96.6% with the agent; outside Dell and Lenovo, 88.4% against 83.6%.
- **A larger model, or more reasoning effort.** Only Claude Haiku 5.5 at low effort was tried.
- **An independent check of the answer key,** by someone who did not build the grader.
- **Questions not built from labels.** The 961 values with no label nearby were dropped, which
  favours the parsers.

## Data

`data/boavizta/` is an unmodified copy of the Boavizta environmental footprint dataset under the
Open Database License; see its NOTICE.md.

## Licence

The code is under the MIT licence ([LICENSE](LICENSE)). It depends on PyMuPDF, which is under
the AGPL-3.0: anyone who distributes this project together with PyMuPDF must meet the AGPL's
terms for that combination. The data is not under the MIT licence: the Boavizta dataset, and
the files in `data/` built from its values (the question set and the hand-check sheet), are
under the Open Database License.
