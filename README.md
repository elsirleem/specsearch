# specsearch

Where does retrieval over raw device documents match or beat a structured parser, and where does
it fail? specsearch builds a RAG (retrieval-augmented generation) pipeline over manufacturers'
product carbon footprint PDFs and measures it against rule-based parsers on the same questions.
The deliverable is the measurement, not an application.

- Results, generated from saved runs: [docs/results.md](docs/results.md)
- Test plan, fixed before the test set was scored: [docs/test-plan.md](docs/test-plan.md)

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
   same chunks; it is built but has not been run yet.

The parsers read the same PDFs with label-and-value rules and answer by lookup. Both are scored
against an answer key that neither system sees.

## Findings

Test set: 2,438 questions about 374 devices from eight vendors, scored once after the
[test plan](docs/test-plan.md) was fixed. Every number below is in
[results.md](docs/results.md), which is generated from saved runs.

**Retrieval finds the evidence; reading it is the hard part.** The chosen setup (one table row
per chunk with the document title, BGE and BM25 fused, then reranked) puts the labelled evidence
inside the first 4,000 characters for 95.4% of questions [94.3%, 96.5%], against 20.1% for the
baseline of fixed windows and MiniLM. Yet retrieve-then-read with a small extractive reader
answers 61.3% correctly and 19.8% wrongly. Of the 944 questions it misses, 834 (88.3%) had the
evidence in front of the reader.

**The reader fails in recognisable ways.** Its most frequent wrong answers, with the evidence
in front of it, are labels from Lenovo's assumption tables instead of the values beside them:
"Location" 78 times, "Unit: kg" 69, "Product Lifetime" 36. Asked for a Lenovo report date, it
answered "August 2012" 23 times: the copyright date of the methodology, from a footnote. Given the correct document instead of retrieved text, it does no better on
Lenovo (8.7% against 9.0%), while on Dell it reaches 99.4%.

**A parser does better, and on these documents it needs no per-vendor rules.** Each parser is
given the correct document; retrieve-then-read has to find it.

| System | Correct | Wrong |
|---|---:|---:|
| Parser with per-vendor rules (6 vendors, 40 patterns) | 98.9% | 0.0% |
| Parser with no vendor detection (19 patterns) | 98.7% | 0.7% |
| Retrieve-then-read | 61.3% | 19.8% |

The two parsers are not significantly different (+0.2 points, p = 0.69, Holm-adjusted). The
vendor-independent one goes wrong where vendor knowledge matters: 13 of its 16 wrong answers are
Google's annual energy figure, which Google prints for 115 V and 230 V and the dataset records at
230 V.

**Where retrieval comes close.** On Dell's single-template reports retrieve-then-read is right
96.2% of the time against the parser's 100%, a gap of 3.8 points [2.5, 5.3]. It falls apart on
Lenovo (9.0%) and the other vendors (13.3%), where it is wrong more often than right.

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
- **The reader is a small local extractive model** (`deepset/roberta-base-squad2`). An LLM
  reader has not been run. Since reading, not retrieval, is the bottleneck, it is the next test.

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

The LLM reader needs the optional extra and an Anthropic API key, and it costs money (capped at
$10 across runs in `specsearch/eval/llm_reader.py`):

```bash
pip install -e ".[llm]"
cp .env.example .env    # then put your key after ANTHROPIC_API_KEY= ; git ignores .env
python -m specsearch.cli llm-answers --split dev
```

Link rot means a fresh download will not reproduce the exact corpus. The manifest records what
was fetched and its hash. Saved rankings (`results/*/predictions.jsonl`) are not committed;
scores, metrics and answers are.

## Data

`data/boavizta/` is an unmodified copy of the Boavizta environmental footprint dataset under the
Open Database License; see its NOTICE.md.
