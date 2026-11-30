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
   same chunks and returns the value as structured output, or `NOT_STATED`.

The parsers read the same PDFs with label-and-value rules and answer by lookup. Both are scored
against an answer key that neither system sees.

## Findings

Test set: 2,438 questions about 374 devices from eight vendors, scored once after the
[test plan](docs/test-plan.md) was fixed. Every number below is in
[results.md](docs/results.md), which is generated from saved runs.

**Retrieval finds the evidence; a small extractive reader cannot read it.** The chosen setup (one table row
per chunk with the document title, BGE and BM25 fused, then reranked) puts the labelled evidence
inside the first 4,000 characters for 95.4% of questions [94.3%, 96.5%], against 20.1% for the
baseline of fixed windows and MiniLM. Yet retrieve-then-read with a small extractive reader
answers 61.3% correctly and 19.8% wrongly. Of the 944 questions it misses, 834 (88.3%) had the
evidence in front of the reader.

**The extractive reader fails in recognisable ways.** Its most frequent wrong answers, with the evidence
in front of it, are labels from Lenovo's assumption tables instead of the values beside them:
"Location" 78 times, "Unit: kg" 69, "Product Lifetime" 36. Asked for a Lenovo report date, it
answered "August 2012" 23 times: the copyright date of the methodology, from a footnote. Given the correct document instead of retrieved text, it does no better on
Lenovo (8.7% against 9.0%), while on Dell it reaches 99.4%.

**An LLM reader closes most of that gap.** With the same chunks read by Claude Haiku 5.5
instead, retrieve-then-read answers 92.0% correctly (+30.8 points [26.9, 34.7]) and 1.4%
wrongly. Lenovo goes from 9.0% to 87.3%. Of its 35 wrong answers, 24 are a figure the
document does give, but not the one the dataset records: 13 give Google's annual energy at
115 V where the dataset has 230 V, and 11 give Lenovo's headline footprint where the dataset
has the mean from its footnote (in one, Lenovo's headline is below its own mean). With this
reader retrieval is again the larger cost: of the 194 questions it does not answer correctly,
106 lacked the evidence in the text it was shown, and given the correct document it is right
98.2% of the time (+6.1 points [4.7, 7.6]). It answers 1.4% of the 635 questions about devices outside the corpus,
against 2.7% for the extractive reader. The test answers cost $1.64 for 5,511 calls; $4.21 with
the three development runs.

**A parser still does better, and on these documents it needs no per-vendor rules.** Each
parser is given the correct document; retrieve-then-read has to find it.

| System | Correct | Wrong |
|---|---:|---:|
| Parser with per-vendor rules (6 vendors, 40 patterns) | 98.9% | 0.0% |
| Parser with no vendor detection (19 patterns) | 98.7% | 0.7% |
| Retrieve-then-read, LLM reader (Claude Haiku 5.5) | 92.0% | 1.4% |
| Retrieve-then-read, extractive reader | 61.3% | 19.8% |
| LLM reader given the correct document | 98.2% | 1.6% |

The vendor-independent parser beats retrieve-then-read with the LLM reader by 6.6 points
[5.2, 8.1]. Given the correct document as well, the LLM reader is 0.5 points behind it; that
difference was not tested. The two parsers are not significantly different (+0.2 points,
p = 0.69). The vendor-independent one goes wrong where vendor knowledge matters: 13 of its 16
wrong answers are the same Google figure the LLM reader gets wrong. All p-values are
Holm-adjusted; every comparison with the LLM reader above has p = 0.0012, the smallest that
10,000 resamples across six tests can show.

**Where retrieval comes close.** On Dell's single-template reports retrieve-then-read is right
96.2% of the time with the extractive reader (a gap of 3.8 points [2.5, 5.3] to the parser's
100%) and 97.9% with the LLM reader. With the extractive reader it falls apart on Lenovo (9.0%)
and the other vendors (13.3%), where it is wrong more often than right; the LLM reader reaches
87.3% and 70.2% there.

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

## Licence

The code is under the MIT licence ([LICENSE](LICENSE)). It depends on PyMuPDF, which is under
the AGPL-3.0: anyone who distributes this project together with PyMuPDF must meet the AGPL's
terms for that combination. The data is not under the MIT licence: the Boavizta dataset, and
the files in `data/` built from its values (the question set and the hand-check sheet), are
under the Open Database License.
