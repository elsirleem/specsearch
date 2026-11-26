# Test plan

Written after the development runs and before any test question was scored.

- Question set: `data/questions-boavizta.json`, sha256 prefix `a27d8fa2a65384d6`.
- Primary metric: `hit@4000c`, the share of questions whose evidence lies in the first 4,000
  characters retrieved. Fixed before any result was seen.
- Setup selected on development: `row_header+title` chunks, `rrf-bge+rerank`, judged by the
  primary metric. Rescored after two grader fixes; see docs/decisions.md.
- Test questions are scored once. Tables are built from `results/` by `specsearch report`.
- Significance: paired bootstrap resampled by device, 10,000 resamples, Holm-adjusted across the
  list below. Intervals are 95% percentile intervals.

| # | Question | A | B |
|---|---|---|---|
| 1 | Does a document title on each row chunk help? | row_header+title / bm25 | row_header / bm25 |
| 2 | Does it help plain windows? | fixed+title / bm25 | fixed / bm25 |
| 3 | Does position-sorted text beat reading order? | fixed_layout / bm25 | fixed / bm25 |
| 4 | Does keeping numbers in the tokenizer matter? | row_header+title / bm25 | row_header+title / bm25-words |
| 5 | Keyword or small embedding? | row_header+title / bm25 | row_header+title / minilm |
| 6 | Better embedding? | row_header+title / bge | row_header+title / minilm |
| 7 | One table per chunk vs windows? | table_unit+title / bm25 | fixed+title / bm25 |
| 8 | One row per chunk vs windows? | row_header+title / bm25 | fixed+title / bm25 |
| 9 | One row vs one table per chunk? | row_header+title / bm25 | table_unit+title / bm25 |
| 10 | Document layout chunks vs windows? | layout+title / bm25 | fixed+title / bm25 |
| 11 | Hybrid vs keyword? | row_header+title / rrf-bge | row_header+title / bm25 |
| 12 | Does the reranker earn its latency? | row_header+title / rrf-bge+rerank | row_header+title / rrf-bge |
| 13 | Is hybrid still needed once reranked? | row_header+title / rrf-bge+rerank | row_header+title / bm25+rerank |
| 14 | Do rows still beat windows once reranked? | row_header+title / bm25+rerank | fixed+title / bm25+rerank |
| 15 | Chosen setup vs phase 1 baseline | row_header+title / rrf-bge+rerank | fixed / minilm |

## Addendum, 26 November 2026: parsers for every vendor

Written after the first test scoring above, whose results are known, and before any test
question is scored with the systems below. It adds systems; nothing above changes.

Systems, all given the correct document, as A was:

- **A**: the parser already scored. Rules for Dell and Lenovo. Not re-run.
- **A-vendor**: A's Dell and Lenovo rules unchanged, plus rules for Google, Apple, Microsoft and
  Fairphone. Asus and Seagate have no development documents, so they get no rules.
- **A-generic**: one set of label-and-value patterns with no vendor detection. Its labels are
  written separately from the grader's (`specsearch/fields.py`) and are not imported from it.

Rules:

- New rules are written and changed only by reading development documents and development
  scores. Test documents are not opened.
- The test set is scored once, by `specsearch parsers --split test`. B and B-oracle are not
  re-run; their saved test answers are reused.
- The question set and grader are unchanged (sha256 prefix above).

Comparisons on the correct rate: paired bootstrap resampled by device, 10,000 resamples, Holm-
adjusted across these five only:

| # | Question | A | B | Questions |
|---|---|---|---|---|
| P1 | Does a vendor-independent parser beat retrieve-then-read? | A-generic | B | all answerable |
| P2 | Same, on vendors A had no rules for | A-generic | B | other vendors |
| P3 | What do per-vendor rules buy over generic ones? | A-vendor | A-generic | all answerable |
| P4 | Do new per-vendor rules beat retrieve-then-read? | A-vendor | B | other vendors |
| P5 | What does dropping per-vendor rules cost where they exist? | A | A-generic | Dell + Lenovo |

Also reported, not tested: correct, wrong, declined and net score per vendor for every system,
and the number of patterns written per vendor.

Known bias, stated with the results: the answer key keeps only values found near a field label,
so any label-based parser is favoured over a reader.
