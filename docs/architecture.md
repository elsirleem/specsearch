# Architecture decisions

Status of every entry: accepted, author review pending. Numbers are from results.md.

## Data flow

```
Boavizta CSV -> fetch (robots.txt, one request per host) -> data/raw  -> parse -> data/parsed
                                                                                  |
     gold values -> questions (evidence located in text) -> data/questions-*.json |
                                                                                  v
     chunk -> index (BM25, embeddings) -> retrieve -> score (hit@4000c, ...) -> results/
                                          |-> reader -> answers -> results/answers-*
     parsers (per vendor, or vendor-independent) -> SQLite -> same questions -> compared with the reader
```

Every stage reads and writes files, so any stage can be re-run without the others. The grader is
deliberately independent of the parser: they use different patterns for the same labels. Neither
is independent of the dataset's own extraction (ADR-1).

## ADR-1 Corpus: Boavizta, open dataset
Context: the private device list has usable documents for 8 devices and 17 questions. Decision: Boavizta
(1,226 devices, Open Database License), files kept unmodified under `data/boavizta` with
attribution. Consequences: results say nothing about the private data. The values are not a
human reading of the documents: the dataset labels all but 20 of the 2,438 test values as added by
parsing (results.md). Agreement with them shows that two extractions match, not that either is
right.

## ADR-2 Manufacturer documents are fetched, not stored
Context: downloadable but not redistributable. Decision: ship URLs and the fetcher; `data/raw`
is ignored by git. The fetcher obeys robots.txt, sends at most one request per host at a time,
pauses a second between requests, and stops after three refusals from a host. Consequence: 544 URLs were skipped
after their host refused or failed three times in a row, 50 more returned errors, and results
depend on what was available on 25 November 2026.

## ADR-3 Text and tables kept side by side
Context: the same PDF reads differently in stored order and in position-sorted order; tables
break decimals when extracted cell by cell. Decision: store reading-order text, position-sorted
text and tables rebuilt from whole words. Consequence: chunkers can be compared on the same
source.

## ADR-4 Chunking strategies
Fixed windows (baseline), position-sorted windows, layout blocks, one table per chunk, one row per
chunk with its headers. Chosen: one row per chunk with the document title prefixed. Evidence:
+0.140 over fixed windows with the same title (test, keyword search). The title is indexed but
never counts as evidence, so it cannot supply an answer.

## ADR-5 Grading by evidence, not by answer matching alone
Context: a correct number can be a coincidence. Decision: a value counts only when a label for its
field is near it, with a per-field window; chart-read shares need the label adjacent, dates need a
report label. Consequence: 961 answers could not be verified and were dropped (see limits).

## ADR-6 Metric and significance
`hit@4000c` as the primary metric (evidence within a fixed character budget), because equal-k
favours long chunks. Paired bootstrap resampled by device, 10,000 resamples, Holm adjustment over
the planned comparisons; the p-value is never reported as exactly zero. Reported next to
question-level intervals so the effect of clustering is visible.

## ADR-7 Retrieval
Keyword search with a number-preserving tokenizer; small embeddings (MiniLM, BGE-small) over
exact search; reciprocal rank fusion. Planned choice: BGE plus keyword
fusion, reranked by a cross-encoder, selected on development. On test the reranker gave no
significant gain over the same fusion without it, for about 140 ms per query, so running without
it is the suggested practical choice (made after seeing test results).
Alternatives considered and rejected: larger embedding models (not measured), and pgvector, first
because the index fits in memory, then by measurement (test-plan.md, addendum of 1 December).
Searched exactly, pgvector returns what the in-memory search does. Its HNSW index at default
settings costs dense search alone 3.7 points on test and the chosen setup nothing measurable;
a wider search chosen on development lost 10.0 points on test, because on this corpus the
graph varies more between builds than the setting matters. Exact search in memory stays.

## ADR-8 Answers: two systems on the same questions
A: the structured parser, records in SQLite, answered by lookup. B: retrieve, then read with a
local extractive model (`deepset/roberta-base-squad2`). An oracle version of B reads the correct
document, so the cost of retrieval can be separated from the cost of reading. Consequence: B is
limited by the reader (see results).

## ADR-9 Parser with rules per vendor, stored in SQLite
Decision: regular expressions per vendor over reading-order text; rules for Dell and Lenovo,
written from development documents (the answer key itself was checked against documents from both
splits), with Lenovo's headline 95th-percentile figure excluded in
favour of the mean. SQLite instead of PostgreSQL, because it needs no server and the query is
identical. Two vendors was a scope choice: they are 2,213 of 2,438 test questions. Consequence:
no coverage outside them. The parser is not compared with retrieval there, because its zero is
by construction. Superseded for coverage by ADR-13; this parser stays as system A, and
`extract` still defaults to its two vendors so the saved run can be reproduced.

## ADR-10 Abstention is scored, not hidden
Answers below a confidence threshold are declined. The threshold is tuned on the development set
by net score (+1 right, -1 wrong, 0 declined), and 922 questions about devices outside the
corpus are used to check that the system declines.

## ADR-11 Documentation and checks
`docs/results.md` is generated from saved runs and is never edited. CI runs lint, types, tests and
the offline demo with a regression floor, because documents cannot be redistributed and the full
evaluation cannot run there. A Dockerfile gives the same environment in a container; CI
builds the image and runs the same check inside it. Documents are never copied into the image
(`.dockerignore`): they are mounted at run time.

## ADR-12 Licences and provenance
Decision: the code is under the MIT licence, and PyMuPDF (AGPL-3.0) stays. MIT is compatible
with the AGPL, so the code can depend on it; whoever distributes the two together meets the
AGPL for that combination. Replacing PyMuPDF with `pypdfium2` was rejected: it would change the
parsed text and so every reported number. Boavizta data is under ODbL: attribution and
share-alike apply to the dataset. `data/questions-boavizta.json` and
`data/answer-key-check.csv` contain values from the dataset, so they are derived databases and
the same terms apply to them.

## ADR-13 Parsers for every vendor
Context: the first parser covered two vendors, so it could not be compared with retrieval on the
rest. Decision: two more systems, both given the correct document, as A is.
- **A-vendor**: A's rules unchanged, plus rules for Google, Apple, Microsoft and Fairphone. Rules
  that read a row by column position (`LAYOUT` in `structured/parser.py`) run only on
  position-sorted text, because stored text order can shuffle the cells of a row.
- **A-generic** (`structured/generic.py`): no vendor detection. A label, then filler such as
  table cells ("kg | Input"), then a value with the right unit; or the value just before a
  label. Shares are read as lists of life-cycle phases ("Production 15% Transportation 1%",
  "85% Production 2% Transport") or, in position-sorted text only, a header row followed by a
  row of shares. Its labels are not imported from `fields.py`.

Both were written from development documents only, in three rounds. The changes after the first
round: a list that starts with an unrelated share but ends with one is label-first; header rows
are paired by column only in position-sorted text; Google's "kWh/y". Then `specsearch parsers
--split test` scored test once; it refuses to run again, and the run records a hash of both
parser files. Consequence: the vendor-independent parser matched the per-vendor rules (see results.md). Its weak point is vendor knowledge that labels do not carry, such as which of two
columns the dataset records.

## ADR-14 An LLM reader
Reading, not retrieval, limits retrieve-then-read: most of its misses had the evidence in front
of the extractive reader. C replaces that reader with `claude-haiku-5-5` and keeps everything
else: the same chunks, ranking and 4,000-character budget, so C minus B isolates the reader.
One generic prompt; the model declines by replying `NOT_STATED`, so there is no threshold to
tune. Replies are cached by model, settings, prompt and input, and a ledger enforces a $10 cap
across runs before each call is made. The SDK is an optional extra (`.[llm]`), imported only
when a call is made, so the tests and the rest of the pipeline do not need it. Chosen by the
author: Haiku 5.5 as the cheapest test of whether an LLM reader closes the gap; a larger model
is a later decision. Method and comparisons: test-plan.md, addendum of 30 November 2026, which
also records the two revisions made on development runs (a mean rule, then structured output).
Consequence: on test C is right 92.0% against B's 61.3%, and retrieval is again the larger part
of what it misses; the vendor-independent parser still beats it (results.md).

## ADR-15 An agentic reader
Context: with the LLM reader, retrieval is again the larger cost: on test, 106 of the 194
questions C misses lacked the evidence in its text, and C-oracle is right on 98.2% against C's
92.0%. Decision: D escalates. It keeps C's answer wherever C answers; where C declines, an agent
starts from the same chunks with C's prompt, a paragraph on two tools, `search` (C's retrieval,
for a query the model writes) and `read_page`, and a loop written by hand and bounded at 6
calls. Giving the model tools on every question was tried first, on development questions, and
rejected: with tools on offer it skipped C's mean rule on half the Lenovo totals (test-plan.md,
addendum on an agentic reader). No agent framework: the loop is about 60 lines, every call goes
through C's ledger and cache, and the tests drive it with a scripted client. The spend cap was
raised to $25 by the author. Consequence: on test D is right 96.6% against C's 92.0%, and
C-oracle is 1.6 points ahead of it; the vendor-independent parser still beats it by 2.1 points
(results.md).
