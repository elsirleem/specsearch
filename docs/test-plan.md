# Test plan

Written after the development runs and before any test question was scored.

- Question set: `data/questions-boavizta.json`, sha256 prefix `a27d8fa2a65384d6`.
- Primary metric: `hit@4000c`, the share of questions whose evidence lies in the first 4,000
  characters retrieved. Fixed before any result was seen.
- Setup selected on development: `row_header+title` chunks, `rrf-bge+rerank`, judged by the
  primary metric. Rescored after two grader fixes.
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

## Addendum, 27 November 2026: hand check of the answer key

Written before the sample is drawn or any entry is checked. It changes no system, score or
question.

- **Sample.** `specsearch check-sample` draws 20 test devices at random from each of three
  groups (Dell, Lenovo, the other vendors), seed 0, and one question at random from each device:
  60 questions, one per device, so the checks are independent. It is drawn once and saved in
  `data/answer-key-check.csv`; the command refuses to draw again. Because each device is drawn
  with equal chance, questions on devices with few questions are slightly more likely to be
  drawn than under a simple random sample of questions.
- **Check.** The author opens the document the pipeline read (`data/check-docs/NN.pdf`, a link
  to `data/raw`) and marks each entry:
  - **right**: the document states the expected value for that field of that device;
  - **wrong**: it states a different value, or the value belongs to another quantity,
    configuration or device;
  - **unclear**: the document cannot settle it.

  The grader's match (`find_text`) and page are pointers to where to look, not the standard.
- **Reported.** Counts per group, and the share not confirmed (wrong or unclear) with a 95%
  Wilson interval. Groups are reported separately; the 60 are not weighted to the test set.
- **No changes follow from it.** Entries found wrong or unclear are listed in results.md. The
  answer key and the test scores stay as they are; a corrected key would be a new version,
  reported separately.

**Amended 28 November 2026, before any entry was checked.** At the author's request, a first
pass is made while building, by reading the text around each value in the stored document and,
where the text leaves doubt, the rendered page. That pass is not independent of the grader, so
results.md reports it as a first pass. The author confirms a row by checking it against the
document and setting `reviewed` to `yes`, changing the verdict if needed; confirmed rows are
counted separately.

## Addendum, 30 November 2026: an LLM reader

Written before the LLM reader has answered any question, on development or test. It changes no
existing system, score or question. The decision to add it was made after the first test scores
were seen: of 944 test questions retrieve-then-read did not answer correctly, 834 had the
evidence in the text its reader was shown.

- **Systems.** C: the same retrieval as B (`row_header+title` chunks, `rrf-bge+rerank`, chunks
  up to 4,000 characters), read by `claude-haiku-5-5` instead of the extractive model.
  C-oracle: the same reader given every chunk of the correct document, as B-oracle is. One
  prompt for every vendor and field, with no vendor rules and no examples taken from the
  documents. The reader sees the question and the chunks, never the answer key.
- **Declining.** The reader declines by replying `NOT_STATED`. A refusal, or a reply cut off by
  the token limit, also counts as declined. There is no confidence threshold.
- **Development.** The prompt, effort level and token limit are tuned on development questions
  only. The test run refuses to start unless a development run with the same model, prompt and
  settings exists, and refuses to run a second time.
- **Prompt revision, added after the first development run (prompt sha256 `9abb7d956c11`).**
  Of its 57 wrong answers, 51 gave the figure Lenovo labels "Product Carbon Footprint Value",
  which a footnote calls the 95th percentile; the dataset records the mean the footnote also
  gives. Four gave Google's annual energy for both 115 V and 230 V; the dataset records 230 V.
  Two were misread values, and some replies had Markdown or an explanation around the value.
  The prompt gained one rule (an estimate given as a mean and a percentile or upper bound is
  answered with the mean) and asks for plain text with no formatting or explanation. Both
  parsers already read the mean, so C is given what they know. No rule was added for 230 V,
  which the vendor-independent parser does not know either, so comparison 6 stays like for
  like. The first run's answers are kept in the repository history.
- **Second revision, added after the second development run (prompt sha256 `546dc18202cd`).**
  Wrong answers fell from 57 to 10 for C and from 57 to 11 for C-oracle. In 2 of C's and 7
  of C-oracle's, the reply held the right mean after an explanation of why it was chosen, so
  it held two values. The reply is now structured output, a JSON object
  with one string field, `answer`, and the prompt names that field; nothing else changed. A
  reply that is not that object counts as declined. The second run's answers are kept in the
  repository history.
- **Settled for test: prompt sha256 `5e7e4a0106c1` with the answer schema.** On the third
  development run C was wrong on 10 answerable questions: 4 Google energy figures given for
  115 V, 3 Lenovo totals given as the 95th percentile despite the rule, and 3 misread values.
  Its answers to questions about devices outside the corpus rose from 2 to 7 of 287 across the
  three runs; each took the value of a device with a similar name that is in the corpus, and
  one ("Lenovo T2224dA", beside "Lenovo ThinkVision T2224dA") may be the same device. No
  rule was added for either, since a handful of development errors is too few to tune on
  without fitting them.
- **Planned comparisons.** Correct rate; paired bootstrap resampled by device, 10,000
  resamples; Holm-adjusted across these six:
  1. C minus B, all answerable questions;
  2. C minus B, Dell;
  3. C minus B, Lenovo;
  4. C minus B, the other vendors;
  5. C-oracle minus C, all answerable: what retrieval still costs this reader;
  6. A-generic minus C, all answerable: whether the vendor-independent parser still beats
     retrieval.

  Wrong and declined rates and the net score are reported without tests.
- **Spending.** A hard cap of $10 across all runs, kept in a ledger. A call whose worst-case
  cost could take the total past the cap is not made. Every reply is cached, so the report and
  reruns cost nothing.
- **Reported.** In results.md, from the saved run, with the model, prompt hash, settings and
  cost the run records.

## Addendum, 30 November 2026 (later): an agentic reader

Written before the agentic reader has answered any question, on development or test. It changes
no existing system, score or question. The decision to add it was made after the LLM reader's
test scores were seen: of 194 test questions C did not answer correctly, 106 lacked the
evidence in the text it was shown, and C-oracle, given the correct document, was right on 98.2%
against C's 92.0%.

- **System.** D: C's reader with two tools. It starts from exactly what C is shown (the same
  chunks, labelled with their document and page), so D minus C is the value of letting the
  model look further. `search(query)` runs the same retrieval as C (`row_header+title` chunks,
  `rrf-bge+rerank`, up to 4,000 characters) for a query the model writes; `read_page(doc,
  page)` returns one page's chunks, up to 8,000 characters. The loop is written by hand and
  bounded: at most 6 API calls per question. One prompt for every vendor and field: C's rules
  (only the reports, only the named device, the mean rule, the `answer` field, `NOT_STATED`)
  and a sentence on the tools. The tools see the model's queries, never the answer key.
- **Declining.** As for C: `NOT_STATED`, a refusal, a reply cut off by the token limit, or a
  reply that is not the answer object. A question still asking for a tool after 6 calls also
  counts as declined.
- **Development.** The prompt, tools, call limit and page length are tuned on development
  questions only. The test run refuses to start unless a development run with the same model,
  prompt, tools and settings exists, and refuses to run a second time.
- **Revision, added after the first development run (prompt sha256 `8af40fceaf25`).** D
  answered 96.7% correctly against C's 92.4%, but 3.0% wrongly against 1.0%. All 22 questions
  C answered correctly and D wrongly were answered in one call, without a tool: 21 Lenovo
  totals given as the headline 95th percentile instead of the mean, and one Lenovo location.
  D also answered 11 of 287 questions about devices outside the corpus, against C's 7. The
  tools did not cause these; the prompt did, most likely the sentence C's prompt lacks,
  "Answer as soon as you can". It was removed, and nothing else changed. The first run's
  answers are kept in the repository history.
- **Second revision, added after the second development run (prompt sha256
  `3812d413ead2`).** Removing the sentence changed nothing: D was again right on 96.7% and
  wrong on 3.0%, with 24 Lenovo totals given as the headline figure against C's 3. Between the
  two runs 39 answers changed, so a difference of a few questions is noise. A test on the 51
  development Lenovo totals, one call each, found the cause (right / wrong): C as it is,
  48 / 3; with labelled excerpts, 47 / 4; with the tools in the request, 43 / 8; D's prompt
  without tools, 41 / 10; D's prompt with tools, 26 / 25; C's prompt followed by a paragraph on
  the tools, 41 / 10 and 40 / 11 in two runs. Offering tools on every question makes the model
  skip the mean rule, whatever the wording. So D now escalates: it keeps C's answer wherever C
  answers, and only where C declines does it start again from the same chunks, with tools,
  C's prompt word for word and that paragraph, for at most 6 further calls. D minus C is then
  the value of searching where the retrieved text was not enough; by construction D is never
  right less often than C, and comparison 1 tests whether its gain is more than noise. The
  test cost $0.10, in the ledger. The second run's answers are kept in the repository history.
- **Settled for test: escalation, agent prompt sha256 `d553159c4c1b`, tools sha256
  `219b81f98689`, at most 6 calls after C.** On the third development run D was right on
  97.3% and wrong on 1.3%, against C's 92.4% and 1.0%. Of the 69 answerable questions C
  declined, the agent answered 51 correctly, 3 wrongly (all life-cycle shares, two Apple, one
  Google) and declined 15; it used a tool on 267 of the 349 questions it was given, and none
  reached the call limit. It answered 10 of the 287 questions about devices outside the corpus,
  against C's 7. No further change was made: the remaining differences are a few questions,
  the size of the noise between runs.
- **Planned comparisons.** Correct rate; paired bootstrap resampled by device, 10,000
  resamples; Holm-adjusted across these five:
  1. D minus C, all answerable questions: whether searching helps;
  2. D minus C, Lenovo;
  3. D minus C, the other vendors;
  4. C-oracle minus D, all answerable: what retrieval still costs;
  5. A-generic minus D, all answerable: whether the vendor-independent parser still beats it.

  Wrong and declined rates, the net score, answers to questions about devices outside the
  corpus, how often the tools were used and the calls per question are reported without tests.
- **Spending.** The author raised the cap from $10 to $25 across all LLM runs, C's included.
  The ledger, the check before each call and the reply cache are C's.
- **Reported.** In results.md, from the saved run, with the model, prompt and tool hashes,
  settings and cost the run records.

## Addendum, 1 December 2026: a vector database for the dense search

Written before any run with a vector database, on development or test. It changes no existing
system, score or question. ADR-7 set pgvector aside without measuring it, on the grounds that
the index fits in memory; this measures it.

- **Runs.** The same chunks (`row_header+title`) and the same BGE embeddings, searched in
  Postgres with pgvector instead of in memory. `pg-exact-bge` compares every row, as the
  in-memory search does, which checks that the database returns the same results. `pg-bge`
  uses an HNSW index, the approximate search vector databases are built on.
  `rrf-pg-bge+rerank` is the chosen setup with `pg-bge` in place of the in-memory BGE search.
- **Settings, fixed now.** HNSW with pgvector's defaults, m 16 and ef_construction 64;
  ef_search 200, twice the 100 candidates the fusion step asks the dense search for, since
  pgvector returns at most ef_search rows. Nothing is tuned: development runs only check that
  everything works.
- **Test once.** An HNSW index is built with randomness, so `run` refuses a second pgvector
  test run.
- **Revision, added after the development runs.** `pg-exact-bge` matched the in-memory search
  (`hit@4000c` 0.902 for both; the same top 50 for 98.9% of questions), so the database
  returns what it is given. `pg-bge` fell to 0.751: its HNSW index found only 83.2% of the
  exact top 50. Duplicate vectors do not explain it (5.5% of chunks share one, at most 6). A
  sweep on development questions, measuring how much of the exact top 50 HNSW finds, gave
  0.892, 0.939 and 0.982 at ef_search 200, 400 and 1000 with pgvector's default build; a
  larger build (ef_construction 200) did worse, 0.810 at ef_search 200, so the graph varies
  from one build to the next on this corpus, whose rows differ little. One run is added, chosen
  on those development figures: `pg-ef1000-bge`, the default build searched with ef_search
  1000, and with it a third comparison. The planned settings of `pg-bge` are unchanged.
- **Planned comparisons.** The primary metric (`hit@4000c`); paired bootstrap resampled by
  device, 10,000 resamples; Holm-adjusted across these three:
  1. `pg-bge` minus `bge`: what the approximate index costs the dense search;
  2. `rrf-pg-bge+rerank` minus `rrf-bge+rerank`: what it costs the chosen setup;
  3. `pg-ef1000-bge` minus `bge`: what is left of that cost when the search looks wider.

  `pg-exact-bge` against `bge`, query latency and index build time are reported without tests.
- **Reported.** In results.md, from the saved runs.
