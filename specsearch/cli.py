"""Command line entry points. Every stage reads and writes files, so any stage can be re-run."""

from __future__ import annotations

import collections
import json
import os
from pathlib import Path

import typer

from specsearch.demo import hit_at_10
from specsearch.envfile import load_env
from specsearch.eval.agent_reader import AgentReader
from specsearch.eval.answer_run import (
    agent_run_dir,
    llm_run_dir,
    run_agent_answers,
    run_answers,
    run_llm_answers,
    run_parsers,
)
from specsearch.eval.harness import PRIMARY, RESULTS_DIR, in_split, load_questions, run_id_for
from specsearch.eval.harness import rescore as rescore_run
from specsearch.eval.harness import run as run_config
from specsearch.eval.keycheck import (
    CHECK_FILE,
    DOCS_DIR,
    draw,
    link_docs,
    read_sheet,
    sheet_rows,
    write_sheet,
)
from specsearch.eval.llm_reader import MODEL as LLM_MODEL
from specsearch.eval.llm_reader import LLMReader, SpendCapReached
from specsearch.eval.questions import build as build_questions
from specsearch.eval.report import (
    Comparison,
    agent_tables,
    answer_tables,
    check_table,
    comparison_table,
    detail_table,
    failure_table,
    field_table,
    funnel_table,
    grid_table,
    llm_tables,
    parser_tables,
    provenance_table,
    vector_db_tables,
    vendor_table,
    write_report,
)
from specsearch.ingest.corpus import doc_id_for, load_boavizta, load_private
from specsearch.ingest.fetch import RAW_DIR, fetch_all
from specsearch.ingest.parse import load_pages
from specsearch.schemas import Device

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


@app.callback()
def main() -> None:
    """specsearch: retrieval over device documents, measured against a structured parser."""


def devices_for(corpus: str) -> list[Device]:
    if corpus == "boavizta":
        return load_boavizta()
    if corpus == "private":
        return load_private()
    raise typer.BadParameter("corpus must be 'boavizta' or 'private'")


@app.command()
def fetch(corpus: str = "boavizta", delay: float = 1.0) -> None:
    """Download every source document once and write data/manifest-<corpus>.jsonl."""
    urls = [u for d in devices_for(corpus) for u in d.urls]
    records = fetch_all(urls, delay=delay)
    out = Path(f"data/manifest-{corpus}.jsonl")
    if corpus == "private":
        out = Path("data/private/manifest-private.jsonl")
    out.write_text("".join(r.model_dump_json() + "\n" for r in records))
    for outcome, n in collections.Counter(r.outcome for r in records).most_common():
        typer.echo(f"{outcome:20s} {n}")


@app.command()
def questions(corpus: str = "boavizta") -> None:
    """Parse the documents and build data/questions-<corpus>.json."""
    folder = Path("data/private") if corpus == "private" else Path("data")
    qs = build_questions(devices_for(corpus), folder / f"manifest-{corpus}.jsonl")
    (folder / f"questions-{corpus}.json").write_text(qs.model_dump_json(indent=1))
    for key, n in qs.funnel.items():
        typer.echo(f"{key:40s} {n}")


@app.command()
def run(
    chunkers: str = "fixed",
    retrievers: str = "minilm",
    split: str = "dev",
    corpus: str = "boavizta",
) -> None:
    """Score every combination of comma-separated chunkers and retrievers."""
    combos = [(c, r) for c in chunkers.split(",") for r in retrievers.split(",")]
    # an HNSW index is built with randomness, so a pgvector test run is scored once
    done = [
        f"{c}/{r}"
        for c, r in combos
        if split == "test"
        and "pg-" in r
        and (RESULTS_DIR / run_id_for(corpus, split, c, r)).exists()
    ]
    if done:
        raise typer.BadParameter(f"pgvector test runs are scored once; these exist: {done}")
    for c, r in combos:
        m = run_config(corpus, split, c, r)
        typer.echo(
            f"{c:20s} {r:18s} {PRIMARY}={m[PRIMARY]:.3f} hit@10={m['hit@10']:.3f} "
            f"mrr={m['mrr@10']:.3f} doc@10={m['doc_hit@10']:.3f} "
            f"lost={m['evidence_lost']:.3f} p50={m['latency_p50_ms']:.1f}ms"
        )


@app.command()
def answers(chunker: str, retriever: str, split: str = "dev", corpus: str = "boavizta") -> None:
    """Answer every question with the structured parser (A) and retrieve-then-read (B)."""
    typer.echo(str(run_answers(corpus, split, chunker, retriever)))


@app.command()
def parsers(split: str = "dev", corpus: str = "boavizta") -> None:
    """Answer every question with the parsers added later (A-vendor, A-generic)."""
    if split == "test" and (RESULTS_DIR / f"parsers-{corpus}-test").exists():
        raise typer.BadParameter("test questions are scored once; that run already exists")
    typer.echo(str(run_parsers(corpus, split)))


CHOSEN = ("row_header+title", "rrf-bge+rerank")
"""The retrieval setup chosen on development questions; the LLM reader is shown what it finds."""


def _need_credentials() -> None:
    load_env()
    if not (
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        or (Path.home() / ".config" / "anthropic").exists()
    ):
        raise typer.BadParameter(
            "no Anthropic credentials: put ANTHROPIC_API_KEY in .env (see .env.example)"
        )


def _test_once(test_dir: Path, dev_dir: Path, settings: dict[str, object]) -> None:
    """Test is scored once, with the settings a development run settled."""
    if test_dir.exists():
        raise typer.BadParameter("test questions are scored once; that run already exists")
    dev = dev_dir / "config.json"
    settled = json.loads(dev.read_text()) if dev.exists() else {}
    if {k: settled.get(k) for k in settings} != settings:
        raise typer.BadParameter(
            "run development questions first with this model, prompt and settings: "
            "test uses what was settled on development"
        )


@app.command("llm-answers")
def llm_answers(split: str = "dev", corpus: str = "boavizta", model: str = LLM_MODEL) -> None:
    """Answer every question with an LLM reader (C, C-oracle). Costs money; capped in llm_reader."""
    chunker, retriever = CHOSEN
    reader = LLMReader(model)
    _need_credentials()
    if split == "test":
        _test_once(
            llm_run_dir(corpus, "test", chunker, retriever, model),
            llm_run_dir(corpus, "dev", chunker, retriever, model),
            reader.settings,
        )
    typer.echo(f"spent so far ${reader.ledger.spent:.2f} of a ${reader.ledger.cap:.2f} cap")
    try:
        run_dir = run_llm_answers(corpus, split, chunker, retriever, reader)
    except SpendCapReached as e:
        typer.echo(f"stopped: {e}. Replies so far are cached; no run was written.", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"{run_dir}: {reader.calls} API calls; ${reader.ledger.spent:.2f} spent in all")
    typer.echo("\n".join(llm_tables(corpus, split, chunker, retriever, model, tests=False)))


@app.command("agent-answers")
def agent_answers(split: str = "dev", corpus: str = "boavizta", model: str = LLM_MODEL) -> None:
    """Answer every question with the agentic reader (D). Costs money; capped in llm_reader."""
    chunker, retriever = CHOSEN
    reader = AgentReader(model)
    _need_credentials()
    if split == "test":
        _test_once(
            agent_run_dir(corpus, "test", chunker, retriever, model),
            agent_run_dir(corpus, "dev", chunker, retriever, model),
            reader.settings,
        )
    typer.echo(f"spent so far ${reader.ledger.spent:.2f} of a ${reader.ledger.cap:.2f} cap")
    try:
        run_dir = run_agent_answers(corpus, split, chunker, retriever, reader)
    except SpendCapReached as e:
        typer.echo(f"stopped: {e}. Episodes so far are cached; no run was written.", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"{run_dir}: {reader.calls} API calls; ${reader.ledger.spent:.2f} spent in all")
    typer.echo("\n".join(agent_tables(corpus, split, chunker, retriever, model, tests=False)))


@app.command("check-sample")
def check_sample() -> None:
    """Draw the test sample for checking the answer key by hand (once); link its documents."""
    if CHECK_FILE.exists():
        n = link_docs(read_sheet(), RAW_DIR)
        typer.echo(f"{CHECK_FILE} was drawn already and is kept; relinked {n} documents")
        return
    rows = sheet_rows(
        draw(in_split(load_questions("boavizta").questions, "test")),
        load_pages,
        {doc_id_for(u): u for d in load_boavizta() for u in d.urls},
    )
    write_sheet(rows)
    n = link_docs(rows, RAW_DIR)
    typer.echo(f"wrote {CHECK_FILE} ({len(rows)} checks); linked {n} documents in {DOCS_DIR}")


@app.command()
def rescore(pattern: str = "boavizta-dev-*") -> None:
    """Re-grade saved rankings after a grader change. Does not repeat retrieval."""
    for d in sorted(RESULTS_DIR.glob(pattern)):
        m = rescore_run(d)
        typer.echo(f"{d.name:55s} {PRIMARY}={m[PRIMARY]:.3f} lost={m['evidence_lost']:.3f}")


@app.command()
def report(corpus: str = "boavizta") -> None:
    """Write docs/results.md from saved runs."""
    row, best = "row_header+title", "rrf-bge+rerank"
    plan: list[Comparison] = [
        ("title on row chunks", (row, "bm25"), ("row_header", "bm25")),
        ("title on windows", ("fixed+title", "bm25"), ("fixed", "bm25")),
        ("position-sorted text", ("fixed_layout", "bm25"), ("fixed", "bm25")),
        ("keep numbers in tokenizer", (row, "bm25"), (row, "bm25-words")),
        ("keyword vs MiniLM", (row, "bm25"), (row, "minilm")),
        ("BGE vs MiniLM", (row, "bge"), (row, "minilm")),
        ("table per chunk vs windows", ("table_unit+title", "bm25"), ("fixed+title", "bm25")),
        ("row per chunk vs windows", (row, "bm25"), ("fixed+title", "bm25")),
        ("row vs table per chunk", (row, "bm25"), ("table_unit+title", "bm25")),
        ("layout chunks vs windows", ("layout+title", "bm25"), ("fixed+title", "bm25")),
        ("hybrid vs keyword", (row, "rrf-bge"), (row, "bm25")),
        ("reranker on hybrid", (row, best), (row, "rrf-bge")),
        ("hybrid vs keyword, reranked", (row, best), (row, "bm25+rerank")),
        ("rows vs windows, reranked", (row, "bm25+rerank"), ("fixed+title", "bm25+rerank")),
        ("chosen setup vs phase 1 baseline", (row, best), ("fixed", "minilm")),
    ]
    test_runs = sorted({x for _, a, b in plan for x in (a, b)})
    write_report(
        Path("docs/results.md"),
        [
            ("Question funnel", funnel_table(corpus)),
            ("Development grid (primary metric)", grid_table(corpus, "dev")),
            ("Test set: each configuration", detail_table(corpus, "test", test_runs)),
            ("Test set: planned comparisons", comparison_table(corpus, "test", plan)),
            (
                "Test set: primary metric by field, chosen setup",
                field_table(corpus, "test", row, best),
            ),
            (
                "Test set: primary metric by vendor, chosen setup",
                vendor_table(corpus, "test", row, best),
            ),
            (
                "Test set: how the dataset says its values were added",
                provenance_table(corpus, "test"),
            ),
            (
                "Test set: hand check of the answer key (see test-plan.md addendum)",
                check_table(),
            ),
            (
                "Test set: answers, parser against retrieval",
                answer_tables(corpus, "test", row, best),
            ),
            (
                "Test set: why retrieve-then-read misses (failure taxonomy)",
                failure_table(corpus, "test", row, best),
            ),
            (
                "Test set: parsers for every vendor (added later, see test-plan.md addendum)",
                parser_tables(corpus, "test", row, best),
            ),
            (
                "Test set: LLM reader (added later, see test-plan.md addendum of 30 November)",
                llm_tables(corpus, "test", row, best, LLM_MODEL),
            ),
            (
                "Test set: agentic reader (added later, see test-plan.md addendum on an agentic "
                "reader)",
                agent_tables(corpus, "test", row, best, LLM_MODEL),
            ),
            (
                "Test set: a vector database for the dense search (added later, see "
                "test-plan.md addendum of 1 December)",
                vector_db_tables(corpus, "test", row),
            ),
        ],
    )
    typer.echo("wrote docs/results.md")


@app.command()
def demo() -> None:
    """Offline smoke test on made-up devices. Not a result."""
    typer.echo(f"synthetic hit@10, untitled chunks: {hit_at_10(titled=False):.3f}")
    typer.echo(f"synthetic hit@10, titled chunks:   {hit_at_10(titled=True):.3f}")


if __name__ == "__main__":
    app()
