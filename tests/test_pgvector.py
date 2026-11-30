"""pgvector search. The integration tests need a server: set SPECSEARCH_PG_DSN (CI runs one)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from specsearch.eval.harness import build_retriever
from specsearch.retrievers.dense import DenseRetriever
from specsearch.retrievers.hybrid import RerankRetriever, RRFRetriever
from specsearch.retrievers.pgvector import DSN_ENV, PgVectorIndex, PgVectorRetriever, vector_literal


def test_the_text_form_gives_back_the_same_float32() -> None:
    v = np.random.default_rng(0).standard_normal(384).astype(np.float32)
    back = np.array([float(x) for x in vector_literal(v)[1:-1].split(",")], dtype=np.float32)
    assert np.array_equal(back, v)


def test_table_names_are_checked() -> None:
    with pytest.raises(ValueError):
        PgVectorIndex(None, "t; DROP TABLE x")


def test_retriever_names() -> None:
    hnsw, exact = build_retriever("pg-bge"), build_retriever("pg-exact-bge")
    assert isinstance(hnsw, PgVectorRetriever) and not hnsw.exact and hnsw.dense.model == "bge"
    assert isinstance(exact, PgVectorRetriever) and exact.exact and exact.dense.model == "bge"
    wider = build_retriever("pg-ef1000-bge")
    assert isinstance(wider, PgVectorRetriever) and wider.ef_search == 1000 and not wider.exact
    assert hnsw.ef_search == 200
    for bad in ("pg-efx-bge", "pg-fast-bge", "pg-ef10-ef20-bge"):
        with pytest.raises(ValueError):
            build_retriever(bad)
    chosen = build_retriever("rrf-pg-bge+rerank")
    assert isinstance(chosen, RerankRetriever) and isinstance(chosen.base, RRFRetriever)
    assert isinstance(chosen.base.parts[1], PgVectorRetriever)
    # the names in use before pgvector still build what they built
    before = build_retriever("rrf-bge")
    assert isinstance(before, RRFRetriever) and type(before.parts[1]) is DenseRetriever


@pytest.fixture
def conn() -> Iterator[Any]:
    dsn = os.environ.get(DSN_ENV)
    if not dsn:
        pytest.skip(f"no Postgres server: set {DSN_ENV} to run these (CI does)")
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(dsn, autocommit=True) as c:
        yield c


def _unit(n: int, d: int, seed: int) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_exact_search_returns_what_numpy_does(conn: Any) -> None:
    x, queries = _unit(500, 16, 0), _unit(10, 16, 1)
    db = PgVectorIndex(conn, "specsearch_test_exact", hnsw=False)
    db.build(x)
    assert "Index Scan" not in db.plan(queries[0], 10)
    for q in queries:
        want = [int(i) for i in np.argsort(-(x @ q), kind="stable")[:10]]
        got = db.search(q, 10)
        assert [i for i, _ in got] == want
        assert [s for _, s in got] == pytest.approx([float(x[i] @ q) for i in want], abs=1e-5)


def test_hnsw_search_uses_its_index_and_finds_nearly_the_same(conn: Any) -> None:
    x, queries = _unit(2000, 16, 2), _unit(20, 16, 3)
    db = PgVectorIndex(conn, "specsearch_test_hnsw", hnsw=True)
    db.build(x)
    assert "Index Scan" in db.plan(queries[0], 10)
    found = [
        len({i for i, _ in db.search(q, 10)} & {int(i) for i in np.argsort(-(x @ q))[:10]}) / 10
        for q in queries
    ]
    assert np.mean(found) >= 0.9


def test_hnsw_returns_as_many_rows_as_fusion_asks_for(conn: Any) -> None:
    x = _unit(1000, 16, 4)
    db = PgVectorIndex(conn, "specsearch_test_depth", hnsw=True)
    db.build(x)
    assert len(db.search(x[0], 100)) == 100  # pgvector's default ef_search would give 40
