"""Dense search in Postgres with pgvector: the vector database ADR-7 set aside, now measured.

The same BGE embeddings as DenseRetriever go into a Postgres table. With an HNSW index the
search is approximate, as in production vector databases; with none, Postgres compares every
row and the search is exact, which checks that the database returns what the in-memory search
does. See the addendum of 1 December 2026 in docs/test-plan.md.

The server's address comes from SPECSEARCH_PG_DSN; `make pg-up` starts one in Docker. psycopg is
the optional `vectordb` extra, imported only when an index is built.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from specsearch.cache import content_key
from specsearch.retrievers.base import Retriever
from specsearch.retrievers.dense import DenseRetriever
from specsearch.schemas import Chunk, ScoredChunk

DSN_ENV = "SPECSEARCH_PG_DSN"
DEFAULT_DSN = "postgresql://postgres:specsearch@localhost:5433/postgres"
"""Port 5433, so it does not collide with a Postgres already on the default port."""
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 64
"""pgvector's defaults, fixed before any run."""
EF_SEARCH = 200
"""Candidates an HNSW search keeps, unless a retriever name sets it (`pg-ef1000-bge`). pgvector
returns at most this many rows, and fusion asks the dense search for 100, so it is twice that."""


def vector_literal(v: Sequence[float] | np.ndarray) -> str:
    """pgvector's text form. Nine significant digits give back the same float32."""
    return "[" + ",".join(f"{float(x):.9g}" for x in v) + "]"


class PgVectorIndex:
    """Vectors in a Postgres table, nearest first by cosine distance, with or without HNSW."""

    def __init__(
        self, conn: Any, table: str, hnsw: bool = True, ef_search: int = EF_SEARCH
    ) -> None:
        if not table.replace("_", "").isalnum():
            raise ValueError(f"unsafe table name {table!r}")
        self.conn, self.table, self.hnsw, self.ef_search = conn, table, hnsw, int(ef_search)

    def build(self, vectors: np.ndarray) -> None:
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"DROP TABLE IF EXISTS {self.table}")
            cur.execute(
                f"CREATE TABLE {self.table} "
                f"(id integer PRIMARY KEY, embedding vector({vectors.shape[1]}))"
            )
            with cur.copy(f"COPY {self.table} (id, embedding) FROM STDIN") as copy:
                for i, v in enumerate(vectors):
                    copy.write_row((i, vector_literal(v)))
            if self.hnsw:
                cur.execute(
                    f"CREATE INDEX ON {self.table} USING hnsw (embedding vector_cosine_ops) "
                    f"WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCTION})"
                )
                cur.execute(f"SET hnsw.ef_search = {self.ef_search}")
                # never let the planner swap the index for an exact scan without saying so
                cur.execute("SET enable_seqscan = off")
            cur.execute(f"ANALYZE {self.table}")

    def _query(self) -> str:
        return (
            f"SELECT id, 1 - (embedding <=> %s::vector) FROM {self.table} "
            "ORDER BY embedding <=> %s::vector LIMIT %s"
        )

    def plan(self, vector: Sequence[float] | np.ndarray, k: int) -> str:
        v = vector_literal(vector)
        with self.conn.cursor() as cur:
            cur.execute("EXPLAIN " + self._query(), (v, v, k))
            return "\n".join(row[0] for row in cur.fetchall())

    def search(self, vector: Sequence[float] | np.ndarray, k: int) -> list[tuple[int, float]]:
        """The k nearest rows, as (row number, cosine similarity)."""
        v = vector_literal(vector)
        with self.conn.cursor() as cur:
            cur.execute(self._query(), (v, v, k))
            return [(int(i), float(s)) for i, s in cur.fetchall()]


class PgVectorRetriever(Retriever):
    """BGE (or MiniLM) search in pgvector: approximate with HNSW, or exact with `exact=True`."""

    def __init__(
        self,
        model: str = "bge",
        exact: bool = False,
        ef_search: int = EF_SEARCH,
        dsn: str | None = None,
    ) -> None:
        self.dense = DenseRetriever(model)
        self.exact = exact
        self.ef_search = ef_search
        self.dsn = dsn or os.environ.get(DSN_ENV, DEFAULT_DSN)
        self.index_was_cached = False
        """The embeddings come from the cache, but the database index is built on every run."""

    def index(self, chunks: list[Chunk]) -> None:
        self.dense.index(chunks)
        psycopg = importlib.import_module("psycopg")
        try:
            conn = psycopg.connect(self.dsn, autocommit=True)
        except psycopg.OperationalError as e:
            raise RuntimeError(
                f"no Postgres server at the address in {DSN_ENV} (default localhost:5433): "
                "start one with `make pg-up`, which needs Docker"
            ) from e
        ids = content_key("\n".join(self.dense.ids))[:12]
        mode = "exact" if self.exact else "hnsw"
        self._db = PgVectorIndex(
            conn, f"specsearch_{mode}_{self.dense.model}_{ids}", not self.exact, self.ef_search
        )
        self._db.build(self.dense.embeddings)
        plan = self._db.plan(self.dense.embeddings[0], 10)
        if self.exact == ("Index Scan" in plan):
            raise RuntimeError(f"{mode} search, but Postgres planned:\n{plan}")

    def query(self, text: str, top_k: int) -> list[ScoredChunk]:
        hits = self._db.search(self.dense.encode_query(text), top_k)
        return [ScoredChunk(chunk_id=self.dense.ids[i], score=s) for i, s in hits]
