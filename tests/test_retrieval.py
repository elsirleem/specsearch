import math

import numpy as np
import pytest

from specsearch.cache import cached_array, content_key
from specsearch.chunking.chunkers import OVERLAP, STRATEGIES, WINDOW, chunk_document
from specsearch.eval import metrics as M
from specsearch.eval.bootstrap import paired_bootstrap
from specsearch.eval.harness import is_relevant
from specsearch.eval.questions import split_of
from specsearch.retrievers.bm25 import BM25Retriever, tokenize_alnum, tokenize_words
from specsearch.retrievers.hybrid import RerankRetriever, RRFRetriever
from specsearch.schemas import Chunk, Page, Question, ScoredChunk


def chunk(cid, text, doc="d"):
    return Chunk(chunk_id=cid, doc_id=doc, page=1, text=text, body=text)


class Fixed:
    def __init__(self, ids):
        self.ids = ids

    def index(self, chunks):
        pass

    def query(self, text, top_k):
        return [ScoredChunk(chunk_id=c, score=1.0) for c in self.ids[:top_k]]


def test_word_tokenizer_cannot_tell_two_models_apart():
    a, b = "Latitude 5440", "Latitude 5540"
    assert tokenize_words(a) == tokenize_words(b)
    assert tokenize_alnum(a) != tokenize_alnum(b)


def test_bm25_finds_the_right_model_number():
    r = BM25Retriever()
    r.index([chunk("a", "Dell Latitude 5440 weight"), chunk("b", "Dell Latitude 5540 weight")])
    assert r.query("weight of Latitude 5540", 2)[0].chunk_id == "b"


def test_bm25_returns_nothing_for_unknown_terms():
    r = BM25Retriever()
    r.index([chunk("a", "alpha"), chunk("b", "beta")])
    assert r.query("zzz", 5) == []


def test_rrf_rewards_agreement_and_breaks_ties_stably():
    r = RRFRetriever([Fixed(["x", "y", "z"]), Fixed(["y", "z", "x"])])
    assert [s.chunk_id for s in r.query("q", 3)] == ["y", "x", "z"]


def test_rerank_reorders_first_stage():
    class Scorer:
        def predict(self, pairs, show_progress_bar=False):
            return [len(text) for _, text in pairs]

    r = RerankRetriever(Fixed(["a", "b"]), scorer=Scorer())
    r.index([chunk("a", "short"), chunk("b", "much longer")])
    assert [s.chunk_id for s in r.query("q", 2)] == ["b", "a"]


def test_windows_overlap_and_cover_everything():
    words = " ".join(f"w{i}" for i in range(900))
    chunks = chunk_document("fixed", [Page(doc_id="d", page=1, text=words)])
    assert all(len(c.text) <= WINDOW for c in chunks)
    assert set(words.split()) <= {w for c in chunks for w in c.text.split()}
    assert OVERLAP < WINDOW


def test_row_header_attaches_the_column_header_to_each_value():
    table = [["Element", "Unit", "Input"], ["Product Weight", "kg", "4.00"]]
    chunks = chunk_document("row_header", [Page(doc_id="d", page=1, text="", tables=[table])])
    assert chunks[-1].text == "Element: Product Weight | Unit: kg | Input: 4.00"


def test_row_header_reads_headerless_rows_as_label_value_pairs():
    table = [["Product Weight", "11.06 kg", "Screen Size", "25"], ["Lifetime", "6 years", "", ""]]
    chunks = chunk_document("row_header", [Page(doc_id="d", page=1, text="", tables=[table])])
    assert chunks[0].text == "Product Weight: 11.06 kg | Screen Size: 25"


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_every_strategy_survives_an_empty_page(name):
    assert chunk_document(name, [Page(doc_id="d", page=1, text="")]) == []


def test_title_is_indexed_but_never_counts_as_evidence():
    pages = [
        Page(
            doc_id="d",
            page=1,
            text="Product Weight 11.06 kg",
            layout_text="Product Weight 11.06 kg",
        ),
        Page(doc_id="d", page=2, text="nothing here", layout_text="nothing here"),
    ]
    second = chunk_document("fixed", pages, titled=True)[1]
    q = Question(
        question_id="q",
        device_id="x",
        family="f",
        field="weight",
        text="?",
        gold_value=11.06,
        gold_doc_id="d",
    )
    assert "11.06 kg" in second.text
    assert not is_relevant(second, q)


def test_relevance_requires_the_right_document():
    q = Question(
        question_id="q",
        device_id="x",
        family="f",
        field="weight",
        text="?",
        gold_value=4.0,
        gold_doc_id="right",
    )
    assert is_relevant(chunk("1", "Product Weight 4.00 kg", doc="right"), q)
    assert not is_relevant(chunk("2", "Product Weight 4.00 kg", doc="wrong"), q)


def test_rank_metrics_on_a_worked_example():
    rel = [False, True, False, True]
    assert M.hit_at_k(rel, 1) == 0.0 and M.hit_at_k(rel, 2) == 1.0
    assert M.recall_at_k(rel, 4, 4) == 0.5
    assert M.mrr_at_k(rel, 4) == 0.5
    want = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert M.ndcg_at_k(rel, 2, 4) == pytest.approx(want)
    with pytest.raises(ValueError):
        M.recall_at_k(rel, 0, 4)


def test_budget_hit_counts_characters_not_chunks():
    assert M.hit_within_budget([False, True], [300, 300], 600) == 1.0
    assert M.hit_within_budget([False, True], [300, 301], 600) == 0.0


def test_cache_keys_do_not_collide_across_part_boundaries():
    assert content_key("ab", "c") != content_key("a", "bc")


def test_cached_array_computes_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def compute():
        calls.append(1)
        return np.ones(3)

    assert cached_array("n", ["k"], compute)[1] is False
    assert cached_array("n", ["k"], compute)[1] is True
    assert len(calls) == 1


def test_bootstrap_identical_inputs_show_no_difference():
    r = paired_bootstrap([1.0, 0.0, 1.0], [1.0, 0.0, 1.0], n_resamples=500)
    assert r["diff"] == 0.0 and r["p_value"] == 1.0


def test_bootstrap_p_value_is_never_zero():
    r = paired_bootstrap([1.0] * 30, [0.0] * 30, n_resamples=1000)
    assert 0 < r["p_value"] < 0.01


def test_clustered_interval_is_wider_when_questions_move_together():
    rng = np.random.default_rng(1)
    per_device = rng.choice([0.0, 1.0], size=40)
    a = list(np.repeat(per_device, 8))
    ids = [f"d{i}" for i in range(40) for _ in range(8)]
    naive = paired_bootstrap(a, [0.5] * len(a), n_resamples=2000)
    clustered = paired_bootstrap(a, [0.5] * len(a), ids, n_resamples=2000)
    assert clustered["ci_high"] - clustered["ci_low"] > 2 * (naive["ci_high"] - naive["ci_low"])


def test_bootstrap_rejects_unpaired_input():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])


def test_split_is_stable_and_by_device():
    assert split_of("b-123") == split_of("b-123")
    share = sum(split_of(f"id{i}") == "dev" for i in range(4000)) / 4000
    assert 0.26 < share < 0.34
