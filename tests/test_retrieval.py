from scholar_rag.index import Store
from scholar_rag.retrieve import Retriever, rrf
from tests.fakes import FakeEmbedder, FakeReranker, make_chunk

CHUNKS = [
    make_chunk("a", "contrastive loss pulls positive pairs together in embedding space"),
    make_chunk("a", "we train with a large batch size and the adam optimizer"),
    make_chunk("b", "graph neural networks pass messages between neighbouring nodes"),
    make_chunk("b", "the dataset contains molecules labelled with solubility"),
]


def make_retriever(tmp_path):
    store = Store(FakeEmbedder(), index_dir=tmp_path)
    store.add_chunks(CHUNKS)
    return store, Retriever(store, FakeReranker())


def test_rrf_prefers_items_ranked_well_in_both_lists():
    assert rrf([[1, 2, 3], [3, 1, 2]])[0] == 1


def test_vector_and_bm25_find_the_right_chunk(tmp_path):
    _, r = make_retriever(tmp_path)
    for mode in ("vector", "bm25", "hybrid", "rerank"):
        top = r.search("contrastive loss embedding", mode=mode, k=1)[0]
        assert top["paper_id"] == "a" and "contrastive" in top["text"], mode


def test_allowed_filter_restricts_papers(tmp_path):
    _, r = make_retriever(tmp_path)
    hits = r.search("contrastive loss", mode="hybrid", k=4, allowed=["b"])
    assert hits and all(h["paper_id"] == "b" for h in hits)


def test_rerank_adds_scores(tmp_path):
    _, r = make_retriever(tmp_path)
    hits = r.search("message passing graph nodes", mode="rerank", k=2)
    assert all(h["score"] is not None for h in hits)
    assert hits[0]["score"] >= hits[1]["score"]


def test_store_persists_to_disk(tmp_path):
    make_retriever(tmp_path)
    again = Store(FakeEmbedder(), index_dir=tmp_path)
    assert len(again.chunks) == len(CHUNKS)
    assert again.has_paper("a") and not again.has_paper("zzz")
    assert set(again.papers()) == {"a", "b"}


def test_empty_store_returns_nothing(tmp_path):
    r = Retriever(Store(FakeEmbedder(), index_dir=tmp_path), FakeReranker())
    assert r.search("anything") == []
