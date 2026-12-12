import pytest

from scholar_rag import agent
from scholar_rag.index import Store
from scholar_rag.retrieve import Retriever
from tests.fakes import FakeEmbedder, FakeReranker, make_chunk


@pytest.fixture
def setup(tmp_path, monkeypatch):
    store = Store(FakeEmbedder(), index_dir=tmp_path)
    store.add_chunks([make_chunk("a", "contrastive loss pulls positive pairs together")])
    retriever = Retriever(store, FakeReranker())
    calls = {"fetch": 0}

    def fake_fetch(st, query, n=3):
        calls["fetch"] += 1
        st.add_chunks([make_chunk("q", "quantum error correction uses stabilizer codes")])
        return [{"id": "q", "title": "Paper q"}]

    monkeypatch.setattr(agent, "get_runtime", lambda: (store, retriever))
    monkeypatch.setattr(agent, "chat", lambda messages, **kw: "an answer [1]")
    monkeypatch.setattr(agent, "add_from_arxiv", fake_fetch)
    # the fake reranker's scores assume a threshold of 0, so don't depend on .env
    monkeypatch.setattr(agent.config, "MIN_RERANK_SCORE", 0.0)
    agent.graph.cache_clear()
    return calls


def test_answers_from_index_without_fetching(setup):
    res = agent.ask("what is the contrastive loss?")
    assert res["answer"] == "an answer [1]"
    assert res["sources"][0]["paper_id"] == "a"
    assert setup["fetch"] == 0


def test_fetches_when_index_has_nothing_relevant(setup):
    res = agent.ask("how does quantum error correction work?")
    assert setup["fetch"] == 1
    assert res["fetched"][0]["id"] == "q"
    assert res["sources"][0]["paper_id"] == "q"


def test_refuses_when_fetching_is_off(setup):
    res = agent.ask("how does quantum error correction work?", allow_fetch=False)
    assert res["answer"] == agent.NOT_FOUND
    assert res["sources"] == []
    assert setup["fetch"] == 0


def test_does_not_fetch_when_papers_are_selected(setup):
    res = agent.ask("how does quantum error correction work?", paper_ids=["a"])
    assert setup["fetch"] == 0
    assert res["answer"] == agent.NOT_FOUND