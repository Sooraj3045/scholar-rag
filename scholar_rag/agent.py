"""the question answering flow, as a small langgraph graph:

    rewrite -> retrieve -> (good enough?) -> generate
                  ^             |  no, and we haven't tried yet
                  |             v
                  +---------- fetch (arxiv)        no again -> refuse
"""
from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, StateGraph

from . import config
from .embed import Embedder
from .index import Store
from .ingest import add_from_arxiv
from .llm import chat
from .retrieve import Reranker, Retriever

SYSTEM = (
    "You answer questions about research papers using only the numbered excerpts you are given. "
    "Cite excerpts inline like [1] or [2][3]. If the excerpts don't contain the answer, say so "
    "plainly instead of guessing. Keep it concise."
)
SYSTEM_COMPARE = (
    "You compare research papers using only the numbered excerpts you are given. "
    "Say what each paper does on the point asked about, then note the main differences. "
    "Cite excerpts inline like [1] or [2][3]. If something isn't covered by the excerpts, say so."
)
NOT_FOUND = (
    "I couldn't find anything in the indexed papers that answers this. "
    "Try indexing papers on the topic first, or rephrase the question."
)


class State(TypedDict, total=False):
    question: str
    history: list
    paper_ids: list
    allow_fetch: bool
    query: str
    hits: list
    fetch_tried: bool
    fetched: list
    answer: str


@lru_cache(maxsize=1)
def get_runtime():
    store = Store(Embedder())
    return store, Retriever(store, Reranker())


def rewrite(state):
    hist = state.get("history") or []
    q = state["question"]
    if not hist:
        return {"query": q}
    convo = "\n".join(f'{m["role"]}: {m["content"][:300]}' for m in hist[-4:])
    out = chat([
        {"role": "system", "content": "Rewrite the last question so it makes sense on its own, "
                                      "using the conversation for context. Reply with the question only."},
        {"role": "user", "content": f"{convo}\n\nLast question: {q}"},
    ], max_tokens=300)
    return {"query": out or q}


def retrieve(state):
    _, retriever = get_runtime()
    ids = state.get("paper_ids") or []
    if len(ids) >= 2:
        # comparing: take a few chunks from each selected paper so none gets crowded out
        hits = []
        for pid in ids:
            hits += retriever.search(state["query"], k=3, allowed=[pid])
    else:
        hits = retriever.search(state["query"], k=config.TOP_K, allowed=ids or None)
    return {"hits": hits}


def decide(state):
    hits = state.get("hits") or []
    comparing = len(state.get("paper_ids") or []) >= 2
    best = max((h["score"] for h in hits), default=None)
    if comparing and hits:
        return "generate"
    if best is not None and best >= config.MIN_RERANK_SCORE:
        return "generate"
    can_fetch = state.get("allow_fetch") and not state.get("fetch_tried") and not state.get("paper_ids")
    return "fetch" if can_fetch else "refuse"


def fetch(state):
    store, _ = get_runtime()
    keywords = chat([
        {"role": "system", "content": "Turn the question into a short arXiv search query of 3 to 6 keywords. "
                                      "Reply with the keywords only."},
        {"role": "user", "content": state["query"]},
    ], max_tokens=200)
    added = add_from_arxiv(store, keywords.strip().strip('"') or state["query"], n=3)
    return {"fetch_tried": True, "fetched": added}


def generate(state):
    hits = state["hits"]
    context = "\n\n".join(
        f'[{i}] ({h["title"]}, {h["section"]}, p.{h["page"]})\n{h["text"]}'
        for i, h in enumerate(hits, 1)
    )
    comparing = len(state.get("paper_ids") or []) >= 2
    answer = chat([
        {"role": "system", "content": SYSTEM_COMPARE if comparing else SYSTEM},
        {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {state['question']}"},
    ])
    return {"answer": answer}


def refuse(state):
    return {"answer": NOT_FOUND, "hits": []}


@lru_cache(maxsize=1)
def graph():
    g = StateGraph(State)
    for name, fn in [("rewrite", rewrite), ("retrieve", retrieve), ("fetch", fetch),
                     ("generate", generate), ("refuse", refuse)]:
        g.add_node(name, fn)
    g.set_entry_point("rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("retrieve", decide,
                            {"generate": "generate", "fetch": "fetch", "refuse": "refuse"})
    g.add_edge("fetch", "retrieve")
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()


def ask(question, history=None, paper_ids=None, allow_fetch=True):
    out = graph().invoke({
        "question": question,
        "history": history or [],
        "paper_ids": paper_ids or [],
        "allow_fetch": allow_fetch,
    })
    sources = [
        {"n": i, "paper_id": h["paper_id"], "title": h["title"],
         "section": h["section"], "page": h["page"], "text": h["text"]}
        for i, h in enumerate(out.get("hits") or [], 1)
    ]
    return {"answer": out["answer"], "sources": sources, "fetched": out.get("fetched") or []}
