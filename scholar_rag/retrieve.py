import numpy as np

from . import config
from .index import tokenize


class Reranker:
    def __init__(self, name=None):
        self.name = name or config.RERANK_MODEL
        self._model = None

    def score(self, query, texts):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.name)
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]


def rrf(rank_lists, k=60):
    """reciprocal rank fusion. each list is chunk indices, best first."""
    scores = {}
    for ranks in rank_lists:
        for pos, idx in enumerate(ranks):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return sorted(scores, key=lambda i: -scores[i])


class Retriever:
    MODES = ("vector", "bm25", "hybrid", "rerank")

    def __init__(self, store, reranker=None):
        self.store = store
        self.reranker = reranker or Reranker()

    def _vector(self, query, n, mask):
        sims = self.store.vecs @ self.store.embedder.query(query)
        if mask is not None:
            sims = np.where(mask, sims, -np.inf)
        order = np.argsort(-sims)[:n]
        return [int(i) for i in order if np.isfinite(sims[i])]

    def _bm25(self, query, n, mask):
        scores = np.array(self.store.bm25.get_scores(tokenize(query)), dtype=float)
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:n]
        return [int(i) for i in order if np.isfinite(scores[i])]

    def search(self, query, mode="rerank", k=None, allowed=None):
        k = k or config.TOP_K
        if not self.store.chunks:
            return []
        mask = self.store.mask(allowed) if allowed else None
        n = config.CANDIDATES

        if mode == "vector":
            idx = self._vector(query, k, mask)
        elif mode == "bm25":
            idx = self._bm25(query, k, mask)
        else:
            fused = rrf([self._vector(query, n, mask), self._bm25(query, n, mask)])
            idx = fused[:k] if mode == "hybrid" else fused[:n]

        hits = [dict(self.store.chunks[i], score=None) for i in idx]
        if mode == "rerank" and hits:
            scores = self.reranker.score(query, [h["text"] for h in hits])
            for h, s in zip(hits, scores):
                h["score"] = s
            hits.sort(key=lambda h: -h["score"])
            hits = hits[:k]
        return hits
