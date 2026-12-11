import re
import zlib

import numpy as np


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class FakeEmbedder:
    """hashed bag of words. good enough to test retrieval plumbing without downloading a model."""
    dim = 64

    def _vec(self, text):
        v = np.zeros(self.dim, dtype="float32")
        for w in words(text):
            v[zlib.crc32(w.encode()) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def docs(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def query(self, text):
        return self._vec(text)


class FakeReranker:
    def score(self, query, texts):
        q = set(words(query))
        return [len(q & set(words(t))) - 0.5 for t in texts]


def make_chunk(paper_id, text, section="Method", page=1, title=None):
    return {"id": f"{paper_id}:{abs(hash(text)) % 10**6}", "paper_id": paper_id,
            "title": title or f"Paper {paper_id}", "section": section, "page": page, "text": text}
