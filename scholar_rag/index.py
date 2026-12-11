import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import config


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Store:
    """chunks + their embeddings + a bm25 index, saved to disk as json/npy.
    plain numpy is enough at this size (a few thousand chunks)."""

    def __init__(self, embedder, index_dir=None):
        self.embedder = embedder
        self.dir = Path(index_dir or config.INDEX_DIR)
        self.chunks = []
        self.vecs = None
        self.bm25 = None
        self._load()

    def _load(self):
        cj, vn = self.dir / "chunks.json", self.dir / "vecs.npy"
        if cj.exists() and vn.exists():
            self.chunks = json.loads(cj.read_text(encoding="utf-8"))
            self.vecs = np.load(vn)
            self._build_bm25()

    def _save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        np.save(self.dir / "vecs.npy", self.vecs)

    def _build_bm25(self):
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks]) if self.chunks else None

    def add_chunks(self, new):
        if not new:
            return
        vecs = self.embedder.docs([c["text"] for c in new])
        self.vecs = vecs if self.vecs is None else np.vstack([self.vecs, vecs])
        self.chunks.extend(new)
        self._build_bm25()
        self._save()

    def has_paper(self, paper_id):
        return any(c["paper_id"] == paper_id for c in self.chunks)

    def papers(self):
        out = {}
        for c in self.chunks:
            out.setdefault(c["paper_id"], c["title"])
        return out

    def mask(self, allowed):
        allowed = set(allowed)
        return np.array([c["paper_id"] in allowed for c in self.chunks])
