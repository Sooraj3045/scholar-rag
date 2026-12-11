from . import config

# bge models want this prefix on queries (not on documents)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, name=None):
        self.name = name or config.EMBED_MODEL
        self._model = None

    def _get(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.name)
        return self._model

    def docs(self, texts):
        v = self._get().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return v.astype("float32")

    def query(self, text):
        v = self._get().encode(QUERY_PREFIX + text, normalize_embeddings=True)
        return v.astype("float32")
