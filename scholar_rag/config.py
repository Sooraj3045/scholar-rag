import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("SCHOLAR_DATA_DIR", "data"))
PDF_DIR = DATA_DIR / "pdfs"
INDEX_DIR = DATA_DIR / "index"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")

CHUNK_WORDS = 220
CHUNK_OVERLAP = 40
MIN_CHUNK_WORDS = 30

TOP_K = 5
CANDIDATES = 20  # how many chunks go into the reranker

# cross-encoder scores are raw logits. below this we treat the match as "not found".
# 0 worked okay for me but it's worth tuning on your own papers.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "0.0"))
