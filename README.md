# ScholarRAG
**Live demo:** https://scholar-rag-4bbgnkapex7gbfjhn4ztka.streamlit.app/

A question answering app for research papers. You point it at a topic (or a list of arXiv IDs), it pulls the papers from arXiv, and you ask questions across them. Every answer cites the paper, section and page it came from, and if the papers don't contain the answer it says so instead of making something up.

I built this to learn how retrieval pipelines behave in practice, so the repo includes an evaluation script that compares retrieval strategies on a hand-written question set.
![Question and answer](docs/demo1.png)
![Sources with page citations](docs/demo2.png)
## How it works

1. **Ingest.** Papers are downloaded from arXiv, parsed with PyMuPDF and split by section heading (the reference list is dropped). Sections are cut into ~220-word chunks with a 40-word overlap. Each chunk keeps its paper, section and page.
2. **Index.** Chunks are embedded with `bge-small-en` and stored next to a BM25 index. Both are saved to `data/index/`.
3. **Retrieve.** Vector search and BM25 each return 20 candidates, merged with reciprocal rank fusion. A cross-encoder (`ms-marco-MiniLM`) reranks them and the top 5 go to the LLM.
4. **Agent (LangGraph).** The flow is: rewrite follow-up questions, retrieve, then check the best rerank score. If it is too low, the app can search arXiv for new papers once and retrieve again. If it is still too low, it refuses. Selecting two or more papers in the UI switches to compare mode, which pulls chunks from each paper separately.
5. **Generate.** The LLM only sees the retrieved excerpts and is told to cite them as `[1]`, `[2]`.

The LLM is called through an OpenAI-compatible API, so it works with Groq's free tier or a local model through Ollama.

## Setup

```bash
git clone https://github.com/<your-username>/scholar-rag.git
cd scholar-rag
python -m venv .venv
# activate: Windows PowerShell  .venv\Scripts\Activate.ps1   |   Mac/Linux  source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # Windows: copy .env.example .env  -- then add your Groq key
streamlit run app.py
```

The first run downloads the embedding and reranking models (a few hundred MB).

Docker: `docker build -t scholar-rag . && docker run -p 8501:8501 --env-file .env scholar-rag`

## Using it

In the sidebar you can fetch papers by topic (`retrieval augmented generation`) or by arXiv ID (`2005.11401, 2004.04906`). IDs are more reliable: keyword search on arXiv returned loosely related papers for my first topic query, so I added indexing by ID.

## Evaluation

Index the four papers below, then run the script against `eval/questions.json`:

| paper | arXiv ID |
|---|---|
| Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | 2005.11401 |
| Dense Passage Retrieval for Open-Domain Question Answering | 2004.04906 |
| Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection | 2310.11511 |
| Retrieval-Augmented Generation for Large Language Models: A Survey | 2312.10997 |

```bash
python -m eval.run_eval --questions eval/questions.json
python -m eval.run_eval --questions eval/questions.json --judge 15   # also checks answers against their sources with the LLM
```

Each question names the paper its answer comes from and, optionally, a phrase the right chunk must contain. A retrieved chunk counts as relevant only if it matches both.

Results (29 questions, 4 papers):

| strategy | hit@5 | MRR@10 |
|---|---|---|
| vector only | 0.86 | 0.69 |
| BM25 only | 0.79 | 0.67 |
| hybrid (RRF) | 0.86 | 0.73 |
| hybrid + rerank | 0.90 | 0.80 |

What I saw: reranking gave the biggest improvement, mostly in MRR, which means the right chunk moves closer to the top. Hybrid search beat either method alone on MRR. BM25 was weakest, probably because my questions are worded differently from the papers. The question set is small (one question is about 3.4 points) and I wrote some of the `must_contain` phrases myself, so small differences, like hit@5 going from 0.86 to 0.90, could be noise.

## Things I found along the way

- **Question wording changes retrieval a lot.** The same topic scored -4.02 on the top chunk when asked vaguely ("How does retrieval help reduce hallucination?") and 6.13 when asked specifically ("Does retrieval-augmented generation reduce hallucination in language models?"). Rewriting vague questions into specific ones before retrieval is something I would try next.
- **The refusal threshold.** Cross-encoder scores are raw logits, so I picked the cutoff from measured scores: answerable questions had top scores from about -4 to 8, and off-topic ones ("capital of France", "bake a chocolate cake") about -10 to -11. I set `MIN_RERANK_SCORE=-7` in between. It is based on six questions, so treat it as an estimate.
- **Fetching with the raw question was a bad idea.** arXiv search matches keywords, not questions, so automatic fetches could pull in unrelated papers.
- **PDF extraction splits symbols.** Phrases with `=` or math often come out broken across chunks, so I used plain words in `must_contain`.

## Tests

```bash
pytest
```

The tests use a fake embedder and reranker, so they run in seconds without downloading any models. They cover heading detection and chunking, the retrieval modes, the on-disk index, and the agent's fetch/refuse logic. CI runs them on every push.

## Limitations

- Plain numpy similarity is fine for a few thousand chunks. For a large corpus I would switch to FAISS or Qdrant.
- Heading detection is regex-based, so it can misfire on unusual layouts. Abstracts show up under "Front matter", and two-column PDFs sometimes interleave text.
- Tables, figures and equations are not handled.
- The evaluation set is small and covers four papers on one topic.
- Chat history is used to rewrite follow-up questions, which can occasionally pull a new question toward the previous topic.

## Layout

```
app.py                 streamlit UI
scholar_rag/
  ingest.py            arXiv download, PDF parsing, chunking
  embed.py             embedding model wrapper
  index.py             chunk store + BM25
  retrieve.py          vector / bm25 / hybrid / rerank
  agent.py             langgraph flow
  llm.py               LLM client
eval/                  questions and retrieval evaluation
tests/
```
