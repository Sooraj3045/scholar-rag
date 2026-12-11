"""compare retrieval strategies on your own question set.

    python -m eval.run_eval --questions eval/questions.json
    python -m eval.run_eval --questions eval/questions.json --judge 15

each question: {"question": ..., "paper_id": "2005.11401", "must_contain": "optional phrase"}
a retrieved chunk counts as relevant if it comes from paper_id and (if given)
contains must_contain.
"""
import argparse
import json
from pathlib import Path

from scholar_rag.agent import ask, get_runtime
from scholar_rag.llm import chat
from scholar_rag.retrieve import Retriever


def relevant(chunk, q):
    if chunk["paper_id"] != q["paper_id"]:
        return False
    phrase = q.get("must_contain")
    return not phrase or phrase.lower() in chunk["text"].lower()


def retrieval_scores(retriever, questions, mode, k=5, depth=10):
    hits_at_k, rr = 0, 0.0
    for q in questions:
        res = retriever.search(q["question"], mode=mode, k=depth)
        ranks = [i for i, c in enumerate(res, 1) if relevant(c, q)]
        if ranks and ranks[0] <= k:
            hits_at_k += 1
        if ranks:
            rr += 1 / ranks[0]
    n = len(questions)
    return hits_at_k / n, rr / n


def judge_supported(question, answer, sources):
    context = "\n\n".join(s["text"] for s in sources)
    verdict = chat([
        {"role": "system", "content": "You check answers against source excerpts. "
                                      "Reply with exactly 'yes' or 'no'."},
        {"role": "user", "content": f"Excerpts:\n{context}\n\nAnswer:\n{answer}\n\n"
                                    "Is every factual claim in the answer supported by the excerpts?"},
    ], max_tokens=300, temperature=0)
    return verdict.lower().startswith("yes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.json")
    ap.add_argument("--judge", type=int, default=0, help="also check answer support on N questions")
    args = ap.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    _, retriever = get_runtime()

    lines = ["| strategy | hit@5 | MRR@10 |", "|---|---|---|"]
    for mode in Retriever.MODES:
        hit, mrr = retrieval_scores(retriever, questions, mode)
        lines.append(f"| {mode} | {hit:.2f} | {mrr:.2f} |")

    if args.judge:
        sample = questions[:args.judge]
        ok = 0
        for q in sample:
            res = ask(q["question"], allow_fetch=False)
            if res["sources"] and judge_supported(q["question"], res["answer"], res["sources"]):
                ok += 1
        lines += ["", f"answers supported by their sources: {ok}/{len(sample)} (LLM judge)"]

    table = "\n".join(lines)
    print(table)
    Path("eval/results.md").write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
