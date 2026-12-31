import json
from pathlib import Path

from app.config import DATA_DIR
from app.rag import RAGIndex


def load_eval_set(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate(eval_path: str, index: RAGIndex):
    """Retrieval eval: all expected keywords must appear in the retrieved context."""
    results = []
    for item in load_eval_set(eval_path):
        retrieved = " ".join(r["text"] for r in index.retrieve(item["question"])).lower()
        found = [k for k in item["expected_keywords"] if k.lower() in retrieved]
        results.append({
            "question": item["question"],
            "expected_keywords": item["expected_keywords"],
            "keywords_found": found,
            "hit": len(found) == len(item["expected_keywords"]),
        })
    accuracy = sum(r["hit"] for r in results) / len(results) if results else 0.0
    return results, accuracy


if __name__ == "__main__":
    idx = RAGIndex.build(Path(DATA_DIR))
    results, accuracy = evaluate("eval/eval_set.json", idx)
    for r in results:
        print(f"[{'PASS' if r['hit'] else 'FAIL'}] {r['question']} — found: {r['keywords_found']}")
    print(f"\nRetrieval accuracy: {accuracy:.0%} ({sum(r['hit'] for r in results)}/{len(results)})")
