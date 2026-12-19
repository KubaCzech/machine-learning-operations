"""Run the bare LLM, RAG and the agent on questions.json.

python evaluate.py          run everything  -> results/results.json
python evaluate.py --table  results.json + grades.json -> results/table.md
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
MARK = {"correct": "✅", "partial": "⚠️", "wrong": "❌"}
POINTS = {"correct": 1, "partial": 0.5, "wrong": 0}
SYSTEMS = ("bare", "rag", "agent")


def run():
    """Saves after every question; a rerun with the same model only does what is missing."""
    from systems import MODEL, KnowledgeBase, agent, bare, rag
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "results.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    rows = {r["id"]: r for r in saved["rows"]} if saved.get("model") == MODEL else {}
    kb = KnowledgeBase()
    kb.semantic_search("warm-up")  # load the embedder before anything is timed
    lock = Lock()

    def one(q):
        if q["id"] in rows:
            return
        try:
            out = {"id": q["id"], "bare": bare(q["question"]), "rag": rag(kb, q["question"]),
                   "agent": agent(kb, q["question"])}
        except Exception as e:
            print(q["id"], "FAILED:", str(e)[:300], flush=True)
            return
        with lock:
            rows[q["id"]] = out
            path.write_text(json.dumps({"model": MODEL, "date": time.strftime("%Y-%m-%d"),
                                        "rows": [rows[i] for i in sorted(rows)]}, ensure_ascii=False, indent=1))
        print(q["id"], "done,", out["agent"]["calls"], "agent calls", flush=True)

    questions = json.loads((ROOT / "questions.json").read_text())
    with ThreadPoolExecutor(int(os.getenv("EVAL_WORKERS") or 4)) as pool:
        list(pool.map(one, questions))
    if len(rows) < len(questions):
        sys.exit(f"{len(rows)}/{len(questions)} questions done, run again for the rest")


def table():
    questions = {q["id"]: q for q in json.loads((ROOT / "questions.json").read_text())}
    rows = json.loads((RESULTS / "results.json").read_text())["rows"]
    grades = json.loads((RESULTS / "grades.json").read_text())
    lines = ["| # | Question type | Bare LLM | RAG | Agent | Agent: model calls | Tokens: RAG / Agent | Latency [s]: RAG / Agent |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = grades[str(r["id"])]
        lines.append(f"| {r['id']} | {questions[r['id']]['type']} | " + " | ".join(MARK[g[s]] for s in SYSTEMS)
                     + f" | {r['agent']['calls']} | {r['rag']['tokens']:,} / {r['agent']['tokens']:,}"
                       f" | {r['rag']['latency']:.1f} / {r['agent']['latency']:.1f} |")
    n = len(rows)
    score = {s: sum(POINTS[grades[str(r["id"])][s]] for r in rows) for s in SYSTEMS}
    total = {(s, k): sum(r[s][k] for r in rows) for s in SYSTEMS for k in ("calls", "tokens", "latency")}
    lines.append("| | **Total** (⚠️ = 0.5) | " + " | ".join(f"**{score[s]:g}/{n}**" for s in SYSTEMS)
                 + f" | **{total['agent', 'calls']}** | **{total['rag', 'tokens']:,} / {total['agent', 'tokens']:,}**"
                   f" | **{total['rag', 'latency']:.0f} / {total['agent', 'latency']:.0f}** |")
    (RESULTS / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    table() if "--table" in sys.argv else run()
