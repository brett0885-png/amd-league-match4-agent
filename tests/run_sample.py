"""Run the sample question set through the full pipeline and record
everything — answers, citations, latencies, verification detail, and any
failures — to results/sample_results.json. Nothing is hidden: an errored
or unverifiable question shows up in the output as exactly that.

Usage (from the project root):
    LLM_BACKEND=llama_cpp .venv/bin/python tests/run_sample.py
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.llm import make_llm  # noqa: E402
from agent.pipeline import answer_question  # noqa: E402


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    with open(os.path.join(here, "questions.json"), encoding="utf-8") as fh:
        questions = json.load(fh)

    print("Loading LLM backend once for the whole run...")
    t_load = time.time()
    llm = make_llm()
    print(f"Backend ready in {time.time() - t_load:.1f}s\n")

    records = []
    for q in questions:
        print(f"--- {q['id']} [{q['type']}] {q['question']}")
        rec = answer_question(q["question"], llm=llm)
        rec.update(id=q["id"], type=q["type"], expected=q["expected"])
        records.append(rec)
        print(f"    status={rec['status']} gate={rec['gate']} "
              f"latency={rec['latency_s']}s backend={rec['search_backend']}")
        print(f"    answer: {rec['answer']}")
        print(f"    citations: {rec['citations']}")
        if rec["error"]:
            print(f"    ERROR: {rec['error']}")
        print()

    lat = [r["latency_s"] for r in records if r["latency_s"] is not None]
    s = sorted(lat)
    pct = lambda p: s[min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))] if s else 0.0  # noqa: E731
    summary = {"n": len(records), "p50_latency_s": pct(50),
               "p95_latency_s": pct(95)}
    out_path = os.path.join(root, "results", "sample_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"records": records, "summary": summary}, fh, indent=2,
                  ensure_ascii=False)
    print(f"p50={summary['p50_latency_s']}s p95={summary['p95_latency_s']}s")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
