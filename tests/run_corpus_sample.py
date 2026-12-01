"""Corpus-mode sample: index the fixture website, then run the corpus
question set end-to-end (BM25 retrieval -> greedy extraction -> quote
verification -> {answer, citations, confidence}).

Writes results/corpus_sample_results.json including p50/p95 latency.

Usage (from the project root):
    LLM_BACKEND=llama_cpp .venv/bin/python tests/run_corpus_sample.py
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.corpus import index_corpus  # noqa: E402
from agent.llm import make_llm  # noqa: E402
from agent.pipeline import answer_from_corpus  # noqa: E402


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))
    return s[idx]


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    fixture = os.path.join(here, "fixture_site")
    with open(os.path.join(here, "corpus_questions.json"),
              encoding="utf-8") as fh:
        questions = json.load(fh)

    print(f"Indexing fixture site at {fixture} ...")
    t0 = time.time()
    index = index_corpus(fixture)
    print(f"Indexed {len(index['sources'])} sources, "
          f"{len(index['passages'])} passages in {time.time() - t0:.1f}s")

    print("Loading LLM backend once for the whole run...")
    t_load = time.time()
    llm = make_llm()
    print(f"Backend ready in {time.time() - t_load:.1f}s\n")

    records = []
    for q in questions:
        print(f"--- {q['id']} [{q['type']}] {q['question']}")
        rec = answer_from_corpus(q["question"], index, llm=llm)
        rec.update(id=q["id"], type=q["type"], expected=q["expected"])
        records.append(rec)
        print(f"    status={rec['status']} gate={rec['gate']} "
              f"latency={rec['latency_s']}s")
        print(f"    answer: {rec['answer']!r}  citations={rec['citations']} "
              f"confidence={rec['confidence']}")
        if rec["error"]:
            print(f"    ERROR: {rec['error']}")
        print()

    lat = [r["latency_s"] for r in records if r["latency_s"] is not None]
    summary = {"n": len(records), "p50_latency_s": _pct(lat, 50),
               "p95_latency_s": _pct(lat, 95)}
    out = {"records": records, "summary": summary,
           "index_stats": {"sources": len(index["sources"]),
                           "passages": len(index["passages"])}}
    out_path = os.path.join(root, "results", "corpus_sample_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"p50={summary['p50_latency_s']}s p95={summary['p95_latency_s']}s")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
