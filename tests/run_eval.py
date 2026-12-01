"""Stratified eval runner (Table consult, 2026-11-23).

Runs the corpus pipeline over a question set with programmatic scoring
and per-stage failure attribution:
  - retrieval:   no gold source appears in the retrieved passages
  - generation:  gold was retrieved but the model abstained / produced
                 no usable answer (gate=model or pre_gen)
  - verification_or_format: gold retrieved, the verify gate (G3)
                 abstained the answer (incl. parse/format failures the
                 verifier contained)
  - verification_false_pass: a wrong/unsupported answer SHIPPED
                 (status=answered but scored incorrect)
Every record also logs gold_retrieved, the gate, and the raw model
output. Results are appended to <out>.jsonl as each question finishes,
so a long run's progress is never lost; the summary JSON is written at
the end (or computed from the JSONL by the report step).

Usage (from the project root):
    LLM_BACKEND=llama_cpp .venv/bin/python tests/run_eval.py \
        --corpus tests/fixture_site_eval \
        --questions tests/eval_questions_big.json \
        --out results/eval_big_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.corpus import index_corpus  # noqa: E402
from agent.llm import make_llm  # noqa: E402
from agent.pipeline import answer_from_corpus  # noqa: E402

BAR_S = 24.0


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace(",", "")).strip()


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))
    return s[idx]


def score(q: dict, rec: dict) -> dict:
    answered = rec["status"] == "answered" and bool(rec["answer"])
    out = {"answered": answered, "correct": False, "cite_ok": None,
           "cite_full": None, "fail_reason": None}
    if q["expect"] == "abstain":
        out["correct"] = not answered
        if answered:
            out["fail_reason"] = "answered a question it should abstain on"
        return out
    if not answered:
        out["fail_reason"] = f"false abstention (gate={rec['gate']})"
        return out
    ans = _norm(rec["answer"])
    missing = [x for x in q.get("contains_all", [])
               if _norm(x) not in ans]
    for group in q.get("contains_any", []):
        if not any(_norm(x) in ans for x in group):
            missing.append(f"any-of{group}")
    bad = [x for x in q.get("forbidden", []) if _norm(x) in ans]
    if missing or bad:
        out["fail_reason"] = f"missing={missing} forbidden_present={bad}"
        return out
    out["correct"] = True
    if q.get("cite_any"):
        out["cite_ok"] = any(c in rec["citations"]
                             for c in q["cite_any"])
    if q.get("cite_all"):
        out["cite_full"] = all(c in rec["citations"]
                               for c in q["cite_all"])
    return out


def attribute(q: dict, rec: dict, s: dict) -> str | None:
    """Which stage owns this failure? None when correct."""
    if s["correct"]:
        return None
    gold = set(q.get("cite_any") or []) | set(q.get("cite_all") or [])
    retrieved = {p["source"] for p in rec["passages"]}
    if q["expect"] == "abstain":
        return "verification_false_pass"
    if gold and not (gold & retrieved):
        return "retrieval"
    if s["answered"]:
        return "verification_false_pass"
    if rec["gate"] == "verify":
        return "verification_or_format"
    return f"generation_or_gate:{rec['gate']}"


def summarize(records: list[dict]) -> dict:
    ans_qs = [r for r in records if r["expect"] == "answer"]
    abst_qs = [r for r in records if r["expect"] == "abstain"]
    abstained = [r for r in records if not r["score"]["answered"]]
    lat = [r["latency_s"] for r in records if r["latency_s"] is not None]
    cited = [r for r in ans_qs if r["score"]["cite_ok"] is not None]
    full = [r for r in records if r["score"]["cite_full"] is not None]
    stages: dict[str, int] = {}
    for r in records:
        if r["failure_stage"]:
            stages[r["failure_stage"]] = stages.get(
                r["failure_stage"], 0) + 1
    metrics = {
        "n": len(records),
        "answer_accuracy": {
            "correct": sum(r["score"]["correct"] for r in ans_qs),
            "of": len(ans_qs),
        },
        "citation_correctness": {
            "cite_any_met": sum(bool(r["score"]["cite_ok"])
                                for r in cited),
            "of_answered_with_spec": len(cited),
            "cite_all_met": sum(bool(r["score"]["cite_full"])
                                for r in full),
            "of_with_cite_all_spec": len(full),
        },
        "abstention": {
            "true_abstentions": sum(r["score"]["correct"]
                                    for r in abst_qs),
            "of_should_abstain": len(abst_qs),
            "total_abstained": len(abstained),
            "precision": round(
                sum(r["score"]["correct"] for r in abst_qs)
                / max(len(abstained), 1), 3),
            "recall": round(
                sum(r["score"]["correct"] for r in abst_qs)
                / max(len(abst_qs), 1), 3),
        },
        "wrong_answers_shipped": sum(
            1 for r in records
            if r["score"]["answered"] and not r["score"]["correct"]),
        "failure_stages": stages,
        "latency_s": {
            "p50": _pct(lat, 50), "p95": _pct(lat, 95),
            "max": max(lat) if lat else 0.0,
            "under_24s": sum(1 for x in lat if x <= BAR_S),
            "of": len(lat),
        },
        "by_category": {},
    }
    cats = sorted({r["category"] for r in records})
    for cat in cats:
        qs = [r for r in records if r["category"] == cat]
        metrics["by_category"][cat] = {
            "correct": sum(r["score"]["correct"] for r in qs),
            "of": len(qs),
        }
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--corpus", default=os.path.join(
        here, "fixture_site_eval"))
    ap.add_argument("--questions", default=os.path.join(
        here, "eval_questions_big.json"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(here), "results", "eval_big_results.json"))
    args = ap.parse_args()

    with open(args.questions, encoding="utf-8") as fh:
        questions = json.load(fh)
    print(f"Indexing corpus at {args.corpus} ...", flush=True)
    index = index_corpus(args.corpus)
    print(f"Indexed {len(index['sources'])} sources, "
          f"{len(index['passages'])} passages", flush=True)
    print("Loading LLM backend once for the whole run...", flush=True)
    llm = make_llm()
    print("Backend ready\n", flush=True)

    jsonl_path = args.out + ".jsonl"
    records = []
    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for i, q in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] {q['id']} [{q['category']}] "
                  f"{q['question']}", flush=True)
            rec = answer_from_corpus(q["question"], index, llm=llm)
            s = score(q, rec)
            gold = set(q.get("cite_any") or []) | set(
                q.get("cite_all") or [])
            retrieved = {p["source"] for p in rec["passages"]}
            rec.update(
                id=q["id"], category=q["category"], expect=q["expect"],
                score=s, failure_stage=attribute(q, rec, s),
                gold_retrieved=bool(gold & retrieved) if gold else None)
            records.append(rec)
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jf.flush()
            print(f"    correct={s['correct']} answered={s['answered']} "
                  f"gate={rec['gate']} latency={rec['latency_s']}s "
                  f"stage={rec['failure_stage']}", flush=True)
            print(f"    answer: {rec['answer']!r} "
                  f"citations={rec['citations']}", flush=True)
            if s["fail_reason"]:
                print(f"    FAIL: {s['fail_reason']}", flush=True)
            print(flush=True)

    metrics = summarize(records)
    out = {"records": records, "metrics": metrics,
           "index_stats": {"sources": len(index["sources"]),
                           "passages": len(index["passages"])}}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Wrote {args.out} (+ {jsonl_path})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
