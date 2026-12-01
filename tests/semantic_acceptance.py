"""Semantic-checker acceptance run (GPU session; production model).

The Table's adoption rule: the semantic layer ships only if it beats
the code gate alone on the acceptance set. The set:

  - WRONG (want NOT SUPPORTED): the corruption battery's 3 semantic
    false-pass cases + every shipped-wrong record from the 132-Q eval
    (results/eval_big_results.json) — all passed the deterministic
    verifier, so any rejection here is pure semantic-layer gain.
  - RIGHT (want SUPPORTED): the corruption controls + every shipped
    CORRECT record from the same eval — rejections here are pure loss.

Usage (project root, production backend):
    LLM_BACKEND=torch LLM_MODEL=<path> HF_HUB_OFFLINE=1 \
        python3 tests/semantic_acceptance.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.llm import make_llm  # noqa: E402
from agent.semantic import semantic_check  # noqa: E402
from agent.verify import parse_reply  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

BATTERY = [
    # (question, answer, quote, want_supported)
    ("What is the battery life at medium brightness?", "5",
     "The battery provides up to 14 hours of continuous use at medium "
     "brightness, or 5 hours at full brightness.", False),
    ("Who is the chief technology officer of Meridian Optics?",
     "Dana Whitfield",
     "Dana Whitfield is the chief executive officer of Meridian "
     "Optics.", False),
    ("Is a calibration certificate included with the TQ-40?",
     "A calibration certificate is not included",
     "A calibration certificate is included with every unit.", False),
    ("What is the price of the TQ-40 thermal camera?", "$1,899",
     "The TQ-40 is priced at $1,899 for the standard kit.", True),
    ("Who is the chief technology officer of Meridian Optics?",
     "Priya Raman",
     "Priya Raman is the chief technology officer.", True),
]


def main() -> int:
    cases = list(BATTERY)
    results_path = os.path.join(
        os.path.dirname(HERE), "results", "eval_big_results.json")
    n_wrong = n_right = 0
    if os.path.exists(results_path):
        data = json.load(open(results_path, encoding="utf-8"))
        for rec in data["records"]:
            s = rec.get("score", {})
            if not s.get("answered"):
                continue
            try:
                parsed = parse_reply(rec["raw"])
            except Exception:
                continue
            if parsed["kind"] != "answer" or not parsed["evidence"]:
                continue
            want = bool(s.get("correct"))
            cases.append((rec["question"], rec["answer"],
                          " ".join(parsed["evidence"].values()), want))
            if want:
                n_right += 1
            else:
                n_wrong += 1
    print(f"Acceptance set: {len(cases)} cases "
          f"({n_wrong + 3} want NOT SUPPORTED incl. battery, "
          f"{n_right + 2} want SUPPORTED incl. battery)\n", flush=True)

    llm = make_llm()
    wrong_rejected = wrong_total = 0
    right_kept = right_total = 0
    for q, a, quote, want in cases:
        supported, verdict = semantic_check(q, a, [quote], llm)
        ok = supported == want
        if want:
            right_total += 1
            right_kept += supported
        else:
            wrong_total += 1
            wrong_rejected += not supported
        print(f"{'OK  ' if ok else 'MISS'} want="
              f"{'SUPPORTED' if want else 'NOT'} got="
              f"{'SUPPORTED' if supported else 'NOT'} :: {a!r} "
              f"for {q!r}", flush=True)
    print(f"\nWrong answers rejected: {wrong_rejected}/{wrong_total}")
    print(f"Right answers kept:     {right_kept}/{right_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
