"""Plumbing tests for sharpening fixes 1+2 (2026-11-24).

Uses a stub LLM — these tests prove the WIRING (repair path, semantic
gate, toggles), not model quality. The semantic checker's real
acceptance measurement is tests/semantic_acceptance.py on the
production model.

Run: .venv/bin/python tests/test_repair_semantic.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.pipeline import _generate_and_verify, SYSTEM_PROMPT_CORPUS  # noqa: E402
from agent.repair import attach_quote  # noqa: E402
from agent.verify import verify  # noqa: E402

PASSAGES = [
    {"no": 1, "source": "products/tq40.html",
     "text": "The TQ-40 is priced at $1,899 for the standard kit. "
             "A calibration certificate is included with every unit."},
    {"no": 2, "source": "team.html",
     "text": "Dana Whitfield is the chief executive officer of "
             "Meridian Optics. Priya Raman is the chief technology "
             "officer."},
    {"no": 3, "source": "products/lumen-x2.html",
     "text": "The Lumen X2 is priced at $749."},
]

fails = []


def check(name, cond, extra=""):
    print(f"{'OK  ' if cond else 'FAIL'} {name} {extra}")
    if not cond:
        fails.append(name)


class StubLLM:
    """Returns queued replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, max_tokens=400):
        return self.replies.pop(0)


# --- Fix 1: attach_quote unit behavior ---
p = attach_quote("ANSWER: Priya Raman [3]", PASSAGES)
check("repair: c2 shape repaired", p is not None)
if p:
    check("repair: re-homed to team.html passage",
          list(p["evidence"].keys()) == [2], f"got {p['evidence']}")
    d = verify(p, PASSAGES,
               question="Who is the chief technology officer of "
                        "Meridian Optics?")
    check("repair: repaired reply passes verifier",
          d["citations"] == ["team.html"], f"got {d['citations']}")

p = attach_quote("ANSWER: $1,899 [1]", PASSAGES)
check("repair: value-only reply repaired", p is not None and
      list(p["evidence"].keys()) == [1])

check("repair: unsupported value -> None",
      attach_quote("ANSWER: $9,999 [1]", PASSAGES) is None)
check("repair: no ANSWER line -> None",
      attach_quote("I don't know.", PASSAGES) is None)

# --- Fix 1 through the pipeline: trap stays trapped ---
os.environ["MATCH4_QUOTE_ATTACH"] = "1"
os.environ.pop("MATCH4_SEMANTIC_CHECK", None)
out = _generate_and_verify(
    "What is the price of the TQ-90 thermal camera?", PASSAGES,
    StubLLM(["ANSWER: $1,899 [1]"]), SYSTEM_PROMPT_CORPUS)
check("pipeline+repair: TQ-90 trap still abstains",
      out["outcome"] == "verify_failed", f"got {out['outcome']}")

out = _generate_and_verify(
    "Who is the chief technology officer of Meridian Optics?",
    PASSAGES, StubLLM(["ANSWER: Priya Raman [3]"]),
    SYSTEM_PROMPT_CORPUS)
check("pipeline+repair: c2 now answers",
      out["outcome"] == "answered" and out["answer"] == "Priya Raman"
      and out["citations"] == ["team.html"],
      f"got {out['outcome']} {out.get('answer')} {out.get('citations')}")
check("pipeline+repair: attachment recorded",
      out.get("verification", {}).get("quote_attached") is True)

# --- Toggle off = original behavior ---
# (Since the 2026-11-24 improvement run the toggle defaults ON;
# the off state is now selected explicitly.)
os.environ["MATCH4_QUOTE_ATTACH"] = "0"
out = _generate_and_verify(
    "Who is the chief technology officer of Meridian Optics?",
    PASSAGES, StubLLM(["ANSWER: Priya Raman [3]"]),
    SYSTEM_PROMPT_CORPUS)
check("toggle off: no-quote reply abstains as before",
      out["outcome"] == "verify_failed" and out["gate"] == "verify",
      f"got {out['outcome']} gate={out.get('gate')}")

# --- Fix 2: semantic gate wiring ---
os.environ["MATCH4_SEMANTIC_CHECK"] = "1"
good = ('ANSWER: $1,899\nEVIDENCE: [1] "The TQ-40 is priced at $1,899 '
        'for the standard kit."')
out = _generate_and_verify(
    "What is the price of the TQ-40 thermal camera?", PASSAGES,
    StubLLM([good, "SUPPORTED"]), SYSTEM_PROMPT_CORPUS)
check("semantic: SUPPORTED ships the answer",
      out["outcome"] == "answered", f"got {out['outcome']}")

drift = ('ANSWER: 5 hours\nEVIDENCE: [1] "A calibration certificate '
         'is included with every unit."')
# (this raw actually fails deterministic checks too; use a cleaner one)
drift = ('ANSWER: Dana Whitfield\nEVIDENCE: [2] "Dana Whitfield is '
         'the chief executive officer of Meridian Optics."')
out = _generate_and_verify(
    "Who is the chief technology officer of Meridian Optics?",
    PASSAGES, StubLLM([drift, "NOT SUPPORTED"]), SYSTEM_PROMPT_CORPUS)
check("semantic: NOT SUPPORTED abstains at the semantic gate",
      out["outcome"] == "verify_failed" and out["gate"] == "semantic",
      f"got {out['outcome']} gate={out.get('gate')}")

out = _generate_and_verify(
    "Who is the chief technology officer of Meridian Optics?",
    PASSAGES, StubLLM([drift, "SUPPORTED"]), SYSTEM_PROMPT_CORPUS)
check("semantic: relation swap ships when checker says SUPPORTED "
      "(checker quality is the acceptance run's question)",
      out["outcome"] == "answered", f"got {out['outcome']}")
os.environ.pop("MATCH4_SEMANTIC_CHECK", None)

print(f"\n{'ALL PASS' if not fails else 'FAILURES: ' + str(fails)}")
raise SystemExit(1 if fails else 0)
