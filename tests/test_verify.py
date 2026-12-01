"""Unit tests for the deterministic verifier (agent/verify.py).

Run: .venv/bin/python tests/test_verify.py
Each case is drawn from a real failure observed in the samples:
- the trailing-space number bug (corpus run 4, c1/c3 false rejections)
- wrong-entity answers (corpus run 4, c4 sibling product / c5 Berlin)
- quote smuggling, typed URLs, misnumbered citations.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.verify import VerificationError, parse_reply, verify  # noqa: E402

PASSAGES = [
    {"no": 1, "source": "products/tq40.html",
     "text": "The TQ-40 is priced at $1,899 for the standard kit. "
             "The battery provides up to 14 hours of use."},
    {"no": 2, "source": "team.html",
     "text": "Priya Raman is the chief technology officer. "
             "Dana founded the company in 2011."},
]

passed = failed = 0


def check(name, fn, expect_ok, expect_in_reason=None):
    global passed, failed
    try:
        detail = fn()
        ok, reason = True, str(detail.get("citations"))
    except VerificationError as exc:
        ok, reason = False, str(exc)
    good = ok == expect_ok and (
        expect_in_reason is None or expect_in_reason in reason)
    print(f"{'PASS' if good else 'FAIL'}  {name}  -> {reason[:90]}")
    passed, failed = passed + good, failed + (not good)


def run(raw, question=None):
    return verify(parse_reply(raw), PASSAGES, question=question)


check("good answer, number at sentence end (trailing-space regression)",
      lambda: run('ANSWER: $1,899\nEVIDENCE: [1] "The TQ-40 is priced '
                  'at $1,899 for the standard kit."',
                  "What is the price of the TQ-40 thermal camera?"),
      True)
check("good answer, bare number",
      lambda: run('ANSWER: 14\nEVIDENCE: [1] "The battery provides up '
                  'to 14 hours of use."',
                  "What is the battery life?"),
      True)
check("wrong-entity: sibling product price (question-entity gate)",
      lambda: run('ANSWER: $1,899\nEVIDENCE: [1] "The TQ-40 is priced '
                  'at $1,899 for the standard kit."',
                  "What is the price of the TQ-90 thermal camera?"),
      False, "wrong-entity")
check("wrong-entity: founding year for Berlin office (question-entity)",
      lambda: run('ANSWER: 2011\nEVIDENCE: [2] "Dana founded the '
                  'company in 2011."',
                  "In what year did the company open its Berlin office?"),
      False, "wrong-entity")
check("altered quote rejected",
      lambda: run('ANSWER: $1,899\nEVIDENCE: [1] "The TQ-40 costs '
                  '$1,899 for the standard kit."'),
      False, "not a verbatim substring")
check("typed URL rejected",
      lambda: run('ANSWER: $1,899, see https://example.com\n'
                  'EVIDENCE: [1] "The TQ-40 is priced at $1,899 for '
                  'the standard kit."'),
      False, "URL")
check("misnumbered citation re-attributed by code",
      lambda: run('ANSWER: Priya Raman\nEVIDENCE: [1] "Priya Raman is '
                  'the chief technology officer."'),
      True)
check("quote on the ANSWER line recovered",
      lambda: run('ANSWER: Priya Raman [2] "Priya Raman is the chief '
                  'technology officer."'),
      True)
check("clean abstention verifies",
      lambda: verify({"kind": "abstain"}, PASSAGES),
      True)
check("number not in passages rejected",
      lambda: run('ANSWER: $2,499\nEVIDENCE: [1] "The TQ-40 is priced '
                  'at $1,899 for the standard kit."'),
      False, "Numbers in the answer")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
