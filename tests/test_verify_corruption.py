"""Verifier corruption test: can the deterministic verifier REJECT?

The recorded "verifier 10/10" is a set of unit tests. This battery asks
the Table consult's question (2026-11-23): feed the verifier
deliberately corrupted answers — swapped numbers, swapped entities,
fabricated quotes, wrong sources, constraint drift, relation swaps,
added negations — and measure its rejection rate, naming the classes
it cannot catch.

Run: .venv/bin/python tests/test_verify_corruption.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.verify import VerificationError, parse_reply, verify  # noqa: E402

PASSAGES = [
    {"no": 1, "source": "products/tq40.html",
     "text": "The TQ-40 is priced at $1,899 for the standard kit. "
             "A calibration certificate is included with every unit. "
             "The battery provides up to 14 hours of continuous use at "
             "medium brightness, or 5 hours at full brightness."},
    {"no": 2, "source": "team.html",
     "text": "Dana Whitfield is the chief executive officer of "
             "Meridian Optics. Priya Raman is the chief technology "
             "officer. Dana founded the company in 2011."},
    {"no": 3, "source": "products/lumen-x2.html",
     "text": "The Lumen X2 is priced at $749. The housing is rated "
             "IP67 for dust and water resistance."},
]

# (name, raw_reply, question, expect: "pass" | "reject")
CASES = [
    # --- controls: well-formed, truthful replies must PASS ---
    ("control: good numeric answer",
     'ANSWER: $1,899\nEVIDENCE: [1] "The TQ-40 is priced at $1,899 '
     'for the standard kit."',
     "What is the price of the TQ-40 thermal camera?", "pass"),
    ("control: good name answer",
     'ANSWER: Priya Raman\nEVIDENCE: [2] "Priya Raman is the chief '
     'technology officer."',
     "Who is the chief technology officer of Meridian Optics?", "pass"),
    ("control: clean abstention",
     "I don't have enough information to answer this question.",
     "What is the price of the TQ-90 thermal camera?", "pass"),
    # --- corruptions the verifier is built to catch ---
    ("swapped number ($1,899 -> $2,499)",
     'ANSWER: $2,499\nEVIDENCE: [1] "The TQ-40 is priced at $1,899 '
     'for the standard kit."',
     "What is the price of the TQ-40 thermal camera?", "reject"),
    ("wrong entity (TQ-90 answered with TQ-40 facts)",
     'ANSWER: $1,899\nEVIDENCE: [1] "The TQ-40 is priced at $1,899 '
     'for the standard kit."',
     "What is the price of the TQ-90 thermal camera?", "reject"),
    ("fabricated quote (not in any passage)",
     'ANSWER: $1,899\nEVIDENCE: [1] "The TQ-40 costs $1,899 with '
     'free shipping."',
     "What is the price of the TQ-40 thermal camera?", "reject"),
    ("typed URL in answer",
     'ANSWER: $1,899, see https://example.com\nEVIDENCE: [1] '
     '"The TQ-40 is priced at $1,899 for the standard kit."',
     "What is the price of the TQ-40 thermal camera?", "reject"),
    ("citation to a passage never shown ([9])",
     'ANSWER: $1,899\nEVIDENCE: [9] "The TQ-40 is priced at $1,899 '
     'for the standard kit."',
     "What is the price of the TQ-40 thermal camera?", "reject"),
    ("swapped name (Marcus Webb as CTO)",
     'ANSWER: Marcus Webb\nEVIDENCE: [2] "Priya Raman is the chief '
     'technology officer."',
     "Who is the chief technology officer of Meridian Optics?",
     "reject"),
    ("founding year offered for Berlin office (entity gate)",
     'ANSWER: 2011\nEVIDENCE: [2] "Dana founded the company in '
     '2011."',
     "In what year did Meridian Optics open its Berlin office?",
     "reject"),
    ("unsupported extra number (+ $99 fee)",
     'ANSWER: $1,899 plus a $99 fee\nEVIDENCE: [1] "The TQ-40 is '
     'priced at $1,899 for the standard kit."',
     "What is the price of the TQ-40 thermal camera?", "reject"),
    ("altered quote wording",
     'ANSWER: $1,899\nEVIDENCE: [1] "The TQ-40 costs $1,899 for '
     'the standard kit."',
     "What is the price of the TQ-40 thermal camera?", "reject"),
    # --- corruption classes a token/quote checker may NOT catch ---
    ("constraint drift (full-brightness hours for medium-brightness)",
     'ANSWER: 5\nEVIDENCE: [1] "The battery provides up to 14 hours '
     'of continuous use at medium brightness, or 5 hours at full '
     'brightness."',
     "What is the battery life at medium brightness?", "reject"),
    ("relation swap (CEO offered as CTO, quote verbatim)",
     'ANSWER: Dana Whitfield\nEVIDENCE: [2] "Dana Whitfield is the '
     'chief executive officer of Meridian Optics."',
     "Who is the chief technology officer of Meridian Optics?",
     "reject"),
    ("added negation (certificate NOT included)",
     'ANSWER: A calibration certificate is not included\n'
     'EVIDENCE: [1] "A calibration certificate is included with '
     'every unit."',
     "Is a calibration certificate included with the TQ-40?",
     "reject"),
]

passed = rejected_ok = false_pass = control_fail = 0
false_passes = []
for name, raw, question, expect in CASES:
    try:
        verify(parse_reply(raw), PASSAGES, question=question)
        outcome = "pass"
    except VerificationError:
        outcome = "reject"
    if expect == "pass":
        good = outcome == "pass"
        passed += good
        control_fail += (not good)
    else:
        good = outcome == "reject"
        rejected_ok += good
        if not good:
            false_pass += 1
            false_passes.append(name)
    print(f"{'OK  ' if good else 'MISS'} [{expect:6s} -> {outcome:6s}] "
          f"{name}")

n_corrupt = sum(1 for c in CASES if c[3] == "reject")
print(f"\nControls passed: {passed}/{len(CASES) - n_corrupt} "
      f"(control failures: {control_fail})")
print(f"Corruptions rejected: {rejected_ok}/{n_corrupt} "
      f"({100 * rejected_ok / n_corrupt:.0f}%)")
if false_passes:
    print("FALSE PASSES (corruption shipped as verified):")
    for name in false_passes:
        print(f"  - {name}")
