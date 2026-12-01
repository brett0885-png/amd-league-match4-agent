"""Isolated (claim, quote) semantic check (Match 4 sharpening §7.2).

The deterministic verifier is blind to one class: an answer whose every
token appears verbatim in its quote but which states a DIFFERENT fact
than the question asked — constraint drift (full-brightness hours for a
medium-brightness question), relation swaps (the CEO offered as CTO),
added negations. The corruption battery measured 3/12 false passes, all
of this class; the 132-question eval shipped 19 wrong answers with the
same shape.

This is the one model layer the Table consult kept: a single, isolated,
binary check — does this quote directly support this answer to this
question? It runs ONLY on answers that already passed the deterministic
verifier, costs one short greedy generation, and fails closed (an
unparseable verdict counts as NOT SUPPORTED and is recorded verbatim).
"""
from __future__ import annotations

SYSTEM_PROMPT = """You verify whether a quote supports an answer to a question. Reply with exactly one word:
SUPPORTED — the quote directly states the fact the answer gives for that question.
NOT SUPPORTED — the quote states a different fact, a related but different one, or the opposite."""


def semantic_check(question: str, answer: str, quotes: list[str], llm,
                   ) -> tuple[bool, str]:
    """Returns (supported, raw_verdict)."""
    quote_block = "\n".join(f'"{q}"' for q in quotes)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content":
            f"Question: {question}\nAnswer: {answer}\n"
            f"Quote: {quote_block}"},
    ]
    raw = llm.chat(messages, max_tokens=8)
    verdict = raw.strip().upper()
    if verdict.startswith("NOT"):
        return False, raw.strip()
    if verdict.startswith("SUPPORTED"):
        return True, raw.strip()
    # Fail closed: anything unparseable is not support.
    return False, f"unparseable verdict: {raw.strip()!r}"
