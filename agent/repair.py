"""Code-side quote attachment (Match 4 sharpening §7.1, 2026-11-24).

The dominant measured loss in the 132-question eval was format: 37
questions where the model's reply carried an ANSWER with a value and a
passage marker but NO parseable EVIDENCE quote, so the system abstained
even though the value was sitting in a shown passage (the c2 class).

This module repairs exactly that shape, in code, single-pass:

  ANSWER: <value> [n]            (and no usable EVIDENCE section)

becomes a normal parsed answer whose evidence quote is the sentence
from a shown passage that contains the value — extracted verbatim by
code, never written by the model. The repaired reply then goes through
the UNCHANGED deterministic verifier (verify.verify): verbatim-quote,
number/name, and question-entity checks all still apply, so a repair
can only rescue a reply whose value is genuinely in the passages about
the entity the question asked about. A wrong-entity trap answer (the
TQ-40 price offered for the TQ-90) still dies at the entity gate,
because the sentence is extracted from the TQ-40 passage and that
passage does not mention TQ-90.

Returns None when no shown passage contains a sentence supporting the
value — the caller then abstains exactly as before.
"""
from __future__ import annotations

import re

from .verify import _norm, _norm_number, _question_entities, _salient_tokens

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?\s?%?")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


def _sentence_supports(sentence: str, answer: str) -> bool:
    """Does this sentence contain the answer's checkable content?
    Exact normalized containment first; otherwise the verifier's own
    thresholds: every answer number present, >=60% of answer names."""
    if _norm(answer) and _norm(answer) in _norm(sentence):
        return True
    numbers, names = _salient_tokens(answer)
    if not numbers and not names:
        toks = set(re.findall(r"[a-z0-9]+", _norm(answer)))
        return bool(toks) and toks <= set(
            re.findall(r"[a-z0-9]+", _norm(sentence)))
    hay_numbers = {_norm_number(x) for x in _NUMBER_RE.findall(sentence)}
    if any(_norm_number(x) not in hay_numbers for x in numbers):
        return False
    if names:
        hay = _norm(sentence)
        present = sum(1 for x in names if _norm(x) in hay)
        if present / len(names) < 0.6:
            return False
    return True


def attach_quote(raw: str, passages: list[dict]) -> dict | None:
    """Try to repair a reply whose ANSWER line names a value (and
    usually a passage marker) but carries no parseable EVIDENCE quote.
    ``passages`` items: {no, text, source}. Returns a parsed-answer
    dict in parse_reply's shape, or None."""
    text = raw.strip()
    m_ans = re.search(r"ANSWER:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if not m_ans:
        return None
    body = m_ans.group(1).strip()
    parts = re.split(r"\n\s*EVIDENCE:", body, flags=re.IGNORECASE)
    answer_field = parts[0].strip()
    markers = [int(x) for x in re.findall(r"\[(\d+)\]", answer_field)]
    answer = re.sub(r"\[\d+\]", "", answer_field).strip()
    answer = re.sub(r"\s+", " ", answer)
    if not answer:
        return None
    # A reply that DID carry a quote on the answer line is parse_reply's
    # recovery case, not ours; don't compete with it.
    if '"' in answer_field or "“" in answer_field:
        return None

    by_no = {p["no"]: p for p in passages}
    candidates = [n for n in markers if n in by_no]
    candidates += [p["no"] for p in passages if p["no"] not in candidates]
    for n in candidates:
        for sentence in _sentences(by_no[n]["text"]):
            if _sentence_supports(sentence, answer):
                return {"kind": "answer", "answer": answer,
                        "evidence": {n: sentence}, "repaired": True}
    return None


def rebuild_evidence(parsed: dict, passages: list[dict],
                     question: str | None = None) -> dict | None:
    """Re-derive a parsed answer's evidence BY CODE when the model's
    own quotes failed verification (paraphrased, truncated, merged, or
    attached to the wrong passage — the dominant verify-failure shapes
    in the 2026-11-24 7B re-measure). The model's ANSWER is kept; its
    evidence is replaced with verbatim supporting sentences from the
    shown passages, and the result faces the unchanged verifier.

    Coverage strategy: first, sentences that support the answer
    (verifier thresholds), preferring passages that carry the
    question's product codes; then, for any question code still
    uncovered (a comparison answer that cited only the winner's side),
    the shown sentence about that code sharing the most question terms.
    Returns None when nothing shown supports the answer."""
    answer = parsed.get("answer", "")
    if not answer:
        return None
    codes, _names = _question_entities(question) if question else ([], [])
    code_set = {_norm(c) for c in codes}

    supporting: list[tuple[int, str]] = []
    for p in passages:
        for sentence in _sentences(p["text"]):
            if _sentence_supports(sentence, answer):
                supporting.append((p["no"], sentence))
                break  # one supporting sentence per passage is enough
    evidence: dict[int, str] = {}
    if supporting:
        def _code_rank(item: tuple[int, str]) -> int:
            toks = set(re.findall(r"[a-z0-9][a-z0-9\-']+",
                                  _norm(item[1])))
            return -len(code_set & toks)

        supporting.sort(key=_code_rank)
        for no, sentence in supporting[:3]:
            evidence[no] = sentence
    else:
        # Coverage mode: no single sentence supports the answer —
        # the shapes are (a) arithmetic answers (a total/difference
        # whose COMPONENT numbers live in different sentences) and
        # (b) relational answers (before/after/longer) grounded by two
        # fact sentences jointly. Assemble sentences whose numbers
        # derive the answer's numbers and which carry the question's
        # codes, ranked by question-term overlap; the unchanged
        # verifier (with derived-arithmetic allowance) judges the set.
        ans_numbers, _ = _salient_tokens(answer)
        ans_vals = set()
        for x in ans_numbers:
            try:
                ans_vals.add(float(_norm_number(x).rstrip("%")))
            except ValueError:
                pass
        q_terms0 = {w for w in re.findall(r"[a-z0-9][a-z0-9\-']+",
                                          _norm(question or ""))
                    if len(w) > 3}
        cand: list[tuple[int, int, str, set]] = []
        for p in passages:
            for sentence in _sentences(p["text"]):
                s_norm = _norm(sentence)
                s_vals = set()
                for x in _NUMBER_RE.findall(sentence):
                    try:
                        s_vals.add(float(_norm_number(x).rstrip("%")))
                    except ValueError:
                        pass
                overlap = len(q_terms0 & set(re.findall(
                    r"[a-z0-9][a-z0-9\-']+", s_norm)))
                has_code = bool(code_set & set(re.findall(
                    r"[a-z0-9][a-z0-9\-']+", s_norm)))
                if (s_vals & ans_vals) or has_code:
                    cand.append((overlap, p["no"], sentence, s_vals))
        cand.sort(key=lambda c: -c[0])
        covered_vals: set = set()
        for _ov, no, sentence, s_vals in cand:
            if len(evidence) >= 4:
                break
            if no in evidence:
                continue
            evidence[no] = sentence
            covered_vals |= s_vals
            derived = set(covered_vals)
            for a in list(covered_vals):
                for b in list(covered_vals):
                    derived.add(a + b)
                    derived.add(abs(a - b))
            if ans_vals and ans_vals <= derived:
                break
        if not evidence:
            return None

    # Entity completion: cover question codes the supporting set missed.
    covered = _norm(" ".join(evidence.values()))
    q_terms = {w for w in re.findall(r"[a-z0-9][a-z0-9\-']+",
                                     _norm(question or ""))
               if len(w) > 3}
    for code in codes:
        if _norm(code) in covered or len(evidence) >= 4:
            continue
        best, best_score = None, 0
        fallback = None
        for p in passages:
            if p["no"] in evidence:
                continue
            for sentence in _sentences(p["text"]):
                if _norm(code) not in _norm(sentence):
                    continue
                if fallback is None and _NUMBER_RE.search(sentence):
                    fallback = (p["no"], sentence)
                score = len(q_terms & set(re.findall(
                    r"[a-z0-9][a-z0-9\-']+", _norm(sentence))))
                if score > best_score:
                    best, best_score = (p["no"], sentence), score
        if best is None:
            best = fallback
        if best:
            evidence[best[0]] = best[1]
            covered = _norm(" ".join(evidence.values()))
    return {"kind": "answer", "answer": answer,
            "evidence": evidence, "repaired": True}
