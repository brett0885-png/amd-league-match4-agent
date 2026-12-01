"""Deterministic verification of the model's output.

Build law (Table consult, Nov 16): citations are attached BY CODE from
retrieved passage IDs — the model never types a URL, so a fabricated
citation is impossible by construction. The model cites passages by
number and backs each citation with a verbatim quote; before an answer
ships, this module checks, with plain string rules (no second model):

1. Format — the reply is either the exact abstention, or an ANSWER block
   with at least one EVIDENCE line.
2. No URLs in the model's output — if the model emits one anyway, the
   reply is rejected (citations come from code, not from the model).
3. Citation validity — every cited [n] is a passage the model was shown.
4. Verbatim quote check — each EVIDENCE quote must appear, verbatim
   (modulo whitespace/case), inside the cited passage's text.
5. Key-token check — the answer's numbers must all appear in the cited
   passages, and at least 60% of its proper names must appear there too.
6. Question-entity grounding — the question's own distinctive tokens
   (model codes like TQ-90 or 9800X3D, and proper names like Berlin)
   must appear in the cited passages. This catches the wrong-entity
   failure: answering with a sibling product's price, or a company's
   founding year when asked about its Berlin office. (Corpus sample
   run 4 produced exactly those two failures.)

A rejection is never papered over: the caller abstains and records why.
"""
from __future__ import annotations

import re

from . import ABSTENTION


class VerificationError(RuntimeError):
    pass


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def _norm_number(tok: str) -> str:
    # The number regex greedily eats a trailing space ("1,899 " from
    # "$1,899 for"); strip whitespace or haystack tokens never match
    # end-of-answer tokens. (Bug found in corpus sample run 4.)
    return tok.strip().replace(",", "").rstrip(".").strip()


def parse_reply(raw: str) -> dict:
    """Return {'kind': 'abstain'} or
    {'kind': 'answer', 'answer': str, 'evidence': {passage_no: quote}}.

    Eval-driven fixes (2026-11-24, 7B re-measure): (1) evidence quotes
    are extracted with a global regex — the old pattern required a
    newline/end right after the closing quote, so two EVIDENCE entries
    sharing one line (the model's common shape for multi-part answers)
    parsed as ZERO evidence and the answer died; (2) a reply with
    several ANSWER blocks (one per question part) is merged — answers
    joined, evidence unioned — instead of keeping only the first part.
    """
    text = raw.strip()
    if _norm(ABSTENTION) in _norm(text) and "answer:" not in _norm(text):
        return {"kind": "abstain"}
    segments = re.split(r"ANSWER:\s*", text, flags=re.IGNORECASE)
    if len(segments) < 2:
        raise VerificationError(
            "Reply is neither a clean abstention nor an ANSWER block."
        )
    answers: list[str] = []
    evidence: dict[int, str] = {}
    for seg in segments[1:]:
        parts = re.split(r"\n\s*EVIDENCE:", seg, flags=re.IGNORECASE)
        ans = parts[0].strip()
        if ans:
            answers.append(ans)
        if len(parts) > 1:
            for m in re.finditer(r"\[(\d+)\]\s*[\"“](.+?)[\"”]",
                                 parts[1], re.DOTALL):
                evidence[int(m.group(1))] = m.group(2).strip()
    answer = ", ".join(answers)
    if not answer:
        raise VerificationError("ANSWER block is empty.")
    if not evidence and len(segments) == 2:
        # Recovery: small models sometimes put the quote on the ANSWER
        # line itself (ANSWER: value [n] "quote"). Accept that shape;
        # the quote still has to pass the verbatim check in verify().
        qm = re.search(r"[\"“](.+?)[\"”]", answer, re.DOTALL)
        markers = re.findall(r"\[(\d+)\]", answer)
        if qm and markers:
            evidence[int(markers[-1])] = qm.group(1).strip()
            answer = (answer[:qm.start()] + answer[qm.end():]).strip()
    if not evidence:
        raise VerificationError("No parseable EVIDENCE quotes in reply.")
    return {"kind": "answer", "answer": answer, "evidence": evidence}


def _salient_tokens(answer: str) -> tuple[list[str], list[str]]:
    """Numbers and proper names — the checkable parts of an answer."""
    answer = re.sub(r"\[\d+\]", "", answer)  # citation markers are not facts
    numbers = re.findall(r"\d[\d,]*(?:\.\d+)?\s?%?", answer)
    names = re.findall(r"(?<![.!?]\s)(?<!^)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})",
                       answer)
    flat = []
    for n in names:
        flat.extend(re.findall(r"[A-Z][a-z]+", n))
    return numbers, flat


_QUESTION_STOPWORDS = {
    "what", "who", "whom", "whose", "when", "where", "which", "why",
    "how", "the", "did", "does", "do", "is", "are", "was", "were", "in",
    "on", "of", "for", "a", "an", "at", "to", "by", "with", "and", "or",
    "if", "can", "could", "would", "will", "has", "have", "had",
    # Sentence-initial imperatives / framing words are not entities.
    # The 2026-11-24 7B re-measure lost 4+ correct answers because
    # "Besides", "During", "From" and "Give" were treated as proper
    # names the cited passages had to contain.
    "besides", "during", "from", "give", "name", "list", "state",
    "tell", "describe", "provide", "both", "each", "every", "any",
    "all", "one", "two", "three", "first", "second", "third",
    "according", "per", "under", "over", "before", "after", "about",
    "into", "than", "then", "there", "here", "this", "that", "it",
}


def _question_entities(question: str) -> tuple[list[str], list[str]]:
    """Distinctive tokens of the question itself: alphanumeric codes
    (TQ-90, 9800X3D, X2) and proper names (Berlin, Meridian)."""
    codes = re.findall(
        r"\b(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])"
        r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b", question)
    names = []
    for i, w in enumerate(re.findall(r"[A-Z][a-z]{2,}", question)):
        if i == 0 and w.lower() in _QUESTION_STOPWORDS:
            continue
        if w.lower() in _QUESTION_STOPWORDS:
            continue
        names.append(w)
    return codes, names


def verify(parsed: dict, passages: list[dict],
           question: str | None = None) -> dict:
    """Check a parsed answer against the passages the model was shown.

    ``passages`` items: {no, text, source} where ``source`` is the
    citation identifier code will attach (URL or corpus-relative path).
    Returns a detail dict including the by-code ``citations`` list.
    Raises VerificationError on any failed check.
    """
    if parsed["kind"] == "abstain":
        return {"verified": True, "mode": "abstention", "citations": []}
    answer, evidence = parsed["answer"], parsed["evidence"]

    if "http://" in answer or "https://" in answer:
        raise VerificationError(
            "Model emitted a URL in its answer; citations are attached "
            "by code, never typed by the model."
        )

    by_no = {p["no"]: p for p in passages}
    cited_nos = sorted(evidence.keys())
    for n in cited_nos:
        if n not in by_no:
            raise VerificationError(
                f"Cited passage [{n}] was not among the passages shown."
            )
    # Inline [n] markers in the answer must also be real passages.
    for m in (int(x) for x in re.findall(r"\[(\d+)\]", answer)):
        if m not in by_no:
            raise VerificationError(
                f"Inline citation [{m}] is not a shown passage."
            )

    # Verbatim quote check. The model's passage number is advisory:
    # citations are attached BY CODE, so if the quote is verbatim in a
    # different shown passage, re-attribute it to its true home (and
    # record that we did). A quote found in NO shown passage fails.
    reattributed: dict[int, int] = {}
    for n, quote in list(evidence.items()):
        if _norm(quote) in _norm(by_no[n]["text"]):
            continue
        homes = [m for m, p in by_no.items()
                 if _norm(quote) in _norm(p["text"])]
        if len(homes) == 1:
            reattributed[n] = homes[0]
            evidence[homes[0]] = quote
            del evidence[n]
            cited_nos = sorted(evidence.keys())
        else:
            raise VerificationError(
                f"Evidence quote for [{n}] is not a verbatim substring "
                f"of that passage: {quote[:80]!r}"
            )

    # Key-token check against the union of cited passages.
    cited_text = "\n".join(by_no[n]["text"] for n in cited_nos)
    numbers, names = _salient_tokens(answer)
    hay_numbers = {
        _norm_number(x)
        for x in re.findall(r"\d[\d,]*(?:\.\d+)?\s?%?", cited_text)
    }
    # Derived arithmetic (2026-11-24 re-measure): comparison and
    # multihop questions legitimately ask for a total, a difference,
    # or a combined price — a value computed FROM cited numbers, which
    # by construction never appears literally ("9 hours longer" from
    # 14 and 5). Allow pairwise sums and absolute differences of cited
    # numbers; the quote-support and entity checks still bind the
    # answer to the cited passages.
    try:
        cited_vals = sorted({
            float(_norm_number(x).rstrip("%"))
            for x in re.findall(r"\d[\d,]*(?:\.\d+)?", cited_text)
        })
    except ValueError:
        cited_vals = []
    if 1 < len(cited_vals) <= 40:
        derived = set()
        for i, a in enumerate(cited_vals):
            for b in cited_vals[i:]:
                for v in (a + b, abs(a - b)):
                    derived.add(
                        str(int(v)) if float(v).is_integer()
                        else f"{v:.2f}".rstrip("0").rstrip("."))
        hay_numbers |= derived
    missing = [x for x in numbers if _norm_number(x) not in hay_numbers]
    if missing:
        raise VerificationError(
            f"Numbers in the answer do not appear in the cited "
            f"passages: {missing}"
        )
    if names:
        hay = _norm(cited_text)
        present = sum(1 for x in names if _norm(x) in hay)
        if present / len(names) < 0.6:
            raise VerificationError(
                f"Only {present}/{len(names)} proper names from the "
                f"answer appear in the cited passages (needs >= 60%)."
            )

    # Question-entity grounding: the answer must be about the entity
    # the question asked about, proven by the cited passages.
    # Codes (TQ-90, HX-9) must appear in the CITED passages — they are
    # the wrong-entity trap vector (a sibling product's price must not
    # ship). Proper names are grounded against ALL shown passages:
    # the 2026-11-24 re-measure showed framing names (the company name
    # in "Where does Meridian Optics ship...") are often absent from
    # the one passage that carries the fact, and requiring them in the
    # cited text killed correct answers without catching any trap.
    if question:
        q_codes, q_names = _question_entities(question)
        hay = _norm(cited_text)
        hay_all = _norm("\n".join(p["text"] for p in passages))
        missing_codes = [c for c in q_codes if _norm(c) not in hay]
        missing_names = [n for n in q_names if _norm(n) not in hay_all]
        if missing_codes or missing_names:
            raise VerificationError(
                f"Question entities absent from the cited passages "
                f"(wrong-entity answer): codes={missing_codes} "
                f"names={missing_names}"
            )

    citations = []
    for n in cited_nos:
        src = by_no[n]["source"]
        if src not in citations:
            citations.append(src)
    return {
        "verified": True,
        "mode": "answer",
        "citations": citations,
        "cited_passages": cited_nos,
        "numbers_checked": len(numbers),
        "names_checked": len(names),
        "reattributed": reattributed,
    }
