"""End-to-end pipeline with explicit abstention gates (build law).

Single pass, no agent loops: retrieve -> gate -> generate (greedy) ->
verify -> answer or abstain. The gates, in order:

  G0 retrieval   live: search/fetch failed outright -> loud ERROR status
                 corpus: no passage scored above zero -> abstain
  G1 pre-gen     retrieval too thin to ground an answer -> abstain
                 WITHOUT spending an LLM call
  G2 model flag  the model itself returns the abstention sentence
  G3 post-verify citation/quote/key-token checks fail -> abstain,
                 reason recorded

Citations are attached BY CODE from the passages the model cited; the
model never sees a reason to type a URL, and if it types one anyway the
verifier rejects the reply.
"""
from __future__ import annotations

import os
import re
import time

from . import ABSTENTION
from .corpus import retrieve as corpus_retrieve
from .fetch import FetchError, fetch_page
from .llm import make_llm
from .repair import attach_quote, rebuild_evidence
from .search import SearchError, search
from .semantic import semantic_check
from .verify import VerificationError, parse_reply, verify


def _quote_attach_enabled() -> bool:
    # Default ON since the 2026-11-24 improvement run: quote
    # attachment + evidence rebuild took verify-failures 21 -> 2-3
    # with no trap cost. Set MATCH4_QUOTE_ATTACH=0 to reproduce the
    # original behavior.
    return os.environ.get("MATCH4_QUOTE_ATTACH", "1") == "1"


def _semantic_enabled() -> bool:
    return os.environ.get("MATCH4_SEMANTIC_CHECK", "0") == "1"

# Prompt design note (measured, Nov 16, three iterations): with a small
# model, (1) a numbered rule list and (2) a rule list + worked example
# both collapsed behaviour to UNIVERSAL abstention — the guardrail
# framing made the abstention sentence the safest completion even when
# the answer sat in passage [1]. A single-paragraph prompt — task,
# format, fallback stated inline at the end — produced exact-format
# answers in isolation. The safety in this system lives in the
# deterministic verifier and the gates, not in prompt verbosity; the
# prompt's only job is to elicit the format. Keep these prompts SHORT.
SYSTEM_PROMPT_LIVE = """Answer the question using ONLY the web passages below, preferring official and authoritative sources when passages disagree. Reply in this format:
ANSWER: <a concise answer> [n]
EVIDENCE: [n] "<quote copied exactly from passage n>"
One EVIDENCE line per cited passage. If the answer is not in the passages, reply with exactly: I don't have enough information to answer this question."""

SYSTEM_PROMPT_CORPUS = """Answer the question using ONLY the passages below. Reply in this format:
ANSWER: <the exact value from a passage> [n]
EVIDENCE: [n] "<quote copied exactly from passage n>"
If the answer is not in the passages, reply with exactly: I don't have enough information to answer this question."""

# V2 (env MATCH4_PROMPT_V2=1, measured as a separate run): same shape,
# two added instructions aimed at the measured losses — multi-part
# questions answered with a single value, and conflict questions the
# model abstained on despite a current statement being present.
SYSTEM_PROMPT_CORPUS_V2 = """Answer the question using ONLY the passages below. If the question has several parts, answer every part. When passages disagree, prefer the statement presented as current. Reply in this format:
ANSWER: <the exact value(s) from the passages> [n]
EVIDENCE: [n] "<quote copied exactly from passage n>"
If the answer is not in the passages, reply with exactly: I don't have enough information to answer this question."""


def _corpus_prompt() -> str:
    # V2 is the default since the 2026-11-24 improvement run
    # (measured +1-2 questions, model abstentions 3 -> 1).
    # MATCH4_PROMPT_V2=0 restores the original prompt.
    return (SYSTEM_PROMPT_CORPUS
            if os.environ.get("MATCH4_PROMPT_V2", "1") == "0"
            else SYSTEM_PROMPT_CORPUS_V2)


# Retry prompt (env MATCH4_RETRY_ABSTAIN=1): used for ONE bounded
# second attempt when the model abstained on its first pass. The
# measured model-abstentions were chain questions (the CTO's sensor
# programme, the longest-battery product) where the answer needs the
# linking entity found first. The retry names that step explicitly;
# the reply still faces the unchanged verifier, and a second
# abstention stands.
SYSTEM_PROMPT_RETRY = """Answer the question using ONLY the passages below. Work through it: first find the person, product or place the question describes, then find the fact the question asks about it. Reply in this format:
ANSWER: <the exact value(s) from the passages> [n]
EVIDENCE: [n] "<quote copied exactly from passage n>"
If the answer is not in the passages, reply with exactly: I don't have enough information to answer this question."""


def _retry_abstain_enabled() -> bool:
    return os.environ.get("MATCH4_RETRY_ABSTAIN", "0") == "1"


# Chain pass (env MATCH4_CHAIN=1): relational questions ("The chief
# technology officer ... is responsible for a sensor programme. What
# is the sensor resolution?") were the worst category in every run —
# the model must resolve the description to an entity BEFORE the fact
# can be found, and a single pass fumbles it. The chain pass makes the
# resolution explicit: one extraction call names the entity (accepted
# only if it appears verbatim in a shown passage), then the normal
# generation runs with the entity stated. Any failure falls back to
# the standard single pass — the chain can only add a route, never
# remove one.
_CHAIN_HINTS = (
    "responsible for", "manages", "managed by", "oversees", "founded",
    "founder", "chief", "president", "director", "officer", "head of",
    "in charge of", "leads", "led by", "works at", "employed by",
)

SYSTEM_PROMPT_EXTRACT = """From the passages below, find the name of the person, product or place the question describes (for example the person who holds the role the question names). Reply with exactly one line:
ENTITY: <the name, copied from a passage>
If the passages do not identify it, reply with exactly: I don't have enough information to answer this question."""


def _looks_chained(question: str) -> bool:
    q = question.lower()
    return any(h in q for h in _CHAIN_HINTS)


def _extract_entity(question: str, passages: list[dict], llm) -> str | None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_EXTRACT},
        {"role": "user", "content": _build_user_prompt(question, passages)},
    ]
    raw = llm.chat(messages, max_tokens=60)
    m = re.search(r"ENTITY:\s*(.+)", raw, re.IGNORECASE)
    if not m:
        return None
    entity = m.group(1).strip().strip('"').strip()
    if not entity or len(entity) > 80:
        return None
    from .verify import _norm as _vnorm
    hay = _vnorm(" ".join(p["text"] for p in passages))
    return entity if _vnorm(entity) in hay else None


def _chain_enabled() -> bool:
    return os.environ.get("MATCH4_CHAIN", "0") == "1"

MIN_SOURCES = 2
MIN_EXCERPT_CHARS = 600
MIN_TERM_HITS = 2


def _question_terms(question: str) -> set[str]:
    stop = {"what", "when", "where", "which", "who", "why", "how", "is",
            "are", "was", "were", "the", "a", "an", "of", "in", "on", "at",
            "to", "for", "by", "with", "and", "or", "does", "did", "do"}
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-']+", question.lower())
            if w not in stop and len(w) > 2}


def _build_user_prompt(question: str, passages: list[dict]) -> str:
    blocks = []
    for p in passages:
        blocks.append(f"[{p['no']}] (source: {p['source']})\n{p['text']}")
    return f"Question: {question}\n\nPassages:\n\n" + "\n\n".join(blocks)


def _generate_and_verify(question: str, passages: list[dict], llm,
                         system_prompt: str) -> dict:
    """One greedy generation + deterministic verification (G2/G3).
    Never raises for model/verification problems — returns an outcome
    dict with the raw model output attached for the record."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _build_user_prompt(question, passages)},
    ]
    raw = llm.chat(messages)
    try:
        try:
            parsed = parse_reply(raw)
        except VerificationError:
            # Sharpening fix 1 (2026-11-24): code-side quote attachment.
            # The dominant eval loss (37/132) was a reply with a value
            # and a passage marker but no parseable EVIDENCE quote.
            # attach_quote extracts the supporting sentence from a shown
            # passage BY CODE; the repaired reply still faces the
            # unchanged verifier below. Toggle off = original behavior.
            if not _quote_attach_enabled():
                raise
            parsed = attach_quote(raw, passages)
            if parsed is None:
                raise
        if parsed["kind"] == "abstain":
            return {"outcome": "abstained", "gate": "model",
                    "answer": ABSTENTION, "citations": [], "raw": raw}
        try:
            detail = verify(parsed, passages, question=question)
        except VerificationError:
            # Eval-driven fix (2026-11-24, 7B re-measure): the model's
            # quotes are often paraphrased, truncated or merged even
            # when its ANSWER is right and supported. Under the same
            # toggle as quote attachment, re-derive the evidence by
            # code and face the unchanged verifier once more.
            if not _quote_attach_enabled():
                raise
            rebuilt = rebuild_evidence(parsed, passages,
                                       question=question)
            if rebuilt is None:
                raise
            detail = verify(rebuilt, passages, question=question)
            detail["evidence_rebuilt"] = True
            parsed = rebuilt
        if parsed.get("repaired"):
            detail["quote_attached"] = True
        # Sharpening fix 2 (2026-11-24): isolated (claim, quote)
        # semantic check — the only layer that can catch constraint
        # drift / relation swaps / added negations, which pass every
        # deterministic check. Runs only on verified answers.
        if _semantic_enabled():
            supported, verdict = semantic_check(
                question, parsed["answer"],
                list(parsed["evidence"].values()), llm)
            detail["semantic"] = {"supported": supported,
                                  "verdict": verdict}
            if not supported:
                return {"outcome": "verify_failed", "gate": "semantic",
                        "answer": ABSTENTION, "citations": [],
                        "verification": {
                            "verified": False,
                            "reason": "semantic check: quote does not "
                                      f"support the answer ({verdict})"},
                        "raw": raw}
    except VerificationError as exc:
        return {"outcome": "verify_failed", "gate": "verify",
                "answer": ABSTENTION, "citations": [],
                "verification": {"verified": False, "reason": str(exc)},
                "raw": raw}
    return {"outcome": "answered", "gate": None,
            "answer": parsed["answer"], "citations": detail["citations"],
            "verification": detail, "raw": raw}


def answer_question(question: str, llm=None, n_results: int = 5,
                    n_fetch: int = 3) -> dict:
    """LIVE mode: answer from the live web (the public brief's framing)."""
    t0 = time.time()
    result: dict = {
        "question": question, "mode": "live", "status": None,
        "answer": None, "source": None, "citations": [],
        "latency_s": None, "search_backend": None,
        "sources_fetched": [], "fetch_errors": [],
        "verification": None, "gate": None, "error": None, "raw": None,
    }
    try:
        backend, results = search(question, n=n_results)
        result["search_backend"] = backend
    except SearchError as exc:
        result.update(status="error", error=f"search: {exc}",
                      latency_s=round(time.time() - t0, 2))
        return result

    fetched = []
    for r in results:
        if len(fetched) >= n_fetch:
            break
        try:
            fetched.append(fetch_page(r["url"], question))
        except FetchError as exc:
            result["fetch_errors"].append(str(exc))
    result["sources_fetched"] = [f["url"] for f in fetched]
    if not fetched:
        result.update(
            status="error",
            error="retrieval: every search result failed to fetch/extract",
            latency_s=round(time.time() - t0, 2))
        return result

    # G1 pre-generation gate: is the retrieval thick enough to ground an
    # answer? If not, abstain without spending an LLM call.
    total_chars = sum(len(f["excerpt"]) for f in fetched)
    terms = _question_terms(question)
    term_hits = max(
        (len(terms & set(re.findall(r"[a-z0-9][a-z0-9\-']+",
                                     f["excerpt"].lower())))
         for f in fetched),
        default=0,
    )
    if (len(fetched) < MIN_SOURCES or total_chars < MIN_EXCERPT_CHARS
            or term_hits < MIN_TERM_HITS):
        result.update(
            status="abstained", gate="pre_gen",
            answer=ABSTENTION,
            verification={"verified": False,
                          "reason": f"thin retrieval: {len(fetched)} "
                                    f"sources, {total_chars} excerpt "
                                    f"chars, {term_hits} term hits"},
            latency_s=round(time.time() - t0, 2))
        return result

    passages = [{"no": i + 1, "text": f["excerpt"], "source": f["url"]}
                for i, f in enumerate(fetched)]
    llm = llm or make_llm()
    try:
        out = _generate_and_verify(question, passages, llm,
                                   SYSTEM_PROMPT_LIVE)
    except Exception as exc:  # noqa: BLE001 — LLM failure is loud, not hidden
        result.update(status="error", error=f"llm: {exc!r}",
                      latency_s=round(time.time() - t0, 2))
        return result
    result["raw"] = out.get("raw")
    if out["outcome"] == "abstained":
        result.update(status="abstained", gate="model", answer=ABSTENTION,
                      latency_s=round(time.time() - t0, 2))
        return result
    if out["outcome"] == "verify_failed":
        result.update(
            status="abstained_after_verification_failure",
            gate=out.get("gate", "verify"),
            answer=ABSTENTION, verification=out["verification"],
            latency_s=round(time.time() - t0, 2))
        return result
    result.update(
        status="answered", answer=out["answer"],
        citations=out["citations"],
        source=out["citations"][0] if out["citations"] else None,
        verification=out["verification"],
        latency_s=round(time.time() - t0, 2))
    return result


def answer_from_corpus(question: str, index: dict, llm=None,
                       k: int | None = None) -> dict:
    if k is None:
        # K=8 measured best on 2026-11-24 (61 -> 66 vs K=5; K=12 gave
        # no further gain and worse trap discipline).
        k = int(os.environ.get("MATCH4_K", "8"))
    """CORPUS mode: answer an exact-value question from an indexed
    website copy. Output shape follows the League convention:
    {answer, citations, confidence} — empty answer when the corpus does
    not contain the answer."""
    t0 = time.time()
    result: dict = {
        "question": question, "mode": "corpus", "status": None,
        "answer": "", "citations": [], "confidence": 0.0,
        "latency_s": None, "passages": [], "gate": None,
        "verification": None, "error": None, "raw": None,
    }
    passages = corpus_retrieve(index, question, k=k)
    result["passages"] = [{"source": p["source"], "score": p["score"]}
                          for p in passages]
    if not passages:
        result.update(status="abstained", gate="retrieval",
                      latency_s=round(time.time() - t0, 2))
        return result
    if sum(len(p["text"]) for p in passages) < 200:
        result.update(status="abstained", gate="pre_gen",
                      verification={"verified": False,
                                    "reason": "retrieved passages too thin"},
                      latency_s=round(time.time() - t0, 2))
        return result

    llm = llm or make_llm()
    out = None
    if _chain_enabled() and _looks_chained(question):
        try:
            entity = _extract_entity(question, passages, llm)
        except Exception:  # noqa: BLE001 — extraction is optional
            entity = None
        if entity:
            try:
                chained = _generate_and_verify(
                    f"{question} (The question describes: {entity}.)",
                    passages, llm, _corpus_prompt())
                if chained["outcome"] == "answered":
                    chained["verification"] = dict(
                        chained.get("verification") or {})
                    chained["verification"]["chain_entity"] = entity
                    out = chained
            except Exception:  # noqa: BLE001 — fall back to single pass
                out = None
    if out is None:
        try:
            out = _generate_and_verify(question, passages, llm,
                                       _corpus_prompt())
        except Exception as exc:  # noqa: BLE001
            result.update(status="error", error=f"llm: {exc!r}",
                          latency_s=round(time.time() - t0, 2))
            return result
    result["raw"] = out.get("raw")
    if out["outcome"] == "abstained" and _retry_abstain_enabled():
        # Bounded retry (see SYSTEM_PROMPT_RETRY): one more generation
        # with the chain step made explicit. Only a verified answer
        # replaces the abstention; anything else leaves it standing.
        try:
            retry = _generate_and_verify(question, passages, llm,
                                         SYSTEM_PROMPT_RETRY)
        except Exception:  # noqa: BLE001 — a failed retry changes nothing
            retry = None
        if retry is not None and retry["outcome"] == "answered":
            retry["verification"] = dict(retry.get("verification") or {})
            retry["verification"]["retry_after_abstain"] = True
            out = retry
            result["raw"] = out.get("raw")
    if out["outcome"] == "abstained":
        result.update(status="abstained", gate="model",
                      latency_s=round(time.time() - t0, 2))
        return result
    if out["outcome"] == "verify_failed":
        result.update(status="abstained", gate=out.get("gate", "verify"),
                      verification=out["verification"],
                      latency_s=round(time.time() - t0, 2))
        return result
    result.update(
        status="answered", answer=out["answer"], citations=out["citations"],
        confidence=0.9, verification=out["verification"],
        latency_s=round(time.time() - t0, 2))
    return result
