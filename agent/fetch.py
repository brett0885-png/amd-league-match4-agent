"""Fetch a web page and extract readable text.

Keeps two views of each page:
- ``full_text`` — as much of the page as we reasonably got (verifier checks
  the answer against this, so a citation can only point at text we actually
  retrieved).
- ``excerpt`` — the most question-relevant paragraphs, sized for the LLM
  prompt.
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup

from .web import get as http_get

TIMEOUT = 12
MAX_BYTES = 2_000_000
FULL_TEXT_CAP = 30_000
EXCERPT_BUDGET = 3_000

STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "the", "a", "an", "of", "in", "on", "at",
    "to", "for", "by", "with", "and", "or", "does", "did", "do", "it",
    "its", "this", "that", "from", "as", "be", "been", "has", "have",
}


class FetchError(RuntimeError):
    pass


def _terms(question: str) -> list[str]:
    words = re.findall(r"[a-z0-9][a-z0-9\-']+", question.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def _paragraphs(soup: BeautifulSoup) -> list[str]:
    for tag in soup(["script", "style", "noscript", "nav", "footer",
                     "header", "aside", "form", "iframe", "svg"]):
        tag.decompose()
    # Pick the candidate root with the most text — a fixed preference order
    # misfires on real pages (one lablab page has a stray 2-line <article>
    # card while the actual content lives in body-level divs).
    candidates = [t for t in (soup.find("article"), soup.find("main"),
                              soup.body) if t is not None]
    root = max(candidates, key=lambda t: len(t.get_text()),
               default=soup)
    paras = []
    for p in root.find_all(["p", "li", "h1", "h2", "h3", "td"]):
        text = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
        if len(text) >= 40:
            paras.append(text)
    if sum(len(t) for t in paras) < 200:
        # Fallback for JS-framework pages (e.g. Next.js) whose text lives in
        # divs, not <p> tags: use cleaned whole-body text lines instead.
        paras = []
        for line in root.get_text("\n").splitlines():
            text = re.sub(r"\s+", " ", line).strip()
            if len(text) >= 30:
                paras.append(text)
    # De-duplicate, keep order.
    seen, out = set(), []
    for t in paras:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _excerpt(paras: list[str], question: str) -> str:
    terms = _terms(question)

    def score(p: str) -> int:
        low = p.lower()
        return sum(low.count(t) for t in terms)

    ranked = sorted(range(len(paras)), key=lambda i: -score(paras[i]))
    chosen: set[int] = set()
    total = 0
    # Always include the lead paragraph(s) for context.
    for i in range(min(2, len(paras))):
        chosen.add(i)
        total += len(paras[i])
    for i in ranked:
        if total >= EXCERPT_BUDGET:
            break
        if i not in chosen:
            chosen.add(i)
            total += len(paras[i])
    return "\n".join(paras[i] for i in sorted(chosen))[:EXCERPT_BUDGET]


def fetch_page(url: str, question: str) -> dict:
    """Return {url, title, excerpt, full_text}. Raise FetchError on failure."""
    try:
        resp = http_get(url, timeout=TIMEOUT)
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        raise FetchError(f"{url}: {exc!r}") from exc
    ctype = resp.headers.get("Content-Type", resp.headers.get("content-type", ""))
    if "html" not in ctype and "text" not in ctype:
        raise FetchError(f"{url}: non-text content-type {ctype!r}")
    raw = resp.content[:MAX_BYTES]
    if not raw:
        raise FetchError(f"{url}: empty body")
    html = raw.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    paras = _paragraphs(soup)
    full_text = "\n".join(paras)[:FULL_TEXT_CAP]
    if len(full_text) < 200:
        raise FetchError(f"{url}: extracted only {len(full_text)} chars of text")
    return {
        "url": url,
        "title": title,
        "excerpt": _excerpt(paras, question),
        "full_text": full_text,
    }
