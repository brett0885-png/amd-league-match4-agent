"""Live web search with no API key and no account.

Tries several public HTML search backends in order and returns the first
backend's results that parse. If every backend fails or returns nothing,
raises SearchError — the pipeline treats that as a loud failure, never as
a cue to answer from memory.
"""
from __future__ import annotations

import base64
import urllib.parse

from bs4 import BeautifulSoup

from .web import get as http_get

TIMEOUT = 15


class SearchError(RuntimeError):
    pass


def _get(url: str, params: dict) -> BeautifulSoup:
    resp = http_get(url, params=params, timeout=TIMEOUT)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "lxml")


def _ddg_target(href: str) -> str:
    """DuckDuckGo wraps result links in a redirect with a uddg parameter."""
    parsed = urllib.parse.urlparse(href)
    qs = urllib.parse.parse_qs(parsed.query)
    if "uddg" in qs:
        return qs["uddg"][0]
    if href.startswith("//"):
        return "https:" + href
    return href


def _bing_target(href: str) -> str:
    """Bing wraps results in /ck/a redirects; the real URL is the
    base64url 'u' parameter (prefixed with 'a1')."""
    parsed = urllib.parse.urlparse(href)
    qs = urllib.parse.parse_qs(parsed.query)
    if "u" in qs:
        u = qs["u"][0]
        if u.startswith("a1"):
            try:
                padded = u[2:] + "=" * (-len(u[2:]) % 4)
                return base64.urlsafe_b64decode(padded).decode("utf-8")
            except Exception:  # noqa: BLE001 — fall through to the raw href
                pass
    return href


def _search_ddg_html(query: str, n: int) -> list[dict]:
    soup = _get("https://html.duckduckgo.com/html/", {"q": query})
    out = []
    for div in soup.select("div.result"):
        a = div.select_one("a.result__a")
        if not a:
            continue
        snippet = div.select_one("a.result__snippet")
        out.append(
            {
                "title": a.get_text(" ", strip=True),
                "url": _ddg_target(a.get("href", "")),
                "snippet": snippet.get_text(" ", strip=True) if snippet else "",
            }
        )
        if len(out) >= n:
            break
    return out


def _search_ddg_lite(query: str, n: int) -> list[dict]:
    soup = _get("https://lite.duckduckgo.com/lite/", {"q": query})
    out = []
    links = soup.select("a.result-link")
    snippets = soup.select("td.result-snippet")
    for i, a in enumerate(links):
        out.append(
            {
                "title": a.get_text(" ", strip=True),
                "url": _ddg_target(a.get("href", "")),
                "snippet": snippets[i].get_text(" ", strip=True)
                if i < len(snippets)
                else "",
            }
        )
        if len(out) >= n:
            break
    return out


def _search_bing(query: str, n: int) -> list[dict]:
    soup = _get("https://www.bing.com/search", {"q": query})
    out = []
    for li in soup.select("li.b_algo"):
        a = li.select_one("h2 a")
        if not a:
            continue
        p = li.select_one(".b_caption p")
        out.append(
            {
                "title": a.get_text(" ", strip=True),
                "url": _bing_target(a.get("href", "")),
                "snippet": p.get_text(" ", strip=True) if p else "",
            }
        )
        if len(out) >= n:
            break
    return out


_BACKENDS = [
    ("duckduckgo_html", _search_ddg_html),
    ("duckduckgo_lite", _search_ddg_lite),
    ("bing", _search_bing),
]


def search(query: str, n: int = 5) -> tuple[str, list[dict]]:
    """Return (backend_name, results). Raise SearchError if all backends fail."""
    errors = []
    for name, fn in _BACKENDS:
        try:
            results = [r for r in fn(query, n) if r["url"].startswith("http")]
            if results:
                # De-duplicate by URL, keep order.
                seen, deduped = set(), []
                for r in results:
                    if r["url"] not in seen:
                        seen.add(r["url"])
                        deduped.append(r)
                return name, deduped
            errors.append(f"{name}: 0 results")
        except Exception as exc:  # noqa: BLE001 — recorded, then next backend
            errors.append(f"{name}: {exc!r}")
    raise SearchError("All search backends failed: " + " | ".join(errors))
