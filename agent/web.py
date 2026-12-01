"""Shared HTTP transport for search and page fetching.

Search engines fingerprint non-browser clients: from this network,
DuckDuckGo answers a plain `requests` call with an HTTP 202 challenge
page and no results, while a browser-impersonating client gets the real
results. So all web traffic goes through curl_cffi (Chrome TLS/HTTP2
impersonation) when available, falling back to plain requests.
"""
from __future__ import annotations

try:
    from curl_cffi import requests as _creq

    _HAVE_CFFI = True
except Exception:  # noqa: BLE001
    _creq = None
    _HAVE_CFFI = False

import requests as _rq

UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


class HttpResponse:
    def __init__(self, status: int, headers: dict, content: bytes):
        self.status = status
        self.headers = headers
        self.content = content

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")


def get(url: str, params: dict | None = None, timeout: int = 15) -> HttpResponse:
    if _HAVE_CFFI:
        r = _creq.get(url, params=params, impersonate="chrome",
                      timeout=timeout)
        return HttpResponse(r.status_code, dict(r.headers), r.content)
    r = _rq.get(url, params=params, headers={"User-Agent": UA},
                timeout=timeout)
    return HttpResponse(r.status_code, dict(r.headers), r.content)
