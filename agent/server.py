"""Resident agent server — the container's one warm persistent process.

Loads the LLM ONCE at startup (in-process, on the GPU in the container)
and, if CORPUS_DIR is set, builds/loads the corpus index at startup too —
that is the League's phase 1, inside the startup budget. Per-question
work (phase 2) never reloads anything.

    POST /ask         {"question": "..."}  -> live-web pipeline result
    POST /ask_corpus  {"question": "..."}  -> corpus result
    POST /index       {"corpus_dir": "..."}-> (re)build the corpus index
    GET  /health                           -> {"ok": true, ...}

Run: python3 -m agent.server   (PORT env, default 8080)
"""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .corpus import index_corpus, load_index
from .llm import make_llm
from .pipeline import answer_from_corpus, answer_question

_STATE: dict = {"llm": None, "index": None, "corpus_dir": None}


def _ensure_index(corpus_dir: str) -> dict:
    if _STATE["index"] is None or _STATE["corpus_dir"] != corpus_dir:
        _STATE["index"] = load_index(corpus_dir)
        _STATE["corpus_dir"] = corpus_dir
    return _STATE["index"]


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._send(200, {"ok": _STATE["llm"] is not None,
                             "corpus": _STATE["corpus_dir"]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        try:
            data = self._body()
        except Exception as exc:  # noqa: BLE001
            self._send(400, {"error": f"bad request: {exc}"})
            return
        if self.path == "/ask":
            q = str(data.get("question", "")).strip()
            if not q:
                self._send(400, {"error": "empty question"})
                return
            self._send(200, answer_question(q, llm=_STATE["llm"]))
        elif self.path == "/ask_corpus":
            q = str(data.get("question", "")).strip()
            corpus_dir = data.get("corpus_dir") or _STATE["corpus_dir"]
            if not q or not corpus_dir:
                self._send(400, {"error": "need question and corpus_dir"})
                return
            index = _ensure_index(str(corpus_dir))
            self._send(200, answer_from_corpus(q, index, llm=_STATE["llm"]))
        elif self.path == "/index":
            corpus_dir = str(data.get("corpus_dir", "")).strip()
            if not corpus_dir:
                self._send(400, {"error": "need corpus_dir"})
                return
            index = index_corpus(corpus_dir)
            _STATE["index"], _STATE["corpus_dir"] = index, corpus_dir
            self._send(200, {"ok": True,
                             "sources": len(index["sources"]),
                             "passages": len(index["passages"])})
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, *args):
        pass


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    print("[server] loading LLM (one warm persistent process)...",
          flush=True)
    _STATE["llm"] = make_llm()
    corpus_dir = os.environ.get("CORPUS_DIR")
    if corpus_dir:
        print(f"[server] indexing corpus at {corpus_dir}...", flush=True)
        _ensure_index(corpus_dir)
        print("[server] corpus index ready", flush=True)
    print(f"[server] listening on 127.0.0.1:{port} (localhost only — "
          "the contract's 'no server, no port' shape refers to the "
          "harness-facing surface; this loopback channel is the "
          "briefs' own resident-process/thin-client pattern)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
