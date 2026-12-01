"""League-style entrypoint (/app/app.py), mirroring the shared challenge
contract used by the other mini-challenges:

  Phase 1 (index):   python3 /app/app.py --index /app/corpus
  Phase 2 (query):   python3 /app/app.py --corpus /app/corpus \
                         --query-id query_01 --query "What is ...?"
                     -> writes /app/output/query_01_output.json
                        {"answer": ..., "citations": [...], "confidence": ...}
                        (answer is "" when the corpus does not contain it)

  Live-web mode:     python3 /app/app.py --query "What is ...?"
                     -> writes /app/output/match4_output.json

app.py is a THIN CLIENT: it talks to the resident agent server
(agent.server, started by the container entrypoint) so the model is
loaded exactly once. If no server answers (local development), it falls
back to running in-process and says so on stderr.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests  # noqa: E402

from agent.corpus import index_corpus, load_index  # noqa: E402
from agent.pipeline import answer_from_corpus, answer_question  # noqa: E402

SERVER = os.environ.get("AGENT_SERVER", "http://localhost:8080")


def _post(path: str, payload: dict) -> dict | None:
    try:
        resp = requests.post(f"{SERVER}{path}", json=payload, timeout=180)
        resp.raise_for_status()
        return resp.json()
    except Exception:  # noqa: BLE001 — fall back to in-process, loudly
        return None


def _write_output(output_dir: str, name: str, payload: dict) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", metavar="CORPUS_DIR")
    ap.add_argument("--corpus", metavar="CORPUS_DIR")
    ap.add_argument("--query-id")
    ap.add_argument("--query")
    ap.add_argument("--output-dir", default="/app/output")
    args = ap.parse_args()

    if args.index:
        res = _post("/index", {"corpus_dir": args.index})
        if res is None:
            print("no agent server — indexing in-process", file=sys.stderr)
            index = index_corpus(args.index)
            res = {"ok": True, "sources": len(index["sources"]),
                   "passages": len(index["passages"])}
        print(json.dumps(res, indent=2))
        return 0

    if not args.query:
        ap.error("one of --index or --query is required")

    if args.corpus:
        if not args.query_id:
            ap.error("--query-id is required with --corpus")
        res = _post("/ask_corpus", {"question": args.query,
                                    "corpus_dir": args.corpus})
        if res is None:
            print("no agent server — answering in-process (model loads "
                  "per invocation; development path only)",
                  file=sys.stderr)
            res = answer_from_corpus(args.query, load_index(args.corpus))
        payload = {"answer": res["answer"], "citations": res["citations"],
                   "confidence": res["confidence"]}
        path = _write_output(args.output_dir,
                             f"{args.query_id}_output.json", payload)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"wrote {path}", file=sys.stderr)
        return 0

    # Live-web mode.
    res = _post("/ask", {"question": args.query})
    if res is None:
        res = answer_question(args.query)
    payload = {"question": res["question"], "answer": res["answer"],
               "source": res.get("source"), "citations": res["citations"],
               "status": res["status"], "latency_s": res["latency_s"]}
    _write_output(args.output_dir, "match4_output.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if res["status"] in ("answered", "abstained") else 1


if __name__ == "__main__":
    raise SystemExit(main())
