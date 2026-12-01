"""Corpus mode: index a saved copy of a website, answer from the index.

This is the evaluation shape the League's shared contract describes
(phase 1: index; phase 2: one process per query, output JSON per query)
and that Match 4's public gallery entries confirm: the container is
pointed at a website copy, indexes it once, and answers exact-value
questions from the index — no downloads at evaluation time.

Retrieval is lexical BM25 (build law: lexical ranking + thresholds ship
first; a cross-encoder reranker is a stretch goal only). Citations are
corpus-relative paths, the same convention as Mini-Challenge 3.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter

from bs4 import BeautifulSoup

INDEX_NAME = ".match4-index.json"
CHUNK_CHARS = 700
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-']+")


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _page_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "nav", "footer",
                     "header", "aside", "form", "iframe", "svg"]):
        tag.decompose()
    candidates = [t for t in (soup.find("article"), soup.find("main"),
                              soup.body) if t is not None]
    root = max(candidates, key=lambda t: len(t.get_text()), default=soup)
    paras = []
    for p in root.find_all(["p", "li", "h1", "h2", "h3", "td"]):
        text = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
        if len(text) >= 30:
            paras.append(text)
    if sum(len(t) for t in paras) < 200:
        paras = [re.sub(r"\s+", " ", line).strip()
                 for line in root.get_text("\n").splitlines()
                 if len(line.strip()) >= 30]
    # De-duplicate, keep order.
    seen, out = set(), []
    for t in paras:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return "\n".join(out)


def _chunks(text: str) -> list[str]:
    paras = [p for p in text.split("\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 1 > CHUNK_CHARS and cur:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def index_corpus(root: str) -> dict:
    """Walk a website copy, chunk every page, build the BM25 statistics.
    Returns the index dict and also persists it as <root>/.match4-index.json.
    """
    sources, passages = [], []
    skipped = []
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            if not name.lower().endswith((".html", ".htm", ".txt", ".md")):
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root)
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    raw = fh.read()
                text = _page_text(raw) \
                    if name.lower().endswith((".html", ".htm")) else raw
            except Exception as exc:  # noqa: BLE001 — one bad file must
                # not kill the whole indexing run (broken symlink,
                # unreadable file, parser blowup on malformed HTML).
                # Log it, skip it, keep indexing the rest.
                skipped.append(rel)
                print(f"[corpus] WARNING: skipped {rel}: "
                      f"{type(exc).__name__}: {exc}", flush=True)
                continue
            if len(text) < 30:
                continue
            sid = len(sources)
            sources.append({"id": sid, "path": rel})
            for chunk in _chunks(text):
                passages.append({
                    "id": len(passages), "source_id": sid, "text": chunk,
                })
    if not passages:
        raise ValueError(f"No indexable pages found under {root}")
    # BM25 statistics.
    doc_len = []
    df: Counter = Counter()
    tf = []
    for p in passages:
        toks = _tokens(p["text"])
        doc_len.append(len(toks))
        counts = Counter(toks)
        tf.append(counts)
        for term in counts:
            df[term] += 1
    index = {
        "root": os.path.abspath(root),
        "sources": sources,
        "passages": passages,
        "doc_len": doc_len,
        "avgdl": sum(doc_len) / max(len(doc_len), 1),
        "df": dict(df),
        "tf": [dict(c) for c in tf],
        "n_docs": len(passages),
    }
    # Persist the index next to the corpus when possible. On a
    # read-only corpus mount (a real judges'-environment risk) the
    # write must not kill indexing: fall back to a temp-dir path keyed
    # by the corpus location, and if even that fails, run from the
    # in-memory index.
    try:
        with open(os.path.join(root, INDEX_NAME), "w",
                  encoding="utf-8") as fh:
            json.dump(index, fh, ensure_ascii=False)
    except OSError as exc:
        digest = hashlib.sha256(
            os.path.abspath(root).encode()).hexdigest()[:12]
        fallback = os.path.join(
            tempfile.gettempdir(), f"match4-index-{digest}.json")
        try:
            with open(fallback, "w", encoding="utf-8") as fh:
                json.dump(index, fh, ensure_ascii=False)
            print(f"[corpus] WARNING: corpus dir not writable ({exc}); "
                  f"index persisted to {fallback} instead", flush=True)
        except OSError as exc2:
            print(f"[corpus] WARNING: could not persist index anywhere "
                  f"({exc2}); continuing with the in-memory index",
                  flush=True)
    return index


def load_index(root: str) -> dict:
    path = os.path.join(root, INDEX_NAME)
    if not os.path.exists(path):
        return index_corpus(root)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def retrieve(index: dict, query: str, k: int = 5) -> list[dict]:
    """BM25 top-k passages with score > 0. Each result:
    {no (1-based, prompt-local), passage_id, source (rel path), text, score}"""
    q_terms = _tokens(query)
    if not q_terms:
        return []
    n_docs, avgdl = index["n_docs"], index["avgdl"] or 1
    df, tf, doc_len = index["df"], index["tf"], index["doc_len"]
    k1, b = 1.5, 0.75
    scores = [0.0] * n_docs
    for term in set(q_terms):
        dft = df.get(term, 0)
        if not dft:
            continue
        idf = math.log(1 + (n_docs - dft + 0.5) / (dft + 0.5))
        for pid in range(n_docs):
            f = tf[pid].get(term, 0)
            if not f:
                continue
            denom = f + k1 * (1 - b + b * doc_len[pid] / avgdl)
            scores[pid] += idf * (f * (k1 + 1)) / denom
    ranked = sorted(range(n_docs), key=lambda i: -scores[i])
    out = []
    for pid in ranked:
        if scores[pid] <= 0 or len(out) >= k:
            break
        p = index["passages"][pid]
        src = index["sources"][p["source_id"]]["path"]
        out.append({
            "no": len(out) + 1,
            "passage_id": pid,
            "source": src,
            "text": p["text"],
            "score": round(scores[pid], 3),
        })
    return out
