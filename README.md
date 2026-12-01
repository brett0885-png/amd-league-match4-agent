# Match 4 — Intelligent Web Information Retrieval

**AMD AI League · Mini-Challenge 4 · Team "groggy bottoms"**

> Most agents make things up. This one won't.

An agent that answers questions from retrieved evidence — a saved copy
of a website (corpus mode, the League's evaluation shape) or the live
web (the public brief's framing) — and returns the answer **with its
citation**, or an honest empty answer / "I don't have enough
information" when the evidence doesn't support one. It never guesses,
never pads, and **cannot fabricate a citation**: citations are attached
by code from retrieved passage IDs, and the model never types a URL.

## How it works

```
                 ┌─ CORPUS MODE (evaluation shape)
                 │    phase 1: index the website copy (BM25 over cleaned
                 │             page text, persisted to disk)
                 │    phase 2: one query at a time -> output JSON
question ────────┤
                 └─ LIVE MODE (public brief)
                      search (keyless backends) -> fetch -> passages

  passages ──> GATE G1 (pre-generation): retrieval too thin -> abstain,
               no LLM call spent
           ──> GENERATE: one greedy pass; the model answers ONLY from
               the passages, citing [n] markers and backing each with a
               verbatim quote, or returns the abstention sentence (G2)
           ──> VERIFY (deterministic, no second model):
                 - every cited [n] is a passage the model was shown
                 - every EVIDENCE quote is a verbatim substring of its
                   cited passage
                 - every number in the answer appears in a cited passage;
                   >= 60% of proper names too
                 - any URL typed by the model = automatic rejection
               failure -> abstain, reason recorded (G3)
           ──> OPTIONAL REPAIR (env MATCH4_QUOTE_ATTACH=1, default off):
               a reply whose answer is right but whose EVIDENCE quote is
               unparseable is repaired by attaching the supporting
               sentence verbatim from a shown passage — then it faces
               the SAME unchanged verifier (the entity gate still kills
               wrong-entity traps)
           ──> OPTIONAL SEMANTIC GATE (env MATCH4_SEMANTIC_CHECK=1,
               default off): one isolated (claim, quote) SUPPORTED /
               NOT SUPPORTED check on deterministically verified
               answers; fails closed. Ships only if it beats the
               deterministic gate alone on the acceptance set
           ──> answer + citations (attached by code), or an honest
               abstention / empty answer
```

Single pass, greedy decoding, one warm persistent process — no agent
loops inside the time budget.

## League container contract — how this build complies

The League's shared document ("All About the Challenges") states its
infrastructure and submission rules are **the same for every challenge;
only the task changes**, and Mini-Challenge 3's brief defers to the same
Section 2 gates. This build follows that contract:

| Rule | This build |
|---|---|
| Mandated base image `rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0` | `Dockerfile` starts from exactly that image |
| Layer identity checked; squashing/flattening = rejection | Plain layered build; no squash, no `FROM scratch` stage |
| ≤ 60 GiB uncompressed (and mind the practical storage ceiling) | Weights **baked in** at `/models`: Qwen3-4B-Instruct-2507 bf16 ≈ 8 GiB. No runtime downloads (`HF_HUB_OFFLINE=1`) |
| Real GPU use (1–48 GiB VRAM band) | The model runs on the GPU via the base image's own ROCm PyTorch (bf16 ≈ 8 GiB) |
| Model loaded once, resident; per-query processes are thin clients | `agent.server` is the one warm process (model + index); `/app/app.py` invocations are thin HTTP clients against it |
| ROCm torch must not be replaced by a CUDA build | Agent deps are torch-free; LLM deps install with `pip install --no-deps`; the build **fails on purpose** if `torch.version.hip` disappears (the briefs' documented trap) |
| Startup ≤ 10 min | Model load + optional corpus index at server startup |
| No secrets in the image | None exist: search is keyless, corpus mode is fully offline, no `.env` in the image |
| Submission = push image to a public registry, submit the pullable reference | The reference is **not** committed anywhere in this repo, per the contract |

Serving choice, per the build review: **in-process PyTorch on the base
image's own torch is the primary path.** vLLM is a stretch option only
(its stock wheels risk the CUDA-torch trap) and would have to be proven
inside the exact mandated base image first; the agent talks to the model
behind a small backend interface so swapping it changes no agent logic.

Retrieval choice: **lexical BM25 + thresholds ship first** (both the
live-mode excerpt ranking and the corpus index). A cross-encoder
reranker is a stretch goal, gated on the latency budget.

## Invocation (League shape)

```bash
# phase 1 — index a website copy (also happens at startup if CORPUS_DIR is set)
python3 /app/app.py --index /app/corpus

# phase 2 — one query; writes /app/output/query_01_output.json
python3 /app/app.py --corpus /app/corpus --query-id query_01 \
    --query "What is the price of the TQ-40?"
# -> {"answer": "$1,899", "citations": ["products/tq40.html"], "confidence": 0.9}
# -> {"answer": "", "citations": [], "confidence": 0.0}   when absent

# live-web mode (API): POST /ask {"question": "..."} on agent.server
# live-web mode (CLI): python3 /app/app.py --query "What is ...?"
```

## Layout

```
Dockerfile            mandated ROCm base; weights baked in; contract guards
entrypoint.sh         starts the one resident process (agent.server)
requirements.txt      agent deps (torch-free on purpose)
requirements-llm.txt  LLM-serving deps (installed --no-deps, see Dockerfile)
requirements-cpu.txt  local CPU development path (llama.cpp)
agent/
  web.py       browser-impersonating HTTP transport (+ requests fallback)
  search.py    keyless multi-backend web search, redirect unwrapping
  fetch.py     page fetch + text extraction + relevance excerpts
  corpus.py    website-copy indexer + BM25 retrieval (citations = rel paths)
  llm.py       backends: torch (primary) / http / llama_cpp (dev only)
  verify.py    verbatim-quote + key-token verification, by-code citations
  repair.py    code-side quote attachment for unparseable EVIDENCE quotes
  semantic.py  isolated (claim, quote) support check (acceptance-gated)
  pipeline.py  gates G0–G3, single-pass generate+verify, both modes
  server.py    resident process: model + index, /ask /ask_corpus /index
  app.py       /app/app.py — League phase-1/phase-2 thin client
  cli.py       python3 -m agent.cli "question" (live mode)
tests/
  questions.json        live-mode sample set (answerable/abstain/trap)
  run_sample.py         runs it -> results/sample_results.json (+ p50/p95)
  fixture_site/         tiny fictional website for corpus-mode testing
  corpus_questions.json corpus sample set (incl. near-miss abstentions)
  run_corpus_sample.py  runs it -> results/corpus_sample_results.json
```

## Run it

### Docker on AMD (the submission configuration)

```bash
docker build -t match4-agent .
docker run --device=/dev/kfd --device=/dev/dri --group-add video \
  -e CORPUS_DIR=/app/corpus -p 8080:8080 match4-agent
```

### Local development (CPU fallback — not the submission configuration)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-cpu.txt \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
# place a GGUF model at models/qwen2.5-3b-instruct-q4_k_m.gguf
LLM_BACKEND=llama_cpp .venv/bin/python tests/run_corpus_sample.py
LLM_BACKEND=llama_cpp .venv/bin/python tests/run_sample.py
```

## Measured environment facts (development, Nov 16)

- DuckDuckGo answers a plain `requests` client with an HTTP 202 bot
  page containing zero results; a browser-impersonating transport
  (curl_cffi) gets the real results. DDG Lite and Mojeek were blocked
  outright from the development network, and several spec sites return
  403 — hence multi-backend search, fetch-what-you-can, and loud errors
  instead of silent answers from memory.
- Some important pages (including the League's own event page) put
  their text in divs rather than `<p>` tags, and some contain a stray
  small `<article>` element that hijacks naive extractors; the
  extractor handles both.
- Sample-run answers, citations, latencies (with p50/p95) are recorded
  in `results/` — raw, including any failures.

## Honest unknowns

- **Match 4's own detailed brief is not separately published —
  verified signed-in on Nov 24, 2026.** The event page's "View match
  details" for Match 4 loops back to the event page itself; only the
  "All About the Challenges" document (Matches 1–2) and the
  Mini-Challenge 3 brief are public PDFs. The corpus-mode evaluation
  shape is corroborated by three independent public gallery entries
  for this match (saved-site corpus, phase-1 index + resident server,
  per-query output JSON with answer/citations/confidence, exact
  values, empty answer when absent) — consistent with the shared
  contract. Scoring per the shared contract: 10 questions × 20 points;
  the answer **and** its citations must both be right; a wrong answer
  costs the same as an abstention.
- The shipped model (Qwen3-4B-Instruct-2507) still needs its own smoke
  run in the exact base image on AMD hardware; the pipeline sample here
  ran on a same-class 3B model via the CPU fallback. A 132-question
  local eval on that CPU model (Nov 23, 2026) measured 20.7% answer
  accuracy with citations correct on 17/17 shipped-correct answers;
  the dominant loss was unparseable EVIDENCE quotes (37 questions),
  which the repair stage above addresses. The GPU re-run in the
  League's notebook environment was attempted Nov 24, 2026 and blocked
  by the environment's account gate ("User is not part of the
  hackathon. Please check your registrations.") — still owed.
- Live-mode latency on the GPU deployment is expected to sit well
  inside the brief's ~24 s/question; CPU-fallback latencies in
  `results/` are development numbers, not the product's.
