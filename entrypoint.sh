#!/usr/bin/env bash
# The container's one warm persistent process: agent.server loads the LLM
# once at startup (in-process, on the GPU) and, when CORPUS_DIR is set,
# builds the corpus index at startup too — the League's phase 1, inside
# the 10-minute startup budget. Per-query invocations of /app/app.py are
# thin clients against this server and never reload the model.
set -e
exec python3 -m agent.server
