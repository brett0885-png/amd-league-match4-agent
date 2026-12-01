# AMD AI League — Match 4 (Intelligent Web Information Retrieval)
#
# Mandated base image: the League's shared "All About the Challenges"
# contract states its infrastructure and submission rules are the same
# for every challenge, and the base is checked at evaluation BY LAYER
# IDENTITY.
#   - Do NOT squash or flatten this image (destroys layer identity ->
#     rejection, per Section 2 of the shared contract).
#   - Do NOT use a multi-stage build whose final stage starts from
#     anything else.
#   - Keep the total image <= 60 GiB uncompressed, and mind the practical
#     ceiling: weights are BAKED IN at /models (build law — no runtime
#     downloads), so base + deps + weights must all fit the budget.
FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0

WORKDIR /app

# Agent dependencies. None of these depend on torch, so pip cannot replace
# the base image's ROCm torch with a CUDA build (a trap the official
# briefs call out explicitly: a naive install silently swaps
# torch 2.13.0+rocm10.0.0 for a CUDA build and the solution scores zero).
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# LLM-serving dependencies, installed with --no-deps for the same reason:
# `pip install transformers` on its own lets pip resolve and overwrite
# torch. The packages in requirements-llm.txt are transformers' runtime
# dependencies not already in the base image; torch itself is NEVER
# installed by us. The build then FAILS ON PURPOSE if the ROCm torch is
# gone — a broken image must never ship silently.
COPY requirements-llm.txt /app/requirements-llm.txt
RUN pip install --no-cache-dir --no-deps -r /app/requirements-llm.txt \
 && python3 -c "import torch; assert torch.version.hip, \
      'ROCm torch was replaced during build - failing on purpose'" \
 && python3 -c "import transformers, tokenizers, safetensors; \
      print('LLM stack imports OK')"

# Model weights, baked into the image at /models (build law: no runtime
# downloads — evaluation may run with zero downloads, and a saved-site
# corpus evaluation must work fully offline). Qwen3-4B-Instruct-2507 in
# bf16 is ~8 GiB. HF_HUB_OFFLINE is set below so nothing ever reaches for
# the network for weights at run time.
RUN python3 -c "from huggingface_hub import snapshot_download; \
      snapshot_download(repo_id='Qwen/Qwen3-4B-Instruct-2507', \
                        local_dir='/models/qwen3-4b-instruct-2507')"

COPY agent/ /app/agent/
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh && mkdir -p /app/output

ENV LLM_BACKEND=torch \
    LLM_MODEL=/models/qwen3-4b-instruct-2507 \
    HF_HUB_OFFLINE=1 \
    PORT=8080

EXPOSE 8080

# No secrets in this image: no keys, tokens, or .env files are copied in,
# and the agent needs none (keyless search backends; corpus mode is fully
# offline).
CMD ["/app/entrypoint.sh"]
