#!/usr/bin/env bash
# H100 + LMCache with CPU offload — the "treatment" serving config.
#
# This is the KV-cache optimization under study: LMCache adds a large CPU-memory
# tier below vLLM's on-GPU prefix cache, so evicted KV survives and can be reused
# across turns AND across instances of the same repo. Compare against the plain
# on-GPU prefix cache (scripts/launch_vllm.sh) — same model, same GPU, same flags
# except the cache tier.
#
# Run this with --cache-cfg lmcache on the runner:
#   CACHE_CFG=lmcache bash scripts/run_all.sh
# and the baseline (launch_vllm.sh) with CACHE_CFG=vllm.
#
# ⚠️ Versions drift fast. The vLLM<->LMCache connector name and LMCache env vars
# below are for the vLLM V1 connector; re-verify against your pinned versions and
# record them in configs/versions.lock.md.
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8}
SERVED_NAME=${SERVED_NAME:-served-model}

# --- LMCache config (env-var driven) ------------------------------------------
export LMCACHE_CHUNK_SIZE=${LMCACHE_CHUNK_SIZE:-256}     # tokens per KV chunk
export LMCACHE_LOCAL_CPU=${LMCACHE_LOCAL_CPU:-True}      # enable the CPU memory tier
# CPU offload buffer in GiB. You rented 200G; leave headroom for the OS, the
# runner, and HF dataset caches or you will OOM the box.
export LMCACHE_MAX_LOCAL_CPU_SIZE=${LMCACHE_MAX_LOCAL_CPU_SIZE:-180}
# Optional 2nd, slower tier on local disk (uncomment to enable):
# export LMCACHE_LOCAL_DISK="file:///workspace/lmcache_disk"
# export LMCACHE_MAX_LOCAL_DISK_SIZE=${LMCACHE_MAX_LOCAL_DISK_SIZE:-400}

# Tool calling — REQUIRED for opencode/goose (see launch_vllm.sh). Must match
# the baseline cell's tool config so the only variable is the KV tier.
TOOL_ARGS=()
if [ "${ENABLE_TOOLS:-1}" = "1" ]; then
  TOOL_ARGS=(--enable-auto-tool-choice --tool-call-parser "${TOOL_PARSER:-qwen3_coder}")
fi

vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --port ${PORT:-8000} \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --kv-cache-dtype ${KV_DTYPE:-fp8} \
  --max-model-len ${MAX_LEN:-131072} \
  --gpu-memory-utilization ${GMU:-0.90} \
  --tensor-parallel-size ${TP:-1} \
  "${TOOL_ARGS[@]}"

# H100 notes (these FLIP the A100 advice in docs/CONTEXT_LENGTH.md):
# - H100 has real FP8 tensor cores, so --kv-cache-dtype fp8 is a genuine win:
#   ~2x KV density means more fits both on-GPU and in the CPU tier. Set KV_DTYPE=auto
#   to A/B against fp16. Verify LMCache stores fp8 KV in your version; if not, use
#   fp16 KV and report it. Hold KV dtype CONSTANT across vllm vs lmcache cells.
# - LMCache hits happen at the connector layer and may NOT show up in the OpenAI
#   usage `cached_tokens` field the proxy logs. Treat TTFT / decode throughput as
#   the in-band ground truth, and scrape LMCache's own counters:
#   bash scripts/scrape_vllm_metrics.sh results/vllm_metrics_lmcache.log
# - To see the cross-instance payoff, do NOT flush the cache between instances
#   (keep the server warm for the whole run) — that reuse is the effect you want.
