#!/usr/bin/env bash
# Single shared vLLM server — the constant across all agents.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct}
SERVED_NAME=${SERVED_NAME:-served-model}

# TOOL CALLING — REQUIRED for tool-calling agents (opencode, goose). They drive
# edits via OpenAI function/tool calls; without server-side tool parsing the
# model's tool calls are never surfaced, so the agent makes ~1 turn and produces
# NO patch (exactly the opencode/goose failure observed). aider is unaffected (it
# uses its own SEARCH/REPLACE text format, sends no tools). Qwen3-Coder ships a
# dedicated parser; override TOOL_PARSER per model/vllm version and confirm with
# scripts/validate_agents.sh before a full sweep. Set ENABLE_TOOLS=0 to disable.
TOOL_ARGS=()
if [ "${ENABLE_TOOLS:-1}" = "1" ]; then
  TOOL_ARGS=(--enable-auto-tool-choice --tool-call-parser "${TOOL_PARSER:-qwen3_coder}")
  # Some checkpoints (e.g. Qwen2.5-Coder FP8) ship a chat template whose tool
  # format doesn't match the parser (emits <tools> not <tool_call>) -> tool_calls
  # come back empty + multi-turn tool messages 400. Override with a matching
  # template via CHAT_TEMPLATE=<path> (e.g. the hermes tool template).
  [ -n "${CHAT_TEMPLATE:-}" ] && TOOL_ARGS+=(--chat-template "${CHAT_TEMPLATE}")
fi

# EXTRA_ARGS: whitespace-split passthrough for model-specific flags, e.g.
#   EXTRA_ARGS="--reasoning-parser qwen3 --enable-prompt-tokens-details"
# (study 2 needs both: reasoning-channel split + probed cached_tokens values).
EXTRA=(${EXTRA_ARGS:-})

vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --port 8000 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len ${MAX_LEN:-131072} \
  --gpu-memory-utilization ${GMU:-0.92} \
  --kv-cache-dtype ${KV_DTYPE:-auto} \
  --tensor-parallel-size ${TP:-1} \
  "${TOOL_ARGS[@]}" \
  "${EXTRA[@]}"

# Efficiency notes:
# - prefix caching (KV cache reuse) is the optimization under study; per-request
#   hit counts surface as usage.prompt_tokens_details.cached_tokens.
# - to A/B the optimization itself, rerun everything with
#   --no-enable-prefix-caching and compare TTFT / wall-clock.
# - scrape http://localhost:8000/metrics during runs for GPU-side counters
#   (scripts/scrape_vllm_metrics.sh).
