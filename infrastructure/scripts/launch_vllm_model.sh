#!/usr/bin/env bash
# Generic vLLM launcher for the MODEL-PORTABILITY study (docs/MODEL_PORTABILITY_PLAN.md).
# Serves ANY peer model as --served-model-name "served-model", so the agents, proxy, runner,
# and configs need ZERO changes — only the served model + its tool-call parser vary.
#
#   VOL=/workspace bash scripts/launch_vllm_model.sh <key>
#   keys: qwen3-next | qwen3-30b | gptoss-120b | devstral | devstral-fp8 | glm-air | kimi-dev | custom
#   custom: MODEL=<hf-id> TOOL_PARSER=<name> [MAX_MODEL_LEN=..] bash scripts/launch_vllm_model.sh custom
#
# ⚠️ VERIFY before trusting a run (CLI flags + parser names + repo ids drift across vLLM/model
#    versions — see the "CLI flags drift fast" gotcha). Per model: confirm the repo id resolves,
#    the --tool-call-parser exists in THIS vLLM (`vllm serve --help | grep tool-call-parser`),
#    and the weights fit. Then GATE tool-calling (goose on flask) before the full set.
set -uo pipefail
VOL=${VOL:-/workspace}; BENCH=$VOL/bench-venv
KEY=${1:?usage: launch_vllm_model.sh <qwen3-next|qwen3-30b|gptoss-120b|devstral|devstral-fp8|glm-air|kimi-dev|custom>}

# preset table — MODEL (HF id) | PARSER (vLLM --tool-call-parser; empty = no tool calling) | MLEN | EXTRA flags
case "$KEY" in
  qwen3-next)  MODEL=Qwen/Qwen3-Coder-Next-FP8;             PARSER=qwen3_xml; MLEN=262144; EXTRA="--max-num-seqs 256" ;;  # 262k (was 131k): mini replays full bash history and died at 131,073 tokens (django-15103); Qwen3-Next supports 262k, hybrid GDN attention keeps KV manageable. See docs/MINI_SWE_BEHAVIOR.md.
  qwen3-30b)   MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8; PARSER=qwen3_xml; MLEN=131072; EXTRA="--max-num-seqs 256" ;;
  gptoss-120b) MODEL=openai/gpt-oss-120b;                   PARSER=openai;    MLEN=131072; EXTRA="" ;;   # MXFP4 native (~63GB); parser may be 'openai'/'harmony' depending on vLLM ver
  devstral)    MODEL=mistralai/Devstral-Small-2507;         PARSER=mistral;   MLEN=131072; EXTRA="--tokenizer-mode mistral --config-format mistral --load-format mistral" ;;  # bf16 ~48GB; or use devstral-fp8
  devstral-fp8) MODEL=mistralai/Devstral-Small-2507;        PARSER=mistral;   MLEN=131072; EXTRA="--tokenizer-mode mistral --config-format mistral --load-format mistral --quantization fp8 --kv-cache-dtype fp8" ;;  # FP8 weights (~24GB) + FP8 KV cache. ⚠️ H100/Ada ONLY — A100 has no FP8 tensor cores (will be slow/error). ~2x decode vs bf16. SINGLE-GPU; for more add n-gram --speculative-config (TP needs 2+ GPUs). Dense 24B: still multiples slower than MoE.
  glm-air)     MODEL=zai-org/GLM-4.5-Air-FP8;               PARSER=glm45;     MLEN=131072; EXTRA="--tensor-parallel-size ${TP:-2}" ;;  # ~110GB FP8 -> NEEDS 2+ GPUs
  kimi-dev)    MODEL=moonshotai/Kimi-Dev-72B;               PARSER="";        MLEN=131072; EXTRA="" ;;   # dense 72B, no tool-call parser (text-edit agents only)
  gemma4-31b)  MODEL=${MODEL:-google/gemma-4-31b-it};        PARSER=gemma4;    MLEN=${MAX_MODEL_LEN:-131072}; EXTRA="--quantization fp8" ;;  # google/gemma-4-31b-it served with ONLINE FP8 (--quantization fp8): downloads the bf16 repo (~62GB) then quantizes to ~31GB at load (H100 FP8 tensor cores). Parser=gemma4 (vLLM gemma4_tool_parser; verify in THIS vLLM 0.23: `vllm serve --help | grep gemma4`). KV cache left auto. Known vLLM gemma4 tool-call quirks (streaming multi-tool, format) — GATE opencode/goose before trusting the run.
  custom)      MODEL=${MODEL:?set MODEL=<hf-id>}; PARSER=${TOOL_PARSER:-}; MLEN=${MAX_MODEL_LEN:-131072}; EXTRA=${EXTRA_ARGS:-} ;;
  *) echo "unknown key '$KEY' (qwen3-next|qwen3-30b|gptoss-120b|devstral|devstral-fp8|glm-air|kimi-dev|custom)"; exit 1 ;;
esac
# env overrides (handy for tuning without editing the table)
MLEN=${MAX_MODEL_LEN:-$MLEN}; GMU=${GPU_MEM_UTIL:-0.95}
TOOLARGS=""; [ -n "$PARSER" ] && TOOLARGS="--enable-auto-tool-choice --tool-call-parser $PARSER"

export HF_HOME=$VOL/hf_cache
cd "$VOL/agent-effbench"; mkdir -p results
echo ">>> [$KEY] serving $MODEL  | parser=${PARSER:-NONE}  max_len=$MLEN  gmu=$GMU  extra='$EXTRA'"

# kill any stale vLLM (same host can keep a dead session); free the GPU
tmux kill-session -t vllm 2>/dev/null || true
for p in $(ps aux | grep -E "vllm serve|EngineCore" | grep -v grep | awk '{print $2}'); do kill -9 "$p" 2>/dev/null; done; sleep 2

# preflight: confirm the parser exists in this vLLM (catch drift early)
if [ -n "$PARSER" ]; then
  "$BENCH/bin/vllm" serve --help 2>/dev/null | grep -q -- "$PARSER" \
    || echo "  WARN: parser '$PARSER' not found in 'vllm serve --help' — verify the name for this vLLM version"
fi

tmux new-session -d -s vllm "cd $VOL/agent-effbench && HF_HOME=$HF_HOME VLLM_USE_DEEP_GEMM=0 PATH=$BENCH/bin:\$PATH \
  $BENCH/bin/vllm serve $MODEL --served-model-name served-model --port 8000 \
  --enable-prefix-caching $TOOLARGS --max-model-len $MLEN --gpu-memory-utilization $GMU $EXTRA \
  > results/vllm.log 2>&1"
echo "launching... (poll /v1/models up to 15 min: weight load + torch.compile + CUDA-graph capture)"

for i in $(seq 1 90); do
  curl -sf localhost:8000/v1/models >/dev/null 2>&1 && { echo "READY t$((i*10))s"; break; }
  tmux has-session -t vllm 2>/dev/null || { echo "DIED — last errors:"; grep -iE "error|ninja|assert|oom|unavailable|parser|not found" results/vllm.log | grep -vi INFO | tail -8; exit 1; }
  sleep 10
done
curl -sf localhost:8000/v1/models >/dev/null 2>&1 || { echo "NOT UP after 15min"; tail -8 results/vllm.log; exit 1; }
grep -iE "GPU KV cache size" results/vllm.log | tail -1

# start the metering proxy if not already up (idempotent) — records bodies for replay
curl -sf localhost:8010/v1/models >/dev/null 2>&1 \
  || nohup "$BENCH/bin/python" -m agentbench.proxy --upstream http://localhost:8000 --port 8010 \
       --log results/requests.jsonl --record results/trace.jsonl > results/proxy.log 2>&1 &
sleep 3
echo ">>> proxy up. NEXT: gate tool-calling before the full set —"
echo "    bash scripts/gate_toolcalls.sh   (goose+mini on flask; confirm tool_calls != [] for goose)"
