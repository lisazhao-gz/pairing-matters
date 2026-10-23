# Study execution configuration

This record describes the six-harness, three-model study. Shared controls,
model-serving recipes, and harness launch settings are listed separately
to distinguish their roles in execution.

## Shared controls

| Setting | Value |
|---|---|
| Serving engine | vLLM; one model at a time; prefix caching enabled |
| Hardware | One NVIDIA H100 NVL; harness execution on a separate CPU host |
| Completion-token threshold | 262,144 tokens per run, cumulative across model calls |
| Output per model call | Maximum 16,384 tokens |

The proxy threshold excludes prompt tokens. It rejects subsequent requests
once cumulative completion tokens reach the threshold; an in-flight
response can overshoot it. This is a request-boundary control, separate
from context-window limits and the charged-token metric.

Charged tokens sum prompt and completion tokens across model calls.
Repeated context is counted on every transmission, so charged-token
totals can exceed 262,144 without exhausting the completion allowance.

## Model-serving recipes

| Model | Quantization | Context limit (tokens) | Tool parser |
|---|---|---:|---|
| Qwen3-Coder-Next | FP8 | 262,144 | `qwen3_xml` |
| GLM-4.7-Flash | BF16 | 131,072 | `glm47` |
| Devstral-Small | FP8 weights and KV cache | 131,072 | `mistral` |

GLM was evaluated with thinking enabled. The recorded sampling recipes
specify temperature 0 for Qwen and Devstral, and temperature 0.7 with
top-p 1.0 for GLM. These values describe the recorded launcher recipes.
Qwen's larger context window accommodates longer
histories; its cumulative completion-token threshold is shared with the
other models.

## Recorded harness controls

| Harness | Execution control | Recorded timeout |
|---|---|---|
| OpenCode | No additional wrapper-imposed iteration cap | 1,800 seconds in the Devstral launcher |
| OpenHands | 500 iterations | 14,400 seconds |
| mini-SWE-agent | 150 steps | 1,800 seconds |
| SWE-agent | Qwen launcher: 500 model calls; retained Qwen replacement, GLM, and Devstral: 200 calls | 1,800 seconds in the Qwen launcher |
| AutoCodeRover | No additional wrapper-imposed iteration cap | 1,800 seconds |
| Agentless | Fixed repair pipeline | 600 seconds per stage |

Timeouts are scoped to the launch records named in the table. Framework
controls still apply where the wrapper imposes no iteration cap. Steps,
iterations, model calls, and pipeline stages are different control units.
Recorded call counts may also include a final submit call or combined
relaunch records and therefore need not equal the configured cap.

## Configuration sources

- The execution image build pins OpenCode 1.18.3 and OpenHands 1.6.0.
- mini-SWE-agent 2.4.6 is recorded in source-run metadata, including the
  `qwen_67v3`, `qwen_ext39`, `devstral_67v3`, and `glm67v4` runs.
- The Qwen SWE-agent launcher, `scripts/box/swea_chain.sh` in the
  experiment workspace, specifies 500 calls and 1,800 seconds. The
  retained Qwen replacement uses 200 calls and a standalone-Python
  bootstrap. GLM and Devstral execution records specify 200 calls.
- The OpenCode Devstral launcher specifies a 1,800-second timeout.

Image pins identify the build configuration; launch records identify
the stated execution controls. The study compares these deployment
configurations, so native limits and timeouts are part of the
interpretation of performance, failure patterns, and token expenditure.
