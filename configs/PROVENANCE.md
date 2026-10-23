# Execution configuration guide

The study evaluates 18 harness–model configurations with common serving
infrastructure, proxy metering, grading, and a cumulative
262,144-completion-token threshold. Native execution controls follow
each harness's workflow.

The [configuration record](provenance/CONFIGURATION_RECORD_PAPER1.md)
summarizes the serving recipes, recorded launch controls, and their
evidence sources. Files in `agents/` are configuration templates;
execution also depends on launcher arguments.

## Execution controls

- OpenHands uses a 500-iteration limit; mini-SWE-agent uses a 150-step limit.
- SWE-agent launch configurations use 200–500 model calls: the Qwen
  launcher specifies 500 calls and 1,800 seconds, while its retained
  replacement uses 200 calls. GLM and Devstral configurations use 200 calls.
- OpenCode and AutoCodeRover have no additional wrapper-imposed iteration
  cap. Their framework controls and timeouts still apply.
- Agentless follows a fixed repair pipeline, with a 600-second timeout
  per stage.
- The common completion-token threshold is separate from native step
  limits and timeouts. The loop/budget failure category covers the
  mechanisms defined in the rubric, not only the common token threshold.

Steps, iterations, model calls, and pipeline stages are different
execution units. Comparisons describe the evaluated configurations,
including these controls.

## Reproduction

The packaged data support self-contained regeneration of result tables
and integrity checks. The `infrastructure/` directory supplies the
operational runtime implementation for serving, invocation, metering, and
grading. Running the GPU experiment also requires the model checkpoints,
container environments, and host-specific paths used by those scripts.
