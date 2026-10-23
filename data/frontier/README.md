# Frontier references: tool-inclusive estimates

These are external, task-matched references, not controlled experimental
cells, provider-reported token usage, or monetary-cost measurements.

| Reference | Official submission identifier | Resolved /100 | Estimated M tokens/solve |
|---|---|---:|---:|
| OpenHands + Claude 4 Sonnet | `20250524_openhands_claude_4_sonnet` | 68 | 2.76 |
| OpenHands + GPT-5 | `20250807_openhands_gpt5` | 70 | 1.03 |

At the paper's one-decimal precision these are **2.8M and 1.0M**.
The figure plots the two-decimal estimates; full precision is retained in
`tool_inclusive_estimates.json`, along with 100 per-run records per submission.

## Sources and exact counting convention

Source repository: [SWE-bench/experiments](https://github.com/SWE-bench/experiments).
Each submission is under `evaluation/verified/<submission>/`, with outcomes
in `results/results.json` and ordered message logs in `trajs/<instance>.json`.
Use exactly the tasks in `../../tasks/instances_100.txt`. The estimator checks
the task-list hash and all 202 source-file SHA-256 hashes against the packaged
source fingerprints; different inputs cause an error.

The study convention is `text-plus-tool-functions-full-replay-v1`:

1. Count Unicode characters (Python `len`, not UTF-8 bytes) in each message's
   `content` string or the `text` values of its text blocks. This includes
   logged system/user messages and tool-result text, not only assistant prose.
2. Add the character lengths of `tool_calls[].function.name` and the original
   `tool_calls[].function.arguments` string. Do not parse and reserialize
   argument JSON. A tool call with empty assistant text still contributes.
3. At each assistant message, its counted characters contribute to completion.
   All preceding counted message content contributes to that turn's prompt.
   The current assistant message is excluded from its own prompt and included
   in the prefixes of subsequent assistant turns. Count every assistant
   message once; no invented model calls are added.
4. Divide prompt and completion characters by four. Sum across all 100 runs,
   including unsuccessful runs, then divide by the matched resolved count.
   Round only for presentation.

Exclude outer logging metadata, message IDs, role labels, cache directives,
and serialization punctuation outside the counted text/argument strings.
Unexpected non-text content or tool representations cause an error rather
than being silently discarded. All source message content in these inputs
is text; tool calls are in separate structured fields.

## Reproduction

Only Python's standard library is needed for estimation and validation.
Download the two official submission directories from the source repository
into an experiments checkout, preserving their paths. Then run from this
artifact's root:

```bash
python3 scripts/frontier_estimate.py --experiments-root /path/to/experiments --verify
```

This rereads all 200 trajectories and both outcome reports, checks the input
hashes, and requires exact equality with the shipped per-run estimates.
To write a fresh comparison output instead, use `--output /new/path.json`;
existing files are never overwritten by that option.

Without the external trajectories, the following checks the shipped per-run
arithmetic, scopes, source fingerprints and 13-of-18 comparison only:

```bash
python3 scripts/frontier_estimate.py
python3 scripts/verify_release.py
```

Rebuild Figure 4 with Matplotlib 3.9.4 (the version used for the paper's figure):

```bash
python3 scripts/plot_frontier_comparison.py --out-dir /path/to/new/figures
```

The plot reads the validated estimates, not hardcoded frontier coordinates.
PDF and PNG exports are generated locally, not tracked in Git. Without
`--out-dir`, the script writes to the ignored `figures/` directory. Local pairing
coordinates retain the paper's one-decimal token-ratio precision and unchanged
resolution counts.

## Interpretation and sensitivity

The four-characters-per-token conversion is approximate. Full-context replay
does not reconstruct provider-specific tokenization, tool schemas, internal
formatting, unlogged reasoning, or actual context management. Counts do not
apply cache-price discounts or distinguish input/output monetary rates.
These estimates must not be presented as provider bills or exact usage.

| Convention on the same inputs | Sonnet M/solve | GPT-5 M/solve |
|---|---:|---:|
| Message text only | 2.268414382 | 0.989353396 |
| Text + tool-function names/arguments (study estimator) | 2.758357544 | 1.031387896 |
| Full-message JSON (diagnostic only) | 3.173759603 | 1.125891846 |

The three rows are sensitivity conventions applied to identical inputs,
not alternative dataset versions. Text-only counting excludes structured
tool-call content; full-message JSON additionally counts logging fields.
The study uses text plus tool-function names and arguments.

`counting_convention_comparison_2026-09-29.json` contains all three
conventions and their per-run counts. `diagnostic_replay_2026-09-29.json`
contains the full-JSON diagnostic and source fingerprints. Reproduce them
with `scripts/frontier_convention_comparison.py` and
`scripts/frontier_replay_check.py`, respectively, supplying
`--experiments-root /path/to/experiments` (and `--artifact-root .` for
the comparison script).

Under all three conventions, 13 of the 18 evaluated pairings exceed both
frontier references in tokens per resolved task. This sensitivity result
concerns the stated counting conventions; serving configurations differ,
and the comparison does not measure monetary or computational cost.
