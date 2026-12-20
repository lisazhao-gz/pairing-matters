# Pairing Matters: Research Artifact

Artifact for the paper *"Pairing Matters: Performance, Failures, and
Efficiency in Lightweight Coding Agents"*.

Authors: Lu Zhao, Christopher M. Poskitt, and David Lo.
School of Computing and Information Systems, Singapore Management University.

**Code and documentation:** https://github.com/lisazhao-gz/pairing-matters  
**Archived artifact and full trajectories:** https://doi.org/10.6084/m9.figshare.34744362

## Start here

1. Read the [headline results](#headline-results) and [repository layout](#repository-layout).
2. Browse or clone this repository for the code, configurations, results, and analysis scripts.
3. Follow [Reproduce and verify](#reproduce-and-verify) to check the packaged results locally.
4. Download the large trajectory archives only if needed from [Figshare](https://doi.org/10.6084/m9.figshare.34744362); see the [trajectory guide](data/trajectories/README.md).

GitHub is the browsable companion to the archived artifact. The initial public
GitHub release uses the same empirical files and trajectory checksums as
Figshare version 1, with documentation and citation updates for this repository.
The approximately 4.8 GB of full trajectory archives are hosted on Figshare,
not in this Git repository.

The study evaluates all 18 pairings of six coding-agent harnesses
(OpenCode, OpenHands, mini-SWE-agent, SWE-agent, AutoCodeRover, Agentless)
and three lightweight coding models (Qwen3-Coder-Next, GLM-4.7-Flash,
Devstral-Small) on the same 100 SWE-bench Verified tasks. The artifact
contains 1,800 graded runs evaluated with common serving infrastructure,
proxy metering, a shared completion-token threshold, and the official
SWE-bench grader.

## Artifact contents and availability

This repository includes the results, patches, grading outcomes, failure
annotations, review records, configuration records, request-level telemetry,
and analysis scripts for all 1,800 runs. Downloading the repository includes
these files and their checksums.

**Download the 18 full trajectory archives separately from the
[Figshare artifact record](https://doi.org/10.6084/m9.figshare.34744362).**
The collection contains approximately 4.8 GB of compressed trajectories and
`SHA256SUMS.txt`. The same record contains `pairing-matters-code-and-results.zip`,
the smaller package containing this README. The trajectory archives are not
duplicated inside that ZIP. The [trajectory guide and index](data/trajectories/)
map all 1,800 retained runs to their archives and explain checksum verification.

## Headline results

Tasks resolved (of 100) per pairing:

| Harness | Qwen3-Coder | GLM-4.7-F | Devstral-S |
|---|---|---|---|
| OpenCode | 61 | 51 | 44 |
| OpenHands | 63 | 42 | 54 |
| mini-SWE-agent | 57 | 49 | 22 |
| SWE-agent | 22 | 51 | 31 |
| AutoCodeRover | 19 | 28 | 27 |
| Agentless | 39 | 23 | 17 |
| **Any harness (union)** | **79** | **62** | **64** |

- Resolution rates for the same model differ by up to 44 percentage points
  across harnesses (Qwen3-Coder: 19–63). Harness rankings change across models.
- The 1,100 unsuccessful runs were independently double-rated under one
  rubric, with disagreements adjudicated: no-progress loop or budget
  exhaustion 386; wrong or incomplete fix 362; insufficient validation 141;
  fault mislocalization 129; exchange breakdown 82.
- Charged tokens per resolved task range from 0.1M for Agentless with
  Qwen3-Coder to 87.8M for SWE-agent with the same model.
- The task-matched frontier references are estimated at 2.76M tokens per
  resolved task for OpenHands with Claude 4 Sonnet and 1.03M for OpenHands
  with GPT-5. These are token-volume comparisons, not monetary-cost estimates.

## Repository layout

| Path | Contents |
|---|---|
| `infrastructure/` | Metering proxy, task runner, grading wrapper, harness adapters, patch filtering, and model-serving scripts |
| `configs/` | Harness configuration templates, task prompt, and [execution configuration record](configs/PROVENANCE.md) |
| `tasks/` | The fixed 100-task list and [selection and counting policies](tasks/EXCLUSIONS.md) |
| `rubric/RUBRIC.md` | The ordered five-category failure rubric |
| `data/solve_matrix_100.csv` | Resolution outcomes for all 1,800 runs |
| `data/failure_labels_100.csv` | One reviewed label for each of the 1,100 unsuccessful runs |
| `data/runs_100.csv` | Per-run model-call counts and token aggregates |
| `data/cell_summary.csv` | Per-pairing totals and tokens per resolved task |
| `data/buckets_100.csv` | Per-model task-coverage buckets |
| `data/decomposition_100_6agents.txt` | Variance decomposition and permutation results |
| `data/never_solved_18.txt` | The 18 tasks unresolved by every pairing |
| `data/repetition_sequences_100.csv` | Longest sequence of identical consecutive tool calls per run, for six pairings |
| `data/failure_classes_100.json` | Failure-category counts by pairing |
| `data/cells/` | Grading reports and candidate patches for each pairing |
| `data/dual_audit/` | Review procedure, prompts, evidence-pack builders, individual ratings, and decision rationales |
| `data/frontier/` | Estimation method, per-run frontier estimates, source hashes, and counting-convention sensitivity analysis |
| `data/trajectories/` | Index of the 1,800 retained trajectories, artifact DOI, and verification instructions |
| `data/INTEGRITY_REPORT.md` | Dataset coverage and verification checks |
| `telemetry/` | Request-level token usage and serving measurements |
| `scripts/` | Table generation, figure generation, and verification |
| `release_manifest.json` | File checksums and references to the 18 trajectory archives |

The full model-side trajectories total approximately 4.8 GB compressed
across 18 archives. Each archive contains the request/response exchanges,
including recorded tool calls and results, for one pairing. Archive sizes
and checksums are recorded in the manifest alongside the artifact DOI.
Select each archive by its filename on the Figshare record. The record also
provides a checksum file.

## Reproduce and verify

Run from the repository root:

```bash
python3 scripts/regen_tables.py
python3 scripts/verify_release.py
python3 -m unittest discover -s scripts -p 'test_*.py'
```

Run `verify_release.py` before regeneration when checking an unchanged download.
These commands reproduce the local-result tables and check run coverage,
grading outcomes, label counts, reviewer agreement, token aggregates, and
file checksums using the packaged data. They do not verify the availability
or contents of external trajectory archives. Run verification before any
regeneration if you want to check the downloaded files unchanged.

`python3 scripts/repetition_sequences.py` summarises, for Qwen3-Coder under the
four model-directed loop harnesses and for GLM-4.7-Flash and Devstral-Small
under SWE-agent, how many runs contain at least 20 identical consecutive tool
calls (52 of 100 for Qwen3-Coder with SWE-agent). With `--traces DIR` it
recomputes the packaged per-run values from the downloaded trajectory archives.
This analysis was added after Figshare version 1.

The [frontier documentation](data/frontier/README.md) provides commands
for replaying the 200 external trajectories and regenerating Figure 4.
Figure exports are generated locally; the default `figures/` output
directory is excluded from Git.

## Measurement and interpretation

- One iteration is one model-call record, including separately recorded
  retries and sub-agent calls. Transport-audit records are proxy
  bookkeeping and are excluded.
- Charged tokens are the sum of reported prompt and completion tokens
  across model calls. Repeated context and cached-prefix tokens count at
  full weight. Calls with unreported usage count as interactions, with
  no token imputation.
- OpenCode/Qwen3-Coder telemetry combines proxy records with trace-derived
  usage. Trace-derived rows are marked `"reconstructed_from_trace": true`;
  they supply call and token counts, not latency or time-to-first-token
  measurements.
- Pairing summaries retain exact integer `prompt_tok`, `completion_tok`,
  and `total_tok` values. `tokens_M` is rounded to whole millions;
  tokens per resolved task are calculated from the exact totals.
- The [review procedure](data/dual_audit/PROCEDURE.md) describes independent
  blind model ratings, evidence enrichment, adjudication, and the
  model-based spot-check. Agreement is measured before adjudication.
- The [configuration record](configs/PROVENANCE.md) distinguishes shared
  controls from harness-specific execution limits. The results describe
  the evaluated configurations.
- Frontier estimates use message text and tool-call names and arguments,
  with full-context replay and four characters per token. They are
  external references, not provider-reported usage or controlled
  comparisons of deployment cost.

## Citation

Please cite the archived research artifact:

Lu Zhao, Christopher M. Poskitt, and David Lo. 2026.
*Pairing Matters: Performance, Failures, and Efficiency in Lightweight Coding Agents — Research Artifact*.
Figshare. https://doi.org/10.6084/m9.figshare.34744362

For an exact archived snapshot, use the [version 1 DOI](https://doi.org/10.6084/m9.figshare.34744362.v1).
The machine-readable [CITATION.cff](CITATION.cff) supplies the same author and DOI information.
The DOI identifies the supporting artifact, not a peer-reviewed publication of the paper.

## License

See [LICENSE](LICENSE).
