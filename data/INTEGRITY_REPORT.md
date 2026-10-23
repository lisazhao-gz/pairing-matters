# Dataset integrity

The artifact contains **1,800 runs, 700 resolved outcomes, and 1,100
failure labels**: six harnesses paired with three models on the same
100 tasks.

## Pairing coverage

| Pairing | Resolved | Predictions | Trajectory run IDs | Runs with request records | Failure labels |
|---|---:|---:|---:|---:|---:|
| Qwen × OpenCode | 61 | 100 | 100 | 100 | 39 |
| Qwen × OpenHands | 63 | 100 | 100 | 100 | 37 |
| Qwen × mini-SWE-agent | 57 | 100 | 100 | 100 | 43 |
| Qwen × SWE-agent | 22 | 100 | 100 | 100 | 78 |
| Qwen × AutoCodeRover | 19 | 100 | 100 | 100 | 81 |
| Qwen × Agentless | 39 | 100 | 100 | 100 | 61 |
| GLM × OpenCode | 51 | 100 | 100 | 100 | 49 |
| GLM × OpenHands | 42 | 100 | 100 | 100 | 58 |
| GLM × mini-SWE-agent | 49 | 100 | 100 | 100 | 51 |
| GLM × SWE-agent | 51 | 100 | 100 | 100 | 49 |
| GLM × AutoCodeRover | 28 | 100 | 100 | 100 | 72 |
| GLM × Agentless | 23 | 100 | 100 | 100 | 77 |
| Devstral × OpenCode | 44 | 100 | 100 | 100 | 56 |
| Devstral × OpenHands | 54 | 100 | 100 | 100 | 46 |
| Devstral × mini-SWE-agent | 22 | 100 | 100 | 100 | 78 |
| Devstral × SWE-agent | 31 | 100 | 100 | 100 | 69 |
| Devstral × AutoCodeRover | 27 | 100 | 100 | 100 | 73 |
| Devstral × Agentless | 17 | 100 | 100 | 100 | 83 |

Grading outcomes match the resolution matrix. Each unsuccessful run has
two completed reviewer ratings and one final label. Token totals follow
the [measurement policy](../tasks/EXCLUSIONS.md), summing reported usage
without imputing usage for calls that do not report it.

## Verification

Run from the repository root:

```bash
python3 scripts/verify_release.py
python3 -m unittest discover -s scripts -p 'test_*.py'
```

The verifier checks:

- The same 100 task IDs across all 18 pairings.
- Agreement between grading reports, resolution outcomes, and failure labels.
- The 2,200 completed reviewer ratings, pre-adjudication agreement,
  adjudication flags, and final decisions.
- Request-level call counts and token totals against run and pairing summaries.
- Task-coverage buckets and the 18 tasks unresolved by every pairing.
- Frontier per-run arithmetic, source fingerprints, and the 13-of-18 comparison.
- The trajectory index, references to all 18 archives, and repository file hashes.

`release_manifest.json` binds the packaged files to their SHA-256
checksums and records the download URLs, sizes, and checksums of the
trajectory archives. Verification checks the recorded manifest without
rewriting it.
