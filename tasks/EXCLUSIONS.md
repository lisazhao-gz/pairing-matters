# Study scope and measurement policies

## Task set and outcomes

The denominator is the fixed 100-task set in `instances_100.txt`.
The five registered spares in `spares_excluded.txt` are excluded from
every reported result: django__django-13346, django__django-15161,
django__django-15503, django__django-16139, and sympy__sympy-15809.

Task screening excluded grading defects independent of candidate patches:
requests-1724/1766 depended on live httpbin; astropy-7606 referenced a
phantom test ID; and sympy-13798 used gold-coupled grading. Outcome
exclusions also address the OpenHands/Qwen installed-library leak for
sklearn-26323.

Where source-only patch filtering applies, reported outcomes use the
filtered patches. Raw-resolved tasks are a subset of filtered-resolved
tasks in every pairing. The actual graded patches are retained in
`data/cells/*/predictions.jsonl`; patch-presence metadata is not used as
a substitute for patch content.

## Pairing scope

The study contains exactly six harnesses, three models, and 1,800 runs.
Goose is outside this matrix: its turn-management incompatibility with
GLM-4.7-Flash, examined in a four-arm comparison, prevents the complete
crossed design used here. All task-coverage and failure summaries use
only the six study harnesses.

## Failure labels

All 1,100 unsuccessful runs were independently double-rated under the
same ordered rubric. After evidence enrichment and before adjudication,
the ratings agreed on 784 runs (71.3%; unweighted Cohen's kappa = 0.600).
All 316 disagreements were adjudicated. A model-based spot-check corrected
one agreed label; it was not human validation. Individual ratings and
decisions are in `data/dual_audit/audit_records.csv`.

The first matching criterion assigns the label:

1. Exchange breakdown.
2. No-progress loop or budget exhaustion.
3. Fault mislocalization.
4. Insufficient validation.
5. Wrong or incomplete fix.

Insufficient validation requires quotable trajectory evidence. The
[full rubric](../rubric/RUBRIC.md) and
[review procedure](../data/dual_audit/PROCEDURE.md) specify the criteria
and evidence rules.

## Calls and tokens

One model-call record counts as one iteration, including separately
recorded retries and sub-agent calls. Transport-audit rows with
`path="normalize"` in AutoCodeRover/Devstral telemetry are proxy
bookkeeping, not model calls, and are excluded.

Token totals sum reported prompt and completion usage across all model
calls. Calls without usage still count as interactions; their token
usage is not imputed. A null usage field is therefore distinct from a
measured zero.

OpenCode/Qwen telemetry combines proxy measurements and usage extracted
from model-side traces. Trace-derived rows are marked
`"reconstructed_from_trace": true` and provide call and token counts,
not latency or time-to-first-token measurements. The extraction was
validated against the corresponding proxy measurements where both
sources are available.
