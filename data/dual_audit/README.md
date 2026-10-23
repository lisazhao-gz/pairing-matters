# Failure-label review records

All 1,100 unsuccessful runs received two independent blind model ratings
under the same [rubric](../../rubric/RUBRIC.md). Reviewers assessed identical
evidence packs, with additional run records supplied for abstentions.
Disagreements were adjudicated using both ratings and the recorded
evidence. A separate model-based spot-check assessed 48 agreed cases.

The [procedure](PROCEDURE.md) describes the reviewers, evidence packs,
prompts, decision rules, and implementation records.

## Data files

`audit_records.csv` contains one row per unsuccessful run, matching
`../failure_labels_100.csv` row for row.

| Column | Meaning |
|---|---|
| `model`, `agent`, `instance` | Run identity |
| `rating_a` | Rater A's completed blind rating after any enrichment, before adjudication |
| `rating_b` | Rater B's completed blind rating after any enrichment, before adjudication |
| `final_cls` | Final label, identical to `failure_labels_100.csv` |
| `adjudicated` | `yes`: disagreement adjudicated; `spot-check`: agreed label corrected; `no`: agreed label retained |
| `note` | Adjudication or corrected spot-check rationale, where applicable |

Classes are 1 = exchange breakdown, 2 = no-progress loop or budget
exhaustion, 3 = fault mislocalization, 4 = insufficient validation, and
5 = wrong or incomplete fix.

`agreement.json` records reviewer identifiers and agreement statistics.
`prompts/` contains the rating instruction, role prompts, and runner base
instruction. `evidence_pack_builders/` contains the executed construction
and assembly sources.

## Agreement and checks

Agreement is calculated from completed blind ratings after evidence
enrichment and before adjudication:

- Exact agreement: 784/1,100 = 71.3%.
- Unweighted Cohen's kappa: 0.600, using the two raters' separate
  category frequencies across five nominal categories. The
  [procedure](PROCEDURE.md#coverage-and-agreement) gives the formula and citation.
- Disagreements adjudicated: 316.
- Evidence-enriched re-ratings: 31; one initially omitted rating was
  separately completed before the calculation.
- Agreed cases spot-checked by a model verifier: 48, with one correction.

The spot-check is model-based, not human validation. Agreement measures
consistency between reviewers rather than independent label accuracy.
The repository verifier recomputes these statistics from the individual
ratings and checks that every final label matches the study label file.
