# Failure-labelling procedure

All 1,100 unsuccessful runs were assessed using the same evidence-based
procedure: two independent blind model ratings, evidence enrichment when
a reviewer abstained, and adjudication of disagreements. The final labels
are in `../failure_labels_100.csv`; individual ratings and decision
rationales are in `audit_records.csv`.

## Reviewers

| Role | Recorded model identifier | Run evidence supplied |
|---|---|---|
| Rater A | `claude-sonnet-5` | Rubric and evidence pack |
| Rater B | `claude-haiku-4-5-20251001` | Rubric and evidence pack |
| Adjudicator | `claude-sonnet-5` | Rubric, evidence pack, and both ratings |
| Spot-check verifier | `claude-sonnet-5` | Rubric, evidence pack, and agreed label |

Model identifiers are taken from provider-returned `message.model`
fields in the execution transcripts. The reviewer runner was Claude Code
2.1.227. Sonnet records specify high reasoning effort; both reviewers'
transcripts contain thinking blocks.

Each initial rating invocation used a separate context. The two raters
received identical evidence packs that excluded existing labels and each
other's ratings. Grading information was limited to the fact that the run
was unsuccessful. Adjudication and spot-check invocations also used
separate contexts, with the evidence specified above.

## Evidence preparation

Automated scripts extracted diagnostic indicators from proxy records,
execution trajectories, and submitted patches. Each run's evidence pack
contained:

- The task problem statement and harness workflow type.
- A condensed trajectory and action-repetition signatures.
- Excerpts from the final exchange and submitted patch.
- Model-call count, wall-clock duration, output-truncation indicators,
  completion-token count, and token-budget flag.
- File-level overlap between the submitted and gold patches.

The pack builders retain all summarized steps for trajectories of at most
55 steps. For longer trajectories they retain the first 10 and last 40,
with an explicit omission marker. Final-exchange text is capped at 4,000
characters, final tool-call text at 1,500, and patch text at 3,000.

Indicators support interpretation rather than determine the label.
Reviewers were instructed to distinguish absent evidence in a condensed
pack from evidence that an event did not occur. Repetition signatures
likewise support inspection rather than establish ineffective repetition
by themselves.

## Rubric and prompts

The [rubric](../../rubric/RUBRIC.md) defines five mutually exclusive
categories, applied in order. Each run receives the first matching label.
Reviewers extract claims and checks before classification and apply the
rubric's falsifiability rule for insufficient validation. Class 0 denotes
abstention when the supplied evidence does not support a decision.

The frozen rating instruction is `prompts/rater_instruction_v3.txt`.
It contains the rubric and output schema used throughout the campaign.
Its SHA-256 is
`53f5c858bd5aa7d3b5cb8b23a0a4152b87c707ea59982bbce6641b3c27442f45`.

| Purpose | File |
|---|---|
| Rating instruction and output schema | `prompts/rater_instruction_v3.txt` |
| Initial rating wrapper | `prompts/rater_batch.txt` |
| Adjudication | `prompts/adjudication.txt` |
| Evidence-enriched re-rating | `prompts/enrichment_rerating.txt` |
| Agreed-case spot-check | `prompts/spot_check.txt` |
| Runner base subagent instruction | `prompts/runner_system_base.txt` |

Task-prompt files preserve the invocation text verbatim. Their `SOURCE:`
headers identify the source transcript and are not part of the prompt.
The base runner instruction is stored as source text; Claude Code
assembles environment and tool instructions at runtime.

Adjudicators follow the ordered rubric, prefer quotable evidence, and
select the best-supported label without favoring either rater. They may
select a third label when neither rating is supported.

## Rating, enrichment, and adjudication

1. Both raters independently assign a class from the same evidence pack.
   Initial invocations normally process up to six runs.
2. When a reviewer abstains, the pack is enriched with runner metadata,
   including graded-patch length, return codes, stage return codes, and
   timeout flags. The abstaining reviewer then repeats the assessment.
3. Rating coverage is completed before agreement is calculated. The
   campaign included 31 evidence-enriched re-ratings and completion of
   one initially omitted rating.
4. Matching ratings supply the final label, subject to the agreed-case
   spot-check. Disagreements undergo separate adjudication using both
   completed ratings, the run evidence, and the same rubric.
5. The final label and adjudication rationale are recorded in
   `audit_records.csv`.

## Agreed-case spot-check

A model verifier separately assessed 48 agreed cases, with extra sampling
of empty-patch class-3 agreements. The verifier saw the agreed label and
re-derived the classification from the evidence. It confirmed 47 labels
and corrected one; the decision rationale is recorded with the
`spot-check` flag.

This was a model-based spot-check, not human validation. Inter-model
agreement measures consistency rather than independent label accuracy.

## Coverage and agreement

The campaign covered all 1,100 runs in two stratified random batches
drawn without replacement, using seeds 20260920 and 20260921 and
stratifying by prior class mix. Prior classes were used for batching,
not included in the reviewers' evidence. Both batches used the same
rubric, rating instruction, reviewer models, and decision rules.

After evidence enrichment and completion of rating coverage, and before
adjudication:

| Measure | Value |
|---|---:|
| Runs with two completed ratings | 1,100 |
| Exact agreements | 784 (71.3%) |
| Unweighted Cohen's kappa | 0.600 |
| Disagreements adjudicated | 316 |

Cohen's kappa measures chance-corrected agreement between the two model
reviewers across the five nominal categories. It is unweighted because
the category order specifies decision priority, not an ordinal scale.
For each category, expected agreement is the product of the two raters'
separate category proportions, summed across categories. With observed
agreement `784/1100` and expected agreement `0.282056198347`,
`kappa = (observed - expected) / (1 - expected) = 0.599867389883`,
reported as `0.600`. This measures inter-model consistency, not label
correctness or equivalence to human judgments.

The values and rater category counts are recorded in `agreement.json`
and recomputed from the individual ratings by `scripts/verify_release.py`.
Reference: J. Cohen, "A Coefficient of Agreement for Nominal Scales,"
*Educational and Psychological Measurement*, vol. 20, no. 1, pp. 37–46,
1960. [doi:10.1177/001316446002000104](https://doi.org/10.1177/001316446002000104).

## Implementation records

`evidence_pack_builders/t300.sh` and `t800.sh` contain the executed
inline pack-building commands. `evidence_pack_builders/assemble_block.py`
contains the batch assembly code for ratings, adjudication packets, and
enrichment. Paths in these source artifacts refer to the campaign's
execution workspace; inspect the code before adapting it to another
environment.

The runner implementation is identified by:

- Version: Claude Code 2.1.227.
- Embedded build commit: `5ecc7d5389d8b682652d0ea32eadd3e0eb537ee8`.
- Native npm tarball SHA-256: `6d2f150739b9291ef454c4b90d84bdfed45a2529b0201695cc2b8d7bc157014b`.
- Binary SHA-256: `7432511ba3be818e01f23f6eef8630d214a8b618451e188c3c7d61a987eef6c7`.

The packaged review records contain 2,200 completed ratings, all 316
adjudication decisions, the corrected spot-check rationale, and the final
1,100 labels. The task prompts and pack-building sources document how
the review inputs and decisions were produced.
