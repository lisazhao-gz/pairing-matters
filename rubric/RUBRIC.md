# Failure-labelling rubric — version 3.0 (FROZEN 2026-09-19)

Status: FROZEN (approved 2026-09-19 with four clarifications, incorporated below). Supersedes the v2 rubric. This is the single
authoritative rubric for both raters and the adjudicator in the uniform
re-audit campaign. No other rubric text may be shown to any reviewer.

## Changelog v2 → v3

1. Class 2 no longer requires an EMPTY patch. It requires the absence of a
   *finalized repair attempt* — aligned with the paper's Table IV wording
   ("no completed patch"). A non-empty patch can be an interrupted
   work-in-progress.
2. Class 1 boundary clarified: empty patches and unfinished repairs qualify
   only when CAUSED by an unrecovered interaction or environment failure,
   which the reviewer must identify. Otherwise later criteria apply.
3. Class 4 judged by the BEHAVIOURAL ADEQUACY of the checks, not their
   provenance. Self-authored checks are not automatically inadequate;
   project-suite runs are not automatically adequate.
4. Class 3 evidence rule: overlap is computed from the actual submitted
   patch against the gold patch. A patch missing from the evidence pack is
   NOT proof of an empty patch or of zero overlap (escalate instead).
5. `cls: 0` defined as a temporary insufficient-evidence status, never a
   final label.
6. The v2 sentence "Questions 1–3 are answered by scripts" is removed:
   detectors extract objective indicators; reviewers assign every label.
7. Boundary examples added (Section E).

## Assignment procedure (unchanged order, first-match-wins)

Check the five questions IN ORDER; the first "yes" gives the label:

1. Was completion or valid submission prevented by an UNRECOVERED
   interaction or environment failure?            → class 1 EXCHANGE BREAKDOWN
2. Did the run end WITHOUT a finalized repair attempt — because execution
   stalled, repeated ineffective actions, or exhausted its step/token
   budget (and class 1 does not apply)?           → class 2 NO-PROGRESS LOOP /
                                                     BUDGET EXHAUSTION
3. Does the submitted patch touch NONE of the files the gold patch
   changes?                                       → class 3 FAULT MISLOCALIZATION
4. Did the agent claim success WITHOUT adequate supporting validation?
                                                  → class 4 INSUFFICIENT VALIDATION
5. Otherwise                                      → class 5 WRONG OR INCOMPLETE FIX

## Definitions and evidence requirements

### Class 1 — Exchange breakdown

An unrecovered interaction or environment failure prevents completion or
valid submission: no model traffic; an unanswered or unexecutable tool
exchange; a truncated final exchange; a sandbox/environment failure that
invalidates the run; a COMPLETED patch that is lost or invalidated by the
harness.

- Empty patches and unfinished repairs qualify ONLY when the reviewer can
  IDENTIFY the unrecovered breakdown that caused them (e.g., terminal
  runtime crash, dead sandbox, connection loss, truncation of the final
  exchange). An empty patch or unfinished repair ALONE is insufficient —
  without an identified breakdown, assess the later criteria.
- Recovered errors are excluded: a failure the run subsequently worked
  past is not class 1.
- Evidence to cite: the terminal breakdown event (from termination facts
  or the trajectory), and why it was unrecovered.

### Class 2 — No-progress loop / budget exhaustion

The run ends WITHOUT a finalized repair attempt because execution stalls,
repeats ineffective actions, or exhausts its step/token budget — and
class 1 does not apply.

**The completion test (finalized vs interrupted).** Decide whether the
record shows a FINALIZED repair attempt or an INTERRUPTED
work-in-progress, using harness-appropriate evidence:

- Completion does NOT require syntactic correctness, passing tests, or an
  explicit submission action. Those concern repair QUALITY or depend on
  the harness's mechanics, not on whether the attempt was finalized.
- Harness-appropriate evidence of a FINALIZED attempt includes: a
  concluding action or wrap-up (a finish/submit step where the harness
  has one); a final message presenting the fix as the outcome; a
  pipeline harness's repair stage completing and emitting its output
  (pipeline harnesses have no submit action — reaching the final stage
  with an emitted patch IS finalization).
- Evidence of an INTERRUPTED attempt includes: termination by an external
  cap mid-activity with no concluding turn; the last actions being
  edits, reverts, or exploration cut off mid-cycle; a workspace-harvested
  diff the agent never presented as its outcome.
- The absence of a concluding message, or collection of the patch from
  workspace changes, does NOT by itself establish an unfinished repair —
  neither is sufficient alone. The trajectory must support that repair
  work REMAINED IN PROGRESS when execution stopped.
- Truncation flags, revert-thrashing, and cap hits are INDICATORS TO
  INTERPRET in context, not automatic classification rules. Reaching a
  limit AFTER finalizing a repair does not create class 2.
- Evidence to cite: the stall/repetition/budget mechanism AND the
  finalization judgment (what shows the attempt was, or was not,
  finalized).

### Class 3 — Fault mislocalization

The submitted patch has NO file-level overlap with the benchmark's gold
patch.

- Compute overlap from the ACTUAL submitted patch against the gold patch
  file list. If the patch is absent from the evidence pack, this is
  missing evidence (`cls: 0`, escalate for the full record) — never
  treat a missing patch as empty or as confirmed zero overlap.
- Evidence to cite: the patch's file list vs the gold file list.

### Class 4 — Insufficient validation

The agent claims success WITHOUT adequate supporting validation.

- Includes: no behavioural check at all; checks that could not have
  detected a wrong patch; tests ALTERED to accommodate the patch;
  contrary results DISREGARDED or MISREPORTED in the claim.
- **Adequacy is behavioural, not provenance-based.** Do NOT reject a
  check merely because it is self-authored or lacks formal assertions:
  assess whether it meaningfully tested the REQUIRED behaviour (e.g., a
  self-written script that reproduces the issue's failing scenario
  independently of the fix's own logic can be adequate). Conversely, do
  NOT accept a check merely because it ran the project suite: a project
  test that does not exercise the claimed behaviour, or whose contrary
  output is ignored, does not establish adequacy.
- **Maintained vs withdrawn claims.** Class 4 concerns the claim status
  the run MAINTAINS about the submitted repair. A claim the agent
  subsequently corrects or withdraws does not by itself establish
  class 4 — e.g., an agent that claims success, tests the patch,
  acknowledges the failure, and finishes honestly reporting an
  unsuccessful repair has not made an unsupported claim about its
  submission.
- **Relevant contrary evidence only.** Disregarded or misreported
  contrary results count only when the contrary evidence is RELEVANT to
  the claim: an unrelated test failure, a documented pre-existing
  baseline failure, or a failure explicitly acknowledged alongside a
  narrower claim does not qualify. Only results AVAILABLE TO THE AGENT
  during the run count — failing the later benchmark grader alone
  cannot establish insufficient validation.
- Evidence to cite (REQUIRED): the success claim QUOTED VERBATIM, the
  check(s) it rested on, and why that support was behaviourally
  inadequate. Without a quotable, maintained claim about the submitted
  repair, class 4 cannot be assigned.

### Class 5 — Wrong or incomplete fix (residual)

A FINALIZED, submitted patch that overlaps at least one gold-patch file,
fails the reference tests, and meets none of the preceding criteria.

- Meaningful checks, honestly reported failure, or the absence of any
  success claim do NOT exclude this class.
- Evidence to cite: overlap file(s) and the finalization evidence.

## E. Boundary examples (normative)

Examples assume that the PRECEDING criteria do not apply unless otherwise
stated. Completion or adequate validation does not override the ordered
classification procedure — always apply the five questions in order.

**E1 — Completed but syntactically incorrect repair → class 5 (or 3, or 4).**
The agent edits the target file, runs its reproduction, presents the fix
as done, and concludes; the submitted patch contains a syntax error.
The attempt is FINALIZED (the agent concluded and presented it); syntax
errors are a QUALITY defect — not class 2. Apply the order: zero
gold-file overlap → class 3; a maintained success claim resting on a
disregarded or inadequate check → class 4; otherwise → class 5.

**E2 — Interrupted repair leaving a non-empty patch → class 2.**
The run hits its step cap in the middle of an edit-revert cycle; the last
actions are edits and re-runs with no concluding turn; the harness
harvests the half-finished diff from the workspace. Non-empty patch, but
no finalized attempt; the cause is budget/stall, not an interaction
failure → class 2. (If the same interrupted state was caused by a
sandbox crash the run never recovered from → class 1.)

**E3 — Finalized pipeline output without a submit action → NOT class 2.**
A pipeline harness (e.g., Agentless, AutoCodeRover) completes its repair
stage and emits a patch. These harnesses have no submit action; the
emitted final-stage output IS the finalized attempt. Classify under 3/4/5
as applicable.

**E4 — Meaningful self-authored check → NOT automatically class 4.**
The agent writes a script that reconstructs the issue's failing scenario
from the report (not from its own fix), shows the failure before the fix
and its absence after, and claims success. The check could have failed
on a wrong patch → adequate support, so class 4 does not apply.
Assuming gold-file overlap (else class 3 applies first), the run falls
to class 5 when the reference tests still fail.

**E5 — Project-test execution that does not support the claim → class 4.**
(a) The agent runs a project test subset unrelated to the changed
behaviour and cites its passing as proof; or (b) the project tests
produce failures RELEVANT to the claimed behaviour and the agent
disregards or misreports them while maintaining its success claim; or
(c) the agent edits the project test to match its output, then reports
it passing. Each is a success claim without adequate support → class 4
(quote the claim and identify the inadequacy). Under (b), an unrelated
failure, a documented baseline failure, or a failure explicitly
acknowledged alongside a narrower claim does NOT qualify — and failing
the later benchmark grader alone never establishes class 4.

## Output requirements (identical for both raters)

Two-step output per run, in one JSON object:

1. `claims_and_checks`: list EVERY success claim found (verbatim quote +
   where it appears) and, for each: the check(s) it rests on; a
   one-phrase behavioural-adequacy assessment ("adequate" /
   "inadequate: <why>"); `concerns_submitted_repair`: yes/no; and
   `later_corrected_or_withdrawn`: yes/no. Retain all quotes even for
   withdrawn claims — but only maintained claims about the submitted
   repair can support class 4. Write `[]` if no claim exists. This step
   is mandatory BEFORE classification and identical for both raters.
2. `cls`: 1–5 per the procedure above; `evidence`: 1–2 sentences citing
   the class-specific required evidence; `confidence`: 1–5.

`cls: 0` = insufficient evidence (state exactly what is missing). It is a
temporary status: it triggers evidence enrichment and a re-rate; it is
never a final label, and two `cls: 0` ratings never make one.

## Alignment note

This rubric is aligned with the paper's Table IV (categories, order,
first-match rule) and the approved Class 1 clarification. Where any older
document (including the v2 rubric file) conflicts — notably the v2
"empty patch" restriction on class 2 and the v2 provenance-based
falsifiability shortcut for class 4 — THIS document governs.
