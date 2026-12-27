---
id: T-291-approve-calibration-reference-and-evaluation
title: Approve calibration reference and evaluation evidence
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#evidence-proposals-and-reviewed-calibration
dependencies:
    - T-290-design-calibration-reference-and-evaluation
updated_at: "2026-12-27T08:17:54Z"
---

# T-291-approve-calibration-reference-and-evaluation Approve calibration reference and evaluation evidence

## Description

Maintainer-only gate for calibration. Remain blocked until the maintainer decides. Only
T-211, T-293 and the final acceptance chain wait for it, not the other features.

## Acceptance

- Record the maintainer's decision on the exact T-290 revision: reference and rights,
  or the user-supplied schema; evaluation criteria and judges; and the receipt path.
- "Not evaluable" is a valid decision. It lets T-211 deliver whatever source remains
  usable and T-293 finish with calibration disabled.
- Do not self-unblock. An agent recommendation or finished draft is not a decision.

## Verification Notes

Inspect the maintainer decision and the exact referenced revision.

## Implementation Notes

- 2026-12-22T00:31:21Z: maintainer-only calibration approval: accept the exact T-290 reference, rights, evaluation criteria and judges, or record calibration as not evaluable
- 2026-12-27T08:17:40Z: Maintainer decided on 2026-12-27: calibration not evaluable for v0.5.1; decisions 2 to 4 of the calibration plan approved as recommended

### Maintainer decision

On 2026-12-27 the maintainer, Felix Müller, answered the approval request in the
[loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a):

> Yes to both: suggestions only, and add the deck file task

"Suggestions only" answers the first question, which covered decisions 1 to 4 of the plan.
The second question created T-306. An agent recorded this decision; it did not make it.

### What is decided

The decision applies to `docs/v0.5.1-calibration-plan.md` at commit
`31526a10fb00d438fcad28b52d41dfe3c2c8cdd9`, SHA-256
`0a0000205463386206cbef04c8fc0371325b1979fac058dd7ecc3bcfc07da880`.

1. Calibration is not evaluable for v0.5.1 and stays off. No qualified judge is named.
2. The package may contain the table of 1,185 Lewis & Short verbs with its licence notice
   and credit. Bennett stays as it is. The maintainer was told that two licence questions
   are open: whether the publisher's extra terms are binding, and whether a separate file
   keeps the table's licence apart from the program's.
3. A form in `-ātum` is explained as a PPP only if the dictionary marks the verb as
   transitive.
4. Only regular verbs like `laudāre` with long marks, and no translations.

Decisions 5 to 8 (judge, pass criteria, learner sample, receipt path) were not decided. They
matter only if the maintainer names a judge later. The additions to the frozen contract that
the plan lists for calibration are therefore not approved.

The plan still calls itself a proposal. This record supersedes that wording for decisions 1
to 4, and the decided bytes stay unchanged.
- 2026-12-27T08:17:54Z: verification pass
