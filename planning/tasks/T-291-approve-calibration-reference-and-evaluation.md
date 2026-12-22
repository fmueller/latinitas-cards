---
id: T-291-approve-calibration-reference-and-evaluation
title: Approve calibration reference and evaluation evidence
status: blocked
priority: medium
spec_ref: specs/v0.5.1.md#evidence-proposals-and-reviewed-calibration
dependencies:
    - T-290-design-calibration-reference-and-evaluation
updated_at: "2026-12-22T00:31:21Z"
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
