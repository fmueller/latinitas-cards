---
id: T-211-propose-cited-morphology-and-reuse-reviewed
title: Propose cited morphology and reuse reviewed calibrations
status: todo
priority: high
spec_ref: specs/v0.5.1.md#evidence-proposals-and-reviewed-calibration
dependencies:
    - T-210-round-trip-individually-attested-claim-review
    - T-213-retain-checkpoints-and-valid-reviews-across
    - T-291-approve-calibration-reference-and-evaluation
    - T-188-check-mapped-deck-evidence-with-latin-rules-and
    - T-190-gate-complete-card-assertions-on-accepted-evidence
updated_at: "2026-12-22T00:40:00Z"
---

# T-211-propose-cited-morphology-and-reuse-reviewed Propose cited morphology and reuse reviewed calibrations

## Description

Deliver FR-2's cited proposals through v0.5.0 rules and evidence adapters, using the
reference or user-supplied schema approved in T-291. No second store. Nothing becomes
accepted in this task; T-293 owns calibration.

## Acceptance

- Propose segmentation, explanation and form translation with citable source locator,
  version/checksum, value and applicability binding. Missing coverage stays
  unsupported; proposals never imply acceptance.
- Proposals appear in the review sheet from T-210 and can be accepted or rejected
  individually there. Translations need their own evidence.
- Irregular, out-of-scope, contradictory and reference-missing fixtures show no
  proposal, with a reason.
- Source or reference changes invalidate affected proposals and decisions only;
  `claims inspect --check` fails closed.
- If T-291 records that no reference is usable, support only its user-supplied schema
  and test it with a redistributable fixture. If it approves neither, deliver only the
  unsupported result and its reporting.

## Verification Notes

Use approved references and contrasting positive/negative fixtures; inspect provenance
and drift.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes
