---
id: T-293-accept-claims-through-reviewed-calibration
title: Accept claims through reviewed calibration
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#evidence-proposals-and-reviewed-calibration
dependencies:
    - T-211-propose-cited-morphology-and-reuse-reviewed
    - T-195-track-export-receipts-and-installed-card
    - T-295-bridge-authored-cards-into-delegated-review
    - T-301-build-the-usual-forms-of-meus-filia-and-dea
    - T-307-keep-deck-decisions-when-rows-move
updated_at: "2026-12-22T00:40:00Z"
---

# T-293-accept-claims-through-reviewed-calibration Accept claims through reviewed calibration

## Description

Deliver FR-2's bounded, reviewer-authorized calibration on top of T-211's proposals,
through v0.5.0 decisions, whole-assertion gates and receipts/handoff. Two results
complete this task: calibration accepted on approved evidence, or calibration recorded
as failed or not evaluable and left disabled.

## Acceptance

- If T-291 approves the evidence: a regular a-conjugation fixture gains accepted label,
  segmentation and explanation through a recorded calibration, without entering every
  value. Record reviewer, sample, scope, claim classes, versions and the exact
  calibration link for every reused decision.
- Execute the approved independent held-out evaluation once. Failed or not-evaluable
  evidence leaves calibration disabled, records the reason and gives the limitation
  text for T-217. Never lower the standard to obtain a pass.
- Whatever the result, irregular, out-of-scope, contradictory and reference-missing
  cases stay withheld, and no claim is accepted without an individual decision or an
  enabled calibration.
- If calibration is enabled, source, reference, pattern or policy changes invalidate
  affected reuse. Withdrawal lists installed semantic identities through the receipt
  path approved in T-291, because `generate --profile` writes no receipts today. CSV
  omission is never reported as repair.

## Verification Notes

Use independently judged positive/negative fixtures. For the disabled result, prove
that calibration cannot authorize a card and that individual review still works. T-216
owns installed-card withdrawal when calibration is enabled.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

- On 2026-12-27 T-291 recorded calibration as not evaluable. Deliver the disabled result: no
  evaluation run, no calibration record or command, no receipt and no contract addition.
