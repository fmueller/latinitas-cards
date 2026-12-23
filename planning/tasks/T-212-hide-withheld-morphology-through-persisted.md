---
id: T-212-hide-withheld-morphology-through-persisted
title: Hide withheld morphology through persisted presentation settings
status: todo
priority: high
spec_ref: specs/v0.5.1.md#withheld-analysis-presentation
dependencies:
    - T-210-round-trip-individually-attested-claim-review
    - T-198-present-acceptance-evidence-and-morphology-without
updated_at: "2026-12-22T23:45:00Z"
---

# T-212-hide-withheld-morphology-through-persisted Hide withheld morphology through persisted presentation settings

## Description

Deliver FR-2 presentation-only hide/neutral modes through approved profile and
managed CSS/layout contracts. Preserve the old default.

## Acceptance

- Cover the answer panel, the Principal Parts field and serialized analysis data. A
  completion front keeps its neutral review marker for a withheld role.
- Persist presentation mode. Hide mode contains no withheld placeholders there; neutral
  mode shows at most one line. Accepted analysis remains visible in mixed cards.
- Choose the mode the way T-206's approved contract defines, through public `setup`.
  Reconfiguring keeps the saved mode unless changed.
- Hiding never accepts claims, changes decisions or unlocks cards. Preserve identity
  and retained fields; installed-template changes require explicit migration.
- Render default/hidden/neutral/mixed states in German/English light/dark without
  front leakage; managed plans bind the effective setting, no user CSS edits needed.

## Verification Notes

Inspect rendered screenshots and DOM for all affected states; exercise/record any
disclosure keyboard/pointer behavior. Check regeneration and supported managed-plan
identity/decision invariance. T-216 owns native evidence. Run mandatory ruff → mypy
→ pytest chain and follow full spec compatibility/evidence/permission boundaries.

## Implementation Notes
