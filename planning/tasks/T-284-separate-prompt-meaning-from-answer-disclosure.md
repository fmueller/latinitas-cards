---
id: T-284-separate-prompt-meaning-from-answer-disclosure
title: Separate prompt meaning from answer disclosure
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#independent-meaning-presentation
dependencies:
    - T-207-approve-deck-workflow-contract-and-calibration
    - T-215-persist-setup-terminology-and-warn-on-misleading
updated_at: "2026-12-08T23:41:42Z"
---

# T-284-separate-prompt-meaning-from-answer-disclosure Separate prompt meaning from answer disclosure

## Description

Deliver FR-9 after the exact T-206 contracts are approved through T-207 and the
existing profile/setup consumers are available. Own one end-to-end presentation
slice across profile persistence, cards.py rendering, CSV fields and reference
templates; do not change linguistic generation, source mappings or Anki transport.

## Acceptance

- Persist independent front-meaning visibility and back-meaning disclosure choices
  under the approved profile/template contract. Defaults and unchanged profiles
  retain existing output. Keep stored Meaning intact rather than clearing its mapping.
- Completion and recognition fronts omit hidden Meaning entirely, including hidden
  markup/accessibility labels; answer disclosure retains it. Cover both choices,
  empty Meaning, saved reopen and explicit override precedence.
- Preview/export agree; German/English light/dark and keyboard disclosure checks
  show no grading side effects or front leakage. Preserve warnings and evidence.
- Preserve note/card identities and verb ordinals. Revalidate actual approval
  bindings instead of treating identity continuity as rendered-approval continuity.
  Publish explicit compatible layout/manual update instructions; never install templates.
- Reject incompatible/stale update inputs with actionable diagnostics and specify
  closed-backup rollback. T-216 owns actual native update/history preservation.

## Verification Notes

Use public preview/generate with contrasting profile fixtures and unchanged-profile
goldens; inspect browser renders and keyboard interactions. Required reading:
FR-9, approved T-206 presentation/migration contract, profile.py, cards.py and
reference template/update seams only. Follow existing tests before creating files.
One presentation slice has an independent offline acceptance; native integration
belongs to T-216. Executor context capacity is unknown: fit is unverified until
the implementation owner checks this bounded reading set. No private data required.

## Implementation Notes
