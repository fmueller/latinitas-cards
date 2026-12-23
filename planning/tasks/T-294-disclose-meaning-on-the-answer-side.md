---
id: T-294-disclose-meaning-on-the-answer-side
title: Disclose meaning on the answer side
status: todo
priority: high
spec_ref: specs/v0.5.1.md#independent-meaning-presentation
dependencies:
    - T-284-separate-prompt-meaning-from-answer-disclosure
updated_at: "2026-12-22T23:45:00Z"
---

# T-294-disclose-meaning-on-the-answer-side Disclose meaning on the answer side

## Description

Deliver FR-9's second slice: show the meaning on the answer side behind an accessible
disclosure. This changes reference templates, so it needs the approved layout migration.
Own reference_templates.py until T-214 publishes the result.

## Acceptance

- Persist the back-disclosure choice separately from front visibility. Cover all four
  combinations, saved reopen, overrides and unchanged defaults. Empty Meaning creates
  no empty control.
- German/English, light/dark: Enter and Space toggle a focused disclosure without
  grading, and ordinary review keys still work. The front leaks no meaning.
- Preserve note/card identities, verb ordinals, warnings and evidence. Publish explicit
  layout and manual update instructions; never install or replace templates.
- Choose the back disclosure through public `setup`, as T-206's approved contract
  defines. Register the changed layout as a managed layout: capture and planning
  recognize it and handle the previous layout as the contract states.
- Reject incompatible or stale update inputs with actionable diagnostics, and describe
  rollback from a closed-collection backup.

## Verification Notes

Inspect browser renders and record the keyboard interaction. T-216 owns the actual
native update and history preservation. Context fit is unverified.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes
