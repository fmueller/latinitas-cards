---
id: T-295-bridge-authored-cards-into-delegated-review
title: Bridge authored cards into delegated review
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#delegated-agent-review
dependencies:
    - T-285-record-explicitly-delegated-agent-card-review
updated_at: "2026-12-22T00:40:00Z"
---

# T-295-bridge-authored-cards-into-delegated-review Bridge authored cards into delegated review

## Description

Extend T-285's delegated review to externally authored cards in the current `authored`
format, through the bridge approved in T-207. Reuse its decisions, mandate checks and
reports; add no second store.

## Acceptance

- Bind exact authored content, render, provenance and delegated decisions. An eligible
  authored card passes review, preview and learning CSV with its delegated origin shown.
- Refuse changed content, changed provenance, unsupported input versions, card kinds
  outside the mandate and `curated/1` cards.
- Structural `authored export` stays separate from delegated eligibility, and structural
  validity never grants acceptance.
- Delegated authored exports write receipts with their own origin. Revocation or changed
  content produces the manual handoff without claiming an installed Anki change.
- Existing authored imports, note identities and historical receipt readers keep their
  behaviour or refuse unsupported versions explicitly.

## Verification Notes

Exercise public commands for the positive journey and each refusal. Read FR-10, the
approved bridge contract, authored_import.py, authored_export.py and export_receipts.py.
Context fit is unverified.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes
