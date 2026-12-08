---
id: T-285-record-explicitly-delegated-agent-card-review
title: Record explicitly delegated agent card review
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#delegated-agent-review
dependencies:
    - T-207-approve-deck-workflow-contract-and-calibration
    - T-284-separate-prompt-meaning-from-answer-disclosure
updated_at: "2026-12-08T23:41:42Z"
---

# T-285-record-explicitly-delegated-agent-card-review Record explicitly delegated agent card review

## Description

Deliver FR-10 through the approved shared decision adapters, acceptance readers
and pipeline public review/preview/export/report commands. Reuse the existing store.
T-206 resolves mandate, independent-check, schema/command and authored-input bridge
choices; T-207 approves those exact revisions. Do not invent policy in this consumer.
Run after T-284 to serialize overlapping profile/presentation/export contracts.

## Acceptance

- Record explicit scope-bound mandates, exact content/source/render/evidence bindings,
  named agents/model/config versions and independent individual judgments/reasons.
  Use distinct agent-delegated origin and approved export policy, never human origin
  or --attest-human-review; document self-asserted identity limits.
- Execute the complete authorized-card preparation → independent check → decision →
  preview → eligible CSV path under the approved contract, with visible provenance.
  Test real positive fixtures, not only refusal of unapproved records.
- Withhold missing/expired/revoked/out-of-scope mandates, changed bindings, incomplete
  checks, conflict/inconclusive results and unknown origins. Restored unchanged valid
  inputs regain eligibility; agreement never supplies missing linguistic evidence.
- Reuse and revocation emit receipt/manual handoff obligations without claiming an
  installed Anki change. Existing automatic/human records and historical readers
  remain compatible or explicitly refuse unsupported versions, never relabel them.
- Implement only the external-authored bridge selected by approved T-206 contracts;
  bind exact authored content to review provenance or clearly refuse it. Structural
  authored validation alone is not an acceptance seal. No new dispatch/spending grant.

## Verification Notes

Use public commands and persisted records/receipts for the positive and negative
matrix in FR-10; preserve historical reader and human/automatic compatibility tests.
Read FR-10, the approved T-206 delegation contract, acceptance.py, shared decision
adapters and pipeline command seams; authored modules only for the selected bridge.
One review-to-export slice stops at offline handoff; T-216 owns integrated native
qualification. Context fit is unverified because executor capacity is unknown;
if the approved bridge cannot fit this cycle, split it before execution rather than
drop its positive acceptance. No actual provider/network or private data required.

## Implementation Notes
