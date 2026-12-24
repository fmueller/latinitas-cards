---
id: T-285-record-explicitly-delegated-agent-card-review
title: Record explicitly delegated agent card review
status: todo
priority: high
spec_ref: specs/v0.5.1.md#delegated-agent-review
dependencies:
    - T-207-approve-deck-workflow-contract-and-calibration
    - T-294-disclose-meaning-on-the-answer-side
updated_at: "2026-12-22T00:40:00Z"
---

# T-285-record-explicitly-delegated-agent-card-review Record explicitly delegated agent card review

## Description

Deliver FR-10 for pipeline cards through the approved shared decision adapters,
acceptance readers and pipeline public review/preview/export/report commands. T-295
owns the bridge for externally authored cards. Reuse the existing store.
T-206 encodes FR-10's confirmed mandate, independent-check and input-path policy in
versioned schemas/commands/adapters; T-207 approves those exact technical revisions.
Do not invent policy in this consumer.
Runs second because the spec makes it the must-have after FR-9. Stop when a pipeline
card passes review, export, refusal and revocation.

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
  inputs regain eligibility after reversible controls; revoked authority requires
  a new explicit valid mandate. Agreement never supplies missing linguistic evidence.
- Enforce project/source/kind scope without routine per-card human signoff. Use an
  author plus one initially blind separate-session reviewer; model diversity is
  optional. Escalate objections to a second reviewer and source-based resolution,
  never majority approval. Corrected content receives fresh independent review.
- Retain source justification and CLTK disagreements. Test partial batch progress,
  same-session review refusal, unresolved two-versus-one disagreement, explicit expiry,
  no artificial expiry for unchanged mandates and affected-only policy/reference drift.
- After a mandate extension, refuse old bindings that lack current scope validation.
  Refuse `curated/1` cards even under a mandate for all recipes.
- Store the reviewer's exact input or match its digest to a regenerable verdict-free
  packet, and refuse input that contains the author's verdict. State that session
  identity is self-asserted.
- An unrelated package code change keeps decisions valid; a changed checking rule
  invalidates affected ones without a manual version change.
- Reuse and revocation emit receipt/manual handoff obligations without claiming an
  installed Anki change. Existing automatic/human records and historical readers
  remain compatible or explicitly refuse unsupported versions, never relabel them.
- Reject unscoped kinds/versions, including authored input until T-295. No new
  dispatch/spending/import/destination-edit grant follows from review.
- Follow-ups from the contract review, approved with T-207. They add to §14 of
  `docs/v0.5.1-contract-proposal.md`:
  - Export also refuses on `mandate_conflict` and writes no receipt, for example after
    two delegation directories that extended the same mandate were merged.
  - The run report (`build_report`) and `human_review.packet` use the same `undetermined`
    list as `pipeline handoff`. Damage never produces a manual action there.
  - If several records qualify, the decision named in the newest receipt keeps supplying
    the decision ID while it still qualifies; otherwise the oldest one does.
  - The refusal message and the documentation say that a person's acceptance of the card
    lifts a refusal caused only by a damaged delegated decision file. If an earlier receipt
    names that decision, the note then leaves the run for good.

## Verification Notes

Use public commands and persisted records/receipts for the positive and negative
matrix in FR-10; preserve historical reader and human/automatic compatibility tests.
Read FR-10, the approved T-206 delegation contract, acceptance.py, shared decision
adapters and pipeline command seams. One review-to-export slice stops at offline
handoff; T-216 owns integrated native qualification. Context fit is unverified
because executor capacity is unknown. No actual provider/network or private data
required. Run the mandatory ruff → mypy → pytest chain.

## Implementation Notes
