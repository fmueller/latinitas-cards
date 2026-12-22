---
id: T-287-enable-disabled-card-slots
title: Enable disabled card slots as approved card additions
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#approved-card-additions-for-disabled-slots
dependencies: []
updated_at: "2026-12-22T00:40:00Z"
---

# T-287-enable-disabled-card-slots Enable disabled card slots as approved card additions

## Description

A managed destination cannot gain a card for a slot that its note leaves
disabled. For example, a note imported without a perfect passive participle
has empty `CompletionPPPEnabled`/`RecognitionPPPEnabled` fields and no PPP
cards. When regeneration later supplies the PPP, `managed plan` reports an
`add` card effect, `managed approve` refuses it, and the journal rejects it as
an unsupported content-only card set change. The learner has no supported way
to add those cards without losing the existing note's identity or history.

Support an explicitly approved addition of cards for frozen, already installed
slots whose eligibility guard becomes non-empty. Keep the existing note type,
template ordinals and user presentation (CSS and backs) unchanged. Do not
install, replace or migrate templates, and do not add slots that the bound
layout lacks.

Deliver FR-11. It needs no T-206 contract and may run while T-207 is blocked, but not
in the same checkout as another active task.
The existing v0.2.0 contract in `specs/v0.2.0.md#safe-update-application`
already requires expected-row enumeration for card additions.

## Acceptance

- `managed plan` lists each addition as an individually approvable operation
  that binds the guard, prompt and answer values with the expected semantic
  key, template name and ordinal. Approving content alone never enables a slot.
- Emission refuses additions for unknown, repurposed or missing template slots,
  for retired objects, and for stale snapshots, baselines or approvals. A sibling
  card the user suspended neither blocks an addition nor changes.
- If the note's Principal Parts text would still show a review marker for the added
  part, the plan says so and offers that field update as its own operation.
- Observation confirms exactly the approved new card rows: one per approved
  slot, new card IDs, new-card scheduling and no review history. Every
  existing card row, review log, note ID, GUID, LatinitasID, Personal Notes
  digest, tag set, deck option and the observed CSS/back digests stay
  unchanged. Missing, extra or differently bound cards leave the operation
  unresolved for reconciliation, never replay.
- Disabling or clearing a slot stays an unsupported retirement.
- Native evidence on a disposable collection covers a note gaining both PPP
  cards with existing cards that have reviews and customized CSS/backs. It
  records the Anki client/version used; Desktop import dialogs and Anki 26.11
  are separate claims unless exercised.
- User documentation describes the approval, import and observation steps and
  the remaining limits.

## Verification Notes

Test each refusal and stale case through the public managed commands. Update the
`new-slot` case in `scripts/check-managed-anki.py`, which asserts that additions are
unsupported, and run it natively:
`uv run --with anki==26.9.3 python scripts/check-managed-anki.py --output-dir <new-dir>`.
Correct the text that calls additions unsupported in
`docs/managed-capture-and-adoption.md` and
`docs/destination-snapshots-and-file-transport.md`. Leave the preview text in
`commands/principal_parts.py`, because the frozen v0.4.0 goldens contain it. Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

- Related: T-286 made customized compatible destinations capturable and kept
  this addition explicitly unsupported.
