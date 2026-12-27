---
id: T-287-enable-disabled-card-slots
title: Enable disabled card slots as approved card additions
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#approved-card-additions-for-disabled-slots
dependencies: []
updated_at: "2026-12-27T04:36:12Z"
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
- Approval stays per card: `managed plan` writes one `add` operation per slot, and
  nothing else can fill a guard. `managed observe` confirms a note only if exactly
  the approved new, never studied cards exist and the rest of the note is unchanged.
- `nominal-v1` is supported, checked with synthetic captures and natively. No layout,
  slot or digest changed. Corpus and phrase notes follow the same rules and are
  checked with synthetic captures only.
- Stored formats: a plan has version 2 only if a note could gain a card. The previous
  version refuses such a plan and never confirms its journal. A journal gets
  `additions` only for an approved card; all other plans, approvals, journals and CSV
  files keep their bytes. Saved version-1 plans are recomputed as before.
- A rejection counts if the note, its anchor or an earlier plan in the journal stored
  it. It is lost if the learner deletes the stored review in Anki and then reconciles
  or approves an update before any plan recorded it. Closing this needs a new journal
  field, which the byte rule for journals without additions forbids; the guide says so.
- Native run: Anki 26.9.3, Python 3.14, Linux, import API only. A verb with inline,
  disclosure and changed backs gained both PPP cards, a noun both genitive cards. All
  old card and review-log rows were identical, also for the suspended card.
- Independent review at risk tier high: two rounds and a scoped follow-up. All findings
  are fixed or documented as limits. `uncomment` 3.7.0 is not installed, so
  comment-hygiene did not run.
- Tests on the final code (`src/` and `tests/` as committed): ruff, mypy, and 23 test
  files: the new and changed ones, those of the edited modules and their users, the
  source-tree scans `interaction_test.py` and `corpus_output_test.py`, and the golden
  replays. The new and changed files also passed with GitHub-like terminal colours.
  The full suite did not run locally; it is left to CI, as the maintainer's loop asks.
- Not done here: `phrases plan` prints no summary of new cards, only its JSON.
- 2026-12-27T04:36:12Z: verification pass
