---
id: T-309-manage-notes-with-html-characters-in-ids
title: Manage notes whose source ID contains HTML characters
status: todo
priority: high
spec_ref: specs/v0.5.1.md#independent-meaning-presentation
dependencies:
    - T-297-prepare-native-anki-acceptance-kit
updated_at: "2026-12-29T11:30:21Z"
---

# T-309-manage-notes-with-html-characters-in-ids Manage notes whose source ID contains HTML characters

## Description

T-297 found in real Anki that one source note whose ID contains `&`, `<`, `>` or `"` stops
`managed capture` for the whole managed set: "stored source provenance differs from immutable
membership". The CSV export stores the ID with these characters escaped, and
`destination_capture.py` compares the stored value with the raw one. `card_lifecycle.py` makes a
similar comparison. IDs that Anki generates use all these characters, so about a quarter of notes
have one, and ordinary package decks cannot use managed updates or approved card additions.
The comparison dates from T-075.

## Acceptance

- `managed capture`, `plan`, `approve`, `emit`, `observe` and `reconcile` and the approved card
  additions work for notes whose source ID or source scope contains these characters, for verb
  and nominal notes from packages and from CSV files.
- A note with another source ID or scope is still refused. That includes two IDs that differ only
  in how such a character is written, for example a raw ID `a&amp;b` and a raw ID `a&b`.
- Every other managed field whose stored form differs from its raw value is checked for the same
  mistake; name each field and the result.
- Exported and stored files keep their bytes, and existing baselines, approvals and journals
  stay valid. If that is impossible for a stored file, stop and report it.
- The kit of T-297 passes with `prepare --special-guid` for each managed step that can run
  without the import dialog, and its guide no longer lists this problem.

## Verification Notes

Compare v0.5.0 and the final code through the public commands. Use collections that Anki's own
library wrote, because hand-made rows can hide the escaping. Run the checks for the changed code
and leave the full suite to CI, as the loop does.

## Implementation Notes

- It runs after T-297 and before T-216. The fix changes package code, so the affected evidence of
  T-296 must be renewed.
