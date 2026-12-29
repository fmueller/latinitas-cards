---
id: T-309-manage-notes-with-html-characters-in-ids
title: Manage notes whose source ID contains HTML characters
status: completed
priority: high
spec_ref: specs/v0.5.1.md#independent-meaning-presentation
dependencies:
    - T-297-prepare-native-anki-acceptance-kit
updated_at: "2026-12-29T12:49:54Z"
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

### Result

`preview_export.py` now holds the one rule for the stored form, and the comparisons use it. They escape the raw value
and never unescape the stored one, so a raw `a&amp;b` and a raw `a&b` stay different. One exception is safe: Anki's
editor stores `&quot;` and `&#x27;` as plain quotes once it has shown a note, so capture accepts both spellings.
A proposal must carry exactly the source text of the captured note. This keeps the result of older plans, so that
their approvals still count.

`claims inspect --artifact` had the same mistake: it reported a new export with such an ID or scope as changed. It is
fixed too.

| Field | Raw and stored form | Result |
| --- | --- | --- |
| Source ID, Source Scope | escaped by the verb and nominal export | wrong in capture, plan and `claims inspect`; fixed |
| LatinitasID, Profile | a prefix with a digest, a digest; escaping changes nothing | no mistake |
| Source Kind, Note Schema, Generator | fixed words and numbers | no mistake |
| Source Location, Source Path | `row N` or `note N`; always empty in this export | no mistake |
| Lemma, Principal Parts, Dictionary Form, Word Class, Meaning, card fields | already markup before the export; plan and observation compare the same form | no mistake |
| Tags | stored as written, also with `&`, `<` and `"` | no mistake |
| Source ID, Source Scope of phrase and corpus notes | written raw, but limited to characters that escaping keeps | no mistake |

### Evidence

- Collections written and imported by Anki 26.9.3's library, source IDs with `&`, `<`, `>`, both quotes and `a&amp;b`,
  the CSV also with such a scope: at `1621bea` every capture is refused. Now capture, adopt, plan, approve, emit,
  observe and reconcile pass for verbs and nominals from a package and a CSV, with two and five added cards.
- For ordinary IDs, `1621bea` and the new code write the same baseline, plan, approval and CSV bytes. The new code
  emits their approvals, and observes and reconciles their open plans. The same holds for the verbs of v0.5.0, except
  that the plan now also lists cards that can be added.
- An approval from `1621bea` for a set with the ID `o'b`, which Anki's real editor had rewritten, is emitted and
  observed. The first version of the fix refused it; the review found that.
- The kit of T-297 with `prepare --special-guid` passes J1 to J4, J6, J7, M1 to M3, M5 to M7, W1, W2, C2 and S1 to
  S4. Anki's Python API did the imports and note type changes, so this is no Desktop evidence.
- Ten wrong variants of the fix each fail a committed test.

### Limits

- A selection without object keys that lists the escaped ID was accepted before and is refused now, because it names
  another source. No plan was ever possible with such a selection. Its journal still loads.
- After Anki's editor has rewritten quotes in an ID, a proposal from the CSV is blocked for this note, as before. The
  other notes work. IDs that Anki generates have no quotes.
- Anki stores text in Unicode form NFC. An ID with decomposed letters is still refused, and other fields with them are
  never confirmed. This has another cause and is not fixed here.
- The affected evidence of T-296 must be renewed on the new candidate.

### Review

Four independent reviewers and a final check. Fixed: the editor case above, a guide that told operators to propose raw
fields, gaps in the tests, and wording. Not fixed, both low: `claims inspect` can report drift for an ID with quotes in
a package after Anki's editor rewrote it, where Principal Parts drifts anyway; and the `GeneratedNote` form of
`plan_card_lifecycle`, which only tests use, would restore the escape there. The simplifier found nothing to change.
Comment hygiene was skipped, because `uncomment` 3.7.0 is not installed.

### Tests

The maintainer's loop replaces the full suite with focused checks. All ran on the committed `src/`:

- `uv run ruff check` and `uv run mypy` passed.
- 63 test files: the changed ones, those of the edited modules and their direct users, those that call `managed` or
  `claims`, the golden replays, `interaction_test.py`, `corpus_output_test.py`, `cli_test.py`, and those that read the
  changed documents. 2,747 passed, 2 were skipped and 1 failed: the inventory of text comparisons in
  `corpus_output_test.py` did not list the new control-character check. After adding that entry, a change of this test
  file only, all 31 tests of the file pass.
- The five changed test files passed with GitHub's terminal settings (396 tests).

The full suite is left to CI.
- 2026-12-29T12:49:54Z: verification pass
