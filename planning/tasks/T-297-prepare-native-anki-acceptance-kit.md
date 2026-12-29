---
id: T-297-prepare-native-anki-acceptance-kit
title: Prepare native Anki acceptance kit
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-296-accept-offline-workflows-and-linguistic-evidence
updated_at: "2026-12-29T11:23:03Z"
---

# T-297-prepare-native-anki-acceptance-kit Prepare native Anki acceptance kit

## Description

Prepare the fixtures, commands and expected results that T-216 executes, so the task
that judges native behaviour does not also invent its inputs.

## Acceptance

- Extend the procedures in `docs/managed-csv-desktop-verification.md` and
  `docs/native-v050-acceptance.md` in one `docs/native-v051-acceptance.md`.
- Supply disposable collections and expected before/after comparisons for the nominal
  layout, Meaning disclosure, hidden morphology, approved card additions, reference
  setup with old and custom CSS, compound pipes, deponent labels, rename and re-export,
  stale and incompatible refusals, rollback, and delegated-review revocation. Include the import
  of the nine automatic cards that T-298 runs, with its expected result. Include calibration
  withdrawal only if T-293 enabled calibration.
- Name the Anki client, Python/Qt versions, system libraries and display setup. State
  which steps need the Desktop import dialog and which use the backend API.
- Dry-run setup and comparison scripts on this orb type and record what could not run.
  Preparing the kit is not native acceptance.

## Verification Notes

Reuse `scripts/check-managed-anki.py`, `scripts/check-managed-desktop.py` and
`scripts/check-managed-capture.py` before adding a script. No personal profiles or
private collections. Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

The kit is `docs/native-v051-acceptance.md` with `scripts/native-v051-kit.py`. It is prepared and dry-run, not
native acceptance; T-216 and T-298 give the verdicts.

- The candidate is a parameter. `prepare` builds every collection from it and refuses another `src/`. No digest or
  output of today's commit is stored. Expected results are tables written from the spec and the contract.
- The guide maps each point of T-216, and the import in T-298, to a step with input, action, expected result and
  evidence. It says which steps need Anki Desktop and which use the backend API.
- The existing scripts are reused: the kit takes the import and the table reader from `check-managed-anki.py`.
  `check-managed-desktop.py` got `--cdp-port`, and its switch for the update check now works in 26.09.3.
- Calibration withdrawal is left out, because T-291 found calibration not evaluable and T-293 kept it disabled.
- The registry, the policy digests, `src/`, the contract and the goldens are unchanged.

### Dry run

The guide records what ran in Anki Desktop 26.09.3 in the orb and what did not. All steps passed except the grading
keys in D3. The nine cards ran with a stand-in file only.

### Defects found at `0837411`, not fixed here

1. High, managed capture (T-075, last changed in T-286): `managed capture` refuses every package note whose GUID
   contains `&`, `<`, `>` or `"`. Of 20,000 GUIDs from Anki's `guid64`, 26% contain one. Managed updates and added
   cards stop for every selection with such a note. The import stores the GUID escaped, and the capture compares it with the raw one.
2. Medium to high, Meaning control (T-294): while *Bedeutung* or *Meaning* has the focus, also after a click, Anki
   ignores `1` to `4`. FR-9 says that ordinary review keys still work. The cause is `contenteditable` on the control.
   Without it the keys work, but Enter grades the card instead of opening the control.
3. Low to medium, managed updates: Anki's note editor rewrites hidden markup in Principal Parts and Dictionary Form.
   If that happens after a managed update, the next plan reports the field as an unresolved conflict.

### Review

An independent reviewer read the kit in two rounds and the fixes in between. The blocking findings were a checkout
instruction that removed the kit, looks at cards that broke the next check, and front checks that accepted a leaked
answer. They and the smaller findings are fixed. Wrong results from the review are refused now, and correct ones
pass. Comment hygiene was skipped, because `uncomment` 3.7.0 is not installed.

### Tests

The maintainer's loop replaces the full suite with focused checks. On the committed scripts, tests and guide these
passed: `uv run ruff check`, `uv run mypy`, and pytest on the 41 test files that cover the changed scripts, read
planning, specs or docs, or scan the source tree (1,872 passed, none skipped). `tests/unit/native_v051_kit_test.py`
also passed with GitHub's terminal settings. The full suite is left to CI.
- 2026-12-29T11:23:03Z: verification pass

### Follow-up after the independent check

The independent check found the steps workable, but the kit printed `PASS` for wrong cards. This follow-up changes only
the kit, its unit tests and the guide.

- `render` requires the exact text below the comparison for verbs and nominals. A handwritten Dictionary Form per
  nominal note includes `(Pl.)`, `(Gen. Pl. …)` and the marker of the blocked `ācris`.
- After a first import, fronts, answers, form lists and Meaning are compared with handwritten tables. The two
  delegated cards have handwritten fronts and backs, and any claim of a human review is refused.
- `nine` refuses a front that contains its answer.
- A managed step writes its comparison before `managed observe` runs. A refusal of that command is a `FAIL` with a
  report; a crash leaves the report `INCOMPLETE`.
- `snapshot` refuses every `-wal` file. An open Anki 26.09.3 always had one, often empty; a closed one left none.
- The new step M7 runs one update after the old backs returned. The guide names `managed reconcile` as the way out of
  rewritten markup; it was tried with a synthetic note.
- "Formen vergleichen" and "Compare forms" have no source in a spec or the contract. They are the program's wording
  since T-209, and the kit says so.

Wrong results for each of these checks went through the import dialog or the reviewer of Anki Desktop, or were made in
the collection after the import. The previous script passed them or stopped without a report; the new one prints `FAIL`,
and the unchanged cases still pass. A second independent review found six more points, among them a report that kept
`PASS` after a crash and a front whose lines were in the wrong order. All six are fixed.

The full dry run in Anki passed again, now with M7. Only the grading keys in D3 failed, as before. The committed
script judged all collections and all shown cards of that run once more, with the same result.

After T-309 was pushed, all steps except D and the looks ran again on its code with `--special-guid`, through the
dialogs of Anki Desktop, and passed. The managed updates of `dūcere` with the GUID `kit&<>"` were confirmed.

Tests on the code that includes T-309: `uv run ruff check`, `uv run mypy`, and pytest on the same 41 files (1,923
passed). After the last edits, which changed one comment of the script, the guide and this note, Ruff, mypy, the kit's
unit tests and the tests that read `docs/` or `planning/` as a whole passed again.
`tests/unit/native_v051_kit_test.py` also passed with GitHub's terminal settings. The full suite is left to CI.

### Second follow-up

A recheck of the first follow-up found smaller gaps in the kit. Each was reproduced with the previous
script after an import in Anki Desktop, and is a `FAIL` with a report now. Changed note types and unknown notes were
made in the collection after the import, and the extra cards of `render` before it ran.

- `nine` accepted a claim of human review, a changed note type, and an answer on the front in capitals or hyphenated.
  It now compares every note type with the start, checks the back as Anki fills it, and allows only the automatic origin.
- An extra card in a slot that the note must not have, an unknown note and a wrong Lemma ended in a crash without a
  report. The check now names the card or note. `render` skips such a card after it has reported it.
- Word Class has a handwritten value per nominal note.

The guide now asks for the picture of the open control in point 3 of D3, before the card is graded. The nine stand-in
cards also passed with the program's own automatic panel, tags and metadata, imported in Anki. All kept correct
collections and shown cards of the two last dry runs still pass; the dry run itself was not repeated.

Checks on the committed files: Ruff, mypy, the kit's unit tests (also with GitHub's terminal settings), the tests that
scan the source tree, and those that read `docs/` or `planning/` as a whole. `src/` did not change. The full suite is
left to CI.
