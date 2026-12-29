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
