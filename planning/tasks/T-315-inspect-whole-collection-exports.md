---
id: T-315-inspect-whole-collection-exports
title: Inspect whole-collection exports
status: completed
priority: high
spec_ref: specs/v0.5.1.md#reference-setup-and-css-diagnostics
dependencies:
    - T-314-say-when-decisions-of-a-stream-do-not-count
updated_at: "2026-12-30T19:23:47Z"
---

# T-315-inspect-whole-collection-exports Inspect whole-collection exports

## Description

The offline acceptance on `2a0b4b2` found that `claims inspect --artifact` cannot read a
whole-collection export (`.colpkg`) in the legacy format. It reports "Unsupported package layout"
with a validation error of an internal model and finds no card; with `--check` it exits 1. The
`.apkg` export of the same cards passes. v0.5.0 does the same.

Anki puts its stock note types Cloze and Image Occlusion into every collection export, also if no
note uses them. `read_review_package` checks every note type of the package, not only those that
notes use, and accepts no cloze type. `docs/reviewed-claim-cli.md` promises legacy `.colpkg` files,
and contract section 12 asks `claims inspect` to accept every published set of backs.

## Acceptance

- `claims inspect` gives the same cards, diagnostics and exit code for the legacy `.colpkg` and
  `.apkg` of the same cards, with and without `--check`: for verb cards, for noun and adjective
  cards, for form parsing and phrase cards, and for each published set of backs.
- Note types that no note uses are not judged, whatever they contain.
- A note of a cloze type, of an unknown layout or with changed templates is still reported as
  unsupported and still fails `--check`. For a note of a cloze type, the message says so in plain
  words, without the text of an internal validation error.
- Packages in the newer format, damaged packages and all `.apkg` files behave as before.
- The contract, its examples, `delegated_rules.py` and the goldens stay unchanged. The changelog
  names the fix.

## Verification Notes

Reproduce it on the base commit with packages that Anki's own package wrote. Compare the output of
`claims inspect` for both files of the same collection. Run the checks for the changed code and
leave the full suite to CI.

## Implementation Notes

- It runs after T-314 and before T-216. It changes package code, so T-296 and the release QA run
  again on the result.

### Result

- `read_review_package` validates only the note types that notes use. A note of a cloze type gives "Unsupported cloze
  note; notes of a cloze type cannot be inspected", and the other notes are still inspected, as with other unknown layouts.
- An `.apkg` with cloze notes changes in the same way: it used to show no card and the internal validation error. It still
  fails `--check`. An `.apkg` without cloze notes, written by Anki, gives the same output as before.
- A collection that also holds the source deck fails `--check` with "Unsupported package fields/layout" once for each such
  note, as its `.apkg` did before. An `.apkg` of only the deck with the generated cards passes.
- Limit: the package reader in `sources.py` still refuses an unused note type whose metadata is damaged, such as one with
  duplicate or unnamed fields. All commands share this reader, and damaged packages were to behave as before.

The contract, its examples, `delegated_rules.py` and the goldens are unchanged, and none of them contradicts the code.

### Checks by hand

Anki 26.9.3 wrote 13 collections, each as legacy and newer `.apkg` and `.colpkg`: verb and nominal cards with each of the
three published sets of backs, both together, form parsing, phrase cards, a changed template, and source and cloze notes.
Each file was inspected with and without its source and `--check`, as text and JSON.

- On `b87ba8a`, 44 of the 52 pairs of legacy files differed; the other 8 have cloze notes and failed alike. On the final
  code, none differs. Newer files give the same output as before.

### Review

Risk tier low, not blocking: one independent coordinator as general reviewer, 2,040 runs on base and final code, and three
deliberate regressions that the tests caught. Its one suggestion, to report cloze notes once for each package, is left out:
the message for other unknown layouts also repeats for each note, and this task keeps that. The simplifier changed
nothing. Comment hygiene was skipped, because `uncomment` is not installed.

### Tests

The maintainer's loop replaces the full suite with focused checks. All ran on the final `src/`, `tests/`, `docs/` and
`CHANGELOG.md`:

- `uv run ruff check`, the format check and `uv run mypy` passed.
- Ten integration files passed (583 tests): `review_commands_test.py`, which changed, `anki_package_test.py`,
  `phrase_inputs_test.py`, `nominal_cards_test.py`, `decision_survival_test.py`, `corpus_claims_test.py`,
  `corpus_output_test.py`, `interaction_test.py`, `cli_test.py` and `reference_setup_test.py`.
- `review_commands_test.py` also passed with GitHub's terminal settings (32 tests).
- The unit tests that read the changelog, the guides or the configuration passed: `packaging_metadata_test.py`,
  `install_docs_test.py` and `mutation_config_test.py`. So did the test in `release_candidate_test.py` that reads the changelog.

Two existing tests were extended (about half a second) and fail on `b87ba8a`. No test was added or removed. The full suite
is left to CI.
- 2026-12-30T19:23:47Z: verification pass
