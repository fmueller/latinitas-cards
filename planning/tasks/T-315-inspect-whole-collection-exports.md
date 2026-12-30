---
id: T-315-inspect-whole-collection-exports
title: Inspect whole-collection exports
status: todo
priority: high
spec_ref: specs/v0.5.1.md#reference-setup-and-css-diagnostics
dependencies:
    - T-314-say-when-decisions-of-a-stream-do-not-count
updated_at: "2026-12-30T19:07:37Z"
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
