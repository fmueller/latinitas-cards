---
id: T-312-suggest-meaning-field-and-correct-import-help
title: Suggest the recognized meaning field and correct the import help
status: todo
priority: high
spec_ref: specs/v0.5.1.md#profile-setup-clarity
dependencies:
    - T-311-let-review-keys-work-on-the-meaning-control
updated_at: "2026-12-29T17:29:47Z"
---

# T-312-suggest-meaning-field-and-correct-import-help Suggest the recognized meaning field and correct the import help

## Description

Two texts mislead learners. A new interactive `setup` recognizes a meaning field such as
`Deutsch`, but its prompt says "(blank for none)" and shows no default. Enter saves a profile
without a meaning field, so the cards have no meanings; `--non-interactive` keeps the field.
v0.5.0 does the same. The help of `--approve-fresh-import` says "New scheduling, not a scheduling
migration", which is false if only the checkpoint was lost: the export then has the same IDs.

The maintainer approved both changes on 2026-12-29.

On the same day the maintainer added a third change. `generate --input b.csv --manifest
a.csv.latinitas.json --approve-scope` replaces the identity file of `a.csv` without a message if
that file is in the older format without a source scope. The file links the notes of `a.csv` to
their cards in Anki. The code before T-310 does the same; v0.5.0 is not checked yet. `generate`
must refuse this and leave the file alone.

## Acceptance

- A new interactive `setup` shows the recognized meaning field as the default. Enter keeps it and
  `-` saves none, as `--reconfigure` does today. Without a recognized field, Enter still saves
  none. Terminal control characters in a field name are not printed raw.
- Enter at every prompt gives the same field mapping as `--non-interactive`.
- `--without-meaning-field`, `--meaning-field`, `--reconfigure` and `--non-interactive` keep their
  results. The settings that depend on a meaning field are asked for in the same cases as today.
- The help says what the option does to the checkpoint and does not claim that all cards get new
  scheduling. The option for nominal cards says nothing that contradicts it.
- Only the golden `cloze-jsonl/generate-help.stdout` changes, and only in this sentence. The
  behaviour of the option stays the same.
- `generate --approve-scope` stops if `--manifest` names an unscoped identity file at the default
  place of another CSV that exists. It exits 2 before the first write and changes no file. The
  message names the identity file and the CSV it belongs to, and says to copy the file and to name
  the copy with `--manifest`. Following that step literally works and leaves the first file as it was.
- Relative paths, `..` and links to that file are refused too. Other letter case is tested where the
  disk allows it, otherwise simulated and named as such.
- These cases keep their exit codes, messages and files: the CSV's own identity file, an identity
  file with a free name, one whose CSV no longer exists (a renamed deck), a missing or damaged
  file, a file that already has a scope, and every run without `--approve-scope`.
- `docs/deterministic-csv-export.md` describes the refusal next to `--approve-scope`, and the
  changelog names it.
- Guides and README examples that show the prompt or repeat the claim match the new texts.

## Verification Notes

Use a real terminal session for the prompt, for a CSV and a package, with and without a
recognized field, and compare the saved profiles with v0.5.0. For the identity file, reproduce the
silent replacement on the base commit and on v0.5.0 first, and compare the bytes of every file
before and after. Run the checks for the changed code and leave the full suite to CI.

## Implementation Notes

- It runs after T-311 and before T-216. T-296 and the release QA then run on the result.
