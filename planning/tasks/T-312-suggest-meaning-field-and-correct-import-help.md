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
- Guides and README examples that show the prompt or repeat the claim match the new texts.

## Verification Notes

Use a real terminal session for the prompt, for a CSV and a package, with and without a
recognized field, and compare the saved profiles with v0.5.0. Run the checks for the changed code
and leave the full suite to CI.

## Implementation Notes

- It runs after T-311 and before T-216. T-296 and the release QA then run on the result.
