---
id: T-300-accept-notes-whose-meaning-is-only-spaces
title: Accept notes whose meaning is only spaces
status: todo
priority: high
spec_ref: specs/v0.5.1.md#planning-boundary-and-existing-behavior
dependencies:
    - T-299-let-form-parsing-rejections-win
updated_at: "2026-12-24T13:23:04Z"
---

# T-300-accept-notes-whose-meaning-is-only-spaces Accept notes whose meaning is only spaces

## Description

If the Meaning of a single note contains only spaces, `claims list` fails for the whole
deck, and so does `preview` once a decision file exists. The message is
`evidence requires source, reference, version and text`. v0.5.0 behaves the same.

`principal_review` in `review_adapters.py` replaces an empty Meaning with
"No source meaning" but passes a blank one on to `Evidence`, which refuses it. The task
runs after T-299 because both change that file.

## Acceptance

- For claim review, a Meaning that contains only whitespace, including NBSP, counts as no
  Meaning. `claims list`, `claims record`, `preview` and `generate` work for the whole deck,
  with and without a decision file.
- Claims and stored decisions of notes with a normal or an empty Meaning keep their
  fingerprints, evidence and exact output.
- The source file and the exported `Meaning` field are not changed.

## Verification Notes

Add one regression test that fails without the fix: a deck with one blank and one normal
Meaning, through the public commands. Use an empty Meaning as the control. Run the
mandatory ruff → mypy → pytest chain.

## Implementation Notes

- Found by the independent check of T-284. On 2026-12-24 the maintainer asked for this
  task; T-299 quotes the decision.
