---
id: T-300-accept-notes-whose-meaning-is-only-spaces
title: Accept notes whose meaning is only spaces
status: completed
priority: high
spec_ref: specs/v0.5.1.md#planning-boundary-and-existing-behavior
dependencies:
    - T-299-let-form-parsing-rejections-win
updated_at: "2026-12-25T07:09:25Z"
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

### What was built

- `principal_review` now uses "No source meaning" when the Meaning has no text left after
  `strip()`, the same test that `Evidence` applies. Any other Meaning keeps its raw text,
  including outer spaces, because the claim fingerprint contains it.
- A decision on such a note is the same as for a note with an empty Meaning, so it still
  counts after someone empties the field.
- One changelog entry. The contract, its examples and the spec are unchanged.

### Before and after

A deck with one note under test and one normal note ran through the public commands.
0b8480c and v0.5.0 behave the same for a blank Meaning.

| Meaning | Command | Exit code on 0b8480c | Now |
| --- | --- | --- | --- |
| Spaces, NBSP, or a mix with tab and line break | `claims list`, `record`, `inspect` | 1 | 0 |
| The same | `preview`, `generate` with a decision file | 2 | 0 |
| The same | `preview`, `generate` without a decision file | 0 | 0 |
| Normal, padded with spaces, empty, `&nbsp;`, no Meaning field | all of them | 0 | 0 |

For the last row, the output of `claims list`, `claims inspect`, `preview` and `generate`
and the CSV file are byte-identical to 0b8480c, with and without a decision file that
0b8480c wrote. The source files were unchanged, and a blank Meaning still exports as empty.

### Other places that build evidence

No other command builds evidence from a blank source field. The principal-parts field is
refused by the parser first, and the pipeline wraps source fields in JSON. Form-parsing
context must be nonblank, and phrase contexts come from existing evidence. Two related
cases were left alone:

- A Meaning of only `&nbsp;` or `<br>` as HTML text exports as empty, but its claim shows
  that markup as evidence. Nothing fails, and a change would alter existing fingerprints.
- `Producer.version` of a corpus annotation may be a single space, which `Evidence` would
  refuse in `acceptance_adapters.py`. The reviewer found this by reading the code; it was
  not reproduced through a command, and it is not a source field.

### Review and checks

One independent reviewer rated the change `low` risk and found nothing blocking. It ran the
general review itself and challenged its own findings; there was no separate verifier. Its
only finding, a changelog entry of three lines, is fixed. That wording had no further
review. The simplifier changed nothing. `comment-hygiene` did not run because `uncomment`
is not installed.

The new test fails on 0b8480c with `evidence requires source, reference, version and text`.
It also fails for a fix that strips every Meaning, which would change fingerprints.

Checks on the final source, tests and changelog, on Python 3.14. The maintainer replaced the
full local pytest run with the tests this change can affect. The full suite did not run
locally and is left to CI on the pushed commit:

- `ruff check`, `ruff format --check` and `mypy` passed.
- 920 tests passed in 35 files: the changed test file, the tests of `review_adapters.py` and
  of its direct users, the golden replays, and tests that scan the source or read the
  changelog. They include `interaction_test.py`, `corpus_output_test.py`,
  `cli_contract_test.py`, `xml_reader_test.py` and `annotation_routing_test.py`.
- `review_commands_test.py` also passed with terminal colours on (32 tests).
- One test was added and none was removed. It takes less than a second.
- 2026-12-25T07:09:25Z: verification pass
