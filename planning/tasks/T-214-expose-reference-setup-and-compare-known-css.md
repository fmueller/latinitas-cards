---
id: T-214-expose-reference-setup-and-compare-known-css
title: Expose reference setup and compare known CSS versions
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#reference-setup-and-css-diagnostics
dependencies:
    - T-213-retain-checkpoints-and-valid-reviews-across
    - T-305-read-more-noun-and-adjective-entries
    - T-294-disclose-meaning-on-the-answer-side
updated_at: "2026-12-27T02:58:24Z"
---

# T-214-expose-reference-setup-and-compare-known-css Expose reference setup and compare known CSS versions

## Description

Deliver FR-6 reference-setup CLI and source-collection CSS diagnostics from the
canonical generator, including nominal layout versions. No direct Anki writes.

## Acceptance

- reference-setup --format md|json [--out PATH] exposes ordered fields, named front/
  back templates, full CSS and actual layout/CSS versions. Output alone permits
  manual setup and agrees with canonical docs/templates, including the nominal layout
  and the Meaning disclosure from T-294.
- inspect/preview require exact fields/templates before reporting known-old versus
  current CSS. Distinguish custom/unknown CSS and nonmatching templates; CSV-only
  comparison reports unavailable.
- Store the text or digest of every earlier released CSS version in the package. The
  code holds only the current one; recover the others from the Git history of
  `reference_templates.py` and test each against the released text.
- Never imply inspection of an unseen destination or replace custom CSS. Empty-model
  APKG is not required and must not be promised without native evidence.

## Verification Notes

Test canonical stdout/file formats and current/known-old/custom/nonmatching fixtures.
T-216 owns Linux Desktop setup/import. Run mandatory ruff → mypy → pytest chain;
follow full spec compatibility/evidence/permission requirements.

## Implementation Notes

`latinitas-cards reference-setup` prints the note type, as steps for Anki or as JSON. `inspect` and
`preview --profile` compare the note types in the supplied file with it. The contract, its
examples and the spec are unchanged, and no conflict between them and the code was found.

### Choices the contract left open

- `--layout`, `--meaning-back` and `--language` choose the note type and the set of backs.
- `--out` only creates files. It refuses the usual names of decision files, their archive
  copies and checkpoints, any place in a source stream, and a missing folder.
- `inspect` prints the comparison first, `preview` prints it last. `--json`,
  `--report-table` and `--report-csv` leave it out. When `preview` fails on an unreadable
  package, the comparison still appears before the error.
- A note type is compared if it has the published fields in any order, or the published
  name. Other exports of this tool that use the same name are not listed.
- Packages in Anki's newer format give `unavailable`, with the way to a readable export,
  unless the pinned `anki` package is installed.
- Limits for untrusted packages: 512 MiB of unpacked database and 10 seconds of queries.

### Earlier styling

The digests were derived again from the tagged files and equal those of the contract.
`tests/fixtures/reference-css/` holds the three earlier texts.

| Version | Published in |
| --- | --- |
| 1 | v0.1.0 and v0.1.1 |
| 2 | v0.2.0 |
| 3 | commit `3937d89`, in no release |
| 4 | v0.2.1 to v0.5.0, still current |

### Evidence

- Note types built only from the JSON and only from the Markdown equal the constants for
  both layouts and all three sets of backs. A reviewer repeated this with another parser.
- Packages exported by Anki 26.9.3, in the older and the newer format, gave the same text in
  both commands and the exit codes of the base revision.
- Two captures of a card from a note type built from the output, closed and open, were
  inspected. Anki's own dialogs were not used; that is T-216.
- Styling, templates, digests, exported CSV bytes and `delegated_rules.py` are unchanged.
  Four goldens of `preview` output gained the three comparison lines.

### Tests

The maintainer replaced the full local pytest run with the tests this change can affect.
The full suite is left to CI on the pushed commit and has not run locally.

- All results are for the code of the commit that adds this note; nothing outside
  `planning/` changed after them. `ruff check` and `mypy` passed.
- 2030 tests in 60 files passed: the new file, tests of the edited modules and their users,
  the goldens, and the tests that scan the source tree, with `interaction_test.py` and
  `corpus_output_test.py`.
- The new `reference_setup_test.py` (39 tests, about 7 seconds) also passed with terminal
  colours on, as in GitHub Actions. No test was removed.
- `grammar_pipeline_test.py` is slow and uses another `preview` command. It was stopped
  after about 49 tests and is left to CI, as is `delegated_review_test.py`. One test failed
  when the stop signal reached it and passed when it ran again.

### Review

Risk tier high: a coordinator, five specialists and four verifiers. One finding was
blocking: a damaged note type name stopped both commands. It is fixed, as are all others
that this change caused. The last two fixes, an unreadable back that hid other results and
the advice before a failing `preview`, came from the final report and were not reviewed
again, which the coordinator had judged unnecessary. The comment-hygiene pass was skipped
because `uncomment` is not installed. No mutation run was made: the configured run selects
unit tests only, and these tests are integration tests. Reviewers broke the code by hand
instead, and the gaps that mattered got assertions.

### Left to later owners

- T-215: `setup --terminology`, the terminology line in `preview` and the `.json` warning.
- T-216: follow the printed steps in Anki's dialogs. Check that pasting there keeps every
  character, because any difference in a template gives `templates_differ`.
- No owner yet: `max_output_size` in `sources.py` and `cli.py` does not limit data that
  declares its own size. `preview` and `setup` fail on packages in the newer format with a
  message that does not name the cause. `leads_to_streams` in `source_streams.py` compares
  names with their letter case, so other commands can miss a stream on a disk that ignores
  case. `reference-setup` checks such names itself.
- 2026-12-27T01:49:04Z: verification pass

### Follow-up after the independent check of `981c7f3`

- Printed `inspect` commands now contain `--input FILE`. Tests run the printed commands. All
  217 commands in the README, changelog, docs and source were parsed by the real CLI; the
  only three refusals are placeholders.
- `commit_csv_artifacts(create_only=True)` opens the folder first and removes its own new
  file after a later failure. `claims export-review` and `corpus-cards export` share this.
- Reserved `--out` names are compared without letter case. No disk that ignores case was
  available, so only the names were tested.
- The advice for older styling ends with a new capture and its adoption into a new journal.
- Backs mixed from published sets get steps to finish the switch.
- Four `preview` goldens changed in one line each, with their hashes in `CAPTURE`.

Tests on the code of the commit that adds this section: `ruff check` and `mypy` passed, and
2034 tests in 60 files passed, with the goldens, `interaction_test.py` and
`corpus_output_test.py`. The two changed test files also passed with colours on (84 tests).
`grammar_pipeline_test.py`, `delegated_review_test.py` and the full suite are left to CI.

A scoped review, risk tier high, found no blocker. Its two findings about managed updates
and a gap in the clean-up after a failed write were fixed. Two corner cases stay: Ctrl-C just
after the file is complete can leave it, and another program that replaces the new file
during the clean-up could lose its file.
- 2026-12-27T02:58:24Z: verification pass
