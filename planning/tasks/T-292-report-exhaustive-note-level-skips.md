---
id: T-292-report-exhaustive-note-level-skips
title: Report exhaustive note-level skips
status: completed
priority: high
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-208-parse-confirmed-verb-variants-and-report
updated_at: "2026-12-25T14:13:51Z"
---

# T-292-report-exhaustive-note-level-skips Report exhaustive note-level skips

## Description

Deliver FR-4's reports after T-208 settles parsing and skip codes. Own the report
model, its JSON, table and CSV output, and the related preview command code, moved out
of cli.py where touched.

## Acceptance

- Expose complete preview --json, readable table and CSV report with note key,
  lemma, primary code/related reasons, fragments and class/scope provenance.
  Deterministically aggregate distinct source notes, not recipe/role counts;
  partially productive notes are not fully skipped. Full modes never truncate.
- JSON, table and CSV totals agree. Productive and fully skipped notes add up to all
  notes in scope, with recovered and residual notes listed.

## Verification Notes

Use redistributable fixtures with partially productive, fully skipped and multiply
skipped notes; compare totals across all three formats. T-296 owns the private-count
check if the snapshot is available.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

### What was built

- `skip_report.py` holds the report `latinitas-skip-report` v1. `preview --profile FILE` prints
  it with `--json` or `--report-table` and writes it with `--report-csv PATH`. All three use the
  same rows, one per source note, and none truncates. `--report-csv` combines with either of the
  others.
- The normal preview has one new last line: how many source notes it does not show, and the
  names of the full modes. `generate` has no full mode and prints the same text as before.
- `generation.py` now gives every reason to refuse a note, not only the first. Generation still
  reports the first one. `principal_parts.py` names the refused text where the parser does not.
- `comparison` runs the current code a second time without `usage_notes`, `compound_pipes` and
  `deponent_layouts`, with the same identities and decisions.
- `entry_sha256` and `escape_cell` in `skip_report.py` follow contract section 9. T-210 must reuse
  them for `archive-stale` and the review sheet.

### Decisions beyond the contract text

- A note that is refused as a whole, for example for an invalid tag, lists every reason to refuse
  it, but no codes about single roles. The contract left this open. The maintainer confirmed it
  on 2026-12-25, and the spec says so also for T-209.
- `no_selected_recipe` is also listed beside other codes if a note has no cards and one of its
  roles has no reason of its own.
- `--report-csv` replaces an existing file, but never the source, the profile, the manifest, the
  checkpoint, the decision file or its lock. If `--input` is a symlink, this holds beside every
  path that it leads through. The rule is `source_and_state_files` in `preview_export.py`, so
  that T-302 can use it for `generate --output`.
- `claim_review.py` and `review_adapters.py` are not in this task's list in contract section 15.
  Some entries, such as `dedī (<br>Perf.)<div>x</div>`, make the parser raise an error under an
  earlier layout. On the base commit this stopped `preview`, `generate` and `claims list` for the
  whole deck as soon as such a layout was tried; v0.5.0 does not stop there. Both modules now
  treat that layout as one that cannot read the note, as section 4 says. This removes an
  unreleased regression.

### Changed goldens of printed text

- `v0-4-0/principal-*-preview.stdout` (four files): the new last line that section 10 requires.
- `cloze-jsonl/preview-help.stdout`: the three new options.
- `CAPTURE`: the hashes of these files. No golden of an exported or stored file changed.
- `meaning_front_test.py` expected `generate` to start with the complete preview. It now leaves
  out the new line.

### Evidence

- The fixture has the 51 verb rows of the approved example and one note of another type.
  All three formats give 52 notes read, 51 in scope (8 productive, 43 fully skipped) and 1 out of
  scope; 4 recovered, 24 residual, 19 newly skipped, 4 unchanged productive, 0 not compared. The
  JSON rows and CSV lines equal the frozen example except for the location, because the fixture
  is a package. The waiting row of the example is checked in a CSV fixture. The two nominal rows
  belong to T-209.
- Reviewers compared base and new code over 24 combinations of settings, with and without
  decisions: exported CSV files, checkpoints, manifests and `generate` output were identical
  wherever the base did not stop with an error. 140 random decks gave equal totals in all formats.
- Time on a CSV deck of 700 notes with all three settings on, three runs each: normal preview
  1.30-1.74 s before and 1.32-1.33 s now, `--json` 1.86-1.98 s, table 1.89-1.93 s. With 200
  recorded decisions the normal preview takes 2.90-3.05 s before and 2.93-3.06 s now, `--json`
  7.09-7.44 s and the table 7.33-8.00 s.
- Private counts are `not_evaluable`: the collection is not available. The report always gives
  `not_evaluable` for `released_v0_4_0_baseline`.

### Left open

- `preview --help` still says "without writing output", although `--report-csv` writes the
  report. The maintainer decided on the new sentence, and T-302 changes it.
- The report reads the source again after the preview was prepared. If the file changes in
  between, the report can be mixed or stop with an error. No cards are affected.
- If `--input` is a symlink, `generate --output` can still replace the state files beside the
  real source, as in v0.5.0. T-302 fixes it.
- `--report-csv` can replace a symlink to a directory that the source path leads through. The
  source and its state files are not changed.
- `setup` can still stop at an entry that the old parsing cannot read (`_newly_skipped` in
  `parsing_setup.py`), as before.
- The order of `omitted_principal_part` and `no_selected_recipe` has no test. T-209 should add
  one when it extends the list.

### Review and checks

The independent review rated the change `high` risk, because it publishes a format under a frozen
contract. Six review lanes and four verifiers worked on it. Nobody reported a blocker, and the
final verdict was that it can be committed. Fixed findings:

- The report stopped on entries that only an earlier layout cannot read.
- `no_selected_recipe` was missing beside other codes.
- `--report-csv` could replace the lock of the decision file, which lost one of two concurrent
  decisions.
- Several tests could not fail on plausible mistakes, and some sentences in the guide and the
  docstrings were inaccurate. Nine mutants, one per test gap closed last, now fail.

The points under "Left open" were accepted without a change. The change to
`meaning_front_test.py` was made after the final verdict. `comment-hygiene` did not run because
`uncomment` is not installed.

Checks on the final source, tests and docs, on Python 3.14. The maintainer replaced the full
local pytest run with the tests this change can affect. The full suite did not run locally and is
left to CI on the pushed commit:

- `ruff check` and `mypy` passed.
- 1653 tests passed in 60 files: the changed test files, the tests of the edited modules and of
  their direct users, the golden replays and the tests that scan the source tree. Only this note
  and the Taskrail state changed after that run.
- `skip_report_test.py`, `meaning_front_test.py` and `legacy_goldens_test.py` also passed with
  terminal colours on (49 tests).
- Not run: slow pipeline, provider, hosted-model and corpus files that use only the claim types
  of `claim_review.py`, such as `grammar_pipeline_test.py` and `providers_test.py`.
- `skip_report_test.py` is new: 14 test functions, 29 cases, 3.4 seconds. No test was removed.
- 2026-12-25T14:13:51Z: verification pass

### Fixes after the independent check

The check of b9ce6ad found no wrong total and no lost row, but four points to fix:

- With a symlinked `--input`, `--report-csv` could replace the decision file, its lock, the
  identity file or the checkpoint beside the real source. It now exits 2 and changes nothing.
- `source_note` was blank for a CSV note whose ID is only spaces and that lacks the source tag.
  Such a note is now named by its location in every outcome.
- If one mapped field had a name such as `Latein Token`, the table redacted the note, location,
  lemma and fragments of every row. It now redacts only text from that field, never the
  location, and still escapes control characters everywhere. The guide mentions the redaction.
- The guide now says that rows waiting for scope confirmation or an identity decision list only
  that one code and no fragments. The behaviour is unchanged.

A fresh reviewer checked these changes and reported no blocker. In 160 random decks the JSON and
CSV reports differed from b9ce6ad only in the blank IDs, and `generate` behaved the same in 114
cases. Two optional findings were fixed: a missing test for control characters in field names
and an imprecise docstring. The directory link under "Left open" was accepted.

Checks on the final code, on Python 3.14; the full suite is left to CI:

- `ruff check` and `mypy` passed.
- 1006 tests passed in 30 files: the report, preview, export and parser tests, the golden replays
  and the tests that scan the source tree. After that run only one docstring changed; ruff, mypy
  and `skip_report_test.py` then passed again, the last one also with terminal colours on.
- Two test functions were added and one was extended. All three fail on b9ce6ad.
  `skip_report_test.py` now has 16 functions and 31 cases. No test was removed.
