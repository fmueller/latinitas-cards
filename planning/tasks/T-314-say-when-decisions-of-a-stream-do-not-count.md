---
id: T-314-say-when-decisions-of-a-stream-do-not-count
title: Say when decisions of a stream do not count
status: completed
priority: high
spec_ref: specs/v0.5.1.md#stable-checkpoint-location
dependencies:
    - T-313-keep-rejected-cards-out-when-nominal-state-is
updated_at: "2026-12-30T15:22:36Z"
---

# T-314-say-when-decisions-of-a-stream-do-not-count Say when decisions of a stream do not count

## Description

The review of T-313 and its independent check found that a rejection in a source stream can stop
counting without a message. `generate` then exits 0 and exports the rejected card. `41ecac5`,
`a5f5a03` and `d8feecd` all do this.

- **Lost link.** The stream's `claims.json` is a link and its target is gone. Contract section 11,
  step 12, asks for `review_state_lost`, because `holds` says that the stream had the file.
  `generate`, `preview` and `claims list` exit 0 without a message, `streams list` shows no
  problem, `--without-state claims` is refused with "never existed", and `--replace-state claims`
  fails with `stream_write_failed`.
- **Decisions given up earlier.** A stream ignored or gave up its decisions and has none now. The
  same decision file lies next to an input again: next to a later package, at its own place or
  after the learner moved it there as printed; or next to the same input, after the learner put
  it back. `streams confirm` copies nothing, because the file is already listed, and says only
  `unchanged`. For a later CSV of the same scope, `generate` runs at once and does not name it.

The contract stays as it is: a listed file is not touched without `FILE`, and no run is refused
for it. FR-5 asks for a safe recovery procedure, so the learner must hear that these decisions
do not count and how to bring them back.

## Acceptance

- If the stream's decision file is a link whose target is gone, every command treats it as a lost
  file: `generate` exits 2 with `review_state_lost` before it writes, `preview` and `claims`
  commands say the same, and `streams list` shows the problem. Restoring the target,
  `--replace-state claims` and `--without-state claims` each work as printed, and no step writes
  through the link to another place.
- If `streams confirm` leaves a decision file next to the input unchanged while the stream has no
  decisions and the file has rejections, it says how many do not count and gives the command that
  brings them back. Following it gives the CSVs of the last good export.
- `generate` and `preview` say the same for a later input of the stream that has such a file next
  to it. Exit codes, CSVs and stored files stay the same. A learner who gave up the decisions of
  an input on purpose does not see the message again on each export of that same input.
- Nothing is said if the stream has decisions, if the file has no rejections, or if the learner
  never had decisions.
- Exit codes, CSVs, stored files and JSON structures stay the same in all other cases, and no
  golden changes. The contract, its examples and `delegated_rules.py` stay unchanged.
- The changelog names both changes, if a learner can notice them.

## Verification Notes

Reproduce each case on the base commit. Follow the messages of the final code step by step and
compare the exported CSVs with the last good export. Run the checks for the changed code and leave
the full suite to CI.

## Implementation Notes

- It runs after T-313 and before T-216. It changes package code, so T-296 and the release QA run
  again on the result.
- Not in this task: a decision file that is copied into a stream by hand and lost again before the
  first write, and a lost decision file without a stream, linked or not.

### Result

- **Lost link.** If the stream's `claims.json` is a link whose target is gone and `holds` lists it, every command treats
  it as a lost file. Restoring the target, `--replace-state claims` and `--without-state claims` work as printed. A write
  replaces or removes the link itself and never creates a file at its old target. The checkpoints follow the same rule,
  because one printed command can name all three files. An undone or recovered write puts the link back.
- **Decisions given up earlier.** If `streams confirm` leaves such a file unchanged and the stream has no decision, it
  says how many rejections do not count and how they come back: the decisions first, then the checkpoints of the last good
  export from a backup, from that export, or as a new start. `generate` and `preview` say the same.
- **A later input** is a file name that the stream has not recorded with these decisions. `--ignore-adjacent-state claims`
  and `--without-state claims` now record the name of their input in `migrated_from`, also if the file is known under
  another name and has no rejections. Otherwise the message could not be stopped for that input.
- If the stream's own decisions are lost, `streams confirm` says so first, because they can be newer than the file next
  to the input. It also prints its notices as plain text if it changes nothing; JSON escaping broke the commands.

The contract, its examples, `delegated_rules.py` and the goldens are unchanged, and none of them contradicts the code.

### Checks by hand

- All cases and variants of the description were reproduced on `9de9b45` for a CSV with an ID column, one without and a
  package: exit 0 and the rejected card in the CSV.
- 128 ways through the printed messages, with `--manifest` and `--checkpoint`, before and after an export: all end with
  the CSVs of the last good export.
- 8,960 runs on 560 states of a stream, base and final: 7,950 are equal, 482 are the lost link, and 288 differ only in
  the new message. In 122, a link to a missing file is replaced or removed instead of written through. 16 record the name
  of the input, and 102 differ only in other text of `streams confirm`. Without a lost link, no exit code changed, and
  `generate`, `preview` and `claims list` changed no file.

### Review

Risk tier high: a coordinator, four lanes, a fresh verifier and the coordinator's final check. Not blocking. Fixed: escaped
commands, advice that led past newer lost decisions, a message that could not be stopped after `--without-state claims`, a
link lost by an interrupted write, a decision file that returned while it was being given up, an empty decision file that
counted as decisions, unclear wording and missing tests. The coordinator alone checked the last two fixes, and only the
author the text about a missing backup of a link. Comment hygiene was skipped, because `uncomment` is not installed.

Left out:

- A CSV with the same name in another folder counts as the same input, so `generate` says nothing. The stream stores only
  names, and an export of the same input must not repeat the message. `streams confirm` says it, and the guide too.
- If an input was adopted with decisions that the stream already knew, and another input gave them up later, the message
  appears at each export until the learner chooses `--ignore-adjacent-state claims`. The stream cannot tell these apart.
- A new, unrelated decision in the stream ends the message, as the acceptance says. The old rejections still do not count.
- If a link leads to a file that cannot be opened, the refusal does not give the reason.
- `--without-state checkpoint` on a link to a damaged file must be run twice. On base it never ended.

### Tests

The maintainer's loop replaces the full suite with focused checks. All ran on the final `src/`, `tests/`, `docs/` and
`CHANGELOG.md`:

- `uv run ruff check`, the format check and `uv run mypy` passed.
- 48 test files passed (2,187 tests): the changed one, those of the edited modules and their direct users, the golden
  replays, `interaction_test.py`, `corpus_output_test.py` and `cli_test.py`.
- `source_streams_test.py` also passed with GitHub's terminal settings (318 tests). The new cases passed on Python 3.13.

Seven tests and 14 cases were added, two of them in existing tests (19 seconds). All fail on `9de9b45`. None was
removed. Left out: the pipeline, provider, corpus text and CLTK test files, which use none of the changed functions. The
full suite is left to CI.
- 2026-12-30T15:22:36Z: verification pass
