---
id: T-314-say-when-decisions-of-a-stream-do-not-count
title: Say when decisions of a stream do not count
status: completed
priority: high
spec_ref: specs/v0.5.1.md#stable-checkpoint-location
dependencies:
    - T-313-keep-rejected-cards-out-when-nominal-state-is
updated_at: "2026-12-30T17:26:19Z"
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

### Extension after the first check

An independent check of `d87789e` found two more ways in which a rejection stops counting without a message, and two
wrong steps in the long message. The maintainer extended this task:

- `generate` and `preview` also say it for an input that was adopted, if the decisions were given up through another
  input later. The learner can stop the message for that input.
- If the `*.streams` directory of the profile or a `stream-…` directory in it is a link whose target is gone, every command
  that looks for streams stops before it writes, names the link and its target, and says to bring the target back.
  `streams confirm --new` starts no second stream. A link of another profile changes nothing, unless the contract says so.
- The message says to export without `--checkpoint` only after the ways where that is right, and what to do with a kind of
  checkpoint that FILE does not have. Each way ends with the CSVs of the last good export.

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
- **Who is told.** `generate` and `preview` stay silent only if the learner left these decisions out for an input with this
  file name and nobody took them over since. `--ignore-adjacent-state claims` and `--without-state claims` now record the name of their input in `migrated_from`, also if the file is known under
  another name and has no rejections. Otherwise the message could not be stopped for that input.
- If the stream's own decisions are lost, `streams confirm` says so first, because they can be newer than the file next
  to the input. It also prints its notices as plain text if it changes nothing; JSON escaping broke the commands.

- **Links to missing folders.** A dead link in place of the `*.streams` directory, or of a `stream-…` directory in it, stops
  with `stream_corrupt` (contract section 11, step 1). `streams recover` still works for another stream beside a dead
  `stream-…` link. In a directory whose profile is missing, a dead `stream-…` link is a `stream.json` that cannot be read, so
  step 4 stops with `stream_profile_missing`; before, it was ignored. A dead link in place of the `*.streams` directory of
  another or a missing profile is still ignored, because no directory is there that step 4 could read.
- **Archived rejections** next to an input are not counted in the message, because the learner chose that they never count
  again. Without this rule, an adopted input would be told to undo `claims archive-stale`.

The contract, its examples, `delegated_rules.py` and the goldens are unchanged, and none of them contradicts the code.

### Checks by hand

First delivery, `d87789e`; the follow-up has its own section below.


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

- Low: a CSV with the same name in another folder counts as the same input, so `generate` says nothing. The stream stores only
  names, and an export of the same input must not repeat the message. `streams confirm` says it, and the guide too.
- Low: a new, unrelated decision in the stream ends the message, as the acceptance says. The old rejections still do not
  count.
- Low: `--replace-state` overwrites the target of a link that returns in the instant before the write.
- Low: decisions that were ignored for an input while the stream still had them stay silent for that input after another
  input gives them up.
- Low: if a decision in the stream overruled a rejection and was archived later, the message still offers the old rejection.
  `--ignore-adjacent-state claims` ends it.
- Low: a stream that gave up its decisions before this follow-up can lack the record for that input, so the message
  appears until the learner chooses `--ignore-adjacent-state claims`.
- Low: if a linked profile has two `*.streams` directories and one is a dead link, `streams recover` stops for the other too.
- After a rename of the profile, a dead link in place of its old `*.streams` directory is not noticed. The guide says so.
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

### Follow-up on `d87789e`

- All cases were reproduced on `d87789e`: exit 0 and the rejected card in the CSV without a message, and with a dead
  `stream-…` link, `streams confirm --new` started a second stream.
- 408 ways through the long message end with the CSVs of the last good export: a package and both kinds of CSV; decisions
  ignored, given up, or given up through another input; `--manifest`, `--checkpoint` and both checkpoint options; a backup,
  FILE, FILE without a nominal checkpoint, and renamed checkpoints.
- 9,856 runs on 616 states, `d87789e` and final: 9,380 are equal, 392 differ only in the wording of the message, 72 have the
  message for an adopted input, and 12 also record the name of the input. No exit code changed, and no other file.
- 112 runs on 14 states of links: 105 are equal. Five are the dead `stream-…` link of a missing profile, and two are `streams
  list` for the profile that the dead link belongs to. None of the seven changed a file.
- Review: risk tier high, not blocking. A coordinator without subagents of its own made all passes, and a fresh verifier
  checked the result twice. Fixed: advice to undo `claims archive-stale`, a first repair of it that silenced too much, two
  test gaps and two sentences. The low points are in the list above.
- On the final code: ruff, the format check and mypy passed, and so did the 48 test files named above (2,194 tests).
  `source_streams_test.py` also passed with GitHub's terminal settings (325 tests), and the new cases on Python 3.13.
- Six tests with seven cases were added (8 seconds), and two were changed. All of them fail on `d87789e`, except the one about archived
  rejections, which guards against a mistake of the first draft. None was removed. The full suite is left to CI.

- 2026-12-30T15:22:36Z: verification pass
- 2026-12-30T17:26:19Z: verification pass
