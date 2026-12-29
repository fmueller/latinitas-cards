---
id: T-213-retain-checkpoints-and-valid-reviews-across
title: Retain checkpoints and valid reviews across package renames
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#stable-checkpoint-location
dependencies:
    - T-212-hide-withheld-morphology-through-persisted
updated_at: "2026-12-26T19:32:16Z"
---

# T-213-retain-checkpoints-and-valid-reviews-across Retain checkpoints and valid reviews across package renames

## Description

Deliver FR-5 stable checkpoint lookup/migration and valid review continuity through
approved source-stream authority and v0.5.0 adapters. Own export-state consumers.

## Acceptance

- Apply approved stable default, --checkpoint override/precedence, separate from CSV
  identity state. Errors name the expected path and recovery, not presumed schedule loss.
- Export A then same-stream B with a new filename finds prior-export evidence without
  fresh-import approval. Reviewed PPP and another unchanged claim retain decisions/
  eligibility; changed content invalidates affected decisions only. Recording a new
  decision on B succeeds while a changed claim is stale.
- Different/uncertain bindings, including overlapping note GUIDs, cannot inherit
  state. Profile pathname alone is insufficient authority.
- Explicit legacy migration validates binding/data, preserves old files until success,
  detects competing checkpoints and handles interruption without silent merging or
  overwriting. Cover missing/corrupt/stale state and explicit override.
- Preserve identities/evidence. Checkpoints prove neither destination import nor
  scheduling continuity and grant no Anki lifecycle authority.
- Follow-up from the contract review, approved with T-207: in a run with delegated
  review, pipeline export refuses and writes no receipt when a `stream.json` of the
  profile cannot be read, or when an input covered by a `stream` mandate matches no
  stream. A temporary stream fault must not put exported notes on the permanent
  manual-action list. Do this without editing the delegated rule module.
- Two safeguards that the maintainer, Felix Müller, added on 2026-12-26. He answered "Yes to both
  as recommended" in the [loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a).
  An agent recorded this decision; it did not make it. The amendments in section 11 of the contract
  have the rules:
  - A `*.streams` directory without its profile is also found in the folder of the input. Later that day he
    answered "Yes, also look in .latinitas/ as recommended", so a `.latinitas` folder there counts too.
  - A warning appears when a checkpoint option names a file other than the stream's own.

## Verification Notes

Exercise public preview/generate rename/re-export, reviewed-state reuse and negative/
recovery cases; inspect exact state and generated identities. Run mandatory ruff →
mypy → pytest chain; follow full spec compatibility/evidence/permission requirements.

## Implementation Notes

### What it does

- `streams confirm`, `list` and `recover` record which exports are one collection. A stream keeps one
  verb checkpoint, one nominal checkpoint and one decision file in `<profile>.streams/<id>/`. See
  `docs/source-streams.md`.
- `preview` and `generate` have `--checkpoint` and `--nominal-checkpoint`. The table of contract
  section 11 decides which file counts, for each kind separately. All 43 table cases, 10 state cases
  and 8 new-stream cases of `source-stream.json` run as tests on real files.
- Every `claims` command, `setup`, the skip report and `claims inspect` read the decision file of the
  stream. `record_batch`, `import_sheet` and `archive_entries` accept a lock that is already held.
- `protected_files` covers every file of the streams next to the profile, also those of other profiles.
  `containing_stream` refuses every other output path in a stream directory of any profile, also through
  links. `reject_protected` applies both rules to reports.
- A `*.streams` directory whose profile is gone also stops a run if it lies next to the input. A checkpoint
  option that names a file other than the stream's own gives a warning. Both are the amendments of 2026-12-26.
- Delegated runs supply `stream_id`. Exports refuse with `stream_corrupt`, `stream_incomplete` or
  `source_stream_unconfirmed` and write no receipt. The affected cards are `undetermined` in `handoff`.
- Without a stream, exports still use `commit_csv_artifacts`. Writes into a stream use the staged files,
  backups and `pending.json` of section 11.

### Decisions where the contract is silent

- Step 2: a CSV without a scope accepts only a new file for the checkpoint options. An existing file is
  refused as `checkpoint_scope_mismatch`, also through the Python API.
- The checkpoint options and `--manifest` refuse a path inside a stream directory, except the stream's own
  file. Otherwise a second profile could replace it without the lock.
- A command that finds `pending.json` waits for the lock of the stream first, so a write that is still
  running is not called an interruption.
- A stream file that cannot be read has an unknown number of rejections, and the message says so.
- `streams confirm` refuses an input that cannot be read. `--continue` and `recover --name` also take the
  stream ID, because directories that were put together can hold two streams with one name.
- A nominal refusal holds back only the nominal CSV, as in T-209.
- If a mandate needs a stream, the refusal warns against a new stream: the mandate does not cover it.

### Tests

The maintainer replaced the full local pytest run with the tests this change can affect. The full
suite is left to CI on the pushed commit and has not passed locally.

- `ruff check` and `mypy` (312 files) passed on the final code.
- 44 affected test files and all E2E files with both golden replays passed (1859 tests): the changed files,
  the scans of the source tree, and tests of the edited modules and their direct users, with
  `grammar_pipeline_test.py`. Slow evidence, provider, adaptive and CLTK files were left out.
- After these runs only the `cli` helper of `source_streams_test.py`, two guide sentences and this
  note changed. That file, `interaction_test.py` and `corpus_output_test.py` then passed again (152 tests).
- The four changed or added test files, the legacy goldens and two documentation tests ran with terminal
  colours on, as in GitHub Actions: 357 passed and one failed, because colours split an option name in its
  output. After the fix in the helper, `source_streams_test.py` passed with colours on (103 tests).
- `source_streams_test.py` is new: 103 tests, 72 seconds. `delegated_review_test.py` has three new tests,
  about 7 seconds. No test was removed. The two help goldens gained the new options and nothing else.
- Killed processes: `generate` with CSV outputs, identity file and both checkpoints, the first
  `claims record`, `confirm --continue` and `--without-state` were killed before every change of the file
  system. The files were always old, new or restored by `streams recover`, which was itself killed at
  every step. `confirm --new` was all or nothing.
- 676 commands without streams gave the same files, output and exit codes as the base commit.
- `comment-hygiene` did not run, because `uncomment` is not installed.

### Follow-up after two independent checks

The checks found no blocker. The follow-up commit closes the gaps they found and adds the two amendments:

- Outputs of `generate`, `preview --report-csv` and `claims export-review` could replace files in the stream
  of a profile in another folder, and options could do so through links.
- `claims` and `streams` printed the suggested commands with JSON escapes. They are plain text now.
- `preview` cut off why a stream refuses the nominal checkpoint, and its report modes did not say it.
- `streams recover` in a moved project ended with a raw system error. It now names the missing folder.
- `_killed_after` in the tests stops a child that hangs after 60 seconds and names the step.

The simplifier and a review at tier high (a coordinator, five reviewers and two challengers, who also checked
the fixes twice) followed. Their main findings, all fixed: a linked streams directory counted as one without a
profile, and the advice then deleted it; a loop of links as input never ended; a stream directory that is itself
a link was not recognised; recovery with a closed folder changed the checkpoint before it failed; with an old
copy of the streams, or with a link and its target, the advice could lose rejections; an unrelated folder named
`*.streams` with a `checkpoint.json` counted as a stream.

Tests of the follow-up, all on its final code:

- `ruff check` and `mypy` (312 files) passed.
- 47 affected test files and all E2E files passed (1860 tests, in three overlapping runs that
  together cover every selected test). The full suite is left to CI on the pushed commit.
- `source_streams_test.py` has 114 tests now, 87 seconds, and also passed with terminal colours on. No test
  was removed. Each new test for a fix of the last review round failed without that fix.
- 676 commands without streams gave the same files, output and exit codes as before T-213.
- With a limit of one second, a child that never ends failed the test after 1.01 seconds.

### Second follow-up

The check of the first follow-up found no blocker. This commit fixes its small points and adds the maintainer's
later decision:

- A `*.streams` directory without its profile is also found in `.latinitas` next to the input.
- `streams recover` checks the folders before the first change and names one that it cannot open, list or change.
- Outputs refuse the lock file of a `*.streams` directory. A damaged state file gets one complete command for
  each way on. The guide lists a moved profile with a link at its old place as not detected.

Review at tier medium: a general reviewer and one for recovery, who also checked the fixes. Fixed: recovery
refused a folder that only held a staged file, a full disk was reported without the folder, one guide sentence
was wrong, and some rules had no test. Not taken, all from before this commit: raw errors for a closed stream
directory, misleading advice for a closed `backup` folder, and hidden staged files that can stay in an output
folder after an error or a kill.

Tests on the final code:

- `ruff check` and `mypy` (312 files) passed.
- 28 affected test files and all E2E files passed (1257 tests). The slow grammar pipeline and presentation files
  were left out, because this commit does not change what they use. The full suite is
  left to CI.
- `source_streams_test.py` has 116 tests now and also passed with terminal colours on. No test was removed.
- 676 commands without streams gave the same files, output and exit codes as before T-213.

### Review

Risk tier high: a coordinator, four specialists, three verifiers and a verifier of the outcome, who also
checked the fixes in three rounds. The blocking finding, reported by three specialists: `--checkpoint` could
replace the state of another source or stream. Also fixed: wrong or missing notices about lost rejections,
advice that led to permanent manual actions, `recover` deleting files that `pending.json` named without a
check, unreadable exports that were confirmed, folders of others that stopped runs without a stream, and
messages that could not be followed or pasted. The simplifier found that `generate` could wait for its own
lock. No required finding is open.

### Left open

- T-304: `phrases` outputs can still replace state files, now also those of a stream. `protected_files`
  already lists them.
- `pipeline export` and `setup` can create an absent file, such as `pending.json`, in a stream if a user names
  that path.
- A moved profile is not detected if its streams directory lies in none of the searched folders (that of the
  profile, that of the input and `.latinitas` in the latter), if such a folder cannot be opened, if the original
  profile was copied and still exists, or if a link to it stays at the old place. The guide lists these cases.
- If a project is moved while a write is pending, `streams recover` names a CSV that this write was the first
  to create but does not remove it, because the contract counts a missing new file as removed.
- A stream directory that was renamed by hand is not recognised if `stream.json` is lost and no command has
  locked it yet, or if `stream.json` is damaged and it lies below a linked directory.
- A report or a CSV refuses to replace a link named `*.streams` and a link to a stream. `preview --report-csv`
  still replaces a link further up the way, for example to the folder that holds the streams directory. The
  streams stay intact, but the profile no longer finds them. The follow-up did not change this.
- `pending.json` holds absolute paths, as the contract says. `streams recover` in a copy of an interrupted
  project therefore restores the CSV of the original.
- Power loss, macOS and network file systems were not tested.
- 2026-12-26T14:51:04Z: verification pass
- 2026-12-26T18:27:16Z: verification pass
- 2026-12-26T19:32:16Z: verification pass

### Third follow-up: errors name the file

T-296 found that `generate` named no file when the verb checkpoint was missing or unusable, against FR-5 and
section 11 of the contract.

- The error names the expected file and says what is wrong with it. Restoring or naming the file comes before the
  approval, which is explained. For a package or a stream it gives the `streams` command that takes over a copy.
- The withheld nominal CSV and the errors about the source scope, the identity file, row approvals and missing
  folders follow the same rule and are no longer cut off after 160 characters.
- Exit codes, written files and stored formats are unchanged.

Checks of both commits together, on their final `src/` and `tests/`: `ruff check`, `ruff format --check`, `mypy`, and
97 of 151 test files: all that call a changed command or import a changed module, the golden replays and the
three scans of the source tree (3891 passed, 8 skipped). The four changed test files also passed with the
terminal settings of GitHub Actions on Python 3.13 and 3.14 (361 tests each). The full suite is left to CI.

One independent reviewer checked both commits at tier medium in three rounds. Its one blocking finding came from a
fix of the first round: advice for a stream could have led to moving recorded rejections away. The last change,
two sentences that the reviewer proposed, was not reviewed again. The simplifier and `comment-hygiene` did not run.

Left open: "The stream changed meanwhile" names no file.

### Fourth follow-up: `claims`, `preview` and renamed exports

The third follow-up left `claims` and `preview` without the new messages, and its advice for a renamed export
took over the checkpoint but not the decisions, so rejected cards came back without a message.

- `claims` commands share the text of `generate` for a lost identity file and put restoring it first.
  `claims list` and `claims inspect` report it as the diagnostic `source_scope_unconfirmed` and keep exit 0,
  because `docs/agent-cli-contract.md` fixes the legacy exit codes. `claims inspect --check` now exits 1.
- `preview` names the unusable checkpoint and its problem in full. One line is unchanged: a missing verb
  checkpoint of a CSV. Line 45 of the four v0.4.0 `principal-*-preview.stdout` goldens fixes it.
- For a renamed package the advice confirms the earlier export first and continues it with the new one. For a
  mere copy of a checkpoint, and for a copied CSV, it says before the command which decision file to copy.
  The advice for a profile that already has streams keeps the decisions too.
- A file of another kind at the place of a checkpoint is named for what it is. `--manifest` with the profile or
  the source says so. Damaged and unreadable state files are named with a next step.
- An unreadable nominal checkpoint next to an input of a stream withholds only the nominal CSV (exit 0, before 2),
  as section 11 of the contract checks the two kinds separately.
- Stored formats and exported files are unchanged.

Checks on the final `src/` and `tests/`, unchanged during the runs: `ruff check`, `ruff format --check`, `mypy`, and 80 of
151 test files (3037 passed, 6 skipped): all that call `claims` or `preview`, the golden replays, the three scans of
the source tree and other direct users of the changed modules. Left out are `grammar_pipeline_test.py` and files that
only depend on it, which use only `serialize_anki_csv` from these modules. The two changed test files also passed with
the terminal settings of GitHub Actions on Python 3.13 and 3.14 (272 tests each). They have 17 new test cases; none was
removed. The full suite is left to CI.

One independent reviewer checked the commit at tier medium in several rounds. It found nothing blocking. The
medium findings, all fixed: a path that is not UTF-8 stopped `preview` and `generate`, and two ways in which the
advice still lost a rejection silently when the profile already had a stream. The simplifier did not run.

Left open:

- The `streams confirm` commands in stream errors do not repeat `--manifest`. If the identity file of a CSV is
  elsewhere, the command stops with an error that names the option. Nothing is lost.
- `streams confirm --checkpoint` says nothing about missing decisions if a user skips the copy that the advice
  asks for.
- `generate` into a folder whose name is not UTF-8 writes its files and then exits 2 at the `Output:` line.
- "The stream changed meanwhile" names no file.

### Fifth follow-up: advice that replaces no file

The check of the fourth follow-up found that "Move it to its own place" could make a user replace a valid decision
file, and that the long checkpoint error misled.

- A file of another kind at the place of a checkpoint is to be renamed to a name that no file has yet. Only decisions
  whose own place is free are to go there. That message then names no other step, because another one could copy a
  file to the same place.
- Errors about a checkpoint or an identity file have a line for each situation, the most common first. The advice
  renames a file that is in the way before another one takes its place. For a CSV it copies the files of the earlier
  export and leaves the originals unchanged.
- The message says whether the decisions next to the CSV count. A path cannot add a line to a message.
- `claims record`, `import-review`, `export-review` and `archive-stale` report `source_scope_unconfirmed` too, and
  only an existing decision file "looks stale". `archive-stale` gives a next step for an unreadable identity file.
- `preview` and `streams confirm` say what a decision file given as `--manifest` is. `--checkpoint` for a package
  prints the real profile path. The report forms of `preview` name an unusable checkpoint on the error output.
- Exit codes, stored formats and exported files are unchanged. The text `preview` prints for a missing verb
  checkpoint of a CSV is unchanged, because the v0.4.0 goldens fix it.

Checks on the final `src/` and `tests/`, unchanged during the runs: `ruff check`, `ruff format --check`, `mypy`, and the
same 80 of 151 test files as before (3045 passed, 6 skipped), which include every file that calls a changed command.
The five changed test files also passed with the terminal settings of GitHub Actions on Python 3.13 and 3.14 (544 tests
each). There are 8 new test cases; none was removed. Two test files parsed `preview --json` together with the error
output and now read only the standard output. The full suite is left to CI.

One independent reviewer checked the change at tier medium in three rounds. The medium findings, all fixed: a route
for misplaced decisions was missing, "still count" was false in some states, following the CSV advice changed files
of the earlier export, and one message named the same place twice. The fixes of the last round, for two false
sentences in rare states, were tested but not reviewed again. The simplifier did not run.

Left open: the points of the fourth follow-up. In Python, the text of such an error separates its lines with NUL.

### Sixth follow-up: what an approval costs, and advice after a new scope

The check of the fifth follow-up found a false sentence about learning progress in every checkpoint error, and advice
that replaced an identity file the same run had just written.

- The last line of a checkpoint error says that an approval changes no ID, so a repeat import updates the notes, and
  that `generate` can no longer notice cards that went missing. It also fits a learner without a backup. Only a new
  scope is said to give new IDs.
- If `generate --approve-scope` writes the verb CSV and withholds the nominal one, the message names the identity file
  and the verb checkpoint that the run wrote. They are renamed before the files of an earlier export take their places.
- If a verb checkpoint stops `generate --approve-scope`, the error asks for the missing identity file and leaves the
  checkpoint, which may be the right one, where it is.
- A copy of a CSV in a stream takes the identity file of the confirmed CSV. The output itself, not
  `claims archive-stale`, names the decisions that do not count. Misplaced decisions carry the warning about the
  approval again.
- Exit codes, stored formats and exported files are unchanged.

Checks on the final `src/` and `tests/`, unchanged during the runs: `ruff check`, `ruff format --check`, `mypy`, and 57 of 151
test files (2402 passed, 1 failed): all that mention these messages, the approvals or the changed modules, the end-to-end
tests with the golden replays, and the three scans of the source tree. The failure was
`test_http_timeout_is_bounded_and_unknown` in `providers_test.py`, whose request has a limit of one second; the whole file
passed on the idle machine afterwards (144 tests). The two changed test files also passed with the terminal settings of
GitHub Actions on Python 3.13 and 3.14 (254 tests each). There are 35 new test cases in 7 tests; none was removed. The
full suite is left to CI.

One independent reviewer checked the change at tier medium in five rounds, the last one on the final wording. It found
nothing blocking. The medium findings, all fixed: printed steps that failed for a CSV without an ID column, a missing
message with `--nominal-checkpoint`, and dead ends in a profile with streams. The simplifier did not run.

Left open, besides the points of the fourth follow-up:

- `generate --help` still says "New scheduling" for `--approve-fresh-import`. The text is older and fixed by a golden.
- The line "Stale rejections" of the preview says that `claims archive-stale` lists them, which is false for a note that
  a setting hides. It dates from T-210.
- `source_stream_unconfirmed` offers `--continue` also for a CSV with another scope, where that command is refused.
- The error about a missing identity file does not name the case of a learner without a backup.
