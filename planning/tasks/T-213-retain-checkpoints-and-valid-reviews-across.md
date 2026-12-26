---
id: T-213-retain-checkpoints-and-valid-reviews-across
title: Retain checkpoints and valid reviews across package renames
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#stable-checkpoint-location
dependencies:
    - T-212-hide-withheld-morphology-through-persisted
updated_at: "2026-12-26T14:51:04Z"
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
  - A `*.streams` directory without its profile is also found in the folder of the input.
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
- An output can replace a file in the directory of another profile that is writable but not listable.
- `pending.json` holds absolute paths, as the contract says. `streams recover` in a copy of an interrupted
  project therefore restores the CSV of the original.
- Power loss, macOS and network file systems were not tested.
- 2026-12-26T14:51:04Z: verification pass
