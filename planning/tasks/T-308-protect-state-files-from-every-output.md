---
id: T-308-protect-state-files-from-every-output
title: Protect state files from every output
status: completed
priority: high
spec_ref: specs/v0.5.1.md#profile-setup-clarity
dependencies:
    - T-306-read-newer-anki-packages-and-refuse-damaged
updated_at: "2026-12-28T20:23:56Z"
---

# T-308-protect-state-files-from-every-output Protect state files from every output

## Description

T-304 protects source streams from every command, and the deck's own state files from `phrases`.
Its task note lists the gaps that remain. T-304 caused none of them:

- `split`, `annotate`, `cloze`, `generate` and `preview --report-csv` can replace decisions,
  checkpoints, managed state, mandates or review records if the user names such a file as output.
  `phrases` can still replace the last three and an identity file with a name of its own.
  The replaced decisions are lost.
- `pipeline adapt`, `--save-profile`, `curated export` and `curated preview` can write among
  mandates, which can withhold every delegated card.
- `setup --profile` can save directly in a `*.streams` directory.
- On a file system that ignores letter case, mandate folders and state files that do not exist yet
  are recognized only in their usual spelling.

The task also corrects one help text: `--terminology` of `preview` and `generate` says
`user (German)`, but `user` also works with English.

## Acceptance

- No command that writes a file the user names replaces an existing decision file, archived copy,
  checkpoint, managed state, mandate, revocation or review record, whatever its name and whichever
  deck it belongs to. Commands whose purpose is to continue that file still do so. Start from the
  table in the T-304 task note and check every command in it.
- No such command creates a file among mandates or under a name that the tool reads as state,
  also in another letter case. `setup --profile` refuses a path inside a `*.streams` directory.
- Each refusal comes before the first write, names the path and the reason, exits nonzero, gives
  valid JSON with `--json`, and leaves every file unchanged. Cover links and relative paths.
- Ordinary outputs work as before, with the same bytes. That includes replacing an earlier output of
  the same command where this is allowed today, and existing profiles in unusual places that
  are only read. Report every formerly working target that is now refused.
- Use one shared rule and extend the existing ones in `preview_export.py` and `source_streams.py`;
  do not add a second list. Reading a large ordinary output to recognize it must stay cheap.
- The help of `preview` and `generate` names German and English for `user`. Only this text changes
  in the two help goldens. Exported and stored goldens stay byte-identical.
- The guide says which targets are refused and what remains unprotected, for example hard links.

## Verification Notes

Compare v0.5.0, the base and the final code through the public commands, with a decision file, a
checkpoint and a mandate under their usual names and under names of their own. Run the checks for the
changed code and leave the full suite to CI, as the loop does.

## Implementation Notes

- It runs after T-306, which owns `cli.py` before it, and before T-296.
- On 2026-12-28 the maintainer, Felix Müller, answered "Yes to all four as recommended" in the
  [loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a). The first
  question asked for this task, the second for the help text. The other two corrected the spec and
  the contract. An agent recorded this decision; it did not make it.

### What changed

- `state_files.py` holds the one rule. `reject_state` takes all outputs of a command before its first
  write. It recognizes a state file by the start of its content: at most 4 KB of a file that is not
  JSON and 256 KB of one that is, after at most 256 KB of blank space. It also refuses the names and
  folders that the tool reads as state, in any letter case. The lists that `phrases` and `preview_export.py` had for this are gone.
- `reject_other_state` lets `--manifest`, `--checkpoint` and `--nominal-checkpoint` continue only a file
  of their own kind. `generate` refuses a wrong `--manifest` or `--checkpoint`
  before it reads the deck. `reject_new_store` does the same for the place of a new `--delegation` directory.
- A damaged state file and one from a newer version are recognized like any other. One whose beginning
  is damaged is known only by its usual name.
- No stored format changed, and the contract did not contradict the code.

### Targets that worked before and are refused now

- every existing state file of any deck, whatever its name, among them the `run.json` of a pipeline run
  and the submissions of agent reviews
- new files, and folders that a command would create, with a name ending in `.claims.json`,
  `.latinitas.json`, `.latinitas-cards.json`, `.latinitas-nominal-cards.json`, `.streams` or
  `.latinitas-review`, also with `.lock`, or with the name of an archived decision file
- paths at or below `.latinitas/delegation`, a `mandates` or `revocations` folder if either holds a
  record, a `*.latinitas-review` directory, a `curated-history` folder, the `selection` folder of a
  curated run, and the `decisions`, `stages`, `artifacts`, `analyses` and `selection` folders of a
  pipeline run
- a new `--delegation` directory below one of these mandate folders
- for `preview --report-csv`, `generate` and `claims export-review`, a path that differs only in letter
  case from the source, the profile or a state file of the deck
- for `setup`, also with `--reconfigure`, saving a profile below a `*.streams` directory or in one of
  the folders above; one that is there already is still read
- another kind of state file for `--manifest`, `--checkpoint` or `--nominal-checkpoint`
- an existing nominal CSV that cannot be read, if its name came from the tool

The checkpoint at the usual place beside the deck stays replaceable with `--approve-fresh-import` or
`--approve-fresh-nominal-import`, also if it holds something else. That is the way to recover it.
The guide lists what remains unprotected.

### Evidence

- On v0.5.0 and on the base 7604ff8, `split` replaced a decision file, a verb checkpoint and a
  mandate, each under its usual name and under one of its own. The final code keeps all six.
- With 14 kinds of state file under a name of their own, `split`, `annotate` (CLTK replaced by a
  stub), `cloze`, `generate`, `preview --report-csv`, `authored export` and `corpus normalize` lost all
  of them on the base; `phrases select` and `recipes` lost all but the checkpoints. The final code
  keeps all of them, and these commands still replace an ordinary CSV.
- `split` onto an existing CSV of 1.5 GB took 1.9 to 2.0 s before and 1.8 to 2.2 s now; onto 500 MB
  of JSON 1.4 s before and 1.4 to 1.6 s now.
- Other letter case was tested on Linux only, so a disk that ignores it was simulated by comparing
  names. `annotate` did not run with the real CLTK.

### Checks

All on `src/` and `tests/` of 634672e: `ruff check`, `ruff format --check` and `mypy` (327 files); the
affected test files as selected then in two runs (1149 passed and 6 skipped; 768 passed and 2
skipped), among them the golden replays and the scans of the source tree; the seven changed and added test files with terminal
colours on as in GitHub Actions (440 passed, 6 skipped). The full suite did not run; it is left to CI.
The selection missed `destination_capture_test.py`, which reaches the changed code through `managed
adopt` and failed in CI.

Review: risk tier high. One coordinator and two specialists reviewed, and one of them checked every
later fix. Nothing was left open then; the follow-up below lists what a later check found. One
regression came from the tests instead: a wrong nominal checkpoint at its usual place could no longer
be replaced with an approval. `comment-hygiene` did not run, because
`uncomment` is not installed. The simplifier did not run on the last two fixes, one condition each.
- 2026-12-28T17:44:58Z: verification pass

### Follow-up to 634672e

The loop thread checked the pushed commit, found seven points and asked for one more commit:

- The Build failed in `destination_capture_test.py`, which expected the old message. It expects the new one.
- An output could still replace the human reviews of a pipeline run, or the `run.json` without which they
  cannot be read. Both are refused now, and so is every path in the run's own folders. A damaged `run.json`
  does not open them.
- Decision files with only archived entries, or with blank space before the content, were not recognized.
- A nominal checkpoint was taken for a verb checkpoint if its keys stood in another order.
- Two ordinary files were refused by mistake: JSON with the keys `version` and `decisions`, and JSON with
  `decision_id` and `created_at`. Folders like `decisions/<64 hex digits>` are refused only in a pipeline run.
- `generate` refused a wrong `--checkpoint` only after reading the deck: 6.1 s with 2,500 verbs, now 1.4 s. A
  decision file as `--manifest` was refused in 1.5 s before and is now; the message now says what the file is.
- `form-parsing export` and `terminology upgrade` printed control characters of a refused path. The
  changelog did not name `corpus normalize` and `corpus-cards select --report`.

The contract limits the sixth point. Its section "Which checkpoint is used" says that a refused nominal
checkpoint withholds only the nominal CSV. So with a decision file as `--nominal-checkpoint`, `generate`
keeps that file, writes the verb CSV and exits with 0, as before.

Not recognized under a name of its own: a decision file cut off right after `"decisions":`, and one from
a newer version whose entries have no key ending in `_fingerprint`.

Checks of the follow-up:

- The selection now has every test file that uses the command line or a changed module, directly or through
  the helpers of another test file, and all of `tests/e2e`: 114 of 151 files. They ran on the final `src/`:
  4517 passed, 8 skipped, 1 failed. The failure was the list of comparisons in `corpus_output_test.py`,
  which still named one that the new code no longer has.
- After that run only two test files changed: this list lost the entry, and the new test for control
  characters uses a sequence that the terminal colours of GitHub Actions do not contain. Then the three
  changed test files passed with these colours on Python 3.13 and 3.14 (147 tests each), and `ruff check`,
  `ruff format --check` and `mypy` passed on the final code. The full suite is left to CI.
- Review: risk tier high, one independent reviewer in three rounds. It found one blocking, one medium and
  four low points or wording remarks, all fixed, and nothing blocking in the last round. It did not see the
  two test changes above. Two optional remarks on the wording of messages stay as they are. The simplifier
  saw only the first version of the follow-up, and `comment-hygiene` did not run.
- 2026-12-28T20:23:56Z: verification pass

### Second follow-up

An independent recheck found four low points:

- A verb checkpoint, a decision file or a reserved name given as `--nominal-checkpoint` got advice that could not
  work. The message now says what the file is and asks for another one. Exit codes and the verb CSV stay the same.
- A file that does not exist but has a reserved name was called a file with recorded decisions. The message now
  says that the name is reserved.
- `annotations segment` and `claims export-review` refuse a state file before they read their input.
- The guide lists that a submission or review record under a name of its own may not be recognized if more than
  256 KB come before the keys that identify it.

The third follow-up in the note of T-213 lists the checks and the review of both commits.
