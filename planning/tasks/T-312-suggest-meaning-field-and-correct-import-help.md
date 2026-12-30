---
id: T-312-suggest-meaning-field-and-correct-import-help
title: Suggest the recognized meaning field and correct the import help
status: completed
priority: high
spec_ref: specs/v0.5.1.md#profile-setup-clarity
dependencies:
    - T-311-let-review-keys-work-on-the-meaning-control
updated_at: "2026-12-30T01:35:58Z"
---

# T-312-suggest-meaning-field-and-correct-import-help Suggest the recognized meaning field and correct the import help

## Description

Two texts mislead learners. A new interactive `setup` recognizes a meaning field such as
`Deutsch`, but its prompt says "(blank for none)" and shows no default. Enter saves a profile
without a meaning field, so the cards have no meanings; `--non-interactive` keeps the field.
v0.5.0 does the same. The help of `--approve-fresh-import` says "New scheduling, not a scheduling
migration", which is false if only the checkpoint was lost: the export then has the same IDs.

The maintainer approved both changes on 2026-12-29.

On the same day the maintainer added a third change. `generate --input b.csv --manifest
a.csv.latinitas.json --approve-scope` replaces the identity file of `a.csv` without a message if
that file is in the older format without a source scope. The file links the notes of `a.csv` to
their cards in Anki. The code before T-310 does the same; v0.5.0 is not checked yet. `generate`
must refuse this and leave the file alone.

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
- `generate --approve-scope` stops if `--manifest` names an unscoped identity file at the default
  place of another CSV that exists. It exits 2 before the first write and changes no file. The
  message names the identity file and the CSV it belongs to, and says to copy the file and to name
  the copy with `--manifest`. Following that step literally works and leaves the first file as it was.
- Relative paths, `..` and links to that file are refused too. Other letter case is tested where the
  disk allows it, otherwise simulated and named as such.
- These cases keep their exit codes, messages and files: the CSV's own identity file, an identity
  file with a free name, one whose CSV no longer exists (a renamed deck), a missing or damaged
  file, a file that already has a scope, and every run without `--approve-scope`.
- `docs/deterministic-csv-export.md` describes the refusal next to `--approve-scope`, and the
  changelog names it.
- Guides and README examples that show the prompt or repeat the claim match the new texts.

## Verification Notes

Use a real terminal session for the prompt, for a CSV and a package, with and without a
recognized field, and compare the saved profiles with v0.5.0. For the identity file, reproduce the
silent replacement on the base commit and on v0.5.0 first, and compare the bytes of every file
before and after. Run the checks for the changed code and leave the full suite to CI.

## Implementation Notes

- It runs after T-311 and before T-216. T-296 and the release QA then run on the result.

### Result

- **Setup.** A new interactive `setup` shows the recognized meaning field in brackets. Enter keeps it and `-` saves none.
  If the learner answers another note type that lacks the field, nothing is suggested. The prompts for the entry,
  principal-parts, meaning and word-class fields show control characters as text; before, three of them printed them raw.
- **Changed with it.** In a new interactive setup, Enter now also keeps the field of `--meaning-field`, and a mistyped
  name exits 2 as with `--non-interactive`. Before, both ended in a profile without a meaning field.
- **Help.** The sentence now says that the option starts a new checkpoint from this export and changes no ID or schedule.
  The help for nominal cards says nothing that contradicts it and stays as it was.
- **Identity file.** `_keep_other_identity` in `preview_export.py` refuses before the first write. A CSV that exists but
  cannot be looked up, for example in a closed folder, counts as existing.

### Reproduction

The base `0ee43a2` and v0.5.0 behave the same in all three points. With `--approve-scope`, both replaced
`a.csv.latinitas.json` with exit code 0 and no message, with and without an ID column. With only the checkpoint lost, an
approved export was byte-identical to the first one, so the old help was false.

### Checks by hand

- 16 setup cases in a real terminal on v0.5.0, the base and the new code, for CSV files and packages. Enter at every
  prompt saved the same bytes as `--non-interactive`, except where an answer differed from Enter.
- 35 identity file cases on the base and the new code, comparing every file. Only the 13 cases with the file of another
  CSV changed: exit code 2 and no file changed. The other 22 kept exit code, output and changed files.
- The printed copy step was followed as written, with and without an ID column, with nominal cards and all approvals
  together. Every file of the first deck kept its bytes.
- Other letter case is only simulated with hard links, because this kernel cannot mount a disk that ignores case.

### Review

Risk tier high, because a lost identity file cannot be restored by a revert: a coordinator, four independent reviewers
and two verifiers. Fixed: a missing terminal guard in the new prompt function, an identity file that was still replaced
if its CSV could not be looked up, control characters in the word-class prompt, a mistyped `--meaning-field` that was
dropped without a message, and texts that promised too much. The coordinator confirmed the fixes. Comment hygiene was
skipped, because `uncomment` 3.7.0 is not installed.

Known limits, none of which loses entries that the base keeps:

- A file under a name of its own is not protected, also if the default place of another CSV is a link to it. The guide
  says so.
- If the named path leads through the default place of a third CSV that exists, the run is refused even if the link ends
  at the CSV's own file. The base accepted that.
- An identity link to a place that cannot be reached counts as missing, as before, so the link is replaced.
- Without `--approve-scope`, `generate` still advises to rename the unscoped file, also if it belongs to another CSV. The
  acceptance list keeps that message.
- After an answered note type with a meaning field of another name, setup suggests none.
- The prompt for the source note type still prints control characters of a note type name raw.

### Tests

The maintainer's loop replaces the full suite with focused checks. They ran on the final `src/`, `docs/`, `README.md` and
`CHANGELOG.md`:

- `uv run ruff check` and `uv run mypy` passed, again after the last test edit.
- 62 test files: the four changed ones, those of the edited modules and their direct users, the golden replays,
  `interaction_test.py`, `corpus_output_test.py`, `cli_test.py` and others that scan the source tree or read the changed
  documents. 2,421 passed and one failed: the list of reviewed text comparisons in `corpus_output_test.py` lacked the
  new check for `-`. The entry was added, and that file then passed with all 31 tests. No other file changed after the run.
- The four changed test files also passed with GitHub's terminal settings.

Seven tests were added (nine cases, about 3 seconds) and none removed. Left out: `providers_test.py`, which runs
`generate` only with `--usfx`, a path that did not change, and test files that use none of the edited code. The full suite is left to
CI, with Python 3.13 and 3.14.
- 2026-12-30T01:35:58Z: verification pass
