---
id: T-313-keep-rejected-cards-out-when-nominal-state-is
title: Keep rejected cards out when nominal state is missing
status: completed
priority: high
spec_ref: specs/v0.5.1.md#stable-checkpoint-location
dependencies:
    - T-312-suggest-meaning-field-and-correct-import-help
updated_at: "2026-12-30T11:00:45Z"
---

# T-313-keep-rejected-cards-out-when-nominal-state-is Keep rejected cards out when nominal state is missing

## Description

The second round of the release QA found this on `dced413`; `3a6b0e5` does the same. A deck has
verb, noun and adjective cards and a recorded rejection of a verb form. If the nominal checkpoint
is not usable and the decision file is not in its place, `generate` exits 0, writes the rejected
card into the verb CSV and records it in the verb checkpoint. The printed steps bring back the
decisions and the nominal checkpoint, but not the verb checkpoint. The next export then withholds
the whole verb note, because an exported card is gone, and names no way out.

- Case A: the decision file lies at the place of the nominal checkpoint. `generate` recognizes it
  and still exports without the decisions. At the place of the verb checkpoint it exits 2 before
  it writes anything.
- Case B: both files are missing, for example because a deck was copied under a new name with only
  some of its files, or both were lost. The message says that no rejection counts, but not that
  this verb CSV should stay out of Anki or that the verb checkpoint must come back too.

FR-5 asks for a safe recovery procedure. The contract does not change: section 5 says that the
verb CSV is written if the nominal checkpoint is *missing*. In case A a file with decisions is there.

## Acceptance

- Case A: `generate` exits 2 before the first write and changes no file, with and without
  approvals and `--approve-scope`, for CSV files and packages. It names the file and its right
  place. Following the printed steps gives the CSVs of the last export, and the rejection counts.
- If a decision file is also in its own place, the decisions count. The run then behaves as today.
- Case B: the verb CSV is still written and the exit code stays 0, as the contract says. If the
  decision file is missing, the message says not to import this verb CSV if there were decisions.
  Its steps bring back the decisions, the verb checkpoint and the nominal checkpoint of the same
  export before the command is repeated, for a lost file and for an earlier export under another
  name. Following them literally gives the CSVs of the last export.
- The steps are true for CSV files with an ID column and without one, for packages, with
  `--manifest`, `--checkpoint` and `--nominal-checkpoint`, and for decks in a stream. No step
  replaces or moves a file that holds decisions or belongs to another deck.
- A first export, and one that never had decisions, is not told that something is wrong.
- `preview` shows steps that work before a `generate` run.
- Exit codes, CSVs, stored files and JSON structures stay the same in all other cases, and no
  golden changes. The contract, its examples and `delegated_rules.py` stay unchanged.
- The changelog names case A, and `docs/managed-capture-and-adoption.md` says that after CSV rows
  moved, each later `managed plan` lists `Source Location` with `supported: false` and that
  nothing is blocked by it.

## Verification Notes

Reproduce both cases on the base commit. Follow the messages of the base and of the final code step
by step, one printed message at a time, and compare the exported CSVs with the last good export.
Run the checks for the changed code and leave the full suite to CI.

## Implementation Notes

- It runs after T-312 and before T-216. It changes package code, so T-296 and the release QA run
  again on the result.
- Not in this task: a lost decision file while every checkpoint is there. v0.5.0 does the same,
  and the guide explains it.

### Result

- **Case A.** If decisions lie at a place of the nominal checkpoint and the run has no decision file, `generate` exits 2
  before its first write and names the file and its place. The places are the default one, the stream's own file and
  `--nominal-checkpoint`. A file named by the option is copied, never moved. A refused verb checkpoint does not hide it.
- **Case B.** The verb CSV is written with exit 0, as before. The message first says not to import it if there were
  decisions, and brings back the decisions and the verb checkpoint, then the nominal checkpoint. `preview` and its
  report forms name the decisions too, in words that are true before a run.
- **`streams confirm`** names misplaced decisions as well. It called them a damaged checkpoint, and its commands dropped
  the rejections. If a learner ignores them, it says how many rejections stop counting.
- An unfitting `--checkpoint` is still refused before the deck is read, unless decisions are misplaced.

The contract and the code do not contradict each other here: section 5 lets the verb CSV through if the nominal
checkpoint is *missing*, and in case A a file is there.

### Checks by hand

- Both cases were reproduced on `d8feecd` for a CSV with an ID column, one without and a package: exit 0, and the verb
  CSV had the rejected card.
- 172 ways through the printed messages: 171 end with the CSVs of the last good export. The other names a copy that does
  not exist. With that copy in place, it ends the same.
- 1,436 states at both checkpoint places, base and final: 1,404 have equal exit codes, files, CSVs and JSON. The other
  32 are case A and changed from exit 0 to 2. 1,980 more states with streams and options: 351 case A runs
  changed from exit 0 to 2. In the others, only the text of `review_state_lost` differs.
- 276 runs with an unfitting `--checkpoint` give the same exit code, files and text on base and final.
- A deck that never had decisions also stops if `--nominal-checkpoint` names the decision file of another deck. Before,
  only the nominal CSV was withheld.

### Review

Risk tier high. A coordinator, three lanes, a reviewer of the fixes, two verifiers and one of the outcome. The blocking
findings are fixed: a refused verb checkpoint or `streams confirm` hid misplaced decisions, a later step copied older
decisions over restored ones, and two new texts of `streams confirm` moved decisions that count. The coordinator alone
checked the last two small changes. Comment hygiene was skipped, because `uncomment` 3.7.0 is not installed.

Left out, all low; the first should come first:

- A decision file that is copied into a stream by hand is not recorded in `holds`, so its later loss goes unnoticed. The
  base does the same, but the new messages lead more learners there.
- If the decision file in its own place is damaged and good decisions lie at the nominal place, `streams confirm` does
  not name the good copy, or says that the damaged one counts. Each way to a wrong CSV says that a rejection is lost.
- A stream that lost its decisions does not mention a file that only `--nominal-checkpoint` names.
- With misplaced decisions, an unfitting `--checkpoint` and an unreadable deck together, the deck is reported first.
- `--approve-fresh-nominal-import` without a decision file gives no warning, as before. The run cannot tell this from a
  first nominal export. The guide says so.

### Tests

The maintainer's loop replaces the full suite with focused checks. All ran on the final `src/`, `tests/`, `docs/` and
`CHANGELOG.md`:

- `uv run ruff check` and `uv run mypy` passed.
- 56 test files: the two changed ones, those of the edited modules and of the callers of the changed functions, the
  golden replays, `interaction_test.py`, `corpus_output_test.py`, `cli_test.py` and those that read the changed
  documents. 2,360 passed. An earlier run found that an unfitting `--checkpoint` was refused only after the deck was
  read; that is fixed, and one test now expects the new refusal of case A.
- The two changed test files also passed with GitHub's terminal settings (375 passed).

22 tests with 44 cases were added (about 32 seconds); 43 cases fail on the base code and one is a control. One test with
two cases was merged into others. Left out: the pipeline, provider, corpus text and CLTK test files, which use none of
the changed functions. The full suite is left to CI.
- 2026-12-30T11:00:45Z: verification pass
