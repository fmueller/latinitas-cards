---
id: T-313-keep-rejected-cards-out-when-nominal-state-is
title: Keep rejected cards out when nominal state is missing
status: todo
priority: high
spec_ref: specs/v0.5.1.md#stable-checkpoint-location
dependencies:
    - T-312-suggest-meaning-field-and-correct-import-help
updated_at: "2026-12-30T05:26:53Z"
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
