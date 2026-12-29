---
id: T-310-correct-late-refusals-and-misleading-advice
title: Correct late refusals and misleading advice
status: completed
priority: high
spec_ref: specs/v0.5.1.md#stable-checkpoint-location
dependencies:
    - T-309-manage-notes-with-html-characters-in-ids
updated_at: "2026-12-29T17:54:55Z"
---

# T-310-correct-late-refusals-and-misleading-advice Correct late refusals and misleading advice

## Description

The first round of the release QA found no violation of the spec on `3a6b0e5`. The checks before
it left small known problems: some messages give steps that fail or omit an option, some refusals
name no file or cause, and `delegation create` accepts a recipe name that does not exist. None of
them exports a wrong card. This task corrects them together, so that the offline acceptance and
the release QA run again only once.

## Acceptance

Reproduce each point through the public command first. If a point does not occur, record that and
change nothing for it. A learner who follows each printed step literally reaches the stated
result, and recorded decisions and checkpoints survive.

`--nominal-checkpoint` and `--approve-scope`:

- A verb checkpoint given as `--nominal-checkpoint` is named as such. The advice does not lead to
  a second refusal.
- If `--nominal-checkpoint` names a file of an earlier export, no step copies a file that an
  earlier step renamed. With a stream, the advice is to leave the option out.
- With `--approve-scope --checkpoint FILE` and streams, the printed `streams confirm` command
  contains `--checkpoint FILE`. With both fresh-import approvals, the note names the new nominal
  checkpoint too.
- With misplaced decisions and `--approve-scope`, the steps are in an order that works, and the
  old verb checkpoint is named.
- The text says that no ID changes only if the source identity setting is unchanged.

Streams and checkpoints:

- Printed commands start with `latinitas-cards` and contain `--manifest` where the run needed it.
- `source_stream_unconfirmed` offers `--continue` only for a stream that can take the file.
- "The stream changed meanwhile" names the stream or file.
- The error for a missing identity file says what to do without a backup. A checkpoint at the
  place of the identity file is called a checkpoint.
- `--checkpoint` with a reserved name that does not exist is not called a file with decisions.
- `streams confirm --checkpoint` says if no decision file lies beside that checkpoint.

Other commands:

- The "Stale rejections" line of `preview` does not promise that `archive-stale` lists entries
  that it does not list.
- `annotations segment` and `claims export-review` refuse a protected output before the long work,
  if that is a small change.
- A refusal of `managed capture` names the note and the cause. After Anki's editor rewrote markup,
  `managed plan` names `managed reconcile` as the way out.
- `delegation create` and `extend` refuse a recipe name that no card of the entry's input kind can
  have, and list the valid names. Stored mandates stay readable and keep their effect.

Guides:

- `docs/managed-capture-and-adoption.md` says that the source fields are copied from the snapshot
  for every later plan, and what to do about decomposed letters and non-breaking spaces.
- `docs/reviewed-claim-cli.md` says that nothing reports a lost decision file without a source
  stream: rejected cards return. Back the file up or use a stream.
- The guide on delegated review names the 256 KB limit for recognizing a submission file.

Everything else keeps its bytes and exit codes, above all exported CSVs, stored files, the
v0.4.0 and T-154 goldens, the contract and its examples.

## Verification Notes

Compare v0.5.0 or `3a6b0e5` with the final code through the public commands, and follow each
changed advice literally on a disposable deck. Run the checks for the changed code and leave the
full suite to CI, as the loop does.

## Implementation Notes

- It runs after T-309 and before T-216. It changes package code, so T-296's evidence must be
  renewed and the release QA repeated on the new candidate.
- Not in this task, because the maintainer decides: the review keys on the Meaning control, the
  help text of `--approve-fresh-import`, and the meaning field that a new `setup` proposes.
- `delegated_rules.py` stays unchanged.

### Result

Each point was run on `add9edb` first, except three that were read in the code and its tests: a package after changed
identity settings, and the messages of `managed capture` and `managed plan`.

| Point | On the base | Now |
| --- | --- | --- |
| Verb checkpoint as `--nominal-checkpoint` | "X and X are one file", or "belongs to another source" | named as the verb checkpoint; the advice drops the option |
| Nominal file of an earlier export, `--approve-scope` | a step renamed the file that a later step copied | nothing moves a file that an option names; with a stream the option is left out |
| `--approve-scope --checkpoint FILE`, streams | command without the option | command contains it; the note names the new nominal checkpoint |
| Misplaced decisions, `--approve-scope` | steps in the wrong order, no verb checkpoint | working order, both checkpoints named |
| "changes no ID" | without a condition | only if the source identity setting is unchanged |
| Printed commands | `streams …`, partly without `--manifest` | can be pasted |
| `source_stream_unconfirmed` | always offered `--continue` | only for a stream that can take the file |
| "The stream changed meanwhile" | no name | names the stream or file |
| Identity file missing, or another file in its place | no way without a backup; "cannot be read" | says both; misplaced decisions go to their own place |
| `--checkpoint` with a missing reserved name | already correct, not reproduced | unchanged |
| `streams confirm --checkpoint` without decisions | silent | a notice with the command to add them |
| "Stale rejections" | promised that all are listed | names the three exceptions |
| Protected output of `segment` and `export-review` | refused after the work | refused before it; the late checks stay |
| `managed capture`, `managed plan` | no note; no way out | note and cause; fields and `managed reconcile`, on stderr only |
| Unknown recipe in a new scope | stored | refused with the valid names; stored mandates keep their effect |

Two more steps lost decisions on the base too, and are corrected: a repeat of the export before the decision file was
restored, and an approval that replaced a file at the usual nominal place without a word.

`curated/1` is the material of curated cards, not a recipe. A mandate may still name it, as the maintainer asked, but
the refusal does not list it.

### Evidence

A script ran the steps of each printed way in the printed order on disposable decks: no stream, an own stream and
streams of other collections; package and CSV; IDs from a column and from the identity file; with and without nominal
cards. The ways back to an earlier export gave the same CSV bytes, and no file of another deck changed. Without a
checkpoint, `--approve-fresh-import` keeps every row and ID, and the note that the checkpoint held back returns, as
the message says. Plans, journals, exit codes and `--json` structures equal the base.

The guide's statement on non-breaking spaces: Chromium writes them as `&nbsp;`, and a second import with Anki 26.9.3's
library restores the text. Anki's own editor was not run.

### Left out

- After `generate --checkpoint FILE`, `source_stream_unconfirmed` prints its command without that option. The next
  message then has a command that works, and nothing is lost. The base does the same.
- If Anki's editor rewrote quotes in a Source ID, `managed plan` blocks the note without a line on stderr. The guide
  has the step.

### Review

Risk tier high. A coordinator and two independent specialists found two blocking problems, both fixed: with
`--manifest`, a step moved the identity file of another deck, and decisions at the place of the identity file were
lost. The specialists' findings are fixed too, except the two points above. The coordinator confirmed the fixes.
Comment hygiene was skipped, because `uncomment` 3.7.0 is not installed.

### Tests

The maintainer's loop replaces the full suite with focused checks. All ran on the committed `src/` and `tests/`:

- `uv run ruff check` and `uv run mypy` passed.
- 87 test files: the eight changed ones, those of the edited modules and their direct users, the golden replays,
  `interaction_test.py`, `corpus_output_test.py`, `cli_test.py`, and those that read the changed documents. 3,567
  passed and 8 were skipped.
- The eight changed test files also passed with GitHub's terminal settings (763 passed, 2 skipped).

The planning commits `ee6ca06` and `67a08ce` came in after these runs and change no code or test. Ruff, mypy and the
tests that read the specs were run again after them. The full suite is left to CI.
- 2026-12-29T17:54:55Z: verification pass
