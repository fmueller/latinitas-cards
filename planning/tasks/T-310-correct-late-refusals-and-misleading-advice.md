---
id: T-310-correct-late-refusals-and-misleading-advice
title: Correct late refusals and misleading advice
status: todo
priority: high
spec_ref: specs/v0.5.1.md#stable-checkpoint-location
dependencies:
    - T-309-manage-notes-with-html-characters-in-ids
updated_at: "2026-12-29T15:06:11Z"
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
