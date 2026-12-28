---
id: T-308-protect-state-files-from-every-output
title: Protect state files from every output
status: todo
priority: high
spec_ref: specs/v0.5.1.md#profile-setup-clarity
dependencies:
    - T-306-read-newer-anki-packages-and-refuse-damaged
updated_at: "2026-12-28T13:14:24Z"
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
