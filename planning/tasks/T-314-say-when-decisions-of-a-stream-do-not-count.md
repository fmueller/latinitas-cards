---
id: T-314-say-when-decisions-of-a-stream-do-not-count
title: Say when decisions of a stream do not count
status: todo
priority: high
spec_ref: specs/v0.5.1.md#stable-checkpoint-location
dependencies:
    - T-313-keep-rejected-cards-out-when-nominal-state-is
updated_at: "2026-12-30T13:20:45Z"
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

## Verification Notes

Reproduce each case on the base commit. Follow the messages of the final code step by step and
compare the exported CSVs with the last good export. Run the checks for the changed code and leave
the full suite to CI.

## Implementation Notes

- It runs after T-313 and before T-216. It changes package code, so T-296 and the release QA run
  again on the result.
- Not in this task: a decision file that is copied into a stream by hand and lost again before the
  first write, and a lost decision file without a stream, linked or not.
