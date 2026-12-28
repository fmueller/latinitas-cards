---
id: T-307-keep-deck-decisions-when-rows-move
title: Keep deck decisions when rows move
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#individual-review-round-trip
dependencies:
    - T-211-propose-cited-morphology-and-reuse-reviewed
updated_at: "2026-12-28T01:08:43Z"
---

# T-307-keep-deck-decisions-when-rows-move Keep deck decisions when rows move

## Description

A decision on a claim in a CSV deck is bound to the row number of the note. If the learner
inserts a row above it or sorts the file, every decision on a moved row becomes stale. Accepted
forms are then withheld, and the cards of a rejected form can return. The loop reproduced this on
v0.5.0 and on `493288b`, also with a source stream. Packages use the note ID as location.

A stale entry also does not record which claim it was about (contract D23). After a change of
the source text, T-211 can therefore suggest a split again that the learner rejected.

Let each new decision on a deck claim also record its note, role and kind.

## Acceptance

- New decisions keep counting after rows are inserted, removed or sorted, if the note keeps its
  identity and its text. Cover identity by an ID field, by the identity file and in a source
  stream. If the identity is lost, ambiguous or used twice, no decision moves to another note,
  and the report says why it is stale.
- After a change of the source text, a rejected split or explanation is not suggested again for
  the same note, role and kind until the learner decides again. The sheet report says so and
  names a way out that works. A changed text still ends every acceptance.
- A stale rejection of a role still stops withholding its cards after the text changed, as D23
  decided. Reports keep counting it.
- Check whether decisions recorded by v0.5.0 and by earlier builds of v0.5.1 can count again
  after rows moved, for example by trying other row numbers for the same note. Do it only if
  the match is exact and unambiguous and stays fast for 3,000 notes; otherwise document the limit.
- Files of versions 1 and 3 stay readable and are never rewritten without a new decision or an
  archive command. An older program refuses the new format with an error and does not drop the
  new data. Reading, archiving, streams, inspection and the acceptance adapters all know it.
- Fingerprints of unchanged claims, decks without decisions, packages, phrase inputs and
  form-parsing keep their output. A returning rejection of a card that was already exported goes
  through the existing checkpoint review.
- `claims archive-stale` names note, role and kind of an entry that records them.
- Update sections 4, 9, 11 and 15 of `docs/v0.5.1-contract-proposal.md`, their examples, the
  guide and the changelog. The maintainer approved the change of the format and the contract
  within this list; anything beyond it needs a new decision.

## Verification Notes

Compare v0.5.0, the base and the final code through the public commands, for CSV and package
decks with and without a stream. Include a rejection that meets a newer acceptance, two notes with
the same text, swapped IDs, and a clock that was set back. Run the checks for the changed code and
leave the full suite to CI, as the loop does.

## Implementation Notes

- It runs before T-293, which owns `claim_review.py` next.
- On 2026-12-27 the maintainer, Felix Müller, answered "Yes, add the task as recommended" in the
  [loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a). The question
  named both effects and their cost: a new decision file format, which v0.5.0 probably cannot
  read, and a changed contract. An agent recorded this decision; it did not make it.

Delivered 2026-12-28.

- Each new deck decision records `claim: {note, role, kind, row}`. The first one raises the
  decision file to version 4. Earlier entries stay in it as they were. Reading never writes, and
  phrase and form-parsing files stay version 1. v0.5.0 and 5775841 refuse the file with
  `unsupported_version` and leave it unchanged.
- An entry with `claim` is compared with the claims of the same note, role and kind, as if the
  note still stood in the recorded row. The fingerprint formulas did not change, and only a
  matching fingerprint makes a decision count.
- A stale rejection of a split or an explanation keeps that suggestion away. The report names the
  reason `earlier_decision` and both ways out. A stale rejection of a role withholds nothing (D23).
- Stale messages name the note, role, kind, old row, present location and possible causes.
  `claims archive-stale` adds `location` and `recorded_row`.
- Decisions without `claim` do not follow moved rows. An exact search over all rows needs 144
  million comparisons for 3,000 notes; the hashing alone takes about 15 minutes (measured on a
  sample and scaled up). They count again in the old order, or the learner decides again.
- The frozen claim goldens did not change. The replay removes `claim` from the newly recorded
  principal-part file before it compares it; the other two families must match byte for byte.

Known limits, for the maintainer:

- A package that returns with the same GUIDs but other numeric note IDs still makes its decisions
  stale, as in v0.5.0. The guide, the contract and the message say so.
- Two own texts that cancel each other on a claim without a suggestion can still be archived one
  by one. Recording the claim does not change this: both name the same claim.
- Stale own text for a removed note can still hold back suggestions for another note with the
  same verb, as before.
- Output change 7 in the spec says that decisions ignored because rows moved count again. This
  holds for new decisions only. Contract sections 1 (D23) and 16 do not mention the new format,
  because the approval covered sections 4, 9, 11 and 15.

Seconds before (5775841) and after with a new file and with an old one, one run each:

| Case | 300 verbs, tag filter | 1,185 verbs, CSV |
| --- | --- | --- |
| `export-review`, one changed text | 16.7 / 4.0 / 11.4 | 26.7 / 12.5 / 22.3 |
| `generate`, one changed text | 9.9 / 4.3 / 7.3 | 26.1 / 13.5 / 21.9 |
| `archive-stale`, one changed text | 24.2 / 8.7 / 15.8 | 45.9 / 21.1 / 38.5 |
| `export-review`, sorted | not measured | 25.3 / 12.6 / 22.8 |

### Review

Independent `conventional-review` at the high risk tier, because a stored format changes: a
coordinator, five specialists, a verifier and a separate attempt to break the main promises
(428 random runs with 6,154 steps, no mismatch). No finding was blocking. Fixed: false reasons
for stale entries after a change of the word class or a reference; a golden replay that no longer
noticed a wrong version; a wrong entry number in an error; four lost or missing test guards; and
inaccurate sentences in the guide and the contract. The coordinator verified the fixes. The
comment-hygiene pass was skipped because `uncomment` is not installed.

### Checks

On the final code, Python 3.14. The full suite did not run locally, as the maintainer decided for
this loop; it is left to CI, also for Python 3.13. Only this note and Taskrail's own files changed
after these runs.

- `uv run ruff check` and `uv run mypy` pass.
- 1,775 cases passed in 45 files: the changed and new tests, the tests of the edited modules and
  their direct users, the golden replays, and `interaction_test.py`, `corpus_output_test.py` and
  `cli_test.py`.
- With terminal colours on, all cases of the six changed or new test files passed.
- New: `moved_rows_test.py` with 18 cases in about 23 s. No test was removed.
- The guards added after the review for a second archiving, own text without `claim`, the entry
  number, the adapter, the hidden review data and the golden replay each fail on the fault they
  target.
- 2026-12-28T01:08:43Z: verification pass

### Follow-up after the independent check

Changed 2026-12-28, after 571c51a:

- `claims archive-stale` takes the reason for a stale entry from the first reading in which its note
  makes claims, as `location` already did. It no longer blames the source-tag filter, or nominal
  cards that are off, when the text of the note changed. An entry on a noun or adjective that this
  version labels differently now names that as the reason.
- The stale messages also allow for a `claim` that was edited by hand.
- The guide says that two different own texts, one without `claim` and one recorded after the move,
  cancel each other in the old order. The guide and contract section 9 say when `location` is set.
- The changelog says that decisions newer than the copy must be made again in v0.5.0.

Left as it was: if the note makes no claims in any reading, for example `dare, dō, dedī` behind a tag
filter, the reason still comes from the first reading and names the filter. An entry without `claim`
on a relabelled noun gets the advice about moved rows while nominal cards are off.

The independent `conventional-review` of this diff, at the low tier, found nothing blocking. It found
that relabelled nouns had lost their reason, which is fixed and which it checked again.

Checks on the final code of the follow-up, Python 3.14: Ruff and mypy pass; 838 cases passed in 19
files that the change can affect, among them the claim goldens, `interaction_test.py`,
`corpus_output_test.py` and `cli_test.py`, and one changelog case of `release_candidate_test.py`;
with terminal colours on, the 19 cases of `moved_rows_test.py` passed. One case was added there. It
fails on 571c51a. The full suite is left to CI.
