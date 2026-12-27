---
id: T-307-keep-deck-decisions-when-rows-move
title: Keep deck decisions when rows move
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#individual-review-round-trip
dependencies:
    - T-211-propose-cited-morphology-and-reuse-reviewed
updated_at: "2026-12-27T16:39:29Z"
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
