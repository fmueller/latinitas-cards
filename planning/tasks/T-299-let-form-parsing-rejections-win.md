---
id: T-299-let-form-parsing-rejections-win
title: Let form-parsing rejections win
status: completed
priority: high
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-285-record-explicitly-delegated-agent-card-review
updated_at: "2026-12-25T05:40:37Z"
---

# T-299-let-form-parsing-rejections-win Let form-parsing rejections win

## Description

Form-parsing can export a card although the learner rejected one of its claims, because
decisions embedded in the input and decisions in `<input>.claims.json` are combined
without giving a rejection priority. Make the rejection win. This is the fourth permitted
output change in the spec section above.

Owns `review_adapters.py`, `claim_sidecar.py` and `form_parsing.py` between T-285 and
T-300. T-208 waits for both tasks because it changes the decision code next.

## Acceptance

Each case starts from a claim that v0.5.0 exports. "Plain" means an acceptance without its
own `value` and `evidence`.

- An embedded rejection plus a plain acceptance in the decision file withholds the card.
  `claims record` refuses such an acceptance as a `conflict` and leaves the file unchanged.
  One already stored by an earlier version no longer counts and is reported.
- Two rejections of one claim in the decision file count as one rejection, also over an
  embedded acceptance. A rejection and an acceptance in that file count as a rejection, in
  either order. Reports name the entry that does not count.
- A stale embedded rejection is reported and included in the count of stale rejections,
  also when the decision file has an entry for that claim. As before, a stale rejection
  does not withhold.
- An input that lists the same claim as accepted and as rejected, in either order,
  withholds the card and says why.
- The learner can release a rejected claim by accepting it with `--value` and `--evidence`,
  also with the same value. This works for embedded rejections without changing the input.
  Correcting the embedded decision in the input works too. Messages name a way out.
- Controls: a single acceptance still exports and a single rejection still withholds, each
  embedded or in the file. Inputs without a rejection export byte-identical CSV files.
- `Claim.fingerprint` and all stored formats stay the same. Deck claims keep D24, and
  phrase claims keep their current rules.

## Verification Notes

Reproduce every case on v0.5.0 first, then run it through `claims list`, `claims record`,
`form-parsing preview` and `form-parsing export`. Show that a phrase claim with two entries
in its decision file still gives no card. Update `docs/contextual-form-parsing.md` and the
changelog, which must say that cards may be withheld after the upgrade and how to release
them. Run the mandatory ruff → mypy → pytest chain.

## Implementation Notes

### Maintainer decision

On 2026-12-24 the maintainer, Felix Müller, answered a question about four confirmed cases
in the [loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a):

> Make rejections win: add a task for all four cases, and one for the spaces-only meaning
> bug

The question said that some cards would be withheld until they are accepted again with
evidence. An agent recorded this decision; it did not make it.

The decision replaces one rule of the contract approved in T-207: section 4 of
`docs/v0.5.1-contract-proposal.md` keeps "today's rules for conflicts and duplicates" for
form-parsing claims. The rest of section 4 still applies, and the contract file stays
unchanged.

### Evidence

The independent check of T-284 reproduced all four cases on v0.5.0 and on 0a7d94e. An
acceptance and a rejection in the decision file also cancel each other there, after which
an embedded acceptance counts. The second case above covers this too.

### What was built

- `claim_sidecar.py` finds every current rejection of a form-parsing claim, embedded or
  stored, and lets it win over each acceptance with the same fingerprint, also one recorded
  for another proposal. Phrase claims keep the old duplicate rule and deck claims keep D24.
- `claims record` refuses a decision that would not count, or that would make an acceptance
  of a still rejected claim count again. The decision file then stays unchanged.
- `review_adapters.py` reports and counts a stale embedded rejection also if the decision
  file has an entry for the claim.
- The contract, its examples, the spec, `claim_review.py` and all stored formats are
  unchanged.

### Choices

- Several acceptances of one claim in the decision file still cancel each other. They
  therefore do not release an embedded rejection, even with their own value and evidence.
- A new decision replaces every stored entry of that proposal, as before. With two merged
  rejections of different values, releasing the shown one also removes the other. The
  report names both beforehand.
- A malformed second entry for a claim now stops the command, as a single malformed entry
  always did. The message names the entry.

### For the maintainer

Three more effects follow from the same rule, and a single stored rejection already had them
on v0.5.0. On 2026-12-25 the maintainer decided that output change 4 in the spec names them:

- A rejected alternative no longer conflicts with an accepted one, so a card that v0.5.0
  withheld for "Conflicting accepted alternatives" can now be exported.
- A rejected optional feature disappears from an answer that is still exported.
- The hidden review data of such cards changes.

### Before and after

Each case ran on v0.5.0 and on the final code through `claims list`, `claims record`,
`form-parsing preview` and `form-parsing export`. "Cards" are exported rows.

| Case | Cards on v0.5.0 | Cards now | Release with value and evidence |
| --- | --- | --- | --- |
| Embedded rejection, stored plain acceptance | 1 | 0 | 1 card |
| Embedded rejection, then a plain acceptance is recorded | recorded, 1 | `conflict`, 0 | 1 card |
| Two stored rejections over an embedded acceptance | 1 | 0 | refused on v0.5.0, now 1 card |
| Stored acceptance and rejection, either order | 1 | 0 | refused on v0.5.0, now 1 card |
| Input lists the claim as accepted and rejected, either order | 1 | 0 | 1 card |
| Stale embedded rejection, stored acceptance | 1, not reported | 1, reported and counted | not needed |
| Single acceptance or rejection, embedded or stored | 1 or 0 | the same | as before |

### Review and checks

The independent review rated the change `high` risk and used four reviewers and two
verifiers. It found three ways in which recording a rejection again, or the order of merged
entries, could bring a rejected claim back, and later a fourth for merged files. All are
fixed with tests. The last edit, which names the shown claim in two hints and corrects one
sentence of the guide, had no further review; its test failed before the edit.
`comment-hygiene` did not run because `uncomment` is not installed.

Checks on the final code, on Python 3.14. The maintainer replaced the full local pytest run
with the tests this change can affect. The full suite did not run locally and is left to CI
on the pushed commit:

- `ruff check`, `ruff format --check` and `mypy` passed.
- 939 tests passed in 35 files: the changed test files, the tests of the edited modules
  and of their direct users, golden replays, and tests that scan the source or the docs.
  The provider import scan in `annotation_routing_test.py` passed too.
- The two changed test files also passed with terminal colours on (83 tests).
- 29 test cases were added and none was removed. The two files take 13 s instead of 4 s.
- 2026-12-25T05:40:37Z: verification pass

### Follow-up: rejections that the input still needs

An independent check of the first commit found that a new rejection could still end an
earlier one. The input lists claim F in two proposals. Rejecting F again with other evidence
replaced the stored rejection of F, and a plain acceptance of F was then recorded and
exported. v0.5.0 does the same.

- A decision that would end the rejection of a claim that another proposal in the input
  still has is now refused, unless it releases that claim with a value and evidence. The
  message says that the claim stays rejected.
- Replacing a rejection still works when no other proposal has the claim. A proposal's own
  original claim does not count as another proposal, and a proposal with another accepted
  claim no longer needs the rejection. Releases therefore cannot get stuck.
- The report on a hidden rejection now says that a release stored for the proposal also
  removes it. The replacement itself is unchanged.
- The guide and the changelog say that a malformed second entry can stop
  `form-parsing export` for the whole input.

With the unreviewed proposal listed before the rejected one:

| Step | v0.5.0 and the first commit | Now |
| --- | --- | --- |
| Reject F | recorded, 0 cards | recorded, 0 cards |
| Accept F without value and evidence | `conflict`, 0 cards | `conflict`, 0 cards |
| Reject F with other evidence | recorded, 0 cards | `conflict`, 0 cards |
| Accept F without value and evidence | recorded, 1 card | `conflict`, 0 cards |

In the other order the second rejection is still recorded, because the first one stays
stored, and the last step is refused.

One independent reviewer rated the follow-up `high` risk and found nothing blocking. There
were no separate verifiers. A misleading hint, two untested behaviours and imprecise wording
were fixed. One finding was kept: a batch that contradicts itself on a hand-merged decision
file gets unhelpful advice, but nothing is written. The last wording change in the guide and
the changelog follows the reviewer's suggestion and had no further review.
`comment-hygiene` did not run because `uncomment` is not installed.

Checks on the final source and tests, on Python 3.14. The full suite did not run locally and
is left to CI on the pushed commit:

- `ruff check`, `ruff format --check` and `mypy` passed.
- 774 tests passed in 28 files, including `interaction_test.py` and the golden replays.
- `form_parsing_test.py` also passed with terminal colours on (45 tests). Four cases were
  added and none was removed.
- After the last wording change in the guide and the changelog, the tests that read the
  docs or the changelog ran again and passed.
