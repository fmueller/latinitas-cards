---
id: T-299-let-form-parsing-rejections-win
title: Let form-parsing rejections win
status: todo
priority: high
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-285-record-explicitly-delegated-agent-card-review
updated_at: "2026-12-24T13:23:04Z"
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
