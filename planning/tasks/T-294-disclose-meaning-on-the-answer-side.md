---
id: T-294-disclose-meaning-on-the-answer-side
title: Disclose meaning on the answer side
status: completed
priority: high
spec_ref: specs/v0.5.1.md#independent-meaning-presentation
dependencies:
    - T-284-separate-prompt-meaning-from-answer-disclosure
updated_at: "2026-12-24T19:51:17Z"
---

# T-294-disclose-meaning-on-the-answer-side Disclose meaning on the answer side

## Description

Deliver FR-9's second slice: show the meaning on the answer side behind an accessible
disclosure. This changes reference templates, so it needs the approved layout migration.
Own reference_templates.py until T-214 publishes the result.

## Acceptance

- Persist the back-disclosure choice separately from front visibility. Cover all four
  combinations, saved reopen, overrides and unchanged defaults. Empty Meaning creates
  no empty control.
- German/English, light/dark: Enter and Space toggle a focused disclosure without
  grading, and ordinary review keys still work. The front leaks no meaning.
- Preserve note/card identities, verb ordinals, warnings and evidence. Publish explicit
  layout and manual update instructions; never install or replace templates.
- Choose the back disclosure through public `setup`, as T-206's approved contract
  defines. Register the changed layout as a managed layout: capture and planning
  recognize it and handle the previous layout as the contract states.
- Reject incompatible or stale update inputs with actionable diagnostics, and describe
  rollback from a closed-collection backup.

## Verification Notes

Inspect browser renders and record the keyboard interaction. T-216 owns the actual
native update and history preservation. Context fit is unverified.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

Implemented as `docs/v0.5.1-contract-proposal.md` prescribes. The contract, its examples
and the spec are unchanged.

### Choices the contract left open

- English language tags select `disclosure-en-1`, every other tag `disclosure-de-1`. This
  follows `card_language`, which also picks German labels for other languages.
- `managed capture` prints `Card backs: NAME` on stderr, so its JSON on stdout is unchanged.
- A plan contains `card_backs` only when the captured backs differ from the wanted set.
  `managed plan` also says so on stderr. Custom backs always count as a difference.
- The errors for stale evidence say which backs the snapshot and the journal, binding or
  plan have. They give a next step for either being the older one. No new
  refusal condition was added; for one effect on plans from unreleased builds, see Review.
- `setup` asks for the back setting, and `preview` names the manual step, only if a meaning
  field is mapped.

### Modules edited outside section 15

- `managed_plans.py`, `commands/managed.py` and `destination_state.py`: they hold the plan
  report, the printed names and the errors that section 15 asks for.
- `acceptance_presentation.py`: it shares the summary attributes of the approved
  disclosure, which moved to `reference_templates.py`. The curated digests are unchanged.

### Evidence

- All three published sets match the digests in `reference-setup.json`.
- Rendered backs were inspected in German and English, light and dark, closed and open. In
  a simulated reviewer, Enter and Space toggled the focused control without a grade.
  With focus elsewhere, Space and `3` graded. This is not evidence for Anki itself.
- Ten goldens of printed text changed: the new option in the help of `preview` and
  `generate`, and the line that names the back setting. No golden of an exported or stored
  file changed.
- The back setting changes no exported field except the hidden `Profile` digest.
- No mutation run was made. A reviewer tried 25 wrong implementations by hand; the tests
  caught 20, and assertions were added for the gaps this showed.

### Tests

The maintainer replaced the full local pytest run with the tests this change can affect.
The full suite is left to CI on the pushed commit and has not passed locally.

- All results below are for the code of commit `28491ce`: `ruff check` and `mypy` passed.
- The 11 changed test files passed with terminal colours on, as in GitHub Actions
  (307 tests).
- 70 affected test files passed: the changed ones, tests of the edited modules and their
  users, all E2E tests that use them, the goldens and the doc-sync tests. 51 of them ran
  in a full run that was stopped without a failure after 3154 passed tests; the other 19
  ran separately (349 tests).
- `semantic_comparison_test.py` is slow and only indirectly related. It was stopped before
  it finished and is left to CI.
- An earlier full run failed in `interaction_test.py`: the new prompt helper in
  `setup_flow.py` lacked the interactive guard. The guard was added and the test passes.

A later fix of the error about different backs changed `destination_state.py`,
`managed_plans.py` and two test files. On its final code `ruff check` and `mypy` passed, as
did 234 tests of the edited modules and their users; the two test files also passed with
colours on. A short independent review found one wrong next step, which was corrected.

### Review

Risk tier high: a coordinator, six specialists and two independent verifiers. No finding
was blocking, and all that this change caused were fixed, with one accepted effect: a plan
for backs other than `inline-1` that was made by an unreleased build since T-286 and not yet
emitted is refused with "replan". Plans from v0.5.0 are not affected.

### Left to later owners

- T-209: `nominal-v1` backs. `_disclosure_back` and `REFERENCE_BACK_VARIANTS` cover layout
  `3` only. Nominal backs need the same control with `Dictionary Form`, their own names, and
  an extension of `captured_backs`, which returns no name for other layouts.
- T-214: `reference-setup` can print `REFERENCE_BACK_VARIANTS`, choose a set with
  `reference_back_variant` and repeat the step from `manual_back_step`.
- T-216, in real Anki: replace the backs and compare cards, history and scheduling. Check
  whether Anki's template editor changes whitespace, which would make capture say `custom`.
  Check Enter, Space and the number keys while the control has focus, after Tab and after a
  click. Try the switch, the restore with a one-way sync, and the control on mobile.
- 2026-12-24T19:21:02Z: verification pass
- 2026-12-24T19:51:17Z: verification pass
