---
id: T-284-separate-prompt-meaning-from-answer-disclosure
title: Separate prompt meaning from answer disclosure
status: todo
priority: high
spec_ref: specs/v0.5.1.md#independent-meaning-presentation
dependencies:
    - T-207-approve-deck-workflow-contract-and-calibration
updated_at: "2026-12-22T23:45:00Z"
---

# T-284-separate-prompt-meaning-from-answer-disclosure Separate prompt meaning from answer disclosure

## Description

Deliver FR-9's first slice: hide the source meaning from completion and recognition
fronts. This changes generated prompts and the saved profile setting only, with no
template change. T-294 adds the back disclosure. It is the first consumer of the T-207
contracts and the first new profile setting, so it also proves the rule that unrelated
settings keep decisions valid.

## Acceptance

- Persist front-meaning visibility under the approved profile contract, with an
  explicit command override. Unchanged profiles keep their exact output, except for the
  three output changes that the amended spec permits under "Verb Parsing And Skip Reports".
- Choose the setting the way T-206's approved contract defines, through public `setup`.
  Reconfiguring keeps the saved value unless changed.
- Completion and recognition fronts omit hidden Meaning entirely, including hidden
  markup and accessibility labels. The back still shows it as today, and stored
  Meaning stays intact. Cover empty Meaning, saved reopen and override precedence.
- Preview and CSV agree. Preserve warnings, evidence, note/card identities and verb
  ordinals.
- Enabling the setting keeps recorded claim decisions, card eligibility and an existing
  checkpoint valid. Existing content or rendered-card approvals are revalidated against
  their actual bindings, not reused because identities match.

## Verification Notes

Use public preview/generate with contrasting profiles and unchanged-profile goldens;
inspect rendered fronts in German/English and light/dark. Required reading: FR-9, the
approved presentation contract, profile.py, cards.py and claim_review.py. T-216 owns
native update and history preservation. Context fit is unverified.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes
