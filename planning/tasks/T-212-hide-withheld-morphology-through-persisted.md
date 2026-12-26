---
id: T-212-hide-withheld-morphology-through-persisted
title: Hide withheld morphology through persisted presentation settings
status: completed
priority: high
spec_ref: specs/v0.5.1.md#withheld-analysis-presentation
dependencies:
    - T-210-round-trip-individually-attested-claim-review
    - T-198-present-acceptance-evidence-and-morphology-without
updated_at: "2026-12-26T11:15:29Z"
---

# T-212-hide-withheld-morphology-through-persisted Hide withheld morphology through persisted presentation settings

## Description

Deliver FR-2 presentation-only hide/neutral modes through approved profile and
managed CSS/layout contracts. Preserve the old default.

## Acceptance

- Cover the answer panel, the Principal Parts field and serialized analysis data. A
  completion front keeps its neutral review marker for a withheld role.
- Persist presentation mode. Hide mode contains no withheld placeholders there; neutral
  mode shows at most one line. Accepted analysis remains visible in mixed cards.
- Choose the mode the way T-206's approved contract defines, through public `setup`.
  Reconfiguring keeps the saved mode unless changed.
- Hiding never accepts claims, changes decisions or unlocks cards. Preserve identity
  and retained fields; installed-template changes require explicit migration.
- Render default/hidden/neutral/mixed states in German/English light/dark without
  front leakage; managed plans bind the effective setting, no user CSS edits needed.

## Verification Notes

Inspect rendered screenshots and DOM for all affected states; exercise/record any
disclosure keyboard/pointer behavior. Check regeneration and supported managed-plan
identity/decision invariance. T-216 owns native evidence. Run mandatory ruff → mypy
→ pytest chain and follow full spec compatibility/evidence/permission boundaries.

## Implementation Notes

### What it does

- The saved profile key `presentation.withheld_analysis` is `placeholders` (default, not written to
  the profile), `neutral` or `hide`. It applies to verbs, nouns and adjectives.
- `neutral` and `hide` remove texts that only say that analysis is withheld, and the rows of blocked
  roles, from the answer panel. Blocked roles also leave the `Principal Parts` and `Dictionary Form`
  fields. `neutral` adds one line if it removed something. Accepted analysis of other forms and rows for absent
  forms stay.
- The hidden review data keeps `status` and `claims` in every mode. Only `reason` becomes empty,
  except for absent roles.
- Fronts are the same in all modes and keep the neutral review marker.
- `setup --withheld-analysis` sets the mode, and the interactive setup asks for it. `--reconfigure`
  keeps the saved mode.
- The setup warning about a rejection that no longer counts names the entry digest, as
  `claims archive-stale` does. The unreleased JSON key `position` is now `entry_sha256` (left by T-210).

### What changes in an existing export

Answers of eligible cards, the forms field and the hidden `Profile` digest change, and so does the
`export_fingerprint` of the checkpoint, which hashes the CSV. Note and card identities, eligibility,
decisions, claim fingerprints, templates and CSS do not. A managed plan binds the mode: an approval
for one mode is refused for another. The mapping digest of the pipeline changes for a mode other
than the default, so its human and automatic decisions no longer count (D3). Delegated decisions
do not depend on it, according to a reading of the code during the review.

### Decisions where the contract is silent

- `preview` and `generate` have no option for one run. They print the mode only if it is not the
  default, because a new line in every run would break frozen v0.4.0 goldens.
- `_unblocked_dictionary_form` in `generation.py` repeats the format of the dictionary form,
  because `nominal_forms.py` was not to be changed.
- The lemma line shows a blocked first form without a marker in every mode, as before. The README
  says so.
- A form that is both omitted and unresolved, such as `-<br>poet.`, counts as blocked.

### Module ownership

Section 15 lists no owner for `parsing_setup.py` and does not name T-212 for
`commands/principal_parts.py`. No other task was active. The first holds the
warning left by T-210, the second prints the mode. The contract, its examples, `delegated_rules.py` and
`nominal_forms.py` are unchanged.

### Tests

The maintainer replaced the full local pytest run with the tests this change can affect. The full
suite is left to CI on the pushed commit and has not passed locally.

- All results are for the final code of the pushed commit. `ruff check` and `mypy` (308 files) passed.
- 118 affected test files passed (4006 tests, 22 skipped): all unit and end-to-end tests with the golden
  replays, the changed files, the scans of the source tree, and tests of the edited modules and their
  direct users.
- A run of seven slow pipeline files was stopped after 85 tests without a failure. `cltk_evidence`,
  `form_additions` and `form_evidence` had finished and `meaning_evidence` had not. `phrase_evidence`,
  `research_classification` and `bounded_reference_wheel` did not run. They depend on this change only
  through the digest of the profile, which `grammar_pipeline_test.py` and
  `pipeline_human_review_test.py` cover.
- The nine changed or added test files passed with terminal colours on, as in GitHub Actions
  (436 tests).
- `withheld_analysis_test.py` is new: 9 tests, about 7.5 seconds. It checks the three
  `withheld_analysis` cases of `presentation-cases.json` through real exports. No test was removed.
- Twelve deliberate faults in the new code each made a test fail.
- Default output of a mixed verb and nominal deck, German and English, has the same bytes as before
  the change: CSVs, checkpoints, claims, profile and `claims inspect`.
- `claims inspect --check` passed for the CSV and a synthetic package in all modes.
- `comment-hygiene` did not run, because `uncomment` is not installed.

### Rendered states

All three modes, with nothing accepted and with accepted and withheld analysis together, were
rendered in Chromium for two verbs and two nouns, in German and English, light and dark. All captures were
inspected. No front showed an answer. The meaning disclosure opened by click and by Enter, and closed by Space.

### Review

Risk tier high: a coordinator, four specialists and two independent challenges. One blocking
finding, fixed: `preview` printed the default mode and broke the goldens. Also fixed: wrong guide
text on what `archive-stale` lists, a missing digest in the reconfigure warning, inexact README and
guide sentences, no test that ties the mode to plan approval, and a wrong digest that no test
noticed. The coordinator alone checked the last edits to texts and tests. No finding is open.

### Left open

- T-216: evidence in native Anki.
- 2026-12-26T11:15:28Z: verification pass
