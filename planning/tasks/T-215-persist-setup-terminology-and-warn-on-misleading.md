---
id: T-215-persist-setup-terminology-and-warn-on-misleading
title: Persist setup terminology and warn on misleading profile suffixes
status: completed
priority: low
spec_ref: specs/v0.5.1.md#profile-setup-clarity
dependencies:
    - T-214-expose-reference-setup-and-compare-known-css
updated_at: "2026-12-28T04:25:00Z"
---

# T-215-persist-setup-terminology-and-warn-on-misleading Persist setup terminology and warn on misleading profile suffixes

## Description

Deliver FR-7/FR-8 setup/profile clarity using existing versioned terminology and
JSON serialization, not a new storage format.

## Acceptance

- setup --terminology user|latin persists the setting; reconfigure preserves it
  unless explicit. Preview/generate flags override it, and preview identifies
  profile versus override even when both values match.
- German saved-user generation equals equivalent explicit-user override bytes.
  Check Latin override, unsupported user language and no schema downgrade.
- Saving .toml or another misleading suffix warns before writing that content is
  JSON and recommends .json. Existing JSON-in-.toml loads; .json/default does not warn.
- Update examples/docs to state JSON and use .json paths; never claim TOML support.

## Verification Notes

Exercise public setup/preview/generate persistence/override, suffix and legacy-loading
scenarios. Run mandatory ruff → mypy → pytest chain; follow full spec compatibility,
evidence and permission requirements.

## Implementation Notes
### What it does

- `setup --terminology user|latin` saves `morphology.terminology.language`. Interactive setup asks
  whenever it creates or reconfigures a profile, with the option or else the saved value as default.
- The proposal shows `Grammatical terms on answers: user (de)`, and the list of saved differences
  names `morphology.terminology.language`. Without `--reconfigure`, setup says that the option was not saved.
- `preview`, `generate`, `form-parsing` and `terminology upgrade` print `source: profile` or
  `source: override` in place of `override: ...`. An option counts as the source even if it repeats
  the value of the profile.
- `setup` and `terminology upgrade` warn before they save under a misleading suffix. The rule is
  `suffix_warning` in `profile.py`.

No stored format changed. A profile that nobody changes keeps its bytes. The schema stays 2.

### Recorded decisions when the terminology changes

- Deck, phrase and form-parsing decisions keep counting; their fingerprints do not contain the terminology.
- A `pipeline` run refuses the changed profile. If its files confirm the new one, human and automatic
  acceptances no longer count (D3), nor do agent decisions if the reviewed question or answer changes.
  A refusal or an open objection covers only the exact text, as before.
- The README tells learners so and advises a separate profile. `setup` itself prints nothing about
  decisions, as for `--meaning-front` and `--withheld-analysis`.

### Decisions where the contract is silent

- Names without a suffix, `.JSON` and a final dot do not warn. They suggest no other format.
- Interactive setup warns before the save question, so a learner can refuse the name. A cancelled
  interactive setup has therefore shown the warning. A non-interactive run without `--confirm` has not.
- With `--json`, `warnings` appears only if there is a warning.
- Section 15 does not list T-215 for `profile.py`. The suffix rule is there because both commands
  need it; no other task was active.

### Tests

The maintainer replaced the full local pytest run with the tests this change can affect. The full
suite is left to CI on the pushed commit and has not passed locally.

- `ruff check`, `ruff format --check` and `mypy` (324 files) passed on the pushed code.
- 82 test files passed on the final `src/` (3049 tests): all unit and end-to-end tests with the
  golden replays, the scans of the source tree, and tests of the edited modules and most direct users.
  Later edits changed only three test files and the README.
- The seven changed test files passed again on their final state, also with terminal colours on as in
  GitHub Actions (470 tests). The tests that read the README and `cited_suggestions_test.py` passed
  on the final text (82 tests).
- The other test files did not run here, among them the slow `grammar_pipeline`, `delegated_review`
  and `deck_evidence`. They use the profile only through unchanged code.
- Four test functions are new, with ten cases that take about three seconds together. Existing
  tests got further cases and prompts. No test was removed.
- Eight planted faults that earlier versions of the tests missed now each fail a test.
- Eight goldens of printed text changed, each only by the terminology line. No golden of an
  exported or stored file changed. `delegated_rules.py` is unchanged.

### Review

Risk tier high: a coordinator, five specialists, two challengers and a final outcome check. No code
defect was found. Fixed: README sentences about pipeline decisions, form-parsing profiles and
source streams that were wrong or too broad, gaps in the tests, and a suffix test that repeated
whole commands for six names. `comment-hygiene` did not run, because `uncomment` is not installed.

### Follow-up after acceptance

An independent check of 619d177 found three gaps, fixed in one later commit:

- `setup --reconfigure` through a symbolic link replaced the link. The profile behind it kept its old
  value, and rejections in its source streams stopped counting: a preview went from 0 to 6 cards.
  `DeckProfile.save` now writes the file behind the link and keeps the link, also for relative links,
  chains, linked folders and a missing target file. A link loop is refused, and a failed write changes
  neither file. v0.5.0 replaced links too.
- Interactive setup ended with exit 2 after all questions if the learner answered a language without
  labels and kept `user`. It now says that `latin` is needed and asks again, with `latin` as default.
  The non-interactive refusal stays.
- The README names the `checkpoint_conflict` that an export with a copied profile causes in a source
  stream, and the `streams confirm` options that end it. Both were run, with and without noun cards.

Checks: `ruff check`, `ruff format --check` and `mypy` (324 files) passed on the committed code. All unit
and end-to-end tests with the golden replays, the three scans of the source tree, the tests that read the
README and the tests of setup, profiles, streams and terminology passed on the final `src/` and README
(2901 tests). `profile_setup_test.py` got two more cases after that; it and `profile_test.py` passed on
their final state, also with terminal colours on (89 tests). `grammar_pipeline`, `delegated_review` and
`deck_evidence` did not run. The full suite is left to CI on the pushed commit. One test function is new
and one has more cases. Eleven planted faults each fail a test.

Review: risk tier medium, one coordinator and one fresh verifier, of this diff only. Fixed: the README
command failed for decks with noun cards, a space around the language tag made setup refuse `user`, and
two gaps in the tests. Kept: a link into a missing folder now stops with an error that names a temporary
file, and the suffix warning looks at the name given, not at the name behind a link.

### Left open

- `preview --help` and `generate --help` still say `user (German)`, although English works too. The
  correction changes two help goldens, which this task was not allowed to do.
- The older README text on `--meaning-front` says that saving `hide` invalidates all human decisions
  on pipeline cards. A human refusal still blocks agents while the card text stays the same.
- T-304: line breaks in source cells, and `phrases` commands that can replace state files.
- 2026-12-28T04:25:00Z: verification pass
