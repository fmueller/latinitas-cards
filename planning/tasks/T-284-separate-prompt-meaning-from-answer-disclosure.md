---
id: T-284-separate-prompt-meaning-from-answer-disclosure
title: Separate prompt meaning from answer disclosure
status: completed
priority: high
spec_ref: specs/v0.5.1.md#independent-meaning-presentation
dependencies:
    - T-207-approve-deck-workflow-contract-and-calibration
updated_at: "2026-12-24T14:54:27Z"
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

Implemented as `docs/v0.5.1-contract-proposal.md` prescribes. The contract, its examples
and the spec are unchanged. No statement in the contract had to be bent or dropped.

### Choices the contract left open

- The hidden review data in `Principal Parts` leaves out `presentation`. With it, turning
  on `hide` would have changed that field in every note with a decision.
- A new entry takes the place of the first entry it replaces. T-206 noted that "the later
  entry" is then not always the newest one. This cannot matter here, because recording
  replaces every entry that matches the claim and the approved D24 uses file
  order only to choose the details among entries with the same outcome.
- `adapt_deck` refuses a decision file in which an entry names a projected claim by its
  `base_fingerprint` but does not match it. A stale rejection, or one whose
  `base_fingerprint` is damaged, can still stand beside an acceptance unnoticed, as in
  v0.5.0. No command calls this function.
- A projection stored by v0.5.0 is refused if its archived decision file holds a second
  acceptance that now matches again. Neither version's `claims record` was seen to leave
  such a file.
- `preview` names where the meaning setting comes from: default, profile or option.
- During `setup --reconfigure`, a collision between an option, a proposal and a kept
  setting stops setup, which names both settings, the column and the options that change
  them. This includes an option that takes the saved meaning column; section 13 requires
  it, and the first version cleared the meaning instead. If an interactive answer takes
  that column, setup says so and asks for another meaning column or none. Another collision
  in the answers gives the general validation error. If the saved meaning column no longer
  exists and the newly proposed one is already in use, the meaning is left out.

### Modules edited outside section 15

Section 15 does not list T-284 for `review_adapters.py` and `preview_export.py`. Both had
to pass the counts of rematched decisions and stale rejections on. The same reason applies
to `review_inspection.py`, `phrase_review.py` and the claim, phrase and form-parsing
commands. `profile_setup.py` holds the proposal that `setup_flow.py` shows.

### Left to later owners

- T-208: baseline readings for the three new parsing keys, `verb-class/v1`, D22, and the
  vectors in `decision-survival.json` that need them. `claim_review.py` already contains
  the per-role extraction (step 3 of section 4) for `pipe_alternatives` and
  `trailing_poet_hint`; a test pins one digest computed from the contract text.
- T-292: the `rematched_decisions` list in `preview --json`. The resolution already names
  the decisions.
- T-210: `archive-stale` and version 3 of the decision file. Until then stale entries
  still block recording, and the only remedy is to edit the file. The printed text says
  to restore the setting first and to keep a copy.
- T-294: `meaning_back`. A profile that contains it is refused until then.

### Evidence

- Rendered fronts of completion and recognition were inspected in German and English,
  light and dark, with the meaning shown and hidden. The accessibility snapshot of the
  English fronts contains no meaning when it is hidden, and no front has `aria-*`,
  `title`, `alt` or `hidden` markup.
- An approval of a managed update made with `show` is refused after the setting, the
  rendered fields or both change to `hide`. A renewed approval is accepted.
- With a v0.5.0 checkpoint, a rejection that counts again withholds the exported note,
  also with `--approve-fresh-import`. A plain accept is a `conflict`. Accepting the same
  value with new evidence releases it.
- Ten goldens of printed text changed: the new option in the help of `preview` and
  `generate`, and the line that names the meaning setting. No golden of an exported or
  stored file changed.
- One stale entry makes `preview` two to three times slower, because section 4 requires
  every formula to be tried.

### Review

Risk tier high: a coordinator, six specialists and separate challenges of the disputed
findings and of the whole outcome. The findings that this change caused were fixed,
except for two that were accepted: the cost of a stale entry and the refused old
projection described above.

### Follow-ups for the maintainer

These exist in v0.5.0 too, unless stated otherwise, and were not changed:

- A plain accept overrides a rejection embedded in a form-parsing input. Two rejections in
  the decision file cancel each other and let an embedded acceptance count. Once the file
  has an entry for a claim, a stale rejection embedded for it is no longer counted.
  Section 4 keeps today's rules for these claims, so a change needs a decision.
- A parsing input that lists the same proposal twice, once accepted and once rejected,
  counts as accepted without a message.
- `phrases plan` reports no stale entries.
- Decision files are found by source name. A renamed source loses its rejections without
  a message until source streams (T-213) exist.
- Moving CSV rows makes rejections stale, because the evidence contains the row number.
  This is reported.
- `setup` prints control characters from column names in its prompts. Because it now
  offers saved values, it prints those of a saved profile too.
- `setup` saves `--source-identity-strategy manifest` for a package, although `preview`
  cannot use it. A valid profile cannot be reconfigured if a new proposal for its source
  would be invalid.
- Larger caches for the readings of a note would save about 0.9 s of a 6 s preview of 500
  notes with a stale entry. This cost is new.
- Commands for corpus annotations (`--annotations`) do not count stale rejections
  separately. Section 4 does not name them.

### Checks

Ruff, mypy and the whole pytest suite passed on the final code on Python 3.14: 4530
passed, 29 skipped, 1 h 30 min. Python 3.13 runs in CI. 53 tests were added and none
removed. The `uncomment` tool for the comment check is not installed, so that check was
skipped. Nothing was imported into Anki.

A follow-up commit makes `setup --reconfigure` stop when an option takes the saved
meaning column, and lets one test in `meaning_front_test.py` pass when the output is
coloured, as on GitHub Actions. An independent review of the reconfigure fix found
nothing blocking. The same full chain passed again on that code, with the same counts.
- 2026-12-24T12:37:09Z: verification pass
- 2026-12-24T12:37:09Z: Implemented the T-284 parts of the approved contract. Parsing baselines, the rematched list and archive-stale stay with T-208, T-292 and T-210.
- 2026-12-24T14:54:27Z: verification pass
