---
id: T-209-generate-reviewed-nominal-completion-and
title: Generate reviewed nominal completion and recognition cards
status: completed
priority: high
spec_ref: specs/v0.5.1.md#nominal-lexical-forms
dependencies:
    - T-208-parse-confirmed-verb-variants-and-report
    - T-292-report-exhaustive-note-level-skips
    - T-302-refuse-dashes-beside-forms-and-cut-markup
    - T-303-keep-notes-whose-visible-text-a-cut-leaves
updated_at: "2026-12-26T01:03:19Z"
---

# T-209-generate-reviewed-nominal-completion-and Generate reviewed nominal completion and recognition cards

## Description

Deliver FR-1 mixed nominal/verb setup, lexical roles and recipes through approved
role/layout contracts. Own profile routing and card/template consumers after parsing.

## Acceptance

- Setup confirms noun/adjective routing from configured tags or a confirmed field
  in the same note type. Missing/conflicting evidence withholds; no shape-only class.
- Support noun nominative/genitive/gender m/f/n/c, number-correct plural-only roles
  and irregular genitive-plural annotations. Cover īnsula, pars and castra without
  singular mislabeling.
- Support aliēnus/ācer, fortis and fēlīx adjective terminations without invented
  forms, in completion and recognition with German role/gender labels.
- Preview separates nominal/verb eligible, withheld and skipped counts. Preserve
  verb output, identities and ordinals; new layouts use explicit setup/migration.
- A verb-only profile keeps its registry digest, columns, golden bytes and existing
  checkpoint without fresh-import approval, as T-206's approved layout defines.
  Recorded verb decisions stay valid, and enabling nominal cards on an existing verb
  profile keeps its checkpoint.
- Register the nominal layout as a managed layout. A nominal export passes managed
  capture and planning on synthetic data, and existing layouts are still recognized.
- Apply the Meaning settings to nominal cards as the approved contract states.
- In the skip report, a nominal note that is refused as a whole lists every reason to refuse
  it, but no codes about single roles, as the spec says for verbs.

## Verification Notes

Exercise mixed-profile/untagged/conflicting fixtures via setup/preview/generate.
Render both recipes in German/English light/dark and inspect captures. T-216 owns
native ordinal/scheduling evidence. Run mandatory ruff → mypy → pytest chain;
follow full spec compatibility, evidence and permission requirements.

## Implementation Notes

### What it does

- A profile with `nominal` routes every note by its class evidence before anything else is
  read. Nouns and adjectives get a CSV, a checkpoint and a note type of their own; verbs keep
  theirs. Layout `nominal-v1` has 71 fields and 19 slots and matches the approved digest.
- Cards (completion + recognition): īnsula 3+2, pars 4+3, castra 3+2, aliēnus 3+3, ācer 3+3,
  fortis 2+2, fēlīx 2+2. They need no review. A rejected role is not asked.
- All files that a run may write are committed together. A missing or damaged nominal
  checkpoint withholds only the nominal CSV.
- `setup` turns the cards on, changes them and removes them. See `docs/nominal-cards.md`.

### Decisions

- The class evidence stored in a label claim is only `noun` or `adjective`. The matched tag or
  field would make rejections stale when that setting changes. A test pins the text.
- The gender must stand on the line of the last form, under every parsing setting.
- A rejected first form stays visible as the lemma on recognition fronts, as the contract
  defines the lemma line and as verb cards do. Completion fronts show the marker.
- `Tags` follows `Meaning` in the nominal CSV, and hidden review data is in `Dictionary Form`.
- "Notes" and "Cards" leave out nominal notes while their CSV is withheld.
- Setup refuses tags as class evidence for a CSV source, because CSV files have no tags.
- The two CSV names are compared without case, because both can be one file on macOS.

### Tests

The maintainer replaced the full local pytest run with the tests this change can affect.
The full suite is left to CI on the pushed commit and has not passed locally.

- All results are for the final code of the commit that completes this task. `ruff check` and
  `mypy` (304 files) passed.
- 66 affected test files passed (2014 tests): the changed ones, tests of the edited modules
  and their users, the scans of the source tree, all E2E tests and the golden replays.
- Nine slow files that this change is not expected to affect were left out: adaptive
  preparation and recipes, corpus plan, grammar pipeline, hosted agent and correction, known
  lemmas, providers and CLTK resolution.
- The 11 changed or added test files passed with terminal colours on, as in GitHub Actions
  (396 tests).
- Both recipes were rendered in German and English, light and dark, with the meaning shown,
  hidden and disclosed and with a rejected role, and the captures were inspected.
- `comment-hygiene` did not run, because `uncomment` is not installed.

### Review

Risk tier high: a coordinator, seven specialists and five independent challenges, then a
re-review of the fixes. One finding was blocking: changed class evidence dropped recorded
rejections. It and all other accepted findings were fixed: a gender after a line break, setup
not listing skipped nouns, tags on a CSV source, hidden verb reviews, the text and note type of
managed updates, totals, a cut-off option name, control characters, the way back to source
tags, output names, documentation, and tests for behaviour that no test covered. The last two
test additions and small simplifications were made after the re-review, which had asked for
the tests.

### Left open

- Maintainer: `paucī, paucīs` is read as an adjective of one termination, so its labels are
  wrong ("alle Genera", "Genitiv Singular"). The contract table accepts it, while its text says
  that plural adjectives are withheld. The code follows the table.
- Maintainer: a noun corrected to an adjective after export stays withheld while the checkpoint
  is valid. The guide says so.
- T-210: a decision on a verb that loses its class becomes stale and blocks new decisions.
- Later: the preview counts verbs outside `include_source_tag` as skipped; the skip report
  calls them out of scope.
- T-212 owns `withheld_analysis`, T-213 `--checkpoint`, `--nominal-checkpoint` and streams,
  T-214 `reference-setup`, and T-216 the evidence in real Anki.
- 2026-12-26T01:03:19Z: verification pass

### Follow-up after two independent checks of the first commit

- A nominal checkpoint that is a directory, is nested too deeply, holds a number with too many
  digits or an ID that cannot be written as UTF-8 stopped the verb CSV too. Now it withholds only
  the nominal CSV and stays unchanged. `--approve-fresh-nominal-import` replaces a damaged file,
  but refuses the whole run for a directory and leaves it in place. The verb checkpoint is read
  by the same code, so such damage there now asks for recovery or approval as well.
- A nominal field with only `<br>`, `&nbsp;` or `<b></b>` is `nominal_form_mismatch`. Only a blank
  raw value is `missing_principal_parts`.
- `no_selected_recipe` is reported if another recipe would give the note a card. `castra` with
  both plural roles rejected loses the code. `nāvis` with its gender rejected and only recognition
  selected gains it. One exception stays: a verb profile whose role names no recipe knows keeps it
  as primary code, because no other code applies. The frozen report examples are unchanged.
- The guide lists all skip codes, what happens to a role that is left alone, and when decisions
  become stale.
- Tests on the final code: `ruff check`, `mypy` (304 files) and 21 files (930 tests) with the
  changed files, the direct users of the edited modules, both golden replays,
  `interaction_test.py` and `corpus_output_test.py`. The two changed test files also passed with
  colours on (148 tests). The full suite is left to CI. No independent review of this follow-up.
- With the maintainer: the checks found more entries that the contract table labels wrongly, such
  as `vīs, vim f.` and `locus, loca m.`. Which forms are accepted did not change.
