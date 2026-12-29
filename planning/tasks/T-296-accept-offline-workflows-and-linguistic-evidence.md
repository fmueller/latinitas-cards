---
id: T-296-accept-offline-workflows-and-linguistic-evidence
title: Accept offline workflows and linguistic evidence
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-215-persist-setup-terminology-and-warn-on-misleading
    - T-292-report-exhaustive-note-level-skips
    - T-293-accept-claims-through-reviewed-calibration
    - T-295-bridge-authored-cards-into-delegated-review
    - T-287-enable-disabled-card-slots
    - T-301-build-the-usual-forms-of-meus-filia-and-dea
    - T-304-fix-setup-line-breaks-and-phrases-overwrite
    - T-306-read-newer-anki-packages-and-refuse-damaged
    - T-307-keep-deck-decisions-when-rows-move
    - T-308-protect-state-files-from-every-output
updated_at: "2026-12-29T07:25:47Z"
---

# T-296-accept-offline-workflows-and-linguistic-evidence Accept offline workflows and linguistic evidence

## Description

Independently accept FR-1 through FR-11 offline, from source to CSV, on one exact
candidate, including the linguistic judgments. T-216 owns native Anki acceptance.

## Acceptance

- Trace every offline acceptance clause to an executed scenario, expected result,
  source/config/candidate revision and evidence. Unavailable evidence is recorded as
  not evaluable, never as a pass.
- Run one mixed journey: source → setup → review → preview → generate → rename and
  re-export. Exactly 10 accepts and 2 rejects leave other rows open; PPP, supine,
  missing and future-participle controls hold. Valid reviews survive the rename while
  changed evidence invalidates only affected decisions.
- Require cards for all eight FR-4 cases from the spec's reconstructed rows, with
  recorded review and no source edits. Check exclusions, deponent and semi-deponent
  labels, displayed pipes and unchanged source checksums. A skip reason does not pass.
- Compare JSON, table and CSV skip reports. If the private snapshot is available, check
  its v0.4.0 counts (115 productive, 100 skipped; 65/24/2/6/2/1) with the released
  v0.4.0 package and account for all 215 notes on this candidate. Otherwise record the
  count check as not evaluable.
- Upgrade a v0.5.0 profile with recorded decisions and a checkpoint, enable each new
  setting and confirm that unrelated claim decisions, eligibility and the checkpoint
  survive. Confirm that unused new settings leave pipeline bindings unchanged.
- Verify T-293's result, whether calibration is enabled or recorded as disabled.
- Exercise FR-10 for pipeline and authored cards: a batch with an unresolved objection,
  blind review, correction and recheck, extension, expiry, revocation and curated refusal.
  Two-versus-one agreement cannot resolve an objection.
- Check terminology persistence, the suffix warning and all four Meaning combinations,
  including nominal cards if the contract covers them.

## Verification Notes

Use someone other than the implementing worker, and independently judged linguistic
fixtures. Report defects to the owning task and rerun affected scenarios after fixes.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

Accepted offline on candidate `a1456d35786eae81ca075642ea4c8ad410d9c860` on 2026-12-29. An agent that implemented
none of these features ran the checks. It changed no program code and committed no scripts, tests or fixtures.

### History

The first run, on `7653eeeab5d92d1e6c40b03724d39bbe7da65152`, found one defect that broke FR-5: without a source
stream, the error about a missing or unusable verb checkpoint named no file. T-213 fixed it. The spec makes earlier
evidence invalid after a change to package code, so the whole set ran again on the new candidate. The seven checks
that had failed now pass. No other verdict changed.

An independent check then found acceptance clauses that this note called passed without a recorded scenario on the new
candidate. Each sentence of FR-1 to FR-11 was compared with the records, and 146 checks were added. They found no
defect. The code has not changed since `a1456d3`.

### How it was checked

- Real commands of the checked-out candidate, v0.4.0 and v0.5.0 from PyPI, and synthetic decks as CSV and as `.apkg`
  and `.colpkg` in both formats, exported with `anki` 26.9.3. Expected results come from the spec and the contract.
- 598 checks; the last run of each passes. Some failed at first because of mistakes in the check scripts. In the first
  452, six did: five looked for a message on stderr that is printed on stdout, and one used wrong arguments. Their
  expected values stayed the same. Of those added later, 24 did. Eighteen were script mistakes. Two had a wrong
  expected value: a card that was already exported is not written again, and an approval for another collection is
  refused as stale, not with the text of `managed plan`. Four assumed that newer packages cannot be read without
  `anki`; one check that they are read replaces them.
- One early check of preview against CSV was replaced, because it looked for card fronts, which `preview` does not
  print. The new one compares every field that `preview` prints, and the number of cards per note.
- FR-11, managed updates and pipeline inputs use the synthetic captures and fixtures of `tests/`.
- Cards were rendered in Chromium with the reviewer stylesheets of Anki 26.9.3, not in Anki.
- `uv run ruff check` and `uv run mypy` passed. Evidence for pytest is the green build of the candidate,
  <https://github.com/fmueller/latinitas-cards/actions/runs/52459755163>, as the maintainer's loop asked; the suite
  was not run again here.

### Clauses

| Clause | Scenario | Result |
| --- | --- | --- |
| Mixed journey | One run over 44 notes: setup, 10 accepts and 2 rejects, preview, generate, renamed and changed export. 30 productive and 14 skipped notes; PPP, supine, missing and future-participle controls hold; only the changed `dīcere` loses its decision; sources unchanged | Pass |
| FR-1, T-305 | 54 noun and 35 adjective entries; labels and genders in three languages; missing or conflicting word class; separate nominal checkpoint; nominal and verb coverage counted apart | Pass offline |
| FR-2 suggestions | 11 verbs, two with a suggestion and nine without; table cut, removed and edited; a suggestion is not an acceptance | Pass |
| FR-2 calibration, T-293 | The records of T-291 and T-293 say "not evaluable" and disabled | Disabled state confirmed; calibrated cards not evaluable |
| FR-2 withheld analysis | Placeholders, neutral and hidden, rendered on verb and nominal cards with accepted and withheld roles; German and English, light and dark; managed update to both new modes | Pass in Chromium, managed update with synthetic captures |
| FR-3 | Sheet format, nine refusal codes, no partial import, repeated import, archive, fixed text for an empty reason | Pass |
| FR-4 cases | All eight rows make cards from CSV and four package formats; pipes shown; sources unchanged | Pass |
| FR-4 controls | 27 accepted entries, also both inline forms, with forms, separated text and cards; 37 refused entries with code and fragment; exclusions; deponent and semi-deponent labels in three languages | Pass |
| FR-4 reports | JSON and CSV rows equal; the table shows every lemma; totals agree with the rows; the short preview says what it leaves out | Pass |
| FR-4 private counts | 115/100 and 65/24/2/6/2/1, and the 215 notes | Not evaluable: the snapshot is not available |
| FR-5 | Rename, foreign collection, conflicts, lost and damaged state, moved profile, kills during a write | Pass |
| FR-5 errors | Every error about a missing, damaged or foreign checkpoint names the file. The printed steps were followed literally for restored, copied and renamed CSV files and packages: same IDs, and recorded rejections still count | Pass |
| FR-6 | Markdown, JSON and docs agree; six CSS cases; `preview` and `inspect` of a CSV report the comparison as unavailable, with the reason and the next step | Pass offline |
| FR-7, FR-8 | Saved terminology equals the override; suffix warning before writing | Pass |
| FR-9 presentation | Four Meaning combinations on verb and nominal cards; preview equals CSV. Rendered in German and English, light and dark: fronts with Meaning shown and hidden, backs inline and as disclosure. A hidden Meaning is neither in the markup nor in the accessibility tree. Enter and Space toggle the disclosure and do not reach the page; `3` does | Pass in Chromium |
| FR-9 updates | Hiding Meaning through `managed` with synthetic captures: seven incompatible destinations refused at planning and at emission, six stale approvals refused before writing, each with the next step; switch to the disclosure backs and back | Pass offline; the update in Anki belongs to T-216 |
| FR-10 pipeline | Objection, blind review, two against one, extension, expiry, revocation, reauthorization; another source inventory; missing and damaged mandate; unknown origin; changed criteria; human refusal | Pass |
| FR-10 authored | Correction and recheck, revocation | Pass |
| FR-10 curated refusal | An authored batch with a synthetic `curated/1` item: refused with `human_approval_required`, although the mandate names it; the ordinary card of the batch is accepted. The same item in a pipeline batch is withheld as `projection_changed`, because a pipeline run has no such card | Pass |
| Contract D3 | Each of seven deck settings turned on: human and automatic decisions on the profile's pipeline cards end, delegated ones stay; turned off, they count again. A changed note mapping ends delegated ones too. Automatic decisions used a synthetic policy | Pass |
| FR-11 | Two PPP cards added; 17 wrong results not confirmed; 11 unsafe additions and 7 stale inputs refused | Pass offline |
| Upgrade | Five v0.5.0 decisions and the checkpoint survive each new setting and all together; pipeline bindings unchanged | Pass |
| T-299 to T-304, T-306, T-307 | Each case compared with v0.5.0 | Pass |
| T-308 | 128 pairs of a command and a state file refused, files unchanged; the same commands write a fresh file | Pass |

All seven named output changes occur as described. No eighth one was found, but change 1 has an effect that the spec
does not mention. If v0.5.0 accepted a lone `-` and the other context forms are rejected, the completion card of the
remaining form disappears too, because it has no context form left. For `esse, sum, fuī, -` with `esse` and `fuī`
rejected, v0.5.0 exports the completion card of `sum` and the candidate does not; the recognition card stays. The
maintainer has been asked whether change 1 should say so.

In 1,860 random decks the exit codes equal those of v0.5.0, and every differing note falls under change 1 or 6.
Authored, split, form-parsing, phrase and pipeline samples were equal too.

The text `preview` names no file for a missing verb checkpoint of a CSV. This does not break FR-5: it is a notice of
a read-only command that exits 0, the v0.4.0 goldens fix it, and `generate` and the report forms name the file.

### Latin

An agent judged the Latin from references. This is not a review by a human expert.

| Group | Source | Judgment |
| --- | --- | --- |
| Principal parts of the verbs | Lewis and Short, entry of each verb | Correct |
| `loquī`; `audēre`, `gaudēre` | Lewis and Short; Bennett §114 | Labels correct |
| Nouns and genders; common gender | Lewis and Short; Bennett §15 | Correct |
| Adjectives | Lewis and Short | Correct |
| `fīliābus`, `deābus`; `mī` | Bennett §21.2.e; §86.2 | Correct as the usual forms |
| Splits and explanations of regular verbs | Bennett §97, §118, §119 | Correct |
| The 1,185 rows of the bundled verb table | Lewis and Short | Each has `āvi, ātum` and a transitive use |

Doubtful, but not blocking:

- Lewis and Short does not mark the length of the stem vowel in `iussī`, `lēctum` and `absūmpsī`.
- `coepī` and `coeptum` under `in|cipere` follow the source, but belong to another verb than `incēpī` and `inceptum`.
- `ventum` is a passive participle only in impersonal use.
- `fīliīs` and `deīs` are possible too; Lewis and Short has `diis` for `dea`. `meus` occurs as a vocative in Vergil.
- `tue` as the vocative of `tuus` is built as in v0.5.0. No source was found that confirms it.

### Not evaluable here

- The private v0.4.0 counts and cards accepted through calibration, as in the table.
- Automatic acceptance on the final code. T-298 decides it.
- Native import, note and card IDs, scheduling and display in Anki. T-216 owns them, also the update of Meaning and
  layout for FR-9 and the added cards for FR-11.
- 2026-12-29T07:25:47Z: verification pass
