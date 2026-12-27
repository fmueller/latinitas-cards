---
id: T-301-build-the-usual-forms-of-meus-filia-and-dea
title: Build the usual forms of meus, filia and dea
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-213-retain-checkpoints-and-valid-reviews-across
updated_at: "2026-12-27T19:17:01Z"
---

# T-301-build-the-usual-forms-of-meus-filia-and-dea Build the usual forms of meus, filia and dea

## Description

`derive_form` in `form_recipes.py` applies the regular endings to every word. For three
words it therefore builds forms that are wrong or unusual:

| Word | Cell | Built today | Usual form | Reference |
| --- | --- | --- | --- | --- |
| `meus` | vocative singular masculine | `mee` | `mī` | Allen and Greenough §145; Bennett §86.2 |
| `fīlia` | dative and ablative plural | `fīliīs` | `fīliābus` | Allen and Greenough §43e; Bennett §21.2e |
| `dea` | dative and ablative plural | `deīs` | `deābus` | the same |

Build the usual forms. This is the fifth permitted output change in the spec section above.
Only pipeline cards with the recipes `noun_declension` and `adjective_declension` derive
forms this way.

The task runs after T-213 because both may change `pipeline_consumers.py`.

## Acceptance

- The three words get the usual forms in the cells of the table, on cards and in their
  evidence. The evidence cites the section that states the exception, not only the regular
  paradigm.
- An answer never contradicts what the same card says about it: stem line, segmentation,
  rule and hidden evidence fit the new form, or the statement is left out.
- Every other cell of these words stays the same, such as `mea`, `meum`, `meī`, `fīliārum`
  and `deae`. So do all other words, including `tuus`, `suus`, `puella`, `equa` and
  `līberta`. The same grammars give *-ābus* for a few more words, but only as rare or
  occasional forms.
- Anchors without macrons, such as `filia, filiae`, are recognized too. Decide how the new
  ending is written there, following what the regular endings do today, and test it.
- A form that the source supplies is used as it is, also `fīliīs`, `deīs` or `meus`.
- Existing decisions on an old form do not accept the new one. State in the changelog what
  happens to a card that was already accepted or exported with the old form, and check it.
- `delegated_rules.py`, the review policies and their reference files stay unchanged. Check
  whether the included references let a reviewer accept the new forms, and report it if not.

## Verification Notes

Compare v0.5.0 and the final code through the public pipeline commands for the three words
and for the controls. Update the rules in `docs/grammar-pipeline.md` and the changelog.

## Implementation Notes

- The forms were found while the loop checked earlier tasks; v0.5.0 builds the same ones.
- On 2026-12-25 the maintainer, Felix Müller, chose to build the usual forms instead of
  refusing these words unless the source supplies the form. The question and the answer are
  in the [loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a).
  An agent recorded this decision; it did not make it.

### Result, 2026-12-27

- `derive_form` recognizes the three words by the whole first anchor and the word class. Long
  and short marks, decomposed accents and capitals make no difference. The new endings keep
  their long mark beside unmarked anchors, as `filiīs` did: `filiābus`.
- These forms have their own rule name and cite Allen and Greenough §43e or §145. Their cards
  have no stem line and no stem claim, because `fīliā-` or `me-` does not explain the form.
- A form of the same entry with exactly the target features wins over the usual form. A listed
  `fīliīs`, `deīs` or `mee` gives the card of v0.5.0 unchanged. Any other listed form must be in
  the source fields and is used without a rule. The follow-up below settles which listed form
  is used. A vocative `meus` cannot make a card, because the prompt shows it.
- Participles always use the regular rule. `RULE_VERSION` and all stored formats are unchanged.
- Old decisions do not accept the new form: human `stale_evidence`, automatic
  `assertion_mismatch`, delegated `projection_changed`. After an export, the run asks for
  `--reconcile-receipt`, exports nothing for the note and lists it in `pipeline handoff`.
- Sections 21 and 86 of Bennett in the delegated policies are enough: a synthetic review that
  quotes only them was accepted for `fīliābus` and `mī`.

Compared with v0.5.0 and 8968599 through `pipeline adapt` and the card reader, in German and
English and for profile versions 1 and 3: only the cells of the table changed. Prompt, answer,
claims and evidence of all other cells and words are identical.

Review at the medium tier: a coordinator, then a fresh verifier for its verdict and for the
corrections. No blocking finding. Fixed: a listed `fīliīs` that the source fields lack made the
card disappear, and four gaps in the tests.

Checks on the code of 111e305, Python 3.14; the full suite is left to CI:

- `uv run ruff check` and `uv run mypy` pass.
- 752 cases of the affected unit, integration and golden tests pass, including
  `interaction_test.py`, `corpus_output_test.py` and `cli_test.py`. One test was added after
  this run; the 41 cases of the two changed test files then passed with terminal colours on.
- 44 cases of `grammar_pipeline_test.py` on derivation, participles, review and handoff pass.
  The other 105 were left out: they test batches, providers and reports and are slow. For the
  same reason these are left to CI: `phrase_evidence_test.py`, `semantic_comparison_test.py`,
  `meaning_evidence_test.py`, `adaptive_runtime_test.py`, `research_classification_test.py`.
- 2026-12-27T19:17:01Z: verification pass

### Follow-up, 2026-12-27

Corrections to 111e305 after an independent check of the delivered result:

- If the objective names no form, the card uses the first listed form that can make one. Before,
  a listed `meus, mi` or `-, filiabus` gave no card. A named form is used or refused as it is. If
  no form is usable, `preview` gives the reason for the first.
- Listed forms are compared in NFC, and the card keeps the listed spelling. A decomposed `fīliīs`
  or `fīliābus` now keeps its rule and citation, and `fīliīs` its stem line.
- With profile version 3, the `source` claim also names a listed form that is the answer without
  a rule, as its last anchor. The claim keeps its keys and version; other claims are unchanged.
- The changelog now says that the old card must be corrected or suspended in Anki by hand, that a
  new run does not list it, and that listed forms, which v0.5.0 ignored here, now change or remove
  these cards. The guide gives the order: named, usual, regular, first usable listed form.
- If both spellings of one form are listed, the card keeps the exact spelling that the rule
  builds, otherwise the first listed one.

Review of this diff at the medium tier, without a separate verifier: no blocking finding. Fixed:
a named decomposed form failed the required CLTK analysis, the choice between two spellings of one
form, gaps in the tests, and three statements in the changelog. The reviewer tested the last
correction, the first listed spelling, on a copy before it was applied here.

Checks of the follow-up on its final code, Python 3.14; the full suite is left to CI:

- `uv run ruff check` and `uv run mypy` pass.
- 763 cases of the same affected tests, with the golden replays, and 44 cases of
  `grammar_pipeline_test.py` pass. The files named above as left to CI were left out again.
- The 51 cases of `form_recipes_test.py` and `usual_forms_test.py` pass with terminal colours on.
- Compared with 111e305 for 85 cells in German and English and for profile versions 1 and 3:
  only the `source` claim of a listed `filiis` with version 3 differs.
