---
id: T-301-build-the-usual-forms-of-meus-filia-and-dea
title: Build the usual forms of meus, filia and dea
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-213-retain-checkpoints-and-valid-reviews-across
updated_at: "2026-12-25T07:42:07Z"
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
