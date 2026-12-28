---
id: T-293-accept-claims-through-reviewed-calibration
title: Accept claims through reviewed calibration
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#evidence-proposals-and-reviewed-calibration
dependencies:
    - T-211-propose-cited-morphology-and-reuse-reviewed
    - T-195-track-export-receipts-and-installed-card
    - T-295-bridge-authored-cards-into-delegated-review
    - T-301-build-the-usual-forms-of-meus-filia-and-dea
    - T-307-keep-deck-decisions-when-rows-move
updated_at: "2026-12-28T02:44:54Z"
---

# T-293-accept-claims-through-reviewed-calibration Accept claims through reviewed calibration

## Description

Deliver FR-2's bounded, reviewer-authorized calibration on top of T-211's proposals,
through v0.5.0 decisions, whole-assertion gates and receipts/handoff. Two results
complete this task: calibration accepted on approved evidence, or calibration recorded
as failed or not evaluable and left disabled.

## Acceptance

- If T-291 approves the evidence: a regular a-conjugation fixture gains accepted label,
  segmentation and explanation through a recorded calibration, without entering every
  value. Record reviewer, sample, scope, claim classes, versions and the exact
  calibration link for every reused decision.
- Execute the approved independent held-out evaluation once. Failed or not-evaluable
  evidence leaves calibration disabled, records the reason and gives the limitation
  text for T-217. Never lower the standard to obtain a pass.
- Whatever the result, irregular, out-of-scope, contradictory and reference-missing
  cases stay withheld, and no claim is accepted without an individual decision or an
  enabled calibration.
- If calibration is enabled, source, reference, pattern or policy changes invalidate
  affected reuse. Withdrawal lists installed semantic identities through the receipt
  path approved in T-291, because `generate --profile` writes no receipts today. CSV
  omission is never reported as repair.

## Verification Notes

Use independently judged positive/negative fixtures. For the disabled result, prove
that calibration cannot authorize a card and that individual review still works. T-216
owns installed-card withdrawal when calibration is enabled.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

- On 2026-12-27 T-291 recorded calibration as not evaluable. Deliver the disabled result: no
  evaluation run, no calibration record or command, no receipt and no contract addition.

### Result

Calibration stays off in v0.5.1, as T-291 decided. **The code already behaved that way, so this
task changed no production code**, only tests and documentation. There was no evaluation run,
and no calibration record, setting, command, receipt or contract addition. No stored format
changed.

`assess_claim` accepts a claim only with a current decision on that claim. A cited suggestion
replaces the empty claim but never brings a decision. Card generation receives only claims
with a decision, so an undecided suggestion never reaches a card. The infinitive, present and
perfect cards of a regular verb need no decision, because they show the forms of the source.
Delegated review and the pipeline's automatic acceptance have their own
rules, do not use the suggestions and were not touched.

### Limitation text for T-217

The changelog has the same text under "Limitations":

> The review sheet suggests splits and explanations only for regular verbs like `laudāre`. No
> suggestion counts until you decide on it, and accepting one accepts no other. The program
> never accepts these suggestions by itself, because no qualified judge has tested them on
> independent examples.

### Evidence

| Point | Already proved by | Added |
| --- | --- | --- |
| No claim is accepted without a decision | `claim_review_test.py`, `claim_evaluation_test.py`; blank sheets in `claim_review_sheet_test.py` | In `cited_suggestions_test.py`: before a decision every claim is withheld, and the exported file holds no suggested text, also not in its hidden data |
| An individual decision works | `cited_suggestions_test.py` | A second regular verb: decisions on `laudāre` accept nothing for `dōnāre` and nothing else for `laudāre` |
| Irregular verbs, verbs outside the table, contradictory marks and a missing reference stay withheld | Reasons in `cited_morphology_test.py`; four of them, including a missing table, also through `claims export-review` | Through the commands: contradictory marks as a reason; for all these cases, including a missing table, every claim is withheld and the sheet refuses to accept an empty split or explanation |
| The annotation policy file accepts no `calibration` key | `policy_test.py`, `policy_cli_test.py` | Nothing |

No setting or command for calibration exists. This was checked by reading the code, not by a test.

The old test passed when one accepted split was made to accept the whole pattern, which is what
calibration would do. The extended test fails then. These changes to the code were temporary.

### Texts

`docs/automation-policy.md` announced calibrated acceptance for v0.5.0; it now says that it is
off in v0.5.1. Two texts were left for the maintainer:

- "No applicable calibration; explicit claim review required" is true, but it sounds as if a
  calibration could be applied. It stands in the hidden data of exported form-parsing cards that
  have an undecided optional claim, and in the shown answer of phrase previews when only one of
  the two required decisions exists. `claims list` and `form-parsing preview` show it as a reason.
  Changing it therefore changes output. Recommendation: replace it after v0.5.1 with "Not
  reviewed yet; explicit claim review required".
- "Automatic linguistic acceptance remains disabled" in `docs/automation-policy.md` holds for
  the claims that the `claims` commands record, but not for pipeline cards. It is older than this
  task and not about calibration. T-217 audits the guides.

### Review

Independent `conventional-review` at the low risk tier, because only tests and texts changed: a
coordinator and one general reviewer, each on their own. No blocking finding in code or tests. Fixed: a
test did not check the withheld status of verbs without a suggestion; an assertion left out one
accepted value; and this note wrongly said that every card needs a decision. Not changed: the
length of the changelog entry, because the maintainer asked for these three points, and the older
sentence in `docs/automation-policy.md` named above. The comment-hygiene pass was skipped because
`uncomment` is not installed. The mutation adapter covers another module, so the temporary changes
to the code were made by hand.

### Checks

Python 3.14, with `src/` unchanged from 7de15aa. The full suite did not run locally, as the
maintainer decided for this loop; it is left to CI, also for Python 3.13.

- `uv run ruff check` and `uv run mypy` pass on the final code.
- The 40 cases of `cited_suggestions_test.py`, the only changed test file, pass on the final
  code, with and without terminal colours.
- 595 cases in 22 files passed before the last change to one assertion in that file: the claim,
  sheet, suggestion, verb parsing, moved rows, relationship, form-parsing and policy tests, the
  golden replays, the tests that read the changelog, and `interaction_test.py`,
  `corpus_output_test.py` and `cli_test.py`.
- No test was added or removed; two were extended. Together they take 2.2 s instead of 1.1 s.
- 2026-12-28T02:44:54Z: verification pass
