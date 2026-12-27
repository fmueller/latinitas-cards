---
id: T-290-design-calibration-reference-and-evaluation
title: Design calibration reference and evaluation contract
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#evidence-proposals-and-reviewed-calibration
dependencies:
    - T-206-design-deck-workflow-follow-up-contracts
updated_at: "2026-12-27T07:50:20Z"
---

# T-290-design-calibration-reference-and-evaluation Design calibration reference and evaluation contract

## Description

Design FR-2's reference source, calibration rules and evaluation in one document,
`docs/v0.5.1-calibration-plan.md`. Build on T-206's draft contracts and on the reference
limits recorded for v0.5.0. This task does not implement or approve anything.

## Acceptance

- Compare at most five reference candidates, including the Bennett and Wiktionary
  material already bundled, by coverage, citation, licence and redistribution rights.
  Recommend one, or a user-supplied schema, or record "no usable reference".
- Define sample selection, pattern scope, claim classes, held-out cases, pass criteria
  and exclusions in one evaluation design. Say who judges the examples and what makes
  that judgment independent; the maintainer decides whether agent judges qualify.
- Choose how calibrated cards get export receipts: pipeline export, or an adapter for
  `generate --profile`.
- Stop after one design and the candidate limit. "No usable reference" or "not
  evaluable" completes this task with its reasons. List each decision T-291 has to
  make, and record the document's SHA-256 in this task's Implementation Notes.

## Verification Notes

Check quotations, licences and coverage against the sources themselves. No judge run,
acquisition of paid material or private data. T-185 records why v0.5.0's broader study
stopped; do not repeat its open-ended scope. If T-207 later changes a shared contract
this design uses, recheck the affected part.

## Implementation Notes

- Result: `docs/v0.5.1-calibration-plan.md`, committed in `31526a1`, SHA-256
  `0a0000205463386206cbef04c8fc0371325b1979fac058dd7ecc3bcfc07da880`. It is a proposal
  for T-291. Nothing in it is approved, and no judge ran.
- Recommendation: Lewis & Short (Perseus text, CC BY-SA 4.0 with extra terms) with the
  bundled Bennett grammar for cited splits and explanations; calibration recorded as
  "not evaluable" and left off unless the maintainer names a qualified human judge.
- Compared candidates: Bennett, English Wiktionary, Allen & Greenough, Lewis & Short and
  PrinParLat, measured on 160 forms of the 40 most frequent `-avit` verbs in the bundled
  Vulgate. PrinParLat's own files contradict each other on its licence.
- Receipt path: an adapter for `generate --profile` inside a source stream. If
  calibration is ever turned on, it needs four additions to the frozen contract, which the
  document lists for separate approval. T-211 alone needs none.
- T-291 has to make eight decisions: whether calibration is evaluable, use of the
  reference, which verbs get a PPP explanation, scope, judge, pass criteria, the learner's
  sample, and the receipt path.
- Not verified: worldwide rights, the binding force of Perseus's extra terms, the sources
  behind PrinParLat, availability of a judge, yield in a real deck, the explanation texts,
  and anything in Anki. The document lists these.
- Review: one reviewer checked quotations, licences, counts and hashes against the
  sources, one checked the design and receipt path against spec, contract and code, and a
  fresh one checked the revised text twice. All blocking findings were fixed. The last
  five wording fixes came from its second pass and were read back by the author only.
- Checks: `git diff --check`, `taskrail validate`, 17 test modules that read documentation
  or its examples (617 passed) and the release document tests in
  `release_candidate_test.py` (3 passed). Other modules that read only unchanged contract
  examples, and the full pytest suite, were not run, because only documentation changed.
- 2026-12-27T07:50:20Z: verification pass
