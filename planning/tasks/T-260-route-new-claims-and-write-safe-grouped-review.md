---
id: T-260-route-new-claims-and-write-safe-grouped-review
title: Route new claims and write safe grouped review reports
status: completed
priority: high
spec_ref: specs/v0.5.0.md#outcome-reports-and-anki-acceptance-metadata
dependencies:
    - T-259-bind-typed-form-additions-to-deterministic-forms
updated_at: "2026-11-29T07:05:28Z"
---

# T-260-route-new-claims-and-write-safe-grouped-review Route new claims and write safe grouped review reports

## Description

F3 of approved Rules-first card plan revision 8 (base c007067); related anchor: specs/v0.5.0.md#shared-evidence-and-automatic-acceptance. Task creation is not execution authorization. Own claim-check routing/reconstruction, complete-card acceptance assembly, versioned outcome/report data, CLI display and report documentation. Hand acceptance assembly/reader ownership to F4 before its provenance enforcement. F6 owns hosted transport only after this check contract settles.

## Acceptance

- Rule-established supported content requires no redundant model check; new translations/examples/explanations need their own applicable evidence or independently qualified route. Blind tasks are answer-free, never the generator proposal/rationale. Model agreement alone is not correctness. Required unchecked content withholds only its card; optional omissions are allowed only per recipe and reported.
- Assemble rule and model checks into a complete current-card decision. Extend new-protocol check reconstruction so model_check_reason regenerates the exact expected checks and stages; never skip its verification or equate subset agreement with full acceptance. Prove mixed checks through writer, reader and ordinary export under an isolated test-only synthetic enabled policy, never shipped. Production automatic runs still report policy_not_enabled. Missing/tampered checks fail. If unchanged records cannot express the distinction, return a specific schema proposal before dependent implementation.
- Introduce versioned outcome details containing stable item/claim identity, German preview, applicable/conflicting evidence and next action. Retain v1/v2 read-only readers; never fabricate historical previews. pipeline report stays read-only.
- Save report.json and review.md from one validated snapshot, replacing each file atomically but not claiming pair atomicity. Include the JSON digest in the Markdown header; readers flag stale/interrupted pairs. Preserve redaction/file modes. Regenerate derived reports only through supported write operations, never read-only report.
- review.md lists every withheld item grouped by reason, including preview, evidence conflict and action, or explicitly says none. Distinguish policy-only holds from linguistic/implementation failures without changing eligibility. Print short human terminal counts and both paths; --json stdout remains pure JSON.
- Escape untrusted HTML, Markdown links/remote images, newlines/forged headings, control characters and command-spoofing text. No report content loads remote resources or becomes an approval command. Editing Markdown cannot approve cards. Placeholder review templates must not prefill accept, reviewer or reason.
- A mixed run advances unaffected cards through permitted stages while retaining uncertainty. Preserve source inputs and unrelated workflows. Human eligibility and development custody are not reinterpreted.

## Verification Notes

Use implementing-changes after authorization, with focused mixed-check reconstruction, missing/tampered evidence, required/optional text, digest mismatch, all-withheld/zero-withheld, explicit unsafe-Markdown and pure-JSON CLI controls. Test synthetic policy via isolated test fixtures, not a shipped run-selectable bypass. Document report paths and examples. No live inference; F8 owns the final gate and measured replay.

## Implementation Notes

- Routing: only claims a recipe asks the model for (the form `translation`,
  every phrase assertion) get semantic checks. Rule checks decide content the
  rules establish, and T-259's interim `not_requested_from_model` placeholders
  are removed. A form translation is the reference gloss, so the model
  translation only corroborates it: model agreement is not treated as truth,
  and the gloss gets no redundant model check. Evidence that the model cites is
  stored but not used for routing (see provider-boundary.md).
  `ADDITION_CONTRACTS` is unchanged, so no protocol bump.
- Exact reconstruction: `AcceptanceReader.analysis` is set only for current
  pipeline cards. For those cards, an automatic decision must equal the saved
  analysis checks plus the regenerated `model_checks()`, filtered to the card's
  assertions. Any other decision, including a subset or forged rule evidence,
  reads `stale_evidence` in both `read()` and `decide()`. Generic readers are
  unchanged. A test-only synthetic enabled policy (no shipped bypass) shows
  mixed rule+model export; production runs still report `policy_not_enabled`.
- Report schema 4 adds a German preview, claim outcomes, a hold class (policy
  vs linguistic/implementation/processing/installed content) and a next action
  to each outcome. Schemas 1-3 keep their readers, and no previews are
  fabricated. `review.md` is written next to `report.json` from one redacted
  snapshot. Each file is replaced atomically with mode 0600; the pair is not
  atomic. The Markdown header carries the JSON digest, and `pipeline report`
  flags pairs that are current, stale, missing or invalid. Edits to the review
  body do not change any decision. Terminal output gives short counts and both
  paths, and `--json` output stays pure JSON.
- Research classification is `development-complete-evidence/2`. Every recorded
  check must pass, and a card without model proof stays
  `missing_model_evidence` (research scores the model route).
- No recipe declares an optional addition yet, so optional omission is
  documented but not exercised.
- For T-261: acceptance assembly and `AcceptanceReader` (including the
  `analysis` binding) are settled for T-261 to take over. Trust in the
  analysis-file and stage-index provenance is pre-existing behavior and stays
  with T-261. For T-263: the hosted transport may rely on this check contract.
- Focused checks passed on the T-260 commit; integrated Ruff -> mypy -> pytest
  and exact-head CI pending with T-265.
- 2026-11-29T06:42:19Z: verification pass
- Corrected after acceptance review (spec "Readable review reports": "Terminal
  output gives short counts and both paths"): human `pipeline report` now begins
  with the same short summary as run/resume/stage (counts, holds, both paths)
  and then the reason groups. A historical report says its holds were not
  recorded; a legacy snapshot prints its notice and both paths. The command
  still only reads. Terminal output now escapes every Unicode control, format
  and separator character (bidi overrides included), matching review.md.
  Follow-up: `readable()`'s legacy branch is now unreachable but kept as a guard.
- 2026-11-29T07:05:28Z: verification pass
