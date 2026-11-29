---
id: T-260-route-new-claims-and-write-safe-grouped-review
title: Route new claims and write safe grouped review reports
status: todo
priority: high
spec_ref: specs/v0.5.0.md#outcome-reports-and-anki-acceptance-metadata
dependencies:
    - T-259-bind-typed-form-additions-to-deterministic-forms
updated_at: "2026-11-28T23:54:21Z"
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
