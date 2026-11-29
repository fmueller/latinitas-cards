---
id: T-259-bind-typed-form-additions-to-deterministic-forms
title: Bind typed form additions to deterministic forms and cues
status: todo
priority: high
spec_ref: specs/v0.5.0.md#grammar-exercise-library
dependencies:
    - T-258-commit-approved-rules-first-contracts-and
updated_at: "2026-11-28T23:54:21Z"
---

# T-259-bind-typed-form-additions-to-deterministic-forms Bind typed form additions to deterministic forms and cues

## Description

F2 of approved Rules-first card plan revision 8 (base c007067); related anchor: specs/v0.5.0.md#shared-evidence-and-automatic-acceptance. Use the contracts committed/hashed by F1. Task creation is not execution authorization.

Own form-task wire schema, builders, canonicalization and deterministic renderer boundary, with an inventory of shared consumers. Reuse form_recipes.derive_form and pipeline_consumers cue/rendering ownership, rather than add another grammar engine. Models must not replace supported target, grammatical stem, source anchors, cue or final layout. Request one card's required small additions only; skip inference when no addition is needed.

## Acceptance

- Preserve independently supported laudant with grammatical stem laudā, reject laudānt for that case, preserve amās and reject nominative-production genitive-cue substitution. Keep recognition/cloze direction distinctions. Never globally strip macrons; Unicode normalization is not a linguistic quantity correction. Contradictory anchors, unsupported cells and uncertain quantities remain unresolved. Source fields stay unchanged.
- A stem-only Stamm/Basis line may retain unverified segmentation when bound derivation-rule evidence or an explicit human check supports the stem. It does not assert a literal surface split. Withhold only recipes that render an ending component without supported breakdown evidence; do not withhold all ordinary stem-only production cards or invent a shortening representation. No new CLTK dependency/download or capability study.
- Define a new versioned Pydantic form-additions wire protocol with nested objects/arrays; the model does not encode structured JSON inside strings or produce whole-card markup. Deterministic code canonicalizes validated additions into unchanged Assertion.value text records. No arbitrary model-supplied internal assertion kinds/identities.
- Keep one authoritative strict reader per protocol: duplicate keys, nonfinite values, unknown fields, invalid nested types, coercive success and cue/target override attempts fail without repair. Preserve historical nested-JSON rules only for legacy v1.
- Inventory shared phrase/curated consumers, Ollama schema generation and OpenAI strict-schema projection. Preserve latinitas-json/1 and unaffected workflows, or return a specific reviewed compatibility proposal. Use a supported strict-schema subset; a local schema check is not proof of server enforcement.
- Version changed task, prompt/checker, answer, stage, permission and qualification identities. New generation starts fresh; no old permission/answer authorizes the new protocol. Historical reports, human decisions, charges and German goldens remain intact.

## Verification Notes

After execution is authorized, use implementing-changes and F1's focused worker gates: discriminating target/cue/quantity, nested-output, zero-call and legacy compatibility tests. Offline fixtures only; no live provider calls to prove a wire-schema change. F3 owns claim-routing/check reconstruction and reporting after this contract; F5 may prototype against it separately. The final combined full suite belongs to F8, not every worker.

## Implementation Notes
