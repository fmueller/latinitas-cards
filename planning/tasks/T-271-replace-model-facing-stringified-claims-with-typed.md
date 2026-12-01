---
id: T-271-replace-model-facing-stringified-claims-with-typed
title: Replace model-facing stringified claims with typed recipe answers
status: todo
priority: high
spec_ref: specs/v0.5.0.md#cltk-first-adaptive-model-chains
dependencies:
    - T-270-freeze-adaptive-model-chain-recipe-and-identity
updated_at: "2026-12-01T00:01:36Z"
---

# T-271-replace-model-facing-stringified-claims-with-typed Replace model-facing stringified claims with typed recipe answers

## Description

Implement T-270's typed recipe projections and code-owned assembly across all five
model-assisted pipeline recipes. Reuse form-additions patterns, not a second hosted parser.
Ownership: provider/form-additions models, projection/mapping and deterministic rendering.

## Acceptance

- Replace model-facing stringified objective/assertion values with true nested strict
  models. Ask each stage only for its declared language task, permitted alternative/
  objection fields and supplied evidence IDs. Do not ask for task hashes, full evidence
  copies, assertion bookkeeping, known stems/features/cues or card markup.
- Code binds hashes/IDs/kinds, resolves evidence IDs into exact immutable source records
  and renders the chosen recipe/presentation. Unknown IDs, source/target/identity overrides
  and fabricated authority are terminal; a valid citation is not entailment. Unsupported
  required claims remain withheld; no deletion of caveats or wrong-quantity normalization.
- Hosted Pydantic AI owns admitted typed mapping/corrections through NativeOutput or
  PromptedOutput as actually supported. Share semantic contracts with existing local
  OpenAI/Ollama/latinitas-json readers without changing their transport ownership or
  adding correction loops. Explicitly reject unsupported capabilities before dispatch;
  never fall back to the old multipurpose prompt for v4.
- Version mapping into internal assertions while retaining historical record readers,
  human-review evidence, receipts and custody rules. Keep v1/v2/v3 behavior unchanged.
  Preserve German/English terminology and exact Latin quantities/source text.

## Verification Notes

Use implementing-changes: focused public recipe/receiver tests for all five recipes and
six rule-only controls, nested-output validation on native/prompted/custom routes, unknown
IDs/overrides, direction/cue/quantity errors, required caveats and byte-stable legacy data.
Inspect both card presentations. Keep simplification, independent review and hooks;
T-275 owns the full combined gate/CI. No live inference or new provider qualification.

## Implementation Notes
