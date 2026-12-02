---
id: T-271-replace-model-facing-stringified-claims-with-typed
title: Replace model-facing stringified claims with typed recipe answers
status: completed
priority: high
spec_ref: specs/v0.5.0.md#cltk-first-adaptive-model-chains
dependencies:
    - T-270-freeze-adaptive-model-chain-recipe-and-identity
updated_at: "2026-12-02T19:30:15Z"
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

Scope taken from the frozen contract (docs/v0.5.0-adaptive-model-chains.md, section 8),
which assigns T-271 the typed recipe projection and code-owned assembly plus profile v4,
`Versions`/config successor values and the graph/request/answer record schemas.

- New `adaptive_recipes` module: `latinitas-adaptive-task` v1 root with a
  `latinitas-adaptive-request` v1 projection per recipe (nested objects only; recognition
  omits the target's features; cloze options are exact surfaces in code-point order;
  options deduplicated and content-ordered, never by the bound reading), one strict
  answer per recipe (all fields required, nullable `abstain`, bounded lists, one-line
  1–512 code-point texts, `role_contributions` as an array), mapper
  `adaptive-assertions/1` into unchanged Assertion v1, `latinitas-adaptive-graph` v1
  (interpretation `unused`, proposal then blind counter-check or no stage, card bounds
  equal stage rows, stage schema identities bound to the recipe) and `adaptive_versions`
  / `graph_commitments` successor identities. No interpretation stage or transfer.
- Terminal outcomes: unknown evidence/option IDs and fields outside their schema
  position are `ContractViolation` (hosted preflight `ChainStop("contract_violation")`,
  also for extra keys inside unparsable JSON); a non-null `abstain` raises `Abstained`,
  never malformed. Malformed shapes stay correctable on hosted routes only.
- `providers`: shared `read_answer`, `stage_body` (existing six route rows, explicit
  unsupported-carriage and 16,384-byte rejection on every route, v4 prompts only) and
  `stage_answer` (each route's existing reader). Hosted Agent sees only the projected
  request. v1/v2/v3 and form-additions bodies and instructions are byte-identical
  (digest comparison of base and change on five routes, both roles).
- Profile v4 has exactly v3's keys and rules and `PipelineReport.version` 4; v3 error
  texts unchanged. v4 runs are refused in `current_cards` before any analysis, write
  or dispatch, so no v4 card can carry legacy prompts or `Versions`.

Handoff to T-273 (needs its graph disclosure: endpoint/route hashes and the bound
analysis configuration): wire `adaptive_versions` into v4 card `Versions`, fold
`graph_commitments` into the v4 `config_sha256`, accept 4 at the remaining
`version == 3` checks, render v4 cards (keeping required caveats on both
presentations) and lift the `current_cards` refusal; classify `Abstained` in
`run_chain`, the ledger and reconciliation as unresolved rather than
`library_rejected_output`. Known limits: in syntactically invalid JSON a known field
name in the wrong object stays correctable, and stray quotes can make malformed
output terminal (fails closed). `strict_carriable` approximates the strict transform;
all five schemas are checked against Pydantic AI's real transformer.

Evidence: red before implementation (test module failed to import `stage_answer`);
review regressions observed red before their fixes. Simplifier ran twice; independent
high-tier review (four lanes plus coordinator verification) found one blocking defect
(position-blind extra-field screen), fixed. Focused tests, Ruff, mypy and goldens pass;
integrated Ruff → mypy → pytest and exact-head CI pending with T-275. No live inference.
- 2026-12-02T19:30:15Z: verification pass
