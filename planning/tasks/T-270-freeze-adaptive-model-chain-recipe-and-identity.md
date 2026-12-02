---
id: T-270-freeze-adaptive-model-chain-recipe-and-identity
title: Freeze adaptive model-chain recipe and identity contracts
status: completed
priority: high
spec_ref: specs/v0.5.0.md#cltk-first-adaptive-model-chains
dependencies:
    - T-269-verify-the-integrated-cltk-form-only-workflow-and
updated_at: "2026-12-02T18:21:46Z"
---

# T-270-freeze-adaptive-model-chain-recipe-and-identity Freeze adaptive model-chain recipe and identity contracts

## Description

Contract owner for the six-task adaptive-chain package after T-269, not a repeat of
the CLTK/Pydantic AI migrations. Freeze the public contract matrix before consumers.
Implementation is authorized through T-275; accepted T-269 remains a hard prerequisite.

## Acceptance

- Inventory exactly the five model-assisted recipes in the spec and six zero-call form
  recipes, their actual hosted/local/Ollama/custom pipeline routes, and no new features.
  For each recipe freeze stage purpose, strict nested request/answer fields, original
  allowed evidence, deterministic assembly, skip/withhold predicates and independent
  positive/negative examples. Keep recognition, translation and cloze directions distinct.
- Freeze profile v4 keys/defaults/effective serialization, ordinary/estimated custody,
  resolved production presentation, task/mapper/graph identities and versioned successors
  for Versions/StageName/permissions without mutating v1/v2 or planned v3 readers. No
  silent upgrade, resume conversion or profile-generator command assumption.
- Permit interpretation only with a concrete recipe, code-prepared bounded option IDs
  and an asymmetric independently authored case demonstrating an unsolved useful choice.
  Otherwise mark interpretation unused for all recipes and defer its transfer plumbing,
  permission branch and tests. Freeze the choice before T-271–T-274 consume it; no
  mandatory third call. The checker always receives the original complete allowed
  evidence, not any generated interpretation/proposal or model-selected subset.
- Define comparison-proof binding for different proposal/checker request projections:
  common immutable root task/evidence and exact per-stage input hashes, including an
  interpretation parent only when used. Do not falsely claim identical model tasks or
  independent evidence from a shared CLTK backend. Exclude protected expected answers.
- Record route-specific correction bounds: hosted Agent supports up to two; existing
  local/custom paths retain zero corrections. Cap all stages jointly, not per alias/run
  restart. Map every spec acceptance requirement to T-271–T-275 and independent evidence.
- Consume T-269's accepted execution-v2 analysis configuration, Linux isolation,
  exact/prepared observation and reference-resolution contracts. Bind them into v4
  recipe/permission identities; do not reintroduce execution-v1 defaults or duplicate
  the analyzer migration. Historical runs retain their original semantics.

## Verification Notes

Use implementing-changes with focused contract/identity/profile/schema tests, strict
native-output projection compatibility, simplification, independent review and hooks.
Contract freeze is a prerequisite, not implementation acceptance. No provider calls/setup.
T-275 owns combined Ruff → mypy → pytest, exact-head CI and real-resource integration;
workers use focused checks and record integrated acceptance pending, without per-task CI waits.

## Implementation Notes

- 2026-12-01T00:01:36Z: Planning-only adaptive-chain package: separate implementation authorization required; T-269 integrated CLTK prerequisite remains. No task execution, resource setup or inference authorized.
- 2026-12-01T00:16:01Z: Maintainer authorized implementation through T-275 on 2026-12-01. Preserve the hard T-269 dependency and integration acceptance; authorization does not permit bypassing prerequisites or paid model comparisons.
- 2026-12-02T18:21:46Z: verification pass
- 2026-12-02T18:21:46Z: Contract frozen in docs/v0.5.0-adaptive-model-chains.md; integrated acceptance pending with T-275.

### Delivered contract freeze, 2026-12-02

Started from clean origin/main 183ee87b0b389c7bf62e944be8d7b8806b4905e9 after Taskrail
validation and a selector returning only this task. The frozen contract is
docs/v0.5.0-adaptive-model-chains.md, SHA256
fdd50b33011bba3776dedfaa8511870c24522df6c7ed5b416f1fa077bb837ea0; the pinned spec
links to it without changing acceptance criteria. Interpretation is frozen unused for
all eleven recipes: no recipe has a code-prepared option source with a useful choice
outside the proposal's own task. Execution-v2 configuration, with isolation
linux-netns-seccomp/3, is bound through analysis_configuration_sha256.

Documentation-only: diff check, Taskrail validation, source inspection and a throwaway
strict-transform probe (free-key maps empty under strict output; array shape keeps
fields). Dedicated simplifier ran three passes. High-tier independent review used six
lanes; one correction round fixed isolation identity, strict answer shapes,
cloze/recognition leak exclusions, option definition/order, retry_unknown rejection,
call v3/permission v5/v6 fields, owner rows and test owners; a targeted recheck fixed
local-route proof verification and graph ordering, final verdict non-blocking.
Deferred: noting T-271's added profile-v4/identity/graph-schema scope for its owner.
Verify run 2026-12-02T18:21:46Z passed. Focused tests are owned by T-271–T-274;
integrated Ruff → mypy → pytest and exact-head CI pending with T-275.
