---
id: T-272-prepare-bound-cltk-and-rule-evidence-for-adaptive
title: Prepare bound CLTK and rule evidence for adaptive chains
status: completed
priority: high
spec_ref: specs/v0.5.0.md#cltk-first-adaptive-model-chains
dependencies:
    - T-271-replace-model-facing-stringified-claims-with-typed
updated_at: "2026-12-02T20:52:55Z"
---

# T-272-prepare-bound-cltk-and-rule-evidence-for-adaptive Prepare bound CLTK and rule evidence for adaptive chains

## Description

Prepare immutable original evidence for all v4 model stages. Reuse T-266's required
CLTK adapter and T-269 real-resource baseline; extend contextual wiring rather than
inventing another analyzer. Ownership: preparation, contextual alignment and cache binding.

## Acceptance

- Populate exact source/target/mapping/sense/roles/features, supported quantity/cue
  constraints and original evidence with applicable rules/references and CLTK. Treat
  model-visible analyzer readings as hypotheses/shared dependency, not independent truth.
  Exclude protected expected references from every prepared model-visible projection.
- Implement a versioned contextual-analysis contract alongside single-token LatinLibrary:
  analyze exact full phrase text, align backend words to constituent character spans and
  apply v3 comparison categories to contextual lemma/POS/features. Do not compare isolated
  guesses as contextual evidence. Preserve all supplied readings, unknowns and attested
  syncretism; normalization/splits/merges preventing exact alignment withhold. No fabricated
  exhaustive analyses, new role/quantity authority or productive-class coverage.
- Extend the accepted execution-v2 preparation/mapping to full phrases, preserving exact
  source bytes and all exact/prepared observations. Fully covering mapped segmentation
  disagreements may use the same per-comparison independent reference resolver;
  out-of-span or incomplete mappings remain unavailable. Do not copy isolated-token
  evidence into contextual assertions or duplicate the single-token implementation.
- Every v4 library lookup uses CLTK with exact input, normalization, backend/resources,
  mapping and configuration bindings. Preserve offline local-resource/no-download control,
  fingerprint changes/cache separation and existing legacy analyzer behavior. Missing/
  incompatible resources or unresolved evidence never trigger LLM fallback.
- Apply frozen zero-call/interpretation predicates without using model output to decide
  that a fact was independently established. Zero-call phrase eligibility needs complete
  reference/rule support for every rendered claim, still subject to disabled policy.

## Verification Notes

Use implementing-changes with focused public preparation/alignment/permission tests,
including contextual versus isolated syncretic readings, repeated forms/roles, Unicode
offsets, missing features, hostile/held-out evidence, stale resources and zero denied
communication attempts. Local capability probes remain distinct under execution v2.
Default CI uses protocol fakes, never optional CLTK imports; T-275 owns actual contextual
CLTK execution and final combined gate/CI. Retain simplification/review/hooks. No setup
downloads or model execution authorized by this task's planning.

## Implementation Notes

Scope from the frozen contract (docs/v0.5.0-adaptive-model-chains.md, section 8): root task,
options, evidence registry, contextual-analysis v1, full-phrase CLTK alignment, leak exclusion
and the zero-call predicate. Nothing is wired into runs; T-273 owns dispatch and the v4 refusal.

- New `adaptive_preparation` module. `prepare` first calls the existing renderers, so existing
  withhold reasons apply before any analysis, then builds the `latinitas-adaptive-task` v1 root
  for the five assisted recipes. Only the bound execution-v2 `CLTKAnalysisV2` is accepted.
- `latinitas-cltk-contextual-analysis` v1 (`ContextualAnalysis`): the exact full phrase (or the
  exact form) is one analyzed document; every constituent is a code-point selected span of it,
  compared with the existing execution-v2 `compare`, so repeated forms keep their own readings
  and identical queries run once. All supplied/attested readings, unknowns, syncretism and fully
  covering split disagreements are retained. Unavailable or unbound comparisons (stale resources,
  normalization, merges/crossing tokens, worker errors, communication attempts) withhold as
  `cltk_analysis_unavailable: <role>: <reason>`; never a model fallback.
- Registry: whole lexical cell plus meaning/form mapping cells, unverified entry items without
  a surface-to-feature table, the pattern, translation-only exercise contexts and one
  `analyzer-hypothesis` item (source `cltk-analysis`, now a dependent source in resolution).
  Options: deck entry forms plus pinned attested cells of the exact lemma/POS only.
- Leak exclusion: reference readings, private judgments and rule translations are never copied.
  Recognition drops target features, lexical gender and pattern `requires`, and withholds
  (`recognition options reveal the target`) when options do not distinguish the requested
  feature. Cloze blanks the target in text, entry, mapping and CLTK projection, copies the lemma
  only when it is the cue, and a whole-word guard withholds any remaining copy.
- `zero_call`: `rule_only_no_model_additions` for the six rule-only recipes;
  `reference_solved_phrase` only when every constituent comparison resolves under the
  execution-v2 independent-authority predicate; form/PPP translation never skips. Real phrase
  assertions do not reach `applicable_references` today, so phrase cards fail safe to two stages.
- `PHRASE_ORDER` moved to a module constant in `pipeline_consumers` (no behavior change); one
  reviewed non-grading inventory entry for `_readings` in the translation-grading guard.

Handoff to T-273: call `prepare` per assisted card in the v4 runtime, use `zero_call` before
reserving stages, carry `ContextualAnalysis` as retained evidence and bind
`analysis_configuration_sha256`. T-275 owns real contextual CLTK execution.

Evidence: red before implementation (missing module); each review fix observed red first.
Simplifier ran twice; independent high-tier review (lanes run sequentially by one coordinator)
found four non-blocking defects plus one nit, all fixed and verified. Focused tests, Ruff,
format, mypy and the translation-grading guard pass; integrated Ruff → mypy → pytest and
exact-head CI pending with T-275. No live inference, downloads or real CLTK runs.
- 2026-12-02T20:11:58Z: verification pass

Coverage closure after ceca04c: the earlier review ran its lanes in one coordinator. Five
independent lanes (general, Python, leak/data integrity, tests, claims) and three independent
verifiers then reviewed 8041414..ceca04c, and one scoped verifier checked each correction.
Verified defects, each fixed with a red-first regression:

- Cloze guard: escaped line breaks and keys in copied JSON evidence, case variants, and a
  macron-stripped copy that fits only the hidden option now withhold. Hex source scopes and
  digests are no longer read as words. Options counted by NFC+casefold surface.
- A cloze whose distinct attested surfaces are fewer than two withholds before analysis
  (`cloze options reveal the target`).
- An unreadable pinned morphology table withholds every recipe before analysis
  (`attested_morphology_resource_unavailable`) instead of silently narrowing options.
- `zero_call` takes the analyzer and never skips on an unavailable or unbound analysis.
- Tests added for the contextual-analysis validator and `cltk-analysis` as a dependent source.

`reference_solved_phrase` stays unreachable for real phrase cards: `rule_checks` leaves
translation/explanation/roles/rendered not applicable and `applicable_references` maps no
phrase assertion, so both stages run. This is the frozen predicate's fail-safe limit, not a
T-272 gap. Contract questions for the maintainer/T-275: recognition context (family, pattern
prose, agreement) and the target's own analyzer readings against §3's "no features the stage
determines"; option-source wording for pinned tables. Deferred minor tests: hex-width, decode
recursion, distinct stripped-option set. T-273 should import this module lazily or from a
separate module to avoid a cycle with pipeline_consumers.
- 2026-12-02T20:52:55Z: verification pass
