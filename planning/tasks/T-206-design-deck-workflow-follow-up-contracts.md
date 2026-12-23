---
id: T-206-design-deck-workflow-follow-up-contracts
title: Design deck workflow follow-up contracts
status: todo
priority: high
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-186-approve-v0-5-0-contracts-and-evaluation-policy
updated_at: "2026-12-22T23:45:00Z"
---

# T-206-design-deck-workflow-follow-up-contracts Design deck workflow follow-up contracts

## Description

Draft shared contracts for FR-1 and FR-3 through FR-10 plus FR-2's withheld
presentation, against approved v0.5.0 interfaces. Own profile/role, extraction,
review, presentation and checkpoint proposals, not policy approval or consumer
implementation. T-290 owns the calibration reference and evaluation design. FR-11
needs no contract from this task.

Write one document, `docs/v0.5.1-contract-proposal.md`, modelled on
`docs/v0.5.0-contract-proposal.md`. Keep example payloads under
`docs/examples/v0.5.1-contracts/`. The task is done when every bullet below has a
proposed answer or a named maintainer decision and the proposal lists each decision
T-207 has to make. Record the SHA-256 of the proposal and of every payload file in
this task's Implementation Notes.

## Acceptance

- Define mixed verb/nominal class routing, number-aware plural-only roles,
  adjective terminations, recipes/terminology and opt-in layout migration without
  renumbering verb ordinals or changing old-profile output.
- Define how recorded decisions survive unrelated profile settings and upgrades,
  including the claim fingerprint in `claim_review.py` and the pipeline's
  `mapping_sha256` in `pipeline_consumers.py`. New settings left at their default must
  change neither. Human pipeline reviews keep v0.5.0's code binding. Define how existing
  verb checkpoints survive, also after nominal cards are enabled: a separate nominal
  layout, or a proven checkpoint migration.
- Define the FR-2 hide/neutral presentation setting: name, default, affected surfaces
  and its binding to managed layouts.
- Freeze review CSV schema/encoding, formula escaping with canonical bindings,
  verdict mapping, default audit reason, atomic validation and idempotence. Mark
  claims that cannot be accepted, and define how stale entries are archived so they
  no longer block unrelated decisions.
  Define parsing policies, preserved alternatives and complete JSON/table skips.
- Approved expanded FR-4 amendment: define lexical/principal-field annotation
  boundaries that preserve meaningful parentheses/alternatives, distinct compound
  pipe versus pipe-alternative policies, German deponent/semi-deponent roles and
  display text versus lexical comparison value. Add no typed-answer grading.
  Show the parsed roles, alternatives and separated usage text for each of the eight
  reconstructed rows. Boundaries differ: in `timēre` a comma follows the break inside
  usage text, in `iubēre` real forms follow it. A lone `-` means absent once the new
  normalization is confirmed. Define what happens to `-` decisions accepted earlier and
  to checkpoints that contain those cards.
- Define per-source-note report aggregation and primary-code precedence, related
  reasons/fragments, confirmed tag scope and full JSON/table/CSV output. Distinguish
  unchanged-policy baseline counts from recovered/residual post-fix outcomes.
- Define confirmed source-stream authority/continuity (GUID overlap is insufficient),
  checkpoint location/override precedence, atomic migration and valid review-state
  discovery/reattachment through approved decision adapters, never a second store.
- Define canonical reference output/CSS comparison, persisted terminology provenance
  and JSON suffix warnings.
- Define how a learner turns on each new profile setting: `setup` options and prompts,
  what reconfiguration preserves, and any setting that stays a documented profile edit.
  Cover the existing `pipe_alternatives` and `trailing_poet_hint`, which `setup` cannot
  set today.
- State for each new or changed layout how `known_layouts()` recognizes it, and whether
  managed capture and planning still accept the previous layout.
- Supply valid/invalid payloads, compatibility fixtures and exact contract revisions.
  Assign one owning task at a time for each shared module: `profile.py`, `cards.py`,
  `reference_templates.py`, `checkpoint.py`, `claim_review.py`, `claim_sidecar.py`,
  `managed_layouts.py`, `pipeline_consumers.py` and the `preview`/`generate` options in `cli.py`. New options
  move the affected code out of `cli.py`.
- FR-9 amendment: define independent front/back Meaning controls, persisted defaults
  and overrides, no-leak rendering, stable identities/ordinals and explicit layout/
  approval migration. Front hiding must work without the back-disclosure template
  change. State whether nominal cards use the same settings. Stored meaning is not
  removed; no direct Anki writer. CSS changes for deck cards leave the `grammar-v1`
  layout digest unchanged, or the contract defines its migration.
- FR-10 amendment: define distinct agent-delegated decision provenance, scope-bound
  commissioning mandate, exact content/evidence bindings, expiry/revocation, independent
  check count/blindness/conflicts, export policy and unknown-origin compatibility.
  Implement the confirmed product policy in the technical proposal: project/source/
  recipe-scoped mandate, author plus one blind separate-session reviewer, optional
  different model, second reviewer for objections, no majority override, source-bound
  justification and independent recheck after correction. No routine per-card human
  signoff, implicit spending or destination-write authority.
  Define durable mandates with optional explicit expiry, revocation and affected-only
  staleness, mandate extension with current scope validation, the reviewer's stored or
  regenerable verdict-free input, receipts for delegated authored exports and refusal of
  `curated/1` cards. Bind decisions to a digest of the checking policy's rules, references and
  criteria, not the package code. Bind a code-independent projection of the card,
  because the existing `Binding.config_sha256` and `Versions` include the package digest. Specify the first pipeline and current external-authored bridges with
  positive/refusal payloads; structural import is not review acceptance. Human and
  automatic origins are never relabeled. Freeze schema/command/adapter and audit
  details for T-207 approval before T-285 executes; do not reopen the product choices.

## Verification Notes

Inspect public readers/validators and approved v0.5.0 contracts; independently
review proposals/examples. Follow the full spec's compatibility, evidence and
permission boundaries. No private source access, network calls or publication.
Recheck the proposal against T-287's managed-update changes if that task lands first.

## Implementation Notes
