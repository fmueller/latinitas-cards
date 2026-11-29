---
id: T-261-add-explicit-whole-card-human-review-through-the
title: Add explicit whole-card human review through the public CLI
status: completed
priority: high
spec_ref: specs/v0.5.0.md#shared-evidence-and-automatic-acceptance
dependencies:
    - T-260-route-new-claims-and-write-safe-grouped-review
updated_at: "2026-11-29T08:34:59Z"
---

# T-261-add-explicit-whole-card-human-review-through-the Add explicit whole-card human review through the public CLI

## Description

F4 of approved Rules-first card plan revision 8 (base c007067); related anchor: specs/v0.5.0.md#outcome-reports-and-anki-acceptance-metadata. Task creation is not execution authorization. Own the new public operation, help/evidence/JSON contract, bound decision/report refresh and scoped reader provenance enforcement after F3's handoff. Any coding agent can assist through public help, files and JSON; this is not Amp-specific and legacy claims record is not a substitute.

## Acceptance

- Freeze command spelling and exact public input/output contract before implementation. Review one complete current card assertion set, bound to card/run identity and reviewed_sha256 over binding/assertions. Accept explicit accepted/withheld decision, evidence file, reviewer identity and reason. Every assertion needs its own human check backed by a persisted CheckEnvelope stage. No claim-level accept or partial human/automatic merge.
- Full-card explicit human acceptance grants ordinary human-reviewed export eligibility subject to remaining checks, even under disabled automatic policy. Only that reviewed card changes; policy registry and other cards stay unchanged. No import or source-card mutation. Exclude curated/1: retain human_approval_required and the separate T196/T197 fingerprint workflow.
- Reject partial assertion sets, nonhuman checks, stale fingerprints, invalid/missing evidence, unsupported claims and cross-run/unrelated decisions. Review identity is self-asserted, not authenticated by a name. Require an explicit attestation flag and explicit user authorization for the exact card content; an agent may prepare evidence but cannot manufacture a human judgment.
- Keep Human and CheckEnvelope unchanged; build envelopes exactly via check_envelope. Persist attestation and agent-preparation provenance in a separate artifact bound to reviewed content, included in decision.stage_ids and validated by reusable_stage. Missing/tampered new-operation provenance fails and preparation is visible.
- Require the provenance stage only for decisions created by the new review operation, identified by their own versioned reason/stage format; existing human decisions keep their current eligibility. Own the corresponding acceptance.py reader enforcement, with preserved legacy human eligibility tests.
- Exercise ordinary CSV export end to end on an LLM-off/local run without non-runtime accounting custody, not merely reader eligibility. A human decision on an F8 development replay may be recorded but that run stays non-exportable. Never weaken custody checks or relabel development as runtime to pass this test.
- Refresh derived reports through the supported write path. Editing review.md does nothing to approval. Command examples there are inert placeholders without prefilled accept/reviewer/reason. Preserve source content and unrelated decisions.
- Update docs/v0.5.0-workflows.md to describe the now-public command, docs/agent-cli-contract.md registry and an Unreleased user-focused CHANGELOG entry. Include before/after terminal output and the evidence schema/agent-neutral workflow.

## Verification Notes

After authorization use implementing-changes with focused public CLI happy path and important partial/stale/unsupported/curated/attestation/provenance/custody negatives. Validate actual ordinary CSV output content and original-input preservation. Keep legacy human decisions eligible. No real provider inference; final combined gate belongs to F8. Serialize acceptance/shared report edits with F3, and any shared file edits with F6.

## Implementation Notes

- Frozen public contract (recorded before implementation, base 01aa1c0).
  Two flat `pipeline` commands; both take `--run RUN --note-id ID
  --card-key KEY` and `--json`, and use the run's saved profile.
  - `pipeline review-packet` only reads. It prints a
    `latinitas-human-review-packet` v1 object: `run_id` (the run's
    export-receipt run ID), `note_id`, `card_key`, `recipe`, `prompt`,
    `answer`, `binding`, the complete `assertions`, `reviewed_sha256` (the
    `Human.reviewed_sha256` digest of binding and assertions), `current`
    (`state`, `origin`, `reason`) and an inert `evidence_template` whose
    `prepared_by` holds placeholders and whose `evidence` list is empty, so it
    does not validate until someone fills it in. The packet has no decision,
    reviewer or reason fields.
  - `pipeline review --reviewed-sha256 SHA --decision accepted|withheld
    --evidence FILE --reviewer NAME --reason TEXT --attest-human-review`
    records one human decision for the complete current card. It refuses,
    writing nothing, when the attestation flag is missing, the card is not a
    current card of this run, the digest is stale or covers another assertion
    set, the evidence file is invalid or belongs to another run/card/content,
    the material is `curated/1`, a review already exists for this exact
    content, or an accepted decision would not be eligible (for example an
    unsupported claim). Success prints `recorded`, `decision_path`,
    `decision_id`, `decision`, `state`, `reason`, `reviewed_sha256`,
    `check_stage_ids`, `provenance_stage_id`, `prepared_by`,
    `identity: self-asserted`, `report` and `applied_to_anki: false`.
  - Evidence file `latinitas-human-review-evidence` v1 (strict, exact keys):
    `run_id`, `note_id`, `card_key`, `reviewed_sha256`,
    `prepared_by: {kind: human|agent, identity}` and a nonempty `evidence`
    list of `{source, reference, version, text}`. An agent may prepare it; it
    carries no decision, reviewer or reason.
  - Decision: unchanged `latinitas-acceptance` v1 with `origin: human`, state
    `accepted` or `withheld`, versioned reason `human-review-1-accepted` or
    `human-review-1-withheld`, unchanged `Human` record, one human check per
    assertion in assertion order (`human-review:<assertion id>`, result
    `pass` or `unresolved`, the evidence file's evidence) each backed by a
    `decide` stage holding exactly `check_envelope(binding, versions, "human",
    (assertion,))`, plus one provenance stage. Stored immutably at
    `decisions/<card ref>/review-<reviewed_sha256>.json`; a review of the
    current content takes precedence over legacy human and automatic
    decisions for that card only.
  - Provenance stage `latinitas-human-review-provenance` v1: `run_id`,
    `note_id`, `card_key`, `reviewed_sha256`, `decision`, `reviewer`,
    `reason`, the fixed self-asserted `attestation` text, the parsed
    `evidence_file` (including `prepared_by`) and `check_input_sha256s`.
  - Reader: a decision with a `human-review-1-*` reason or a provenance-format
    stage must have exactly this shape, a reusable provenance stage for the
    current binding/versions, the current run ID and its listed check stages,
    else it reads `invalid_review_provenance`. Other human decisions keep
    their existing checks. Orchestrated runs refresh `report.json` and
    `review.md` by running the supported `decide` stage write; adapt-only runs
    have no report. No Anki, source or policy writes.
- Contract corrections after independent review (B1, B2, N1, N5), recorded
  before verification: the review file is
  `decisions/<card ref>/review-<key>.json`, where the key digests run ID,
  `reviewed_sha256` and the versions without automatic policy, so a code,
  model or run change makes an old review unreachable and the card reviewable
  again (`review_exists` now means this run, content and version). Reports
  refresh through the `select` stage write, not `decide`, so no other card's
  decision is written. A refusal writes no decision, but a
  `review_not_recordable` refusal may leave inert content-addressed stage
  records (the reader needs persisted stages to judge eligibility). The packet
  also carries a `requires` note and success output an `origin` field; a
  missing evidence file reads `invalid_evidence`, and a failed refresh after
  recording reads `report: not_refreshed`.
- Focused checks passed on the T-261 candidate (diff sha256 7a8d7699): ruff,
  format, mypy, 245 focused tests and all of grammar_pipeline_test.py plus
  the new review tests (149). Independent high-tier review: two blocking
  findings fixed (B1, B2), five non-blocking fixed, disposition and outcome
  verified; integrated QA through the public CLI passed. Integrated Ruff ->
  mypy -> pytest and exact-head CI pending with T-265.
- Follow-ups (non-blocking): require the review reason at a `review-*` path
  (base-equivalent hardening); compare provenance card identity; next action
  for `invalid_review_provenance` says rerun, which cannot recreate a human
  review; no stale-review hint in `review-packet`; `marked()` extra stage
  reads; BOM-prefixed evidence accepted; refreshed report drops the earlier
  receipt ID (documented); curated/unsupported refusals tested at the reader,
  not the command; legacy human eligibility has no public writer to QA.
- 2026-11-29T08:34:59Z: verification pass
