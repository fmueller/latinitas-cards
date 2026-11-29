---
id: T-261-add-explicit-whole-card-human-review-through-the
title: Add explicit whole-card human review through the public CLI
status: todo
priority: high
spec_ref: specs/v0.5.0.md#shared-evidence-and-automatic-acceptance
dependencies:
    - T-260-route-new-claims-and-write-safe-grouped-review
updated_at: "2026-11-28T23:54:21Z"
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
