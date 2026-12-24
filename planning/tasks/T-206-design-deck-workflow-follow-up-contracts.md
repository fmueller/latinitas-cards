---
id: T-206-design-deck-workflow-follow-up-contracts
title: Design deck workflow follow-up contracts
status: completed
priority: high
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-186-approve-v0-5-0-contracts-and-evaluation-policy
updated_at: "2026-12-24T01:34:42Z"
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

The proposal lists 30 decisions, D1 to D30, for T-207. Each has a recommendation
and an alternative with its cost. Section 17 shows where each acceptance bullet is
answered. The proposal is not an approval, and T-207 and T-291 stay blocked.

SHA-256 after the last edit:

| File | SHA-256 |
| --- | --- |
| `docs/v0.5.1-contract-proposal.md` | `45810c6052c7f3de95198e969a139f7780c1498cce2db51cf9957dd8f2887eb5` |
| `docs/examples/v0.5.1-contracts/authored-input.jsonl` | `cd993dfc0b03dacc39290f7631cb693e235ef52143a35da52f406977efca5a4a` |
| `docs/examples/v0.5.1-contracts/claim-archive.json` | `af3315c76040adf6f012f3a43d2f3facce8a1fecb1da429dd3c0835dc4bb64cf` |
| `docs/examples/v0.5.1-contracts/decision-survival.json` | `b2fc8e05adb9002eec44fc0cf88f9f8be1815fb20149cb5882e9ac281e10fd6f` |
| `docs/examples/v0.5.1-contracts/delegated-review.json` | `bc64ccdded5c36bafe72c4fad0c4098b7096cb9064fdc611b85e91fa776b28aa` |
| `docs/examples/v0.5.1-contracts/nominal-layout.json` | `c1819717b553faa0645b1355e5883044c168f5f1a901c2e4b92608d405f18850` |
| `docs/examples/v0.5.1-contracts/parsing-cases.json` | `3238edc942f0ca6a4c714b204c4b38bb9d6309f7afd1bc665d3587a650fef6d5` |
| `docs/examples/v0.5.1-contracts/presentation-cases.json` | `621a569a9841e54fdcbdc06188e76ab772a1acf6b3dc768ad8b85db02fa4f492` |
| `docs/examples/v0.5.1-contracts/profile-settings.json` | `fc2ad5b5888b411ca1ea53c76c203bef2f45811c072393b0ef271fb58334c095` |
| `docs/examples/v0.5.1-contracts/reference-setup.json` | `b0ec99dbe6b8608893f8c5dd34ea15d8ea5392a6958bf463a6909c1a3624c514` |
| `docs/examples/v0.5.1-contracts/review-sheet-cases.json` | `8698ec13278fdc8db5c76506268d97a510dab2ac7a287df44ac59cda72a89395` |
| `docs/examples/v0.5.1-contracts/review-sheet.csv` | `9145a31a6ab55898eccdae1be52a20d6c3017633787af640f530d450fafe110a` |
| `docs/examples/v0.5.1-contracts/skip-report.csv` | `0bf281289524b6bfa70fdafc92ef7693609608216aa0624ed79a1caaaace030c` |
| `docs/examples/v0.5.1-contracts/skip-report.json` | `de6469157e413b8ab4449371fa961bfae7874a10cc752cf8d336cc98eea43ddb` |
| `docs/examples/v0.5.1-contracts/source-stream.json` | `f0deeb1b99ba4289712c908c8fb33f4938eb02b31d2a4c9a960c28dee6516e5a` |

### Review

Risk tier: high. `conventional-review` ran with a coordinator, five specialists
(general, security, integrity, parsing, claims) and a separate outcome check.

- The coordinator reviewed proposal
  `203f31ec7f289337d68e22ede42336d59e75b597f760f945b358716f47da92c7` with the
  payloads above and found no blocking defect. The last edit then applied its three
  wording fixes in sections 4, 14 and 16. Nobody reviewed the text after that edit.
- The security reviewer last checked
  `71b6d5aa393e44ff130fc78e73c6241b72c1f67778b734eeb838afa10808f10b`, the claims
  reviewer and the outcome check
  `09594b861211f38096e3496c5e6d623859a3e12e4f91e813ef458f4a60f6f577`. None reported
  a blocker that is still open.
- The parsing reviewer rewrote the rules of sections 5 and 6 from the prose and last
  compared them with
  `8a408e025b639a2f9e03922dafef18bffa93da4f696a39d0f84690cb3d38e38a`. Since then
  these sections gained only the deck and tags of nominal notes and a pointer to D30.
- All blocking findings were fixed. The late ones: decisions of a profile with its
  own deck name were lost when the tag filter was turned on; agents could not obtain
  the digests they must submit; a late objection could attach to another wording.

### Checks

- A scratch checker outside the repository ran 855 checks. Every valid example
  satisfied the proposed rules, and 159 invalid cases failed for the reason they name.
  27 times, today's readers refused a new record as expected.
- `git diff --check` reports only the CRLF line ends of the two CSV examples, which
  the proposed formats require. With `core.whitespace=cr-at-eol` it is clean.
- 133 affected contract tests passed. The Ruff, mypy and full pytest chain was not
  run, because no code, test, dependency or configuration changed.
- Design only: no proposed command, reader or parser exists in the product, and
  nothing was imported into Anki. No private source or provider was used.

### For the maintainer

- D19 recommends adding T-292 as a dependency of T-209. Without it `taskrail next`
  offers T-209 first, although both change `generation.py`. That task is unchanged.
- D30 goes beyond the spec's rule on output changes and needs an explicit yes.
- 2026-12-24T01:34:42Z: verification pass
