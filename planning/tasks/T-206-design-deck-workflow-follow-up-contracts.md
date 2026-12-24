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

The proposal lists 33 decisions, D1 to D33, for T-207. Each has a recommendation
and an alternative with its cost. Section 17 shows where each acceptance bullet is
answered. The proposal is not an approval, and T-207 and T-291 stay blocked.

SHA-256 after the last edit:

| File | SHA-256 |
| --- | --- |
| `docs/v0.5.1-contract-proposal.md` | `9db1ba57354256ac55a713070811d37e77401ceddeb60218efe212db7f29bd4c` |
| `docs/examples/v0.5.1-contracts/authored-input.jsonl` | `cd993dfc0b03dacc39290f7631cb693e235ef52143a35da52f406977efca5a4a` |
| `docs/examples/v0.5.1-contracts/claim-archive.json` | `8822913c88c497b74f2f0ac612701f067aaa2ffbbabaf8aaae15e986e6e6eb9e` |
| `docs/examples/v0.5.1-contracts/decision-survival.json` | `2348a51093a641e9bf4ae7e44021246dcd953ea7bd9835a34c7cfea12f406735` |
| `docs/examples/v0.5.1-contracts/delegated-review.json` | `c95c4e4ff65e8bb6116e7f66f992b46a96e8205674d382e7371b4b9f4e62cbd0` |
| `docs/examples/v0.5.1-contracts/nominal-layout.json` | `b31be16bd7e9ed5335455e38cfe0ee684f366a9e0b221b4038dee9d827bcabc8` |
| `docs/examples/v0.5.1-contracts/parsing-cases.json` | `210cf356968807ffbd81a77f94b4d6994484391938b14359c4c7072f4142f95c` |
| `docs/examples/v0.5.1-contracts/presentation-cases.json` | `23af75dffc88db4e5584efda68dfcfbe163c16f6890197a79fe5f1e64e1c71dd` |
| `docs/examples/v0.5.1-contracts/profile-settings.json` | `fc2ad5b5888b411ca1ea53c76c203bef2f45811c072393b0ef271fb58334c095` |
| `docs/examples/v0.5.1-contracts/reference-setup.json` | `b0ec99dbe6b8608893f8c5dd34ea15d8ea5392a6958bf463a6909c1a3624c514` |
| `docs/examples/v0.5.1-contracts/review-sheet-cases.json` | `53a52af97cfefe6807de4996bce6bf9ffc9a5f252024560640d868bca8d5bec9` |
| `docs/examples/v0.5.1-contracts/review-sheet.csv` | `21672863bfef8a6097ac0e349fb778898ab5099b19f9b3aebc3f2e182141d852` |
| `docs/examples/v0.5.1-contracts/skip-report.csv` | `d9b078b1f9ec6eeb1f11a5b2499ef9de18cbeb34970d4556916b818ce5095c53` |
| `docs/examples/v0.5.1-contracts/skip-report.json` | `db176ce3363f1455b20da70c9874be05d5dba224df72a5c5f686af50b9e8781c` |
| `docs/examples/v0.5.1-contracts/source-stream.json` | `f0deeb1b99ba4289712c908c8fb33f4938eb02b31d2a4c9a960c28dee6516e5a` |

### Review

Risk tier: high. The first delivery (`4fb7dd8`) went through `conventional-review` with
a coordinator, five specialists (general, security, integrity, parsing, claims) and a
separate outcome check. A later independent acceptance check found two blocking points,
D6 (one-word parentheses) and D16 (withdrawal of an objection), and several smaller
ones. This revision answers them and had its own scoped review:

- The coordinator and the security reviewer checked the exact proposal above,
  `9db1ba57354256ac55a713070811d37e77401ceddeb60218efe212db7f29bd4c`, with the payloads
  above, after the last edit. Both said that nothing must change.
- The parsing and claims reviewers last checked
  `538304c2bca26b4ad78bc3b28251a41062e19911fee3961d9af44e690212eb9c` with the same
  payloads. Neither found anything that must change. Two sentences changed after that:
  a cross-reference in section 6 and one sentence on reports in section 14.
- The parsing reviewer wrote the rules of sections 5 and 6 again from the prose and
  found no difference in any example row.
- The integrity and general reviewers and the outcome check did not see this revision.
- Blocking findings of this round, all fixed: the proposed spec amendment did not allow
  every output change that section 4 prescribes; a rejection can also be lost when a
  parsing setting is turned on; the order of refusal codes could hide a human refusal.

Left for the implementing tasks, no contract change needed:

- T-208: the lexical field `- (dō)`, and which text the report names for
  `dare, dō, dedī, (dātum)<br>dō = ich gebe`.
- T-285: a second `delegation reauthorize` run under the same mandate; which code is
  reported when the newest record belongs to an earlier wording; whether preview still
  names a refusal that a later acceptance lifted.

### Checks

- A scratch checker outside the repository ran 972 checks. Every valid example
  satisfied the proposed rules, and 181 invalid cases failed for the reason they name.
  29 times, today's readers refused a new record as expected.
- 133 affected contract tests passed. The Ruff, mypy and full pytest chain was not
  run, because no code, test, dependency or configuration changed.
- `git diff --check` with `core.whitespace=cr-at-eol` is clean. The two CSV examples
  need CRLF line ends.
- Design only: no proposed command, reader or parser exists in the product, and
  nothing was imported into Anki. No private source or provider was used.

### For the maintainer

- D19 recommends three new dependencies: T-292 for T-209, T-213 for T-211 and T-295 for
  T-293. Those tasks are unchanged.
- D24 and D30 need the spec amendment proposed in section 4, and one acceptance line of
  T-284 then needs the same exception. The spec and T-284 are unchanged.
- D31 to D33 are new: separated text on cards, the state of a source stream after a
  rename or loss, and damaged mandate files.
- 2026-12-24T01:34:42Z: verification pass
