# T-202 contract and implementation drift audit

The frozen implementation matches the bounded December 4 contract in the audited
paths. Current user-facing documentation had stale blanket-disabled and
native-unexecuted statements; this candidate corrects them without changing code,
authority, accepted evidence or historical human decisions. The coordinator accepted
this reviewed documentation-only checkpoint on December 4 before lifecycle/delivery.
This is not T-203's bidirectional semantic mapping or T-204 release readiness.

## Candidate and evidence identity

Audit base: `13e7e4507dda5202d4b23b1e158c0404074e0363` on published `origin/main`.
Taskrail independently selected exactly T-202, active spec v0.5.0, no active task,
before `taskrail start`. T-205 and T-207 remain blocked. The activation-to-base
diff contains only documentation and Taskrail files.

Recomputed locally using the public model readers and `implementation_digest()`:

| Commitment | SHA256 |
| --- | --- |
| Implementation | `96387ec708eb8eb94b2e2e63698209e4ef64069f8a6fef7e741d490dafc3c9f2` |
| Parsed policy registry | `9822e955a91411d12e6e4ac52f2a14abd8ebd54b561074df7f8e86d9af8a413d` |
| Support registry | `d3f72931d12d56810fe22f6f833849e5ef710979a4fba2994c6e8bd935c20442` |
| Pinned spec bytes | `db1e6d4387682d50226b6e14ede83c35bdf0f08fbcdb43f6cb511e7fb24f2fb1` |
| T-200 receipt bytes | `1a9bf5d56bc2fff9be6e6c2cc79dd00ffabc16620f08d443a9d5618a4ca1025a` |
| T-201 receipt bytes | `3ce8c07bbef83fd67405cb19b24edac319a2786f3c3bc6924c626e0dc347bb93` |
| Native kit bytes | `3bf440ce81127906e7710ea626c51c57888b86c17797118a45c67f4ac6a3966d` |

The last three records are `v0.5.0-bounded-acceptance.md`,
`v050-t201-native-receipt.md` and `native-v050-acceptance.md` in this directory.
They are unchanged. The analysis configuration commitment
`5f25284515f3483230f1e210795e519c710652aeed1cc0ada21a8b418141d9d9`
is inherited from accepted T-200/T-201 receipts, not freshly computed from a live
CLTK installation in this audit. No private archive was needed or downloaded;
no new real-resource, native, hosted or linguistic-accuracy run is claimed.

Evidence reviewed includes [T-200 activation review, revision 12](https://ampcode.com/artifacts/t-200-activation-review-85914998-edab-4eda-aa08-cc4c8cdb2264)
and [T-201 independent acceptance, revision 4](https://ampcode.com/artifacts/t-201-independent-acceptance-b5d02a6d-93f6-4ded-911c-a1042d8a7853).
Their historical sections retain their original checkpoint state; the latest
dispositions and current committed receipts govern this audit. Independent evidence
extraction supplied design-status locations; the audit owner checked the runtime paths.

## Contract-to-source audit

These are bounded drift checks, not a clause-by-clause semantic acceptance map.
Tests below are engineering controls; real positives remain the accepted T-200/T-201
evidence, not synthetic test registries or fabricated human approval.

| Binding contract and spec section | Implementation inspected | Evidence and disposition |
| --- | --- | --- |
| Bounded German Practical Acceptance | `acceptance_policy.py:FiniteAutomaticPolicy`, `card_membership`, `lookup_policy`, `policy_reason`; `acceptance_registry.py` | Parsed exactly three enabled schema-v2/revision-1 policies, six noun/two verb/one adjective members; disabled v1 bootstrap unchanged. All three policy digests match T-200's receipt. No recipe-wide authority. T-200 ordinary positive/refusal evidence covers exact E01–E09 and withheld E10. |
| Shared Evidence: strict versioned readers | `acceptance_records.py:decode_json`, `Record`; `pipeline_profile.py`; `json_schemas.py` | Unexpected keys and missing required versioned keys are rejected; historical processing records may omit `max_output_tokens`, retaining the 2048 default and original commitments. Duplicate keys, nonfinite numbers, scalar/version coercion and duplicate arrays are rejected. v1 policy bytes remain readable without new members. Generated-schema registry is a subset of runtime formats; schema parity checks do not certify every v0.5 record. Runtime acceptance and profile readers remain authoritative for those formats. |
| Shared Evidence: human origin and history | `acceptance_adapters.py:_project`, `verify_projection`; `human_review.py:record`, `review_checks`; `acceptance.py:assess` | Lossless legacy projection verifies original decisions/overrides and corpus bindings; phrases retain combination plus answer review. Whole-card review binds all current assertions and requires explicit attestation. Automatic policy changes do not confer or remove independent human authority. No agent human decision was recorded. |
| Shared Evidence: complete assertions and reuse | `card_acceptance.py:CardClaims.assess`; `acceptance.py:assess_evidence`, `AcceptanceReader`; `pipeline_consumers.py` | Current source/assertion/version equality and recursive artifacts precede eligibility. Missing/changed assertions and unsupported siblings cannot borrow a stored accepted flag or model agreement. Export reconstructs the full snapshot and rechecks it before publication. Curated claims cannot use generic attestation. |
| Grammar Exercise Library: selection and continuation | `pipeline_consumers.py:_selected`, `_selection_snapshot`, `_export`; `pipeline_batches.py:Batches` | Stable source/object/recipe/target/distinction ordering and assertion-aware suppression; default full eligible output, optional positive output limit. Processing ceilings are separate. Explicit predecessor receipts, locks, output hashes and recovery protect replay; no offset-based advancement or new semantic IDs. |
| Grammar Exercise Library: CLTK and finite reference resolution | `cltk_execution.py:CLTKAnalysisV2`; `production_evidence.py:evidence_view`, `applicable`; `pipeline_orchestration.py` | Fresh preflight must reproduce configuration before resource identity is current. Raw disagreement is retained; exact independent evidence supports displayed assertions, not suffix-wide regularity or CLTK quantity authority. T-200 retained ordinary live-resource negatives and T-201 matching raw observations supply real-resource evidence. A bare reader supplied old Versions is not a live-preflight proof. |
| CLI Orchestration: providers, permission and no network | `commands/pipeline.py`; `providers.py:_permitted`, `_chain_admission`; `hosted_agent.py`; `pipeline_orchestration.py:execute` | CLI exposes inspectable stages, disclosure and explicit permission; no public authority registration or Anki apply command. Hosted admission binds run/config/endpoint/input/request, exact field/span subsets, expiry and budgets. Local/offline paths remain separate. No hosted call is authorized by this audit. |
| CLI Orchestration: actual limits and accounting | `pipeline_profile.py:Processing`, `EstimatedProcessing`; `providers.py`; `hosted_accounting.py`; `hosted_agent.py` | Defaults 200 calls/200000 tokens, 60-second maximum send timeout, one pre-send retry configurable through two, 2048 output tokens configurable through 8192. Estimated profiles cap calls/tokens at 200/200000; generic configured profiles are not all capped at those defaults. Two corrective outputs, up to nine transport attempts/three sends per role/card, smaller graph/run/campaign ceilings first; prepared bodies retain 16384-byte cap. Unknown reservations are not refunded. Estimates are not guaranteed billing caps or qualification. |
| Outcome Reports and Anki Acceptance Metadata | `pipeline_reporting.py`; `acceptance_presentation.py`; `export_receipts.py`; `pipeline_consumers.py:installed_handoff`, `_export` | Separate source/candidate/card outcomes; human/automatic/mixed/incomplete provenance, no probability tags. Exact owned tags/fields and explicit layout confirmation; prior installed sibling invalidation withholds a whole note row. Handoff says not_applied; omission is not retirement. T-201 native update/manual restoration preserved actual fields/tags, card/history/layout/deck rows with documented bookkeeping exceptions. |
| Curated Grammar And Mnemonics | `curated.py:matching_decisions`, `load_approvals`; `curated_cards.py`; `curated_export.py` | Exact rule and rendered-card approvals plus each displayed language-specific mnemonic approval; retained supersession, no timestamp winner. Generic human/automatic acceptance cannot substitute. Missing approval remains refusal, not a demand to invent positive native cases. |
| Semantic Color Layers and v0.4 compatibility | `reference_templates.py`; `identity.py`; `acceptance_presentation.py`; existing golden harness | Answer-only evidence, explicit template opt-in and stable identities. Native light/dark and activation are inherited inspected evidence; the card remains light in dark mode. v0.4 German/legacy and historical claim-byte replays passed locally without recapture or golden edits. |
| Reviewed Syntax Roles and Explicitly Excluded | Spec scope; CLI registry and public help | Original-prose syntax discovery is moved to v0.5.5, not an uncovered v0.5 release feature. No GUI, exhaustive Latin, zero-error/probability, automatic mnemonics, silent hosted calls, portable bundles or required direct Anki integration is claimed. T-205 publication and later-spec activation remain unauthorized. |

## Approved deltas and historical records

- T-186's historical proposal/decision package is not current policy enablement.
  Shared Evidence now explicitly approves whole-card human review on November 28;
  per-assertion checks do not create an individual claim acceptance operation.
- The full Pydantic AI proposal's header records revision-3 maintainer approval on
  November 29. T-263's dated implementation notes record the exact approval and
  execution checkpoint. The older builder-only/defer receipts and proposal wording
  remain historical; they are not a reason to restore custom hosted ownership or
  require a new migration decision. `hosted_agent.py` uses the pinned 2.77.0 Agent,
  strict outputs and correction conversation through the application transport.
- Rules-first, adaptive chains, execution-v2 input resolution and bounded reference
  coverage are subsequent scoped amendments, not blanket authority for every regular
  form. Relevant accepted clauses are in the pinned spec's Grammar Exercise Library;
  design freezes live in `v0.5.0-adaptive-model-chains.md`,
  `v0.5.0-cltk-execution-v2.md` and `v0.5.0-reference-coverage-plan.md`.
- December 4 supersedes broad held-out/judge/numerical prerequisites for this finite
  release only. Historical failures stay failures, development stores stay
  non-exportable, and no held-out precision or broader native/hosted qualification
  is inferred. A later package Python/reference change invalidates authority;
  this audit does not modify code or rebind it.

## Confirmed drift and dispositions

| Finding | Impact | Resolution in this candidate |
| --- | --- | --- |
| README, workflow introduction and handoff guide still said all automatic export was disabled | Concealed the accepted finite path and conflicted with installed authority | State exact E01–E09 scope, E10/wider withholding and link current receipts. Synthetic examples still use disabled bootstrap. |
| README/grammar guide and unreleased changelog still described native acceptance only as planned/unexecuted | Misstated T-201's delivered bounded checkpoint | Link executed receipt while retaining broader unexecuted lanes and manual preservation limits. No historical receipt or native kit scenario is relabelled passed. |
| Grammar guide and unreleased changelog retained unqualified blanket-disabled statements alongside later features | Could be read as either no finite authority or broad enablement after an indiscriminate replacement | Add dated current boundary; scope model-assisted denial explicitly and narrow current changelog claims. Preserve dated engineering receipts, historical human decisions and their failures. |

No required product fix was identified in the inspected paths. Any subsequently
confirmed release-impacting product drift blocks acceptance and must return to the
coordinator before changing the frozen implementation or authority. Correcting
documentation is not permission to broaden the cohort or amend historical evidence.

## Focused checks and limits

- Initial `mise exec -- taskrail validate`: state valid. `next --json` returned only
  T-202. `coverage` reported active v0.5.0, 87.5% (7/8), 15 off-spec tasks and
  `reviewed-syntax-roles` uncovered. The spec explicitly moves that feature to
  v0.5.5; no task was added or later spec activated to inflate structural coverage.
- Acceptance records/adapters, whole-card human review, generated-schema parity,
  CLI contract matrix and claim/legacy golden replay: **168 passed**, one upstream
  anyio pytest deprecation warning, 117.28 seconds. Includes all v0.4 golden cases
  and v1 sidecar byte equality; no recapture and no skips.
- Targeted provider/hosted permission, blind-history/attempt limits, zero-network
  offline export, stored-byte reconciliation, receipt batches/withdrawal, installed
  sibling handoff, curated approvals/invalidation and installation docs:
  **42 passed**, the same upstream warning, 141.95 seconds; no skips.
- `git diff --check` and `mise exec -- taskrail validate` passed on the candidate.
  No executable files, dependency inputs or goldens changed, so no red/green test
  or new retained regression test was needed. The existing historical-profile
  output-capacity check passed both versions: **2 passed**, 0.90 seconds, same warning.
- Simplifier inspected the exact diff and made no changes. Medium-risk independent
  conventional review used separate general and prose specialists, then a fresh
  adversarial verifier. Two report wordings were corrected: preserve the historical
  omitted-output-limit exception, and say the withdrawn-registry byte image was
  not retained. Source/readback verification accepted both; no findings remain.
  No code comments were added, so comment-hygiene has no applicable changed scope.
- Review object: base above, tracked binary diff SHA256
  `aebecf21ec0f1af920e4a3f48255e93259e283e07a284406bbad406f693f084a`
  plus report SHA256
  `01d9af4e669d594b934fa2429443b5b9d2bf243d74bd1b53e5e91ce088c71807`.
  That report hash precedes this process-outcome note; subsequent checkpoint/lifecycle
  notes are metadata, not new runtime acceptance or a refreshed product candidate.

The bounded native receipt discloses that the historical withdrawn-registry byte
image was not retained; a separately retained complete follow-up supports repeatable
refusal but does not repair that custody gap. Genuine source-error/same-note sibling and positive
human/curated native cases are deferred. Media was inspected from frames without
an automated temporal verdict. Only notes.mod/notes.usn and col.mod bookkeeping
exceptions are allowed in the reported final database equality; actual omission
changed no table. These remain qualifications, not newly passed audit scenarios.

No full-suite run was started: T-204 owns combined Ruff → mypy → full pytest,
exact-head CI, fresh ordinary export against unchanged implementation/authority,
release-wide adversarial QA and the final German demo. T-203 owns subsequent
bidirectional clause/scenario/evidence-owner mapping. Runtime skips on a later
documentation push must not be reported as runtime passes.

## Accepted task lifecycle

The coordinator accepted artifact revision 1 and checkpoint patch SHA256
`b48f4bc1ef4ffeda5a1f9c23d41324751a44927a2a5ef6e72dc84da615ae048a`
before verification or delivery. Final affected installation-doc/schema/CLI/profile
checks passed **105 cases**, no skips, in 6.15 seconds, with the same upstream
anyio warning. Final structural validation and whitespace checks passed; accepted
implementation and registry commitments still match, with zero executable delta.
Taskrail verification passed and T-202 completed at **2026-12-04T19:14:42Z**.
No successor was selected, started or unblocked. This lifecycle record does not
complete T-203/T-204, refresh private runtime evidence or authorize publication.

## Post-delivery CI correction

The first audit commit's Build run 47406378556 failed both Python unit jobs on
`packaging_metadata_test.test_readme_links_work_on_package_indexes`: this task
introduced two relative README links that do not work on package indexes. Each
job otherwise passed 1257 unit cases; downstream integration/E2E were skipped,
not passed. Lint/type, packaging, policy guards, Taskrail and CodeQL passed; those
results do not erase the unit failure. The initial local selection omitted the
existing README packaging contract, so the earlier focused pass did not catch it.

Reproduced the exact failure locally before changing only the two link targets to
the existing absolute GitHub documentation pattern. Link labels, scope and receipt
contents are unchanged. The failing check and affected packaging/installation-doc
files then passed: **7 passed**, no skips, in 0.05 seconds, same upstream warning.
Simplifier and scoped independent review verified this smallest correction with no
remaining findings. Whitespace and Taskrail validation passed. No executable or
authority rebinding is needed; no full-suite repeat was run. The coordinator
authorized the focused correction and fresh exact-head CI subscription within T-202.
