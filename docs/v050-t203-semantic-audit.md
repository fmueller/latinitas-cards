# T-203 semantic and acceptance gap audit

The December 4 finite German release has real positive and refusal evidence, with
explicitly bounded qualifications. This audit maps the full v0.5.0 contract to
delivery and evidence in both directions; it does not grant T-204 readiness,
broader linguistic qualification or T-205 publication permission.

## Candidate and audit method

Base: `46ae1ec3216367f136980c226840384944f047a5`, published `origin/main`.
Taskrail validation selected only T-203 before start. Its local changes are this
audit, its task notes and generated STATE. No product, reference, spec, policy,
golden or test change is proposed. The activation-to-base tracked diff contains
only documentation and Taskrail records.

Recomputed with the current application readers:

| Identity | SHA256 |
| --- | --- |
| Implementation | `96387ec708eb8eb94b2e2e63698209e4ef64069f8a6fef7e741d490dafc3c9f2` |
| Parsed policy registry | `9822e955a91411d12e6e4ac52f2a14abd8ebd54b561074df7f8e86d9af8a413d` |
| Support registry | `d3f72931d12d56810fe22f6f833849e5ef710979a4fba2994c6e8bd935c20442` |
| Pinned v0.5.0 spec | `db1e6d4387682d50226b6e14ede83c35bdf0f08fbcdb43f6cb511e7fb24f2fb1` |
| Current bounded acceptance receipt | `1a9bf5d56bc2fff9be6e6c2cc79dd00ffabc16620f08d443a9d5618a4ca1025a` |
| Current native receipt | `3ce8c07bbef83fd67405cb19b24edac319a2786f3c3bc6924c626e0dc347bb93` |
| Current native acceptance kit | `3bf440ce81127906e7710ea626c51c57888b86c17797118a45c67f4ac6a3966d` |

The accepted analysis configuration is
`5f25284515f3483230f1e210795e519c710652aeed1cc0ada21a8b418141d9d9`.
It is inherited from real-resource receipts, not recomputed from a new CLTK run.
Three enabled schema-v2/revision-1 records contain six noun, two verb and one
adjective members; the v1 bootstrap stays disabled. Exact policy digests match
[T-200's current receipt](v0.5.0-bounded-acceptance.md).

Read-only extraction covered the complete pinned spec and all 73 task bodies in
T-184–T-205, T-226–T-251 and T-258–T-282, including dependencies and actual notes,
not just statuses. The audit owner additionally read T-179, T-225 and T-252–T-257,
the accepted amendments and current receipts. Independent extraction is a source
navigation aid, not an independent acceptance verdict. The initial targeted task
extraction was incomplete; a second full-body extraction covered all 7,836 lines
of those 73 files before this mapping was written.

Contract locations below refer to the pinned spec's line ranges and named sections.
Rows group clauses only when they share an owner, expectation and disposition.
The expected positive and adverse results come from those contracts; tests and
receipts are then compared against them. No expectation is inferred merely from
a passing status or a stored accepted flag.

## Evidence keys and limits

- **F**: [T-200 activation review revision 12](https://ampcode.com/artifacts/t-200-activation-review-85914998-edab-4eda-aa08-cc4c8cdb2264),
  enabled acceptance sections and current bounded receipt. Exact activation
  `879f92195e3ff461a6417d80189f390a35916a2e`; implementation and registry above.
  Nine fresh ordinary automatic exports, E10 refusal, 17 live evidence/resource
  negatives, near matches, restored controls and three disposable withdrawal/
  invalidation handoffs. Independent bundle SHA256
  `19d2c3901d63ff7a5f7f563f948c29b246cfd5ea07ce74ebf20cf1ee26d889a5`.
  This is real finite learning evidence, not a protected study or precision estimate.
- **N**: [T-201 independent acceptance revision 4](https://ampcode.com/artifacts/t-201-independent-acceptance-b5d02a6d-93f6-4ded-911c-a1042d8a7853),
  [owner revision 23](https://ampcode.com/artifacts/t-201-native-acceptance-f604b9ba-c0a3-4197-b098-5aade5dfc59c)
  and [current native receipt](v050-t201-native-receipt.md). Executable baseline
  `f9c6a0a5957503e06e689afdb686218c0d142a53`, same binding. Nine native cards,
  two reviews/seven new; 44 independent public preview/handoff pairs; 14 tables
  across eight closed databases. Private bundle SHA256
  `50b84810c6a8651d2c6a26f72d482872a29699936f3b4b0e77c235d19986fe73`,
  manifest `5f2cc5b6d3c8fffe54d511bd4648e22744ae062f1cdfb381a52456f580198038`.
  This audit reads the reviewed receipts; it does not download/reinfer/import that
  private corpus or call moved stores fresh runs. Current main documents govern
  qualifications over the bundle's pre-correction documents.
- **D**: [T-202 drift audit](v050-t202-drift-audit.md) and
  [independent artifact revision 3](https://ampcode.com/artifacts/t-202-drift-audit-b2080461-f9b0-49a4-90d8-705d1bbc16c1).
  Five current-document corrections, no required product fix; 168 + 42 + 2
  focused engineering cases. Its README package-index regression and correction
  are separately recorded below, not relabelled as a successful original CI run.
- **R**: T-203 focused replay on the corrected base, enumerated below. Public CLI,
  reader, report and compatibility tests use synthetic data/authority or loopback
  where their fixtures say so. They prove engineering contracts only; none can
  replace F or N's finite real-resource/native positive lane.
- **R2**: focused existing-scenario replay on the same executable after review,
  listed in the checkpoint record below. It closes documentary trace gaps for
  drills, PPP, controlled families, presets, typed additions, final processing
  failure and shared-claim fan-out. No test was added or rewritten.
- **H**: historical task-local receipts identified in the reverse map. Their
  commands, candidate revisions, failures and limitations stay attached to those
  candidates; they are not current broad qualification. The historical receipt
  index below pins those records; a source test plus an aggregate historical
  suite is not claimed as a newly reconstructed per-scenario execution receipt.
  R/R2 provide current named scenario evidence where indicated. T-282's ten real CLTK
  replays preserved all 32 comparisons, all ten raw aggregate summaries remained
  incompatible, and ordinary export stayed zero before T-200. Reference resolution
  supports individual assertions without rewriting those raw observations.
- **P**: pending work owned by T-204 or blocked maintainer T-205. It is neither
  executed evidence nor a hidden completed prerequisite of T-203.

## Forward contract-to-delivery-to-evidence matrix

Each row supplies a positive and adverse oracle, delivery/evidence owner and
disposition. “Engineering” permits only the implemented control claim; broader
positive qualification is deferred by the December 4 amendment, not marked passed.

| ID / pinned spec clauses | Delivery and evidence owner | Independent expected positive / adverse result | Exact evidence and disposition |
| --- | --- | --- | --- |
| G1 Goals, lines 19–44: low-review use, optional review, compatibility | T-187–T-198; T-200/T-201 | Exact supported cards export without mandatory review; uncertainty stays out, not guessed or forced into user review | F/N real finite lane; R gate/batch/report controls. Broader yield/accuracy unqualified. |
| G2 Library, 47–105: translation-first forms and controlled families | T-188–T-191, T-234–T-237 | Applicable noun cases, verbs, agreement and four controlled families are representable; wrong government/agreement/sense withholds and ambiguity retains alternatives | R2 `test_public_controlled_families`, `test_public_wrong_construction_is_not_licensed`; H T-250 installed offline QA; D applicability audit. Engineering only outside F's three rule-only recipes. |
| G3 Library, 59–68, 107–116: production and opt-ins | T-191/T-259/T-267 | Explicit drills cover amās/amant, puellam/puellārum, bonam/bona without front leakage; unsupported target/tense or cue contradiction withholds; cloze opt-in independent | R2 `test_public_contrasting_drills_profile_preview_and_export` checks exact six answers, prompt and CSV in both languages; F amās/laudant/bonam and six nouns; N exact native fronts. Other contrasts are engineering coverage, not additional admitted identities. |
| G4 Library, 70–77, 118–124: PPP | T-188/T-191/T-235 | Confirmed PPP supports appropriate translation/recognition; supine/position/ending alone cannot establish role; absent/conflicting evidence withholds | R2 `test_ppp_default_automatic_and_independent_opt_ins`, `test_ppp_status_is_not_an_ending_or_position`, `test_ppp_recipe_opt_ins_are_independent`; H T-235 source-role controls. PPP automatic/native positive qualification deferred; F grants none. |
| G5 Library, 80–105: full output, suppression and batches | T-192 | More than 20 eligible items export by default; 10-sized batches exhaust 27 as 10/10/7 exactly once, stable order, no model calls just for batching; repeated receipt cannot advance | R `grammar_pipeline_test::test_full_output_and_receipt_bound_batches`: actual CSV contents/order and captured zero calls under synthetic authority. Not 27 real qualified Latin cards. |
| G6 Library, 126–149: rules own cue/quantity/forms | T-258/T-259, T-266/T-281 | laudant with laudā and amās retained; laudānt/substituted cue, unsupported breakdown and target override cannot pass; source untouched | F near-match and quantity refusals; R2 `form_additions_test::test_rule_only_forms_make_no_calls_and_keep_rule_forms_and_cues`; H T-281 independent checks; N exact quantities. No global macron stripping or segmentation authority. |
| G7 CLTK production, 151–228: actual presentation assertions | T-266/T-267/T-279 | Answer-only omits optional explanation without inventing it; supported-details checks all displayed claims; necessary caveats cannot be hidden to pass | F changed presentation/later assertion refusals; R2 `production_presentation_test::test_required_caveat_and_stale_version_cannot_disappear`; H T-269 and D complete-assertion trace. Supported-details finite learning authority not installed. |
| G8 CLTK, 230–296, 322–508: runtime, exact/normalized inputs, mapping, isolation | T-276–T-279; T-269 integration | Real supported ordinary Python resources, exact and analyzer-only normalized observations remain bound/aligned; missing/corrupt/unsafe resources or wrong mapping refuse; no egress | F real preflight/restored controls and N retained isolation receipts; H corrected T-269 `11e2b69`, T-277 resource/isolation checks. Synthetic CI and skipped stock-3.13 resource lanes are not real-runtime qualification. |
| G8d CLTK diagnostic, 347–368 | T-276 freeze, T-278 execution, T-269 integration | Freeze at most twelve documents/package, one default/one alternative, 24 total; retain failures, no reset/tuning; alternative needs strictly fewer disagreement/unknown positives, no new corroborated negatives/unavailability; ties/missing results retain default | H exact diagnostic manifest `fd7d116682ad7f92d920eb97b39c3a5b1a4ce45d202dbe90cb97c9bceeb9606c`, T-278 receipt lines 118–124. All 24 slots consumed; default D08 parent derivation crashed after analysis, no redispatch/rescore; remaining 16 resumed with repaired mapping. Both packages raw-corroborated negatives; default retained because default D08 result missing. Diagnostic incomplete result preserved, not a winning-package or learning qualification. |
| G9 Reference coverage, 510–613 | T-280/T-281/T-282; T-200 | Independently supported exact cells resolve disagreement without erasing alternatives; missing/conflicting quantity or changed reference cannot resolve | H T-282 `c39b85d` ten real replays; F nine admitted identities, magnīs withheld. Whole-card commitments, not answer strings, define membership. |
| G10 Adaptive chains, 615–780: typed roots and bounded roles | T-270–T-275 | Code prepares nested immutable tasks/options and maps typed answers; only useful permitted stages run; unknown IDs/identity overrides terminal; rule-only zero calls | R `adaptive_runtime_test::test_public_v4_run_sends_two_blind_stages_and_skips_rule_only_cards`; H corrected T-275 `d0710ca` plus diff `d874dfc7…`. Interpretation deliberately unused for all eleven recipes; no dormant third-stage promise. |
| G11 Adaptive blind isolation, 615–780; shared evidence 782–841 | T-189/T-241/T-271–T-273 | Actual checker input has original full applicable root/alternatives, not proposal/rationale/objections, protected answer or selected subset | R `providers_test::test_separate_proposal_and_blind_capture_do_not_share_the_proposed_answer`, `adaptive_runtime_test::test_counter_check_sees_only_the_root`; H T-275 contextual controls. Captured inputs, not endpoint independence alone. No hosted reliability inference. |
| A1 Shared evidence, 782–841: full-card independent support | T-187/T-188/T-190/T-226–T-238 | Complete supported card may qualify under current authority; agreement with open objection, missing evidence or unsupported explanation cannot; unrelated supported sibling survives | R entire `card_acceptance_test`, provider alternatives/objections control; F complete membership/refusal and live evidence controls. Models/confidence/schema validity are never linguistic authority. |
| A2 Shared evidence, 820–841: stale/current readers and origin | T-187/T-190/T-195 | Exact current bindings/versions/evidence permit reuse; altered source/checker/reference, forged accepted flags and withdrawn authority refuse; human authority remains distinct | F current/refusal/restored lanes; R card gate, installed checker and curated withdrawal tests; N public checker/policy handoffs. Bare readers supplied old Versions are not fresh-preflight proof. |
| A3 Typed additions, 843–902 | T-247/T-259/T-260 | Public nested additions round-trip with all checks regenerated; scalar/coerced nested data, copied cue/target override, missing or partial checks fail | R2 `form_additions_test::test_nested_additions_round_trip_into_unchanged_assertions`; R full-card current-assertion checks; H T-265 20 synthetic public scenarios; D complete-assertion audit. Later v4 supersedes old stringified model protocol without rewriting stored history. |
| A4 Whole-card human review, 843–902 | T-261 | Real authorized exact-card attestation plus all bound checks can export that card alone; partial, stale, nonhuman, tampered or curated substitution refuses; development custody never exports | R `pipeline_human_review_test::test_development_custody_run_stays_unexportable_after_review`, A1 synthetic authority separation; N actual missing-attestation refusal. Positive human native qualification unavailable/deferred; no agent approval manufactured. |
| A5 Installed lifecycle, 904–915, 1331–1338 | T-195/T-201 | Invalidation names previous identities/reasons and gives not-applied manual/retained-field handoff; omission is not deletion/badge retirement; no scheduling mutation | N genuine checker-byte change, disposable withdrawal, manual neutral answers/restoration and omission; R installed checker/corrupt-history and curated stale receipt controls. Historical withdrawal bytes remain unavailable; retained follow-up proves refusal, not repaired custody. |
| O1 Orchestration, 917–951, 1103–1114 | T-193/T-194/T-273/T-274 | Inspectable run/stage/resume works and unchanged completed work reused; changed input/checker invalidates only applicable work, interruption/unknown explicit and non-restarting | R offline stages/replay and adaptive unknown/interrupted controls; R2 `adaptive_runtime_test::test_exact_completed_stage_is_reused_without_charge`; H T-250/T-275 installed and changed-source scenarios. Only synthetic loopback endpoint calls in this audit, no hosted inference. |
| O2 Provider boundary, 917–951, 1103–1114 | T-189/T-230–T-232/T-263 | Exact scoped permission/configured endpoint and durable budgets precede hosted send; no permission/credentials, wrong destination, cancellation, exhaustion, tools or fallback never silently sends | D permission/budget audit and H T-263 approved offline Agent slice; R no-network export and blind controls. Historical MiniMax/runtime qualification does not survive changed protocol; broader hosted positive qualification deferred. |
| O3 Hosted migration and attempts, 953–1101 | T-242/T-244–T-249/T-256/T-262/T-263/T-273 | Agent owns typed mapping/correction within two correction outputs and durable limits; safety/domain/unknown stops terminal, no answer shopping, stale protocol cannot resume | R2 `test_public_pipeline_agent_corrects_each_role_independently`, `test_public_pipeline_agent_stops_a_proposal_chain`; H T-263 revision-3 approved migration and corrected T-275; R unknown interruption boundary. Loopback engineering only; model reliability improvement and optional old/new comparison not evaluated. |
| O4 Processing versus selection, 917–951, 1116–1157 | T-192/T-193/T-194 | Processing ceiling leaves unprocessed work deferred, output ceiling leaves accepted work unselected; raising ceiling resumes without duplicate accepted IDs or rechecking valid work solely for batching | R `test_processing_limit_precedes_output_limit_and_resumes`, `test_pipeline_report_partial_resume_keeps_accepted_and_deferred_distinct`. Explicit counts in outcome ledger below. |
| O5 All outcomes and reports, 1116–1157 | T-194/T-260/T-274 | Separate not-generated, deferred, withheld, failed, accepted-unselected, exported; distinguish source/stage/claim/candidate/card counts and provider outage from linguistic rejection; paired JSON/Markdown digest and inert prose | R versioned yield/partial resume; R2 final processing-failure and one-failed-claim/two-cards nodes, `pipeline_review_test::test_mixed_run_writes_matching_inert_review`; `adaptive_report_test` only classifies stages, prerequisite only proves deferred. H T-260 stale-pair controls; D stored-byte reconciliation. |
| P1 Native evidence/presentation, 1159–1177, 1346–1354 | T-198/T-225/T-201 | Evidence only on answer, collapsed initially, independent human/automatic labels and non-color cues; focus/Space/Enter toggle without grading; theme never changes Latin/identity | N inspected light/dark front/collapsed/expanded and pointer/keyboard states; H T-225 original failing real reviewer and corrected native controls. Card remains light inside dark Anki. Media inspected as frames; no automated temporal verdict. |
| P2 Mixed sibling status, tags and theme invalidation | T-190/T-195/T-198/T-201 | Each sibling retains own status; whole-note tags cannot imply human review; theme changes may invalidate rendered approval, not rule truth/identity; personal fields/tags protected | R full card gate/withdrawal controls and H T-198/T-225; N complete field/tag mapping. Genuine same-note eligible sibling and native human sibling presentation unavailable/deferred, not inferred from nine separate notes. |
| C1 Curated intake, 1179–1210 | T-196 | Versioned citation/provenance and separate rule/mnemonic approvals; generic automatic/human approval cannot substitute; rule-only needs no mnemonic, no automatic mnemonic acceptance | H T-196 synthetic CLI intake/history controls; R curated exact-approvals and card generic-human refusal. N missing approval refusal only; real positive curated qualification deferred. |
| C2 Curated rendered recipes, 1212–1245, 1288–1338 | T-197 | Explicit formation recall/component explanation (imperfect/amābās and nominal contrast), cited answer, no leakage; both rule and actual rendered approvals required, uncertain components withheld | R2 `curated_cards_test::test_distinct_recipes_rule_only_approval_and_exact_rerun`, `test_exact_content_and_presentation_invalidation`; R exact-approvals node. Illustrations are illustrative constraints, not all approved exported cards. No fabricated real approval. |
| C3 Preset/language/defaults, 1247–1286 | T-191/T-197 | grammar-study save/reload/override preserves effective choices, language, identities and independent opt-ins; no cloze/default change, duplicate or invented filler to increase yield | R2 `curated_cards_test::test_saved_grammar_study_integrates_production_without_approval_substitution`, `test_english_rule_only_export_does_not_require_or_borrow_a_mnemonic`, PPP opt-in nodes; D defaults audit. German finite native positive only; wider positives engineering, not linguistic/native qualification. |
| C4 Mnemonic edit/withdrawal, 1247–1286 | T-196/T-197/T-195 | Language-specific approval gates only displayed mnemonic; edit/withdrawal invalidates affected mnemonic-bearing cards, not unchanged rule-only/other-language approval; history cannot roll back | R mnemonic-edit receipt and withdrawal-history tests. Synthetic approvals only; no real mnemonic reliability claim or collection-level remote revocation guarantee. |
| B1 Bounded amendment, 1358–1390 | T-200/T-201 | Exact E01–E09 real ordinary cards eligible with whole source/objective/presentation/assertions; E10, outside cohort, changed cue/source/quantity/target/presentation refused; zero positives fails | F nine fresh positives/E10/refusals and N exact CSV/native matches. No recipe/deck-wide or surface-string authority. |
| B2 Exact binding/review/custody, 1392–1422 | T-200; T-204 final check | Implemented-contract Opus review, green activation CI, coordinator exact binding and independent positive/refusal checks precede activation; later executable/reference changes invalidate; no development-store conversion/private field-hash disclosure | F review/binding/CI/independent installed QA; recomputed current implementation/registry above; R development-custody refusal. T-204 still owes final fresh ordinary export; this audit cannot rebind. |
| B3 Finite native/preservation, 1434–1448, 1618–1631 | T-201 | Genuine native imports/updates/manual handoff preserve card/revlog/identity/layout/deck/personal/tag values; absent human/curated approval refuses | N eight closed DBs, all 14 tables, actual omissions change no table. Only notes.mod/usn and col.mod bookkeeping differ on other transitions. No scheduled-personal/sync/mobile claim. |
| B4 Deferred qualifications, 1450–1526 | T-185/T-200; future separately authorized owner | Broader study/judges/precision/hosted-English-phrase and curated/human positives stay unqualified; exposed data not holdout, zero accepted not precision; failures retained | F/N limitations; H T-185 failed study, T-254/T-255 malformed/unknown development outcomes, T-265 waiver. Approved finite deferral, not a release blocker demanding a new study or a retroactive pass. |
| K1 Compatibility and strict historical formats, 19–31, 820–827, 1588–1608 | T-187/T-199; package integrators/T-204 | v0.4 German bytes and historical sidecars/readers/custody remain unchanged; no silent migrations/old-human reinterpretation/template replacement or approval transfer | R both E2E golden modules, including v1 sidecar equality; D reader/schema audit; F v1 bootstrap/policy readability. No golden recapture. |
| K2 Design isolation and resource/data rights, 1546–1586 | T-184–T-186/T-246/T-258/T-270/T-276/T-280 | Approved exact design revisions precede consumers; engineering permission not judge/data/publication authority; private sources, rights, historical failures and exhausted budgets preserved | Actual task amendments/revisions in reverse map; F/N private custody commitments only. No new source acquisition/provider permission inferred. |
| K3 Final integration/audits/readiness, 1588–1655 | T-202/T-203/T-204/T-205 | Drift then semantic mapping, candidate-bound final chain/CI/build/install/fresh export/QA/demo and readiness acceptance; missing finite proof blocks; separate publication approval | D plus this audit; P T-204 combined Ruff→mypy→full pytest, exact-head CI, install smoke/final export/adversarial QA/German demo; T-205 blocked. No duplicate full suite here. |
| X1 Reviewed syntax roles, 1340–1344; exclusions 1795–1806 | Later v0.5.5, T-229 design only | Original-corpus syntax/construction discovery and coloring not v0.5.0; arbitrary-Latin authoritative parsing/zero-error/exhaustive grammar never inferred | Spec and inactive task-body inspection; Taskrail's uncovered syntax heading is deliberate scope, not an implemented capability or a new prerequisite. No activation. |
| X2 Confidence/mnemonics/review exclusions, 1770–1793, 1795–1806 | T-187/T-190/T-196/T-198/T-200 | No confidence-only acceptance/probability badges, automatic mnemonic approval or mandatory review of otherwise eligible material; uncertainty may reduce yield | F/N automatic labels/withholding; R gate/curated controls; D metadata audit. Nine finite cards are not 9/10 precision. |
| X3 Network/tooling/integration exclusions, 1795–1806 | T-189/T-193/T-195/T-199/T-201 | No silent hosted processing/unbounded retry/fallback, portable bundle/general lock or GUI grammar editor; direct Anki integration not required | R captured no-network and unknown-stop controls; D CLI registry. Native bench bridge is trusted disposable test tooling, not a shipped read-only boundary, GUI feature or direct lifecycle authority. |

## Outcome and deferred-resume ledger

These are separate observable states, not synonyms for rejected Latin. Test names
are under `tests/integration/grammar_pipeline_test.py` unless stated otherwise.

| Required state | Discriminating scenario and expected result | Executed evidence / owner |
| --- | --- | --- |
| Not generated | No applicable recipe/pattern produces no card, retaining source accounting | R `test_versioned_pipeline_outcomes_and_readable_yield`; T-191/T-194 |
| Not processed/deferred | Two of six source units attempted leaves four deferred without card/candidate IDs; after raising ceiling six attempted, zero deferred | R `test_pipeline_report_partial_resume_keeps_accepted_and_deferred_distinct`; T-192/T-193/T-194 |
| Withheld | Six generated candidates/cards under bootstrap have policy_not_enabled, not six missing outputs; unsupported assertion/objection also withholds affected card | R versioned-yield and card-gate module; F E10/real negatives; T-190/T-194 |
| Admission deferred | Missing token bound gives deferred/missing_token_bound, zero calls, incomplete, not linguistic rejection | R `test_pipeline_report_provider_prerequisite_is_not_linguistic_rejection`; T-194 |
| Processing failed | A dispatched HTTP503 yields actual card outcome processing_failed and incomplete work, not withheld Latin; corrupt stage resume does not dispatch again | R2 `test_pipeline_report_processing_failures_and_secret_redaction`; T-194 |
| Stage classification | Malformed/budget/resource/unknown/abstained/zero-call states retain distinct actionable labels; these are not all processing_failed | R 21 `adaptive_report_test` cases; T-274 |
| One claim affects multiple cards | One contradicted source claim withholds two cards, retains objection/alternative, while four unaffected cards stay selected; do not report two failed claims | R2 `test_pipeline_report_one_failed_claim_withholds_multiple_cards`: failed_claims=1, cards_affected_by_failed_claims=2, selected_cards=4; T-194 |
| Accepted but unselected | Two processed candidates with output limit one produce exported and accepted_unselected, not a false processing failure | R partial-resume and full-batch tests; synthetic authority; T-192/T-194 |
| Accepted/exported | 27 eligible synthetic cards export by default, or 10/10/7 receipt batches without duplicates or transport sends; real finite cohort exports nine | R full-output test; F/N real nine only; T-192/T-200/T-201 |
| Raised processing ceiling and reuse | 27 source units, ceiling 11/output override 7 gives 7 exported/4 unselected/16 deferred. Raise ceiling: new 16 untested become withheld, not rejected; after proving them, remaining 18 export with no earlier-card duplicates and previous analysis bytes unchanged | R `test_processing_limit_precedes_output_limit_and_resumes`; T-192/T-193 |
| Unknown/interrupted | Unknown/in-flight route never silently restarts or refunds; completed exact work remains reusable | R adaptive unknown/interrupted controls; H T-193/T-263/T-275; T-273 |

## Reverse delivery-to-contract map

The full task bodies give the following primary justifications. Ranges enumerate
every task, including engineering support and historical experiments, rather than
claiming that every task is independent linguistic evidence. The forward IDs above
are the reverse destinations; a task's structural anchor alone is insufficient.

| Tasks | Actual delivery and justified forward rows |
| --- | --- |
| T-179; T-184/T-185/T-186 | Planning split; contract draft, evaluation method and exact engineering approval: K2/B4. T-185 later design-only completion does not erase failed studies; T-186 approval of `568f02cf…` did not enable policies. |
| T-187/T-188/T-189/T-190 | Decisions/reuse, rules/library applicability, providers/blind checking and full-card gates: A1/A2/G2/G4/G11/O2/K1. |
| T-191/T-192/T-193/T-194/T-195 | Recipes, selection/batches, stage/resume, outcomes and installed receipts: G2–G6/O1/O4/O5/A5. |
| T-196/T-197/T-198/T-199 | Curated intake/rendered export, evidence/theme presentation and runnable docs: C1–C4/P1/P2/K1/X3. Synthetic approval checks do not supply a real reviewed card. |
| T-200/T-201/T-202/T-203/T-204/T-205 | Finite authority, native acceptance, drift, semantic map, readiness and blocked publication: B1–B4/K3. Each is a different gate; later pending gates are not audit passes. |
| T-225 | Native disclosure keys originally graded/advanced the card; focused fix and real native regression evidence: P1/P2. Test UI is not a new GUI editor. |
| T-226/T-227/T-228 | Source-role grammar, semantic proof and acceptance-reader verification: A1/A2/G4. Finite source support, not arbitrary Latin truth. |
| T-229 | Reading-support design explicitly belongs to inactive v0.5.5: X1. This is the identified off-spec reverse-map case, not justification to include it in v0.5.0 delivery or activate it. |
| T-230/T-231/T-232/T-233 | Offline accounting, bounded MiniMax accounting qualification, opt-in estimated accounting, producer inventory: O2/O3/A1. Accounting qualification is not current linguistic authority; migration invalidates old runtime qualification. |
| T-234/T-235/T-236/T-237/T-238 | Morphology applicability, segmentation/PPP, lexical construction, meaning and isolated research classification: G2/G4/A1/A2. Research classifications never become learning acceptance by renaming custody. |
| T-239/T-240 | Validation performance and redundant test reduction: engineering support for A1/K3, not new product scope or independent acceptance. T-240 disclosed reduced individual pins; no blanket test-effectiveness claim follows. |
| T-241/T-242/T-243/T-244/T-245 | Trial-driven whole-card task alignment, structured output, real-error refusal, capacity and stale-stage fixes: G11/A1/O2/O3. T-243 wrong/correct Latin controls remain withheld without qualified whole-card support. |
| T-246/T-247/T-248/T-249/T-250/T-251 | Post-trial decisions, per-card contract, deadline diagnosis, migration feasibility, installed acceptance and correction: K2/A3/O1/O3. T-249 builder-only deferral is historical after T-263's separately approved full migration. T-250 first candidates failed before corrected installed QA; synthetic loopback is not hosted quality. |
| T-252/T-253 | Same-entry/source and repeated/equal-length context evidence dedup fixes after T-250 failures: G2/G11/O1/A1. Preserve required evidence and strict validation, not scope expansion. |
| T-254/T-255 | Authorized ten-card MiniMax replay and Go comparison: B4/O3/K2 historical development. T-254 twelve calls ended with two unresolved pairs, seven malformed proposals and an abandoned unknown with full reservation; T-255 sixteen calls/ten strict-valid outputs yielded no accepted/exported cards. Not protected holdout or current model comparison proof. |
| T-256/T-257 | Bounded transient retries and prompt simplification: O2/O3/G11. No SDK hidden retry, unknown redispatch or measured reliability improvement; later typed/adaptive protocols supersede stringified task shapes. |
| T-258/T-259/T-260/T-261 | Rules-first freeze, typed additions, new-claim/review routing and exact-card human review: G6/A3/A4/O5/K2. |
| T-262/T-263/T-264/T-265 | Migration feasibility, approved Agent ownership, risk-based test consolidation and integration/development replay: O3/K3. T-263 revision-3 approval supersedes builder-only latch; T-265 initially failed billing prerequisite, later checkpoint-only waiver did not retroactively prove compliance or authorize further calls. |
| T-266/T-267/T-268/T-269 | CLTK integration, presentation, exception-focused review and corrected real-resource integration: G6–G8/P1/O5. First T-269 real-runtime failure stays failed; corrected `11e2b69` accepted later, E11 not attainable, no human-positive qualification. |
| T-270/T-271/T-272/T-273/T-274/T-275 | Adaptive freeze, typed answers, contextual preparation, durable execution, provenance and integration: G10/G11/O1–O5/K2. Corrected T-275 candidate supersedes earlier faulty one; real reference-solved zero-call phrase remains unreachable, optional reliability comparison unrun. |
| T-276/T-277/T-278/T-279 | Execution-v2 freeze, Linux isolation, exact/normalized mapped observations and independent resolution: G8/G9/K2. Matching run-directory fingerprints are not authentication against an adversary able to fabricate the directory. |
| T-280/T-281/T-282 | Evidence freeze, finite reference adoption and combined real-resource checkpoint: G9/B1/K2/K3. `c39b85d` plus final 4,488 passed/29 skipped is engineering history; its synthetic positive/ordinary zero-export cannot substitute for F. |

No inspected active-scope task requires an excluded new product capability.
Performance/test-consolidation and bounded diagnostics are support work, not
independent release features; G8d still maps the diagnostic's binding contract and
incomplete result. The off-spec T-229 and other inactive-spec tasks are
excluded from v0.5.0 acceptance. `taskrail coverage` names active v0.5.0 and reports
87.5% (7/8), reviewed-syntax-roles uncovered and 15 off-spec tasks: T-128,
T-206–T-217, T-220 and T-229. T-207 remains blocked later scope. These structural
signals neither prove acceptance nor justify advancing a later spec.

## Historical receipt index

These full commits pin the actual `planning/tasks/T-<id>-*.md` receipt bodies,
including their recorded commands, dates and candidate/diff identities. A receipt
commit is not necessarily its tested executable candidate; the latter is the
candidate named inside the body. All are ancestors of this audit's base. H means
inherited recorded evidence, not a rerun or independently reconstructed raw log.
R2 now supplies current exact-node execution for G2–G4, G6/G7, A3, O1/O3/O5 and
C2/C3 instead of relying on generic historical suite counts for those scenarios.

| Receipt task | Immutable receipt commit | Relevant scenario and qualification / forward rows |
| --- | --- | --- |
| T-188 | `0a0c9ab1f6cf95c6b60f756e6907191d5fbf2fb9` | Rules/library applicability; 3449/7 final chain, not resource-positive or empirical acceptance: G2/G4 |
| T-191 | `0a1f510b57c41e5d7d3f0ecadde43c64049bcdcc` | 2026-11-18T15:08:03Z, 3592/7 aggregate; historical receipt did not identify each drill node. R2 now executes the named contrasts/PPP controls: G2–G4 |
| T-193 | `8b316d60f498ee5a8a09b2e91768892eceec53ab` | 17 focused orchestration controls, durable unknown/resume and offline/HTTP scenarios, 3624/7 final chain; token-accounting prerequisite retained: O1/O5 |
| T-196 | `765c2946810cf869afbeaedfbc9b55a2149a4e22` | 10 synthetic manual CLI intake/history probes and 3722/7 final chain; no real human/curated authority: C1 |
| T-197 | `5c04874c01905b44b5e732dc9c6e0dec5e9bb29a` | Patch commitment `4edb5548…`, 3762/7 and 42 public subprocesses; R2 supplies exact recipe/preset nodes, no real reviewed-card qualification: C2/C3 |
| T-198 | `18b434a74f475b19ec75f928bd1644570fae2ae8` | Evidence/tag/theme engineering, 3774/7; later real keyboard defect and repair remain T-225, not hidden by this pass: P1/P2 |
| T-225 | `514ed677fd205e5611263177871a8c83a710a837` | Actual native focused Space/Enter grading failure, corrected native/neighbor controls and 3776/7; current N corroborates bounded German behavior: P1/P2 |
| T-235 | `c7fa0a4d4583e4f257ec5d017387ef273c81b545` | Source-bound segmentation/PPP role and negative evidence, 3951/7; not suffix-wide authority: G4/A1 |
| T-243 | `46f1a7163597a4f9c83997e72f2a6704fd26fa1d` | Six actual source-bound wrong/correct-Latin offline controls, 4020/7; no enabled whole-card authority: A1 |
| T-249 | `32f1af090dd754a97c81d36bbce833ee45f9e033` | Offline feasibility and builder-only deferral, later superseded by separately approved T-263: O3/K2 |
| T-250 | `8b5700855b6bb85c8872a7a0898ed2b6b6ee6f7d` | Corrected round-three installed candidate `c3a352342de2083adc9ed17d06ac466c9f4f1463`; 4054/7, explicit reused round-two scenarios; earlier duplicate-evidence failures retained: G2/O1 |
| T-259 | `f2fb362beb501ae4afcfeec6229a7c636f49798a` | Typed form additions/red-green; current R2 exact nested/cue scenarios, not model reliability: A3/G6 |
| T-260 | `01aa1c0f580a926023f76b4a879b17e94bb3a32e` | Inert paired review report and stale-pair/publication controls; current R2 mixed report-node checks: O5 |
| T-263 | `2b8dbe196bd5f80c56cf4a4cb4ea96b33624b1db` | Revision-3 approved Agent vertical/final slice, route/permission/ledger checks; current R2 correction/stop nodes use loopback, not hosted qualification: O2/O3 |
| T-265 | `ef1f626ee6f999c24cb0ff595bc635739c6fed53` | Candidate `d8b7ad0`, 4122/7 and 20 synthetic public CLI scenarios; actual development replay withheld all 16 cards, later checkpoint-only billing waiver: A3/B4 |
| T-267 | `1fd4c4a4d3a24b109111866ce02f003c9e546d80` | Versioned form presentation/assertions; R2 caveat/version negative refresh: G7 |
| T-269 | `183ee87b0b389c7bf62e944be8d7b8806b4905e9` | Failed `e249f243` real CLTK despite 4175/7; corrected `11e2b69` accepted with real execution-v2, E11 not attainable: G7/G8/G8d |
| T-275 | `1a9b96fc30b2a3f8134dc3a348f0d27b94844d20` | Corrected `d0710ca` plus source/test diff `d874dfc7…`, 4467/29; contextual/isolation public journeys, synthetic non-learning eligibility and unrun optional comparison: G10/G11/O1/O3 |
| T-276 | `8b3f0c1983e24f2c77602046e88684a5b6290c14` | Contract freeze SHA256 `2ec6556713d4234c2f54cfa776ebbe23995919de21b8183b52fcfb18aae82675`; manifest/budget/selection before execution: G8d/K2 |
| T-277 | `c6220727100c1d9f5a70d1b9867da240d91326f5` | Final runtime receipt `9d2821f5e71f73d433a3635ef2847fad75579c9a93717ac3fefcabfdf059c795`; 133 real 3.14 checks, 82/22 resource skips on 3.13 not stock-3.13 resource acceptance: G8 |
| T-278 | `9da5d66babe8be85636f8891df1f8ef274854cb4` | Lines 118–124 exact 24-slot diagnostic and D08 failure/default-retention; later mapping-provenance corrections recorded separately, budget not reset: G8d |
| T-280 | `1ffa61515d7a6a96abc76d38a7d7973c949949ff` | Independent evidence/contract freeze, nonempty supported subset and conflicting E10, not policy enablement: G9/K2 |
| T-281 | `ddc0740598b37cddf3bd085a5f2f9b42685a6a0b` | Finite E01–E08 adoption/137 focused checks; integration pending until T-282: G6/G9 |
| T-282 | `70716b2f7d23815ff7db4871c72aaa8fcd7446bc` | Candidate `c39b85d`, 4488/29; ten real CLTK runs, E01–E09 checks supported/E10 unresolved, all ordinary exports zero before F: G9/B1 |

## Gaps, dispositions and remaining owners

| Item | Impact and disposition | Owner / closure condition |
| --- | --- | --- |
| Missing finite-card/native positive would be blocking | Not replaced with synthetic passes: F/N supply actual nine-card ordinary/native lane on the unchanged implementation/authority | T-204 must still verify final digest and fresh ordinary export; executable changes reopen affected binding/acceptance/audits |
| Broader protected study, judge/precision, English/hosted/phrase/curated/human positives | Approved December 4 deferral, not passed and not new user homework; all outside-cohort automatic authority remains disabled | Future separately approved qualification, not a T-203 expansion |
| Genuine source-error and same-note eligible-sibling native cells; human sibling native presentation | Unavailable/deferred under the finite T-201 disposition. Reader/source negatives and synthetic sibling controls cannot be relabelled as native positives | Explicit limitation in T-204; new claim would require actual affected native evidence |
| Historical withdrawn-registry full bytes missing | Custody gap remains. Full retained follow-up plus independent refusal/handoff and actual native neutral images support bounded lane only | N qualification retained; never claim recovered historical bytes |
| Native preservation/media limits | All card/revlog/layout/deck/personal/tag values preserved; notes.mod/usn and col.mod bookkeeping differ. Omission changes no table. Frames inspected; temporal service unavailable; native bridge trusted and WebEngine --no-sandbox | Keep exact qualifications; no whole-DB byte identity, automated temporal verdict, secure bridge or personal/sync/mobile assurance |
| T-202 README package-index regression at dc1595b | Both Python unit jobs failed due to relative receipt links. T-202 owner fixed exactly two links at 46ae1ec and documented root cause; no product/authority delta | R replays seven packaging/install-doc cases on corrected base. Original CI stays failed; corrected-head CI tracked separately, never inherited green |
| T-203 first review found diagnostic, historical traceability and outcome/count mapping gaps | G8d records the 24-slot D08 failure and default selection; exact receipt index plus R2 replace overbroad H inheritance; ledger separates deferred admission, final processing_failed and one-claim/two-card counts | Documentary correction round 1; no product defect, new tests, diagnostic rerun or wider qualification campaign |
| No confirmed new release-impacting product gap in this audit | Documentation-only mapping; no code, reference, authority or spec repair/rebinding performed | Report any subsequently confirmed defect to coordinator before touching frozen candidate |
| Final readiness work remains | Full ordered chain, exact-head CI, build/install/CLI smoke, fresh ordinary export, bounded adversarial QA, final German native demo/video, changelog/version/runbook and maintainer acceptance are not this audit's evidence | T-204; publication T-205 separately blocked, no successor selected |

## Focused replay and checkpoint record

T-203 uses the named T-200–T-204 focused-worker exception. No tests were added,
removed or weakened, and no full suite, live CLTK inference, hosted call, native
import or linguistic judgment campaign ran here. Runtime TDD is inapplicable to
this documentation-only matrix; replay tests assess its contract/evidence claims.

The focused command names the selected nodes in `tests/unit/{packaging_metadata,
install_docs,adaptive_report}_test.py`, the grammar, card acceptance, providers,
adaptive runtime, curated cards and human-review nodes cited in R above, and both
`tests/e2e/{claim,legacy}_goldens_test.py` modules. On CPython 3.14.7 the replay
reported **79 passed, no skips, one upstream anyio pytest deprecation warning in
372.10 seconds**. This includes the seven affected packaging/install-doc cases
on the corrected base and unchanged v0.4/claim goldens. T-204 owns final combined
validation; this result is not the baseline 4,488-case suite rerun.

Exact replay command (the full raw output is retained privately):

```sh
uv run pytest -v \
  tests/unit/packaging_metadata_test.py tests/unit/install_docs_test.py \
  tests/unit/adaptive_report_test.py \
  tests/integration/grammar_pipeline_test.py::test_full_output_and_receipt_bound_batches \
  tests/integration/grammar_pipeline_test.py::test_processing_limit_precedes_output_limit_and_resumes \
  tests/integration/grammar_pipeline_test.py::test_pipeline_report_partial_resume_keeps_accepted_and_deferred_distinct \
  tests/integration/grammar_pipeline_test.py::test_pipeline_report_provider_prerequisite_is_not_linguistic_rejection \
  tests/integration/grammar_pipeline_test.py::test_versioned_pipeline_outcomes_and_readable_yield \
  tests/integration/grammar_pipeline_test.py::test_orchestrated_offline_stages_and_replay \
  tests/integration/grammar_pipeline_test.py::test_installed_checker_change_covers_all_batches_and_corrupt_history_blocks \
  tests/integration/card_acceptance_test.py \
  tests/integration/providers_test.py::test_separate_proposal_and_blind_capture_do_not_share_the_proposed_answer \
  tests/integration/providers_test.py::test_alternatives_and_objections_are_preserved_not_voted_away \
  tests/integration/providers_test.py::test_offline_public_validate_preview_export_no_network \
  tests/integration/adaptive_runtime_test.py::test_counter_check_sees_only_the_root \
  tests/integration/adaptive_runtime_test.py::test_public_v4_run_sends_two_blind_stages_and_skips_rule_only_cards \
  tests/integration/adaptive_runtime_test.py::test_unknown_or_interrupted_stops_the_route_and_never_restarts \
  tests/integration/curated_cards_test.py::test_export_requires_both_exact_approvals \
  tests/integration/curated_cards_test.py::test_mnemonic_edit_preserves_rule_only_cards_and_receipts_withhold_stale_rows \
  tests/integration/curated_cards_test.py::test_mnemonic_withdrawal_history_cannot_be_rolled_back \
  tests/integration/pipeline_human_review_test.py::test_development_custody_run_stays_unexportable_after_review \
  tests/e2e/claim_goldens_test.py tests/e2e/legacy_goldens_test.py
```

After independent review, R2 on the same base/unchanged executable reported
**46 passed, no skips, one identical upstream warning in 128.19 seconds**.
This is additional focused evidence, not a reclassification of the first 79 cases.
Both commands name disjoint collected nodes. Exact R2 command:

```sh
uv run pytest -v \
  tests/integration/grammar_pipeline_test.py::test_pipeline_report_processing_failures_and_secret_redaction \
  tests/integration/grammar_pipeline_test.py::test_pipeline_report_one_failed_claim_withholds_multiple_cards \
  tests/integration/grammar_pipeline_test.py::test_public_controlled_families \
  tests/integration/grammar_pipeline_test.py::test_public_wrong_construction_is_not_licensed \
  tests/integration/grammar_pipeline_test.py::test_public_contrasting_drills_profile_preview_and_export \
  tests/integration/grammar_pipeline_test.py::test_ppp_default_automatic_and_independent_opt_ins \
  tests/integration/grammar_pipeline_test.py::test_ppp_status_is_not_an_ending_or_position \
  tests/integration/grammar_pipeline_test.py::test_ppp_recipe_opt_ins_are_independent \
  tests/integration/curated_cards_test.py::test_saved_grammar_study_integrates_production_without_approval_substitution \
  tests/integration/curated_cards_test.py::test_english_rule_only_export_does_not_require_or_borrow_a_mnemonic \
  tests/integration/curated_cards_test.py::test_distinct_recipes_rule_only_approval_and_exact_rerun \
  tests/integration/curated_cards_test.py::test_exact_content_and_presentation_invalidation \
  tests/integration/form_additions_test.py::test_nested_additions_round_trip_into_unchanged_assertions \
  tests/integration/form_additions_test.py::test_rule_only_forms_make_no_calls_and_keep_rule_forms_and_cues \
  tests/integration/production_presentation_test.py::test_required_caveat_and_stale_version_cannot_disappear \
  tests/integration/pipeline_review_test.py::test_mixed_run_writes_matching_inert_review \
  tests/integration/grammar_pipeline_test.py::test_public_pipeline_agent_corrects_each_role_independently \
  tests/integration/grammar_pipeline_test.py::test_public_pipeline_agent_stops_a_proposal_chain \
  tests/integration/adaptive_runtime_test.py::test_exact_completed_stage_is_reused_without_charge
```

## Independent review and checkpoint state

Dedicated simplifier passes on the original and corrected audit made no edits.
Medium-risk conventional review used separate general and evidence/prose reviewers,
then one fresh adversarial verifier. The verifier upheld the four documentary
findings and the resulting incomplete-mapping conclusion for the original draft;
it did not find a product defect or overturn approved broader deferrals.

Correction round 1 resolved the diagnostic omission, historical traceability,
final processing-failure evidence and shared-claim/card-count mapping. The review
coordinator independently checked each disposition against source and both raw
logs, verified zero overlapping passed nodes, and accepted the scoped corrections
with no unresolved finding. It checked all 24 indexed receipt commits for task-file
presence and ancestry, not every historical raw runtime log. One full challenge
round was consumed; one materially-new targeted follow-up remains unused. No
fresh broad campaign or nested fan-out is claimed for disposition verification.

Reviewed content identity before this process-only receipt:
audit SHA256 `04d3316c112eab0c328537b17bce9c07177f8a8d9f7c20e0c064ce8d85510ea4`;
task SHA256 `17ac66e5193acfa6b4e40ff9f77e2d62292492ab7abe02999f79a4a0d5e49e6f`;
generated STATE SHA256 `0ad72cad2365bb7af235288d1bac3c7f3ca39c7e78bdaf645941c9bebc4d2bf2`.
Raw R log SHA256 `0b4c37c33f737614ef4d71b4fc0992580e66ef4d39b6d02060894ac813bad3d8`;
R2 log SHA256 `8f8f0dfd2b39466257fb98ad42f2af87f92ca5e37a887ed01efd2fa3eb2bdfd6`.
Later process/lifecycle metadata does not refresh product qualification.

Whitespace checks (including the untracked audit) and Taskrail validation passed;
coverage remains the structural signal described above. No code comments were
added, so comment-hygiene has no applicable scope; the optional helper is absent.
No mutation run applies because no tests changed. Corrected-base Build
47407088030 was still in progress at this checkpoint; no green runtime claim.
T-203 remains in progress pending coordinator acceptance before verify/complete/
commit/push. No successor or publication gate was selected or changed.

### Coordinator acceptance

The coordinator accepted artifact revision 1 and exact three-file checkpoint patch
SHA256 `d9cccc2d913928b6b8efb711aef1851bbc9622ef05a3fd983bad7b847e49c573`
on base `46ae1ec3216367f136980c226840384944f047a5` before lifecycle/delivery.
The acceptance covers this documentation-only semantic checkpoint and all four
resolved findings, not T-204 readiness, new product authority or publication.
The coordinator authorized final documentation/Taskrail checks, supported T-203
verification/completion and focused hooked delivery to origin/main. The preceding
pending-state paragraph records the pre-acceptance checkpoint, not a current hold.
T-204's final ordered chain, install smoke, fresh ordinary export, adversarial QA,
German demo and readiness remain pending; all F/N qualifications remain intact.

Final affected packaging/installation-document contracts passed **7 cases, no skips,
in 0.06 seconds**, with the same upstream anyio warning. Final Taskrail validation
and whitespace checks passed. Supported Taskrail verification passed and T-203
completed at **2026-12-04T19:50:28Z**. These lifecycle facts supersede the earlier
pending state without changing the reviewed semantic conclusions. Generated STATE
has no current task; its advisory blocker selector is not permission to unblock
T-207 or select a successor. This task performed neither action.
