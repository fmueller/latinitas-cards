---
id: T-277-support-ordinary-python-cltk-with-verified-linux
title: Support ordinary Python CLTK with verified Linux isolation
status: completed
priority: high
spec_ref: specs/v0.5.0.md#cltk-input-and-evidence-resolution
dependencies:
    - T-276-freeze-cltk-input-resolution-contracts-and-bounded
updated_at: "2026-12-02T04:31:12Z"
---

# T-277-support-ordinary-python-cltk-with-verified-linux Support ordinary Python CLTK with verified Linux isolation

## Description

Implement the frozen execution-v2 ordinary-Python isolation boundary in the existing worker.
Do not change historical execution-v1 behavior or use dependency/CLTK patches.

## Acceptance

- Permit and separately record local socket creation/bounded loopback capability binds;
  deny TCP connect, UDP sends, DNS, HTTP/download and provider attempts, including loopback
  communication. Start audit instrumentation before optional imports; never hide/reset events.
- Apply the frozen OS/process external-egress boundary around actual worker/native/child
  execution. Demonstrate positive capability detection and denied real TCP/UDP/DNS/HTTP
  attacks including native/child bypass probes using disposable local test services;
  no production/account endpoints. Lack of primitive/capability returns actionable setup
  unavailable before analysis. No unisolated automatic fallback or custom Python requirement.
- Keep complete local package/dependency preflight, CPU-only selection, before/after hashes,
  exact resource directory/environment and cache separation. Optional imports/download
  attempts fail closed. Preserve legacy guard and worker results for historical executions.
- Execute a real ordinary-Python CLTK import/analysis control with supplied resources and
  zero denied communication attempts. This is runtime-isolation proof, not Latin eligibility.
  Bind mechanism/version/platform and observed attempts into the new proof contract.
- Implement only the maintainer-authorized qualified platform-information pre-dispatch
  refusal in docs/v0.5.0-cltk-execution-v2.md section 3.1, after independent delta review.
  Never execute the command. Bind complete audit/executable/argv/cwd/env, pinned source
  and runtime code behavior; all altered/unclassified launches stay fatal. Preserve
  duplicate refusal evidence and historical proof meanings under mechanism `/3`.
  Allow at most one qualified refusal per invocation; a later identical attempt stays
  retained, unclassified and fatal. Qualify libc environ through a trusted pre-import
  accessor and launcher-expected digest comparison, not os.environ/proc mappings or
  claimed parent direct observation. Fail closed on unsafe/unreadable/changed or
  concurrent/reentrant observation; prove putenv-only, unsetenv-only, native setenv
  and optional-import mutation negatives. Include qualifier/accessor/pins in the
  boundary digest, match unoptimized runtime compilation flags and require pass_fds tuple ().
  Prove positive stock CLTK analysis and negative request/code/context distinctions;
  retain the prior strict-policy failure receipt. Leave configuration/read/cache/permission
  consumers to T-278, resolved use to T-279 and independent integrated acceptance to T-269.
- Implement D1 `/3` only on Linux x86-64 with ordinary Python 3.13/3.14; other
  architectures, including aarch64, return explicit setup-unavailable. No ARM code,
  custom build/compiler or historical `/1`/`/2` behavior changes. Qualify the
  `/3` refusal only on the exact Linux x86-64 CPython 3.13.5/3.14.7 full runtime/source
  profiles in contract section 3.1. Unsupported profiles get actionable setup-unavailable;
  skip their positive exemption controls visibly, never call that runtime acceptance.
  Latest-patch exact-head CI covers applicable boundary controls, not positive
  qualification. T-269 must provision or explicitly transfer and verify a listed
  ordinary runtime plus complete resources, then independently rerun positive controls
  on the integrated head; unavailable identities leave that evidence pending.
  No silent repin: adding a profile requires reviewed amendment and a new policy identity.
  Unsupported platforms or unavailable OS isolation also fail explicitly.

## Verification Notes

Use implementing-changes with red/green real-boundary checks, scoped security review,
simplification and focused type/lint/guards. Default optional-package-free CI uses fakes;
record additional real-resource proof. T-269 reruns integrated runtime/attack QA and full CI.

## Implementation Notes

- 2026-12-01T21:46:24Z: Accepted section 3 accounting contract unmet: caught Python hook/socket frame-entry failures can yield normal termination with clean proof and missing refusal/attempt records. Required optional-import and reentrant-guard control evidence remains open. Candidate retained uncommitted; no verify/complete, delivery, enablement or successors. Maintainer decision required for non-hook correction design and explicit additional review budget, or separately reviewed contract amendment.
- Added budget at runtime-scope approval: one D1 design and one independent design review consumed; at most two scoped implementation correction/recheck cycles, zero consumed at that checkpoint. Preserve all prior findings/counts and the rejected candidate. Required coverage includes both frame-entry false-clean gaps, optional-import transition, active reentrant guard and real CLTK execution. Stop on exhausted budget, infeasibility, a new consequential policy choice or unavailable required evidence.
- Maintainer runtime decisions: C1 approved pinned native stub safeguards, never writable and executable simultaneously; C3 approved direct exit of the disposable worker only, without its exit handlers/finalizers. C2 verbatim: 'Do not make it too complicated - we only wanna test here that it works with CLTK'. The upstream coordinator stated the concrete interpretation back to the maintainer: leave ARM64 code out and focus the existing verified Linux x86-64 CLTK runtime. This does not approve unverified ARM bytes or weaker accounting.
- Implement D1 plus all six accepted design dispositions within that x86-64 scope. Keep current profiles/identities unless directly changed by this design; changed boundary/accounting code invalidates affected evidence bindings. The task remains blocked pending actual reviewed/runtime acceptance. Budget approval and design review are not verify/complete, delivery or downstream permission.
- Experimental D1 candidate C2 handoff: inspection SHA256 `695eecc883f47d4833ba4cc90d69536bc299d0c0683aa242acc494b91c52a5c6`, isolation `3f78aeeb004db256ec4e2b576acc73dba3bc61f96fd62bf1f28af07d4979eb13`, tests `7c1f44d36b5a2116a0d77fd8f4bebc5d06fa9d2ec4e0237c5454e7c4e8c43254`. Both added correction/recheck cycles are now consumed (2/2); retain earlier I1/C1 outcomes and rejected baseline. The owner reports final review acceptable with required documentation corrections, not unconditional task acceptance. No further code or review cycles are authorized by this receipt.
- C2 worker logs: 133 passed with resources on Python 3.14.7; 82 passed and 22 resource-related skips on Python 3.13.5, not 3.13 stock CLTK acceptance. Real 3.14.7 receipt reports normal termination, one qualified refusal, zero communication attempts and unchanged resources; source hashes match C2, but receipt contract provenance is the earlier `24e6b1f7a6439af66875cf2ce6ea49f867591c247f5018a8176665d6a2c69fd2` snapshot, not the updated D1 planning. Do not silently rebind that evidence or count it as independent integrated acceptance.
- Reported optional-import-control deviation: its environment mutation occurs after CLTK import and public constructor, during the remaining optional-import phase, and is invisible to `os.environ`. This is not evidence of mutation during the initial CLTK import. The upstream full-review readback accepts this timing as contract-compliant. At C2 handoff, coordinator acceptance was held pending the required trusted-code-exclusion wording and evidence-provenance reconciliation.
- Final documentation alignment: N2 explicitly includes inspection or modification of trusted launcher/inspection state, including plain attribute assignment, record classes, verifier helpers and trusted frames, within trusted-code compromise. C2 does not prevent trusted-module rewriting. This excludes neither ordinary ctypes/public CPython API use nor environment/changed-caller/context negatives; the in-scope C-level profile finding remains fixed. No broader accounting waiver is adopted.
- Source inspection confirms that the old contract hash in the original C2 runtime receipt is provenance metadata written by the control script, not a launcher/configuration/proof input; the actual boundary digest covers the isolation and inspection modules. Preserve that original receipt unchanged. Final aligned contract SHA256 `19a81a6c6ac99c6387872598bff8f25ece5faf440377d61adce2516e888b955e` is transferred to the security owner for already-required final exact-state focused/runtime validation, without additional correction or review cycles. Task remains blocked until those results and existing review dispositions are reconciled.
- Final review receipt R-C2 completed between 2026-12-02T04:14:09Z and 2026-12-02T04:21:10Z: acceptable with required documentation correction N2 only; N1 fixed without regression. The final contract above resolves N2 within the directed trusted-bootstrap scope. Dedicated simplifier made no edits. Design 1/1, design review 1/1, implementation verification 1 and correction/recheck 2/2 remain cumulative; no additional cycle was run for final validation.
- Final exact-state acceptance at 2026-12-02T04:28:57Z: reviewed C2 source/test hashes and aligned contract match before/after final validation; 3.14.7 focused suites passed 133 tests with zero skips in 136.58s; 3.13.5 boundary passed 82 with 22 resource-related skips, not stock 3.13 acceptance. Final runtime receipt SHA256 `9d2821f5e71f73d433a3635ef2847fad75579c9a93717ac3fefcabfdf059c795` records the final contract identity, normal termination, one qualified refusal, zero communication attempts, `amas` and unchanged resource fingerprint `a4bb82d2bcc0b782ee50fd5d1c00be6de0fb1a58052fae7419f48882761cb2cf`. Boundary SHA256 `b7ed1a047e51e200bbd91c0c3f9f112604b1623f5e20d2e01e51111f4aa19c19` independently recomputes from the two integrated modules.
- Coordinator focused acceptance: Ruff and format pass, whole-project mypy passes 269 source files, existing evidence/library tests pass 29 cases, whitespace and Taskrail validation pass. This is T-277 package-worker implementation acceptance under the focused-gate exception, not T-269/T-275 integrated acceptance. Runtime tests of executable-memory-denied/free-threaded refusal paths remain unverified; aarch64 is explicitly unsupported. Full combined Ruff/mypy/pytest and exact-head integrated matrix acceptance remain with T-269/T-275. No policy enablement, successor execution, publication or Anki action is authorized by this completion.
- 2026-12-02T04:31:12Z: Final reviewed C2 accounting and N2 documentation accepted on exact contract 19a81a6c6ac99c6387872598bff8f25ece5faf440377d61adce2516e888b955e; final runtime receipt at 2026-12-02T04:28:57Z and focused gates pass. Preserve prior blocker/history; integrated acceptance remains pending with T-269/T-275.
- 2026-12-02T04:31:12Z: verification pass
- 2026-12-02T04:31:12Z: Focused package-worker implementation accepted on exact reviewed C2 and final contract; runtime receipt 2026-12-02T04:28:57Z. Independent integrated acceptance/full chain pending T-269/T-275; no successor execution or policy enablement.
- Initial delivery CI stopped on repository-wide Ruff formatting of the contract's Python example, before downstream Python jobs ran. Applied the repository formatter only: example AST and all prose are unchanged, as are the three reviewed C2 source/test hashes. Formatted contract SHA256 `a27a30af7c667f41314c195f41f96b74f8e02faac93ac9307c8198370de25a7f`; the earlier runtime receipt still honestly records `19a81a6c...` provenance and is not rewritten. Whole-repository Ruff/format (673 files), mypy (269 source files), 29 evidence/library tests, whitespace and Taskrail checks pass. This is a documentation-format CI repair, not an extra security correction/review cycle; skipped matrix jobs remain missing evidence.
