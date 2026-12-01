---
id: T-277-support-ordinary-python-cltk-with-verified-linux
title: Support ordinary Python CLTK with verified Linux isolation
status: todo
priority: high
spec_ref: specs/v0.5.0.md#cltk-input-and-evidence-resolution
dependencies:
    - T-276-freeze-cltk-input-resolution-contracts-and-bounded
updated_at: "2026-12-01T04:23:20Z"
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
- Support Linux on ordinary Python 3.13/3.14. Unsupported platforms or unavailable OS
  isolation fail explicitly. CI skips unsupported real-boundary controls visibly, never
  reports them passed; T-269 must execute them in a capable Linux environment.

## Verification Notes

Use implementing-changes with red/green real-boundary checks, scoped security review,
simplification and focused type/lint/guards. Default optional-package-free CI uses fakes;
record additional real-resource proof. T-269 reruns integrated runtime/attack QA and full CI.

## Implementation Notes
