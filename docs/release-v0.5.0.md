# v0.5.0 publication record

## Status: authorized candidate preparation

On 2026-12-05, the maintainer accepted readiness and explicitly authorized
"Go ahead and release v0.5.0". This delegates T-205 publication work under
the [release runbook](releasing.md), not successor tasks or autonomous backlog
selection. No v0.5.0 tag, upload or GitHub release has been created by this task.

## Preflight, 2026-12-05

- Started from clean remote `origin/main` at
  `670f4075e585a1fab76297d9645c633910532dbf`, not the coordinator's worktree.
- Verified successful exact-base [Build](https://github.com/fmueller/latinitas-cards/actions/runs/47480173326)
  and [CodeQL](https://github.com/fmueller/latinitas-cards/actions/runs/47480172716).
  The [readiness receipt](v050-t204-release-readiness.md) retains the ordered
  local gate and qualified acceptance evidence. Documentation-only preparation
  does not change executable acceptance inputs; any new candidate needs its own
  exact-head CI before tagging.
- GitHub's live environment API confirms reviewer `fmueller`, no administrator
  bypass, and exactly one deployment policy: `v*`, type `tag`, no branches.
  Only the workflow's `publish` job has environment `pypi` and OIDC write permission.
- The bundled XML SHA256 still matches the
  [license/provenance audit](license-compatibility-audit.md#bundled-corpus-provenance):
  `05bcb3f669d9b36deab6cf26950b8a24c7609b292e5af1abfa51717677701950`.
  The descriptor still records Biblia Sacra Vulgata Clementina, eBible.org,
  `https://ebible.org/find/details.php?id=latVUC`, Public Domain. The maintainer's
  recorded derivation/descriptor approval is not an independent upstream byte
  comparison or blanket clearance of optional NLP redistribution obligations.
- Read-only checks found no remote `v0.5.0` tag or GitHub release; the PyPI
  0.5.0 JSON endpoint returned 404.
- Current PyPI Trusted Publisher settings are not independently visible:
  [publisher settings](https://pypi.org/manage/project/latinitas-cards/settings/publishing/)
  redirect to login. On 2026-12-05, the maintainer explicitly confirmed the current tuple: owner
  `fmueller`, repository `latinitas-cards`, workflow `release.yml`, environment
  `pypi`: "Confirmed—all four PyPI Trusted Publisher values match; continue the release".
  This is current maintainer confirmation, not independent access to private
  settings. No test publication was attempted to discover this prerequisite.

## Public wording and remaining work

README and pending changelog notes omit internal sample-test counts and identities.
They retain exact-card evidence requirements, withheld unresolved claims, manual
Anki handoffs, hosted-accounting limits and the absence of general linguistic
validation. Precise qualification remains in the existing readiness/spec records.

T-205 was unblocked and started through Taskrail under this specific authorization,
then blocked on current publisher confirmation. After confirmation it was unblocked
and started again through Taskrail. T-207 and successor work were not selected.
The changelog is dated 2026-12-05 with an empty Unreleased section and updated
comparison links. README now describes v0.5.0 and points to this publication record.
The installation documentation contract changes only its expected clone tag from
v0.4.0 to v0.5.0; no product executable, dependency or workflow changes are included.
The frozen product acceptance remains unchanged; affected documentation contracts
and exact-head candidate CI are required for this release preparation.

Preparation validation: targeted Ruff passed; whole-project mypy passed for 286
source files; installation-doc and release-workflow contracts passed (5 tests,
one existing pytest deprecation warning); Taskrail validation and diff checks
passed. The ordered full product gate remains the T-204 receipt's evidence;
it was not rerun for this documentation/tag-reference-only change.

The first finalized candidate, `61808f4dd4ab4eb4a33f741b2bd68d294d0b1014`,
passed [CodeQL](https://github.com/fmueller/latinitas-cards/actions/runs/47486273381)
and all [Build](https://github.com/fmueller/latinitas-cards/actions/runs/47486272627)
stages except E2E and the aggregate result. Both Python E2E jobs failed the same
stale documentation assertion requiring the Unreleased comparison to start at
v0.4.0; local reproduction confirmed it. The corrected E2E contract now expects
the dated v0.5.0 section, its comparison links and current README version/tag,
while retaining historical release and license-audit assertions. No product code
changed. Whole-project Ruff and mypy passed, then the documentation contracts
and complete local E2E suite passed (22 tests, one existing deprecation warning).
The corrected candidate requires fresh exact-head CI before tagging.

Remaining: pass exact-candidate CI, push one annotated tag, verify the
workflow's newly built distributions, obtain the required human environment
approval, compare every PyPI file hash to those release artifacts, verify a real
PyPI install, publish the GitHub release, and record final evidence before Taskrail
verification/completion. No release artifact hashes or publication result are yet
claimed.
