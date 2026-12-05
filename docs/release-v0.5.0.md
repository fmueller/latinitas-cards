# v0.5.0 publication record

## Status: blocked before tagging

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
  redirect to login. The maintainer must confirm the current tuple: owner
  `fmueller`, repository `latinitas-cards`, workflow `release.yml`, environment
  `pypi`. The historical v0.4.0 confirmation does not establish current settings.
  No test publication was attempted to discover this prerequisite.

## Public wording and remaining work

README and pending changelog notes omit internal sample-test counts and identities.
They retain exact-card evidence requirements, withheld unresolved claims, manual
Anki handoffs, hosted-accounting limits and the absence of general linguistic
validation. Precise qualification remains in the existing readiness/spec records.

T-205 was unblocked and started through Taskrail under this specific authorization,
then blocked on current publisher confirmation. T-207 and successor work were not
selected. The changelog remains Unreleased and README retains the published
v0.4.0 installation reference until publication can proceed.

After confirmation: finish dated release notes and version links, pass affected
documentation contracts and exact-candidate CI, push one annotated tag, verify the
workflow's newly built distributions, obtain the required human environment
approval, compare every PyPI file hash to those release artifacts, verify a real
PyPI install, publish the GitHub release, and record final evidence before Taskrail
verification/completion. No release artifact hashes or publication result are yet
claimed.
