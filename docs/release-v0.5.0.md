# v0.5.0 publication record

## Published, 2026-12-05

**Published:** [PyPI 0.5.0](https://pypi.org/project/latinitas-cards/0.5.0/)
and [GitHub v0.5.0](https://github.com/fmueller/latinitas-cards/releases/tag/v0.5.0).

On 2026-12-05, the maintainer accepted readiness and explicitly authorized
"Go ahead and release v0.5.0". This delegates T-205 publication work under
the [release runbook](releasing.md), not successor tasks or autonomous backlog
selection. Publication completed through the protected Trusted Publishing workflow;
the evidence and qualifications below do not expand linguistic or native acceptance.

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

## Public wording and candidate preparation

README, changelog and GitHub release notes omit internal sample-test counts and identities.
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
The corrected candidate passed fresh exact-head CI before tagging.

## Published revision and protected workflow

- Candidate: [`a8481f996bcad5638895871eb916c7d7f6342548`](https://github.com/fmueller/latinitas-cards/commit/a8481f996bcad5638895871eb916c7d7f6342548),
  on remote `main` with a clean worktree before tagging. All 15 exact-head checks
  passed: [Build 47490802927](https://github.com/fmueller/latinitas-cards/actions/runs/47490802927)
  and [CodeQL 47490802053](https://github.com/fmueller/latinitas-cards/actions/runs/47490802053).
- Exactly one annotated `v0.5.0` tag was created and pushed. Its tag object is
  `0f202de8596a7119a6122ec9d60555236e210843`; its peeled target is the candidate
  above. The tag was not moved or recreated. Hooks ran intact under Felix Müller's
  identity; release preparation commits contain no attribution trailers.
- [Release 47494126756](https://github.com/fmueller/latinitas-cards/actions/runs/47494126756),
  attempt 1, succeeded for all five jobs: build, both verify jobs, publish and
  verify-pypi. The existing tag-triggered workflow was used without modification
  or manual dispatch. No manual upload, replacement release or publishing retry
  was used.
- The GitHub approvals API records `fmueller` approving environment `pypi`.
  The maintainer also confirmed: "I approved the pypi deployment; continue
  verification and finish the release". No protection was bypassed or changed.
- Publish succeeded at 13:41:23 UTC. PyPI's wheel and sdist upload times are
  13:41:18 and 13:41:19 UTC. Verify-pypi succeeded at 13:41:46 UTC after the
  permitted initial propagation wait, installing the exact version from PyPI,
  checking CLI help and asserting CLTK, Stanza and PyTorch were absent.
- The GitHub release was created only after workflow, hash and independent
  install verification. It is public, not draft or prerelease, published at
  13:44:52 UTC, and uses the same unchanged tag. Its notes match the dated
  changelog's user-focused additions, fixes and limitations.

## Actual release files and hash comparison

The workflow's `dist` artifact is
[15922035373](https://github.com/fmueller/latinitas-cards/actions/runs/47494126756/artifacts/15922035373).
Its archive digest is
`45737e516b04c9cb25419a04a4aca6ff95faa2ce7d26acfa2ca2d5526b90cb7d`.
This archive digest is distinct from the individual distribution hashes below.

| Published filename | SHA256 |
| --- | --- |
| `latinitas_cards-0.5.0-py3-none-any.whl` | `06ed150e7434c1611d4d8336c9d90edff021969c809327fccb470a2978af74d8` |
| `latinitas_cards-0.5.0.tar.gz` | `114b6f396348200777f3a5ba579fa5cb128e3daac2ad903bba1ad0c409d05019` |

Both downloaded artifact files match the build and verify logs. Fresh
[PyPI JSON metadata](https://pypi.org/pypi/latinitas-cards/0.5.0/json) lists exactly
these two distributions and matching SHA256 values. Independently downloaded PyPI
files match both the metadata digests and the approved workflow files byte-for-byte.
Earlier locally built candidate hashes were not substituted for these release files.

## Install evidence and interpreter qualification

The release build inspected wheel/sdist metadata, required license notices and
runtime resources, excluded repository-only data, and rebuilt a wheel from the
sdist. Both workflow verify jobs passed CLI help/version, corpus normalization
and validation, and absence of optional NLP distributions for the release files.

However, the job labelled `verify (3.13)` actually used Python **3.14.4**, despite
setup-python reporting 3.13.18; its interpreter log is authoritative. The job
labelled `verify (3.14)` used **3.14.10**. Green job labels are not claimed as
actual Python 3.13 workflow install coverage. The tagged workflow was left intact.

Before requesting human approval, the exact downloaded release wheel and sdist
were independently installed outside the checkout with explicit Python **3.13.5**
and **3.14.7** interpreters in the orb. All four installs passed CLI help/version,
corpus normalize/validate (`ok=true`) and CLTK/Stanza/PyTorch absence checks.

After publication, separate clean environments installed `latinitas-cards==0.5.0`
from `https://pypi.org/simple` with cache and configuration disabled, on explicit
Python **3.13.5** and **3.14.7**. Both passed help/version, package-version,
corpus normalize/validate and optional-NLP absence checks. This supplements the
successful workflow verify-pypi result rather than relabelling its interpreter.

## Completion boundaries

Publication does not establish general linguistic validation or widen the accepted
automatic scope. Unresolved claims remain withheld; broader English, phrase,
hosted-provider and human/curated native qualification remains limited. Source-error
and same-note sibling native handling remain unqualified. No Mobile, sync or
personal-collection acceptance is claimed. Hosted accounting limits and explicit
manual template replacement/installed-card invalidation still apply.

T-205 passed verification and was completed through the supported Taskrail lifecycle
at **2026-12-05T13:46:50Z**, after publication checks. Final evidence changes passed
Taskrail validation, diff checks and six affected documentation/release contracts
(one existing pytest deprecation warning). The active spec remains v0.5.0; the
generated state reports T-207's separate blocked gate, which was not selected.
The earlier ordered product gate remains qualified in the T-204 readiness receipt;
it was not rerun for the final evidence-only changes. No successor task or spec
was activated. The final evidence commit follows the immutable release candidate;
it does not change the published distributions or retag the release.
