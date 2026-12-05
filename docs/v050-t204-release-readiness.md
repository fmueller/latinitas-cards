# v0.5.0 candidate readiness

Status: qualified engineering readiness accepted; **not accepted for publication**.
T-204 owns the combined readiness evidence. The coordinator reconciled independent
exact-candidate acceptance and the first clean adversarial round. T-205 remains blocked.

## Candidate and authority

Preparation base: `d8a1620e878996a991af492396404b9c17437f5a` on origin/main.
Taskrail validation selected only T-204 before start. Candidate metadata changes
from 0.4.0 to 0.5.0 in pyproject.toml and the matching local-project lock record;
no dependency versions, application Python, references or authority are changed.
The changelog remains Unreleased; historical 0.4.0 wheels are not relabelled.

The binding to recheck on the final candidate is:

| Commitment | SHA256 |
| --- | --- |
| Implementation | `96387ec708eb8eb94b2e2e63698209e4ef64069f8a6fef7e741d490dafc3c9f2` |
| Parsed policy registry | `9822e955a91411d12e6e4ac52f2a14abd8ebd54b561074df7f8e86d9af8a413d` |
| Analysis configuration | `5f25284515f3483230f1e210795e519c710652aeed1cc0ada21a8b418141d9d9` |

T-200's [finite authority receipt](v0.5.0-bounded-acceptance.md) and T-201's
[native receipt](v050-t201-native-receipt.md) govern inherited positives.
[T-202](v050-t202-drift-audit.md) closed contract drift;
[T-203](v050-t203-semantic-audit.md) closed semantic mapping gaps with explicit
deferrals. Neither substitutes for T-204's final checks or permits silent rebinding.
Any confirmed product defect must return to the coordinator before changing this
frozen implementation, its reference bytes or policy commitments.

## Runtime and installation

Default installs support Python 3.13/3.14 without CLTK, Stanza or PyTorch.
Actual 0.5.0 wheel and sdist builds passed archive inspection and disposable
installation on both Python versions. CLI help/version and corpus
normalization/validation passed without NLP extras; the sdist was rebuilt before
installation. Historical wheels and editable source imports were not used for
these checks. Dependencies came from restored accepted caches; the separate
Python 3.13 install used hash-locked ordinary binary runtime dependencies.

| Candidate distribution | SHA256 |
| --- | --- |
| `latinitas_cards-0.5.0-py3-none-any.whl` | `7aafb01d1f84daac833ff4795b4f72e5b728b3c2495d0c4a074041843e29b1b6` |
| `latinitas_cards-0.5.0.tar.gz` | `788ff9834b8a0c0200a319ef0761ed2259b5928320199f5930b1df710d06a4f0` |

The finite positive lane requires separately installed real CLTK 2.5.1,
Stanza 1.15.0, CPU Torch 2.14.1 and the exact seven verified Latin resource files,
using Python 3.14.7 in the accepted environment. Missing/corrupt/stale resources
are refusal/setup conditions, not evidence that a card is linguistically wrong.
The Linux native bench uses Anki 26.09.4, Python 3.13.5 and Qt 6.12.0 in a
disposable profile, never a personal collection or sync account. Its trusted
owner-only local bridge and WebEngine --no-sandbox are test-only, not shipped
integration or a security boundary. Stop its supervised service after capture.

Schema/CLI/example checks must use the actual runtime readers and generated-schema
registry. That registry covers a subset of runtime formats, not every acceptance
record. Keep strict historical readers and v0.4 German/claim golden bytes unchanged.

The fresh real-CLTK run used the actual candidate wheel, whose 170 Python/reference
files matched the accepted product. E01–E09 exported one row each with exact
accepted front/back sides; E10 exported none. All 32 raw comparisons and worker
tokens matched retained observations, all ten aggregates stayed incompatible,
and every worker reported established isolation and zero network attempts.
Exact-reference resolution passed nine cases and left E10 unresolved.

Native Anki renewed those nine actual candidate rows through its CSV dialog in
the disposable profile. Complete exported fields matched; cards, revlog,
identities, Personal Notes, full tags, layouts and decks were unchanged. Only
the bench notetype header was derived for the existing disposable model; source
CSVs were retained unchanged. This is not a new personal-collection qualification.

| Fresh evidence receipt | SHA256 |
| --- | --- |
| Ordinary candidate exports | `aa5b08a40b41e14f9a374f6f05ee55e8f016a45501ebd8ccbda3db1df75ed185` |
| Raw CLTK comparison preservation | `83ef538d829d86f2895fd35624f5011574f431b72bf33d019da1412cd774c82a` |
| Native CSV renewal | `1e8191aa2bd0f27e145f0f6d60d4676b2ec61abd76a1f61745ca027aa1f1da24` |

## Native demonstration

The final German native video is 65.89 seconds, with SHA256
`0fc337ac6b87e3ce0e30879975431e359e05f60e3c84652afc70be5ec98e44d2`.
Actual native input exercised the noun front without an acceptance panel, the
initially collapsed answer, mouse disclosure, focused Space/Enter, visible focus,
dark Anki with a light card, and verb/adjective previews. The yellow marker tracks
the actual native cursor. No card was graded; cards and revlog stayed unchanged.
Private provenance and intervening editor views are labelled redactions; captions
sit outside the native frame. Local German Kokoro narration was added.

The first recorder attempt lost its compositor control connection and produced
no video despite passing interaction assertions. Keeping its control stdin open
fixed the local capture harness; only the no-grading demonstration was repeated.
Final keyframes and a two-second contact sheet were inspected, and full decoding
plus H.264/AAC stream checks passed. Automated playback/listening inspection is
unavailable through the connected media service; no audio-quality or continuous
playback verdict is claimed. The recording is demonstration, not independent QA.

Both native services were stopped. Read-only inspection of the closed disposable
collection preserved cards, revlog, decks, fields and templates against the live
baseline: nine notes/cards and two historical grades. All seven complete
notetypes rows, including CSS/model configuration, matched the retained immutable
family-final source snapshot; its WAL was zero bytes. There was no current WAL; a stale
SHM was retained and not used by the immutable reader. Stock Python sqlite3 could
not run integrity/quick-check pragmas without Anki's unicase collation, so neither
is claimed as passed. The comparison handles native BLOBs as exact byte arrays,
not string representations, and did not modify the database.

The digest above identifies the original local MP4, 849624 bytes and 65.887045
seconds. The coordinator's downloaded thread-attachment derivative is different:
SHA256 `3b39a0b9825e3ec1f17e3c792b70b8370d2d04c5bbf7c52546bffc91fb7d491f`,
65.900 seconds. It must not be relabelled as original bytes. Direct workspace file
transfer is the custody route for the original; attachment transcoding is a
possible explanation, not a verified cause of the difference.

## Migration, manual invalidation and rollback

- There is no automatic migration of profiles, strict records, templates or human
  decisions. Preserve original run stores, CSVs, sidecars, receipts and backups.
  Historical hosted request formats may require a fresh run and fresh scoped
  permission; this task authorizes no hosted processing.
- Opt into acceptance-1 only through the explicit proposal and manual layout
  installation/confirmation in [the handoff guide](pipeline-export-handoff.md).
  Keep field positions, identity fields, card keys and template ordinals. A
  confirmation sidecar is an attestation, not proof of actual native installation.
- Before existing-note import, inspect the full destination mapping. Leave
  Personal Notes and Tags unmapped for the demonstrated preservation method;
  this intentionally does not import incoming tags. Reconcile all actual tags,
  case and collisions. Stop on unknown mappings rather than relying on guesses.
- Use fresh `pipeline preview` and `pipeline handoff`, not a historical report,
  to inspect invalidation. The handoff says not_applied. Withholding or omission
  does not clear old badges, retire/suspend a card or change Anki automatically.
  Manually neutralize stale content/status or suspend affected cards as appropriate,
  then verify the actual collection, preserving siblings and scheduling/history.
- For recovery, close Anki, retain the failed-state collection and sidecars, and
  restore the known-good full collection backup in a disposable profile first.
  Do not overwrite a live collection or treat an old CSV as an undo operation.
  Verify identities, complete fields/tags, layouts, scheduling and review history
  before choosing a destination recovery. Close cleanly and check WAL/SHM handling
  before read-only database comparisons; no whole-database byte identity is claimed.
- Rolling back the CLI alone cannot revoke installed acceptance or authorize an
  old policy. Retain historical artifacts; use manual resolution or a verified
  collection backup. Never rewrite authority history to make an old run current.

## Qualifications that remain outside readiness

Only E01–E09's exact source/objective/presentation/assertion identities are
automatically authorized: six nouns, two verbs and one adjective. E10 magnīs and
every other input receive no new authority. This is not a 9/10 precision estimate,
general Latin correctness or a broad protected-study pass. All ten raw CLTK
aggregate summaries remain incompatible; independent exact-reference resolution
supports nine cards without rewriting raw observations.

Broader English, phrase, hosted, human/curated native positives and genuine
source-error/same-note eligible-sibling native cells remain unqualified/deferred.
No agent human review is fabricated. The historical withdrawn full-module byte
image is missing; the complete retained follow-up supports repeatable refusal,
not repaired historical custody. Native evidence is limited to disposable Desktop,
not Mobile, sync, scheduled personal collections or automatic destination writes.
Prior native comparisons permit only notes.mod/usn and col.mod bookkeeping
differences; actual omission changed no table. The card stays light in dark Anki.
A demonstration video is not independent linguistic reliability evidence.

## Checks and remaining gates

The first ordered Ruff → mypy → full pytest chain began on December 4 at
20:08:46 UTC. Ruff and mypy passed (286 files); pytest failed one historical
current-version assertion, with 4488 passed, 29 skipped and two warnings in
5812.44 seconds. Its suspension-inclusive timer was 21708.14 seconds; the chain
ended December 5 at 02:10:35 UTC. That run failed and is not final green evidence.
The existing release-candidate test now expects the prepared 0.5.0 project/lock
metadata while preserving every published 0.4.0 history assertion. All three
tests in that file passed in 6.34 seconds. No product bytes, authority or built
distribution changed. The scoped simplifier made no edits; independent general
and test-coverage review found no issue, and the existing review coordinator
cleared the correction without reopening the consumed broader challenge budget.
The required second full ordered chain passed on the final executable/config/test
state, with no executable changes during or after the run. It began December 5 at
02:14:52 UTC and ended at 03:44:49 UTC (5397 seconds calendar walltime).
`uv run ruff check` passed in 0.03 seconds; `uv run mypy` passed all 286 files in
2.50 seconds; `uv run pytest -v` reported 4489 passed, 29 skipped and two warnings
in 5392.58 seconds (process timer 5394.73 seconds). Exit status was zero.
The 29 skipped case identities match the first run: five derived output-lock
combinations, two impossible absent-hardlink combinations, and 22 stock-CLTK
cases without explicitly supplied resources in the default no-extra environment.
Separate real-CLTK exports do not turn those skips into passes. The warnings were
AnyIO's pytest CallSpec2 deprecation and the intentional Pydantic serializer
warning in the float-rejection test; neither was suppressed.

Candidate build/install smoke, 25 packaging/install-documentation/schema tests,
offline lock validation, formatting and eight policy/build guard suites passed.
An initial guard invocation lacked the installed mise tools on PATH; the corrected
invocation passed. The published disposable example passed both German and English
offline human-path walkthroughs with zero provider dispatch, six synthetic cards
per language, replay and handoff. That example is not linguistic/native approval.

The preparation diff passed a dedicated simplifier and independent medium-risk
conventional review, with general and claims coverage and an adversarial verifier.
The updated execution claims passed the same coordinator's sole targeted
follow-up. An initially incomplete notetype/CSS comparison was closed by exact
seven-row comparison and source custody against the accepted T-201 manifest;
no product fix or authority rebinding was needed. No required correction remains
in that scoped ledger. Its original challenge and targeted follow-up are consumed;
this was not a competing final campaign or readiness acceptance.

The coordinator reconciled qualified ACCEPT for the
[independent integrated checkpoint](https://ampcode.com/artifacts/t-204-independent-acceptance-a04caba1-be00-4e60-8f62-26ee4f9bbc4c),
revision 1, then verified CLEAN for
[adversarial campaign round 1](https://ampcode.com/artifacts/v0-5-0-adversarial-qa-round-1-dd73491d-29e9-4986-b926-d98b15bd3c48),
revision 1. Both used base `d8a1620e878996a991af492396404b9c17437f5a`
plus candidate patch SHA256
`8828593be7a542cc4c25ec8b2bc1bfed166c495e2bf638a8a3efca61937474cf`.
The checkpoint freshly exercised installed-wheel E01/E08 positives, E10 refusal,
resource/presentation/policy refusal and restoration, 31 focused compatibility
checks and a Python 3.13 default-wheel smoke. The campaign passed 83 distinct
focused cases plus fresh real-CLTK positives/refusals and public adverse controls.
It stopped at the first verified clean round, with four of five rounds unused
and no confirmed finding or fix task. Full-gate and native-transition inheritance
remain explicitly qualified in those receipts; neither reviewer reran the full
suite or performed a new native import. Their engineering acceptance is not a
maintainer linguistic attestation or publication permission.

Only acceptance receipts and supported Taskrail lifecycle metadata change after
that checkpoint; the final executable/config/test state and authority commitments
remain unchanged. Base CodeQL passed Python and Actions analysis; base Build selected
documentation lanes only and is not runtime evidence. A separate Dependabot
setuptools update failed with unknown_error, outside this candidate.
Exact-delivered-head CI is a separate delivery gate and must be checked on the
pushed task commit; prior/base CI cannot certify that commit.

Before T-205 can proceed, the maintainer must separately confirm Trusted Publisher,
protected pypi environment/reviewer, license/provenance prerequisites, exact-head
Build/applicable CodeQL, release notes/date and publication permission under
[the release runbook](releasing.md). No credentials were inspected or provisioned
to discover readiness. Do not trigger a release to test those prerequisites.
