# Agent CLI contract

`latinitas-cards --version` eagerly prints `latinitas-cards <version>` from
installed package metadata and exits 0 without requiring a subcommand or input.
The existing root help description and legacy commands are unchanged.

The new `corpus`, `annotations`, `policy` and `corpus-cards` commands use the version 1
`latinitas-cli-result` envelope. Text is the default. `--json` emits exactly one
canonical JSON document on stdout, followed by a newline. Diagnostics are carried
inside that document; text mode sends diagnostics to stderr with unsafe controls
escaped. An unexpected failure emits `internal`, exit 70, without a traceback.

The strict envelope contains `format`, `version`, `command`, `ok`, `exit_code`,
`diagnostics` and `result`. `ok` is true exactly when `exit_code` is zero.
Each diagnostic contains `code`, `severity` (`error` or `warning`), `message`,
`item`, `path` and `ref`. The last three are nullable. `item` is the patch
operation index, or for `corpus normalize` the zero-based passage ordinal N.
`path` is a file path and `ref` a fingerprint or ID. Extra keys are forbidden.
The generated schema lives at the repository-root-relative path
`docs/schemas/latinitas-cli-result.v1.schema.json`.

For a runnable TEI/English workflow, annotation review and the initial CSV versus
managed-update boundary, see [corpus-first cards](corpus-first-cards.md). The
[recognized TEI elements](normalized-corpus.md#recognized-tei-elements) are a closed,
position-sensitive subset, not general TEI support. Reference translations guide
study; they are not automatic grading keys. Deck profile language changes stale
claims; corpus language changes require matching facts and a new bound selection.

## Exit classes

| exit | meaning |
| --- | --- |
| 0 | Success, including warnings, no-op and pending review |
| 1 | Check or validation findings |
| 2 | Usage, prompt or timestamp needed |
| 3 | Input or output rejected |
| 4 | Stale or conflicting state |
| 5 | Policy or review gate refusal |
| 70 | Unexpected internal failure |

Computed error precedence is **3, 4, 5, then 1**, not numeric maximum.
Warnings do not affect the exit code. Explicit usage exits (2) and internal
failures (70) override computed classes. Click parse errors exit 2 before the
callback and produce no envelope.

## Closed diagnostic registry

Codes used at both severities retain their error exit class here; warnings
always compute to zero. New codes must be added to the enum, registry and table.

| code | exit | meaning |
| --- | --- | --- |
| `invalid_input` | 3 | Declared approval or claim decision input is invalid |
| `invalid_patch` | 3 | Patch document is invalid |
| `invalid_plan` | 3 | Plan identity or structure is invalid |
| `invalid_receipt` | 3 | Receipt structure or plan binding is invalid |
| `unknown_operation` | 3 | Selected operation is unknown |
| `invalid_operation` | 3 | Selected operation is invalid |
| `input_hash` | 1 | Input hash differs from the anchor |
| `invalid_value` | 1 | Proposed annotation value is invalid |
| `span_out_of_range` | 1 | Proposed span exceeds its binding |
| `unknown_segmentation` | 1 | Referenced segmentation is unknown |
| `unknown_target` | 1 | Operation target is unknown |
| `target_inactive` | 1 | Operation target is inactive |
| `duplicate_operation` | 1 | Patch contains a duplicate operation |
| `exists` | 3 | Output exists with different bytes |
| `binding_drift` | 4 | Bound state differs from the plan base |
| `busy` | 4 | Writer lock is held |
| `denied` | 5 | Operation refused by policy |
| `actor_refused` | 5 | Receipt actor is not permitted |
| `prompt_required` | 2 | Required prompt cannot be shown |
| `timestamp_required` | 2 | Explicit timestamp is required |
| `unsupported_version` | 3 | Document version is unsupported |
| `stale` | 1 | Passage hash differs from the anchor |
| `orphaned` | 1 | Anchor segmentation was superseded |
| `unmatched` | 1 | Anchored passage is missing |
| `internal` | 70 | Unexpected internal failure |
| `unreadable` | 3 | Filesystem input or output is inaccessible |
| `invalid_json` | 3 | Input is not valid JSON |
| `invalid_policy` | 3 | Policy document is invalid |
| `missing_header` | 3 | Stream header is missing |
| `unsupported_format` | 3 | Document format is unsupported |
| `alias` | 3 | Output aliases a protected path |
| `usage_error` | 2 | Callback arguments are incompatible |
| `unknown_element` | 3 | Source contains unknown elements |
| `input_too_large` | 3 | XML input exceeds 64 MiB |
| `depth_exceeded` | 3 | XML element depth exceeds 64 |
| `already_applied` | 0 | Operation was already applied |
| `invalid_corpus` | 3 | Consumer rejected an invalid corpus |
| `invalid_corpus_id` | 1 | Corpus ID is malformed |
| `duplicate_native_ref` | 1 | Native reference is repeated |
| `non_nfc_text` | 1 | Passage text is not NFC |
| `non_canonical_text` | 1 | Passage whitespace is not canonical |
| `hash_mismatch` | 1 | Passage hash differs from canonical text |
| `norm_mismatch` | 1 | Passage norm differs from latin-fold/1 |
| `passage_id_mismatch` | 1 | Passage ID does not match corpus and native reference |
| `invalid_citation` | 1 | Citation is invalid |
| `float_value` | 1 | JSON floats are forbidden |
| `invalid_record` | 1 | Corpus record schema or order is invalid |
| `invalid_manifest` | 3 | Corpus manifest is invalid |
| `invalid_sidecar` | 3 | Annotation sidecar is invalid |
| `segmentation_differs` | 0 | Current segmentation differs from recomputed value |
| `invalid_approval` | 3 | Approval is invalid or contradictory |
| `retired_ref` | 3 | Approval names a retired reference |
| `review_required` | 1 | Identity reconciliation requires review |
| `invalid_line` | 3 | Text line does not match citation template |
| `duplicate_source_ref` | 3 | Source label is repeated |
| `invalid_structure` | 3 | Source structure is invalid |
| `empty_passage` | 3 | Source passage has no canonical text |
| `invalid_xml` | 3 | Source is not well-formed XML |
| `unsafe_xml` | 3 | Source XML contains a forbidden declaration |
| `unknown_passage` | 3 | Requested passage is absent from the corpus |
| `invalid_profile` | 3 | Corpus profile is invalid |
| `profile_mismatch` | 3 | Corpora differ from the profile's corpus list |
| `invalid_reading` | 3 | Reading range has unknown or reversed bounds |
| `unknown_exercise` | 3 | Requested exercise is not available in the selection |
| `nothing_to_export` | 1 | No eligible selected exercises to export |
| `card_drift` | 1 | CSV differs from current reviewed exercises |
| `unsupported_language` | 3 | Source language is unsupported |
| `citation_mismatch` | 0 | Citation labels differ from source structure, authors are ambiguous, or edition URNs are invalid/conflicting |
| `skipped_division` | 0 | Non-edition source division was skipped |
| `skipped_empty_passage` | 0 | Source passage without canonical text was omitted |
| `descriptor_override` | 0 | Descriptor value replaced a source header value |
| `gap_in_text` | 0 | Source text has an editorial gap |
| `unmatched_translation` | 0 | Latin passage has no parallel translation |
| `unmatched_parallel` | 0 | Parallel passage has no Latin passage |
| `incomplete_provenance` | 0 | Source citation has missing metadata or no verified passage link |

## Contract command matrix

Only exits produced inside callbacks (with envelopes) belong in this matrix.
Click errors and unexpected internal failures are tested once on the contract
test app rather than repeated per command. Implementation tasks add rows and
executable cases together.

| command | exit codes |
| --- | --- |
| corpus validate | 0, 1, 2, 3 |
| corpus normalize | 0, 1, 2, 3, 4 |
| annotations segment | 0, 2, 3, 4 |
| annotations inspect | 0, 1, 3 |
| annotations plan | 0, 1, 3, 4 |
| annotations approve | 0, 3, 4, 5 |
| annotations apply | 0, 2, 3, 4, 5 |
| annotations import-translations | 0, 2, 3, 4 |
| corpus show | 0, 2, 3 |
| corpus config | 0, 3 |
| policy validate | 0, 3 |
| corpus-cards profile validate | 0, 3 |
| corpus-cards select | 0, 1, 2, 3, 4 |
| corpus-cards deselect | 0, 2, 3, 4 |
| corpus-cards preview | 0, 1, 2, 3, 4 |
| corpus-cards export | 0, 1, 3, 4 |
| corpus-cards inspect | 0, 1, 3, 4 |
| corpus-cards plan | 0, 1, 3, 4 |

`annotations approve` requires explicit `--operation` IDs (no approve-all).
An auto ID is accepted as a no-op selection. Empty/blank `--review` or a malformed
declared `--actor` exits 3 `invalid_input`, without a receipt. Actors are not authenticated.

`annotations apply PLAN --corpus CORPUS --sidecar SIDECAR [--policy FILE]
[--receipt RECEIPT] [--timestamp T]` appends automatic and receipted review records
in plan order. Denied operations warn; unreceipted review IDs remain `pending`.
The result reports `appended`, `pending`, `denied` and `already_applied`.
A receipt naming another plan is rejected input (`invalid_receipt`, exit 3),
not binding drift. Input errors precede drift (4), then actor/policy refusal (5).
The corpus, sidecar and exact corpus claims locks are held from snapshot reads
through replacement; contention is `busy` (4), and lock files persist.
The sidecar must match its base or a line-boundary base plus this plan's records.
Only new records need a timestamp: patch `created`, then `--timestamp`, then
`SOURCE_DATE_EPOCH`; reruns neither append nor require a timestamp.
Apply never records claim decisions. Pending-operation route and complete safety
facts are recomputed under those locks using the entire embedded patch and current
version 2 decisions. Changed decision status, dependent IDs, conflict IDs or route,
or newly invalid anchors/targets, reject the entire batch with `binding_drift` (4)
before any append, even if both routes are `review`. Re-plan/re-approve; unrelated
decisions and expected deduplicated partial appends do not invalidate the plan.
Completed operations skip pending checks. Malformed/unreadable/v1 claims exit 3,
not empty decisions. Default human-only actor enforcement also applies to hand-built
receipts (`actor_refused`, 5); `receipt_actor: any` permits agent declarations.

| apply safety case | exit / write effect |
| --- | --- |
| changed or removed decision/dependent/conflict; new invalid pending operation | 4 `binding_drift`, no append |
| expected partial append, later receipt, completed rerun, unrelated decision | 0, append only new eligible records |
| claims unreadable / malformed / v1 | 3 `unreadable` / `invalid_sidecar` / `unsupported_version`, no append |
| claims writer lock held | 4 `busy`, no append |
| invalid plan operation, any producer/actor kind | 3 `invalid_operation`, no append |
| agent receipt under human-only policy | 5 `actor_refused`, no append |
| deny operation without receipt selection | 0 with `denied` warning, denied records never appended |

`annotations import-translations CORPUS --parallel PARALLEL --language TAG
--producer-kind human|agent|llm --producer-name N --producer-version V --output
PATCH [--timestamp T]` writes only a `latinitas-annotation-patch` and reports
`{"operations","patch","written"}`; `written` is false for an identical rerun.
Unmatched refs warn on both sides; usage, language, artifact and lock exits are
described in [annotation sidecars](annotation-sidecars.md#import-aligned-parallel-translations).

The routing matrix lives in `tests/integration/annotation_routing_test.py`; lock contention
and synchronized competing claims writers also run in `annotation_apply_test.py`.

`corpus validate CORPUS [--json]` streams the input without modifying it. Its
result is `{"counts":{"header":1,"corpus":1,"work":N,"passage":M}}`;
counts include recognized record types even when their contents have findings.
Text mode writes `<n> errors, <m> warnings` to stdout and one
`<severity> <code> <ref>: <message>` line per diagnostic to stderr (`-` for
an absent ref). JSON mode writes only the envelope to stdout.

The header/JSON gate reports `unreadable`, `invalid_json`, `missing_header`,
`unsupported_format` or `unsupported_version` (3). After a valid header,
schema/order/unknown-work errors are `invalid_record`; other findings are
`invalid_corpus_id`, `duplicate_native_ref`, `non_nfc_text`,
`non_canonical_text`, `hash_mismatch`, `norm_mismatch`,
`passage_id_mismatch`, `invalid_citation` and `float_value` (1).
Findings are retained in file order, including before a later JSON gate failure;
exit 3 takes precedence over 1. Invalid prerequisites do not generate cascading
derived-value findings. Diagnostics use the CORPUS argument as given for `path`,
`passage_id` (or `native_ref` when the ID is unusable) for `ref`, and null `item`.
Encoded references are compared verbatim, never decoded.

With `--annotations SIDECAR`, validation also reports anchor findings in sidecar
order: `stale`, `orphaned`, `unmatched` (1). `ref` is the annotation ID, `path`
is SIDECAR, and the message names its passage. Unsupported sidecar formats or
versions and invalid sidecar records exit 3; no lock is taken or created.

`annotations inspect SIDECAR --corpus CORPUS [--claims SIDECAR] [--check] [--json]` lists provenance
and lifecycle flags in sidecar order. Anchor findings are warnings (0) unless
`--check` promotes them to errors (1). Both modes report identical states.

`corpus show CORPUS [--passage ID]... [--limit N] [--annotations SIDECAR] [--claims SIDECAR] [--json]`
returns `{"passages":[{"passage_id","citation","text","annotations"}],"truncated":bool}`.
Each annotation has `annotation_id`, `layer`, `value`, `producer`; only current,
non-superseded, non-retracted proposals are visible. Retraction events are not
proposals. IDs select in corpus order, with duplicates collapsed. The default
limit is 20, maximum 1000; 0 and 1001 are Click usage errors (2, no envelope).
`truncated` means more matching passages exist, not merely more corpus passages.
Unknown requested IDs exit 3 (`unknown_passage`), even beyond the selected page.
All three readers leave bytes and mtimes unchanged and create no locks.
All three accept an explicit `--claims SIDECAR` version 2 decision file.
`corpus validate CORPUS --annotations SIDECAR --claims SIDECAR` reports stale
decisions as errors (1), with code `stale`, `ref` = claim fingerprint and `path`
= claims file. `annotations inspect` reports decision findings as warnings unless
`--check` is used. Show omits stale annotations, not current withheld proposals.
Duplicate live decisions, whether identical or opposite, are ignored and reported
as `invalid_input` with the claims path and fingerprint. `corpus show` and inspect
without `--check` warn (exit 0); validate and inspect `--check` error (exit 3).
Show continues to omit stale-decision diagnostics. Mixed findings retain the
standard exit precedence (3 before 4, 5, 1).
Show and inspect add `review_status`: `open`, `accepted` or `withheld`; no matching
live decision means `open`. Neither grants acceptance nor changes decisions.
For corpus show/validate, `--claims` without `--annotations` exits 2 `usage_error`
with an envelope. Inspect takes the annotation sidecar positionally.
An explicit missing/unreadable claims file exits 3 `unreadable`; v1 or higher
versions exit 3 `unsupported_version`, each with one envelope under `--json`.

`corpus config [--policy FILE] [--corpus FILE] [--json]` reports `tool_version`,
`supported_formats` (format name to maximum version), `rule_versions`, resolved
`policy_path`/`corpus_path`, `policy_digest`, `corpus_digest`,
`corpus_header_digest`, and `receipt_actor`. Every entry is `{value, origin}`:
`default` for built-in or absent values, `flag` for paths supplied on the command
line, and `file` for values/digests read from those files. There is no project
configuration file. Omitted digests/paths are null; omitted `receipt_actor` is
`human`, even when a policy file is supplied. File digests hash exact bytes;
the header digest hashes the canonical validated corpus header, matching plans.
Invalid corpus findings produce `invalid_corpus` naming the first finding,
followed by the findings; loader diagnostics retain their codes (exit 3).
The report is read-only: no writes, locks or mtime changes.

Prompts require both stdin and stdout to be TTYs. `setup` needing field choices
without a terminal exits 2 with `prompt_required` naming
`--lexical-entry-field`, `--principal-parts-field`, and `--confirm`; otherwise a
needed confirmation names `--confirm` and `--non-interactive`. Supplying all
needed field flags and `--confirm` saves without prompting. Explicit
`--non-interactive` preserves legacy setup outcomes, including cancellation
without `--confirm`. Setup keeps its legacy output, not a result envelope.
`cloze --parallel-mode prompt` without a terminal warns on stderr and ignores
translations. Contract commands (`corpus`, `annotations`, `policy`, `corpus-cards`) never prompt.

`corpus-cards profile validate PROFILE [--json]` reads only the
`latinitas-corpus-profile` version 1 file (see
[the example](examples/corpus-profile.json)) and returns
`{"profile_id","profile_digest","profile"}`. `profile` is the effective profile
with defaults applied, and `profile_digest` is its structured hash, so key order,
whitespace and explicitly written defaults do not change it. The profile is strict:
unknown keys, floats, a `target_language` whose primary subtag is not `de` or
`en`, unknown or repeated recipes, out-of-range budgets, limits or weights,
unsorted or repeated `corpora`, unsorted or repeated `targets` (compared after
`latin-fold/1`), blank names, names with surrounding whitespace or line breaks, and a reading
`corpus_id` not in `corpora` exit 3 (`invalid_profile`). Validation does not
read corpora: reading works and refs are checked by the later `corpus-cards`
commands that use them, and those commands exit 3 (`profile_mismatch`) when given
corpora that differ from the profile's `corpora` list.

`corpus normalize` accepts plain text, structural USFX or structural TEI and returns `{"review_items":[]}` on success.
Unresolved ordinal assignments return `review_required` (1) with items containing
`kind`, zero-based `ordinal` (null for removals), and `candidates` refs. Findings
are ordered by ordinal, then removed refs. No output bytes change until all are
approved. See [normalized corpora](normalized-corpus.md) for the flags and recovery
protocol. Template/manifest or template/approval combinations, malformed templates
or languages, USFX or TEI combined with templates, manifests or approvals, `--allow-unknown`
with plain text, and `--work` that is malformed or used without TEI return `usage_error` (2).
Rejected input/approvals/aliases and expected filesystem failures return 3;
lock contention and recovery binding drift return 4. Existing corpus files are
atomically replaced, not treated as immutable artifacts (`exists` does not apply).

### Ranked corpus selection

`corpus-cards select PROFILE --corpus FILE... --selection FILE --report FILE`
fills free recipe and work budgets with `latin-rank/1`; `per_run` counts only newly
selected exercises. Existing selections, including ineligible ones, always stay
and occupy recipe/work slots. The report lists all candidates with eligibility,
reasons, factors, weighted contributions, scores and outcomes. Eligible candidates
sort by descending score, corpus ID, passage order, sentence index (passage last),
target word position (no target last), then LatinitasID. Ineligible identities sort
last by LatinitasID, followed by invalid spans by annotation ID.

Factors use accepted morphology, not surface-text guesses or annotation confidence.
Known lemmas require both `--known-lemmas PROFILE --known-lemmas-source SOURCE`;
they are read without writes. Without them every word is unknown and every lexical
target is new. Single-word targets do not count toward unknown context words.
Matching known/target lemmas strips a trailing ` (n)` homograph suffix; per-lemma
exclusion keeps that suffix and folds only case/macrons, per `latin-fold/1`.
Each candidate's `deck_links` lists matching target-lemma source records as
`{"identity": "...", "scope": "..."}` (scope is null for unscoped sources).
All matches are retained in source order. The list is empty without known-lemma
inputs, without a match, or without an accepted target lemma, including phrase
and sentence candidates. These links are informational, not selection state or
card fields; the report's top-level `known_lemmas` retains the input digests.
Near duplicates use folded word-token **multisets** of units (phrase spans for
phrase translation), with intersection/union at least 4/5.

The closed outcome/withholding vocabulary in the selection/candidate schemas is:
`kept`, `selected`; filters in precedence order `filtered:fragment`, `filtered:length`,
`filtered:unknown`, `filtered:reading`; exclusions in precedence order `deselected`,
`budget:recipe`, `budget:work`, `budget:run`, `near_duplicate`, `per_lemma`;
fact reasons `missing_fact`, `stale_fact`, `open_fact`, `withheld_fact`,
`conflicting_facts`, `unsupported_morphology`, `wrong_language`, `no_features`,
`invalid_span`; selection reasons `target_missing`, `context_changed`.
These are report values, not diagnostics. Deselection's human reason is free text.

`corpus-cards deselect SELECTION --exercise LATINITAS_ID... --reason TEXT [--restore]`
moves selected exercises into sorted tombstones containing the complete entry,
the exact nonempty reason and the deselecting run. It writes only the selection;
later `select` runs never reselect tombstones. `--restore` moves them back with
their stored context digest and the restoring run, removing the reason. A context
corrected while deselected therefore stays `context_changed` until confirmed.
An ID in neither list exits 3 (`unknown_exercise`) without partial changes.
Repeated deselection and restoring an already selected ID preserve selection bytes,
mtime and `runs`; a batch that changes entries increments `runs` only once.
An empty reason exits 2 (`usage_error`), including with `--restore`.
The selection is read under its nonblocking writer lock (`busy`, 4), validated
without needing a profile, and atomically replaced only on change. Selection/lock
symlink and hardlink aliases fail (`alias`, 3); absent or unreadable selections
fail (`unreadable`, 3), and malformed state fails (`invalid_input`, 3).

`--confirm-context ID` (repeatable) records a reviewed selected exercise's current
digest; a missing/nonselected ID exits 3 (`unknown_exercise`). A changed context
stays ineligible until confirmed. Confirmation never transfers identity to a new key.
Selection binding compares the exact profile ID and target-language tag, not just
its primary subtag (`binding_drift`, 4); exercise identity still uses only the
lowercased primary subtag. Reading bounds are validated at use, inclusive by passage
order within the specified work (`invalid_reading`, 3). Profile validation alone
does not check those references. Stale claim decisions are reported with exit 1;
the candidate report still records the safe current eligibility and selection.

Selection inputs are captured in private temporary files before fact/known-lemma
consumption. Report digests identify those captured bytes, not later edits to live
inputs. This is snapshot provenance, not a promise that inputs remain unchanged
until output commit. Temporary paths never enter the selection or report.
Present selection documents require every envelope/state field and reject duplicate
JSON keys (`invalid_input`, 3), rather than treating ambiguous state as empty.

Both outputs are locked and staged with the writer rules below; selection replaces
last. The report is always replaced, but unchanged selection bytes are not replaced
and do not increment `runs`. Initial creation, even empty, counts as run 1.
Report bytes are never read as state. A report left by
a failed selection replacement may describe an uncommitted run: rerun `select` to
recompute it from selection state. Selection does not render or export a deck;
use the output commands below. Deselect/restore and managed plans are separate work.

### Corpus exercise output

`corpus-cards preview PROFILE --corpus FILE... --selection FILE [--limit N]`
shows selected exercises as plain-text prompt, answer, Latin unit, full passage and citation,
with eligibility, withholding reasons and each fact's claim status and producer.
The default limit is 20; accepted limits are 1 through 1000. The paired
`--known-lemmas PROFILE --known-lemmas-source SOURCE` options add matching target
lemma `deck_links` with the same identity/scope shape as the candidate report,
never as card fields.
As at selection, known lemmas affect the `max_unknown` filter. Export and inspect
have no known-lemma options and evaluate that filter without a known-lemma source;
preview without these flags is the corresponding export view.

`corpus-cards export PROFILE --corpus FILE... --selection FILE --output CSV`
creates an initial `corpus-v1` CSV containing only eligible selected exercises.
Existing outputs, including byte-identical ones, exit 3 `exists`. No eligible
exercise exits 1 `nothing_to_export`. CSV imports require the documented corpus
note type and manual Anki import; this is not a managed update or retirement.

`corpus-cards inspect PROFILE --corpus FILE... --selection FILE [--check CSV]`
reports current selected exercises. A check compares current eligible identities,
slots, transport directives and rendered fields, ignoring `Profile`, and exits 1 `card_drift` for
unreviewed, stale or changed cards. Preview and inspect write no files or locks.
An inaccessible check file exits 3 `unreadable`.
Neither command fills budgets or changes selections. Missing targets and changed
contexts stay selected but withheld as `target_missing` and `context_changed`.
Another profile ID or target language exits 4 `binding_drift`; unlisted or missing
corpora exit 3 `profile_mismatch`. Invalid reading bounds exit 3 `invalid_reading`.

`corpus-cards plan PROFILE --corpus FILE... --selection FILE SNAPSHOT STATE --output REQUEST`
writes an immutable request for `managed plan REQUEST`. It captures the snapshot,
adopted baseline and consumed input digests. An identical rerun is a no-op; different
bytes at the same output exit 3 `exists`. Inputs and their lock paths cannot be outputs.
The command does not change selections, managed state or the destination.

Eligible bound selections propose approved content and retained-slot payloads. Ineligible
anchored selections carry their unchanged anchored fields with status `withheld`.
For anchored notes, `Profile` comes from the anchor. Tag origins are preserved, and
`Personal Notes` is never proposed. Unanchored exercises outside the bound managed set,
and ineligible exercises without anchors, are reported in `not_imported`. An eligible missing bound
member is an unsupported create; a previously anchored note that disappears requires
destination reconciliation instead. Only explicitly deselected anchored corpus IDs
propose retirement, which remains an unsupported structural effect, not deletion.
Switching target language with a new selection never retires old-language notes.

Use `managed plan`, separate operation-bound `managed approve`, and `managed emit`
for the offline CSV handoff. Native import is manual; `managed observe` or `reconcile`
is required afterward. Selection/destination binding drift exits 4 `binding_drift`;
corpus/profile mismatch exits 3 `profile_mismatch`. Stale fact diagnostics can exit 1
while still writing a request containing withheld proposals.

### Legacy exceptions (not envelope commands)

`claims list`, `claims record` and `claims inspect` keep their v0.2.1 JSON
and codes for deck and corpus inputs. Failures exit 1, except rejection of
corpus `--value`, `--evidence` or `--selected-sense` exits 3. Invalid batch
items still exit 1 and Click usage errors exit 2. All other legacy commands
retain their APIs, output and exit behavior; there is no envelope retrofit.

### Commands added in v0.5.1 (not envelope commands)

These commands do not emit `latinitas-cli-result` either. With `--json`, the `claims`,
`streams`, `delegation` and delegated `authored` and `pipeline` commands print one JSON object
on stdout. If they fail, that object has `diagnostics` with `code`, `item` and `message`, and the
exit code is 1. Usage errors exit 2 without JSON. Notices may appear on stderr in both cases.

| Command | JSON result and exit codes |
| --- | --- |
| `claims export-review SOURCE --out SHEET` | `exported`, `suggested`, `without_suggestion`. Writes the [review sheet](reviewed-claim-cli.md); an existing file is refused with exit 1. It contains open claims, with `--all` also decided ones |
| `claims import-review SOURCE --sheet SHEET` | `recorded`, `accepted`, `rejected`, `blank`, `stale_rejections`. Any faulty row exits 1 with a diagnostic for it and records nothing. Repeating an imported sheet is a no-op |
| `claims archive-stale SOURCE` | Without `--entry` or `--all` it only lists `entries`. Stale rejections must be named with `--entry` |
| `streams confirm`, `list`, `recover` | `confirm` returns `status`, `stream_id`, `directory`, `state` and `notices`. It writes nothing without a terminal or `--confirm` (exit 2), or while a state file next to the input needs a choice (`state_choice_required`, exit 1). See [source streams](source-streams.md) for the codes |
| `delegation create`, `extend` | The scope and the statement go to stderr. Without a terminal, pass `--confirm-statement`; otherwise the command exits 2. **Only the person named in `--commissioned-by` may confirm**, so an agent must not pass the option without that person's explicit instruction for this scope |
| `delegation revoke`, `show`, `reauthorize` | No confirmation. A revocation cannot be undone |
| `pipeline review-request`, `authored review-request` | Reads only. Give the reviewer the value of `packet` and nothing else |
| `pipeline record-delegated`, `authored record-delegated` | One result per card with `state` and `reason`. A withheld card is a result and exits 0. A card with `state: not_stored` exits 1. The [codes](delegated-review.md#what-the-codes-mean) are not a closed list |
| `authored preview --delegated`, `authored export --delegated` | Show or write only what delegated review accepts; without the option both work as before |
| `preview --profile FILE --json` | A `latinitas-skip-report`, with one entry in `notes` for each source note. A source or profile that cannot be used gives JSON with `status: error` and `message` on **stderr** and exit 2. A path that does not exist is a usage error without JSON |
| `preview --profile FILE --report-csv PATH` or `--report-table` | The same report as CSV or text. Each excludes `--json` |
| `reference-setup --format json` | A `latinitas-reference-setup` with fields, templates and CSS. `--out` refuses an existing file with exit 2 |

`setup` has new options for parsing, noun and adjective cards, terminology and presentation. They
follow the prompt rules above. `generate` and `preview` accept `--checkpoint` and
`--nominal-checkpoint`; `generate` writes a second CSV, `*.nominal.csv` or `--nominal-output`, for
decks with noun and adjective cards.

## Writers and schemas

New writers reject direct, symlink and hard-link aliases to protected paths.
Locks are exclusive, nonblocking `<path>.lock` files, never unlinked; multi-file
locks are acquired in lexical resolved-path order and held through replacement.
Stage and fsync every output before beginning a multi-file replacement, then
fsync each parent directory after replacing its file. Multi-file replacement
is recoverable, not atomically visible across paths. Expected filesystem errors
are `unreadable` (3), contention is `busy` (4), and a different existing artifact
is `exists` (3); identical bytes are a no-op. Legacy writers are unchanged.

Structured hashes use UTF-8 canonical JSON (sorted keys, Unicode preserved,
compact separators, no floats) and a `sha256:` prefix. Regenerate registered
schemas with `uv run python scripts/export-json-schemas.py`; tests check drift
and exercise the exporter in a temporary directory, never rewriting committed files.

## v050 command and schema boundaries

The preceding envelope/exit/diagnostic registry belongs to the envelope commands,
not every command added after v0.3. `pipeline` and `curated` do **not** emit
`latinitas-cli-result`. Do not parse their success or outcome as that envelope.
See [development workflows](v0.5.0-workflows.md) for runnable inputs and
[the approved strict contracts](v0.5.0-contract-proposal.md) for record fields.

| Surface | Actual interface |
| --- | --- |
| `pipeline validate/adapt/preview/export/handoff` | `--json` selects JSON; default is readable key/value output. Callback input/filesystem failures emit `diagnostics` with `code`, `item`, `message`, exit 1. There is no `ok`/`exit_code` envelope. |
| `pipeline run/resume/stage/cancel/reconcile-call` | Same JSON option; execution problems can be reported inside a successful callback. Inspect status, stages, processing outcomes and `complete`, not exit 0 alone. `run`, `resume` and executing `stage` write `report.json` and `review.md`, return their pair state as `review`, and without `--json` print only counts and both paths. |
| `pipeline report` | Reads saved execution JSON and the `review.md` pair state without writing; `outcome_report` wraps `schema_version: 7` (historical 1/2 equal the profile version, 3 lacks review fields, 4 lacks actionable review context, 5 lacks the CLTK resolution, 6 lacks adaptive chains; all stay readable), strict `record` and `details`. Card outcomes add `review` (captured assertions, binding, versions, available bound analyzer comparisons and full digest) and fixed `guidance`; non-card work has null values. Pair freshness does not establish current-card freshness. Readable mode prints the short counts and both paths, then groups reasons. Historical snapshots without outcomes stay legacy (notice and both paths only), not invented v1 records. |
| `pipeline review-packet` | Reads one current card: `latinitas-human-review-packet` v2 leads with rendered prompt/answer and fixed `guidance`, then complete `review` context, `run_id` (the run directory's export-receipt ID, not the `pipeline report` `run_id`), binding, every assertion, `current` state, `reviewed_sha256`, an inert `evidence_template` and a `requires` note. Writes nothing, including to saved v1 packets. Recommendations are not decisions or acceptance evidence. |
| `pipeline review` | Records one person's whole-card `accepted`/`withheld` decision. Requires `--reviewed-sha256`, `--decision`, `--evidence` (strict `latinitas-human-review-evidence` v1 or v2, as in the packet), `--reviewer`, `--reason` and `--attest-human-review`. Agents may prepare the evidence file; they must not pass the attestation flag or choose the decision, reviewer or reason without the user's explicit authorization for that exact `reviewed_sha256`. Identity is self-asserted and the flag is procedural; the tool cannot verify who passed it. Success includes `origin: human`, `prepared_by` and `report` (`not_refreshed` when the report write fails after recording). Refusals use stable message prefixes such as `attestation_required`, `stale_review`, `invalid_evidence`, `evidence_mismatch`, `unknown_card`, `review_exists` and `review_not_recordable`. Orchestrated runs refresh `report.json`/`review.md` through the `select` stage, which writes no other decision. |
| `pipeline migration-plan/confirm-layout` | Same JSON option; migration is data, confirmation an explicit installation attestation, neither an Anki write or verification. |
| `curated validate` | Text validation summary; not export authorization. |
| `curated preview/export` | JSON on stdout without `--json`; failures use escaped `Curated input error:` on stderr and exit 1, not structured envelope diagnostics. |
| `curated review` | Text without `--plan` (intake decisions only); JSON with `--plan` (rendered decisions supported). Same callback error behavior as preview/export. |
| Click/Typer usage | Parse errors exit 2 before callbacks; do not expect JSON. |

Authoritative version sources (package version is independent of document version):

| Data | Version and source |
| --- | --- |
| Deck profile | Existing `DeckProfile` in `profile.py`; do not upgrade a historical profile implicitly. v0.5.0 refuses a profile that contains a setting of v0.5.1 ([list](upgrade-v0.5.1.md#what-v050-does-with-files-from-v051)). |
| Decision file | `<source>.claims.json`, `claim_sidecar`. Deck decisions: v1; v3 once entries are archived; v4 with the first decision recorded by v0.5.1, whose entries name their note, role, kind and row. Phrase and form-parsing decisions stay v1, corpus decisions v2. A reader refuses a version it does not know and changes nothing. |
| Skip report | `latinitas-skip-report` v1, `skip_report`; the CSV names the same format and version in each row. |
| Source stream | `latinitas-source-stream` v1, `source_streams.StreamRecord`, stored as `stream.json` in `<profile>.streams/`. |
| Reference setup | `latinitas-reference-setup` v1, `reference_templates`; `layout` and `css_version` in it are the versions of the note type. |
| Delegated review | `latinitas-review-mandate`, `latinitas-mandate-revocation`, `latinitas-card-projection`, `latinitas-checking-policy` and `latinitas-review-packet`, all v1, in `delegation_records`. |
| Pipeline profile | `latinitas-pipeline-profile` v1 to v4, `pipeline_profile.PipelineProfile`; hashes bind deck profile and input bytes, resolved recipes must match preset/overrides. |
| Phrase inputs | Legacy v1 unchanged; explicit v2 adds binding, role evidence and `v050-support/1`, `phrase_inputs.PhraseInputV2`. |
| Explicit objectives | `latinitas-grammar-objectives` v1, `pipeline_consumers.Objectives`; not approval or provider response. |
| Acceptance/stages | `latinitas-acceptance`/`latinitas-stage` v1, `acceptance_records.Acceptance`/`Stage`. A delegated decision is `latinitas-acceptance` v2, `delegation_records.DelegatedAcceptance`, always with `origin: agent-delegated`; the reader of one version refuses the other. Binding and version validity precede semantic eligibility. |
| Whole-card review | Evidence file `latinitas-human-review-evidence` v1, or v2 with `analysis_sha256` if the card has a CLTK analysis; use the version in the packet's `evidence_template`. Provenance stage `latinitas-human-review-provenance` v1, `human_review.ReviewEvidence`/`AnalysisReviewEvidence`/`ReviewProvenance`. Decisions stay `latinitas-acceptance` v1 with reason `human-review-1-accepted` or `human-review-1-withheld`; only those, and any decision carrying a provenance-format stage, require the provenance stage. Stored per run, content and implementation versions. |
| Policy/support | `acceptance_registry.POLICY_REGISTRY`, `AUTHORIZATION_HISTORY`, `SUPPORT_REGISTRY`; installed policies are `v050-disabled` revision `1` with an empty scope, which accepts nothing, the three `v051-bounded-de-20261231-…` policies, and the three `v050-bounded-de-20261204-…` policies, which match only the v0.5.0 code. An enabled policy accepts exactly the cards recorded with it; see [saved profiles](upgrade-v0.5.1.md#pipeline-profiles-that-name-an-automatic-policy). Support `v050-support/1`. No run file registers authority. |
| Report | `latinitas-pipeline-report` v1 to v4 (equals the profile version), `pipeline_reporting.PipelineReport`; wrapper `Reporting` writes schema_version 7; it is not another CLI envelope. |
| Receipt | `latinitas-export-receipt` v1, `export_receipts.ExportReceipt`. Pipeline runs that exported a card with a delegated review and delegated authored exports write v2, `ExportReceiptV2`, in which each card names its mandate or `null`. Selection receipts are separate `pipeline_batches.Receipt` v1. Card identity is `(note_id, card_key)`, not card_key alone. |
| Curated | `latinitas-curated`, `latinitas-curated-permission`, `latinitas-curated-approval`, `latinitas-curated-recipes`, all v1; models `curated.CuratedInput/Permission/Approval`, `curated_cards.RecipePlan`. |
| Layout | Grammar defaults to `grammar-v1` v1; curated defaults to `curated-v1` (`curated_cards.TEMPLATE_SHA256`). Both support explicit family-specific `acceptance-1` v1 with exact digest; this is not a profile schema upgrade or installed template migration. |

`json_schemas.SCHEMAS` is the authoritative **published schema registry**. Its
exporter currently includes the curated formats but not the pipeline profile,
acceptance, stages, objectives, report, receipt, stream or delegation models. Obtain those schemas
from the named model's `model_json_schema()`, not a guessed committed filename.
The disposable runner writes both registry schemas and the profile/report/wrapper
schemas to its own `schemas/` directory without extending the published registry.
Validate wire JSON through `read_json`/`model_validate_json`; strict Python models
use tuples internally, while JSON arrays remain arrays on the wire. Schemas alone
cannot validate binding freshness, evidence applicability, permission or authority.

Unlike the envelope-era `sha256:` hashes described above, the v050 strict records
use **bare 64-character lowercase SHA-256 hex** (`acceptance_records.Hash`). Their
structured digest is canonical UTF-8 JSON with sorted keys and preserved Unicode;
file references hash actual bytes. Do not add/remove a prefix across formats.

`cli_contract.Code` remains the closed envelope diagnostic registry; it is not an
outcome-reason registry. `pipeline_reporting.OutcomeClass` has exactly
`not_generated`, `deferred`, `withheld`, `processing_failed`,
`accepted_unselected`, `exported`. `StageState` has `pending`, `running`,
`succeeded`, `failed`, `cancelled`, `unknown`, `deferred`. Outcome `reason` is a
nonempty string, **not a closed enum**: preserve unknown reasons and associated
IDs instead of silently mapping them to rejection. For example
`missing_token_bound` is deferred processing, `policy_not_enabled` is withholding,
and `acceptance_or_rendering_changed` is an installed-material handoff reason.
`exported` means selected into a receipt-backed CSV, never imported into Anki.
An optional processing failure may coexist with independent eligible authority;
inspect `details.processing_outcomes` even when cards exported. Read-only reports
do not reset budgets, renew approval or perform native resolution.
