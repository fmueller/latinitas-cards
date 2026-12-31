# Bounded grammar cards

For a runnable disposable setup, stage/run/resume commands and the distinction
between processing limits and output batches, see [v0.5.0 workflows](v0.5.0-workflows.md).
The [native receipt](v050-t201-native-receipt.md) records the bounded German Linux
Desktop checkpoint; broader scenarios in the [native kit](native-v050-acceptance.md)
are not all executed.

**What is accepted automatically:** three installed policies, whose names start with `v051-bounded-de-`,
accept the exact German cards recorded with them and nothing else. They replace the
[policies of v0.5.0](v0.5.0-bounded-acceptance.md), which no longer accept a card in v0.5.1. If your
profile names one of those, [change it](upgrade-v0.5.1.md#pipeline-profiles-that-name-an-automatic-policy).
Every other card needs a human or a [delegated](delegated-review.md) review. Earlier implementation
receipts below describe their dated disabled-policy checkpoints. They do not qualify whole recipes,
decks, hosted, English or phrase output. The broader protected study is deferred.

`pipeline` is an opt-in consumer of the shared evidence store. Preview/export and
reporting are offline; orchestration requires explicitly configured providers and
qualified token accounting before dispatch. No production deployment is qualified
yet. It does not install analyzer resources, approve a policy, install templates,
or modify Anki. With the `v050-disabled` policy, and for every card that an enabled policy does
not record, all-pass automatic analyses alone cannot enable ordinary learning CSV output.
Bound, complete human review is separate authority. Generic curated claims are
not supported by this consumer.

## Inputs and selection

Use the approved `latinitas-pipeline-profile` version 1 shape in
[the contract](v0.5.0-contract-proposal.md#2-proposed-public-commands-and-profile). It commits to
the source deck profile and input files by SHA-256. The phrase input is an explicit
version 2 upgrade of `phrase_inputs`: entries and patterns retain their original
shapes, forms add `source_role` and `role_evidence`, and the input adds its current
`binding` and `registry_version: "v050-support/1"`. A confirmed source identity,
CSV scope and current mapped source cells are required. No positional fourth-part
guess upgrades a form to PPP. A profile must explicitly map the `ppp` role and the
form must carry corroborating role evidence and perfect/passive nominal analysis.

The default recipes are `form_translation`, `ppp_translation` and
`phrase_translation`. An unambiguous single-sense source form gets one translation
objective; an explicit objective replaces that default for the same form/recipe.
Translations and their alternatives are reference guidance for self-assessment,
not universal grading strings. Built-in form-sensitive gloss proposals cover the
`love/lieben`, `girl/Mädchen` examples and confirmed `loved/geliebt` PPP meanings.
Other inflected meanings need an explicit form-translation reference, not a bare
lemma gloss. Recognition is independently selectable; it retains
isolated readings or withholds an unanswerable requested distinction.

`grammar-study` explicitly selects `verb_production`, `noun_declension`,
`adjective_declension`, `formation_rule_recall`, `component_explanation` and
`mnemonic_recall`. Missing curated content is reported, not fabricated. Curated
rehearsal integration is separate work. Saved overrides precede CLI overrides;
same-level include/exclude conflicts and unknown recipes fail validation. Neither
production nor the preset enables `form_cloze` or `phrase_form_cloze`.

### Version 3 form-only production

New runs may use profile version 3 for the existing opt-in production recipes.
The strict profile adds `production_presentation`: `answer-only` when omitted,
persisted explicitly in the effective profile, or `supported-details`. The former
shows the question and Latin answer; the latter adds only the existing
Stamm/Basis line. Optional objective explanations are recorded as omissions before
checking, not taught. Required caveats stay displayed and need their own evidence.
No default recipes change. Version 1/2 rendering and accounting remain unchanged;
changing a saved run's profile version is rejected, not a migration.

Version 3 requires `processing.mode`: `ordinary` without an `accounting` key, or
`estimated` with the existing complete `accounting` record. Existing processing-key
requirements, defaults and limits are unchanged. Estimated development/evaluation custody
cannot become ordinary learning authority; hosted permissions still bind the exact
configuration. There is no profile-generator command.

V3 production also requires current bound CLTK analysis before a whole-card human
acceptance can become eligible. Its review evidence uses version 2 and binds the
analysis digest; changed analysis requires a fresh review packet and evidence.
Legacy review evidence and the complete-card content digest are unchanged.

To try this on disposable data, first run the fixture builder documented in
[the walkthrough](v0.5.0-workflows.md). Explicitly author a **new** profile beside
its inputs; do not overwrite the original or resume its run:

```sh
uv run python - <<'PY'
import json
from pathlib import Path

base = Path('.amp/in/orb-backup/v050-example/de')
profile = json.loads((base / 'pipeline.json').read_text())
profile['version'] = 3
profile['production_presentation'] = 'answer-only'
profile['processing']['mode'] = 'ordinary'
assert 'accounting' not in profile['processing']
profile['preset'] = None
profile['recipe_overrides'] = {
    'include': ['verb_production'],
    'exclude': ['form_translation', 'ppp_translation', 'phrase_translation'],
}
profile['recipes'] = ['verb_production']
(base / 'production-v3.json').write_text(json.dumps(profile, ensure_ascii=False))
PY
demo=.amp/in/orb-backup/v050-example/de
uv run latinitas-cards pipeline validate --profile "$demo/production-v3.json" --json
uv run latinitas-cards pipeline adapt --kind phrase-inputs \
  --profile "$demo/production-v3.json" --objectives "$demo/objectives.json" \
  --output "$demo/production-v3-run" --json
uv run latinitas-cards pipeline preview --run "$demo/production-v3-run" --json
```

Set `production_presentation` to `supported-details` in another new profile/run
to compare. `amāre` → `amās` shows no stem in answer-only; supported-details adds
`Stamm/Basis: amā`. `laudāre` → `laudant` remains a candidate without a fabricated
`laudā + nt` split. Non-attested lexemes such as laudō, īnsula and via do not gain
automatic authority: quantities stay exact and absent references stay unresolved.

New v3 runs use execution v2: `pipeline run` requires explicitly provisioned local
`--library-resources` and optionally a strict `--analysis-config FILE` selecting
`default` or `perseus`. Preparation refuses a missing or incomplete package instead of
publishing a run; runs prepared earlier keep T-266's adapter and still withhold affected
cards. Neither path downloads models or calls a provider.
CLTK unknown is not agreement or quantity evidence. Only independent complete
rules/references can pass the source v2, target v2 and full rendered v2 label
assertions. Execution v2 records a `latinitas-cltk-resolution` v1 record (predicate
`independent-complete/1`) beside each source and target comparison. A retained
disagreement, including a fully mapped token split, becomes `reference-resolved`
only when every displayed assertion already has a passing independent rule check
citing the digest-pinned Bennett sections applicable to that assertion's own attested
paradigm cell (shared constraint sections do not count; caveats and other assertions
without an attested cell stay unresolved); corroboration or unknown with that support is
`independently-supported`.
Otherwise the comparison stays `unresolved` and the card withheld. A failed or open
independent check never passes because CLTK agrees, analyzer output and prepared
queries never count as references, and unavailable analysis stays unavailable.
The whole-card human review (`pipeline review`, fresh non-analyzer evidence for every
displayed assertion) applies per bound comparison as follows; the card needs every
comparison to qualify. Recording and the retained reader enforce the same rule.

| Raw CLTK comparison | Independent check passes with applicable reference | Independent check fails | Independent support unresolved or missing |
| --- | --- | --- | --- |
| corroboration | `independently-supported`; review or an enabled policy may accept | human review allowed; resolution stays `unresolved` | human review allowed |
| unknown | `independently-supported`; review or an enabled policy may accept | human review allowed; resolution stays `unresolved` | human review allowed |
| disagreement, including a fully mapped split | `reference-resolved`; review or an enabled policy may accept | human acceptance refused when recording (`required_cltk_analysis`) and withheld by the retained reader | human review allowed (uncontradicted linguistic gap) |
| unavailable | refused | refused | refused |

Human review never changes the retained raw outcome or resolution, and it never
bypasses changed sources, unsafe mapping, missing/stale analysis, unavailable
resources/isolation or attempted communication. A review records a decision, not
evidence that the card's Latin is correct.
Applicable evidence remains limited to attested porta/amō/bonus cells.
Presentation, assertions and analyzer/resource bindings invalidate affected reuse
and human reviews. The installed automatic policy is still disabled; this example
neither qualifies it nor enables learning export. Real-resource acceptance belongs
to the separate integrated checkpoint.

### Explicit CPU resource setup and offline verification

Only run the following setup after authorizing package/model downloads. These
commands contact package hosts and Stanford/Hugging Face model hosts; `--offline`
applies to the subsequent pipeline execution, not resource acquisition. Models
are local environment resources, not source-deck data or files to commit.

```sh
uv sync --locked --dev --extra annotate
mkdir -p .amp/in/orb-backup
uv run --extra annotate python - <<'PY'
from pathlib import Path
import stanza

resources = Path('.amp/in/orb-backup/cltk-latin').resolve()
stanza.download(
    'la', model_dir=str(resources), package='default',
    processors='tokenize,pos,lemma,depparse',
)
PY
uv run --extra annotate latinitas-cards pipeline run \
  --profile "$demo/production-v3.json" --objectives "$demo/objectives.json" \
  --output "$demo/production-v3-offline" --offline \
  --library-resources .amp/in/orb-backup/cltk-latin --json
```

Use a new output directory. Keep `resources.json` and the complete `la/` tree
together, including the selected MWT and pretrain dependencies. The production
adapter checks the selected model checksums before loading stock CLTK, fingerprints
the tree before and after analysis, and denies network operations before importing
optional libraries.

A successful setup or CLI exit does not establish card acceptance. Inspect
`report.json`, `review.md` and the bound CLTK comparisons. Missing resources,
normalization changes, token misalignment and model contradictions withhold the
affected cards. Do not remove macrons or alter quantities to match a model.

Execution v2 runs the stock CLTK worker under `linux-netns-seccomp/3` isolation on
Linux x86-64 only, with ordinary CPython. Stock CLTK analysis qualifies exactly two
runtime profiles: CPython 3.13.5 and 3.14.7 with the interpreter and source hashes
pinned in [the execution-v2 contract](v0.5.0-cltk-execution-v2.md#31-qualified-platform-information-refusal-candidate),
for example uv's `cpython-3.14.7-linux-x86_64-gnu` build. Select one with
`uv sync --locked --dev --extra annotate --python PATH` before setup. Other
3.13/3.14 patch releases or builds still run isolated, but stock CLTK's platform
probe is then an unqualified process launch, so each analysis is unavailable.
Other architectures (including aarch64), free-threaded builds and hosts without
unprivileged user/network namespaces, seccomp or the required executable memory
fail as setup-unavailable. There is no unisolated fallback and no custom
interpreter is required. Each worker may record local socket-creation/loopback-bind
capability probes and at most one qualified, never-executed `uname -p` refusal;
every communication attempt or other process launch makes its analysis unavailable.

The [T-269 integration receipt](v0.5.0-cltk-integration.md) records the fresh
execution-v2 runtime/resource evidence and keeps the earlier execution-v1 results.
Those historical runs counted urllib3's import-time IPv6 socket probe as a denied
attempt and were unavailable. Do not pre-import optional libraries, reset audit
counts or weaken the guard to turn such a result into a pass.

### Version 4 adaptive model chains

Profile version 4 is an explicit opt-in for the five model-assisted recipes
(`form_translation`, `ppp_translation`, `phrase_translation`, `phrase_recognition`,
`phrase_form_cloze`). The [frozen contract](v0.5.0-adaptive-model-chains.md) defines
it. It has exactly the v3 keys, including the required `processing.mode`, and keeps
v3's defaults and presets. There is no profile-generator command and no conversion:
write the JSON yourself for a **new** run. A saved run's version cannot change.

```sh
uv run python - <<'PY'
import json
from pathlib import Path

from latinitas_cards.pipeline_profile import RecipeOverrides, resolve_recipes

base = Path('.amp/in/orb-backup/v050-example/de')
profile = json.loads((base / 'pipeline.json').read_text())
profile['version'] = 4
profile['production_presentation'] = 'answer-only'
profile['processing']['mode'] = 'ordinary'
assert 'accounting' not in profile['processing']
profile['preset'] = None
overrides = RecipeOverrides(include=('form_translation', 'form_recognition'), exclude=())
profile['recipe_overrides'] = overrides.model_dump(mode='json')
profile['recipes'] = list(resolve_recipes(None, overrides))
# Both endpoints are required; an assisted recipe without them has no graph.
endpoint = {'url': 'http://127.0.0.1:8080/v1/chat/completions', 'provider': 'openai',
            'model': 'local-model', 'locality': 'local', 'credential_ref': None}
profile['providers'] = {'proposal': endpoint, 'counter_check': endpoint}
(base / 'adaptive-v4.json').write_text(json.dumps(profile, ensure_ascii=False))
PY
demo=.amp/in/orb-backup/v050-example/de
uv run latinitas-cards pipeline validate --profile "$demo/adaptive-v4.json" --json
uv run latinitas-cards pipeline run --profile "$demo/adaptive-v4.json" \
  --objectives "$demo/objectives.json" --output "$demo/adaptive-v4-run" --prepare-only \
  --library-resources .amp/in/orb-backup/cltk-latin --json
```

A v4 run always prepares execution v2, so it needs the local CLTK resources from
[the setup below](#explicit-cpu-resource-setup-and-offline-verification) and accepts
the same optional `--analysis-config`. Without them, preparation refuses. Use
`pipeline stage`/`resume` as for other runs. No installed adapter qualifies a token
bound, so an ordinary-mode stage on a real endpoint defers with
`missing_token_bound` and sends nothing. The dispatch path is exercised only by the
loopback engineering tests, which use synthetic bounds and no model:

```sh
uv run pytest -v tests/integration/adaptive_runtime_test.py -k public_v4
```

Each assisted card runs a proposal (`adaptive-proposal/1`, `proposal` endpoint), then
a blind counter-check (`adaptive-blind/1`, `counter_check` endpoint). The
counter-check gets the same root projection and never sees the proposal.
Interpretation is unused. The six rule-only recipes make zero calls
(`rule_only_no_model_additions`). A phrase skips with `reference_solved_phrase` only
when pinned references or rules prove every displayed assertion. No current resource
meets that bar, so real phrases run both stages. An assisted recipe missing an
endpoint is reported `not_generated` with `adaptive_graph_requires_endpoints` and
uses a `max_source_units` slot, like other processing limits. Curated recipes stay
outside this pipeline.

| Endpoint | Path | Corrections per stage |
| --- | --- | --- |
| hosted `openai-json-schema` / `openai` | Pydantic AI Agent | ≤ 2 |
| local `openai-json-schema` / `openai`; local or hosted `ollama`, `latinitas-json/1` | strict custom reader | 0 |

Every route refuses a request over 16,384 bytes before sending. Pre-send retries
follow `processing.retries` (default 1, at most 2) per output step. With `retries: 2`,
one card is capped at 6 sends and 18 transport attempts when both stages are hosted,
2 and 6 when both are local, and the sum of the stage rows for mixed routes. The
disclosed graph states the actual caps. Run,
permission, token and deadline limits apply on top, and the lowest wins. Hosted stages
need a `latinitas-hosted-permission` v5 (ordinary) or v6 (estimated) record binding
the disclosed graphs and initial requests. Older permissions never authorize a v4
graph. A hosted correction resends the disclosed root request, appending only that
stage's own answer and allowlisted validation feedback. Custom routes never correct.
`--retry-unknown` is refused on v4. An unknown call stops its route until
`pipeline reconcile-call` retains or abandons it. It stays charged either way, and its
stage never restarts in the run.

Schema-valid output is not correct Latin, and agreement between the stages is not
acceptance: `authorizes_acceptance` stays false, and no installed policy changes. Code
maps answers onto the card's assertions. Translation readings and role tables answer
the translation/roles claims; wording not on the finite reviewed meaning projection
stays unresolved. Recognition and cloze compare only the target component of the
rule-proven construction, not the whole phrase. Explanations, rendered sides and the
recognition contribution are never model-checked. They keep their rule checks or
whole-card human review. Analyzer readings in the evidence registry are shared
hypotheses of both stages, not independent corroboration.

Reuse and invalidation are offline. `pipeline report` and `review-packet` only read.
`resume` reuses an exact completed stage without a send or charge. The stage identity
binds the endpoint, route, graph, root task and stage request. The root task binds
`config_sha256`, which digests the run's graphs and the checker implementation, so
code changes to prompts, schemas or the mapper also count. A resume whose graph or
endpoint changed never reuses or re-sends: the stage reports `chain_not_restartable`
(or `prerequisite_artifact_invalid` when a changed scope breaks a prerequisite), and the
card is not evaluated. Changed profile inputs are refused. Changed CLTK resources make
the analysis unavailable and change the card's `reviewed_sha256`, so earlier human
reviews do not transfer. To roll back, stop resuming the v4 run and start a new v3
run. The v4 run keeps its calls, charges and reports readable, and nothing converts it
or relabels its output as legacy.

## One-objective proposals

`--objectives` names a strict `latinitas-grammar-objectives` version 1 document
with `forms` and `phrases` arrays. These are local proposals, not acceptance
records or an orchestration/provider protocol. Each form item has exactly:

```json
{
  "object_key": "present-contrast",
  "entry": "confirmed-source-id",
  "sense": "love",
  "form": null,
  "anchors": ["present", "infinitive"],
  "recipe": "verb_production",
  "target": {"person": "2", "number": "singular", "tense": "present", "mood": "indicative", "voice": "active"},
  "distinction": "analysis",
  "context": "",
  "translations": [],
  "explanation": "",
  "caveats": [],
  "evidence": []
}
```

Entries, senses and anchors name the bound input, not free-text lemmas. The
consumer corroborates every anchor against current source cells. An evidence-free
objective can use confirmed entry/sense/role evidence, but that evidence is not an
automatic semantic approval. Every rendered assertion still needs current authority.

Finite derivation rules are regular first-conjugation present active indicative
from confirmed first-person/infinitive anchors, first-declension case/number from
nominative/genitive singular, and regular `-us/-a/-um` adjective agreement from
three gender anchors. Confirmed masculine nominative singular PPP can use the
same regular adjective rule. The references are Allen and Greenough (DCC/Ayer
2014), first conjugation, first declension and first/second-declension adjectives.

Three words get their usual form where it differs from the regular one:

| Anchors | Cell | Form | Evidence |
| --- | --- | --- | --- |
| `meus, mea, meum` | vocative singular masculine | `mī` | Allen and Greenough §145 |
| `fīlia, fīliae` | dative and ablative plural | `fīliābus` | Allen and Greenough §43e |
| `dea, deae` | dative and ablative plural | `deābus` | Allen and Greenough §43e |

The whole word must match; long and short marks and a capital first letter make no
difference. As with regular endings, the new ending keeps its long mark beside
unmarked anchors: `filia` gives `filiābus`. These cards have no Stamm/Basis line and no
stem claim, because the regular stem does not explain the form.

If the phrase input lists forms of the same entry with exactly the target features, the
card uses one of them. The form that the objective names wins, even if it cannot make a
card. Otherwise the usual form wins, then the regular one, then the first usable listed
one. `fīliīs` and `deīs` keep the regular rule and stem line. Any other form, such as
`filiis`, has no rule and must occur in the source fields. A vocative `meus` is not usable,
because the prompt already shows it. If no listed form is usable, there is no card, and
preview gives the reason for the first one.

These rules propose individual requested cells, not exhaustive paradigms. They
require applicable evidence at acceptance; an ending alone is not authority.
Unsupported or contradictory anchors/cells are reported. Targets need not already
occur in the source: `amāre → amās/amant`, `puella → puellam/puellārum`,
`bonus → bonam/bona` are contrasting examples. Verb prompts specify all five
features; noun prompts specify case/number, adjectives also gender. Answers and
stems are kept off production fronts.

For translation, recognition or cloze, `form` names an explicit source form;
`anchors` can be empty. Clozes require exactly one `____`, an unambiguous complete
target, a non-leaking lexical cue, and explicit recipe opt-in. PPP recognition and
PPP translation use their distinct recipes; PPP production uses opted-in
`adjective_declension`, and PPP clozes use opted-in `form_cloze`.

Each phrase item has `object_key`, an existing `Selection` under `selection`,
`recipe`, `target`, `distinction`, and an existing contextual `Reference` under
`reference`. The four supported families reuse existing government, agreement,
sense and valency checks and the shared phrase renderer: preposition–noun,
noun–genitive, adjective–noun, and active verb–noun mini-clauses. Translation has
`target: null, distinction: "meaning"`; recognition/cloze names a constituent role
and a non-meaning distinction. References enumerate complete contextual readings,
translations, alternatives, role contributions and explanations. No corpus syntax
or new vocabulary is discovered.

## Preview and manual CSV

```bash
uv run latinitas-cards pipeline validate --profile pipeline.json
uv run latinitas-cards pipeline migration-plan --json
uv run latinitas-cards pipeline adapt --kind phrase-inputs --profile pipeline.json \
  --objectives objectives.json --output run --preset grammar-study --save-profile study.json
uv run latinitas-cards pipeline preview --run run --json
uv run latinitas-cards pipeline preview --run run --include-recipe ppp_recognition --json
uv run latinitas-cards pipeline export --run run --output new-cards.csv --json
```

Preview-only overrides never mutate an existing run. To export different recipe
choices, supply the saved profile with `export --profile`; existing acceptance
is reusable only where its linguistic binding is unchanged. Explicit object keys and
recipe/target/distinction identify exercises; changing wording or authority does
not allocate another semantic identity. Legacy v1 inputs, layouts, identities and
German characterization outputs are unchanged.

Each contrasting target is a distinct exercise note. Compatible recipe slots on
one exercise note are merged into one CSV row; CardKey never substitutes for the
first-field note identity. A continuation row preserves currently eligible,
previously emitted sibling slots on each touched note; `exported` counts only new
CardRefs and `carried_siblings` lists those retained fields. Processing ceilings
count selected objectives, including automatically enumerated source-form
objectives, after filters. Supported phrase bindings are explicit, never a Cartesian product.
The versioned `selection-v1` ranking visits source identities and patterns in lexical
order, then role/form keys. `variants_per_binding` bounds supported alternatives
within a pattern's entry/sense role tuple, not the number of standalone exercises.
Duplicate CardRef pairs are suppressed; conflicting representations are withheld.
After acceptance, equivalent assertion sets are suppressed only within the same
source/object, recipe, target, language and tested distinction. Visible text alone
never merges different learning objectives or source notes.

### Full output and optional batches

With sufficient processing limits, the default `selection.output_limit: null`
exports all eligible selected cards, including more than 20. A positive
`--output-limit` overrides the profile's output limit, after filtering, processing,
acceptance and suppression. Legacy phrase `max_exercises` is not an output quota.
Preview/export expose `suppressed`, `accepted_unselected` and
`deferred_source_work` separately; deferred objectives are not linguistic rejections
or counts of undiscovered candidates. Provider ceilings remain separate; these
offline consumers never send requests or renew provider budgets.

```bash
uv run latinitas-cards pipeline export --run run --output batch-1.csv --output-limit 10 --json
# Use the returned receipt_id, not an offset, to request the next batch:
uv run latinitas-cards pipeline export --run run --output batch-2.csv --output-limit 10 \
  --after-receipt RECEIPT_ID --json
```

Repeating either request replays its receipt and original files, even if a new
output path is supplied. It never silently advances. Receipts bind ordered CardRef
pairs, effective options, snapshot and output hashes; identical slot keys on
different notes remain distinct. Every committed ancestor output is hash-checked
on continuation, reconciliation and replay; retain those CSV files. Tampered output
and foreign/stale predecessors are rejected. Files from another batch are never overwritten. Run-local locking
rejects concurrent export/decision writers with `run_busy`; a durable staged
publication recovers before another batch. Recovery rechecks current eligibility,
and does not publish a staged batch after its snapshot becomes stale. A retained
private stage establishes output ownership by file identity, not equal bytes;
an unrelated destination is preserved and reported as a conflict.

For renewed processing limits or confirmed source changes, pass an updated hashed
`--profile` to preview, `stage decide` and export. Changed entries invalidate their
dependent assertions, while unchanged entries retain valid decisions. A changed
selection/eligibility snapshot requires `--reconcile-receipt RECEIPT_ID`, not
`--after-receipt`. Reconciliation carries forward previously emitted pairs,
separates retained from now-ineligible pairs, and selects only the remainder.
This is local selection history, not an installed-card retirement or destination
handoff. No source edit or batch can enable an automatic policy.

Complete application analyses can be placed in `run/analyses/` and projected
through `pipeline stage decide --run run`. This consumes strict current bindings,
versions, assertions, check envelopes and persisted stages; it cannot establish
semantic authority from a matching model answer. The profile's requested policy
cannot enable an installed policy. No public bypass or policy-registration command
exists. Synthetic policy fixtures belong only in tests.

Successful counter stages also retain a `latinitas-source-comparison` engineering
proof. It reconstructs supported claims from the current mapped source and
installed references, independently of both answers. Each assertion has a
separate comparison result and commitment to the actual proposal/counter output
bytes. The blind envelope commits to the saved proposal-free task/request and
counter response. Decision/replay readers reconstruct the proof and verify the
actual request bodies, response artifacts, scope and current versions offline.

Supported claims include the narrow context-free active -ō `present_1s` source-role
label, [T234's finite attested target cells](#attested-morphology-evidence-t234), and
[T235's named segmentations and exact citation contexts](#source-bound-components-and-contexts-t235).
T237 adds bounded bilingual meaning, explanatory/role clauses and complete rendered
projections for its finite form and phrase examples. These produce equivalent,
contradictory, compatible-alternative, ambiguous or unresolved diagnostics without
qualifying arbitrary prose or naturalness.
With both answers and no open objections or unqualified alternatives, wrong
features, components or cited contexts yield `contradiction`. Missing assertions,
open objections, unqualified alternatives and unsupported classes/contexts remain
`unresolved`. No additional segmentation convention is installed; compatible
meaning alternatives are not evidence for such a convention. Matching unqualified
translation, segmentation, lexical/sense or explanatory prose supplies no evidence.
This does not verify arbitrary regular-paradigm applicability (including dō/dāre →
dāmus), arbitrary prose, lexical truth or arbitrary complete rendered answers.

The proof is diagnostic, with `authorizes_acceptance: false`; it is not a generic
model-acceptance envelope. The shared acceptance reader now reconstructs model
checks for the complete original card from current mapped sources, actual saved
requests/outputs and the verified stage graph. It retains the original whole-task
blind check and every semantic partner, including unresolved siblings. Blind-only
checks, trimmed assertion sets and edited/detached proofs cannot replace that set.
Verified proof structure is not eligibility: bounded complete-card positives remain
research diagnostics, and every unsupported lexical, translation or rendered sibling
still withholds the whole card. Policy authority is checked separately and ordinary
model-assisted automatic learning export stays disabled. Other producer classes still need
class-specific evidence contracts and separately lawful, qualified reference data.
Offline synthetic transport tests are engineering checks, not product evaluation
or completion of the v0.5 semantic prerequisite.

Automatic decisions are immutable revisions keyed by the exact analysis bytes
and, for model-assisted evidence, the counter-stage commitment. Unchanged evidence reuses its
decision; malformed/stale analyses are reported
per card and do not prevent independent siblings from being decided.

## Whole-card producer inventory (T233)

This inventory is grounded in source revision
[`cb28344`](https://github.com/fmueller/latinitas-cards/commit/cb283442cd6b84adff6ffc34f4834a6e2d0ac48d).
It implements the revision55 P3 inventory prerequisite, not producers, evaluation,
policy enablement or a reduction of v0.5.0. The governing requirements remain
[shared evidence](../specs/v0.5.0.md#shared-evidence-and-automatic-acceptance),
[the assertion/check matrix](v0.5.0-contract-proposal.md#4-evidence-comparison-and-reuse),
[T228](../planning/tasks/T-228-verify-model-assisted-checks-in-acceptance-readers.md)
and [T200](../planning/tasks/T-200-evaluate-held-out-automatic-acceptance-against.md).
All citations below describe that source, not a claim of linguistic qualification.

### Recipes, assertions and applicability

The finite [SUPPORT_REGISTRY](../src/latinitas_cards/acceptance_registry.py)
represents 15 recipes, two output languages and exact materials/roles/targets.
Representability does not license a Cartesian product or establish evidence.
`pipeline_consumers.current_cards` calls `_render_form`/`_render_phrase`, then adds
the `rendered` label assertion for the complete prompt/answer. Form cards also
carry `source` and `target` labels, translation when requested, segmentation for
derived stems, and every explanation/caveat. Phrase cards carry `construction`,
each reading's translation, explanation and role contributions. A passing target
never covers those siblings. See [the renderer](../src/latinitas_cards/pipeline_consumers.py).

| Registry recipes / material | Actual proposal boundary | Evidence still required for whole-card automatic acceptance |
| --- | --- | --- |
| `form_translation`, `form_recognition` / `source-form/1` | Confirmed selected source form; recognition excludes the infinitive role in the registry. Only active -ō citation `present_1s`, with no anchors, has the narrow rule target check. | Lexical/sense truth and rendered clauses; translation additionally needs sense, government and meaning equivalence. Other roles/features need independent morphology/applicability. |
| `ppp_translation`, `ppp_recognition` / `confirmed-ppp/1` | Explicit confirmed PPP role plus role evidence, never supine/fourth position alone. Recognition retains isolated ambiguity. | Independently supported participial features, contextual number/gender/case/voice where asserted; translated participial meaning, not lemma gloss; all lexical/rendered siblings. |
| `verb_production`, `noun_declension` / `source-form/1`; `adjective_declension` / `source-form/1` or `confirmed-ppp/1` | `form_recipes.derive_form` proposes finite regular cells and the usual forms of three words with full feature tuples and anchor-shape checks. | Independent paradigm applicability, exceptions, generated surface, stem convention/sound changes and complete source/rendered coverage. A rule citation is not proof its paradigm applies to this lemma. |
| `form_cloze`, `phrase_form_cloze` / `target-cloze/1` | Explicit supported non-meaning target/distinction and context; cue must not disclose answer. Neither is enabled by the default or grammar-study preset. | Contextual applicability, supported alternatives and answerability, constituent evidence for phrases, plus all translation/explanation/rendered siblings. |
| `phrase_translation`, `phrase_recognition` / `preposition-noun/1`, `noun-genitive/1`, `verb-noun/1`, `adjective-noun/1` | Explicit controlled selections and reviewed reference readings; not original-corpus role discovery. | Each constituent's bound morphology/sense, agreement/government/valency, contextual meaning and every reading's clauses. Pattern validation alone is insufficient. |
| `rule_application`, `formation_rule_recall`, `component_explanation`, `mnemonic_recall` / `curated/1` | Separate curated consumer implements these recipes and shared-profile/production-run linkage; generic curated assertions are not produced by pipeline `_analyze`. | Genuine current rule, rendered-card and mnemonic approvals as applicable; checks can flag errors but cannot replace human approval or grant linked production cards authority. |

`acceptance_records.Assertion` supports label, segmentation, translation and
explanation; translation alone requires `selected_sense`. Its `Check` methods are
`library`, `rule`, `blind_model`, `semantic_comparison`, `human`. These types validate
shape, evidence and objections, not truth. Exact method applicability is:

| Method / source owner | Real production and immutable reading | Limit / discriminating evidence |
| --- | --- | --- |
| Rule: `pipeline_consumers.source_role_target`, `form_rule_checks`; caller `pipeline_orchestration._analyze` | Reconstructs source-bound active -ō `present_1s` target and exact feature tuple from confirmed mapping; produces per-assertion envelopes/stages. | Derived cells return missing independent applicability; source/sense, translation, segmentation and clauses remain unsupported. `grammar_pipeline_test.test_source_bound_rule_producer_keeps_production_policy_disabled` has target pass, false regularity explanation unsupported and empty export. `test_source_bound_rule_rejects_candidate_claims`, `test_source_bound_rule_does_not_infer_exception_applicability` and `test_source_bound_rule_requires_confirmed_citation_role` discriminate wrong features/forms/alternatives, dō/dāre and role/citation failures. |
| Library: `deck_evidence.analyze_deck`, `_corroborate`, `_sense` | Source spans/identity, lemma/POS/full features and sense are separate checks. Exhaustive supported readings can corroborate morphology; fixed prepositional government can filter ambiguity. Sense pass needs one evidenced matching gloss/key and consistent references. | `latin_library.LocalStanza` is non-exhaustive, returns no senses, never downloads; absent/unreadable resources are processing-unavailable, not linguistic rejection. Library integration positives use supplied test libraries, not a qualified installed lexicon. In `_analyze`, only explicit selected form objectives use this optional adapter; evidence is attached, unavailable downgrades checks, contradiction vetoes a rule pass. It does not promote broader library checks into pipeline sibling passes, and phrases/derived objectives do not acquire a library producer by registry membership. |
| Construction rule: `deck_evidence.analyze_construction`, `_construction_issues`; `phrase_inputs.construction_diagnostics` | Rechecks persisted constituent stage closure, source bindings, compatible senses/context, required features and four bounded families. | Fixed-government prepositions only; dual government is unresolved, passive valency is unsupported. Unresolved constituents withhold composite evidence. This API is not called by pipeline `_analyze` for phrase objectives and does not prove translated/explanatory prose. |
| Blind model: `providers._request`, `ProviderRun`; `pipeline_orchestration._task`, `execute`, `_model_envelope` | Both roles receive the source/task/schema, not each other's answer. `_task` selects mapped spans and currently supplies empty `reference_constraints`. Saved actual request/response bytes and successful invocation/stage links are verified. | A complete transport/coverage proof says neither that assertions are correct nor that adequate independent reference evidence exists. Generic `providers.compare_answers` is structural identity only. |
| Semantic comparison: `semantic_comparison.compare_source_answers`; readers `read_source_comparison`, `read_acceptance_model_checks` | Compares each original card assertion after both immutable invocations; binds outputs, retains whole-task blind coverage, objections and alternatives. `AcceptanceReader.model_checks`/`assess` regenerate the complete set, not caller-selected target-only checks. | Only the supported source-role label gets `equivalent`; wrong source surface/features get `contradiction`. Unsupported siblings, missing coverage, context, objections and unqualified alternatives remain `unresolved`. `compatible_alternatives` is representable but no producer branch emits it. |
| Human: `acceptance_adapters.adapt_deck`, `adapt_corpus`, `verify_projection`; `curated.record_reviews`, `approval_status`; `curated_cards.render_cards` | Current explicit review projects only the bound reviewed assertions. Curated rule/rendered/mnemonic histories remain separate approvals. | Added factual clauses, stale bindings, missing language-specific/rendered/mnemonic reviews cannot inherit another approval. Human authority is not automatic policy authority. |

Source owners: [deck evidence](../src/latinitas_cards/deck_evidence.py),
[local library](../src/latinitas_cards/latin_library.py),
[form recipes](../src/latinitas_cards/form_recipes.py),
[phrase recipes](../src/latinitas_cards/phrase_recipes.py),
[providers](../src/latinitas_cards/providers.py),
[orchestration](../src/latinitas_cards/pipeline_orchestration.py),
[comparison](../src/latinitas_cards/semantic_comparison.py),
[acceptance](../src/latinitas_cards/acceptance.py),
[human adapters](../src/latinitas_cards/acceptance_adapters.py),
[curated approvals](../src/latinitas_cards/curated.py).

### Public evidence and synthetic controls

These focused tests pin different boundaries; they are not interchangeable proof:

- [semantic_comparison_test](../tests/integration/semantic_comparison_test.py):
  `test_source_comparison_proof_through_offline_consumers` and
  `test_acceptance_reader_regenerates_complete_model_checks` exercise saved synthetic
  HTTP invocations through actual pipeline/reader paths without enabling policy.
  The target passes, source/translation/rendered partners do not; receipt cards are
  empty. `test_agreement_does_not_supply_source_evidence` contrasts agreed wrong
  person/surface, open objections, missing assertions, alternatives, changed sense
  and contextual applicability. Tampering and changed-execution tests reject
  leakage, edited/detached proofs and stale commitments. This is engineering proof,
  not MiniMax quality evaluation or broad semantic success.
- [deck_evidence_test](../tests/integration/deck_evidence_test.py):
  `test_government_disambiguates_without_blanket_source_authority`,
  `test_asymmetric_government_and_ambiguity`, `test_four_family_construction_evidence`
  and `test_verb_person_and_number_are_not_interchangeable` test finite adapters
  using supplied libraries. Negative controls include incomplete analyzers,
  missing actual local resources, incompatible same-key senses, changed context
  and passive constructions (`test_incomplete_analyzer_hypothesis_cannot_reject_or_disambiguate`,
  `test_library_only_control_and_actual_missing_local_resources`,
  `test_inconsistent_same_key_references_never_pass_in_either_order`,
  `test_context_dependent_constituent_cannot_be_reused_without_its_context`,
  `test_active_valency_cannot_license_passive_constructions`). Those fixtures do
  not establish that a production exhaustive library/sense source is installed.
- [form_recipes_test](../tests/unit/form_recipes_test.py) contrasts finite regular
  cells and rejected incomplete/inapplicable targets. This tests proposals, not
  independently established paradigm applicability.
  [phrase_recipes_test](../tests/integration/phrase_recipes_test.py) preserves
  ambiguous readings and withholds a single-case guess; English requires its own
  accepted reference and isolated possibilities are not contextual evidence.
  Those are legitimate reference-guided alternatives, not an installed automatic
  `compatible_alternatives` semantic producer.
- [grammar_pipeline_test](../tests/integration/grammar_pipeline_test.py)
  `test_public_controlled_families` uses `install_synthetic`/`prove_cards`.
  Its passing cards, production positives and sibling/installed-checker fixtures
  prove rendering/gate/invalidation behavior under injected authority, not real
  automatic producers. `test_source_bound_rule_keeps_library_objections` injects
  analyzer states only: contradiction fails, unavailable stays unresolved,
  unsupported does not veto the narrow source rule. Do not cite that as an actual
  installed-library contradiction. The actual missing-resource test above is
  separate. `test_bound_human_authority_is_distinct_from_automatic_policy` and
  [acceptance_adapters_test](../tests/integration/acceptance_adapters_test.py)
  cover bound human authority and added-clause/missing-review refusals.
- [curated_cards_test](../tests/integration/curated_cards_test.py)
  `test_saved_grammar_study_integrates_production_without_approval_substitution`
  exercises shared profiles and linked curated rehearsal while production stays
  withheld without its own authority. Its later injected production human decision
  is an engineering fixture, not a native approved baseline.
  `test_export_requires_both_exact_approvals`,
  `test_every_displayed_mnemonic_needs_language_specific_approval` and
  `test_formation_target_edit_requires_new_rendered_review` pin the separate rule,
  rendered-card and mnemonic requirements and changed-target refusal.

### Isolated evaluator: development-only research contract

`latinitas_cards.research_classification` provides a public Python boundary over
an existing pipeline run. `classify(root)` reconstructs every current card from
the saved profile and source, then reloads analysis, both blind invocations and
the recursive source-comparison proof. It never dispatches inference or changes
the installed registry. `save(path, record)` writes an exclusive research file;
`read(root, path)` reconstructs and compares the complete record, not its flag.

```python
from pathlib import Path
from latinitas_cards.research_classification import classify, read, save

root = Path("workflow/run")
for index, record in enumerate(classify(root)):
    path = Path("research") / f"card-{index}.json"
    save(path, record)
    assert read(root, path) == record
```

The schema is `latinitas-research-classification`, integer version 2. Its fixed
`development-complete-evidence/2` criteria are development checks, not approved
statistical study thresholds. Every assertion needs source evidence and a passing
rule or library check, and every recorded model check must pass; model agreement
never stands in for a rule check. `would_accept` also needs the card's model proof
(otherwise `missing_model_evidence`), every obligation passing with no open
alternatives or objections, and shared evidence validation.
Version 1 records required model checks for every assertion and no longer read back.
`would_withhold` retains missing evidence,
contradictions, ambiguous/compatible interpretations and unsupported siblings.
`unscorable` retains known assertion slots when saved evidence cannot be processed
or validated. An invalid source/run inventory raises rather than inventing slots;
the study caller must retain that failed input separately. Unscorable files can
be saved for diagnosis but cannot be reused by `read`.

Each record retains the full assertions, per-assertion scope cells and obligations,
all relevant individual checks/applicability outcomes, reasons, alternatives,
objections and processing failures. It binds the implementation, support registry,
versions, policy identity, exact scope and criteria, source/input/config binding
and recursive stage commitments to actual saved requests and outputs. Source rights
and reference commitments remain in those checked source and evidence records.
The evidence validator is shared with `acceptance.assess`; only production
`assess` applies policy authority and stored decision-state requirements.

No research file is an acceptance decision or human approval. The ordinary
preview/decision/reuse/export boundaries still require the installed production
policy; the stock disabled policy emits zero learning rows even for research
positives. The finite T237 reference and producer limits above remain in force:
six present-active amō cells and four exact phrase families in German/English,
not general Latin semantics, naturalness, real hosted inference or native Anki.

T238's independent installed checkpoint matched 22 development oracle cases over
120 assertion slots and passed 15 named integrity/restoration controls. Its ten
bilingual positives cover **amō first singular only** and the four phrase families,
not six complete form-cell journeys. Eleven overlapping positive-store denial
checks produced zero learning CSV rows. Contradictory or unresolved non-rendered
siblings also withhold the aggregate rendered projection; unchanged rendered text
alone is insufficient. The original text-only oracle mismatch and subsequent
prospective correction remain recorded rather than retroactively counted as a pass.

The checkpoint reused an identical isolated wheel and offline dependencies, not a
fresh dependency solve. Fresh synthetic local HTTP used an explicitly injected
length-based input-token bound; no semantic, policy or saved-reader patch was used.
Stock dispatch still denies missing token bounds. Explicit `resume --offline`
still denies export but stales the previous research record; exact original-store
restoration permits saved reuse again. These are development limits, not study or
hosted/native qualification.

The allocated implementation of proposal E below introduces the research record
(`latinitas-research-classification/1`). Freeze
candidate code/data, exact policy scope/criteria, support registry, comparison,
bindings, versions, source rights and input manifest. Retain the complete card's
assertions, every check/result/applicability reason, required coverage, actual blind
requests/output/stage commitments, alternatives, objections and failures. Classify
`would_accept`, `would_withhold`, or `unscorable`; distinguish missing evidence,
processing failure and contradiction. No stored accepted decision, human origin
conversion, ordinary learning CSV or import-ready handoff may result. Research
classification separates candidate semantic sufficiency from production authority;
it must not discard checks, treat unknown applicability as success, or reinterpret
matching model prose as truth. All original unsupported siblings still withhold.

Reuse the underlying check-envelope, coverage, source-comparison and recursive
proof-validation semantics of `acceptance.assess`/`AcceptanceReader` and the
orchestration readers; isolate authorization rather than copying a weakened gate.
The extraction is `acceptance.assess_evidence`; production policy authorization
remains in `acceptance.assess`. Independent fidelity
validation must compare per-assertion reasons and whole-card classifications on
lawful source-grounded positive, incomplete, contradictory and ambiguous development
cases, including altered saved requests/graphs. Ordinary disabled-policy preview,
decision, replay and export must still deny the same cards. Synthetic enabled
registry fixtures cannot qualify fidelity. This validation precedes any T200 study
freeze; classification alone does not establish reference truth or enablement.

### Bounded follow-up proposals (unallocated)

These proposals are separately verifiable, not new Taskrail IDs or assignments.
All are anchored to [shared evidence](../specs/v0.5.0.md#shared-evidence-and-automatic-acceptance);
E also depends on [confidence calibration](../specs/v0.5.0.md#domain-specific-confidence-calibration).
All depend on this inventory and preserve disabled policy, full sibling coverage,
curated human approvals and explicit unsupported outcomes. No reference acquisition,
protected study or hosted call is authorized by these proposals. Before using a new
reference, establish lawful rights, exact edition/locator/digest, applicability and
independent expected outcomes; currently no qualified broad reference is established.

- **A — Morphology/applicability and derived cells.** Owners: `deck_evidence`,
  `latin_library`, `form_recipes`, `pipeline_consumers`, orchestration integration.
  Supply bound paradigm/exception evidence and independent generated-cell checking
  for the actual supported verb/noun/adjective cells, not just regular anchor shapes.
  Positive: independently supported amāre → amāmus and asymmetric noun/adjective
  case/number/gender cells. Negative: dō/dāre must not acquire dāmus, missing voice
  or incomplete/non-exhaustive readings cannot pass. Checkpoint: public pipeline
  persists/reconstructs applicability and surface checks, invalidates changed
  reference/checker bytes and withholds every still-unsupported sibling.
- **B — Segmentation and contextual PPP/cloze.** Owners: `form_recipes`,
  `phrase_inputs`, `deck_evidence`, renderers and source comparison. Depends on A
  where generated cells are used. Supply named segmentation conventions, component
  roles, reconstruction/sound changes and explicit source-bound PPP/context targets.
  Positive: independently supported alternative puell- + -ārum / puellā- + -rum
  conventions, confirmed PPP in a disambiguating context. Negative: unsupported
  segmentation, supine-as-PPP, isolated case guesses or answer-revealing cues.
  Checkpoint: retain qualified alternatives without inventing equivalence; contextual
  recognition/cloze and rendered stem clauses have complete evidence or withhold.
- **C — Lexical sense, government and controlled construction.** Owners:
  `latin_library`, `deck_evidence.analyze_deck`/`analyze_construction`, `phrase_inputs`,
  pipeline analysis/comparison integration. Depends on A/B for affected constituents.
  Supply rights-qualified lexical/sense/voice-specific valency evidence and connect
  actual constituent proofs to pipeline phrase checks, not run-supplied truth.
  Positive: supported fixed-government and all four construction families with exact
  senses. Negative: dual government without context, inconsistent same-key sources,
  passive licensed only by active valency, missing constituent or stale source.
  Checkpoint: public phrase journey reconstructs each constituent plus construction;
  lexical/semantic ambiguity is retained and all dependent cards withhold on a gap.
- **D — Translation, explanation and complete-card semantic coverage.** Owners:
  `form_recipes`, `phrase_recipes`, `semantic_comparison`, providers/orchestration
  and shared reader. Depends on A–C for asserted facts. Decompose rendered factual
  clauses and supported meaning propositions by selected sense, features, language
  and context. Compare legitimate supported alternatives independently of wording;
  preserve proposal-free input and source/reference citations. Positive: independently
  grounded German/English paraphrases with identical meaning and complete factual
  clause coverage. Negative: agreeing wrong models, changed person/number/voice,
  gloss overlap with different senses, true label plus false causal explanation,
  omitted reading or unsupported sibling. Checkpoint: real public complete-card
  evidence classifies discriminatingly while ordinary automatic CSV remains empty;
  one positive cannot stand for untested recipes/materials/languages. Curated rule,
  rendered-card and mnemonic approval remains human, not part of this automation.
- **E — Isolated research classification and fidelity.** Owners: shared acceptance
  semantics, orchestration proof readers and the `research_classification` public
  caller/versioned records implemented in T238. Depends on A–D's scoped producers
  for source-grounded whole-card positives; record/denial plumbing can be prepared
  earlier but cannot claim qualification. T238 implements the versioned contract
  above. Positive: qualified development evidence produces would-accept
  classification without accepted output.
  Negative: incomplete, stale, contradictory, ambiguous or tampered evidence,
  disabled-policy learning export and fabricated research records fail closed.
  Checkpoint: independent fixed-candidate public-boundary fidelity validation,
  frozen code/config identities and denial controls before T200's separately
  authorized reference/custody/feasibility/criteria/freeze gates. No study runs here.

### Checker revisions and native baseline authority

A genuine implementation pair already exists:
[`068162e` (T227)](https://github.com/fmueller/latinitas-cards/commit/068162ed4dad216a9d82629fa2c99cacc1ec1a5d)
→ direct child
[`831e2ed` (T228)](https://github.com/fmueller/latinitas-cards/commit/831e2ede04de7e86cb6c39a079ffdf18b4107d07).
T228 changed `acceptance.assess`, `AcceptanceReader` and the orchestration readers
to reconstruct complete model proofs. Its task records independent review and
checkpoint evidence. This is real checker/validator code, not a version-only bump.
Historical source-byte reconstruction gives implementation digests
`c06df46710a5e9427a5669f79303b9996027e6cbea30c6191d0a9a97a10a874c`
and `6700c6620383723eeda71726d08ffd7bd2bcef2439d532c146c847f418842847`
(the latter matches the T228 checkpoint). At this inventory's base the digest is
`b0e433930e3ff1c5c6629c38d904bacc5f0b8a456460544eaaa2f08dc2359f97`.
`acceptance_policy.implementation_digest` hashes all package Python except authority
records; later executable changes also alter it. Digests alone do not prove a
checker change, and these reconstructions are not installed-package attestations.

The [v050 native kit](native-v050-acceptance.md#application-checker-revision-against-all-installed-batches-plannedblocked)
remains planned/blocked: no genuinely reviewed/imported v050 accepted baseline,
closed-database identity/history inventory or native replay on this pair is
established here. T201 remains unexecuted. Historical
[v040 native evidence](release-v0.4.0.md) exists, but is not v050 automatic authority
or proof of populated review history. The installed-checker regression in
`grammar_pipeline_test.test_installed_checker_change_covers_all_batches_and_corrupt_history_blocks`
injects synthetic enabled authority, passing checks and a patched digest; it proves
receipt/invalidation behavior, not native installation or genuine accepted truth.

A genuinely reviewed human grammar baseline could test real checker-bound
invalidation without automatic enablement: `assess` still binds human decisions
to checker versions. That installed baseline and native execution are missing.
An automatic baseline additionally requires supporting T200 evidence and separate
maintainer enablement. A–D could supply genuine future checker changes, but none
may invent a revision/digest just to exercise invalidation. No producer proposal
substitutes for T201's actual native baseline/import/update/omission and history
checks or for required curated approvals.

### Execution limits retained

This documentation task performs no hosted calls, campaign restoration, reference
acquisition, protected-data access or judging. Revision55 remains the same campaign:
four development calls remain charged, including the false silvae blind counter;
no new budget or reliability claim follows. Guaranteed mode, rights/custody,
disabled authority, T200/T201 lifecycle and the T205 publication stop are unchanged.
No local Ollama or manual maintainer test is a prerequisite to this inventory.

## Attested morphology evidence (T234)

The T233 inventory above describes its pinned base. T234 added a bounded
source-backed producer for **derived target labels**. It reads installed
paradigm tables independently of `derive_form`, matches the confirmed source lemma,
POS, exact anchors and complete target features, and compares the proposed surface
against the attested cell. Input declarations, anchor suffixes and model agreement
cannot extend its coverage. This reusable boundary does not qualify a general Latin
analyzer or license all lexemes in a productive class.

The retained reference is Charles E. Bennett, *New Latin Grammar*, 1918 edition,
Gutenberg 15665 (2005-04-20), quantity-preserving GITenberg HTML. Original bytes and
full license are installed in `references/bennett-1918.html`; SHA256 is
`13f80dd1202e958854117c9c9cb2914630e92e37de2967791a45237f571327e6`.
The source is public domain in the US; the attached license retains its outside-US
jurisdiction caveat. See [rights and acquisition ledger](t234-reference-acquisition.json)
and [third-party notices](../THIRD_PARTY_NOTICES.md). No modern translation is used
as linguistic authority. These are exposed development sources, never holdouts.

| Generator proposal scope | Independently attested coverage | Still unsupported |
| --- | --- | --- |
| Six first-conjugation present indicative active cells | §101: amō, anchors amō/amāre, all six cells, including amāmus | Arbitrary first-conjugation lexemes, other voices/tenses/moods, inferred classes and exceptions |
| Six cases × two numbers, masculine/feminine first-declension nouns | §20: porta/portae, feminine only, twelve cells | Masculine lexical gender, other nouns including puella, inferred gender/class and exceptional forms |
| Six cases × two numbers × three genders, regular us/a/um adjectives | §63: bonus/bona/bonum, all 36 cells | Other adjectives, pronominal classes, PPP/contextual applicability and unattested exceptions |

The mechanism reads all 54 attested cells. Public production rendering retains its
existing answer-disclosure guard: porta nominative/vocative singular and bonus
masculine nominative singular disclose their answers in their cues, so they remain
withheld rather than relaxing the guard. The other 51 cells receive target-only
diagnostics. §127 explicitly gives dō/dăre and dămus; invented regular dō/dāre
anchors do not match an attested regular paradigm and cannot license dāmus.
Breves are not silently equated to macrons. Unknown/missing lemma, POS, voice,
class, incomplete features, context or resource evidence remain withheld. These
tables are generation evidence, not exhaustive ambiguity analysis of an isolated
surface. Non-exhaustive LocalStanza readings still cannot disambiguate it.

Evidence retains normalized source-section text, edition, locator and the original
file's digest in immutable analysis envelopes. The complete original HTML remains
installed byte-for-byte. Reference bytes join the implementation commitment,
so reference/checker changes invalidate old evidence. The existing proposal-free
blind and complete-card semantic proof readers reconstruct this same target
boundary; they do not inherit truth from agreeing models. Unsupported source/sense,
translation, segmentation, explanation, rendered and contextual siblings remain
unresolved. Human/curated approval and the disabled automatic registry are unchanged;
no whole-card automatic export, evaluator qualification or release readiness follows.

Acquisition is closed at three charged requests, 2,061,202 unique retained source
bytes and a conservative fifteen minutes acquisition work, separate from 1.094
seconds HTTP execution. One HTTP 503 and the quantity-omitting ASCII edition remain
recorded. No hosted inference, campaign restoration or additional allocation occurred.

## Source-bound components and contexts (T235)

`form_evidence` reads the same digest-pinned Bennett HTML, without a new fetch,
analyzer fixture or model inference. `pipeline_consumers.source_form_claims` binds
that evidence to the current mapped lemma, POS, anchors, selected form and objective.
Rule envelopes and complete-card semantic comparisons reconstruct the same claims.
Neither a generated stem nor two agreeing models supplies independent evidence.

The renderer's `stem` assertion now records a named convention, ordered components
with roles, reconstruction operation and surface. Its visible stem/base line is
unchanged. The installed conventions have different source obligations:

- `bennett-declensional-stem/1` uses the explicit **portā-** stem in §20 and
  the stem/case-ending distinction of §17. Only the two attested nonempty
  concatenations **portā + rum → portārum** and **portā + s → portās** pass.
  The other ten porta cells require weakening, coalescence or zero-ending
  evidence not implemented here. Mere successful string reconstruction does not
  establish that a different split is a valid grammatical convention.
- `bennett-present-stem/1` uses the amō/amāre identity and cells in §101,
  present-stem description in §§97/117 and personal endings in §96. Three
  concatenations pass: **amā + s → amās**, **amā + mus → amāmus**,
  **amā + tis → amātis**. The other three present-active cells require changes
  not checked here. This is Bennett's pedagogical convention, not an exclusive
  historical analysis: §117 footnote 39 distinguishes underlying thematic-vowel
  stems such as amā-ĕ-/amā-ŏ-. No inferred sound change is accepted.
- `bounded-generator-base/1` identifies the adjective generator's proposal,
  not a corroborated convention. The derivation, not the entry, selects it, so
  a PPP-anchored adjective uses it with a case ending. All 36 bonus component
  analyses and all PPP-derived component analyses remain unsupported. T234 target diagnostics
  remain separate and retain their original finite coverage and cue refusals.

The proposed **puell- + -ārum** termination analysis and **puellā- + -rum**
stem/case-ending analysis are both unqualified: this edition's §17 distinguishes
termination from case-ending and §20 attests porta, not puella applicability.
Neither proposal is silently equated to the installed porta convention.
Unsupported conventions, incorrect quantities/components, invented operations and
same-spelling alternative splits cannot receive an equivalence pass. Material
alternatives and objections are retained; no `compatible_alternatives` producer
is claimed.

Context support is a finite **grammatical paradigm citation**, not free-text
disambiguation or a corpus/lexical resource. §§99/101 independently identify the
amō principal parts; §102 explicitly labels the perfect-passive compounds and
their participles; §100 supplies the auxiliaries. Nominal facts also retain the
applicable chain: §95 classifies participles as adjective forms; §233.3 gives
them adjective construction; §234 supplies gender/number/case agreement; §166
places the finite subject (including an implied pronoun) in the nominative;
§254 supplies finite person/number and compound participle gender agreement.
The attested -us/-a/-um and -ī/-ae/-a variants are read with §63's labelled
nominal columns, not treated as a productive ending-only proof. The masculine
rows give exactly six supported contexts: **amātus sum / es / est**,
**amātī sumus / estis / sunt**.
The first row's parenthesized feminine/neuter alternatives and footnote markers
are removed only to read its explicit masculine variant. No other gender,
tense, lemma, arbitrary sentence or context-free participle gains evidence.

For `ppp_recognition`, `context` must equal one of those complete citation strings.
The prompt shows that exact context. For explicitly selected `form_cloze`, replace
only its participle with one `____`, for example `____ es`, selecting the confirmed
source `amātus` with nominal nominative/masculine/singular/perfect/passive features.
The existing complete-target and nonleaking lexical-cue guards still apply.
This is a constrained inflection completion with specified gender, not a claim
that the blank alone excludes every feminine/neuter completion. The evidence
independently supplies the participial features; run-provided features do not
prove them. The target assertion commits to the exact displayed context, and
reference evidence records the restored citation, target span, auxiliary
person/number, compound role and nominal agreement basis. Both model roles receive
the exact recognition context and selected source-form key in a proposal-free
structured objective; cloze context remains in its registered target input.
Participle features do not inherit the finite compound's person/mood. This
confirms the attested compound use, not an exhaustive
adjectival/participial reading of arbitrary prose. Supines, guessed isolated
cases, incompatible auxiliary/participle numbers and unknown contexts withhold.

The original whole-card `source`, translation, explanation/caveat, rendered-card
and curated obligations are not trimmed or granted authority by these diagnostics.
All remain unsupported here. Changed source, context, reference or checker bytes
invalidate prior commitments; blind tasks remain proposal-free, and ordinary
automatic learning exports remain denied under the disabled installed policy.
No held-out study, native acceptance, enablement or release-scope reduction follows.

The installed checkpoint's controlled loopback dispatch uses an explicit request-byte
accounting bound; an unconfigured initial provider dispatch safely defers with
`missing_token_bound`. Normal resume can reuse saved calls with the server stopped.
Explicit `resume --offline` instead installs LLM-off active wrappers: historical
proofs remain immutable, but active model checks are not preserved by that mode.
Neither behavior grants export authority or is a T235 provider/accounting change.

## Source-bound lexical and construction diagnostics (T236)

Phrase recipes assert a structured `construction`, one translation, explanation
and role-contribution assertion per reference reading, and the complete rendered
front/back. Their supplied pattern, gloss, features and reference prose are input
claims, not independent corroboration. `phrase_evidence.phrase_claims` now produces
constituent `analyze_deck` reports and a composite `analyze_construction` report
for the actual pipeline analysis. Source comparison and its immutable reader
reconstruct the same proofs from current inputs and installed reference bytes.

The installed `BennettLexicon` reads the already-retained 1918 *New Latin Grammar*
HTML, including its original Project Gutenberg terms. Its exact byte digest and
edition are recorded by `bennett_sections`; no additional reference was acquired.
The lexical adapter's stable keys and exact English glosses are **gate** (`porta`,
§20), **garden** (`hortus`, §23), **boy** (`puer`, §23), **good** (`bonus`, §63),
and **love** (`amō`, §101). They are not general dictionary coverage. Other keys,
glosses, languages and unreferenced valencies remain unsupported. The active love
reading has nominative subject and accusative object, grounded by §§170, 172,
174–175, including *parentēs amāmus*. It is not a passive valency or an assertion
that every use of *amō* requires an overt object; absolute use remains outside
this constructed-clause scope.

Exactly 78 qualified morphology tuples are available: the prior twelve `porta`
cells, 36 `bonus` cells and six present-active-indicative `amō` cells, plus the
twelve masculine cells each of `hortus` and `puer` read from §23. No suffix rule
extends those tables to another lexeme, tense or voice. Alternate analyses of
syncretic forms are retained. A constructed constituent proves that its selected
tuple exists in the independent table, **not** that an isolated surface or an
arbitrary sentence has only that reading. Recognition is still non-exhaustive.

The four construction checks are grammatical compatibility, not translated
meaning, naturalness or the truth of a phrase. Fixed-preposition government uses
the finite existing `GOVERNMENT` map with §§141–143; `in`/`sub` do not gain a case
from a supplied pattern. Noun-genitive attachment uses §195 without selecting a
possessive/material/etc. interpretation. Attributive adjective agreement uses
§234; the selected active transitive love clause uses its independently retained
valency and §254 person/number agreement. Public positive controls are
*cum portā*, *porta hortī*, *hortus bonus* and *puer portam amat*.

Each constituent retains its exact identity, mapped form/meaning spans, selected
sense, table alternatives, checker version and source binding. Composite proof
commitments include source reports and immutable stage identities, but exclude
stage wall-clock timestamps so unchanged independent reconstruction is stable.
Actual source, context, constituent artifact, reference or checker changes reject
reuse. Comparison preserves complete assertion coverage and proposal-free calls;
neither agreeing responses nor an input pattern supplies missing truth.
Both calls receive the original supplied entry metadata, identities and pattern
as explicitly unverified input, plus the required assertion IDs and kinds. They
do not receive independent expected proofs or proposal output. HTML and padded
source lemmas use the same normalization as constituent analysis, and reconciled
manifest identities are forwarded unchanged.

Fixed-preposition checks establish case compatibility only: for example, §142's
`ē`/`ex` allomorph restriction is not a rendered-spelling check. The retained verb
table has no passive cells; passive source claims therefore lack constituent
support before any active-only valency can be reused.

Translation, explanatory/role prose, rendered answers and curated approval remain
unsupported siblings. No assertion is removed, automatic policy remains disabled,
and these diagnostic positives cannot export a whole card. Proposal D and the
isolated evaluator remain separate prerequisites. Controlled loopback response
fixtures test transport and saved-proof custody, not hosted model competence,
campaign qualification, native Anki acceptance or policy enablement. Normal
server-stopped saved-call reuse is distinct from the explicit `--offline` active
projection limitation recorded above.

## Trial error regressions and ten-entry replay

The reported trial mistakes are development regressions, not protected evaluation
material. Disposable source-bound comparisons exercise **viās**, not **vīās**;
**laudant** without the unsupported **laudānt** alternative; and isolated **puellae**
with genitive/dative singular and nominative/vocative plural readings. Recognition
keeps all supplied same-surface readings rather than treating plural readings as
exhaustive. These cases do not add Latin tables or lemma-specific exceptions.

Both synthetic model roles can agree on a wrong quantity, an unsupported alternative
or an incomplete rendered answer and still return locally valid JSON. They remain
withheld, as do the correct controls: these source forms have no qualified
independent whole-card evidence. This is safe withholding, not a claim that the
checker diagnoses each linguistic error. Source and rendered semantics can remain
unsupported even where another card's target or stem diagnostic passes. Existing
missing-sibling checks and strict local parsing also reject incomplete coverage
and malformed assertion keys. Schema adherence improves structure, not Latin truth.

For card feedback, give the maintainer the run/candidate identity, recipe, front,
back, disputed text and suggested correction with a source. Use `pipeline preview`
and `pipeline report` to identify the card; do not send private collection files or
credentials. Feedback is not acceptance authority. Correct confirmed input/objective
errors or fix the responsible implementation defect, then regenerate with current
bindings; do not edit sound inputs to match a model error or edit receipts. Optional
[whole-card human review](v0.5.0-workflows.md#library-only-stages-optional-review-and-resources)
is separate from automatic safeguards and is not required for every generated card.

The coordinating maintainer/session owns the private ten-entry inventory, hosted
execution and campaign ledger. After independent high-effort integrated QA, it can reproduce a fresh
same-ten-entry replay as follows:

1. Pin the delivered T-243 commit SHA and `specs/v0.5.0.md`; record the clean code
   state and QA result. Retain the original ten identities and objectives, source
   hashes, recipe/language selections and historical trial receipts. Record any
   intentional profile changes instead of silently changing the sample.
2. Prepare a new run/output identity on that exact candidate. Use the T-241 complete
   answer-free task inventory and presentation/language contracts. Select the T-242
   documented capability for each exact endpoint/model: explicit strict schema
   where supported, no undocumented format parameter for known MiniMax Chat hosts.
   Keep the blind call proposal-free and retain every whole-card assertion.
3. Inspect the existing allocation and authoritative ledger without initializing,
   replacing or resetting either. Reconcile unknown calls before new dispatch;
   failed/unknown calls remain charged. Compute the exact outbound disclosures and
   full wire/accounting reservations. Obtain fresh prospective wire-bound permission
   with current expiry, pricing and scope within the existing phase/campaign caps.
   An expired trial permission or an insufficient remaining budget blocks replay;
   it does not authorize another allocation, hidden retry or model fallback.
4. Dispatch only after those checks. Save new request/response commitments, actual
   outcomes/usage and retained charges alongside the unchanged historical receipts.
   Regenerate the ten-entry report with front/back previews, structural failures,
   per-assertion source comparisons, alternatives and whole-card decisions. Compare
   each original problem against the new observation, including unresolved cases;
   do not call saved receipt reuse a fresh hosted result.

No hosted replay was performed by this regression task. Offline tests do not prove
live linguistic correctness, protected-study qualification or release readiness.
Automatic policy remains `v050-disabled`; protected evaluation, native Anki
acceptance, lifecycle safety and the maintainer's publication gate remain separate.
Neither feedback nor a replay authorizes collection writes, publication or deployment.

## Outcome reports

After `pipeline run` or `resume`, inspect the saved snapshot without provider calls:

```bash
uv run latinitas-cards pipeline report --run workflow/run
uv run latinitas-cards pipeline report --run workflow/run --json
```

The readable report groups reasons with representative source links, examples,
origin, policy revision, alternatives, objections and evidence limitations. JSON
preserves the unversioned execution diagnostics and adds `outcome_report`, with
`schema_version: 5`, `record` and `details`. Schema 5 adds fixed `guidance` and a
complete `review` context for each rendered card: selected presentation, full
`reviewed_sha256`, binding, versions, assertions, analysis digest, analyzer evidence
and optional omissions. Skipped work without a rendered card has null review/guidance.
Recommendations are not decisions or acceptance evidence. Schema 4 outcomes added the card's
prompt/answer preview (`preview_prompt`, `preview_answer`, in the content language),
one `claims` entry per assertion (stable `claim_id`, `state` `supported`,
`conflicting` or `unchecked`, with applicable evidence, conflicting evidence and open
findings), a `hold` (`none`, `policy_only`, `linguistic`, `implementation`,
`installed_content`, `processing`, or `delegated_review` in runs with
[delegated review](delegated-review.md)) and a fixed `next_action`. Schema 3 added the
`contract_violation` processing reason. Historical reports with schema 1 or 2 (equal
to their profile version), 3 or 4 stay readable with their original fields; no preview is
invented for them, and claiming a newer reason or field under an older schema is
rejected.

`pipeline run`, `resume` and an executing `stage` write `report.json` and `review.md` side by side
in the run's output directory, both from the same validated, redacted snapshot and
with the same private file mode. Each file is replaced atomically; the pair is not.
The third line of `review.md` records the SHA-256 of the `report.json` it was rendered
from, and the JSON output's `review` entry, also returned by `pipeline report`, reads
`current`, `stale` (`report.json` changed after `review.md` was written, for example
after an interrupted write), `missing` or `invalid`. Edits to the body of `review.md`
are not detected; they change nothing.
`pipeline report` only reads; rerunning a write operation regenerates both files.
New `review.md` files declare review presentation 2. Each card exception starts with
the exact front/back (line breaks preserved, unsafe controls escaped), a fixed
reason explanation and recommended action. Captured assertions, binding and versions,
the analysis digest, available bound analyzer comparisons, optional omissions and
the full whole-card review digest follow. Analyzer setup failures are
not linguistic rejections; policy-only holds do not require routine human review.
Report schema 6 adds `cltk_resolution` to execution-v2 card rows: the configuration
hash, each comparison's raw and resolved outcome, query variants with mapping status,
comparison/resolution digests, reference commitments and unresolved reasons. Fixed
`cltk-guidance/1` explanations, in the order `reference_resolved`, `analyzer_query_only`,
`isolation_unavailable` and `independent_support_unresolved`, follow the card sides
and recommended action in `review.md` and are counted in the terminal summary. They
are recommendations, not acceptance evidence. Reports of schema 5 and earlier stay
readable unchanged.
Report schema 7 adds `adaptive_chain` to profile-v4 card rows (null elsewhere): the
recipe contract, mapper, graph, producer, analyzer and analysis-configuration
identities, card bounds, the root task, evidence registry and stage request digests,
and each registry item's source and kind (`analyzer-hypothesis` marks shared CLTK
hypotheses). It also lists the zero-call `skip` and, per stage, its purpose, prompt,
schema, endpoint and route digests, correction and retry limits, state, fixed reason
code, reuse, sends, corrections, transport attempts and call IDs. One fixed `status`
with explanation and action separates `zero_call`, `agreement`, `latin_contradiction`,
`unresolved` (including abstention), `format_failure`, `unsupported_latin`,
`missing_resources`, `budget_or_permission_denied`, `request_byte_limit`,
`unknown_outcome` and `not_evaluated`. A status is not a confidence, and `authority`
is always `not_acceptance`. `review.md` shows the chain, after its reason and
recommended action, for each v4 card it lists, and the terminal summary counts
statuses. Schema 6 and earlier stay
readable unchanged.
`pipeline review-packet` now emits packet v2 with the same `review` and `guidance`
metadata, front/back first. Previously saved v1 packets are not rewritten. Evidence
templates remain inert: only an explicit whole-card decision with fresh checks and
the current digest can record review. This presentation change grants no policy,
export, managed-update or Anki permission.
The report is a captured snapshot, while a new packet checks the current card.
Pair state `current` only means the saved JSON and Markdown match; it does not
establish that resources, content or checks still match a fresh packet. Redaction
collisions with digest-bound context or exact sides fail closed rather than
publishing altered card content under its original review digest.
Without `--json`, those commands print short counts and both paths instead of the
full report, and `pipeline report` prints the same summary followed by its reason
groups (a historical report says its holds were not recorded; a legacy snapshot
without outcomes prints only a legacy notice and both paths); `--json` stdout stays
one JSON document:

```text
Pipeline run 132eb4eafe4c4a6593436561423606a6: completed
Outcomes: 2 withheld
Withheld by hold: 1 linguistic, 1 policy_only
Report: workflow/report.json
Review: workflow/review.md (current)
File export only; not applied to Anki.
```

`review.md` lists every withheld card, grouped by reason and hold, with its preview,
sources, supporting evidence, per-claim conflicts or open findings and next action,
or states `No items are withheld.` A card held only by `policy_not_enabled` whose
evidence checks pass is labeled a policy-only hold and stays withheld; a withdrawn
policy gets its own hold. These labels change no eligibility. Untrusted source and model text appears only inside code
spans with control, format, non-ASCII space and backslash characters shown as
`\uXXXX`, so it cannot add headings, HTML, links, remote images or terminal controls.
The file offers no commands or command templates; command-like text in it is quoted
untrusted data, and editing it approves nothing. No recipe declares an optional
model addition, so no optional omission is reported.

The strict `record` follows the approved `latinitas-pipeline-report` shape;
`details` holds counts, source links, examples, findings, processing problems and
actual analysis/provider reuse for this invocation.
The envelope schema is available as
`latinitas_cards.pipeline_reporting.Reporting.model_json_schema()`; the approved
record schema is `PipelineReport.model_json_schema()` in the same module. Legacy
execution snapshots remain readable as JSON without fabricated v1 outcomes.
Snapshot profiles use the exact shared profile shape; reading historical policy
identifiers does not install or authorize those policies for execution.
Reports are snapshots, not acceptance authority; a later source/policy change still
requires current validation. Running selection/rendering alone retains applicable
receipt-backed exports rather than treating missing invocation-local export data
as a new deferral.

Outcomes distinguish `not_generated`, `deferred`, `withheld`, `processing_failed`,
`accepted_unselected` and `exported` (accepted and selected into a CSV receipt, not
imported into Anki). Missing token accounting is a deferred prerequisite, not a
linguistic rejection; missing analyzer resources and uncertain/failed provider calls
are processing problems. `malformed_output` covers malformed answers and nested values;
`contract_violation` marks a well-formed form answer that breaks its fixed direction,
presentation or literal stem-concatenation contract. Disputed but well-formed Latin
stays `withheld`. Valid independent authority can still export a card when an
optional stage fails; `outcome_report.details.processing_outcomes` retains that
failure separately. `complete` is false while work, assessments or stages remain
deferred, failed, unknown or cancelled, even if an export operation completed.

`source_units` counts filtered recipe/objective work, including automatic objectives,
not lexical entries. Stages, distinct linguistic claims, generated candidates and
CardRef pairs have separate counts. A shared assertion with different supporting
checks counts once; one failed claim can affect multiple cards. Unattempted work
has null candidate/card IDs; missing recipe content does not invent exercises.
Source links identify confirmed input entries and controlled-phrase patterns by
file URI and JSON pointer. Limits separate call/token reservations and permission
caps from output selection. Renewed processing uses the existing explicit receipt
reconciliation; reporting does not reset budgets or create a second journal.
Untrusted exception details are omitted on publication and read; runtime credentials
are redacted. If redaction collides with a structural identity, reporting fails
without replacing the previous snapshot rather than publishing corrupted hashes.
Readable output escapes terminal controls and aggregates distinct findings across
each reason group; only its exercise example and source links are representative.
Structured findings suffice; private reasoning traces are neither needed nor shown.

Preview reconstructs all source/target/translation/stem/explanation/role/caveat
and rendered-front/back assertions. CSV repeats current-source reconstruction and
the full-card gate immediately before writing. Ineligible siblings stay out while
eligible siblings remain exportable. Existing output files and evidence-store
paths are protected.

`grammar-v1` is an explicit append-only new-note-type proposal. `migration-plan`
prints its complete fields, templates and CSS. Install it manually under a new
name matching the deck profile before importing CSV; no old template ordinal is
repurposed. CSV does not install templates or retire existing cards. Export reports
withheld objectives; it is not a managed handoff, native Anki acceptance, empirical
qualification, release or publication approval.

## Finite bilingual meaning and complete-card diagnostics (T237)

`meaning_evidence` checks source applicability, selected sense, whole utterances,
explanatory/role clauses and the actual front/back projection separately. It never
calls the renderer to establish truth. `meaning_language` contains newly composed
German/English utterances linked to bounded propositions from the retained Bennett
edition; [initial claims and independent dispositions](meaning-reference-review.md)
retain rejected candidates as well as accepted ones. This is an explicitly finite
development language, not a free-prose evaluator or a native linguistic study.

The actual form inventory is `source`, `target`, optional `translation`, derived
`stem`, optional `explanation`, every `caveat-N`, and `rendered`. `source` serializes
the entire entry and selected sense, so qualification checks unselected form/sense
metadata too. The phrase inventory is `construction`, then `translation-N`,
`explanation-N`, `roles-N` for **every** supplied reading, and `rendered`. A passed
construction does not silently qualify its prose. Projection checks verify exact
Latin prompts, instructional framing, each translated reading, every explanation,
all caveats and the absence of additional answer lines. Role clauses remain checked
even when the translation recipe does not display them separately.

Complete **diagnostic** coverage is available in German and English for:

- `form_translation`: the six independently tabulated present indicative active
  cells of *amō* (`amō`, `amās`, `amat`, `amāmus`, `amātis`, `amant`) in the selected
  `love` sense, without extra context/anchors. Every serialized source form must
  have an attested table/anchor reading and every selected feature must agree.
  Primary translations preserve person/number; only the listed present-active
  explanations and bounded-interpretation caveats are qualified.
- `phrase_translation`: the exact singular constructed readings *cum portā*
  (accompaniment), *porta hortī* (unspecified garden relation), *hortus bonus*
  (evaluative good), and *puer portam amat* (boy as lover, gate as loved entity).
  The selected senses, cases, gender, agreement, government and active third-person
  singular verb must independently pass constituent/construction checks. Listed
  different-wording phrase renderings preserve these propositions in both languages.

Each qualified phrase also requires the exact constructed exercise premise in
`reference.evidence`, tagged `constructed-exercise-context`. The renderer displays
that premise on the front and both blind requests receive it as explicitly
unverified context, not a reference answer. The genitive and verb examples stipulate
definite noun reference; the adjective example stipulates indefinite reference.
The *cum* example supplies a hypothetical *profectus est* motion setting and asks
for indefinite noun reference. This supplies the contextual premise of Bennett
§222 without claiming that every bare *cum* fragment expresses accompaniment.
Missing, changed or additional contexts prevent complete meaning evidence.

Qualification of a listed reading does not select every possible contextual
interpretation. Unknown reading alternatives, extra causal claims,
unverified naturalness or an unsupported source sibling leave the card incomplete.
The rejected `feel love` / `Liebe empfinden` proposals are compatible experiential
claims, not established equivalents of the isolated Latin finite predicate.
Finite diagnostics distinguish these compatible claims, recognized conflicting
person/number or lover/loved-role mappings, mixed ambiguous alternatives and
uninterpreted wording. A source-relative contradiction denotes a conflicting
translation mapping, not an assertion that both events are logically impossible.
All unlisted wordings, cells, contexts, senses, phrase variants and languages remain
unsupported. Recognition, cloze, production, PPP, segmentation and curated recipes
retain their prior partial coverage; a translation positive does not qualify them.
Curated rules, rendered curated cards and mnemonics still need actual human approval.

Analysis and semantic comparison use the same independent producer; immutable
readers reconstruct it from current source, reference and checker bytes. Both
provider roles receive the same readable, explicitly unverified source metadata
and requested assertion inventory, but no proposal output, supplied translation or
reference explanation. Controlled transport responses reconstruct only that captured
input. They are not independent linguistic evidence. Source-backed predicates and
independent language review supply the bounded semantic authority, not agreement.

A complete diagnostic requires all assertions and methods; ordinary installed
`v050-disabled` decisions and exports still withhold every automatic card. Exact
request/response commitments, all objections and alternatives remain in the saved
proof. Successful stopped-server reuse is tested before dependency/tamper denial.
No hosted inference, campaign restoration, held-out reference work, policy enablement,
evaluator qualification, release readiness or publication approval follows.
