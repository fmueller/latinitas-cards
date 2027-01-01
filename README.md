# Latinitas Cards

[![CI](https://github.com/fmueller/latinitas-cards/actions/workflows/build.yml/badge.svg)](https://github.com/fmueller/latinitas-cards/actions/workflows/build.yml)
[![Python 3.13 | 3.14](https://img.shields.io/badge/python-3.13%20%7C%203.14-blue)](https://www.python.org/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-green)](https://github.com/fmueller/latinitas-cards/blob/main/LICENSE)

Latinitas Cards is an offline-first CLI for building Latin Anki study cards from
existing decks or reviewed corpus annotations. It supports deck-first principal-part,
phrase and form-parsing workflows, and corpus-first exercises with German or English
study content. Confirm profiles and annotation claims, preview cards, then export
repeatable UTF-8 Anki text-import CSVs without modifying source decks or texts.

> **This version:** 0.5.1. See
> [publication status and limits](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.5.1.md)
> for the release record and compatibility boundaries.
> If you come from v0.5.0, read [what to copy before you upgrade](https://github.com/fmueller/latinitas-cards/blob/main/docs/upgrade-v0.5.1.md) first.
> Start with the [corpus-first walkthrough](https://github.com/fmueller/latinitas-cards/blob/main/docs/corpus-first-cards.md)
> or the [deck-first quick start](#quick-start).

For grammar cards from an evidence store, see the [pipeline and curated workflows](https://github.com/fmueller/latinitas-cards/blob/main/docs/v0.5.0-workflows.md)
for disposable offline examples, resumable stages, exact curated approvals and
CSV/manual handoffs. Automatic export requires accepted evidence for the exact
card; unsupported or unresolved claims remain withheld. You can also
[ask agents to review the cards](https://github.com/fmueller/latinitas-cards/blob/main/docs/delegated-review.md) of a scope that you name.
[Who accepts a card](#who-accepts-a-card) compares the ways. None of them is general
linguistic validation. Anki import, template replacement and installed-card
invalidation remain explicit manual operations. Broader language, hosted-provider
and native-client support must not be inferred from offline checks.
Configuration is not hosted permission.

## Workflow

The **deck-first** workflow reuses your existing vocabulary:

1. Inspect a CSV, APKG, or COLPKG source and confirm its field mapping.
2. Save the human-readable, versioned profile and reuse it on later runs.
3. Preview principal-part completion and recognition cards.
4. Generate a deterministic CSV with `LatinitasID` first for repeat imports.
5. Import the CSV into a prepared Anki note type, then repeat the import with the
   same note type and first-field matching.

Also available: [`managed` updates](#updating-imported-notes-managed) for notes you
already imported, [explanations and themes](#explanations-and-themes) on principal-part
answers, reviewed `form-parsing` exercises, and
[reviewed lexical/pattern selections and bounded phrase proposals](https://github.com/fmueller/latinitas-cards/blob/main/docs/reviewed-phrase-inputs.md)
via `phrases`, with separately reviewed translation/recognition exercises and offline
eligibility checks, deterministic approved CSV export and managed retained-slot updates.
Initial creation is manual CSV import plus explicit adoption; withdrawal remains a
blocked plan requiring reviewed manual resolution, not CSV omission or automatic retirement.

The **[corpus-first workflow](https://github.com/fmueller/latinitas-cards/blob/main/docs/corpus-first-cards.md)** starts from reviewed Latin passages:
normalize Latin text, USFX or a supported TEI edition, import aligned translations,
review annotation claims, rank candidates and keep a sticky selection, then preview
and export a new corpus CSV. The walkthrough covers all four recipes, English output,
deselect/restore and the separate adoption/managed-update boundary. Reference
translations guide study, not automatic grading. Initial CSV import can create notes;
managed CSV updates cannot create or retire them. See the
[complete TEI subset and exclusions](https://github.com/fmueller/latinitas-cards/blob/main/docs/normalized-corpus.md#recognized-tei-elements)
and [agent contract](https://github.com/fmueller/latinitas-cards/blob/main/docs/agent-cli-contract.md) for schemas, diagnostics and reasons.
Cards show readable author, work and passage citations, with expandable source details
and lossless technical provenance. Verified links are limited to the supported Caesar
and Aeneid editions/passages; an online passage link does not establish equality with
the pinned source bytes or grant redistribution rights. See the
[citation and provenance guide](https://github.com/fmueller/latinitas-cards/blob/main/docs/corpus-first-cards.md#citations-and-source-provenance)
and [v0.4.0 evidence and limits](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.4.0.md).

Profiles select recipes explicitly; the approved representative profile uses
`principal_part_completion` and `principal_part_recognition`. It uses the semantic role
`perfect_passive_participle` (PPP), not the legacy `supine` role. CLI controls and
diagnostics are English; generated study content follows the profile's explicit
`language_tag` (default `de`): English for primary subtag `en`, otherwise German.

The profile workflow never mutates the source CSV/APKG/COLPKG. ID-less CSV sources
require explicit identity reconciliation decisions on first use or when review items
appear; unchanged rows with a valid manifest are reused automatically. See the focused
[identity contract](https://github.com/fmueller/latinitas-cards/blob/main/docs/stable-generated-note-identity.md) and
[CSV/import workflow](https://github.com/fmueller/latinitas-cards/blob/main/docs/deterministic-csv-export.md) for ownership, recovery, and
Anki setup details.

## Installation

**Prerequisites:** Python 3.13 or 3.14. Linux and macOS are supported; Windows is not supported.
The default install needs no CLTK, Stanza or PyTorch.

### PyPI installation

Choose one isolated install from [PyPI](https://pypi.org/project/latinitas-cards/).
These commands install the latest published version; check `latinitas-cards --version`
and the release record above when comparing it with this 0.5.1 documentation.

```bash
uv tool install latinitas-cards
# Or, with pipx:
pipx install latinitas-cards
# Or, with pip inside an activated virtual environment:
python -m venv .venv
source .venv/bin/activate
pip install latinitas-cards
```

Upgrade using the same installer (activate the venv first for pip):

```bash
uv tool upgrade latinitas-cards
pipx upgrade latinitas-cards
pip install --upgrade latinitas-cards
```

The bundled Vulgate is not in the wheel or sdist. For corpus workflows, supply
your own USFX path and optionally `--descriptor FILE` for corpus metadata.

### Git development checkout

The development checkout remains available with [uv](https://docs.astral.sh/uv/).
The command below checks out the v0.5.1 release tag once available. To work on
the latest development version instead, clone without `--branch v0.5.1`.

```bash
git clone --branch v0.5.1 --depth 1 https://github.com/fmueller/latinitas-cards.git
cd latinitas-cards
uv sync --locked
uv run latinitas-cards --help
```

### Experimental annotation extras

Both `annotate` and `annotate-gpu` are experimental; the two extras must not be combined.
`annotate` downloads Stanza models on first run (network and disk space required).
For a checkout, the CPU extra installs CLTK 2, Stanza and CPU-only PyTorch:

```bash
uv sync --locked --extra annotate
```

uv's CPU torch index and extra conflict do not transfer to pip. Use this CPU-extra
command inside the activated venv on Linux:

```bash
pip install 'latinitas-cards[annotate]' --extra-index-url https://download.pytorch.org/whl/cpu
```

On macOS, PyPI's torch wheels are already CPU-only; use
`pip install 'latinitas-cards[annotate]'`. pip does not enforce uv's extra conflict:
choose one extra, never both. The additional index participates in dependency
resolution; use only trusted indexes and review the resolved packages.

> [!WARNING]
> **Highly experimental:** `uv sync --locked --extra annotate-gpu` selects CUDA
> PyTorch instead on compatible Linux/NVIDIA systems. The pip equivalent is
> `pip install 'latinitas-cards[annotate-gpu]'` in a separate venv,
> without the CPU index. It needs a matching NVIDIA driver and is not tested in CI.
> This is not a claim of verified macOS GPU or Windows support. Core deck-first
> workflows do not require CLTK, Stanza, PyTorch, or network access.
>
> `annotate --use-llm` sends source-derived forms and analyses to the configured Ollama
> endpoint. Do not use a remote endpoint with private deck data without reviewing that
> endpoint's privacy and retention policy.

## Quick start

Use the installed CLI and your own Latin APKG, COLPKG or CSV source. Replace the
example source path below; the package does not include repository test fixtures.
For corpus inputs instead, follow the corpus-first walkthrough linked above.

```bash
workdir="$(mktemp -d)"
profile="$workdir/profile.json"
output="$workdir/generated-principal-parts.csv"
source="/path/to/your/latin-deck.apkg"

# Propose, explicitly confirm, and save a reusable profile.
latinitas-cards setup \
  --input "$source" \
  --profile "$profile" \
  --recipe principal_part_completion \
  --recipe principal_part_recognition \
  --non-interactive \
  --confirm \
  --json

# Preview without writing the generated CSV.
latinitas-cards preview \
  --input "$source" \
  --profile "$profile" \
  --limit 2

# Write deterministic UTF-8 Anki text-import CSV. The first export needs
# --approve-fresh-import; later exports reuse the checkpoint state that is
# saved next to the source as <source>.latinitas-cards.json. To keep
# it across renamed exports, see docs/source-streams.md.
latinitas-cards generate \
  --input "$source" \
  --profile "$profile" \
  --output "$output" \
  --approve-fresh-import
```

Profiles are JSON files, so give them a name ending in `.json`. `setup` and `terminology upgrade`
warn before they save under another suffix such as `.toml`; the content is JSON all the same.
A profile that already has such a name still loads.

For an interactive setup, omit `--non-interactive --confirm`; review the proposed
examples, answer the questions and confirm. Enter keeps a suggested value. If setup suggests a
meaning field, `-` saves none. Answer `y` at the last question to save the profile.
Field suggestions rank sampled content (values matching principal-part forms, single-word
shapes) alongside field names, and the proposal shows sample values and the reason for each suggestion. When the evidence
ties, conflicts, or is too sparse, setup requires an explicit field choice — pass
`--lexical-entry-field`/`--principal-parts-field` or answer the interactive choice
prompt — before a profile can be saved. Repeat `--role` in semantic order when
correcting a proposal, for example:

```bash
latinitas-cards setup \
  --input source.csv \
  --profile .latinitas/profile.json \
  --role present_infinitive \
  --role present_1s \
  --role perfect_1s \
  --role perfect_passive_participle
```

For the [reviewed source layouts](https://github.com/fmueller/latinitas-cards/blob/main/docs/source-extraction-fixtures.md), the saved
profile can turn on `pipe_alternatives` (keep `|` alternatives within a role) and
`trailing_poet_hint` (keep a trailing `poet.` after the perfect form as a hint). Both are
off by default; check representative values before turning them on. Alternatives and hints are kept as source evidence, never
guessed into a single answer: unresolved forms are left off the cards and listed in the
preview. Zero-card entries are not exported.

Three more settings recover notes with usage text, compound markers and deponents:

```bash
latinitas-cards setup --input source.csv --profile .latinitas/profile.json --reconfigure \
  --usage-notes --compound-pipes --deponent-layouts
```

- `--usage-notes` separates markers such as `+ Dat.` and explanations such as
  `placet + Dat. = es gefällt jemandem` from the forms and reads a lone `-` as an absent
  form. A note with text that no rule recognizes, such as `(selten)`, is skipped.
- `--compound-pipes` reads `|` inside a word, as in `ab|sūmere`, as a compound marker. It
  cannot be combined with `pipe_alternatives`.
- `--deponent-layouts` reads entries such as `loquī, loquor, locūtus sum`. They make cards
  after you accept their `verb_class` claim.

Before saving, setup lists notes that make cards without these three settings but none with
them, and recorded rejections that would stop counting. A new profile for a source with a
decision file gets the same check. Interactive setup asks about a setting only if the source
contains such text. The [parser guide](https://github.com/fmueller/latinitas-cards/blob/main/docs/principal-part-parsing.md)
has the exact rules.

A deck that also holds nouns and adjectives can make cards for them in the same run. Name the source
tags of each word class, or the field that holds it:

```bash
latinitas-cards setup --input deck.apkg --profile profile.json --reconfigure \
  --noun-tag Substantiv --adjective-tag Adjektiv --verb-tag Verb
latinitas-cards generate --input deck.apkg --profile profile.json --output verbs.csv \
  --approve-fresh-nominal-import
```

If you never exported verbs from this deck, also add `--approve-fresh-import` for a package or
`--approve-scope` for a CSV file. `generate` writes the new cards to `verbs.nominal.csv` for a note type of
their own. Rows of verbs with a word class do not change, but notes without one are skipped, also verbs.
Entries must spell out every form. The
[guide to noun and adjective cards](https://github.com/fmueller/latinitas-cards/blob/main/docs/nominal-cards.md) has the
rules, the card counts and the note type to create in Anki.

Generation also requires plausible verb endings for the lemma and the configured
infinitive, present first-person and perfect first-person roles. Non-verb entries
are withheld as `not_a_verb_entry`; matching the role count alone is not enough.
`velle`, `nōlle`, `mālle` and `posse` are skipped with this reason too.
Parenthetical notes remain in source evidence but never become forms or alternatives.
For a mixed deck with explicit word-class tags, add `--include-source-tag Verb`
during `setup` and confirm the proposal. The saved `include_source_tag` requires an
exact source tag match; it does not bypass the verb checks. CSV sources without
source tags do not match this filter.

To see what became of every source note, ask `preview` for the complete skip report. It
replaces the short preview and has one row per note, never cut off:

```bash
latinitas-cards preview --input source.csv --profile .latinitas/profile.json --report-table
latinitas-cards preview --input source.csv --profile .latinitas/profile.json --json
latinitas-cards preview --input source.csv --profile .latinitas/profile.json --report-csv skips.csv
```

Each row gives the outcome, the main reason, other reasons, the refused or separated text and
whether usage notes, compound pipes and deponent layouts changed the outcome. The
[parser guide](https://github.com/fmueller/latinitas-cards/blob/main/docs/principal-part-parsing.md)
explains the columns.

### Reviewing claims

Some cards wait until you accept a claim, such as the perfect passive participle of a verb. You can
decide in a spreadsheet:

```bash
latinitas-cards claims export-review source.csv --profile .latinitas/profile.json --out review.csv
latinitas-cards claims import-review source.csv --profile .latinitas/profile.json --sheet review.csv
```

Between the two commands, write `accept` or `reject` and your name into the rows you have checked, and
leave the others empty. The import records all your decisions or, if a row has a problem, none. For regular verbs like
`laudāre` the sheet suggests splits and explanations with their evidence. A suggestion does not count until you
accept it. `claims list` and `claims record` do the same for single claims. `claims archive-stale` lists decisions
that no longer fit, and changes nothing until you choose some with `--entry` or `--all`. Those are archived and never
count again. **Back up the decision file `<source>.claims.json`**; without it, rejected cards come back.
See the [claim guide](https://github.com/fmueller/latinitas-cards/blob/main/docs/reviewed-claim-cli.md).

If you export the same collection from Anki under a new file name, record that with
[`streams confirm`](https://github.com/fmueller/latinitas-cards/blob/main/docs/source-streams.md). Your decisions and the checkpoint then stay with
the collection.

### Who accepts a card

| Way | Who decides | What it covers |
| --- | --- | --- |
| `claims`, `pipeline review` | You | The claim or the card that you checked |
| [Delegated review](https://github.com/fmueller/latinitas-cards/blob/main/docs/delegated-review.md) | Agents that you ask, within a scope that you name | Pipeline and authored cards, each checked by an independent reviewer and marked `agent-delegated` |
| Automatic policy | The program | Only the exact pipeline cards that an installed policy records |

Settings for the look of the cards, such as `--meaning-front` or `--withheld-analysis`, accept nothing.
Accepting a card changes nothing in Anki: you import every file yourself.

### Preparing the import

Prepare the generated note type, fields, template, and HTML import setting before the
first import; the note type keeps a user-owned `Personal Notes` field that generated CSVs
never contain. For repeat imports, use the same note type with `LatinitasID` as the
first/matching field; `Personal Notes` stays unmapped because no CSV column exists for it.
Map a legacy CSV's `Personal Notes` column to **Ignore field** on every repeat import. The
[deterministic CSV export guide](https://github.com/fmueller/latinitas-cards/blob/main/docs/deterministic-csv-export.md) has the complete
checklist, including native Anki behavior already verified in a disposable collection;
retest it there before relying on it.

Collections from earlier pre-release Latinitas models are never silently converted: the
[legacy transition policy](https://github.com/fmueller/latinitas-cards/blob/main/docs/legacy-transition.md) keeps such data read-only, retains
collections with valuable history or personal annotations, and offers only an explicitly
approved, backed-up fresh start into a new dedicated note type for disposable data.

Treat setup JSON, terminal previews, skip reports, generated CSVs, and identity manifests as
source-derived data: they can contain study text, stable IDs, and provenance. Redact
them before sharing an issue or other public report.

## Updating imported notes (`managed`)

`managed` prepares a reviewed update CSV for notes already in your collection, so
their scheduling can be kept under the offline checklist. It never opens Anki's
collection backend; `capture` reads only an explicitly attested closed backup copy.
You import the update file in Anki.

Try the complete sequence on a **sanitized disposable fixture**, without assembling
snapshot or baseline JSON by hand (run from this repository):

```bash
work=$(mktemp -d)
uv run --with anki==26.9.3 python scripts/check-managed-capture.py \
  --output-dir "$work/evidence"
```

This runs the installed CLI's `capture`, `adopt`, `plan`, `approve`, `emit`, a
fixture-only native import, another closed capture, and `observe`. It writes every
request/result plus `commands.json` and checks full card/history/model/deck tables,
personal text and manual tags. It does not verify the Desktop dialog or AnkiMobile.

For your destination, first follow the [closed-backup acquisition and adoption
guide](https://github.com/fmueller/latinitas-cards/blob/main/docs/managed-capture-and-adoption.md). Schema-18 protobuf definitions are
optional; no Anki runtime is added to the default installation. The selection file
records your collection/profile binding and the **whole immutable source/object
membership**; the ownership file records each note's explicitly reviewed tag origins
and keep overrides. Neither visible Latin text nor a deck name supplies identity.

```bash
uv run --with anki==26.9.3 latinitas-cards managed capture closed-backup.anki2 \
  --selection selection.json --closed-backup --interval-confirmed > snapshot.json
uv run latinitas-cards managed adopt snapshot.json --ownership ownership.json \
  --review 'reviewed each note and its ownership' --state baseline.json
uv run latinitas-cards managed plan request.json > plan.json      # what would change
uv run latinitas-cards managed approve plan.json \
  --operation '<id from plan>' --review 'why this change is OK' > approval.json
uv run latinitas-cards managed emit handoff.json --state baseline.json --output updates.csv
# Import updates.csv in Anki, then record what actually happened:
uv run latinitas-cards managed observe observation.json --state baseline.json --interval-confirmed
```

If a note was imported without a form, such as the PPP, `managed plan` can offer
[the missing cards](https://github.com/fmueller/latinitas-cards/blob/main/docs/managed-capture-and-adoption.md#adding-cards-for-disabled-slots).
Each new card needs its own approval; the other cards keep their history.

Back up first and don't review or sync on any device until the result is recorded.
Backup recoverability, snapshot freshness and the edit-free interval are operator
attestations: a nonempty backup/hash is not restoration proof, and the tool enforces
no snapshot age bound or collection lock. Emission is supported offline handoff,
not automated collection application or proof of a successful native import.
Content fields and tags can be updated, and missing cards can be added as described above. Creating
notes and retiring or reactivating cards is not supported. Capture/adoption are not apply approval. Proposals and the plan/handoff/
observation envelopes remain explicit JSON; the runnable fixture demonstrates their
construction, and the format and full checklist are in
[destination snapshots and file transport](https://github.com/fmueller/latinitas-cards/blob/main/docs/destination-snapshots-and-file-transport.md).

## The note type in Anki

Create the note type for the generated cards by hand before the first import. `reference-setup` prints its
fields, card templates and styling; add `--layout nominal` for nouns and adjectives. `inspect` tells you how the
note types in a package compare with them. Export the whole collection from Anki for that, with "Support older Anki
versions" turned on:

```sh
latinitas-cards reference-setup --out note-type.md
latinitas-cards inspect --input exported-collection.colpkg
```

See the [guide](https://github.com/fmueller/latinitas-cards/blob/main/docs/reference-note-type.md#print-the-setup-or-check-a-package).

## Explanations and themes

Set the look of principal-part answers in the saved profile's `morphology` section.
`setup` has an option only for its [`terminology`](#grammatical-terminology); edit the rest by hand.

```json
"morphology": {
  "version": 1, "theme": "muted", "appearance": "light", "comparison": "static",
  "terminology": {"version": 1, "language": "latin"}
}
```

`theme` is `muted` or `monochrome`; `appearance` is `light` or `dark` (fixed, not
following device night mode); `comparison` is `static` (default) or `disclosure`.
`setup --reconfigure` keeps every saved value that still fits the source, including
these settings, the field mapping, roles, language, deck, tags and recipes. Where a new
proposal differs, setup shows both and keeps the saved value unless you change it with an
option or an answer. A field or note type that no longer exists is proposed again.
With an existing profile and no `--reconfigure`, options apply to that run only. An explicit `morphology` object must include `"version": 1` and versioned
terminology. Explicitly upgrading a legacy profile uses muted/light/static defaults
when the whole section was absent.
Paste the reference CSS into your note type by hand; see
[reference note type](https://github.com/fmueller/latinitas-cards/blob/main/docs/reference-note-type.md#morphology-presentation-contract).

### Source meaning on fronts and backs

Completion and recognition fronts show the source meaning by default. To leave it out,
save the choice, or override it for one run:

```sh
latinitas-cards setup --input source.csv --profile profile.json --reconfigure --meaning-front hide
latinitas-cards preview --input source.csv --profile profile.json --meaning-front show
```

Answers still show the meaning, and the `Meaning` field does not change. Claim decisions,
note identities and the export checkpoint stay valid; changed prompts of imported notes
need renewed payload approval. Saving `hide` invalidates earlier human and automatic
decisions on `pipeline` cards that use this profile; a separate profile keeps them.

Card backs show the meaning in line by default. `--meaning-back disclosure`, in `setup`,
`preview` and `generate`, asks for backs that hide it behind a control you open by click,
Enter or Space. In Anki Desktop, `1` to `4` still grade the card while the control has the focus.
The two settings do not depend on each other. A CSV cannot change card backs:
[replace the ten backs in Anki by hand](https://github.com/fmueller/latinitas-cards/blob/main/docs/reference-note-type.md#switching-to-other-card-backs).
Saving `disclosure` affects `pipeline` decisions as described above.

### Withheld analysis on answers

Answers show translations, stem splits and explanations only after you accept them. By default,
texts say where analysis is withheld, for example after each form without any accepted analysis.
To shorten the answers, save another mode:

```sh
latinitas-cards setup --input source.csv --profile profile.json --reconfigure --withheld-analysis hide
```

| Mode | Answers | `Principal Parts` or `Dictionary Form` field |
| --- | --- | --- |
| `placeholders` (default) | All these texts | A blocked form has a marker |
| `neutral` | One line in place of these texts | Blocked forms are left out |
| `hide` | None of these texts | Blocked forms are left out |

A form is blocked if it is unresolved, rejected or still needs its review, such as a PPP. It has no
card in any mode. Other source forms, their accepted analysis and rows for absent forms always stay, and
completion fronts keep their review marker. The lemma stays visible without a marker in every
mode, even if it is a blocked form. **No mode accepts a claim or adds a card.** Your
decisions, `claims inspect`, note identities and the export checkpoint work as before.

With another mode, answers, the field in the table and the hidden `Profile` digest change at the next
import; card templates and CSS do not. Managed updates of imported notes need renewed payload approval, and `pipeline`
decisions are affected as described above. The mode is a saved setting without an option for
a single run.

### Grammatical terminology

Principal-part answers and contextual form-parsing answers default to Latin terminology.
To use the profile's language, save the choice, or override it for one run:

```sh
latinitas-cards setup --input source.csv --profile profile.json --reconfigure --terminology user
latinitas-cards preview --input source.csv --profile profile.json --terminology latin
```

Interactive setup asks when it creates or reconfigures a profile. The profile stores the choice as
`"terminology": {"version": 1, "language": "user"}` inside `morphology`. `setup` writes deck
profiles only; in a form-parsing input or a corpus profile, edit this entry by hand.
`user` uses the profile's `language_tag` and supports German (`de`) and English (`en`),
including regional tags.
Unknown settings, unsupported versions and unsupported user languages fail validation.
Latin terminology works with any `language_tag`.

Legacy profiles without terminology are rejected on ordinary load. Explicitly upgrade
to Latin defaults with `latinitas-cards terminology upgrade old-profile.json new-profile.json`;
the old file is untouched and existing output files are never overwritten.
An explicitly supplied `terminology` object must include `"version": 1`.
Both `preview`/`generate --profile` and `form-parsing preview`/`export` accept
`--terminology latin|user`. They print the effective setting with `source: profile`, or
`source: override` if you gave the option, even with the value of the profile.
Form-parsing reports go to stderr so stdout remains JSON.

Controlled feature values (such as `nominativus` and `pluralis`) remain canonical
in reviewed claims and display as `Kasus: Nominativ`, `Numerus: Plural` in German.
Values outside the vocabulary still need explicit individual review and display
verbatim, never machine-translated. Changing terminology does not change reviewed
explanatory prose or translations.
Outside `pipeline` runs, changing terminology preserves claim fingerprints, linguistic reviews,
identities and frozen card slots. Changed answer payloads require renewed managed approval, not renewed
linguistic review. Separately approved retained-slot updates are available for current
principal-part, parsing and phrase layouts. CSV installs no templates or CSS. Your own CSS
and card backs are kept and must survive each import; changed fields, template names,
ordinals or fronts fail closed and need reviewed manual setup, never silent rebinding.

Use a separate profile for the other terminology if a `pipeline` run uses this one. A copied profile
does not find the [source streams](https://github.com/fmueller/latinitas-cards/blob/main/docs/source-streams.md)
of the original, nor the rejections stored only there. If the deck belongs to such a stream, an export
with the copy rewrites the checkpoint next to the deck, and the next `generate` with the original stops
with `checkpoint_conflict` until you run the `streams confirm` command from the message with
`--ignore-adjacent-state checkpoint`. If you also exported noun or adjective cards, add
`--ignore-adjacent-state nominal-checkpoint` to the same command. After you save another value,
`pipeline preview`, `export` and `resume` stop with `changed profile/input`. With the changed profile, earlier
human and automatic acceptances do not count, nor do decisions by agents if the reviewed question or
answer changes. Refusals and objections cover only the exact text that was reviewed. To go back,
restore the deck profile and the pipeline files exactly, before you use the changed profile to export,
resume or run a stage.

### Card language

Fixed card text follows the profile's `language_tag`. A primary subtag of `en` (such as
`en-GB`) renders English phrase prompts and answers, principal-part front role labels,
comparison and withheld text. Grammatical answer labels follow `terminology`: English in
`user` mode, Latin in `latin` mode. Any other tag renders German exactly as before.
Latin-first prompts such as `Formam resolve.` and reviewed free text are never translated.
Note IDs, card keys, slots and CSV columns do not change with language.

Write reviewed form translations and phrase references in the card language. Form
translations require a profile tag with primary subtag `de` or `en`. A phrase reference
declares `"language": "de"` (the default) or `"en"`, and only a reference matching the card
language renders; another is withheld even when accepted. The tool trusts the declared
language and does not detect it from the text.

Principal-part claim decisions stay valid when you change `morphology`, `presentation`,
recipes, the source-tag filter or a parsing setting, unless the change alters the claimed
form itself. If `--usage-notes`, `--compound-pipes` or `--deponent-layouts` alters it, an
earlier rejection usually still withholds the role until you decide on the new form. A
rejection recorded while usage notes, compound pipes or `pipe_alternatives` was already on can
stop counting when you change one of these three; setup warns first. See
[earlier decisions](https://github.com/fmueller/latinitas-cards/blob/main/docs/principal-part-parsing.md#earlier-decisions).
Decisions on notes that the filter leaves out are reported as stale until those notes are
included again. New decisions also survive another generated note type, deck or tags. A v0.5.0 decision survives those only if generated note
type, deck, tags, recipes, filter, `pipe_alternatives` and `trailing_poet_hint` had their
defaults when it was recorded, and it becomes stale if its filter is replaced or removed.
Phrase and form-parsing decisions bind the whole profile except `morphology`,
`presentation`, `usage_notes`, `compound_pipes` and `deponent_layouts`.

All of them bind `language_tag`. Switching a profile from `de` to `en` therefore makes every
reviewed claim of that profile stale, not only translations. Review each claim again, with
English values, before cards become eligible, and repeat your rejections too: a stale one
does not count. The old decisions stay in the file, block no new ones and count again when you
return to the old language, unless you
[archive them](https://github.com/fmueller/latinitas-cards/blob/main/docs/reviewed-claim-cli.md#stale-and-duplicate-entries).
Applying the switch to imported notes is a managed retained-slot update with renewed approval.

## Experimental and planned capabilities

These remain available for legacy workflows, not release promises:

- `split --output-format apkg`: experimental APKG mutation and split-note cloning;
- `cloze` and `preview`/`generate --usfx`: experimental corpus-based generation; and
- `annotate`: experimental CLTK/Stanza analysis, with optional Ollama disambiguation.

Structural parser counts do not establish eligible-verb or universal morphological
coverage; full grammatical parsing and live (in-Anki) updates are not implemented.
PPP and supine remain distinct semantic roles.

`form-parsing` offers offline, individually reviewed contextual feature preview and
fresh CSV export, not automatic analysis or managed application. Display checks
passed only for test notes on Anki Desktop 26.09.2 and AnkiMobile 25.09. See the
[review policy and separate manual reference setup](https://github.com/fmueller/latinitas-cards/blob/main/docs/contextual-form-parsing.md).

Authored JSONL study notes can be validated, previewed, and exported without corpus
resources or profile mappings:

```bash
uv run latinitas-cards authored validate notes.jsonl --namespace my-course
uv run latinitas-cards authored preview notes.jsonl --namespace my-course --kind vocab
mkdir -p authored-csv
uv run latinitas-cards authored export notes.jsonl --namespace my-course \
  --output-dir authored-csv --deck 'Latin::Authored'
```

Validation and preview write nothing; export writes one CSV per selected kind and
never changes the input. See the [authored import guide](https://github.com/fmueller/latinitas-cards/blob/main/docs/authored-note-import.md) for combined filters,
whole-file diagnostics, and first/repeat Anki import with Personal Notes unmapped.
To let agents review these cards within a scope that you name, see
[delegated review of authored cards](https://github.com/fmueller/latinitas-cards/blob/main/docs/delegated-authored-review.md).

For loosely structured Markdown, ask your repository agent to use
[`extracting-authored-notes`](https://github.com/fmueller/latinitas-cards/blob/main/.agents/skills/extracting-authored-notes/SKILL.md)
(also installed under `.claude/skills/`). Supply notes, language, a stable namespace,
and any existing JSONL. Review QA keys and the validated preview before export;
re-extraction preserves keys and skip decisions and reports new/changed/missing items.

## Documentation

- [Corpus-first cards: reviewed inputs, ranking, selection and export](https://github.com/fmueller/latinitas-cards/blob/main/docs/corpus-first-cards.md)
- [Upgrading to v0.5.1 and going back](https://github.com/fmueller/latinitas-cards/blob/main/docs/upgrade-v0.5.1.md)
- [v0.5.1 release record and limits](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.5.1.md)
- [v0.5.0 publication record](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.5.0.md)
- [v0.4.0 readiness, native acceptance, publication status and limits](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.4.0.md)
- [Corpus citations and source provenance](https://github.com/fmueller/latinitas-cards/blob/main/docs/corpus-first-cards.md#citations-and-source-provenance)
- [Normalized corpus formats and supported TEI subset](https://github.com/fmueller/latinitas-cards/blob/main/docs/normalized-corpus.md)
- [Agent CLI contract](https://github.com/fmueller/latinitas-cards/blob/main/docs/agent-cli-contract.md)
- [Maintainer PyPI release runbook](https://github.com/fmueller/latinitas-cards/blob/main/docs/releasing.md)
- [Changelog](https://github.com/fmueller/latinitas-cards/blob/main/CHANGELOG.md)
- [v0.1.0 release readiness](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-readiness.md)
- [v0.1.1 release readiness and limitations](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.1.1.md)
- [v0.2.0 release readiness and limitations](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.2.0.md)
- [v0.2.1 release readiness, accepted Linux native evidence and limits](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.2.1.md)
- [v0.3.0 publication evidence, offline walkthrough and limits](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.3.0.md)
- [Authored note JSONL import format](https://github.com/fmueller/latinitas-cards/blob/main/docs/authored-note-import.md)
- [Stable generated-note identity](https://github.com/fmueller/latinitas-cards/blob/main/docs/stable-generated-note-identity.md)
- [Principal-part parser support matrix](https://github.com/fmueller/latinitas-cards/blob/main/docs/principal-part-parsing.md)
- [Noun and adjective cards](https://github.com/fmueller/latinitas-cards/blob/main/docs/nominal-cards.md)
- [Sanitized representative-deck validation](https://github.com/fmueller/latinitas-cards/blob/main/docs/representative-deck-validation.md)
- [Deterministic CSV export and Anki import](https://github.com/fmueller/latinitas-cards/blob/main/docs/deterministic-csv-export.md)
- [Several exports of one collection](https://github.com/fmueller/latinitas-cards/blob/main/docs/source-streams.md)
- [Reference note type and safe import](https://github.com/fmueller/latinitas-cards/blob/main/docs/reference-note-type.md)
- [Legacy note-model transitions](https://github.com/fmueller/latinitas-cards/blob/main/docs/legacy-transition.md)
- [Destination snapshots and file transport](https://github.com/fmueller/latinitas-cards/blob/main/docs/destination-snapshots-and-file-transport.md)
- [Managed CSV native verification](https://github.com/fmueller/latinitas-cards/blob/main/docs/managed-csv-native-verification.md)
- [Managed CSV Desktop dialog verification](https://github.com/fmueller/latinitas-cards/blob/main/docs/managed-csv-desktop-verification.md)
- [Claim review policy](https://github.com/fmueller/latinitas-cards/blob/main/docs/claim-review-policy.md)
- [Reviewed claim CLI and offline checks](https://github.com/fmueller/latinitas-cards/blob/main/docs/reviewed-claim-cli.md)
- [Delegated agent review of pipeline cards](https://github.com/fmueller/latinitas-cards/blob/main/docs/delegated-review.md)
- [Delegated agent review of authored cards](https://github.com/fmueller/latinitas-cards/blob/main/docs/delegated-authored-review.md)
- [Pipeline and curated workflows](https://github.com/fmueller/latinitas-cards/blob/main/docs/v0.5.0-workflows.md)
- [Pipeline export receipts and manual resolution](https://github.com/fmueller/latinitas-cards/blob/main/docs/pipeline-export-handoff.md)
- [Closed-backup capture, adoption and added cards](https://github.com/fmueller/latinitas-cards/blob/main/docs/managed-capture-and-adoption.md)
- [Contextual form parsing](https://github.com/fmueller/latinitas-cards/blob/main/docs/contextual-form-parsing.md)
- [Morphology native verification](https://github.com/fmueller/latinitas-cards/blob/main/docs/morphology-native-verification.md)
- [Third-party notices](https://github.com/fmueller/latinitas-cards/blob/main/THIRD_PARTY_NOTICES.md)
- [License compatibility audit](https://github.com/fmueller/latinitas-cards/blob/main/docs/license-compatibility-audit.md)

## Development and contribution

Set up the pinned development toolchain and local hooks with
[mise](https://mise.jdx.dev):

```bash
mise run setup
```

Read [AGENTS.md](https://github.com/fmueller/latinitas-cards/blob/main/AGENTS.md) for the project structure, coding conventions, test
commands, and contribution/commit policy. The required local checks are:

```bash
uv run ruff check
uv run mypy
uv run pytest -v
```

## Support

There is no support SLA or live Anki-collection assistance. Report reproducible issues
through the [GitHub issue tracker](https://github.com/fmueller/latinitas-cards/issues)
with sanitized commands and error output; do not upload private decks or credentials.

## License

[GPL-3.0-or-later](https://github.com/fmueller/latinitas-cards/blob/main/LICENSE)
