# Noun and adjective cards

One deck often holds verbs, nouns and adjectives in the same note type. With `nominal` settings in the
profile, the same `preview` and `generate` run also makes cards for nouns and adjectives. The cards and
CSV rows of verbs with evidence for their word class do not change. Without the settings, every note is
read as a verb, as before.

## Turn them on

Every note needs evidence for its word class, either source tags or one field with exact values:

```bash
latinitas-cards setup --input deck.apkg --profile profile.json --reconfigure \
  --noun-tag Substantiv --adjective-tag Adjektiv --verb-tag Verb

latinitas-cards setup --input deck.csv --profile profile.json --reconfigure \
  --word-class-field Wortart --noun-tag Substantiv --adjective-tag Adjektiv --verb-tag Verb
```

With `--word-class-field`, the other three options name values of that field. CSV files have no source
tags, so they need the field. A saved field stays in force until you name another one or return to source
tags with `--word-class-field -`. Each of the three options can be repeated. Name evidence for verbs and
for nouns or adjectives. `--nominal-recipe` and `--nominal-note-type` change the recipes and the note
type, and `--no-nominal` turns the cards off. Interactive setup asks if the source has typical tags such
as `Substantiv`, and it turns nothing on by itself.

**The form of a word never decides its class.** A note without evidence is skipped as
`word_class_missing`, also a verb that made cards before. A note with evidence for two classes is skipped
as `word_class_conflict`. If you already exported such a verb, its row is no longer in the verb CSV; its
cards in Anki stay as they are. `include_source_tag` applies only to notes that count as verbs. If the class
comes from tags, it must be one of the verb tags.

Recorded decisions become stale if a verb loses its class evidence, if any note changes its class, or if
you turn nominal cards off after deciding on nouns or adjectives. They then no longer count, but they block
no new decisions, and restoring the earlier evidence or setting makes them count again. An
[archived entry](reviewed-claim-cli.md#stale-and-duplicate-entries) never does.

## What an entry must look like

The entry is read from the principal-parts field. Forms are separated by commas, whatever separator the
verbs use. The gender stands on the same line as the last form.

| Entry | Roles |
| --- | --- |
| `īnsula, īnsulae f.` | nominative singular, genitive singular, gender |
| `pars, partis f. (Gen. Pl. partium)` | also the genitive plural |
| `castra, castrōrum n. (Pl.)` | nominative plural, genitive plural, gender |
| `locus, loca m.` or `mōs, mōrēs m.` | nominative singular, nominative plural, gender |
| `aliēnus, aliēna, aliēnum`, `ācer, ācris, ācre` or `paucī, paucae, pauca` | masculine, feminine, neuter |
| `fortis, forte`, `fortior, fortius` or `omnēs, omnia` | masculine/feminine, neuter |
| `maior, maiōris` or `major, majōris` | masculine/feminine, genitive singular |
| `maius, maiōris` or `facile, facilis` | neuter, genitive singular |
| `fēlīx, fēlīcis` | all genders, genitive singular |

Gender is `m.`, `f.`, `n.` or `c.`. Nothing is completed or guessed, so these entries are skipped:

| Code | Example | What to do |
| --- | --- | --- |
| `abbreviated_form` | `bonus, -a, -um`, `īnsula, ae f.` | Write every form in full. |
| `ambiguous_termination` | `ācer, ācris`, `paucī, paucīs`, `bonus, bonis` | Write the forms of one row above, as in `ācer, ācris, ācre`. |
| `nominal_form_mismatch` | `īnsula, īnsulae`, `castra, castrōrum n.` | Add the gender or the mark `(Pl.)`, and remove any other remark. |
| `nominal_form_mismatch` | `vīs, vim f.`, `castra, castrīs n.`, `dux, ducibus m.`, `rēx, rēgī m.` | Write the genitive or the nominative plural as the second form, and for a plural-only noun the genitive with `(Pl.)`. |
| `nominal_form_mismatch` | `rēs, rēs f.`, `nūbēs, nūbēs f.` | A plural that is spelled like the first form is not recognized. Write the genitive: `rēs, reī f.`, `nūbēs, nūbis f.` |
| `ambiguous_annotation` (only with usage notes on) | `deus, deī m. (dīvus)` | Remove the remark or write it as a usage note. |
| `unbalanced_parenthetical_note` (only with usage notes on) | `pars, partis f. (Gen. Pl. partium` | Add the missing parenthesis. |
| `ambiguous_pipe` (only with compound pipes on) | `in \| sula, in \| sulae f.` | Write the pipe between two letters, or remove it. |
| `missing_principal_parts` | an empty field | Write the entry into the principal-parts field. |

Some correct entries are skipped too, such as `Iuppiter, Iovis m.`, `ōs, ōris n.`, `rēs pūblica`,
`pauper, pauperis`, `satur, satura, saturum`, `impūbēs, impūbis`, `nihil, nihilī n.`, `Tartaros, Tartara m.`
or a genitive with another ending, as in `cornū, cornū n.` and `Orpheus, Orpheos m.`. No setting releases
them. The only noun known by its word is `Iēsūs, Iēsū m.`: it is read, although its genitive ends like an
ablative. With [usage notes](principal-part-parsing.md#usage-notes) on, markers such as `+ Gen.` are
separated; without them, any remark other than `(Pl.)` and `(Gen. Pl. …)` skips the note.

**Endings cannot show everything.** Check these entries yourself, because they get cards with a wrong label:

| Entry | Read as | Why |
| --- | --- | --- |
| `māter, mātrī f.`, `flōs, flōrī m.`, `manus, manuī f.` | nominative and genitive singular | The dative ends like the genitive in `ager, agrī m.` or `dominus, dominī m.`. |
| `puer, pueris m.`, `lotos, lotis f.` | nominative and genitive singular | The dative or ablative plural ends like the genitive in `pater, patris m.`. `puerīs` with its macron is skipped. |
| `tribus, tribubus f.` | nominative and genitive singular | A form in `-bus` is skipped only if the first form does not end in `-bus`, because `tribus, tribūs f.` is correct. |
| `balneum, balneae f.` | nominative and genitive singular | The plural of another gender ends like the genitive in `īnsula, īnsulae f.`. |
| `satur, saturis` | all genders, genitive singular | The dative or ablative plural ends like the genitive in `memor, memoris`. |
| `mōrēs, mōris m.` | nominative and genitive singular | `nūbēs, nūbis f.` looks the same and is correct. |
| `Orpheus, Orphea m.` | nominative singular and plural | The Greek accusative ends like the plural in `locus, loca m.`. |
| `pauper, paupera, pauperum` | masculine, feminine, neuter | The last two forms are plurals, but `miser, misera, miserum` looks the same. |
| `ācris, ācre` | masculine/feminine, neuter | `ācris` is only feminine, but `fortis, forte` looks the same. |

## The cards

`nominal_completion` shows every role with one blank and asks for the form or the gender.
`nominal_recognition` shows one form and asks for its role. If two roles have the same form, as in
`nāvis, nāvis f.`, neither gets a recognition card (`identical_forms`), because one front would have two
answers. Gender has no recognition card.

| Entry | Completion | Recognition |
| --- | --- | --- |
| `īnsula, īnsulae f.` | 3 | 2 |
| `pars, partis f. (Gen. Pl. partium)` | 4 | 3 |
| `castra, castrōrum n. (Pl.)` | 3 | 2 |
| `ācer, ācris, ācre` | 3 | 3 |
| `fortis, forte` | 2 | 2 |

These cards need no review first. You can reject a role with `claims record`. It is then not asked, and
completion fronts show a marker in its place. If only one role is left, it loses its completion card too,
because the front would show nothing else: rejecting `forte` in `fortis, forte` leaves one card, the
recognition of `fortis`. The first form stays visible as the lemma on recognition fronts.

`Dictionary Form` marks a rejected role. With `setup --withheld-analysis neutral` or `hide`, it leaves the
role out instead: `ācer, ācris, ācre` without `ācris` reads `ācer, ācre`, which looks like an adjective of
two terminations. See [withheld analysis](deck-settings.md#withheld-analysis-on-answers).

If you already exported the note, the whole note leaves the CSV, and `--approve-fresh-nominal-import` does
not release it while the checkpoint is valid. The same happens if you correct a noun to an adjective or the
reverse, or if a newer version gives an exported form another role or skips the entry. The cards in Anki
then keep the old labels. The meaning settings and the terminology apply as for verbs.

**A decision never moves to another label.** If a newer version reads an entry differently, your decisions on
the changed roles stop counting, and so can the others on that note. A form that you rejected can then get
cards again. To repeat your decisions:

1. Run `preview`, not `generate`. Each decision that no longer counts is listed as `Stale or unmatched
   decision ignored`. If only the labels changed, the line names the form, its old role, the entry and its
   row or note ID.
2. Write the open claims to a sheet with `claims export-review`, decide on the rows of that note and read the
   sheet with `claims import-review`. See [reviewing a deck in a
   spreadsheet](reviewed-claim-cli.md#review-a-deck-in-a-spreadsheet).
3. Run `generate` and import the new CSV file into Anki.

`generate` records the returned cards as exported. If you then reject them, the whole note leaves the CSV. If
you ran it first and have not imported that CSV file, put back a copy of the nominal checkpoint from before
that run, then continue with step 2. The checkpoint is `deck.csv.latinitas-nominal-cards.json` next to the
source `deck.csv`.

The old decisions stay listed after you have decided again. To clear them, run `claims archive-stale` and
archive them with `--entry`.

## Export

```bash
latinitas-cards generate --input deck.csv --profile profile.json --output verbs.csv \
  --approve-fresh-nominal-import
```

Nouns and adjectives go to `verbs.nominal.csv`, or to the path in `--nominal-output`. They use the deck and
tags of the verbs but a note type of their own, `Latinitas Nominal Forms` by default. One run commits all
files that it may write together. `--recipe` limits only verb cards in a run, and
`--nominal-recipe` only nominal cards.

If you never exported verbs from this source, the run also needs `--approve-fresh-import` for a package or
`--approve-scope` for a CSV file. Without it, nothing is written. A CSV file without an ID column also
needs `--approve-allocation` for each new row, as for verbs.

The export evidence is kept in `<input>.latinitas-nominal-cards.json`. **If that file does not exist or
cannot be read, only the nominal CSV is held back** and the files of the verbs are written. That is always
so for the first nominal export: approve it with `--approve-fresh-nominal-import`. If you exported nominal
cards before, restore the file instead, because without it the run cannot see which cards would be lost.

**If the decision file `<input>.claims.json` is missing too, no rejection counts**, and the verb CSV can contain
cards that you rejected. If you had recorded decisions, do not import that file. The verb checkpoint then lists these
cards as exported, so bring back three files of your last good export: the decisions, the verb checkpoint and the
nominal checkpoint. The message shows the steps, but not if you approve the nominal export, because that can also
be your first one. If the decision file lies at the place of the nominal checkpoint, `generate` writes nothing and
says where the file belongs.

In a [source stream](source-streams.md) the evidence is `nominal-checkpoint.json` of that stream and survives a
renamed export. `--nominal-checkpoint PATH` names another file.

## The note type in Anki

Create the note type `Latinitas Nominal Forms` by hand before the first import, with the fields and
templates below and the [shared styling](reference-note-type.md#shared-styling-paste-once-into-the-note-types-styling).
Then follow the [import checklist](reference-note-type.md#first-and-repeat-import-checklist). To hide the
meaning behind a control, see [switching to other card backs](reference-note-type.md#switching-to-other-card-backs);
here all 19 backs change. `latinitas-cards reference-setup --layout nominal` prints the whole setup with the styling.
Import and scheduling of this note type were tried in Anki only with synthetic cards, and so were
[the keys of the control](reference-note-type.md#switching-to-other-card-backs).

<!-- latinitas-nominal-setup begin -->
Setup of layout `nominal-v1`, template registry `v1` (digest `nominal-registry-sha256:e061721d582bf6521c2fd42ad50e12feaddc3f799ea5dce8b9c83cb763841991`).
This block is generated; a test fails if this copy drifts. Do not edit it by hand.

### Fields (71, exact order)

```text
LatinitasID
Lemma
Dictionary Form
Word Class
Meaning
Source ID
Source Scope
Source Kind
Source Location
Source Path
Note Schema
Generator
Profile
NominalCompletionNomSgEnabled
NominalCompletionNomSgPrompt
NominalCompletionNomSgAnswer
NominalCompletionGenSgEnabled
NominalCompletionGenSgPrompt
NominalCompletionGenSgAnswer
NominalCompletionGenderEnabled
NominalCompletionGenderPrompt
NominalCompletionGenderAnswer
NominalCompletionNomPlEnabled
NominalCompletionNomPlPrompt
NominalCompletionNomPlAnswer
NominalCompletionGenPlEnabled
NominalCompletionGenPlPrompt
NominalCompletionGenPlAnswer
NominalCompletionMascEnabled
NominalCompletionMascPrompt
NominalCompletionMascAnswer
NominalCompletionFemEnabled
NominalCompletionFemPrompt
NominalCompletionFemAnswer
NominalCompletionNeutEnabled
NominalCompletionNeutPrompt
NominalCompletionNeutAnswer
NominalCompletionMascFemEnabled
NominalCompletionMascFemPrompt
NominalCompletionMascFemAnswer
NominalCompletionAllGendersEnabled
NominalCompletionAllGendersPrompt
NominalCompletionAllGendersAnswer
NominalRecognitionNomSgEnabled
NominalRecognitionNomSgPrompt
NominalRecognitionNomSgAnswer
NominalRecognitionGenSgEnabled
NominalRecognitionGenSgPrompt
NominalRecognitionGenSgAnswer
NominalRecognitionNomPlEnabled
NominalRecognitionNomPlPrompt
NominalRecognitionNomPlAnswer
NominalRecognitionGenPlEnabled
NominalRecognitionGenPlPrompt
NominalRecognitionGenPlAnswer
NominalRecognitionMascEnabled
NominalRecognitionMascPrompt
NominalRecognitionMascAnswer
NominalRecognitionFemEnabled
NominalRecognitionFemPrompt
NominalRecognitionFemAnswer
NominalRecognitionNeutEnabled
NominalRecognitionNeutPrompt
NominalRecognitionNeutAnswer
NominalRecognitionMascFemEnabled
NominalRecognitionMascFemPrompt
NominalRecognitionMascFemAnswer
NominalRecognitionAllGendersEnabled
NominalRecognitionAllGendersPrompt
NominalRecognitionAllGendersAnswer
Personal Notes
```

### Card templates (19, exact order)

#### `Nominal Completion NomSg` &#8212; ordinal 0 &#8212; `nominal_completion:nominative_singular`

Front:

```html
{{#NominalCompletionNomSgEnabled}}{{NominalCompletionNomSgPrompt}}{{/NominalCompletionNomSgEnabled}}
```

Back:

```html
{{#NominalCompletionNomSgEnabled}}
<div class="latinitas-answer">{{NominalCompletionNomSgAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalCompletionNomSgEnabled}}
```

#### `Nominal Completion GenSg` &#8212; ordinal 1 &#8212; `nominal_completion:genitive_singular`

Front:

```html
{{#NominalCompletionGenSgEnabled}}{{NominalCompletionGenSgPrompt}}{{/NominalCompletionGenSgEnabled}}
```

Back:

```html
{{#NominalCompletionGenSgEnabled}}
<div class="latinitas-answer">{{NominalCompletionGenSgAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalCompletionGenSgEnabled}}
```

#### `Nominal Completion Gender` &#8212; ordinal 2 &#8212; `nominal_completion:gender`

Front:

```html
{{#NominalCompletionGenderEnabled}}{{NominalCompletionGenderPrompt}}{{/NominalCompletionGenderEnabled}}
```

Back:

```html
{{#NominalCompletionGenderEnabled}}
<div class="latinitas-answer">{{NominalCompletionGenderAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalCompletionGenderEnabled}}
```

#### `Nominal Completion NomPl` &#8212; ordinal 3 &#8212; `nominal_completion:nominative_plural`

Front:

```html
{{#NominalCompletionNomPlEnabled}}{{NominalCompletionNomPlPrompt}}{{/NominalCompletionNomPlEnabled}}
```

Back:

```html
{{#NominalCompletionNomPlEnabled}}
<div class="latinitas-answer">{{NominalCompletionNomPlAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalCompletionNomPlEnabled}}
```

#### `Nominal Completion GenPl` &#8212; ordinal 4 &#8212; `nominal_completion:genitive_plural`

Front:

```html
{{#NominalCompletionGenPlEnabled}}{{NominalCompletionGenPlPrompt}}{{/NominalCompletionGenPlEnabled}}
```

Back:

```html
{{#NominalCompletionGenPlEnabled}}
<div class="latinitas-answer">{{NominalCompletionGenPlAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalCompletionGenPlEnabled}}
```

#### `Nominal Completion Masc` &#8212; ordinal 5 &#8212; `nominal_completion:masculine`

Front:

```html
{{#NominalCompletionMascEnabled}}{{NominalCompletionMascPrompt}}{{/NominalCompletionMascEnabled}}
```

Back:

```html
{{#NominalCompletionMascEnabled}}
<div class="latinitas-answer">{{NominalCompletionMascAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalCompletionMascEnabled}}
```

#### `Nominal Completion Fem` &#8212; ordinal 6 &#8212; `nominal_completion:feminine`

Front:

```html
{{#NominalCompletionFemEnabled}}{{NominalCompletionFemPrompt}}{{/NominalCompletionFemEnabled}}
```

Back:

```html
{{#NominalCompletionFemEnabled}}
<div class="latinitas-answer">{{NominalCompletionFemAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalCompletionFemEnabled}}
```

#### `Nominal Completion Neut` &#8212; ordinal 7 &#8212; `nominal_completion:neuter`

Front:

```html
{{#NominalCompletionNeutEnabled}}{{NominalCompletionNeutPrompt}}{{/NominalCompletionNeutEnabled}}
```

Back:

```html
{{#NominalCompletionNeutEnabled}}
<div class="latinitas-answer">{{NominalCompletionNeutAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalCompletionNeutEnabled}}
```

#### `Nominal Completion MascFem` &#8212; ordinal 8 &#8212; `nominal_completion:masculine_feminine`

Front:

```html
{{#NominalCompletionMascFemEnabled}}{{NominalCompletionMascFemPrompt}}{{/NominalCompletionMascFemEnabled}}
```

Back:

```html
{{#NominalCompletionMascFemEnabled}}
<div class="latinitas-answer">{{NominalCompletionMascFemAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalCompletionMascFemEnabled}}
```

#### `Nominal Completion AllGenders` &#8212; ordinal 9 &#8212; `nominal_completion:all_genders`

Front:

```html
{{#NominalCompletionAllGendersEnabled}}{{NominalCompletionAllGendersPrompt}}{{/NominalCompletionAllGendersEnabled}}
```

Back:

```html
{{#NominalCompletionAllGendersEnabled}}
<div class="latinitas-answer">{{NominalCompletionAllGendersAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalCompletionAllGendersEnabled}}
```

#### `Nominal Recognition NomSg` &#8212; ordinal 10 &#8212; `nominal_recognition:nominative_singular`

Front:

```html
{{#NominalRecognitionNomSgEnabled}}{{NominalRecognitionNomSgPrompt}}{{/NominalRecognitionNomSgEnabled}}
```

Back:

```html
{{#NominalRecognitionNomSgEnabled}}
<div class="latinitas-answer">{{NominalRecognitionNomSgAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalRecognitionNomSgEnabled}}
```

#### `Nominal Recognition GenSg` &#8212; ordinal 11 &#8212; `nominal_recognition:genitive_singular`

Front:

```html
{{#NominalRecognitionGenSgEnabled}}{{NominalRecognitionGenSgPrompt}}{{/NominalRecognitionGenSgEnabled}}
```

Back:

```html
{{#NominalRecognitionGenSgEnabled}}
<div class="latinitas-answer">{{NominalRecognitionGenSgAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalRecognitionGenSgEnabled}}
```

#### `Nominal Recognition NomPl` &#8212; ordinal 12 &#8212; `nominal_recognition:nominative_plural`

Front:

```html
{{#NominalRecognitionNomPlEnabled}}{{NominalRecognitionNomPlPrompt}}{{/NominalRecognitionNomPlEnabled}}
```

Back:

```html
{{#NominalRecognitionNomPlEnabled}}
<div class="latinitas-answer">{{NominalRecognitionNomPlAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalRecognitionNomPlEnabled}}
```

#### `Nominal Recognition GenPl` &#8212; ordinal 13 &#8212; `nominal_recognition:genitive_plural`

Front:

```html
{{#NominalRecognitionGenPlEnabled}}{{NominalRecognitionGenPlPrompt}}{{/NominalRecognitionGenPlEnabled}}
```

Back:

```html
{{#NominalRecognitionGenPlEnabled}}
<div class="latinitas-answer">{{NominalRecognitionGenPlAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalRecognitionGenPlEnabled}}
```

#### `Nominal Recognition Masc` &#8212; ordinal 14 &#8212; `nominal_recognition:masculine`

Front:

```html
{{#NominalRecognitionMascEnabled}}{{NominalRecognitionMascPrompt}}{{/NominalRecognitionMascEnabled}}
```

Back:

```html
{{#NominalRecognitionMascEnabled}}
<div class="latinitas-answer">{{NominalRecognitionMascAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalRecognitionMascEnabled}}
```

#### `Nominal Recognition Fem` &#8212; ordinal 15 &#8212; `nominal_recognition:feminine`

Front:

```html
{{#NominalRecognitionFemEnabled}}{{NominalRecognitionFemPrompt}}{{/NominalRecognitionFemEnabled}}
```

Back:

```html
{{#NominalRecognitionFemEnabled}}
<div class="latinitas-answer">{{NominalRecognitionFemAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalRecognitionFemEnabled}}
```

#### `Nominal Recognition Neut` &#8212; ordinal 16 &#8212; `nominal_recognition:neuter`

Front:

```html
{{#NominalRecognitionNeutEnabled}}{{NominalRecognitionNeutPrompt}}{{/NominalRecognitionNeutEnabled}}
```

Back:

```html
{{#NominalRecognitionNeutEnabled}}
<div class="latinitas-answer">{{NominalRecognitionNeutAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalRecognitionNeutEnabled}}
```

#### `Nominal Recognition MascFem` &#8212; ordinal 17 &#8212; `nominal_recognition:masculine_feminine`

Front:

```html
{{#NominalRecognitionMascFemEnabled}}{{NominalRecognitionMascFemPrompt}}{{/NominalRecognitionMascFemEnabled}}
```

Back:

```html
{{#NominalRecognitionMascFemEnabled}}
<div class="latinitas-answer">{{NominalRecognitionMascFemAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalRecognitionMascFemEnabled}}
```

#### `Nominal Recognition AllGenders` &#8212; ordinal 18 &#8212; `nominal_recognition:all_genders`

Front:

```html
{{#NominalRecognitionAllGendersEnabled}}{{NominalRecognitionAllGendersPrompt}}{{/NominalRecognitionAllGendersEnabled}}
```

Back:

```html
{{#NominalRecognitionAllGendersEnabled}}
<div class="latinitas-answer">{{NominalRecognitionAllGendersAnswer}}</div>
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}
{{/NominalRecognitionAllGendersEnabled}}
```

### Backs that hide the meaning

The backs above are the set `inline-1`. For another set, replace these lines in all
19 backs and change nothing else:

```html
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>
```

`disclosure-de-1`, German label:

```html
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}</div>
{{#Meaning}}<details class="latinitas-context" lang="de"><summary contenteditable="true" spellcheck="false" onbeforeinput="return false" onpaste="return false" ondrop="return false" onfocus="this.label ??= this.textContent" oninput="this.textContent = this.label" onkeydown="if (event.target !== this || event.key === 'Tab') return; if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); event.stopPropagation(); if (!event.repeat) this.parentElement.open = !this.parentElement.open;} else {this.blur(); this.focus({preventScroll: true}); this.blur();}">Bedeutung</summary><div>{{Meaning}}</div></details>{{/Meaning}}
```

`disclosure-en-1`, English label:

```html
<div class="latinitas-context">{{Lemma}} &#183; {{Dictionary Form}}</div>
{{#Meaning}}<details class="latinitas-context" lang="en"><summary contenteditable="true" spellcheck="false" onbeforeinput="return false" onpaste="return false" ondrop="return false" onfocus="this.label ??= this.textContent" oninput="this.textContent = this.label" onkeydown="if (event.target !== this || event.key === 'Tab') return; if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); event.stopPropagation(); if (!event.repeat) this.parentElement.open = !this.parentElement.open;} else {this.blur(); this.focus({preventScroll: true}); this.blur();}">Meaning</summary><div>{{Meaning}}</div></details>{{/Meaning}}
```
<!-- latinitas-nominal-setup end -->
