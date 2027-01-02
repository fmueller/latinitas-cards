# Deck settings

`setup` saves your answers about a deck in a profile, a JSON file that `preview` and `generate` read. This page
describes the settings. `latinitas-cards setup --help` lists every option.

| You want to | Section |
| --- | --- |
| Create a profile or change one | [Create or change a profile](#create-or-change-a-profile) |
| Get cards from entries with usage text, `\|` or deponents | [Read more entries](#read-more-entries) |
| Use a deck that also has nouns, adjectives or other words | [Mixed decks](#mixed-decks) |
| Find out why a note makes no cards | [See what became of every note](#see-what-became-of-every-note) |
| Change colors, meanings, terms or hints on cards | [Explanations and themes](#explanations-and-themes) |
| Know whether your decisions stay valid | [Which decisions stay valid](#which-decisions-stay-valid) |

## Create or change a profile

```bash
# Create a profile. Setup proposes settings, shows examples and asks.
latinitas-cards setup --input source.csv --profile profile.json

# Change one setting later. Everything else stays as saved.
latinitas-cards setup --input source.csv --profile profile.json --reconfigure --meaning-front hide
```

Enter keeps a suggested value, and `-` at the meaning field saves none. Answer `y` at the last question to save. To
run without questions, add `--non-interactive --confirm`.

`--reconfigure` keeps every saved value that still fits the source. Where a new proposal differs, setup shows both
and keeps the saved value unless you change it with an option or an answer. It proposes a field or note type again if
the saved one no longer exists. **Without `--reconfigure`, options for an existing profile apply to that run only.**

Setup suggests fields from their names and sample values. If it cannot tell which field holds the entries, name them
with `--lexical-entry-field` and `--principal-parts-field`. If the order of the principal parts is wrong, repeat
`--role` in the right order:

```bash
latinitas-cards setup --input source.csv --profile profile.json \
  --role present_infinitive --role present_1s --role perfect_1s --role perfect_passive_participle
```

## Read more entries

These settings are off until you turn them on. Look at some of your entries first.

| Option | What it reads |
| --- | --- |
| `--usage-notes` | Separates markers such as `+ Dat.` and explanations such as `placet + Dat. = es gefällt jemandem` from the forms, and reads a lone `-` as an absent form. A note with text that no rule recognizes, such as `(selten)`, is skipped |
| `--compound-pipes` | `\|` inside a word, as in `ab\|sūmere`, as a compound marker. Not together with `--pipe-alternatives` |
| `--deponent-layouts` | Three-part entries such as `loquī, loquor, locūtus sum`. They make cards after you accept their `verb_class` claim |
| `--pipe-alternatives` | `\|` between alternative forms of one role |
| `--trailing-poet-hint` | A trailing `poet.` after the perfect form as a hint |

The program never guesses one answer from several alternatives. Forms that it cannot resolve are left off the cards
and listed in the preview.

For the first three options, setup lists the notes that would lose their cards and the rejections that would stop
counting, before it saves. Interactive setup asks about a setting only if the source contains such text. The
[parser guide](principal-part-parsing.md) has the exact rules.

## Mixed decks

**Verbs are checked.** A note makes verb cards only if its infinitive, present and perfect have plausible verb
endings. Others are skipped as `not_a_verb_entry`, and so are `velle`, `nōlle`, `mālle` and `posse`.

**To use only notes with a certain tag,** add `--include-source-tag Verb`. The tag must match exactly. CSV sources
have no source tags, so none of their notes match. `--no-include-source-tag` removes the filter.

**To make cards for nouns and adjectives too,** name the tags of each word class, or the field that holds it:

```bash
latinitas-cards setup --input deck.apkg --profile profile.json --reconfigure \
  --noun-tag Substantiv --adjective-tag Adjektiv --verb-tag Verb
latinitas-cards generate --input deck.apkg --profile profile.json --output verbs.csv \
  --approve-fresh-nominal-import
```

`generate` writes the new cards to `verbs.nominal.csv`, for a note type of their own. If you never exported verbs from
this deck, also add `--approve-fresh-import` for a package or `--approve-scope` for a CSV file. Notes without a word
class are then skipped, also verbs, and entries must spell out every form. See
[noun and adjective cards](nominal-cards.md).

## See what became of every note

The normal preview is short. These reports have one row for every source note, with the outcome, the reasons and the
refused or separated text:

```bash
latinitas-cards preview --input source.csv --profile profile.json --report-table
latinitas-cards preview --input source.csv --profile profile.json --report-csv skips.csv
latinitas-cards preview --input source.csv --profile profile.json --json
```

The [parser guide](principal-part-parsing.md) explains the columns.

## Explanations and themes

| Setting | How to change it |
| --- | --- |
| Meaning on fronts | `--meaning-front show` or `hide` |
| Meaning on backs | `--meaning-back inline` or `disclosure` |
| Hints about analysis that waits for review | `--withheld-analysis placeholders`, `neutral` or `hide` |
| Grammatical terms | `--terminology latin` or `user` |
| Language of the card text | `--language-tag de` or `en` |
| Colors and the comparison of forms | Edit `morphology` in the profile |

For colors, edit this section of the saved profile by hand:

```json
"morphology": {
  "version": 1, "theme": "muted", "appearance": "light", "comparison": "static",
  "terminology": {"version": 1, "language": "latin"}
}
```

`theme` is `muted` or `monochrome`. `appearance` is `light`, `dark` or `auto`, which follows the mode of the device.
`comparison` is `static`, or `disclosure` to open it with a click. Keep both `version` entries. The colors need the
reference CSS, which you paste into your note type once; see
[reference note type](reference-note-type.md#morphology-presentation-contract).

Changing the look keeps note IDs, card keys and the export checkpoint. It can change the text of cards that are
already in Anki. Your next import updates them; a [managed update](managed-capture-and-adoption.md) asks you to
approve the changed text again.

> [!IMPORTANT]
> `pipeline` cards are stricter. If a pipeline run uses this deck profile, changing these settings cancels earlier human
> and automatic acceptances. Use a separate profile for the other look if you want to keep them.

### Source meaning on fronts and backs

Fronts and backs show the source meaning by default. `--meaning-front hide` leaves it out of completion and
recognition fronts; answers still show it. `--meaning-back disclosure` asks for backs that hide it behind a control,
which opens with a click, Enter or Space. In Anki Desktop, `1` to `4` still grade the card while the control has the
focus.

**A CSV import cannot change card backs.** For `disclosure`,
[replace the ten backs in Anki by hand](reference-note-type.md#switching-to-other-card-backs).

`preview` and `generate` accept both options for a single run.

### Withheld analysis on answers

Answers show translations, stem splits and explanations only after you accept them. By default, a text says where
something is withheld. `--withheld-analysis` shortens this:

| Mode | Answers | `Principal Parts` or `Dictionary Form` field |
| --- | --- | --- |
| `placeholders` (default) | All these texts | A blocked form has a marker |
| `neutral` | One line in place of these texts | Blocked forms are left out |
| `hide` | None of these texts | Blocked forms are left out |

A form is blocked if it is unresolved, rejected or still needs its review, such as a perfect passive participle. It has
no card in any mode. Completion fronts keep their review marker, and the lemma stays visible even if it is a blocked
form. **No mode accepts a claim or adds a card.** This setting has no option for a single run.

### Grammatical terminology

Answers use Latin terms by default. `--terminology user` shows them in the language of the profile, German or English,
for example `Kasus: Nominativ`. `preview`, `generate` and `form-parsing` accept the option for a single run, and say
with `source: profile` or `source: override` where the setting came from. Terms outside the built-in vocabulary are
shown as written. Explanations and translations that you reviewed are never translated.

In a form-parsing input or a corpus profile, edit the `terminology` entry by hand. A very old profile without this
entry is refused. This command writes an upgraded copy and leaves the old file alone:

```bash
latinitas-cards terminology upgrade old-profile.json new-profile.json
```

**If a `pipeline` run uses the profile,** a changed value makes `pipeline preview`, `export` and `resume` stop with
`changed profile/input`. Refusals and objections cover only the exact text that was reviewed. To go back, restore the
deck profile and the pipeline files exactly, before you export, resume or run a stage with the changed profile.

**A copied profile does not know the [source streams](source-streams.md) of the original,** nor the rejections stored
only there. If you export a deck of such a stream with the copy, the next `generate` with the original stops with
`checkpoint_conflict`. Run the `streams confirm` command from the message with `--ignore-adjacent-state checkpoint`.
If you also exported noun or adjective cards, add `--ignore-adjacent-state nominal-checkpoint`.

### Card language

The card text is English if `language_tag` is `en` or a variant such as `en-GB`. With any other tag it is German.
Latin prompts such as `Formam resolve.` and text that you reviewed are never translated. Grammatical terms on answers
follow the [terminology](#grammatical-terminology).

Write form translations and phrase references in the card language. Form translations need a profile tag for German or
English. A phrase reference declares `"language": "de"` (the default) or `"en"`, and it is withheld if that is not the
card language. The program trusts the declared language and does not check the text.

**Changing the language makes every reviewed claim of the profile stale,** not only translations. Review each claim
again with values in the new language, and repeat your rejections, because a stale one does not count. The old
decisions stay in the file and count again if you return to the old language, unless you
[archive them](reviewed-claim-cli.md#stale-and-duplicate-entries). If the notes are already in Anki, a managed update
needs your approval of the changed text.

## Which decisions stay valid

| You change | Decisions on principal parts |
| --- | --- |
| The look (`morphology`, meanings, withheld analysis), recipes | Stay valid |
| Source-tag filter, `--pipe-alternatives`, `--trailing-poet-hint` or another setting for reading entries | Stay valid while the claimed form stays the same |
| Generated note type, deck or tags | New decisions stay valid. Those from v0.5.0 may not, see below |
| `language_tag` | Become stale |

If `--usage-notes`, `--compound-pipes` or `--deponent-layouts` changes the form, an earlier rejection usually still
withholds it until you decide on the new form. One case differs: a rejection that you recorded with usage notes,
compound pipes or `--pipe-alternatives` already on can stop counting when you change one of these three. Setup warns first. See
[earlier decisions](principal-part-parsing.md#earlier-decisions).

Decisions on notes that the tag filter leaves out are reported as stale until those notes are included again.

**Decisions from v0.5.0** survive another note type, deck or tags only if these and the recipes, filter,
`pipe_alternatives` and `trailing_poet_hint` had their defaults when you made the decision. They become stale if the
filter they were made with is replaced or removed.

**Decisions on phrases and form parsing** depend on the whole profile. Only `morphology`, `presentation`,
`usage_notes`, `compound_pipes` and `deponent_layouts` can change without effect.
