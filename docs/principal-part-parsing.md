# Principal-part parser support matrix

The principal-part parser consumes a `CanonicalSourceRecord` and its confirmed
`DeckProfile`. It does not infer a profile from source text, choose a recipe, or
render card content. The profile's role order and separator values are the
semantic contract for that source.

## Supported matrix

| Area | Supported contract | Not inferred |
| --- | --- | --- |
| Semantic roles | Any confirmed profile with at least two distinct, non-empty role names. The generic default is `present_1s`, `present_infinitive`, `perfect_1s`, and `supine`; the approved sanitized-fixture profile explicitly uses `perfect_passive_participle` (PPP) in slot four. | A position is never renamed from its text, and role names are never guessed from a lemma or ending. |
| Complete layout | Exactly one segment for every configured role. | Extra segments are not silently discarded. |
| Deponent/exceptional layout | A profile may explicitly confirm a shorter layout, such as `present_1s`, `present_infinitive`, `perfect_1s` for `sequor — sequi — secutus sum`. The parser treats the third value as the confirmed third role; it does not detect “deponent” itself. | A four-role profile receiving three unmarked values is not treated as a deponent entry. It is ambiguous because the missing role is not identified. |
| Three-part deponents | With `deponent_layouts`, a three-part entry in a four-role profile is read as infinitive, present and perfect if it fits a pattern completely. See below. | The class is only proposed. No fourth role or active form is created. |
| Reusable separator | A single configured literal separator is reused between every role, for example `(" — ",)` or `(", ")`. | Commas, semicolons, slashes, dashes, and newlines are not accepted as alternatives unless confirmed in the profile. |
| Position-specific separators | Exactly `role_count - 1` configured literal separators, in order, for example `(", ", "; ", " / ")`. | The parser does not reorder or substitute separators. |
| Separators and markup | Markup and character references that no separator touches, for example `amāre; <b>amō</b>; …` or `<b>amāre; amō</b>; …`. | If a separator matches partly inside a tag or a character reference and this changes the visible text, the note is refused in every profile. See [cut markup](#cut-markup). |
| Parenthetical notes | Without [`usage_notes`](#usage-notes): balanced parenthetical notes, including nested notes, are excluded from delimiter counting and form candidates. Raw segments retain them for review. Unbalanced notes are withheld. | Separators and alternatives inside notes never supply a form. |
| Explicit omission | A blank delimited slot is preserved as an omitted role, for example `sum — esse — fui — `. Non-leading omissions return success with `display=None` and `comparison=None`. | The first two roles are required; an explicitly blank leading role returns `incomplete`. |
| Normalized display | Semantic display text is normalized exactly once in the parser from the raw source value: source markup is flattened structurally, comments and active elements are dropped, entities are decoded exactly once, and whitespace is collapsed per the safe-HTML text contract. A value with no readable text (markup-only such as `<b></b>`, comment-only, or encoded-whitespace-only such as `&nbsp;`) is an omitted role exactly like an explicit blank slot. | Normalization never selects between alternatives, renames a role, or infers a missing form; rendering escapes this text again but never decodes entities a second time. |
| Raw provenance | The raw unnormalized source segment is preserved separately on every `PrincipalPartValue.raw`, and the raw lexical entry on `ParsedPrincipalParts.raw_lexical_entry`, for provenance and review only. | Raw provenance never feeds display, comparison, eligibility, or identity. |

Display values are semantic text normalized once at delimiter-boundary segment
level: internal whitespace runs collapse to single spaces, capitalization,
Unicode, macrons, and other display content are preserved, and multiline source
markup keeps its line boundaries. The comparison value is derived from the
normalized display: it uses case-folding, Unicode decomposition with combining
marks removed, and whitespace collapsing. Comparison normalization is never used
to rewrite display content.

`ParsedPrincipalParts.semantic_roles` and `identity_roles` retain the confirmed
role names and order. Downstream identity code may use those semantic role keys;
it must not substitute comparison text or positional guesses.

The generic `supine` default is retained for legacy/profile compatibility. It is not
interchangeable with the approved sanitized-fixture role
`perfect_passive_participle` (Partizip Perfekt Passiv, PPP). Role order is changed only
explicitly during profile confirmation; unsafe source or exercise assignments remain
structured skip/review outcomes. Structural parser counts do not claim universal
morphological coverage or prove eligible-verb coverage.

Generation applies a separate eligibility gate: the lemma must have a plausible
present or infinitive ending, and supplied `present_infinitive`, `present_1s`, and
`perfect_1s` forms must match their role's endings. Comparisons ignore macrons and
case. Infinitives allow `-re`, `-rī`, `-ī`, and `esse`; present forms allow `-ō`,
`-or`, and `sum`; perfect forms allow `-ī` and `sum` (including deponent phrases).
Failures withhold the whole entry as `not_a_verb_entry`. `velle`, `nōlle`, `mālle` and
`posse` have other endings, so these verbs are skipped with this code too. These are plausibility
checks, not dictionary verification. An optional `include_source_tag` profile value
also requires an exact source-tag match and is shown for confirmation during setup.

## Cut markup

Hidden markup counts as spaces when the parser looks for separators. A separator with a space,
such as `; `, can therefore match a `;` and the `<` of the next tag. v0.5.0 cut the tag open:
`amāre;<b>amō</b>; amāvī; amātum` gave the form `b>amō`. A separator `;` can also match the end
of a character reference such as `&#333;`.

A note is now refused with `separator_mismatch` if such a cut changes its visible text. The parts
and separators, put together again, must spell the text that the field shows. Spaces do not count.
A refused note makes no cards until you correct it. Replace a reference that is cut with its
character, or `&nbsp;` with a space. Write the whole separator, including its spaces, outside tags
and character references:

| Separator | Refused | Correct |
|---|---|---|
| `; ` | `amāre;<b>amō</b>; …` | `amāre; <b>amō</b>; …` |
| ` — ` | `… — amō —<br>amāvī — …` | `… — amō — <br>amāvī — …` |
| `; ` | `…; amāvī&nbsp; amātum` | `…; amāvī; amātum` |
| `;` | `amāre;am&#333;amāvī;…` | `amāre;amō;amāvī;…` |

In the last two rows, the `;` that ends the reference is no separator in the visible text.

A cut that leaves the visible text intact is harmless. These notes are read as in v0.5.0, and
decisions on them still count: `<b>amāre </b>— amō — …` and `… — amāvī<br>— amātum` with ` — `, or
`amāre / amō<div>/ amāvī / …</div>` with ` / `.

Profiles with [usage notes](#usage-notes) never cut markup open and refuse
`amāre;<b>amō</b>; …` for its number of parts.

If you exported cards of a refused note, the checkpoint keeps their record and the whole note stops
exporting. While the note is refused, recorded rejections are kept and do not block other
decisions. An acceptance becomes stale, which blocks no other decision either.

**After you correct a refused note, make every decision on that note again.** The earlier ones,
including rejections, are then stale and no longer count, so a form you rejected can get its
cards back. The stale entries can stay in the file;
[`claims archive-stale`](reviewed-claim-cli.md#stale-and-duplicate-entries) lists and archives them.

## Usage notes, compound pipes and deponents

`usage_notes`, `compound_pipes` and `deponent_layouts` are off by default. Without them,
entries are read as in v0.5.0, except that [cut markup](#cut-markup) is refused if it changes the
visible text, and that an entry the parser cannot read no longer stops the whole deck. `setup`
turns each one on or off with an option, for example `--usage-notes` or `--no-usage-notes`. Source
fields are never changed.

### Usage notes

`--usage-notes` saves the closed rule set `usage-notes/1`. It applies to the lexical and the
principal-parts field and separates:

- a marker at the end of a form, on its own line or in parentheses: `+ Dat.`, `+ Abl.`,
  `+ Akk.`, `+ Gen.`, `+ AcI`, `+ Konj.`, `+ Inf.`, `mit Dat.`, `mit Abl.`, `mit Akk.` or
  `mit Gen.`;
- an explanation with `=`, such as `timeō, nē + Konj. = ich fürchte, dass`, on a later line or
  after the last form. On the same line this works only if the last form is one word or `-`.
  Put it on its own line after a deponent, whose perfect has two words;
- in the lexical field, two words such as `(est - sunt)`.

Separated text is kept with its raw source text and the rule name in the source evidence. It
appears on neither side of a card. Other parentheses are kept or refused:

| Parenthesis | Result |
| --- | --- |
| `Perf.`, `Präs.`, `Sg.`, `Pl.`, `m.`, `f.`, `n.`, `c.` | Kept as a grammatical note |
| One word with a macron, as in `iī (īvī)`, or with a confirmed compound pipe, as in `coeptum (in\|ceptum)` | Kept as an alternative |
| Anything else, such as `(selten)` or `(tetuli)` | The note is skipped with `ambiguous_annotation`, and the message names the text |

Kept parentheses appear only on the back, because on a front they could give the answer away.
A part that is only `-` is an absent form. A part that lists `-` beside a form, such as
`- / fuī` or `futūrum / -`, is refused with `ambiguous_annotation`, because it is unclear whether
the form exists. The note makes no cards until you correct its text. Without usage notes, such a
part is read as before.

### Compound pipes

With `--compound-pipes`, `|` between two letters stays visible but is ignored when entries are
compared, so `ab|sūmere` equals `absūmere`. A pipe anywhere else is refused as
`ambiguous_pipe`. A profile cannot also use `pipe_alternatives` or a separator that contains
`|` (`pipe_policy_conflict`).

### Deponents

`--deponent-layouts` needs four roles whose first three are infinitive, present and perfect in
any order. A three-part entry then proposes a class:

| Class | Infinitive | Present | Perfect | Example |
| --- | --- | --- | --- | --- |
| `deponent` | `-ī` | `-or` | two words of letters, the second `sum` | `loquī, loquor, locūtus sum` |
| `semi_deponent` | `-re` | `-ō` | two words of letters, the second `sum` | `audēre, audeō, ausus sum` |

All three roles are withheld until you accept the claim with the feature `verb_class`; see
[reviewed claims](reviewed-claim-cli.md#verb-classes). Cards then name the class, for example
`Infinitiv (Deponens)`. Every other three-part entry is still skipped, usually as `unmarked_omission`. Pipeline cards
cannot use a named principal-part role of an entry with a proposed class.

### What setup shows before saving

Setup lists every note that makes cards without these three settings but none with them, with
the code and the refused text. If recorded rejections would stop counting, it warns and names
them. The same data is under `parsing_check` in the JSON output.

If you create a new profile for a source that already has a decision file, setup lists every
rejection in that file that does not count with the new profile, whatever its settings. It
shows the reason, because the file does not record the rejected form.

Both warnings name each entry by its digest. `claims archive-stale` lists a stale entry under
the same digest. It leaves out an entry that only the tag filter, a word class or nominal cards
being off hides, except that it can list a v0.5.0 decision made with another tag filter. Such a
decision counts again with that filter, so do not archive a rejection you may still need.

### Earlier decisions

A principal-part decision stays valid if the setting does not change its form. If the form
changes:

- an earlier rejection keeps withholding the role until you decide on the new form. Reports
  call this state `rejected_before_separation`;
- an earlier acceptance becomes stale, because the form it accepted is gone. If the note had
  exported cards that need this decision, the whole note waits for the new one. The stale entry
  does not block it.

On a note that the setting skips, a rejection is kept and counts again if the note makes
cards later, but an acceptance becomes stale. Human and automatic decisions on pipeline
cards of this profile become invalid, because those cards depend on the whole profile.

A rejection recorded while `usage_notes`, `compound_pipes` or `pipe_alternatives` is on can
be lost when you change one of these three again, also when you turn another one on. So can
the rejected class of a deponent with `|` when you turn on `pipe_alternatives`. Setup warns
first, and restoring the settings restores the rejection. A changed source text, separator,
role order, field, language or identity setting makes decisions stale, as before.

### The lone dash

In every profile, `-` is never a prompt, an answer or an acceptable claim. Without usage notes
the text stays as it is. An earlier acceptance of `-` is ignored and reported. If its cards were
exported, the note stops exporting, with or without `--approve-fresh-import`.

## The `poet.` line

With `trailing_poet_hint` and without usage notes, a line break inside parentheses is no boundary
for a `poet.` line. An entry such as `dedī (selten<br>Perf.)<div>poet.</div>` is skipped with
`unconfirmed_source_evidence`. It used to stop `setup`, `preview`, `generate` and `claims list`
for the whole deck. With usage notes, `(selten<br>Perf.)` is refused as `ambiguous_annotation`.

## The skip report

`preview --profile FILE` with `--json`, `--report-table` or `--report-csv PATH` gives one row per
source note instead of the short preview. The three formats have the same rows and totals and
never cut anything off. `--report-csv` can be combined with either of the others. It replaces an
existing file, but never the source, the profile or their state files, also if `--input` is a
symlink. In the table, text from a source field whose name looks sensitive, such as `Token`, is
redacted.

| Column | Content |
| --- | --- |
| `source_note`, `location` | The note's identity and its place in the source. Without an identity, both are the location. |
| `lemma` | The dictionary form without usage notes, or the raw text if the note could not be read |
| `outcome` | `productive`: at least one card. `fully_skipped`: in scope, but no card. `out_of_scope`: another note type, or without the confirmed source tag |
| `primary_code`, `related` | The first reason why a fully skipped note has no card, and all other codes, with the affected roles |
| `fragments` | Separated text with its rule, or the refused text with an empty rule |
| `word_class` | The class and why it is assumed. The source tag is your filter, not proof of grammar. With [noun and adjective cards](nominal-cards.md) on, it is the evidence that you configured. |
| `cards` | Eligible cards. The checkpoint can still withhold the note from an export. |
| `comparison` | `recovered`, `residual`, `newly_skipped` or `unchanged_productive` |

`comparison` runs the current program a second time without usage notes, compound pipes and
deponent layouts, with the same decisions. It says nothing about an earlier release, so the
report gives `not_evaluable` for v0.4.0. Rows that wait for scope confirmation or for an identity
decision are counted as `not_compared`.

A note that is refused as a whole, for example for an invalid tag, lists every reason to refuse
it, but no codes about single roles. A row that waits for scope confirmation or for an identity
decision lists only that one code and no fragments.

In the CSV file, `related`, `fragments` and `word_class` are JSON, and a cell that a spreadsheet
could read as a formula starts with `'`. `--json` also lists `rematched_decisions`: recorded
decisions that match a current claim although v0.5.0 would treat them as stale. The list can
include decisions that another one overrides. It can also include decisions recorded after the
upgrade if the CSV row of the note has moved or the profile changes the default note type, target
deck, base tags, selected recipes, source-tag filter, `pipe_alternatives` or `trailing_poet_hint`.

## Structured outcomes

| Status | Example failed assumption | Meaning |
| --- | --- | --- |
| `success` | The confirmed fields, separators, and role count agree. | `PrincipalPartParseSuccess.value` contains named `PrincipalPartValue` objects. |
| `incomplete` | Empty field, too few segments, missing position-specific separator, or omitted leading role. | The source does not provide enough data for a supported interpretation. |
| `unsupported` | The source uses commas while the confirmed profile requires an em dash. | The source layout is different from the confirmed profile and needs confirmation rather than fallback parsing. |
| `ambiguous` | A reusable separator produces an unmarked short layout or an extra separator. | More than one semantic interpretation remains; no role assignment is returned. |

Every failure includes a stable `code`, a human-readable `assumption`, and
source identity/location when the canonical record provides them. Failure
messages do not echo principal-part field contents.

These are parser fixtures and profile-driven parser contracts. T-011 validated the
representative-deck mapping and initial German terminology recorded in
`docs/representative-deck-validation.md`; this does not turn the parser into a
universal morphological analyzer.
