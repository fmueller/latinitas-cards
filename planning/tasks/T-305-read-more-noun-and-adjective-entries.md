---
id: T-305-read-more-noun-and-adjective-entries
title: Read more noun and adjective entries correctly
status: completed
priority: high
spec_ref: specs/v0.5.1.md#nominal-lexical-forms
dependencies:
    - T-213-retain-checkpoints-and-valid-reviews-across
updated_at: "2026-12-26T23:02:04Z"
---

# T-305-read-more-noun-and-adjective-entries Read more noun and adjective entries correctly

## Description

T-209 follows the ending rules in section 5 of the contract. They label some entries wrongly and
refuse others that the existing roles can describe. Read the entries in the first table, and refuse
those in the second.

| Entry | T-209 | Wanted roles |
| --- | --- | --- |
| `locus, loca m.`, `vās, vāsa n.`, `mōs, mōrēs m.` | Second form is genitive singular | Nominative singular, nominative plural, gender |
| `maius, maiōris`, `minus, minōris` | First form is all genders | Neuter, genitive singular |
| `facile, facilis` | First form is all genders | Neuter, genitive singular |
| `fortior, fortius`, `maior, maius`, `minor, minus` | Refused | Masculine/feminine, neuter |
| `maior, maiōris`, `minor, minōris` | Refused | Masculine/feminine, genitive singular |
| `paucī, paucae, pauca` | Refused | Masculine, feminine, neuter |
| `omnēs, omnia`, `trēs, tria`, `plūrēs, plūra` | Refused | Masculine/feminine, neuter |

| Entry | T-209 | Why it is refused |
| --- | --- | --- |
| `vīs, vim f.`, `sitis, sitim f.` | `vim` is genitive singular | No label for an accusative |
| `paucī, paucīs`, `castra, castrīs n.`, `līberī, līberīs m.` | `-īs` is genitive singular | No label for a dative or ablative plural |
| `omnēs, omnis`, `omnia, omnis` | First form is all genders | Plural next to a singular |
| `vetus, vetera, veterum` | Feminine and neuter | Mixed cases and numbers |

## Acceptance

Endings are compared without macrons, as in T-209, unless a rule names a long vowel. "Same stem"
means that the forms are equal once the named endings are removed.

- Nouns without `(Pl.)`: the second form is the genitive singular if it ends in `-ae`, `-i`, `-is`
  or `-us`, or in `-es` next to a first form in `-e` (`Circē, Circēs f.`). It is the nominative plural if it
  ends in `-a` with gender m. or n., or in `-es` with m., f. or c., and differs from the first form.
  Every other second form is refused.
- A noun is refused if its second form is written with `-īs` and differs from the first form, or if
  both forms have the same stem before `-a`, `-ae` or `-i` and `-is` (`castra, castris`). `poēma, poēmatis n.`
  and `turris, turris f.` stay as they are.
- Two adjective forms are read as in the first table: same stem before `-ior` and `-ius`; a
  comparative with its genitive in `-oris`; same stem before `-e` and `-is`; same stem before `-es` and
  `-ia` or `-a`. `minor` and `minus` count as comparatives.
- All genders with a genitive stays for first forms that end in a consonant, such as `fēlīx`,
  `memor`, `vetus, veteris`, `dīves, dīvitis` and `locuplēs, locuplētis`. It is refused for a genitive
  written with `-īs`, and for the same stem before `-es` and `-is`.
- Three adjective forms need the same stem in every form, except that a masculine in `-er` may
  differ from the other two as `ācer, ācris, ācre` and `pulcher, pulchra, pulchrum` do. `-ī, -ae, -a` is added.
- Refused nouns report `nominal_form_mismatch` and refused adjectives `ambiguous_termination`. The
  other codes, their order and the rules for abbreviated endings stay.
- `Dictionary Form` shows a nominative plural in second place without `(Pl.)`, in every
  `withheld_analysis` mode. `_unblocked_dictionary_form` in `generation.py` now takes every nominative
  plural for a plural-only noun.
- Roles, labels, slots, fields and the registry digest of `nominal-v1` stay. All entries that T-209
  labels correctly keep their roles, claims, fingerprints and exported bytes.
- Section 5 of the contract and the cases in `docs/examples/v0.5.1-contracts/` follow these rules, and
  nothing else in them changes. The guide lists what cannot be told apart by endings, such as
  `pauper, paupera, pauperum` next to `miser, misera, miserum`, and `ācris, ācre`, whose first form is only feminine.

### Refined rules

These replace the rules above where they differ:

1. In adjectives with two forms, `j` counts as `i` in `-jor`, `-jus` and `-jōris`. Three forms such as
   `cujus, cuja, cujum` stay as they are.
2. A noun's second form in `-bus` is refused unless the first form also ends in `-bus` (`tribus, tribūs f.`).
3. The same stem before `-us` or `-um` and `-is` is refused for nouns and adjectives (`locus, locis m.`,
   `bonus, bonis`). `lepus, leporis m.` and `vetus, veteris` stay.
4. A noun's genitive in `-i` needs a first form in `-us`, `-um`, `-r`, `-os`, `-on`, `-om` or `-es`.
5. With `m.`, a nominative plural in `-a` needs the same stem with `-us` in the first form.
6. The same stem before `-i` and `-is` is not refused with `n.` (`sināpi, sināpis n.`). `-īs` still is.
7. `Iēsūs, Iēsū m.` is read as nominative and genitive singular. This is the only exception for one
   word. Macrons, capitals and `J` for `I` make no difference.

## Verification Notes

Compare T-209's rules, an independent reader of the rules above and the final code on many real
and generated entries, and explain every difference. Render a noun with a nominative plural, a
comparative and a plural adjective. Run the checks for the changed code and leave the full suite
to CI, as the loop does.

## Implementation Notes

- The independent check of T-209 found the wrong labels.
- On 2026-12-26 the maintainer, Felix Müller, asked in the
  [loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a) whether the parser could
  read such entries correctly. The loop proposed the two groups with most of the examples above, and
  said that this changes the approved contract. He answered: "Yes, add it as proposed, after T-213". An
  agent recorded this decision; it did not make it.
- The loop wrote the ending rules above from the examples he approved. He has not seen the rules
  themselves. If one of them contradicts an example or refuses a common correct entry, report it.
- After the independent check, the loop explained the refined rules to him one by one. On 2026-12-26 he
  answered in the same thread: "Yes, the six rules and the Iēsūs exception". An agent recorded this
  decision; it did not make it.

### What changed

- `_noun_roles` and `_adjective_roles` in `nominal_forms.py` follow the rules above. All entries of
  the first table are read, and all of the second are refused.
- `Dictionary Form` adds `(Pl.)` only if the first form is the nominative plural.
- Section 5 of the contract follows the rules. In `nominal-layout.json`, `maior, maiōris`,
  `minor, minōris` and `paucī, paucae, pauca` left the withheld cases; 23 valid and 9 withheld
  cases are new. Nothing else in the contract or its examples changed.

### Choices where the rules leave room

- `æ` counts as `ae`. Otherwise `īnsula, īnsulæ f.`, which T-209 reads correctly, would be refused.
- Two adjective forms are refused whenever the second is written with `-īs`, not only after a consonant.
- `-is, -e` needs the same stem, so `fortis, fortissime` is refused. T-209 called it a neuter.
- A first form in `-ius` is never "all genders", and `plūs, plūris` stays refused.
- `(Gen. Pl. …)` may stand next to a nominative plural.

### Refined rules and follow-up

- `_noun_roles` and `_adjective_roles` follow the refined rules. `_IESUS` in `nominal_forms.py` is the
  only place that names a noun.
- `æ` counts as `ae` in the check for abbreviated endings too, so `æs, æris n.` is read.
- `nominal-layout.json` has 15 new valid and 10 new withheld cases, with both sides of each refined rule.
- The guide lists what stays wrong or refused, says what to write instead of `rēs, rēs f.`, and explains
  how to repeat decisions after an entry is read differently.

### For the maintainer

- **Newly refused although correct:** `nihil, nihilī n.` (rule 4; section 5 names it), and
  `Tartaros, Tartara m.` and `Ismaros, Ismara m.` (rule 5 names `-us`, not `-os`). In 19,207 noun entries with a
  genitive, built from Whitaker's DICTLINE, the rules newly refuse three rare Greek ones, such as
  `trapetus, trapetis m.` (rule 3).
- **Still refused although T-209 read them:** `cornū, cornū n.`, Greek genitives such as
  `Orpheus, Orpheos m.`, `impūbēs, impūbis`, `vis, vīs f.` and `dexter, dextera, dextrum`.
- **Still labelled wrongly:** datives such as `māter, mātrī f.` and `manus, manuī f.`, `puer, pueris m.`,
  `tribus, tribubus f.`, `balneum, balneae f.`, `satur, saturis`, `mōrēs, mōris m.` and `Orpheus, Orphea m.`
- `Jesus, Iesu m.` stays `abbreviated_form`: the check of the first two letters comes before rule 7.
- Section 5 does not say that the check for abbreviated endings counts `æ` as `ae`. The loop asked for it;
  the text was left alone.

### A deck that was already exported

- A note such as `locus, loca m.` waits, because its genitive cards are gone. `generate` lists it
  under "Card eligibility reviews" as `withheld` with the lost card keys.
  `--approve-fresh-nominal-import` does not release it while the checkpoint is valid. A note that is
  now refused is listed as `absent`.
- Decisions on the changed label never count for the new one. On a plain entry, decisions on its
  other roles lapse too, also rejections. They are reported as stale.
- The message about stale rejections says that a newer version can read an entry differently and that
  the open claims need a new decision. If only the labels changed, the line of each stale decision names the
  form, its old role and the row or note. The old fingerprints are computed again from the unchanged
  entry, so no file format changed. Entries that are skipped now are not named; they make no cards.

### Checks of the first commit (aef9396)

- T-209, a separate reader of the rules and the final code were compared on 48,014 entries, 450 of
  them real words with hand-written labels. The reader and the code never differ. The review wrote
  another reader and found no difference on 534,750 generated entries.
- 284 entries whose roles stay, with 268 recorded decisions, gave the same files and claims with
  both versions, and so did a profile without `nominal`.
- Tests on the final code of the commit that completes this task: `ruff check` and `mypy` (312
  files), and 44 targets (1586 tests): the changed files, tests of the edited modules and their
  users, `interaction_test.py`, `corpus_output_test.py` and all E2E tests with the golden replays.
  The two changed test files also passed with terminal colours on (173 tests). After the last
  documentation edits, the contract and guide tests passed again (177 tests).
- The full suite is left to CI and has not passed locally. Left out as slow and not expected to be
  affected: adaptive preparation, recipes and runtime, grammar pipeline, delegated review, hosted
  agent and correction, providers and CLTK resolution.
- Cards were rendered in German and English, front and back: `locus, loca m.`,
  `fortior, fortius` and `paucī, paucae, pauca`, and `locus` with its plural withheld in `neutral`
  and `hide`. The captures were inspected. Import into Anki was not tested.
- `comment-hygiene` did not run, because `uncomment` is not installed.

### Checks of the follow-up

- aef9396, a separate reader and the final code were compared on 63,414 entries, and on 83,480 entries from
  DICTLINE. The reader and the code never differ, and no entry got a new wrong label. Three reviewers wrote
  readers of their own and found no deviation in real words.
- 349 entries whose roles stay, with 322 decisions recorded by aef9396, gave the same files and claims, and
  so did a profile without `nominal`.
- Tests on the final code of the follow-up commit: `ruff check`, `mypy` (312 files) and 48 targets (1790
  tests): the changed file, tests of the edited modules and their users, `interaction_test.py`,
  `corpus_output_test.py` and all E2E tests with the golden replays. The changed test file also passed with
  terminal colours on (192 tests). Only this note changed afterwards.
- The full suite is left to CI and has not passed locally.

### Review of the first commit

Risk tier high: a coordinator, four specialists and one independent challenge. No finding was
blocking. Fixed: `æ`, three unclear sentences in the guide and the contract, missing tests, and two
tests that could not fail for their reason. Twelve deliberate errors in the rules now each fail a
test. The entries under "For the maintainer" were reported and not changed.

### Review of the follow-up

Risk tier high: a coordinator, two specialists and a fresh challenger. No finding was blocking. Fixed: unclear
or incomplete advice in the stale messages and guides, a possible crash of the message on old stored
projections, two gaps in the new test, one redundant example and missing guide entries. Not changed: `æ` next
to `ae` in two equal forms in `-īs`, which fits no real word.
- 2026-12-26T20:54:50Z: verification pass
- 2026-12-26T23:02:04Z: verification pass
