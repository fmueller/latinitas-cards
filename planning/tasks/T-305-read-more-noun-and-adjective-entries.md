---
id: T-305-read-more-noun-and-adjective-entries
title: Read more noun and adjective entries correctly
status: todo
priority: high
spec_ref: specs/v0.5.1.md#nominal-lexical-forms
dependencies:
    - T-213-retain-checkpoints-and-valid-reviews-across
updated_at: "2026-12-26T12:58:25Z"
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
