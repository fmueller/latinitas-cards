"""The cited rule for regular verbs, its bundled verb table, and the script that builds the table."""

import re
import runpy
import unicodedata
from pathlib import Path
from typing import Any

import pytest

from latinitas_cards import cited_morphology as rule
from latinitas_cards import latin_library
from latinitas_cards.cited_morphology import VERB_TABLE, CitedMorphology, basic_spelling, read_verb_table
from latinitas_cards.claim_review import Evidence
from latinitas_cards.latin_library import bennett_sections
from latinitas_cards.principal_parts import PrincipalPartParseSuccess, parse_principal_part_value
from latinitas_cards.profile import PrincipalPartLayout

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("present_infinitive", "present_1s", "perfect_1s", "perfect_passive_participle")
LAUDARE = "laudāre, laudō, laudāvī, laudātum"


def read(forms: str, language: str = "de", roles: tuple[str, ...] = ROLES, **settings: Any) -> CitedMorphology:
    layout = PrincipalPartLayout.model_validate({"roles": roles, "separators": [","], **settings})
    parsed = parse_principal_part_value(forms, layout, lexical_entry="x")
    assert isinstance(parsed, PrincipalPartParseSuccess), parsed
    return rule.cited_morphology(parsed.value, language)


def values(forms: str, **options: Any) -> list[str]:
    found = read(forms, **options)
    assert found.reason is None, found.reason
    return [suggestion.value for suggestion in found.suggestions.values()]


def test_the_table_holds_the_approved_verbs_with_its_license_and_credit() -> None:
    text = VERB_TABLE.read_text(encoding="utf-8")
    header = " ".join(line.removeprefix("#").strip() for line in text.splitlines() if line.startswith("#"))
    for part in (
        "https://creativecommons.org/licenses/by-sa/4.0/",
        "Perseus Digital Library, http://www.perseus.tufts.edu/",
        "PerseusDL/lexica/blob/1c34cdf756c63cf37db61bd366d733431dbd7aa0/",
        "933ba8fde0ef06823f69a130c95ba6f345ece3cb1603514b17972d1edd421d32",
        "Charlton T. Lewis, Ph.D. and Charles Short, LL.D.",
        "Extract: this is not the dictionary.",
    ):
        assert part in header
    rows = [line.split("\t") for line in text.splitlines() if not line.startswith("#")][1:]
    assert len(rows) == len({row[0] for row in rows}) == 1185
    assert all(re.fullmatch(r"n\d+", entry) and "a." in pos.split() for entry, _, pos in rows)
    entries = read_verb_table(VERB_TABLE).entries
    assert len(entries) == 1185
    assert entries["laudo"].entry == "n26064"
    refused = {
        "uoco",
        "intro",
        "indico",
        "appropinquo",
        "appello",
        "planto",
        "ambulo",
        "cesso",
        "pugno",
        "leuo",
        "porto",
    }
    assert not (refused | rule.IRREGULAR) & entries.keys()


def test_the_table_is_named_in_the_notices() -> None:
    assert f"src/latinitas_cards/references/{VERB_TABLE.name}" in (ROOT / "THIRD_PARTY_NOTICES.md").read_text(
        encoding="utf-8"
    )


def test_the_script_applies_the_strict_rule(tmp_path: Path) -> None:
    def entry(number: int, headword: str, inflection: str = "āvi, ātum, 1", pos: str = "v. a.", more: str = "") -> str:
        forms = f"<orth>{headword}</orth>, <itype>{inflection}</itype>, <pos>{pos}</pos>"
        return f'<entryFree id="n{number}">{forms} <sense>{more}</sense></entryFree>'

    entries = [
        entry(1, "laudo"),
        entry(2, "rē^-clāmo", pos="v. n. and a."),
        entry(3, "l\N{CYRILLIC SMALL LETTER SHORT U}o"),
        entry(4, "să_cro", pos="v. freq. a."),
        entry(5, "ambŭlo", pos="v. n.", more="<pos>v. a.</pos>"),
        entry(6, "lĕvo"),
        entry(7, "lēvo"),
        entry(8, "pāro"),
        entry(9, "păro", "āre", more="<itype>āvi, ātum, 1</itype>"),
        entry(10, "porto", "āvi, ātum"),
        entry(11, "dŏmo", "ŭi, ĭtum, 1"),
        entry(12, "beātus", pos="adj. a."),
    ]
    source = tmp_path / "source.xml"
    source.write_text(f"<TEI>{''.join(entries)}</TEI>", encoding="utf-8")
    script = runpy.run_path(str(ROOT / "scripts/build-verb-table.py"))
    found = [(number, unicodedata.normalize("NFD", word)) for number, word, _ in script["select_verbs"](source)]
    macron, breve = "\N{COMBINING MACRON}", "\N{COMBINING BREVE}"
    assert found == [
        ("n1", "laudo"),
        ("n2", f"re{macron}{breve}-cla{macron}mo"),
        ("n3", f"ly{breve}o"),
        ("n4", f"sa{breve}{macron}cro"),
        ("n8", f"pa{macron}ro"),
    ]


def test_the_cited_words_are_in_the_grammar() -> None:
    def plain(text: str) -> str:
        return " ".join(text.replace('"', " ").split())

    for cited in rule.GRAMMAR.values():
        for section, words in cited:
            text = plain(bennett_sections(section)[0].text).replace("as,— ", "as, ").replace(" 4. The", " The")
            for piece in re.split(r"\s*…\)?;?\s*", words):
                assert piece.removesuffix(".") in text, (section, piece)
    # Every verb that Bennett lists for the first conjugation is the regular model or an exception.
    listed = re.findall(r"^([\w-]+ō)$", bennett_sections(120)[0].text, re.MULTILINE)
    assert {basic_spelling(verb) for verb in listed} == rule.IRREGULAR | {"amo"}


@pytest.mark.parametrize(
    "language,ending,expected",
    [
        (
            "de",
            "um",
            [
                "laudā- | -re",
                "laudā- ist der Präsensstamm, -re die Endung des Infinitivs.",
                "laudā- | -v- | -ī",
                "laudā- ist der Stamm, -v- das Perfektzeichen, -ī die Endung der 1. Person Singular.",
                "laudā- | -t- | -um",
                "laudā- ist der Stamm, -t- bildet das Partizip, -um ist die Endung im Neutrum Singular.",
            ],
        ),
        (
            "en-GB",
            "us",
            [
                "laudā- | -re",
                "laudā- is the present stem, -re the infinitive ending.",
                "laudā- | -v- | -ī",
                "laudā- is the stem, -v- marks the perfect, -ī is the first person singular ending.",
                "laudā- | -t- | -us",
                "laudā- is the stem, -t- forms the participle, -us is the masculine singular ending.",
            ],
        ),
    ],
)
def test_a_regular_verb_gets_the_approved_texts(language: str, ending: str, expected: list[str]) -> None:
    assert values(LAUDARE[:-2] + ending, language=language) == expected


def test_a_suggestion_cites_its_sources_and_names_unchecked_lengths() -> None:
    def evidence(stem: str) -> tuple[Evidence, ...]:
        found = read(f"{stem}āre, {stem}ō, {stem}āvī, {stem}ātum")
        return found.suggestions["perfect_1s", "segmentation"].evidence

    dictionary, *grammar = evidence("aedific")
    assert dictionary.reference.endswith("lat.ls.perseus-eng2.xml#n1140")
    assert dictionary.version.endswith("933ba8fde0ef06823f69a130c95ba6f345ece3cb1603514b17972d1edd421d32")
    assert dictionary.text.startswith("aedĭfĭco, āvi, ātum, 1, v. a. (entry n1140). Length not checked")
    assert dictionary.text.endswith(": a, e")
    # The u of qu is no vowel, and a vowel with both marks has no known length.
    for stem, unchecked in (("aequ", ": a, e"), ("reclām", ": e")):
        assert evidence(stem)[0].text.endswith(f"does not settle it{unchecked}")
    assert [each.reference.partition("#")[2] for each in grammar] == ["sect118", "sect120"]
    # Every vowel before the ending has a mark in this entry.
    assert "not checked" not in evidence("dōn")[0].text


def test_another_language_gets_splits_only() -> None:
    found = read(LAUDARE, "fr")
    assert {kind for _, kind in found.suggestions} == {"segmentation"}
    assert found.reason is not None and found.reason.code == "explanation_language"


@pytest.mark.parametrize(
    "forms,stem",
    [
        (unicodedata.normalize("NFD", LAUDARE), "laudā"),
        ("Laudāre, laudō, laudāvī, laudātum", "Laudā"),
        ("iūdicāre, iūdicō, iūdicāuī, iūdicātum", "iūdicā"),
        ("jūdicāre, iūdicō, jūdicāvī, iūdicātum", "jūdicā"),
        ("ædificāre, aedificō, ædificāvī, ædificātum", "ædificā"),
        ("reclāmāre, reclāmō, reclāmāvī, reclāmātum", "reclāmā"),
        ("rēclāmāre, rēclāmō, rēclāmāvī, rēclāmātum", "rēclāmā"),
    ],
)
def test_ways_to_write_a_verb_make_no_difference(forms: str, stem: str) -> None:
    assert values(forms)[0] == f"{stem}- | -re"


def test_a_compound_pipe_is_not_part_of_the_stem() -> None:
    forms = "ex|clāmāre, ex|clāmō, ex|clāmāvī, ex|clāmātum"
    assert values(forms, compound_pipes=True)[2] == "exclāmā- | -v- | -ī"


@pytest.mark.parametrize(
    "forms,code,words",
    [
        ("ambulāre, ambulō, ambulāvī, ambulātum", "not_in_table", "does not mark ambulō as a transitive verb"),
        ("levāre, levō, levāvī, levātum", "not_in_table", "does not say that it is intransitive or irregular"),
        ("domāre, domō, domuī, domitum", "irregular", "§120 lists domō"),
        ("domāre, domō, domāvī, domātum", "irregular", "§120 lists domō"),
        ("iuvāre, iuvō, iūvī, iūtum", "irregular", "§120 lists iuvō"),
        ("explicāre, explicō, explicāvī / explicuī, explicātum", "irregular", "§120 lists explicō"),
        ("monēre, moneō, monuī, monitum", "other_pattern", "monēre does not end in -āre"),
        ("mīrārī, mīror, mīrātus sum, -", "deponent", "Deponent"),
        ("laudāre, laudō, laudāvī, ", "missing_form", "missing"),
        ("laudāre, laudō, laudāvī, portātum", "other_pattern", "portātum is not laudātum or laudātus"),
        ("laudāre, laudō, laudāvī, laudāt?um", "other_pattern", "can be compared, not laudāt?um"),
        ("aërāre, aërō, aërāvī, aërātum", "other_pattern", "can be compared, not aërāre"),
        ("laudáre, laudō, laudāvī, laudātum", "other_pattern", "can be compared, not laudáre"),
        ("dōnā̆re, dōnō, dōnāvī, dōnātum", "long_marks_contradict", "do not fit in dōnā̆re. Regular endings: -āre."),
        ("lībĕrāre, līberō, lībĕrāvī, lībĕrātum", "long_marks_contradict", "long or short marks before the ending"),
        ("laudāre, laudō, laudavi, laudātum", "long_marks_missing", "missing in laudavi. Regular endings: -āvī."),
        ("donare, dono, donavi, donatum", "long_marks_missing", "endings: -āre, -ō, -āvī, -ātum. Check the vowels"),
        ("lauda-re, laudō, laudāvī, laudātum", "long_marks_missing", "missing in lauda-re"),
        ("laudā-re, laudō, laudāvī, portātum", "other_pattern", "portātum is not laudātum or laudātus"),
        ("laudārē, laudō, laudāvī, laudātum", "long_marks_contradict", "do not fit in laudārē. Regular endings: -āre."),
        ("līberāre, liberō, līberāvī, līberātum", "long_marks_contradict", "differ between līberāre and liberō"),
        ("liberāre, liberō, liberāvī, liberātum", "long_marks_contradict", "lībĕro with a long i"),
        ("lībērāre, lībērō, lībērāvī, lībērātum", "long_marks_contradict", "lībĕro with a short e"),
        ("laudāre, laudō, laudāvī / laudārunt, laudātum", "alternatives", "not laudāvī / laudārunt"),
        ("laudāre, laudō, laudāvī|laudāī, laudātum", "alternatives", "exactly one form"),
    ],
)
def test_a_verb_outside_the_scope_gets_a_reason(forms: str, code: str, words: str) -> None:
    found = read(forms)
    assert not found.suggestions and found.reason is not None
    assert found.reason.code == code and words in found.reason.message


def test_deponents_supines_and_kept_alternatives_get_a_reason() -> None:
    codes = [
        read("mīrārī, mīror, mīrātus sum", deponent_layouts=True).reason,
        read(LAUDARE, roles=(*ROLES[:3], "supine")).reason,
        read("laudāre, laudō, laudāvī (laudārunt), laudātum (laudātū)", usage_notes="usage-notes/1").reason,
    ]
    assert [reason and reason.code for reason in codes] == ["deponent", "profile_roles", "alternatives"]


def test_a_damaged_reference_gives_a_reason_and_no_suggestion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    damaged = tmp_path / "table.tsv"
    damaged.write_text(VERB_TABLE.read_text(encoding="utf-8") + "n1\tlaudo\n", encoding="utf-8")
    for path in (damaged, tmp_path / "absent.tsv"):
        monkeypatch.setattr(rule, "VERB_TABLE", path)
        found = read(LAUDARE)
        assert not found.suggestions and found.reason is not None and found.reason.code == "reference_unavailable"
    monkeypatch.undo()
    monkeypatch.setattr(latin_library, "BENNETT_PATH", tmp_path / "absent.html")
    rule._grammar.cache_clear()
    found = read(LAUDARE)
    assert not found.suggestions and found.reason is not None and "grammar" in found.reason.message
