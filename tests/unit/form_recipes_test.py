"""Reference-backed finite cells, independent of the implementation's endings.

Allen & Greenough §§37–40, 110, 184 (DCC, Ayer 2014) give these
contrasts. These expectations are examples from the paradigms, not a second
invocation of the derivation algorithm.
"""

import unicodedata

import pytest

from latinitas_cards.form_recipes import derive_form
from latinitas_cards.phrase_inputs import Features


@pytest.mark.parametrize(
    ("pos", "anchors", "target", "expected", "stem"),
    [
        (
            "verb",
            ("amō", "amāre"),
            dict(person="2", number="singular", tense="present", mood="indicative", voice="active"),
            "amās",
            "amā",
        ),
        (
            "verb",
            ("amō", "amāre"),
            dict(person="3", number="plural", tense="present", mood="indicative", voice="active"),
            "amant",
            "amā",
        ),
        (
            "noun",
            ("puella", "puellae"),
            dict(case="accusative", number="singular", gender="feminine"),
            "puellam",
            "puellā",
        ),
        (
            "noun",
            ("puella", "puellae"),
            dict(case="genitive", number="plural", gender="feminine"),
            "puellārum",
            "puellā",
        ),
        (
            "adjective",
            ("bonus", "bona", "bonum"),
            dict(case="accusative", number="singular", gender="feminine"),
            "bonam",
            "bon",
        ),
        (
            "adjective",
            ("bonus", "bona", "bonum"),
            dict(case="nominative", number="plural", gender="neuter"),
            "bona",
            "bon",
        ),
    ],
)
def test_reference_contrasts(
    pos: str, anchors: tuple[str, ...], target: dict[str, str], expected: str, stem: str
) -> None:
    result = derive_form(pos, anchors, Features.model_validate(target))
    assert result.surface == expected
    assert result.stem == stem
    assert result.evidence.reference.startswith("https://dcc.dickinson.edu/grammar/latin/")


@pytest.mark.parametrize(
    ("pos", "anchors", "target"),
    [
        ("verb", ("amō", "amāre"), dict(person="2", number="singular")),
        (
            "verb",
            ("moneō", "monēre"),
            dict(person="2", number="singular", tense="present", mood="indicative", voice="active"),
        ),
        (
            "verb",
            ("amō", "monēre"),
            dict(person="2", number="singular", tense="present", mood="indicative", voice="active"),
        ),
        ("noun", ("puella", "puellī"), dict(case="genitive", number="plural", gender="feminine")),
        ("adjective", ("bonus", "bona", "bonum"), dict(case="accusative", number="singular")),
        ("adjective", ("bonus", "mala", "bonum"), dict(case="accusative", number="singular", gender="feminine")),
    ],
)
def test_inapplicable_and_underspecified_cells_never_guess(
    pos: str, anchors: tuple[str, ...], target: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match="unsupported|incomplete"):
        derive_form(pos, anchors, Features.model_validate(target))


DAUGHTERS = dict(case="dative", number="plural", gender="feminine")
MY = dict(case="vocative", number="singular", gender="masculine")


@pytest.mark.parametrize(
    ("anchors", "target", "expected"),
    [
        (("fīlia", "fīliae"), DAUGHTERS, "fīliābus"),
        (("fīlia", "fīliae"), {**DAUGHTERS, "case": "ablative"}, "fīliābus"),
        (("dea", "deae"), DAUGHTERS, "deābus"),
        (("Dea", "Deae"), {**DAUGHTERS, "case": "ablative"}, "Deābus"),
        # Endings keep their long marks beside an unmarked word, as in filiīs or filiārum.
        (("filia", "filiae"), DAUGHTERS, "filiābus"),
        ((unicodedata.normalize("NFD", "fīlia"), unicodedata.normalize("NFD", "fīliae")), DAUGHTERS, "fīliābus"),
        (("fīlĭa", "fīlĭae"), DAUGHTERS, "fīlĭābus"),
        (("meus", "mea", "meum"), MY, "mī"),
        (("Meus", "Mea", "Meum"), MY, "Mī"),
    ],
)
def test_usual_forms_cite_their_exception_and_claim_no_stem(
    anchors: tuple[str, ...], target: dict[str, str], expected: str
) -> None:
    """Allen & Greenough §43e and §145."""
    result = derive_form("noun" if len(anchors) == 2 else "adjective", anchors, Features.model_validate(target))
    assert unicodedata.normalize("NFC", result.surface) == expected
    assert result.stem is None and not result.rule.startswith("regular")
    page, section = (
        ("1st-declension-case-forms", "§43e") if len(anchors) == 2 else ("possessive-pronouns-paradigm", "§145")
    )
    assert result.evidence.reference == "https://dcc.dickinson.edu/grammar/latin/" + page
    assert section in result.evidence.text


@pytest.mark.parametrize(
    ("anchors", "target", "expected"),
    [
        (("fīlia", "fīliae"), {**DAUGHTERS, "case": "genitive"}, "fīliārum"),
        (("fīlia", "fīliae"), {**DAUGHTERS, "number": "singular"}, "fīliae"),
        (("equa", "equae"), DAUGHTERS, "equīs"),
        (("Mēdea", "Mēdeae"), DAUGHTERS, "Mēdeīs"),
        (("meus", "mea", "meum"), {**MY, "gender": "feminine"}, "mea"),
        (("meus", "mea", "meum"), {**MY, "number": "plural"}, "meī"),
        (("meus", "mea", "meum"), {**MY, "case": "genitive"}, "meī"),
        (("meus", "mea", "meum"), DAUGHTERS, "meīs"),
        (("tuus", "tua", "tuum"), MY, "tue"),
        (("Īdūmaeus", "Īdūmaea", "Īdūmaeum"), MY, "Īdūmaee"),
    ],
)
def test_other_cells_and_words_keep_the_regular_form(
    anchors: tuple[str, ...], target: dict[str, str], expected: str
) -> None:
    result = derive_form("noun" if len(anchors) == 2 else "adjective", anchors, Features.model_validate(target))
    assert (result.surface, result.rule.split("-")[0]) == (expected, "regular")
