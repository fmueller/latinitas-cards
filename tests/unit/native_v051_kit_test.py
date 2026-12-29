"""The comparison behind the native checks must report every change that a step does not allow."""

import copy
import runpy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

KIT = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/native-v051-kit.py"))
TYPES = {
    "Verbs": {
        "id": 7,
        "fields": ["LatinitasID", "Lemma", "Meaning", "Personal Notes"],
        "templates": [{"name": "Present", "front": "{{Lemma}}", "back": "{{Meaning}}"}],
        "css": ".card {}",
        "settings": ["sort field 0"],
    }
}
type State = dict[str, Any]


def state() -> State:
    note = {
        "id": 1,
        "guid": "g",
        "mid": 7,
        "mod": 5,
        "usn": 0,
        "tags": " privat ",
        "flds": "x\x1fdūcere\x1fführen\x1fmy",
    }
    card = {
        "id": 10,
        "nid": 1,
        "did": 3,
        "ord": 0,
        "mod": 5,
        "usn": 0,
        "type": 2,
        "queue": 2,
        "due": 4000,
        "ivl": 9,
        "factor": 2200,
        "reps": 3,
        "lapses": 1,
        "left": 0,
        "odue": 0,
        "odid": 0,
        "flags": 2,
        "data": "",
    }
    tables: State = {"notes": [note], "cards": [card], "revlog": [{"id": 100, "cid": 10, "ease": 3}]}
    tables["decks"] = [{"id": 3, "name": "Latein\x1fKit", "common": "0"}, {"id": 1, "name": "Default", "common": "0"}]
    tables["deck_config"] = [{"id": 1, "config": "0"}]
    return {"tables": tables, "types": copy.deepcopy(TYPES)}


def approved(after: State) -> None:
    """One new meaning and one new card."""
    note, card = after["tables"]["notes"][0], after["tables"]["cards"][0]
    note.update(flds=note["flds"].replace("führen", "leiten"), mod=6, usn=-1)
    unstudied = dict.fromkeys(("type", "queue", "ivl", "factor", "reps", "lapses", "flags"), 0)
    after["tables"]["cards"].append({**card, **unstudied, "id": 11, "ord": 3, "due": 1})


def problems(change: Callable[[State], None]) -> list[str]:
    before, after = state(), state()
    approved(after)
    change(after)
    allowed = KIT["Change"]({"dūcere": {"Meaning": KIT["equals"]("leiten")}}, cards={"dūcere": [3]})
    found: list[str] = KIT["compare"](before["tables"], after["tables"], before["types"], after["types"], allowed)
    return found


def test_an_approved_change_is_accepted() -> None:
    assert problems(lambda after: None) == []


@pytest.mark.parametrize(
    ("table", "index", "column", "value"),
    [
        ("notes", 0, "guid", "h"),
        ("notes", 0, "tags", ""),
        ("notes", 0, "flds", "x\x1fdūcere\x1fleiten\x1f"),
        ("notes", 0, "flds", "x\x1fdūcere\x1fführen\x1fmy"),
        ("cards", 0, "id", 12),
        ("cards", 0, "due", 4001),
        ("cards", 1, "ord", 4),
        ("cards", 1, "reps", 1),
        ("cards", 1, "did", 1),
        ("decks", 1, "common", "1"),
        ("deck_config", 0, "config", "1"),
        ("revlog", 0, "ease", 4),
    ],
)
def test_any_other_row_change_is_reported(table: str, index: int, column: str, value: object) -> None:
    assert problems(lambda after: after["tables"][table][index].update({column: value}))


@pytest.mark.parametrize("tables", [("notes", "cards"), ("cards",), ("revlog",)])
def test_missing_rows_are_reported(tables: tuple[str, ...]) -> None:
    assert problems(lambda after: after["tables"].update({table: [] for table in tables}))


@pytest.mark.parametrize("part", ["front", "back"])
def test_an_unapproved_template_change_is_reported(part: str) -> None:
    assert problems(lambda after: after["types"]["Verbs"]["templates"][0].update({part: "other"}))


@pytest.mark.parametrize("change", [{"css": "other"}, {"settings": ["sort field 1"]}])
def test_an_unapproved_style_or_setting_is_reported(change: State) -> None:
    assert problems(lambda after: after["types"]["Verbs"].update(change))


@pytest.mark.parametrize(
    ("reviewed", "changed", "accepted"),
    [(10, {"due": 4010}, True), (11, {"due": 4010}, False), (10, {"flags": 0}, False), (11, {"queue": -1}, False)],
)
def test_studying_changes_only_the_schedule_of_reviewed_cards(reviewed: int, changed: State, accepted: bool) -> None:
    before, after = state(), state()
    after["tables"]["revlog"].append({"id": 101, "cid": reviewed, "ease": 3})
    after["tables"]["cards"][0].update(changed)
    step = KIT["Change"](study=True)
    found = KIT["compare"](before["tables"], after["tables"], before["types"], after["types"], step)
    assert (found == []) is accepted


@pytest.mark.parametrize(
    ("after", "accepted"),
    [
        ('<span hidden="" class="a">{"x": 1}</span>dūcō', True),
        ('<span hidden="" class="a">{"x": 2}</span>dūcō', False),
        ('<span class="a">{"x": 1}</span>dūcō', False),
    ],
)
def test_only_the_markup_that_the_editor_rewrites_may_differ(after: str, accepted: bool) -> None:
    before = '<span hidden class="a">{&quot;x&quot;: 1}</span>dūcō'
    assert KIT["same_text"](before, after) is accepted


@pytest.mark.parametrize(
    ("front", "accepted"),
    [
        ("<strong>Präsens, 1. Person Singular:</strong> ____", True),
        ("<strong>Präsens, 1. Person Singular:</strong> ____<br>dūcō", False),
        ('<strong title="dūcō">Präsens, 1. Person Singular:</strong> ____', False),
        ("<strong>Präsens, 1. Person Singular:</strong> ____<span hidden>dūcō</span>", False),
        ("<strong>Perfekt, 1. Person Singular:</strong> ____", False),
    ],
)
@pytest.mark.parametrize("meaning", ["führen", ""])
def test_a_front_shows_exactly_the_expected_lines(front: str, accepted: bool, meaning: str) -> None:
    others = "<strong>Infinitiv:</strong> dūcere<br><strong>Perfekt, 1. Person Singular:</strong> dūxī<br>"
    marker = "<strong>Partizip Perfekt Passiv (PPP):</strong> — (sprachliche Prüfung erforderlich)<br>"
    found = KIT["front_problem"](
        "de", KIT["VERBS"], "dūcere", 0, f"{marker}{others}{front}<br>führen", [0, 1, 2], meaning
    )
    assert (found == "") is (accepted and meaning == "führen")


@pytest.mark.parametrize(
    ("changed", "to", "accepted"),
    [
        ("", "", True),
        ("timuī</div>", "timuīt</div>", False),
        ("timuī</div>", "timuī · timu- ist der Präsensstamm</div>", False),
        ("— (Nicht vorhanden)", "timitum", False),
        ("Analyse zurückgehalten; einzelne Belege prüfen.", "timē- | -re", False),
        ("Lemma: timēre", "Lemma: timeō", False),
    ],
)
def test_the_answer_has_exactly_the_expected_texts(changed: str, to: str, accepted: bool) -> None:
    table = {
        "Präsens, 1. Person Singular": "timeō",
        "Infinitiv": "timēre",
        "Perfekt, 1. Person Singular": "timuī",
        "Partizip Perfekt Passiv (PPP)": "— (Nicht vorhanden) · Nicht vorhanden; Quelle oder Rollenprofil prüfen.",
    }
    answer = (
        "timeō<section><div>Lemma: timēre</div><div>Analyse zurückgehalten; einzelne Belege prüfen.</div>"
        '<section class="morphology-static"><h3>Stammformen vergleichen</h3>'
        + "".join(f"<div><strong>{role}:</strong> {form}</div>" for role, form in table.items())
        + "</section></section>"
    )
    found = KIT["answer_problem"]("de", KIT["VERBS"], "timēre", 0, answer.replace(changed, to), [0, 1, 2], "neutral")
    assert (found == "") is accepted
