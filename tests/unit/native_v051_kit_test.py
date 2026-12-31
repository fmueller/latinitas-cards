"""The comparison behind the native checks must report every change that a step does not allow."""

import copy
import json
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


@pytest.mark.parametrize(
    ("table", "row"), [("notes", {"id": 2, "guid": "h"}), ("cards", {"id": 12, "ord": 4}), ("revlog", {"id": 101})]
)
def test_added_rows_are_reported(table: str, row: State) -> None:
    assert problems(lambda after: after["tables"][table].append({**after["tables"][table][-1], **row}))


@pytest.mark.parametrize("part", ["front", "back"])
def test_an_unapproved_template_change_is_reported(part: str) -> None:
    assert problems(lambda after: after["types"]["Verbs"]["templates"][0].update({part: "other"}))


@pytest.mark.parametrize("change", [{"css": "other"}, {"settings": ["sort field 1"]}])
def test_an_unapproved_style_or_setting_is_reported(change: State) -> None:
    assert problems(lambda after: after["types"]["Verbs"].update(change))


@pytest.mark.parametrize(
    ("css", "accepted"), [(".new {}\n", True), (".new {}", True), (".new {} ", False), (".new {", False)]
)
def test_a_pasted_style_may_lose_only_its_last_line_break(css: str, accepted: bool) -> None:
    before, after = state(), state()
    after["types"]["Verbs"]["css"] = css
    change = KIT["Change"](layout={"Verbs": {"css": ".new {}\n"}})
    found = KIT["compare"](before["tables"], after["tables"], before["types"], after["types"], change)
    assert (found == []) is accepted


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
    before = "<strong>Infinitiv:</strong> dūcere<br>"
    others = "<strong>Perfekt, 1. Person Singular:</strong> dūxī<br>"
    marker = "<strong>Partizip Perfekt Passiv (PPP):</strong> — (sprachliche Prüfung erforderlich)"
    found = KIT["front_problem"](
        "de", KIT["VERBS"], "dūcere", 0, f"{before}{front}<br>{others}{marker}<br>führen", [0, 1, 2], meaning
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


def judged(
    kit: Path, monkeypatch: pytest.MonkeyPatch, case: str, step: str, later: State, **stubs: object
) -> list[str]:
    """Run `after` on prepared rows instead of Anki files; its exit code, report and result must agree."""
    folder = kit / case
    (folder / f"{step}-plan").mkdir(parents=True)
    (folder / f"{step}-plan/bound.json").write_text("{}")
    states = {"start.anki2": state(), f"{step}.anki2": later}
    for name in states:
        (folder / name).touch()
    stubs = {
        "snapshot": lambda case, step: case / f"{step}.anki2",
        "native": lambda: {"tables": lambda path: states[path.name]["tables"]},
        "note_types": lambda path: states[path.name]["types"],
        **stubs,
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(KIT["after"].__globals__, name, stub)
    with pytest.raises(SystemExit) as stopped:
        KIT["after"](kit, case, step)
    report = json.loads((folder / f"{step}-report.json").read_text())
    found: list[str] = report["problems"]
    assert (stopped.value.code, report["result"]) == ((1, "FAIL") if found else (0, "PASS"))
    return found


@pytest.mark.parametrize(
    ("meaning", "observed", "expected"),
    [
        ("führen", [], []),
        ("führen", ["one operation is not confirmed"], ["not confirmed"]),
        ("führen", SystemExit("unexpected exit 1: managed observe"), ["managed observe"]),
        ("leiten", SystemExit("unexpected exit 1: managed observe"), ["Meaning changed", "managed observe"]),
    ],
)
def test_a_managed_step_reports_the_comparison_and_the_observation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    meaning: str,
    observed: list[str] | SystemExit,
    expected: list[str],
) -> None:
    later = state()
    note = later["tables"]["notes"][0]
    note["flds"] = note["flds"].replace("führen", meaning)

    def observe(*_: object) -> list[str]:
        if isinstance(observed, SystemExit):
            raise observed
        return observed

    stubs = {"expected": lambda *_: KIT["Change"](), "observe": observe}
    found = judged(tmp_path, monkeypatch, "journey", "renamed-verbs", later, **stubs)
    assert len(found) == len(expected)
    assert all(part in problem for part, problem in zip(expected, found, strict=True))


def test_a_crash_of_the_observation_leaves_no_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def observe(*_: object) -> list[str]:
        raise ValueError

    with pytest.raises(ValueError):
        judged(tmp_path, monkeypatch, "journey", "renamed-verbs", state(), observe=observe)
    assert json.loads((tmp_path / "journey/renamed-verbs-report.json").read_text())["result"] == "INCOMPLETE"


@pytest.mark.parametrize(
    ("after", "accepted"),
    [
        ("dīcere<br>____<br>sagen", True),
        ("dīcere<br>sagen<br>____", False),
        ("dīcere<br>____<br>sagen<br>sagen", False),
        ("dīcere<br>____", False),
    ],
)
def test_a_returned_front_ends_with_its_meaning(after: str, accepted: bool) -> None:
    check = KIT["front_returned"]().fields["dīcere"]["CompletionPresentPrompt"]
    assert check("dīcere<br>____", after) is accepted


@pytest.mark.parametrize("reviews", [0, 1, 2])
def test_a_study_step_needs_the_exact_number_of_reviews(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reviews: int
) -> None:
    later = state()
    later["tables"]["revlog"] += [{"id": 101 + index, "cid": 10, "ease": 3} for index in range(reviews)]
    assert (judged(tmp_path, monkeypatch, "authored", "studied", later) == []) is (reviews == 1)


@pytest.mark.parametrize(
    ("case", "step", "checks"),
    [
        ("journey", "verb-type", ["type_problems"]),
        ("journey", "import-verbs", ["value_problems", "content_problems"]),
        ("pipeline", "import", ["value_problems", "content_problems", "delegated_problems", "origin tags"]),
    ],
)
def test_a_step_reports_each_check_of_its_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, step: str, checks: list[str]
) -> None:
    change = KIT["Change"](new_notes={"Verbs": {"dūcere": [0]}})
    stubs: State = {name: lambda *_, name=name: [name] for name in checks if name != "origin tags"}
    stubs |= {"expected": lambda *_: change, "imported_file": lambda *_: None}
    found = judged(tmp_path, monkeypatch, case, step, state(), **stubs)
    assert [name for name in checks if not any(name in problem for problem in found)] == []


def test_an_open_collection_is_refused_also_without_pending_writes(tmp_path: Path) -> None:
    folder = tmp_path / "base/Kit"
    folder.mkdir(parents=True)
    (folder / "collection.anki2").touch()
    (folder / "collection.anki2-wal").touch()
    with pytest.raises(SystemExit, match="close Anki"):
        KIT["snapshot"](tmp_path, "start")


@pytest.mark.parametrize(
    ("change", "accepted"), [({}, True), ({"Meaning": "leiten"}, False), ({"Personal Notes": "x"}, False)]
)
def test_an_imported_note_has_the_values_of_the_file(tmp_path: Path, change: State, accepted: bool) -> None:
    file = tmp_path / "notes.csv"
    file.write_text("#separator:Comma\n#columns:LatinitasID,Meaning,Tags\nx,führen,Verb\n", encoding="utf-8")
    values = {"LatinitasID": "x", "Meaning": "führen", "Personal Notes": "", **change}
    notes = {1: {"label": "dūcere", "values": values, "row": {"tags": " Verb "}}}
    assert (KIT["value_problems"](file, notes) == []) is accepted


SOURCE_FORM = "Quellform im bestätigten Rollenprofil; Analyse benötigt gesonderte Prüfung."
FRONT = "<strong>maskulin/feminin:</strong> fortis<br><strong>neutrum:</strong> ____<br>tapfer"
ANSWER = (
    "forte<section><div>Lemma: fortis</div><div>Weitere Stämme: Analyse zurückgehalten.</div>"
    "<div>Analyse zurückgehalten; einzelne Belege prüfen.</div>"
    '<section class="morphology-static"><h3>Formen vergleichen</h3>'
    f"<div>neutrum: forte · {SOURCE_FORM}</div><div>maskulin/feminin: fortis · {SOURCE_FORM}</div></section></section>"
)


@pytest.mark.parametrize(
    ("field", "old", "new"),
    [
        ("", "", ""),
        ("Dictionary Form", "forte", "fortī"),
        ("Word Class", "adjective", "noun"),
        ("Meaning", "tapfer", "stark"),
        ("NominalCompletionNeutPrompt", "____", "____ forte"),
        ("NominalCompletionNeutPrompt", FRONT, "<br>".join(("tapfer", *FRONT.split("<br>")[:2]))),
        ("NominalCompletionNeutAnswer", "neutrum: forte", "neutrum: fortem"),
        ("NominalCompletionNeutAnswer", "</section></section>", "</section></section>Menschlich geprüft"),
    ],
)
def test_an_imported_card_has_exactly_the_expected_texts(field: str, old: str, new: str) -> None:
    values = {
        "Dictionary Form": "fortis, forte",
        "Word Class": "adjective",
        "Meaning": "tapfer",
        "NominalCompletionNeutPrompt": FRONT,
        "NominalCompletionNeutAnswer": ANSWER,
    }
    if field:
        values[field] = values[field].replace(old, new)
    notes = {1: {"type": KIT["NOMINALS"], "label": "fortis", "values": values}}
    assert len(KIT["content_problems"]({"cards": [{"nid": 1, "ord": 7}]}, notes)) == bool(field)


@pytest.mark.parametrize(("label", "ordinal"), [("fortis", 0), ("fortem", 7)])
def test_a_card_or_note_that_must_not_exist_is_named(label: str, ordinal: int) -> None:
    kind = KIT["NOMINALS"]
    values = {"Dictionary Form": "fortis, forte", "Word Class": "adjective", "Meaning": "tapfer"}
    notes = {1: {"type": kind, "label": label, "values": values}}
    (problem,) = KIT["content_problems"]({"cards": [{"nid": 1, "ord": ordinal}]}, notes)
    assert problem.startswith(label)
    shown = {"type": kind, "lemma": label, "ordinal": ordinal, "front": {}, "back": {}}
    (problem,) = KIT["display_problems"]("show-1", False, [shown])
    assert f"extra [('{kind}', '{label}', {ordinal})]" in problem


@pytest.mark.parametrize(
    ("below", "shown", "accepted"),
    [
        ("fortis, forte · tapfer", None, True),
        ("tapfer · fortis, forte", None, False),
        ("fortis, fortī · tapfer", None, False),
        ("fortis, forte<br>Menschlich geprüft · tapfer", None, False),
        ("fortis, forte", None, False),
        ("fortis, forte · tapfer", "fortis, forte", False),
        ("fortis, forte · tapfer<p>Menschlich geprüft</p>", "fortis, forte · tapfer", False),
    ],
)
def test_a_shown_back_has_exactly_the_expected_text_below_the_comparison(
    below: str, shown: str | None, accepted: bool
) -> None:
    markup = f"{ANSWER}</div>\n<div>fortis · {below}</div>"
    page = markup if shown is None else markup.replace(below, shown)  # the text that the styling leaves visible
    side = {"night": False, "open": []}
    front = {**side, "html": FRONT, "text": KIT["visible"](FRONT)}
    back = {**side, "html": markup, "text": "\n".join(KIT["visible_lines"](page))}
    card = {"type": KIT["NOMINALS"], "lemma": "fortis", "ordinal": 7, "front": front, "back": back}
    missing, *found = KIT["display_problems"]("show-1", False, [card])
    assert missing.startswith("cards differ")  # only one of the 125 cards is here
    assert (found == []) is accepted


@pytest.mark.parametrize(("controls", "accepted"), [([False], True), ([True], False), ([], False)])
def test_a_back_with_a_control_shows_it_closed(controls: list[bool], accepted: bool) -> None:
    lines = [f"<div>{line}</div>" for line in ("Lemma: fortis", "neutrum: forte", "maskulin/feminin: fortis")]
    answer = (
        f'forte<section>{lines[0]}<section class="morphology-static"><h3>Formen vergleichen</h3>'
        f"{lines[1]}{lines[2]}</section></section>"
    )
    below = "fortis · fortis, forte"
    details = "<details><summary>Bedeutung</summary><div>tapfer</div></details>"
    front = {"night": False, "html": FRONT, "text": KIT["visible"](FRONT)}
    text = f"{KIT['visible'](answer)}\n{below}\nBedeutung"
    back = {"night": False, "html": f"{answer}<div>{below}</div>\n{details}", "text": text, "open": controls}
    card = {"type": KIT["NOMINALS"], "lemma": "fortis", "ordinal": 7, "front": front, "back": back}
    _, *found = KIT["display_problems"]("show-3", False, [card])
    assert (found == []) is accepted


@pytest.mark.parametrize(
    ("label", "mode", "text"),
    [
        ("castra", "placeholders", "castra, castrōrum n. (Pl.)"),
        ("ācer", "placeholders", "ācer, ācris (sprachliche Prüfung erforderlich; Zielform zurückgehalten), ācre"),
        ("ācer", "neutral", "ācer, ācre"),
    ],
)
def test_the_dictionary_form_marks_or_omits_a_blocked_form(label: str, mode: str, text: str) -> None:
    kind = KIT["NOMINALS"]
    assert KIT["listed"]("de", kind, label, KIT["unblocked"](kind, label), mode) == text


@pytest.mark.parametrize(
    ("field", "old", "new"),
    [
        ("", "", ""),
        ("Answer", "puellam", "puellum"),
        ("Prompt", "Femininum", "Femininum<br>puellam"),
        ("Prompt", "<div>", '<div title="puellam">'),
        ("Hint", "", "reviewed by a human"),
    ],
)
def test_a_delegated_card_has_exact_texts_and_no_human_claim(field: str, old: str, new: str) -> None:
    values = {
        "Prompt": (
            "<div>Bilde die lateinische Form: puella<br>Kasus: Akkusativ; Numerus: Singular; Genus: Femininum</div>"
        ),
        "Answer": "<div>puellam<br>Stamm/Basis: puellā</div>",
        "Hint": "",
    }
    if field:
        values[field] = values[field].replace(old, new)
    types = {"Grammar": {"templates": [{"front": "{{#Prompt}}{{Prompt}}{{/Prompt}}", "back": "{{Answer}}"}]}}
    notes = {1: {"type": "Grammar", "label": "x", "values": values}}
    assert bool(KIT["delegated_problems"]("pipeline", types, notes, [{"nid": 1, "ord": 0}])) is bool(field)


def edited(field: str, old: str, new: str) -> Callable[[State], None]:
    """The same error in the file and in Anki, on the note of laudant."""

    def change(nine: State) -> None:
        values = nine["values"]["laudant"]
        assert old in values[field]
        values[field] = values[field].replace(old, new)

    return change


@pytest.mark.parametrize(
    "change",
    [
        None,
        edited("Grammar2Prompt", "Bilde", "Bilde laudant"),
        edited("Grammar2Prompt", "Bilde", "Bilde lau<b>dant</b>"),
        edited("Grammar2Prompt", "Bilde", '<i title="laudant">Bilde</i>'),
        edited("Grammar2Prompt", "Bilde", "Bilde LAUDANT"),
        edited("Grammar2Prompt", "Bilde", "Bilde lauda-nt"),
        edited("Grammar2Prompt", "laudāre", "amāre"),
        edited("Grammar2Prompt", "3. Person", "2. Person"),
        edited("Grammar2Prompt", "Aktiv", "Aktiv<br>loben"),
        edited("Grammar2Answer", "laudant", "laudat"),
        edited("Grammar2Answer", "laudant", "laudant<br>Stamm/Basis: laud"),
        edited("Grammar2Answer", "</section>", "</section><br>Stamm/Basis: laud"),
        edited("Grammar2Answer", "</section>", "</section>Stamm/Basis: laud<section></section>"),
        edited("Grammar2Answer", "Automatisch geprüft", "Von Agenten im Auftrag geprüft"),
        edited("Grammar2Answer", "</small>", "</small>Menschlich geprüft"),
        edited("Tags", "automatic", "human"),
        edited("Tags", "automatic", "automatic latinitas::acceptance::human"),
        edited("Tags", "automatic", "automatic Latinitas::Acceptance::Human"),
        edited("Evidence Summary", "", "Von Hand geprüft"),
        edited("Evidence Summary", "", "Hand<b>geprüft</b>"),
        edited("Evidence Summary", "", "Von&nbsp;Hand kontrolliert"),
        edited("Evidence Summary", "", "agent_reviewed"),
        edited("Acceptance Data", '"automatic"', '"agent-delegated"'),
        edited("Acceptance Data", "verb_production", "noun_declension"),
        lambda nine: nine["values"]["laudant"].update({"Acceptance Data": ""}),
        lambda nine: nine["values"]["laudant"].update({"Acceptance Data": '{"cards": [], "version": 1}'}),
        lambda nine: nine["types"]["Grammar"].update(css=""),
        lambda nine: nine["types"]["Grammar"]["templates"][2].update(back="{{Grammar2Prompt}}"),
        lambda nine: nine["values"].pop("laudant"),
        lambda nine: nine["cards"][0].update(reps=1),
        lambda nine: nine["cards"][0].update(did=1),
    ],
)
def test_the_nine_cards_refuse_a_wrong_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Callable[[State], None] | None
) -> None:
    recipes = sorted({recipe for recipe, _, _ in KIT["NINE"].values()})
    fields = [
        "LatinitasID",
        "CardKey",
        *(f"Grammar{i}{part}" for i in range(3) for part in ("Prompt", "Answer")),
        "Acceptance Data",
        "Evidence Summary",
        "Personal Notes",
    ]
    templates = [
        {"name": name, "front": f"{{{{Grammar{i}Prompt}}}}", "back": f"{{{{Grammar{i}Answer}}}}"}
        for i, name in enumerate(recipes)
    ]
    types = {"Grammar": {"id": 7, "fields": fields, "templates": templates, "css": ".card {}"}}
    nine: State = {"types": copy.deepcopy(types), "values": {}, "cards": []}
    for index, (form, (recipe, cue, features)) in enumerate(KIT["NINE"].items()):
        slot = f"Grammar{recipes.index(recipe)}"
        key = f"{recipe}:standalone"
        panel = '<section class="acceptance-panel"><small>Automatisch geprüft</small></section>'
        nine["values"][form] = dict.fromkeys(fields, "") | {
            "LatinitasID": f"n{index}",
            "CardKey": key,
            f"{slot}Prompt": f"<div>Bilde die lateinische Form: {cue}<br>{features}</div>",
            f"{slot}Answer": f"<div>{form}{panel}</div>",
            "Acceptance Data": json.dumps({"cards": [{"acceptance": "automatic", "card_key": key}], "version": 1}),
            "Tags": "latinitas::acceptance::automatic",
        }
        nine["cards"].append({"nid": index, "did": 3, "ord": recipes.index(recipe)} | dict.fromkeys(KIT["NEW_CARD"], 0))
    if change:
        change(nine)
    columns = [name for name in fields if name != "Personal Notes"] + ["Tags"]
    lines = [",".join('"' + v[name].replace('"', '""') + '"' for name in columns) for v in nine["values"].values()]
    file = tmp_path / "nine.csv"
    file.write_text(
        "\n".join(("#notetype:Grammar", "#deck:Kit", f"#columns:{','.join(columns)}", *lines)), encoding="utf-8"
    )
    notes = [
        {"id": int(v["LatinitasID"][1:]), "mid": 7, "flds": "\x1f".join(v[f] for f in fields), "tags": v["Tags"]}
        for v in nine["values"].values()
    ]
    cards = [card for card in nine["cards"] if any(note["id"] == card["nid"] for note in notes)]
    decks = [{"id": 1, "name": "Default"}, {"id": 3, "name": "Kit"}]
    tables = {"notes": notes, "cards": cards, "revlog": [], "decks": decks}
    (tmp_path / "nine").mkdir()
    copied = tmp_path / "copy.anki2"
    copied.touch()
    stubs = {
        "snapshot": lambda *_: copied,
        "native": lambda: {"tables": lambda _: tables},
        "note_types": lambda path: nine["types"] if path == copied else types,
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(KIT["nine"].__globals__, name, stub)
    with pytest.raises(SystemExit) as stopped:
        KIT["nine"](tmp_path, [file])
    assert stopped.value.code == (1 if change else 0)
    assert bool(json.loads((tmp_path / "nine/report.json").read_text())["problems"]) is bool(change)


def test_a_reported_claim_is_visible_in_its_message() -> None:
    message = KIT["claimed"]("human|geprüft", "x" * 400 + " Von Hand geprüft " + "y" * 400)
    assert "Von Hand geprüft" in message and len(message) < 200
    assert KIT["claimed"](KIT["HUMAN_CLAIM"], "Kartendarstellung: ungeprüft; unreviewed") == ""
