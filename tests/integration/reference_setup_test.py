"""The printed reference setup, and the comparison of a supplied package with it, through the CLI."""

import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import zstandard
from skip_report_test import GUID, package, profile
from typer.testing import CliRunner

from latinitas_cards import destination_capture, reference_comparison
from latinitas_cards.cli import app
from latinitas_cards.nominal_cards import NOMINAL_FIELDS
from latinitas_cards.phrase_recipes import PHRASE_LAYOUT, PHRASE_LAYOUT_FIELDS
from latinitas_cards.reference_templates import (
    NOMINAL_BACK_VARIANTS,
    NOMINAL_CARD_TEMPLATES,
    PUBLISHED_CSS_SHA256,
    REFERENCE_BACK_VARIANTS,
    REFERENCE_CARD_CSS,
    REFERENCE_CARD_TEMPLATES,
    REFERENCE_NOTE_TYPE_FIELDS,
    REFERENCE_STYLE_VERSION,
)

ROOT = Path(__file__).parents[2]
CONTRACT = json.loads((ROOT / "docs/examples/v0.5.1-contracts/reference-setup.json").read_text())
OLD_CSS = {path.stem: path.read_bytes().decode() for path in (ROOT / "tests/fixtures/reference-css").glob("v*.css")}
LAYOUTS = {
    "verb": (REFERENCE_NOTE_TYPE_FIELDS, REFERENCE_CARD_TEMPLATES, REFERENCE_BACK_VARIANTS),
    "nominal": (NOMINAL_FIELDS, NOMINAL_CARD_TEMPLATES, NOMINAL_BACK_VARIANTS),
}
VERBS, NOUNS = "Latinitas Principal Parts", "Latinitas Nominal Forms"
OPTIONS = {
    "inline-1": (),
    "disclosure-de-1": ("--meaning-back", "disclosure"),
    "disclosure-en-1": ("--meaning-back", "disclosure", "--language", "en"),
}
Model = dict[str, Any]


def run(*arguments: object, exit_code: int = 0) -> str:
    result = CliRunner().invoke(app, [str(argument) for argument in arguments])
    assert result.exit_code == exit_code, result.output
    return result.output


def model(layout: str = "verb", variant: str = "inline-1", css: str = REFERENCE_CARD_CSS, name: str = VERBS) -> Model:
    fields, templates, variants = LAYOUTS[layout]
    return {
        "name": name,
        "flds": [{"name": field} for field in fields],
        "tmpls": [
            {"ord": t.slot.ordinal, "name": t.slot.template_name, "qfmt": t.front, "afmt": back}
            for t, back in zip(templates, variants[variant], strict=True)
        ],
        "css": css,
    }


def from_markdown(text: str) -> Model:
    """Build a note type by reading the text as a person would, without the program's own constants."""
    template = re.compile(
        r"^#### `([^`]+)`[^\n]* ordinal (\d+) .*?^Front:\n\n```html\n(.*?)\n```\n\nBack:\n\n```html\n(.*?)\n```$",
        re.M | re.S,
    )
    fields = re.search(r"^```text\n(.*?)\n```$", text, re.M | re.S)
    css = re.search(r"^```css\n(.*?)\n```$", text, re.M | re.S)
    assert fields and css
    return {
        "flds": [{"name": name} for name in fields[1].split("\n")],
        "tmpls": [
            {"ord": int(ordinal), "name": name, "qfmt": front, "afmt": back}
            for name, ordinal, front, back in template.findall(text)
        ],
        "css": css[1],
    }


@pytest.mark.parametrize("variant", OPTIONS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_output_alone_is_enough_to_build_the_note_type(tmp_path: Path, layout: str, variant: str) -> None:
    options = ("--layout", layout, *OPTIONS[variant])
    name = VERBS if layout == "verb" else NOUNS
    expected = model(layout, variant, name=name)
    data = json.loads(run("reference-setup", "--format", "json", *options))
    from_json = {
        "name": name,
        "flds": [{"name": field} for field in data["fields"]],
        "tmpls": [
            {"ord": t["ordinal"], "name": t["name"], "qfmt": t["front"], "afmt": t["back"]} for t in data["templates"]
        ],
        "css": data["css"],
    }
    assert from_json == expected

    markdown = run("reference-setup", *options)
    pasted = {"name": name, **from_markdown(markdown)}
    # A pasted styling has no final line break, which the comparison below ignores.
    assert pasted == {**expected, "css": REFERENCE_CARD_CSS.rstrip("\n")}
    steps = markdown.partition("### Fields")[0]
    where = "inside" if layout == "nominal" else "outside"
    assert f"`{name}`" in steps and f"{where} its `nominal` section" in steps and "Rename `Card 1`" in steps
    assert (data["back_variant"], data["css_version"]) == (variant, str(REFERENCE_STYLE_VERSION))
    assert "current" in findings(add(tmp_path, pasted))[0]


def test_json_has_the_approved_shape_and_the_guide_agrees_with_the_command() -> None:
    example = CONTRACT["example"]
    data = json.loads(run("reference-setup", "--format", "json", "--meaning-back", "disclosure"))
    assert list(data) == list(example) and list(data["templates"][0]) == list(example["templates"][0])
    assert {**data, "templates": data["templates"][:1]} == example

    guide = (ROOT / "docs/reference-note-type.md").read_text()
    assert from_markdown(guide) == from_markdown(run("reference-setup"))
    for variant in ("disclosure-de-1", "disclosure-en-1"):
        section = guide.partition(f"#### `{variant}`")[2].partition("\n#### ")[0]
        backs = re.findall(r"^`([^`]+)`, back:\n\n```html\n(.*?)\n```$", section, re.M | re.S)
        printed = from_markdown(run("reference-setup", *OPTIONS[variant]))["tmpls"]
        assert backs == [(template["name"], template["afmt"]) for template in printed]


@pytest.mark.parametrize("form", ["md", "json"])
def test_out_writes_the_printed_bytes_once(tmp_path: Path, form: str) -> None:
    printed = CliRunner().invoke(app, ["reference-setup", "--format", form]).stdout_bytes
    assert printed.endswith(b"\n") and not printed.endswith(b"\n\n") and b"\r" not in printed
    target = tmp_path / f"setup.{form}"
    assert str(target) in run("reference-setup", "--format", form, "--out", target)
    assert target.read_bytes() == printed
    assert [path.name for path in tmp_path.iterdir()] == [target.name]


def test_out_never_replaces_a_file_or_takes_the_place_of_deck_state(tmp_path: Path) -> None:
    streams = tmp_path / "profile.json.streams"
    (streams / "0123").mkdir(parents=True)
    (tmp_path / "link").symlink_to(streams)
    (tmp_path / "later.md").symlink_to(tmp_path / "deck.csv.claims.json")
    kept = [tmp_path / "deck.csv", tmp_path / "deck.csv.latinitas-cards.json", streams / "0123/stream.json"]
    for path in kept:
        path.write_text("keep")
    absent = [
        tmp_path / "new.csv.claims.json",
        tmp_path / "new.csv.claims.json.lock",
        tmp_path / f"new.csv.claims.json.{'0' * 64}.json",
        tmp_path / "new.csv.CLAIMS.json",  # The deck's own file on a disk that ignores case.
        tmp_path / f"New.CSV.Claims.JSON.{'0' * 64}.json",
        tmp_path / "New.STREAMS",
        tmp_path / "New.STREAMS/setup.md",
        tmp_path / "new.csv.Latinitas-Cards.JSON.LOCK",
        tmp_path / "new.csv.latinitas.json",
        tmp_path / "new.csv.latinitas-cards.json",
        tmp_path / "new.csv.latinitas-nominal-cards.json",
        tmp_path / "new.json.streams",
        tmp_path / "later.md",
        tmp_path / "link/setup.md",
        streams / "setup.md",
    ]
    before = sorted(tmp_path.rglob("*"))
    for path in (*kept, *absent):
        message = run("reference-setup", "--out", path, exit_code=2)
        assert message.startswith("Error: ") and "folder" not in message, path
    assert sorted(tmp_path.rglob("*")) == before
    assert {path.read_text() for path in kept} == {"keep"}
    assert "missing does not exist" in run("reference-setup", "--out", tmp_path / "missing/setup.md", exit_code=2)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can open every folder")
def test_a_reported_failure_leaves_no_new_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "wx"
    folder.mkdir()
    folder.chmod(0o333)
    try:
        assert "Permission denied" in run("reference-setup", "--out", folder / "a.md", exit_code=2)
    finally:
        folder.chmod(0o755)
    assert not list(folder.iterdir())

    # The disk fails after the file has its name; the second time another program has taken that name.
    flush, taken = os.fsync, False

    def fail(descriptor: int) -> None:
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            return flush(descriptor)
        if taken:
            (folder / "a.md").unlink()
            (folder / "a.md").write_text("theirs")
        raise OSError("disk failure")

    monkeypatch.setattr(os, "fsync", fail)
    assert "disk failure" in run("reference-setup", "--out", folder / "a.md", exit_code=2)
    assert not list(folder.iterdir())
    taken = True
    assert "disk failure" in run("reference-setup", "--out", folder / "a.md", exit_code=2)
    assert [path.read_text() for path in folder.iterdir()] == ["theirs"]


# Comparing a supplied file ---------------------------------------------------------------------------


@contextmanager
def database_of(source: Path) -> Iterator[sqlite3.Connection]:
    """The database of a package, open for changes that are then stored in the package."""
    with zipfile.ZipFile(source) as archive:
        database = Path(archive.extract("collection.anki2", source.parent))
    with closing(sqlite3.connect(database)) as con, con:
        yield con
    with zipfile.ZipFile(source, "w") as archive:
        archive.write(database, "collection.anki2")
    database.unlink()


def add(folder: Path, *models: Model) -> Path:
    """The package of the skip report with further note types, and a profile that reads only its own notes."""
    source, _ = package(folder, [("n1", "Verb", "amāre", "amāre, amō, amāvī, amātum")], profile(**GUID))
    with database_of(source) as con:
        (stored,) = con.execute("SELECT models FROM col").fetchone()
        every = json.loads(stored) | {str(100 + index): model for index, model in enumerate(models)}
        con.execute("UPDATE col SET models = ?", (json.dumps(every),))
    return source


def report(text: str) -> str:
    """The comparison in the output of a command: its heading and the indented lines after it."""
    lines = text.splitlines()
    (start,) = [index for index, line in enumerate(lines) if line.startswith("Latinitas note types in ")]
    end = next((i for i in range(start + 1, len(lines)) if not re.match("  +[^ ]", lines[i])), len(lines))
    return "\n".join(lines[start:end])


def run_advised(text: str, source: Path) -> list[str]:
    """The output of every command in the text, run as printed on a file that the learner puts in."""
    commands = re.findall(r"`(?:uv run --with anki==\S+ )?latinitas-cards ([^`]+)`", text)
    return [run(*(source if part == "FILE" else part for part in command.split())) for command in commands]


def findings(source: Path) -> list[str]:
    """What both commands say about a file, one text for each note type; they must agree and change nothing."""
    before = {path: path.read_bytes() for path in source.parent.iterdir() if path.is_file()}
    inspected = report(run("inspect", "--input", source))
    options = ("--input", source, "--profile", source.parent / "profile.json")
    assert report(run("preview", *options)) == inspected
    assert {path: path.read_bytes() for path in source.parent.iterdir() if path.is_file()} == before
    heading, _, rest = inspected.partition("\n")
    assert source.name in heading and "not the note types installed in your Anki" in heading
    return re.split(r"\n(?=  \S)", rest)


def test_every_published_css_is_known_by_the_released_text() -> None:
    texts = {**OLD_CSS, f"v{REFERENCE_STYLE_VERSION}": REFERENCE_CARD_CSS}
    digests = {name.removeprefix("v"): hashlib.sha256(css.encode()).hexdigest() for name, css in texts.items()}
    assert digests == PUBLISHED_CSS_SHA256
    assert digests == {entry["version"]: entry["sha256"] for entry in CONTRACT["css_versions"]}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_an_older_published_css_is_named_with_the_way_to_the_current_one(
    tmp_path: Path, version: str, layout: str
) -> None:
    (found,) = findings(add(tmp_path, model(layout, "disclosure-de-1", OLD_CSS[version])))
    assert "recognized_old" in found and f"version {version[1:]}" in found and "version 4" in found
    assert "back up your collection" in found and "finish every pending plan first" in found
    assert "save the old text" in found
    assert found.index("the printed one") < found.index("capture your collection again and adopt it into a new journal")
    assert "reference-setup" in found and ("--layout nominal" in found) == (layout == "nominal")


def test_line_ends_do_not_matter_but_any_other_css_is_custom(tmp_path: Path) -> None:
    for css, result in (
        (REFERENCE_CARD_CSS.replace("\n", "\r\n") + "\r\n\r\n", "current"),
        (REFERENCE_CARD_CSS.rstrip("\n"), "current"),
        (OLD_CSS["v3"].replace("\n", "\r\n") + "\n\n", "recognized_old"),
        (REFERENCE_CARD_CSS + "\n.card { color: red; }\n", "custom_or_unknown"),
        ("\n" + REFERENCE_CARD_CSS, "custom_or_unknown"),
        ("", "custom_or_unknown"),
    ):
        (found,) = findings(add(tmp_path, model(css=css)))
        assert f": {result}." in found, (css[-30:], found)
        if result == "custom_or_unknown":
            assert "leave it as it is" in found
            assert "older" not in found and "replace" not in found and "paste" not in found


def changed(part: str) -> Model:
    note_type = model(css=OLD_CSS["v3"], name="My verbs" if part == "field order" else VERBS)
    fields, templates = note_type["flds"], note_type["tmpls"]
    if part == "own field":
        fields.append({"name": "My field"})
    elif part == "field order":
        fields[1], fields[2] = fields[2], fields[1]
    elif part == "card name":
        templates[3]["name"] = "Mine"
    elif part == "card order":
        templates[0], templates[1] = templates[1], templates[0]
    elif part == "missing card":
        templates.pop()
    elif part == "front":
        templates[2]["qfmt"] += " "
    elif part == "back":
        templates[4]["afmt"] = "{{CompletionSupineAnswer}}"
    else:
        templates[9]["afmt"] = REFERENCE_BACK_VARIANTS["disclosure-de-1"][9]
    return note_type


@pytest.mark.parametrize(
    ("part", "named"),
    [
        ("own field", "the fields"),
        ("field order", "the fields"),
        ("card name", "the names or the order of the card templates"),
        ("card order", "the names or the order of the card templates"),
        ("missing card", "the names or the order of the card templates"),
        ("front", 'the front of "Completion Perfect"'),
        ("back", 'the back of "Completion Supine"'),
        ("mixed backs", 'the back of "Recognition Supine"'),
    ],
)
def test_other_templates_are_named_and_their_css_is_not_judged(tmp_path: Path, part: str, named: str) -> None:
    (found,) = findings(add(tmp_path, changed(part)))
    assert "templates_differ" in found and named in found
    # The styling of these note types is an older one, which must not be mentioned.
    assert "version" not in found and "older" not in found and "styling was not compared" in found
    assert ("keep them" in found, "Do not import" in found) == (part == "back", "back" not in part)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_an_unfinished_switch_between_published_backs_can_be_finished(tmp_path: Path, layout: str) -> None:
    backs = LAYOUTS[layout][2]
    note_type = model(layout, "disclosure-de-1")
    for index in (1, 4, 7):
        note_type["tmpls"][index]["afmt"] = backs["inline-1"][index]
    (found,) = findings(add(tmp_path, note_type))
    assert "templates_differ" in found and "mixed from 2 published sets" in found
    # In the order of the published sets, whichever has more backs.
    assert "3 from `inline-1` (meaning shown at once)" in found
    assert f", {len(note_type['tmpls']) - 3} from `disclosure-de-1` (meaning behind a control)" in found
    assert "the backs that you had when you made it" in found and "adopt it into a new journal" in found
    assert "keep them" not in found and "disclosure-en-1" not in found
    # Either set can be the one that the learner wants.
    printed = [[t["afmt"] for t in from_markdown(text)["tmpls"]] for text in run_advised(found, tmp_path)]
    assert printed == [list(backs["inline-1"]), list(backs["disclosure-de-1"])]

    # A published back on another card, or one own back, is not an unfinished switch.
    for back in (backs["inline-1"][2], "{{Meaning}}"):
        note_type["tmpls"][1]["afmt"] = back
        (found,) = findings(add(tmp_path, note_type))
        assert "templates_differ" in found and "mixed" not in found and "keep them" in found


@pytest.mark.parametrize("variant", OPTIONS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_advised_command_prints_the_backs_to_compare_with(tmp_path: Path, layout: str, variant: str) -> None:
    note_type = model(layout, variant)
    note_type["tmpls"][1]["afmt"] += " "
    (found,) = findings(add(tmp_path, note_type))
    advised = re.search(r"`latinitas-cards ([^`]+)`", found)
    assert advised
    printed = from_markdown(run(*advised[1].split()))["tmpls"]
    assert sum(ours != theirs for ours, theirs in zip(note_type["tmpls"], printed, strict=True)) == 1
    for template in note_type["tmpls"]:  # No back is a published one any more.
        template["afmt"] = template["afmt"].replace("</summary>", ":</summary>") + " "
    (found,) = findings(add(tmp_path, note_type))
    assert advised[0] in found


def test_each_reference_note_type_gets_its_own_result_and_others_none(tmp_path: Path) -> None:
    nouns = model("nominal", name=NOUNS)
    phrases = {
        "name": VERBS,  # The phrase export names its note type as the profile does.
        "flds": [{"name": field} for field in PHRASE_LAYOUT_FIELDS],
        "tmpls": [
            {"ord": t.slot.ordinal, "name": t.slot.template_name, "qfmt": t.front, "afmt": t.back}
            for t in PHRASE_LAYOUT
        ],
        "css": OLD_CSS["v2"],
    }
    found = findings(
        add(
            tmp_path,
            model("nominal", "disclosure-en-1", name="Meine \x1b[31mNomen"),
            model(css=OLD_CSS["v1"], name="Verben"),
            {**nouns, "flds": [*nouns["flds"], {"name": "My field"}]},
            model(css="mine", name="Other verbs"),
            phrases,
        )
    )
    assert [re.search(r"\): (\w+)\.", text)[1] for text in found] == [  # type: ignore[index]
        "current",
        "recognized_old",
        "templates_differ",
        "custom_or_unknown",
    ]
    assert "Meine \\x1b[31mNomen" in found[0] and "(noun and adjective cards)" in found[0]
    assert '"Verben" (verb cards)' in found[1]


def test_a_file_without_a_reference_note_type_says_so(tmp_path: Path) -> None:
    (found,) = findings(add(tmp_path))
    # It stands above the error when ``preview`` cannot read a source deck in the newer format.
    assert "not_present" in found and "If `preview` cannot read the deck" in found


def test_what_cannot_be_compared_is_unavailable_with_the_reason(tmp_path: Path) -> None:
    source = add(tmp_path, {**model(), "tmpls": None}, model("nominal", name=NOUNS))
    damaged, whole = findings(source)
    assert VERBS in damaged and "unavailable" in damaged and "current" in whole
    no_back = model()
    no_back["tmpls"][0]["afmt"] = None
    damaged, whole = findings(add(tmp_path, no_back, model("nominal", name=NOUNS)))
    assert "unavailable" in damaged and "current" in whole
    # A note type without a name or fields does not hide the others.
    (found,) = findings(add(tmp_path, {}, model()))
    assert "current" in found

    with database_of(source) as con:
        con.execute("UPDATE col SET models = '[]'")
    assert "unavailable" in report(run("inspect", "--input", source))

    table = tmp_path / "deck.csv"
    table.write_text('ID,Latein,Konstruktion_Hinweise,Deutsch\n1,amāre,"amāre, amō, amāvī, amātum",lieben\n')
    (found,) = findings(table)
    assert "unavailable" in found and "CSV" in found and "not the source deck" in found
    (advised,) = run_advised(found, add(tmp_path, model()))
    assert "current" in report(advised)

    source.write_bytes(source.read_bytes()[:200])
    inspected = CliRunner().invoke(app, ["inspect", "--input", str(source)])
    options = ["preview", "--input", str(source), "--profile", str(tmp_path / "profile.json")]
    previewed = CliRunner().invoke(app, options)
    # Neither command can read this file, so both fail as before, after the same reason.
    assert (inspected.exit_code, previewed.exit_code) == (1, 2)
    assert report(inspected.stdout) == report(previewed.stdout)
    assert "unavailable" in report(inspected.stdout)
    machine = CliRunner().invoke(app, [*options, "--json"])
    assert (machine.exit_code, machine.stdout) == (2, "")
    # The comparison explains nothing about an error that is not in the package.
    (tmp_path / "profile.json").write_text("{}")
    assert CliRunner().invoke(app, options).stdout == ""


def test_neither_a_full_disk_nor_an_endless_query_stops_a_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = add(tmp_path, model())
    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))
        (found,) = reference_comparison.compare_reference_note_types(source)
    assert found.result == "unavailable" and "No such file or directory" in found.explanation

    with database_of(source) as con:
        con.executescript(
            "ALTER TABLE col RENAME TO stored;"
            "CREATE VIEW col AS WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 1000000)"
            " SELECT i AS id, models FROM n, stored;"
        )
    monkeypatch.setattr(reference_comparison, "_MAX_SECONDS", 0, raising=False)
    (found,) = reference_comparison.compare_reference_note_types(source)
    assert found.result == "unavailable"


def newer(folder: Path, models: Mapping[str, Sequence[str]]) -> Path:
    """A package in Anki's newer format, whose templates and styling only the ``anki`` package can decode."""
    source = add(folder)
    with database_of(source) as con:
        con.create_collation("unicase", lambda left, right: (left > right) - (left < right))
        con.executescript(
            "UPDATE col SET models = '';"
            "CREATE TABLE notetypes (id INTEGER PRIMARY KEY, name TEXT COLLATE unicase, config BLOB);"
            "CREATE TABLE fields (ntid INTEGER, ord INTEGER, name TEXT COLLATE unicase, PRIMARY KEY (ntid, ord))"
            " WITHOUT ROWID;"
            "CREATE UNIQUE INDEX idx_fields_name_ntid ON fields (name, ntid);"
            "CREATE TABLE templates (ntid INTEGER, ord INTEGER, name TEXT COLLATE unicase, config BLOB);"
        )
        known = {"Vokabel": ("Latein", "Konstruktion_Hinweise", "Deutsch"), **models}
        for number, (name, fields) in enumerate(known.items(), start=1):
            con.execute("INSERT INTO notetypes VALUES (?, ?, X'')", (number, name))
            con.executemany("INSERT INTO fields VALUES (?, ?, ?)", [(number, i, f) for i, f in enumerate(fields)])
    return source


def test_a_newer_package_needs_the_anki_package_only_for_a_reference_note_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(destination_capture, "DECODER_VERSION", "0")  # Whatever is installed does not fit.
    for models, result in (({}, "not_present"), ({VERBS: REFERENCE_NOTE_TYPE_FIELDS}, "unavailable")):
        source = newer(tmp_path, models)
        inspected = report(run("inspect", "--input", source))
        assert result in inspected
    assert [report(text) for text in run_advised(inspected, source)] == [inspected]
    assert "Support older Anki versions" in inspected and "--with anki==" in inspected


def test_a_newer_package_without_or_with_a_damaged_note_type_stops_nothing(tmp_path: Path) -> None:
    source = newer(tmp_path, {VERBS: REFERENCE_NOTE_TYPE_FIELDS})
    with database_of(source) as con:
        con.execute("UPDATE notetypes SET name = X'FF00' WHERE id = 2")
    assert "unavailable" in report(run("inspect", "--input", source))
    # Anki leaves note types without notes out of a deck export, so none may be left.
    with database_of(source) as con:
        con.execute("DELETE FROM notetypes")
    found = report(run("inspect", "--input", source))
    assert "not_present" in found and ".colpkg" in found


def test_a_newer_package_is_compared_when_the_anki_package_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stand-in reads JSON; the real decoder needs the optional package, which CI does not install.
    monkeypatch.setattr(reference_comparison, "version", lambda _: destination_capture.DECODER_VERSION)
    monkeypatch.setattr(destination_capture, "_decode", lambda *values: SimpleNamespace(**json.loads(values[2])))
    source = newer(tmp_path, {VERBS: REFERENCE_NOTE_TYPE_FIELDS})
    note_type = model(css=OLD_CSS["v2"])
    with database_of(source) as con:
        con.execute("UPDATE notetypes SET config = ? WHERE id = 2", (json.dumps({"css": note_type["css"]}).encode(),))
        for t in note_type["tmpls"]:
            config = json.dumps({"q_format": t["qfmt"], "a_format": t["afmt"]}).encode()
            con.execute("INSERT INTO templates VALUES (2, ?, ?, ?)", (t["ord"], t["name"], config))
    with zipfile.ZipFile(source) as archive:
        database = archive.read("collection.anki2")
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("collection.anki21b", zstandard.ZstdCompressor().compress(database))
    assert "recognized_old" in report(run("inspect", "--input", source))
    monkeypatch.setattr(reference_comparison, "_MAX_DATABASE_BYTES", len(database) - 1)
    assert "too large" in report(run("inspect", "--input", source))
