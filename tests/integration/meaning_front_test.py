"""Hiding the source meaning on completion and recognition fronts, through preview and generate."""

import csv
import json
import re
from pathlib import Path

import click
import pytest
from typer.testing import CliRunner

from latinitas_cards.cards import TEMPLATE_REGISTRY
from latinitas_cards.cli import app
from latinitas_cards.html_text import generated_html_to_text
from latinitas_cards.profile import DeckProfile

CONTRACT = Path(__file__).parents[2] / "docs/examples/v0.5.1-contracts"
runner = CliRunner()


def command(name: str, directory: Path, *options: str) -> str:
    paths = ("--input", str(directory / "source.csv"), "--profile", str(directory / "profile.json"))
    result = runner.invoke(app, [name, *paths, *options])
    assert result.exit_code == 0, result.output
    return result.stdout


def generate(directory: Path, *options: str) -> dict[str, dict[str, str]]:
    output = directory / "cards.csv"
    command("generate", directory, "--output", str(output), *options)
    lines = output.read_text().splitlines()
    columns = next(line.removeprefix("#columns:") for line in lines if line.startswith("#columns:")).split(",")
    rows = csv.DictReader((line for line in lines if not line.startswith("#")), fieldnames=columns)
    return {row["Lemma"]: row for row in rows}


def write(directory: Path, language: str = "de", meaning_front: str = "show") -> None:
    (directory / "source.csv").write_text(
        "ID,Latein,Konstruktion_Hinweise,Deutsch\n"
        'n1,dare,"dare, dō, dedī, datum","geben & <b>schenken</b>"\n'
        'n2,legere,"legere, legō, lēgī, lēctum",\n'
    )
    base = json.loads((CONTRACT / "profile-settings.json").read_text())["base"]
    presentation = {"version": 1, "meaning_front": meaning_front}
    DeckProfile.from_mapping({**base, "language_tag": language, "presentation": presentation}).save(
        directory / "profile.json"
    )


@pytest.mark.parametrize("language", ["de", "en"])
def test_hidden_meaning_leaves_no_trace_on_the_front_and_changes_nothing_else(tmp_path: Path, language: str) -> None:
    write(tmp_path, language)
    generate(tmp_path, "--approve-scope")
    # The note also carries the reviewed claims with their profile, which must not change.
    reviewed = [str(tmp_path / "source.csv"), "--profile", str(tmp_path / "profile.json"), "--json"]
    listed = json.loads(runner.invoke(app, ["claims", "list", *reviewed]).stdout)["claims"]
    participle = next(c for c in listed if c["form"] == "datum" and c["kind"] == "label")["fingerprint"]
    decision = ["--fingerprint", participle, "--status", "accepted", "--reviewer", "Reviewer", "--reason", "Checked"]
    assert runner.invoke(app, ["claims", "record", *reviewed, *decision]).exit_code == 0
    shown = generate(tmp_path)
    checkpoint = tmp_path / "source.csv.latinitas-cards.json"
    exported = json.loads(checkpoint.read_text())
    write(tmp_path, language, "hide")
    # The export runs against the checkpoint of the first one, without a new approval.
    hidden = generate(tmp_path)
    current = json.loads(checkpoint.read_text())
    assert exported.pop("export_fingerprint") != current.pop("export_fingerprint")
    assert current == exported

    # This digest of the saved profile covers the new setting, also on a note without a meaning.
    for note in ("dare", "legere"):
        assert shown[note].pop("Profile") != hidden[note].pop("Profile")
    assert shown["legere"] == hidden["legere"]
    before, after = shown["dare"], hidden["dare"]
    prompts = [slot.prompt_field for slot in TEMPLATE_REGISTRY if before[slot.enabled_field]]
    assert len(prompts) == 8
    assert {name for name in before if before[name] != after[name]} == set(prompts)
    assert after["Meaning"] == "geben &amp; schenken"
    for name in prompts:
        # Exactly the meaning line is gone; no empty line, attribute or element takes its place.
        assert before[name] == after[name] + "<br>" + after["Meaning"]
        assert not re.search("geben|schenken|meaning|bedeutung|aria-|title=|hidden", after[name], re.IGNORECASE)


def test_front_lines_match_the_contract(tmp_path: Path) -> None:
    case = json.loads((CONTRACT / "presentation-cases.json").read_text())["meaning_front"]
    slot = next(slot for slot in TEMPLATE_REGISTRY if slot.semantic_key == case["slot"])
    write(tmp_path)
    source = tmp_path / "source.csv"
    source.write_text(source.read_text().replace("geben & <b>schenken</b>", case["meaning"]))
    for value, options in (("show", ("--approve-scope",)), ("hide", ("--meaning-front", "hide"))):
        prompt = generate(tmp_path, *options)["dare"][slot.prompt_field]
        assert generated_html_to_text(prompt).split("\n") == case[value]


def test_command_option_wins_over_the_saved_profile_and_preview_names_the_source(tmp_path: Path) -> None:
    write(tmp_path)
    generate(tmp_path, "--approve-scope")
    label = "Meaning on completion/recognition fronts: "
    prompt = "CompletionInfinitivePrompt"
    for saved, options, value, origin in (
        ("show", (), "show", "default"),
        ("hide", (), "hide", "saved profile"),
        ("show", ("--meaning-front", "hide"), "hide", "command option"),
        ("hide", ("--meaning-front", "show"), "show", "command option"),
        ("hide", ("--meaning-front", "hide"), "hide", "command option"),
    ):
        write(tmp_path, meaning_front=saved)
        profile = (tmp_path / "profile.json").read_bytes()
        preview = command("preview", tmp_path, *options)
        assert f"{label}{value}; source: {origin}\n" in preview
        assert ("schenken" in generate(tmp_path, *options)["dare"][prompt]) is (value == "show")
        assert command("generate", tmp_path, "--output", str(tmp_path / "again.csv"), *options).startswith(preview)
        assert (tmp_path / "profile.json").read_bytes() == profile
        # The stored meaning stays visible to whoever reviews the preview.
        assert "Meaning: geben &amp; schenken" in preview


@pytest.mark.parametrize("name", ["preview", "generate"])
def test_meaning_front_rejects_unknown_values_and_needs_a_profile(tmp_path: Path, name: str) -> None:
    write(tmp_path)
    output = ("--output", str(tmp_path / "out.csv")) if name == "generate" else ()
    source, deck = str(tmp_path / "source.csv"), str(tmp_path / "profile.json")
    unknown = runner.invoke(app, [name, "--input", source, "--profile", deck, "--meaning-front", "maybe", *output])
    assert unknown.exit_code == 2 and "meaning_front" in unknown.output
    alone = runner.invoke(app, [name, "--input", source, "--meaning-front", "hide", *output])
    assert alone.exit_code == 2 and "require --profile" in click.unstyle(alone.output)
    assert not (tmp_path / "out.csv").exists()
