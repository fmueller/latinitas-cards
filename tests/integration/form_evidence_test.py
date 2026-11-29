"""Source-supported component and context diagnostics, never whole-card approval."""

import json
from pathlib import Path

import pytest
from grammar_pipeline_test import call, fixture, rebind, write

from latinitas_cards.pipeline_consumers import Analysis, FormObjective, current_cards, load_run
from latinitas_cards.pipeline_profile import PipelineProfile


@pytest.mark.parametrize("entry,ending", [("v", "mus"), ("n", "rum")])
def test_named_source_stem_reconstruction(tmp_path: Path, entry: str, ending: str) -> None:
    profile, objectives, _ = fixture(tmp_path)
    data = json.loads((tmp_path / "inputs.json").read_text())
    noun = data["entries"][1]
    noun["forms"] = [{**f, "text": f["text"].replace("puell", "port")} for f in noun["forms"]]
    (tmp_path / "deck.csv").write_text((tmp_path / "deck.csv").read_text().replace("puell", "port"))
    rebind(profile, data)
    raw = json.loads(objectives.read_text())
    objective = next(f for f in raw["forms"] if f["entry"] == entry)
    objective["target"]["number"] = "plural"
    if entry == "n":
        objective["target"]["case"] = "genitive"
    else:
        objective["target"]["person"] = "1"
    raw["forms"] = [objective]
    raw["phrases"] = []
    write(objectives, raw)
    output = tmp_path / "workflow"
    report = call("run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(output))
    root = output / "run"
    cards, _ = current_cards(profile, PipelineProfile.read_json(profile.read_bytes()), load_run(root).objectives, root)
    card = next(c for c in cards if isinstance(c.objective, FormObjective) and c.objective.entry == entry)
    analysis = Analysis.read_json(card.analysis_path.read_bytes())
    stem = next(a for a in analysis.assertions if a.id == "stem")
    value = json.loads(stem.value)
    assert value == {
        "convention": "bennett-present-stem/1" if entry == "v" else "bennett-declensional-stem/1",
        "components": [
            {"role": "stem", "text": "amā" if entry == "v" else "portā"},
            {"role": "personal-ending" if entry == "v" else "case-ending", "text": ending},
        ],
        "operation": "concatenation",
        "surface": "amāmus" if entry == "v" else "portārum",
    }
    checks = {c.id: c for c in analysis.checks}
    assert checks["target"].result == checks["stem"].result == "pass"
    assert all(c.result != "pass" for c in analysis.checks if c.id not in ("target", "stem"))
    assert any("sha256:" in e.version for e in checks["stem"].evidence)
    assert report["file_export"]["exported"] == 0


@pytest.mark.parametrize(
    "recipe,context",
    [
        ("ppp_recognition", "amātus es"),
        ("ppp_recognition", "amātus est"),
        ("form_cloze", "____ es"),
        ("adjective_declension", ""),
    ],
)
def test_contextual_rule_only_recipes_make_no_calls(tmp_path: Path, recipe: str, context: str) -> None:
    from grammar_pipeline_test import configure_pipeline_http, synthetic_pipeline_http

    profile, objectives = context_fixture(tmp_path, recipe, context)
    if recipe == "adjective_declension":
        raw = json.loads(objectives.read_text())
        raw["forms"][0]["target"] = dict(case="accusative", number="plural", gender="feminine")
        write(objectives, raw)
    with synthetic_pipeline_http() as (url, sent, _):
        configure_pipeline_http(profile, url)
        settings = json.loads(profile.read_text())
        settings["selection"]["entries"] = ["p"]
        write(profile, settings)
        report = call(
            "run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(tmp_path / "workflow")
        )
    # Rules own the form, its context and the cue: these recipes need no model addition.
    assert sent == [] and report["provider_calls"] == []
    assert [r["reason"] for r in report["stages"]["propose"]] == ["rule_only_no_model_additions"]
    assert report["file_export"]["exported"] == 0


def context_fixture(tmp_path: Path, recipe: str, context: str) -> tuple[Path, Path]:
    profile, objectives, _ = fixture(tmp_path, language="en", preset=None)
    settings = json.loads(profile.read_text())
    settings["recipes"] = [recipe]
    settings["recipe_overrides"] = {
        "include": [recipe],
        "exclude": ["form_translation", "ppp_translation", "phrase_translation"],
    }
    write(profile, settings)
    raw = json.loads(objectives.read_text())
    template = raw["forms"][0]
    raw["forms"] = [{**template, "entry": "p", "form": "ppp", "anchors": [], "recipe": recipe, "context": context}]
    raw["phrases"] = []
    write(objectives, raw)
    return profile, objectives


@pytest.mark.parametrize("recipe", ["ppp_recognition", "form_cloze"])
@pytest.mark.parametrize(
    "surface,auxiliary,person,number",
    [
        ("amātus", "sum", "1", "singular"),
        ("amātus", "es", "2", "singular"),
        ("amātus", "est", "3", "singular"),
        ("amātī", "sumus", "1", "plural"),
        ("amātī", "estis", "2", "plural"),
        ("amātī", "sunt", "3", "plural"),
    ],
)
def test_attested_contextual_ppp_diagnostic(
    tmp_path: Path, recipe: str, surface: str, auxiliary: str, person: str, number: str
) -> None:
    context = ("____" if recipe == "form_cloze" else surface) + " " + auxiliary
    profile, objectives = context_fixture(tmp_path, recipe, context)
    data = json.loads((tmp_path / "inputs.json").read_text())
    data["entries"][3]["forms"][0].update(text=surface)
    data["entries"][3]["forms"][0]["features"]["number"] = number
    if number == "plural":
        (tmp_path / "deck.csv").write_text((tmp_path / "deck.csv").read_text().replace("amātus", "amātī"))
    rebind(profile, data)
    output = tmp_path / "workflow"
    report = call("run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(output))
    root = output / "run"
    cards, skipped = current_cards(
        profile, PipelineProfile.read_json(profile.read_bytes()), load_run(root).objectives, root
    )
    assert not [s for s in skipped if "work_id" in s]
    card = next(c for c in cards if isinstance(c.objective, FormObjective) and c.objective.entry == "p")
    analysis = Analysis.read_json(card.analysis_path.read_bytes())
    target = next(a for a in analysis.assertions if a.id == "target")
    value = json.loads(target.value)
    assert value["surface"] == surface and value["context"] == context
    assert value["features"] == {
        "case": "nominative",
        "number": number,
        "gender": "masculine",
        "tense": "perfect",
        "voice": "passive",
        "person": None,
        "mood": None,
    }
    check = next(c for c in analysis.checks if c.id == "target")
    assert check.result == "pass"
    assert {c.id for c in analysis.checks} == {a.id for a in analysis.assertions}
    assert all(c.result != "pass" for c in analysis.checks if c.id != "target")
    assert context in card.prompt
    context_proof = next(e for e in check.evidence if e.source == "attested-context-binding")
    proof = json.loads(context_proof.text)
    assert proof["context"] == surface + " " + auxiliary and proof["target_span"] == [0, len(surface)]
    assert proof["auxiliary"]["surface"] == auxiliary and proof["auxiliary"]["person"] == person
    assert {int(e.reference.rsplit("sect", 1)[1].split("/")[0]) for e in check.evidence if "#sect" in e.reference} >= {
        63,
        95,
        100,
        101,
        102,
        166,
        233,
        234,
        254,
    }
    assert proof["nominal_basis"] == {
        "classification": "adjective-form",
        "construction": "subject-agreement",
        "case": "nominative",
        "gender": "masculine",
        "number": number,
        "paradigm_exemplar": "bonus" if number == "singular" else "bonī",
        "rules": ["95", "166", "233.3", "234", "254.1", "254.2"],
    }
    assert report["file_export"]["exported"] == 0
    assert call("export", "--run", str(root), "--output", str(tmp_path / "denied.csv"))["exported"] == 0


@pytest.mark.parametrize(
    "control",
    [
        "isolated",
        "number",
        "case",
        "voice",
        "unknown-context",
        "contradictory-context",
        "wrong-lemma",
        "supine",
        "supine-as-ppp",
        "missing-resource",
        "tampered-resource",
    ],
)
def test_context_cannot_be_self_certified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: str) -> None:
    from latinitas_cards import latin_library

    context = {"isolated": "", "unknown-context": "amātus vidētur", "contradictory-context": "amātus sunt"}.get(
        control, "amātus es"
    )
    profile, objectives = context_fixture(tmp_path, "ppp_recognition", context)
    data = json.loads((tmp_path / "inputs.json").read_text())
    form = data["entries"][3]["forms"][0]
    if control == "number":
        form["features"]["number"] = "plural"
    elif control == "case":
        form["features"]["case"] = "vocative"
    elif control == "voice":
        form["features"]["voice"] = "active"
    elif control == "supine":
        form["source_role"] = "supine"
    elif control == "supine-as-ppp":
        form["text"] = "amātum"
        (tmp_path / "deck.csv").write_text((tmp_path / "deck.csv").read_text().replace("amātus", "amātum"))
        raw = json.loads(objectives.read_text())
        raw["forms"][0]["context"] = "amātum es"
        write(objectives, raw)
    elif control == "wrong-lemma":
        (tmp_path / "deck.csv").write_text((tmp_path / "deck.csv").read_text().replace(",amō,", ",moneō,"))
    rebind(profile, data)
    if control in ("missing-resource", "tampered-resource"):
        reference = tmp_path / "missing.html"
        if control == "tampered-resource":
            reference.write_bytes(latin_library.BENNETT_PATH.read_bytes().replace(b"sumus", b"sunt "))
        monkeypatch.setattr(latin_library, "BENNETT_PATH", reference)
    output = tmp_path / "workflow"
    report = call("run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(output))
    root = output / "run"
    cards, skipped = current_cards(
        profile, PipelineProfile.read_json(profile.read_bytes()), load_run(root).objectives, root
    )
    if control in ("voice", "supine"):
        assert not cards and any("PPP" in str(s["reason"]) for s in skipped)
    else:
        assert len(cards) == 1
    assert all(
        next(c for c in Analysis.read_json(card.analysis_path.read_bytes()).checks if c.id == "target").result != "pass"
        for card in cards
    )
    assert report["file_export"]["exported"] == 0
