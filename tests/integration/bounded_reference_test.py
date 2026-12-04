"""Finite public reference adoption; synthetic sources confer no learning authority."""

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from cltk_fakes import FakeRunner, install_v2, pinned_versions, synthetic_resources, token
from grammar_pipeline_test import call, install_synthetic, rebind, write
from production_presentation_test import production_fixture

from latinitas_cards.acceptance import check_envelope
from latinitas_cards.acceptance_records import canonical, digest
from latinitas_cards.cltk_configuration import build_configuration
from latinitas_cards.cltk_execution import CLTKAnalysisV2, ComparisonV2
from latinitas_cards.cltk_library import CLTKLatinLibrary, ComparedReading, Token, WorkerResult
from latinitas_cards.cltk_resolution import ResolutionV2, applicable_references, bound, report, resolve
from latinitas_cards.phrase_inputs import Features
from latinitas_cards.pipeline_consumers import (
    Analysis,
    current_cards,
    load_run,
    load_source,
    rule_checks,
    source_claims,
    source_role_target,
)
from latinitas_cards.production_evidence import evidence_view


def bounded_fixture(root: Path, lemma: str, *, presentation: str = "answer-only") -> tuple[Path, Path]:
    verb = lemma in ("amāre", "laudāre")
    recipe = "verb_production" if verb else "noun_declension"
    profile, objectives = production_fixture(root, presentation, recipe)
    inputs = json.loads((root / "inputs.json").read_bytes())
    entry = next(e for e in inputs["entries"] if e["identity"] == ("v" if verb else "n"))
    original = "am" if verb else "puell"
    stem = lemma[:-3] if verb else lemma[:-1]
    for form in entry["forms"]:
        form["text"] = form["text"].replace(original, stem)
    entry["forms"] = entry["forms"][:2]
    inputs["entries"] = [entry]
    rows = list(csv.reader((root / "deck.csv").open()))
    row = next(r for r in rows[1:] if r[0] == entry["identity"])
    row[1], row[2] = lemma, row[2].replace(original, stem)
    with (root / "deck.csv").open("w") as stream:
        csv.writer(stream).writerows([("ID", "Latein", "Konstruktion_Hinweise", "Meaning"), row])
    deck = json.loads((root / "deck-profile.json").read_bytes())
    deck["fields"].update(lexical_entry_field="Latein", principal_parts_field="Konstruktion_Hinweise")
    write(root / "deck-profile.json", deck)
    manifest = json.loads((root / "deck.csv.latinitas.json").read_bytes())
    manifest["source_columns"] = ["ID", "Latein", "Konstruktion_Hinweise", "Meaning"]
    write(root / "deck.csv.latinitas.json", manifest)
    rebind(profile, inputs)
    settings = json.loads(profile.read_bytes())
    for item in settings["inputs"]:
        item["sha256"] = hashlib.sha256((root / item["path"]).read_bytes()).hexdigest()
    write(profile, settings)
    objective = json.loads(objectives.read_bytes())
    objective["forms"][0].update(anchors=["present", "infinitive"] if verb else ["nom", "gen"])
    if not verb:
        objective["forms"][0]["target"].update(number="plural")
    if lemma == "laudāre":
        objective["forms"][0]["target"].update(person="3", number="plural")
    write(objectives, objective)
    return profile, objectives


@pytest.mark.parametrize(
    "lemma,answer",
    [
        ("īnsula", "īnsulās"),
        ("domina", "dominās"),
        ("amīca", "amīcās"),
        ("via", "viās"),
        ("silva", "silvās"),
        ("puella", "puellās"),
        ("amāre", "amās"),
        ("laudāre", "laudant"),
    ],
)
def test_adopted_answer_only_cells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lemma: str, answer: str) -> None:
    profile, objectives = bounded_fixture(tmp_path, lemma)
    root = tmp_path / "run"
    call(
        "adapt",
        "--kind",
        "phrase-inputs",
        "--profile",
        str(profile),
        "--objectives",
        str(objectives),
        "--output",
        str(root),
    )
    saved = load_run(root)
    cards, skipped = current_cards(profile, saved.profile, saved.objectives, root)
    assert not skipped and len(cards) == 1
    card = cards[0]
    assert card.answer == answer
    checks = rule_checks(load_source(profile, saved.profile), card, root)
    assert [(c.id, c.result) for c in checks] == [("source", "pass"), ("target", "pass"), ("rendered", "pass")]
    for check in checks:
        assert {e.source for e in check.evidence} >= {"Wiktionary contributors", "confirmed-deck-mapping"}
    pinned_versions(monkeypatch)
    resources = synthetic_resources(tmp_path / "models")
    configuration = build_configuration(resources, "default")
    analyzer = CLTKAnalysisV2(
        configuration, resources, runner=FakeRunner(lambda text: (text, (token(text, 0, text, "ADV"),)), None)
    )
    target = json.loads(card.claims.assertions[1].value)
    comparison = analyzer.compare(
        answer,
        (
            ComparedReading(
                lemma=lemma,
                pos="verb" if lemma.endswith("āre") else "noun",
                features=Features.model_validate(target["features"]),
            ),
        ),
    )
    reader = card.claims.decisions[0].reader
    scope: dict[str, Any] = dict(
        binding=card.binding,
        versions=card.versions,
        cells=reader.cells,
        objective=card.objective,
        presentation_config=card.presentation_config,
    )
    resolution = resolve(comparison, card.claims.assertions, checks, configuration.checker_sha256, **scope)
    assert isinstance(resolution, ResolutionV2)
    assert resolution.status == "reference-resolved" and comparison.outcome == "disagreement"
    assert resolution.evidence_view.revision == "bounded-production-reference/1"
    assert resolution.evidence_view.binding_sha256 == digest(card.binding)
    assert bound((comparison.evidence(), resolution.evidence())) == ((comparison, resolution),)
    shown = report(
        (comparison.evidence(), resolution.evidence()), assertions=card.claims.assertions, checks=checks, **scope
    )
    assert shown is not None and shown.version == 1 and shown.comparisons[0].raw_outcome == "disagreement"
    wrong_view = resolution.model_copy(
        update={"evidence_view": resolution.evidence_view.model_copy(update={"binding_sha256": "0" * 64})}
    )
    retained = tuple(k for k in resolution.reference_commitments if "guidelines" not in k.evidence.reference)
    partial_resolution = resolution.model_copy(
        update={
            "reference_commitments": retained,
            "assertions": tuple(
                a.model_copy(
                    update={
                        "reference_sha256s": tuple(s for s in a.reference_sha256s if s in {k.sha256 for k in retained})
                    }
                )
                for a in resolution.assertions
            ),
        }
    )
    for forged in (wrong_view, partial_resolution):
        forged = ResolutionV2.read_json(canonical(forged))
        with pytest.raises(ValueError):
            report(
                (comparison.evidence(), forged.evidence()), assertions=card.claims.assertions, checks=checks, **scope
            )
    with pytest.raises(ValueError, match="trusted scope"):
        report((comparison.evidence(), resolution.evidence()))
    assert applicable_references(card.claims.assertions) == {}
    # Neither a stale proof envelope nor just one of the composite references suffices.
    partial = []
    for check, assertion in zip(checks, card.claims.assertions, strict=True):
        evidence = tuple(e for e in check.evidence if "guidelines" not in e.reference)
        partial.append(
            check.model_copy(
                update={
                    "evidence": evidence,
                    "input_sha256": digest(
                        check_envelope(
                            card.binding, card.versions, "rule", (assertion,), reference_constraints=evidence
                        )
                    ),
                }
            )
        )
    for bad in (
        tuple(c.model_copy(update={"input_sha256": "0" * 64}) for c in checks),
        tuple(partial),
    ):
        refused = resolve(comparison, card.claims.assertions, bad, configuration.checker_sha256, **scope)
        assert refused.status == "unresolved"


@pytest.mark.parametrize("lemma,wrong", [("via", "vīās"), ("laudāre", "laudānt")])
def test_quantity_features_role_and_cue_cannot_borrow_support(tmp_path: Path, lemma: str, wrong: str) -> None:
    profile, objectives = bounded_fixture(tmp_path, lemma)
    root = tmp_path / "run"
    call(
        "adapt",
        "--kind",
        "phrase-inputs",
        "--profile",
        str(profile),
        "--objectives",
        str(objectives),
        "--output",
        str(root),
    )
    saved = load_run(root)
    card = current_cards(profile, saved.profile, saved.objectives, root)[0][0]
    source = load_source(profile, saved.profile)
    reader = card.claims.decisions[0].reader
    view = evidence_view(
        card.binding, card.versions, card.claims.assertions, reader.cells, card.objective, card.presentation_config
    )
    assert all(c.result == "pass" for c in rule_checks(source, card, root))
    mutations: list[tuple[str, str, object]] = [
        ("target", "surface", wrong),
        ("target", "source_role", "present_1s"),
        ("source", "lemma", "vīa" if lemma == "via" else "laudō"),
        ("source", "cue", "different"),
        ("target", "features", Features(case="nominative", number="plural", gender="feminine").model_dump()),
    ]
    anchors = json.loads(card.claims.assertions[0].value)["anchors"]
    from latinitas_cards.production_evidence import production_cell

    original_source = json.loads(card.claims.assertions[0].value)
    target_features = Features.model_validate(json.loads(card.claims.assertions[1].value)["features"])
    assert production_cell(original_source, target_features, view) is not None
    required: tuple[tuple[int, str], ...] = (
        (0, "case"),
        (0, "number"),
        (0, "gender"),
        (1, "case"),
        (1, "number"),
        (1, "gender"),
    )
    if lemma == "laudāre":
        required = tuple((0, name) for name in ("person", "number", "tense", "mood", "voice"))
    for index, name in required:
        changed_anchors = json.loads(json.dumps(anchors))
        changed_anchors[index]["features"][name] = None
        assert production_cell({**original_source, "anchors": changed_anchors}, target_features, view) is None
    if lemma == "laudāre":
        for declared in ({}, {"tense": "present"}, {"voice": "active"}, {"tense": "present", "voice": "active"}):
            changed_anchors = json.loads(json.dumps(anchors))
            changed_anchors[1]["features"] = Features.model_validate(declared).model_dump()
            assert production_cell({**original_source, "anchors": changed_anchors}, target_features, view) is not None
    mutations.extend(
        [
            ("source", "anchors", list(reversed(anchors))),
            ("source", "anchors", [{**anchors[0], "role": "supine"}, anchors[1]]),
            ("source", "anchors", [{**anchors[0], "features": Features(tense="perfect").model_dump()}, anchors[1]]),
            ("source", "anchors", [{**anchors[0], "text": "vīa" if lemma == "via" else "laudo"}, anchors[1]]),
        ]
    )
    for name, field, value in mutations:
        assertions = tuple(
            a.model_copy(update={"value": canonical({**json.loads(a.value), field: value}).decode()})
            if a.id == name
            else a
            for a in card.claims.assertions
        )
        changed = replace(card, claims=replace(card.claims, assertions=assertions))
        assert next(c for c in rule_checks(source, changed, root) if c.id == name).result != "pass"
        assert applicable_references(assertions, view) == {}
    assert source_role_target(source, card.objective, card.versions) == (
        None,
        (),
        "generated_cell_requires_independent_applicability_evidence",
    )


def test_supported_details_and_shared_registry_keep_baseline_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from adaptive_preparation_test import phrase

    from latinitas_cards.adaptive_preparation import prepare
    from latinitas_cards.cltk_evidence import production_comparisons
    from latinitas_cards.form_evidence import attested_segmentation
    from latinitas_cards.latin_library import attested_paradigms
    from latinitas_cards.lexical_evidence import BennettLexicon
    from latinitas_cards.meaning_evidence import meaning_checks

    profile, objectives = bounded_fixture(tmp_path, "īnsula", presentation="supported-details")
    root = tmp_path / "run"
    call(
        "adapt",
        "--kind",
        "phrase-inputs",
        "--profile",
        str(profile),
        "--objectives",
        str(objectives),
        "--output",
        str(root),
    )
    saved = load_run(root)
    card = current_cards(profile, saved.profile, saved.objectives, root)[0][0]
    source = load_source(profile, saved.profile)
    assert {p.lemma for p in attested_paradigms()} == {"porta", "bonus", "amō"}
    assert attested_segmentation(
        "īnsula", "noun", "īnsulās", Features(case="accusative", number="plural", gender="feminine")
    ) == (None, ())
    checks = rule_checks(source, card, root)
    assert checks == rule_checks(source, replace(card, presentation_config=None), root)
    assert all(c.result == "not_applicable" for c in checks)
    assert [(c.id, c.objections) for c in checks] == [
        ("source", ("source_requires_lexical_and_sense_evidence",)),
        ("target", ("generated_cell_requires_independent_applicability_evidence",)),
        ("stem", ("segmentation_requires_convention_and_reconstruction_evidence",)),
        ("rendered", ("generated_cell_requires_independent_applicability_evidence",)),
    ]
    assert "portā" not in " ".join(a.value for a in card.claims.assertions)
    lexicon = BennettLexicon()
    assert lexicon.analyze("īnsula") == lexicon.analyze("īnsulās") == ()
    assert lexicon.senses("īnsula", "de") == ()
    translated = card.objective.model_copy(
        update={
            "recipe": "form_translation",
            "form": "nom",
            "anchors": (),
            "target": Features(case="nominative", number="singular", gender="feminine"),
            "translations": ("island",),
        }
    )
    translation_cards, skipped = current_cards(
        profile,
        saved.profile.model_copy(update={"recipes": ("form_translation",)}),
        saved.objectives.model_copy(update={"forms": (translated,)}),
        root,
    )
    assert not skipped
    translation = next(c for c in translation_cards if c.objective == translated)
    structural, _, reason = source_claims(source, translated, translation.versions, root)
    assert (structural, reason) == ({}, "missing_applicable_source_role_rule")
    assert meaning_checks(source, translation, translation.claims.assertions, structural)[0] == {}
    assert [(c.id, c.result, c.objections) for c in rule_checks(source, translation, root)] == [
        ("source", "not_applicable", ("source_requires_lexical_and_sense_evidence",)),
        ("target", "not_applicable", ("missing_applicable_source_role_rule",)),
        ("translation", "not_applicable", ("translation_requires_sense_government_and_semantic_evidence",)),
        ("explanation", "not_applicable", ("explanation_requires_clause_evidence",)),
        ("rendered", "not_applicable", ("missing_applicable_source_role_rule",)),
    ]
    pinned_versions(monkeypatch)
    resources = synthetic_resources(tmp_path / "models")
    runner = FakeRunner(lambda text: (text, (token(text, 0, text, "NOUN"),)), None)
    analyzer = CLTKAnalysisV2(build_configuration(resources, "default"), resources, runner=runner)
    comparisons = production_comparisons(source, card, analyzer)
    assert [c.exact for c in comparisons] == ["īnsula", "īnsulae", "īnsulās"]
    expected_features = (
        Features(case="nominative", number="singular", gender="feminine"),
        Features(case="genitive", number="singular", gender="feminine"),
        Features(case="accusative", number="plural", gender="feminine"),
    )
    for comparison, features in zip(comparisons, expected_features, strict=True):
        assert isinstance(comparison, ComparisonV2)
        assert all(o.attested == () for o in comparison.observations)
        assert comparison.observations[0].supplied == (ComparedReading(lemma="īnsula", pos="noun", features=features),)
    phrase_source, phrase_objective, binding = phrase(
        tmp_path / "phrase",
        "noun-genitive",
        {"head": ("n", "nom"), "dependent": ("n", "gen")},
        "phrase_recognition",
        "dependent",
        replace=(("portā", "īnsulā"), ("porta", "īnsula")),
    )
    expected, _, reason = source_claims(phrase_source, phrase_objective, card.versions, tmp_path / "phrase-proof")
    assert expected == {}
    assert reason == (
        "head:unqualified_selected_sense_or_valency;dependent:unqualified_selected_sense_or_valency;"
        "dependent: constituent_evidence_unresolved;head: constituent_evidence_unresolved"
    )
    before = tuple(runner.calls)
    with pytest.raises(ValueError, match="^recognition options reveal the target$"):
        prepare(phrase_source, phrase_objective, binding, analyzer)
    assert tuple(runner.calls) == before


@pytest.mark.parametrize(
    "enabled,unavailable,forged",
    [
        (True, False, None),
        (False, False, None),
        (True, True, None),
        (False, False, "view"),
        (False, False, "composite"),
    ],
)
def test_retained_reader_requires_trusted_scope_and_usable_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool, unavailable: bool, forged: str | None
) -> None:
    profile, objectives = bounded_fixture(tmp_path, "īnsula")

    def disagree(self: CLTKLatinLibrary, text: str) -> WorkerResult:
        return WorkerResult(
            normalized=text,
            tokens=() if unavailable else (Token(text=text, start=0, end=len(text), lemma=text, upos="ADV", feats=""),),
            models=("synthetic-engineering-only",),
            error="synthetic unavailable" if unavailable else None,
            network_attempts=0,
        )

    resources = install_v2(monkeypatch, tmp_path, disagree)
    if enabled:
        scratch = tmp_path / "policy"
        call(
            "run",
            "--profile",
            str(profile),
            "--objectives",
            str(objectives),
            "--output",
            str(scratch),
            "--prepare-only",
            "--offline",
            *resources,
        )
        install_synthetic(monkeypatch, profile, objectives, scratch / "run")
    output = tmp_path / "workflow"
    call(
        "run",
        "--profile",
        str(profile),
        "--objectives",
        str(objectives),
        "--output",
        str(output),
        "--prepare-only",
        "--offline",
        *resources,
    )
    root = output / "run"
    if forged:
        from latinitas_cards import pipeline_orchestration

        def misbound(*args: Any, **kwargs: Any) -> ResolutionV2:
            resolution = resolve(*args, **kwargs)
            assert isinstance(resolution, ResolutionV2)
            if forged == "view":
                return resolution.model_copy(
                    update={"evidence_view": resolution.evidence_view.model_copy(update={"binding_sha256": "0" * 64})}
                )
            retained = tuple(k for k in resolution.reference_commitments if "guidelines" not in k.evidence.reference)
            hashes = {k.sha256 for k in retained}
            return resolution.model_copy(
                update={
                    "reference_commitments": retained,
                    "assertions": tuple(
                        a.model_copy(update={"reference_sha256s": tuple(s for s in a.reference_sha256s if s in hashes)})
                        for a in resolution.assertions
                    ),
                }
            )

        monkeypatch.setattr(pipeline_orchestration, "resolve", misbound)
    for stage in ("analyze", "propose", "counter_check", "decide"):
        call("stage", stage, "--run", str(root))
    saved = load_run(root)
    card = current_cards(profile, saved.profile, saved.objectives, root)[0][0]
    reader = card.claims.decisions[0].reader
    analysis = Analysis.read_json(card.analysis_path.read_bytes())
    pairs = bound(e for c in analysis.checks for e in c.evidence)
    assert len(pairs) == 3
    assert {r.version for _, r in pairs} == {2}
    assert {r.status for _, r in pairs} == ({"unavailable"} if unavailable else {"reference-resolved"})
    outcome = call("report", "--run", str(root))["outcome_report"]["details"]["outcomes"][0]
    if forged:
        assert not reader.required_analysis_current()
        assert outcome["cltk_resolution"] is None
        return
    assert outcome["cltk_resolution"] is not None
    assert {c["status"] for c in outcome["cltk_resolution"]["comparisons"]} == (
        {"unavailable"} if unavailable else {"reference-resolved"}
    )
    assert reader.required_analysis_current() is not unavailable
    shown = call("preview", "--run", str(root))["cards"][0]
    assert shown["state"] == ("accepted" if enabled and not unavailable else "withheld")
    if not enabled:
        assert call("export", "--run", str(root), "--output", str(tmp_path / "denied.csv"))["exported"] == 0
    if unavailable:
        assert not reader.required_analysis_current(human=True)
        return
    assert reader.objective is not None and reader.presentation_config is not None
    for changed in (
        replace(reader, objective=None),
        replace(reader, presentation_config=None),
        replace(reader, objective=reader.objective.model_copy(update={"context": "changed"})),
        replace(
            reader, presentation_config={**reader.presentation_config, "production_presentation": "supported-details"}
        ),
        replace(reader, cells=tuple(c.model_copy(update={"material": "curated/1"}) for c in reader.cells)),
        replace(reader, cells=tuple(c.model_copy(update={"recipe": "verb_production"}) for c in reader.cells)),
        replace(reader, cells=tuple(c.model_copy(update={"recipe": "form_recognition"}) for c in reader.cells)),
        replace(reader, cells=()),
        replace(
            reader,
            objective=None,
            presentation_config=None,
            analysis=None,
            cells=tuple(c.model_copy(update={"recipe": "form_recognition"}) for c in reader.cells),
        ),
    ):
        assert not changed.required_analysis_current()
        assert not changed.required_analysis_current(human=True)


@pytest.mark.parametrize("lemma,original,altered", [("via", "via", "vīa"), ("laudāre", "laudō", "laudo")])
def test_changed_source_quantities_are_not_independent_authority(
    tmp_path: Path, lemma: str, original: str, altered: str
) -> None:
    profile, objectives = bounded_fixture(tmp_path, lemma)
    csv_path = tmp_path / "deck.csv"
    csv_path.write_text(csv_path.read_text().replace(original, altered))
    source_bytes = csv_path.read_bytes()
    inputs = json.loads((tmp_path / "inputs.json").read_text().replace(original, altered))
    rebind(profile, inputs)
    settings = json.loads(profile.read_bytes())
    for item in settings["inputs"]:
        item["sha256"] = hashlib.sha256((tmp_path / item["path"]).read_bytes()).hexdigest()
    write(profile, settings)
    root = tmp_path / "run"
    call(
        "adapt",
        "--kind",
        "phrase-inputs",
        "--profile",
        str(profile),
        "--objectives",
        str(objectives),
        "--output",
        str(root),
    )
    saved = load_run(root)
    cards, skipped = current_cards(profile, saved.profile, saved.objectives, root)
    assert cards or skipped
    for card in cards:
        assert all(c.result != "pass" for c in rule_checks(load_source(profile, saved.profile), card, root))
    assert csv_path.read_bytes() == source_bytes


@pytest.mark.parametrize("presentation", ["answer-only", "supported-details"])
def test_historical_config_preimages_are_not_retrofitted(presentation: str) -> None:
    from latinitas_cards.grammar_layout import LAYOUT_SHA256
    from latinitas_cards.production_evidence import presentation_config

    original = {
        "language": "de",
        "layout": {"id": "grammar-v1", "version": 1, "template_sha256": LAYOUT_SHA256},
        "registry": "v050-support/1",
        "production_presentation": presentation,
        "assertion_protocol": 2,
    }
    assert presentation_config("de", "v050-support/1", None, presentation, "grammar-card/1:old") == original
    modern = presentation_config("de", "v050-support/1", None, presentation, "grammar-card/2:current")
    assert modern == {
        **original,
        "production_evidence_view": (
            "bounded-production-reference/1" if presentation == "answer-only" else "bennett/1"
        ),
    }
    assert digest(modern) != digest(original)
