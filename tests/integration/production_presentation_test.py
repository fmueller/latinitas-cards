"""Versioned production contracts with synthetic analyzer results, never qualification."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from cltk_fakes import forge, install_v2, pinned_versions, synthetic_resources
from grammar_pipeline_test import call, fixture, install_synthetic, rebind, runner, write

from latinitas_cards.acceptance_records import canonical, digest
from latinitas_cards.cli import app
from latinitas_cards.cltk_library import CLTKLatinLibrary, Token, WorkerResult
from latinitas_cards.pipeline_consumers import Analysis, current_cards, load_run, load_source, rule_checks
from latinitas_cards.pipeline_profile import PipelineProfile


def production_fixture(
    root: Path, presentation: str | None = None, recipe: str = "verb_production"
) -> tuple[Path, Path]:
    profile, objectives, _ = fixture(root, preset=None)
    settings = json.loads(profile.read_bytes())
    settings.update(version=3, recipes=[recipe])
    settings["recipe_overrides"] = {
        "include": [recipe],
        "exclude": ["form_translation", "ppp_translation", "phrase_translation"],
    }
    settings["processing"]["mode"] = "ordinary"
    if presentation is not None:
        settings["production_presentation"] = presentation
    write(profile, settings)
    raw = json.loads(objectives.read_bytes())
    raw["forms"] = [next(f for f in raw["forms"] if f["recipe"] == recipe)]
    raw["forms"][0]["explanation"] = "Optional explanation without independent evidence"
    write(objectives, raw)
    return profile, objectives


def test_v3_effective_profile_and_custody(tmp_path: Path) -> None:
    from providers_test import endpoint, estimated_settings

    profile, _ = production_fixture(tmp_path)
    raw = json.loads(profile.read_bytes())
    loaded = PipelineProfile.read_json(profile.read_bytes())
    assert loaded.production_presentation == "answer-only"
    assert json.loads(canonical(loaded)) == {**raw, "production_presentation": "answer-only"}
    assert loaded.accounting is None
    estimated = estimated_settings(endpoint()).model_dump(mode="json")
    raw["processing"].update(mode="estimated", accounting=estimated, retries=0)
    assert PipelineProfile.read_json(canonical(raw)).accounting is not None
    for invalid in (
        {**raw, "production_presentation": "all-details"},
        {**raw, "unexpected": True},
        {**raw, "processing": {k: v for k, v in raw["processing"].items() if k != "mode"}},
        {**raw, "processing": {**raw["processing"], "mode": "ordinary"}},
        {**raw, "processing": {**raw["processing"], "mode": "estimated", "accounting": None}},
        {**raw, "version": 2},
    ):
        with pytest.raises(ValueError):
            PipelineProfile.read_json(canonical(invalid))


@pytest.mark.parametrize("presentation", ["answer-only", "supported-details"])
def test_presentation_claims_and_independent_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, presentation: str
) -> None:
    profile, objectives = production_fixture(tmp_path, presentation)
    source_before = (tmp_path / "deck.csv").read_bytes()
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
    run = load_run(root)
    cards, _ = current_cards(profile, run.profile, run.objectives, root)
    assert len(cards) == 1
    card = cards[0]
    assert card.prompt == (
        "Bilde die lateinische Form: amāre\n"
        "Numerus: Singular; Person: 2. Person; Tempus: Präsens; Modus: Indikativ; Genus verbi: Aktiv"
    )
    assert card.answer == ("amās" if presentation == "answer-only" else "amās\nStamm/Basis: amā")
    assertions = {a.id: a for a in card.claims.assertions}
    assert set(assertions) == {"source", "target", "rendered"} | (
        {"stem"} if presentation == "supported-details" else set()
    )
    for key in ("source", "target", "rendered"):
        assert json.loads(assertions[key].value)["version"] == 2
    assert "lieben" not in assertions["source"].value
    assert json.loads(assertions["rendered"].value)["omissions"] == [
        {
            "kind": "objective-explanation",
            "reason": "optional_not_presented",
            "text": run.objectives.forms[0].explanation,
        }
    ]
    source = load_source(profile, run.profile)
    checks = rule_checks(source, card, root)
    assert all(c.result == "pass" for c in checks), checks
    # The projection check must compare actual displayed text, not trust its assertion.
    for altered in (
        replace(card, answer=card.answer.replace("amās", "amas")),
        replace(card, prompt=card.prompt.replace("amāre", "amō")),
    ):
        assert next(c for c in rule_checks(source, altered, root) if c.id == "rendered").result == "fail"
    for key, field, wrong in (("source", "cue", "amō"), ("target", "surface", "amāss"), ("rendered", "prompt", "amās")):
        value = {**json.loads(assertions[key].value), field: wrong}
        changed_assertions = tuple(
            a.model_copy(update={"value": canonical(value).decode()}) if a.id == key else a
            for a in card.claims.assertions
        )
        altered = replace(card, claims=replace(card.claims, assertions=changed_assertions))
        assert next(c for c in rule_checks(source, altered, root) if c.id == key).result == "fail"
    changed = run.profile.model_copy(
        update={"production_presentation": "supported-details" if presentation == "answer-only" else "answer-only"}
    )
    other, _ = current_cards(profile, changed, run.objectives, root)
    assert digest(card.binding) != digest(other[0].binding)
    assert (tmp_path / "deck.csv").read_bytes() == source_before
    from latinitas_cards import production_contracts
    from latinitas_cards.latin_library import ProcessingUnavailable

    def no_segmentation(*args: object) -> None:
        raise ProcessingUnavailable("synthetic missing segmentation reference")

    monkeypatch.setattr(production_contracts, "attested_segmentation", no_segmentation)
    unsupported_detail = {check.id: check.result for check in rule_checks(source, card, root)}
    assert unsupported_detail["source"] == unsupported_detail["target"] == "pass"
    if presentation == "answer-only":
        assert set(unsupported_detail.values()) == {"pass"}
    else:
        assert unsupported_detail["stem"] != "pass" and unsupported_detail["rendered"] != "pass"


@pytest.mark.parametrize(
    "enabled,recipe,forged",
    [
        (False, "verb_production", None),
        (True, "verb_production", None),
        (True, "noun_declension", None),
        (True, "adjective_declension", None),
        # Retained records that are internally consistent but not this run's own analysis; the
        # resource-fingerprint forgery is covered by the unit-level bound_to test.
        (True, "verb_production", "models"),
        (True, "verb_production", "v1"),
        (True, "verb_production", "config"),
        (True, "verb_production", "config-models"),
    ],
)
def test_rule_only_v3_eligibility_without_provider_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool, recipe: str, forged: str | None
) -> None:
    from grammar_pipeline_test import configure_pipeline_http, synthetic_pipeline_http

    profile, objectives = production_fixture(tmp_path, recipe=recipe)
    entry = {"verb_production": "v", "noun_declension": "n", "adjective_declension": "a"}[recipe]
    if recipe == "noun_declension":
        data = json.loads((tmp_path / "inputs.json").read_bytes())
        for form in data["entries"][1]["forms"]:
            form["text"] = form["text"].replace("puell", "port")
        path = tmp_path / "deck.csv"
        path.write_text(path.read_text().replace("puell", "port"))
        rebind(profile, data)

    def unknown(self: CLTKLatinLibrary, text: str) -> WorkerResult:
        return WorkerResult(
            normalized=text,
            tokens=(
                Token(
                    text=text,
                    start=0,
                    end=len(text),
                    lemma={"v": "amo", "n": "porta", "a": "bonus"}[entry],
                    upos={"v": "VERB", "n": "NOUN", "a": "ADJ"}[entry],
                    feats="",
                ),
            ),
            models=("synthetic-engineering-only",),
            error=None,
            network_attempts=0,
        )

    resources = install_v2(monkeypatch, tmp_path, unknown)
    foreign = "f" * 64
    if forged in ("config", "config-models"):
        from latinitas_cards import pipeline_orchestration
        from latinitas_cards.cltk_configuration import build_configuration as prepared

        def claimed(*args: Any) -> Any:
            # A run configuration and execution record consistently claiming resources or models not present.
            configuration = prepared(*args)
            if forged == "config":
                return configuration.model_copy(update={"resources_sha256": foreign})
            model = configuration.models[0].model_copy(update={"path": "la/a/forged.pt"})
            return configuration.model_copy(update={"models": (model, *configuration.models[1:])})

        monkeypatch.setattr(pipeline_orchestration, "build_configuration", claimed)
    if forged:
        from latinitas_cards.cltk_configuration import build_configuration
        from latinitas_cards.cltk_execution import CLTKAnalysisV2, ComparisonV2
        from latinitas_cards.cltk_library import STANZA_VERSION, BoundComparison

        genuine = CLTKAnalysisV2.compare

        def forging(self: CLTKAnalysisV2, *args: Any, **kwargs: Any) -> Any:
            if forged == "models":
                # A consistent retained record whose identities are mutually equal but not the run's own.
                return forge(genuine(self, *args, **kwargs), forged)
            real = build_configuration(self.resources, self.configuration.package)
            result = genuine(CLTKAnalysisV2(real, self.resources), *args, **kwargs)
            first = result.observations[0]
            assert first.worker is not None
            if forged == "v1":
                # A v1 record claiming the run's own v2 analyzer identity.
                return BoundComparison(
                    exact=result.exact,
                    normalized=first.worker.normalized,
                    analyzer=self.version,
                    adapter="cltk-latin/1",
                    mapping="ud-latin/1",
                    cltk="2.5.1",
                    backend="stanza",
                    backend_version=STANZA_VERSION,
                    resources=foreign,
                    configuration=self.configuration_sha256,
                    lemma_normalization="none",
                    models=first.worker.models,
                    tokens=first.worker.tokens,
                    supplied=first.supplied,
                    attested=first.attested,
                    observed=first.observed,
                    network_attempts=0,
                    outcome="compatible",
                    reason="forged",
                )
            # Observations rekeyed to the edited configuration's hash and its claimed resources or models.
            raw = json.loads(canonical(result).decode().replace(digest(real), self.configuration_sha256))
            for observation in raw["observations"]:
                if forged == "config":
                    observation["resources_before"] = observation["resources_after"] = foreign
                else:
                    observation["worker"]["models"] = [m.path for m in self.configuration.models]
            return ComparisonV2.read_json(canonical(raw))

        monkeypatch.setattr(CLTKAnalysisV2, "compare", forging)
    if enabled:
        # The synthetic policy binds the analyzer identity of an execution-v2 run over the same resources.
        scratch = tmp_path / "policy-scope"
        arguments = ("--profile", str(profile), "--objectives", str(objectives), "--output", str(scratch))
        call("run", *arguments, "--prepare-only", "--offline", *resources)
        install_synthetic(monkeypatch, profile, objectives, scratch / "run")
    with synthetic_pipeline_http() as (url, sent, _):
        configure_pipeline_http(profile, url)
        settings = json.loads(profile.read_bytes())
        settings["selection"]["entries"] = [entry]
        write(profile, settings)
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
            *resources,
        )
        for stage in ("analyze", "propose", "counter_check", "decide"):
            report = call("stage", stage, "--run", str(output / "run"))
    root = output / "run"
    card = current_cards(profile, load_run(root).profile, load_run(root).objectives, root)[0][0]
    if recipe == "noun_declension":
        altered = replace(card, prompt=card.prompt.replace("porta\n", "portae\n"))
        assert (
            next(
                c
                for c in rule_checks(load_source(profile, load_run(root).profile), altered, root)
                if c.id == "rendered"
            ).result
            == "fail"
        )
    assert all(c.result == "pass" for c in Analysis.read_json(card.analysis_path.read_bytes()).checks)
    assert sent == [] and report["provider_calls"] == []
    shown = call("preview", "--run", str(root))["cards"][0]
    assert shown["state"] == ("accepted" if enabled and not forged else "withheld")
    if forged:
        return
    # Synthetic acceptance is a non-learning engineering control; never export it.
    if not enabled:
        assert call("export", "--run", str(root), "--output", str(tmp_path / "denied.csv"))["exported"] == 0
    settings = json.loads(profile.read_bytes())
    settings["production_presentation"] = "supported-details"
    write(profile, settings)
    changed = call("preview", "--run", str(root), "--profile", str(profile))["cards"][0]
    assert changed["state"] != "accepted"


@pytest.mark.parametrize("presentation", ["answer-only", "supported-details"])
@pytest.mark.parametrize(
    "lemma,original,replacement,answer",
    [
        ("laudō", "am", "laud", "laudant"),
        ("īnsula", "puell", "īnsul", "īnsulās"),
        ("via", "puell", "vi", "viās"),
    ],
)
def test_unattested_candidates_keep_quantities_without_claiming_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    presentation: str,
    lemma: str,
    original: str,
    replacement: str,
    answer: str,
) -> None:
    from latinitas_cards import pipeline_orchestration as workflow

    profile, objectives = production_fixture(tmp_path, presentation)
    data = json.loads((tmp_path / "inputs.json").read_bytes())
    index = 0 if lemma == "laudō" else 1
    entry = data["entries"][index]
    for form in entry["forms"]:
        form["text"] = form["text"].replace(original, replacement)
    path = tmp_path / "deck.csv"
    path.write_text(path.read_text().replace(original, replacement))
    rebind(profile, data)
    raw = json.loads(objectives.read_bytes())
    objective = raw["forms"][0]
    if index == 0:
        objective["target"].update(person="3", number="plural")
    else:
        objective.update(entry="n", anchors=["nom", "gen"], recipe="noun_declension")
        objective["target"] = {"case": "accusative", "number": "plural", "gender": "feminine"}
        settings = json.loads(profile.read_bytes())
        settings["recipes"] = ["noun_declension"]
        settings["recipe_overrides"]["include"] = ["noun_declension"]
        write(profile, settings)
    write(objectives, raw)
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
    run = load_run(root)
    card = current_cards(profile, run.profile, run.objectives, root)[0][0]
    assert card.answer.splitlines()[0] == answer
    if presentation == "answer-only":
        assert "Stamm" not in card.answer
    assert all(c.result != "pass" for c in rule_checks(load_source(profile, run.profile), card, root))
    monkeypatch.setattr(
        CLTKLatinLibrary,
        "_load",
        lambda self, text: WorkerResult(
            normalized=text,
            tokens=(
                Token(text=text, start=0, end=len(text), lemma=lemma, upos="VERB" if index == 0 else "NOUN", feats=""),
            ),
            models=("synthetic",),
            error=None,
            network_attempts=0,
        ),
    )
    state = workflow.Execution(
        run_id="synthetic", ledger_config_sha256="0" * 64, output=str(tmp_path), library_resources=None, offline=True
    )
    assert workflow._analyze(root, state, card, load_source(profile, run.profile))["library"] == "unknown"
    assert all(c.result != "pass" for c in Analysis.read_json(card.analysis_path.read_bytes()).checks)
    if answer in ("laudant", "viās"):
        wrong = "laudānt" if answer == "laudant" else "vīās"
        altered = replace(card, answer=card.answer.replace(answer, wrong))
        assert all(c.result != "pass" for c in rule_checks(load_source(profile, run.profile), altered, root))


def test_required_caveat_and_stale_version_cannot_disappear(tmp_path: Path) -> None:
    profile, objectives = production_fixture(tmp_path)
    raw = json.loads(objectives.read_bytes())
    raw["forms"][0]["caveats"] = ["Required distinction needing independent review"]
    write(objectives, raw)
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
    run = load_run(root)
    card = current_cards(profile, run.profile, run.objectives, root)[0][0]
    assert card.answer.endswith(raw["forms"][0]["caveats"][0])
    source = load_source(profile, run.profile)
    assert next(c for c in rule_checks(source, card, root) if c.id == "caveat-0").result != "pass"
    altered = replace(card, answer="amās")
    assert next(c for c in rule_checks(source, altered, root) if c.id == "rendered").result == "fail"
    settings = json.loads(profile.read_bytes())
    settings.update(version=1)
    settings["processing"].pop("mode")
    write(profile, settings)
    result = runner.invoke(app, ["pipeline", "preview", "--run", str(root), "--profile", str(profile), "--json"])
    assert result.exit_code != 0 and "profile version is immutable" in result.output


def test_v3_review_digest_binds_analyzer_resources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile, objectives = production_fixture(tmp_path)
    pinned_versions(monkeypatch)
    resources = synthetic_resources(tmp_path / "models")
    model = resources / "la" / "pos" / "ittb_nocharlm.pt"
    output = tmp_path / "workflow"
    call(
        "run",
        "--profile",
        str(profile),
        "--objectives",
        str(objectives),
        "--output",
        str(output),
        "--library-resources",
        str(resources),
        "--prepare-only",
        "--offline",
    )
    root = output / "run"
    shown = call("preview", "--run", str(root))["cards"][0]
    arguments = ("--run", str(root), "--note-id", shown["note_id"], "--card-key", shown["card_key"])
    before = call("review-packet", *arguments)
    model.write_bytes(b"changed synthetic model")
    after = call("review-packet", *arguments)
    assert before["reviewed_sha256"] != after["reviewed_sha256"]


def test_v3_human_review_requires_current_analysis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pipeline_human_review_test import evidence_file, packet, review

    from latinitas_cards import pipeline_orchestration as workflow

    profile, objectives = production_fixture(tmp_path)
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
    shown = call("preview", "--run", str(root))["cards"][0]
    before = packet(root, shown)
    old = evidence_file(tmp_path / "old.json", before)
    attest = ("--decision", "accepted", "--attest-human-review")
    result = runner.invoke(app, review(root, shown, before["reviewed_sha256"], old, *attest))
    assert result.exit_code != 0 and "required_cltk_analysis" in result.output
    saved = load_run(root)
    card = current_cards(profile, saved.profile, saved.objectives, root)[0][0]
    state = workflow.Execution(
        run_id="synthetic", ledger_config_sha256="0" * 64, output=str(tmp_path), library_resources=None, offline=True
    )
    outcome = "unknown"

    def analyze(self: CLTKLatinLibrary, text: str) -> WorkerResult:
        return WorkerResult(
            normalized=text,
            tokens=(
                Token(
                    text=text,
                    start=0,
                    end=len(text),
                    lemma="laudo" if outcome == "incompatible" else "amo",
                    upos="VERB",
                    feats="",
                ),
            ),
            models=("synthetic-" + outcome,),
            error=None,
            network_attempts=0,
        )

    monkeypatch.setattr(CLTKLatinLibrary, "_load", analyze)
    workflow._analyze(root, state, card, load_source(profile, saved.profile))
    result = runner.invoke(app, review(root, shown, before["reviewed_sha256"], old, *attest))
    assert result.exit_code != 0 and "stale_review" in result.output
    fresh = packet(root, shown)
    evidence = evidence_file(tmp_path / "fresh.json", fresh)
    result = runner.invoke(app, review(root, shown, fresh["reviewed_sha256"], evidence, *attest))
    assert result.exit_code == 0, result.output
    assert call("preview", "--run", str(root))["cards"][0]["state"] == "accepted"
    retained = current_cards(profile, saved.profile, saved.objectives, root)[0][0]
    outcome = "changed-unknown"
    workflow._analyze(root, state, card, load_source(profile, saved.profile))
    assert not retained.claims.assess().eligible
    outcome = "incompatible"
    workflow._analyze(root, state, card, load_source(profile, saved.profile))
    assert call("preview", "--run", str(root))["cards"][0]["state"] == "withheld"
    result = runner.invoke(app, review(root, shown, fresh["reviewed_sha256"], evidence, *attest))
    assert result.exit_code != 0 and "stale_review" in result.output
    latest = packet(root, shown)
    latest_evidence = evidence_file(tmp_path / "latest.json", latest)
    result = runner.invoke(app, review(root, shown, latest["reviewed_sha256"], latest_evidence, *attest))
    assert result.exit_code != 0 and "required_cltk_analysis" in result.output

    outcome = "unknown"
    workflow._analyze(root, state, card, load_source(profile, saved.profile))
    analysis = Analysis.read_json(card.analysis_path.read_bytes())
    corrupt = analysis.model_copy(
        update={
            "checks": tuple(
                check.model_copy(
                    update={
                        "evidence": tuple(
                            e
                            for e in check.evidence
                            if e.source != "bound-cltk-comparison" or '"exact":"amās"' not in e.text
                        )
                    }
                )
                for check in analysis.checks
            )
        }
    )
    assert all(
        len(changed.evidence) < len(original.evidence)
        for changed, original in zip(corrupt.checks, analysis.checks, strict=True)
    )
    card.analysis_path.write_bytes(canonical(corrupt))
    latest = packet(root, shown)
    latest_evidence = evidence_file(tmp_path / "corrupt.json", latest)
    result = runner.invoke(app, review(root, shown, latest["reviewed_sha256"], latest_evidence, *attest))
    assert result.exit_code != 0 and "required_cltk_analysis" in result.output
    metadata_path = root / "analysis-contexts" / card.analysis_path.name
    metadata = json.loads(metadata_path.read_bytes())
    metadata["analysis_digest"] = hashlib.sha256(card.analysis_path.read_bytes()).hexdigest()
    write(metadata_path, metadata)
    result = runner.invoke(app, review(root, shown, latest["reviewed_sha256"], latest_evidence, *attest))
    assert result.exit_code != 0 and "required_cltk_analysis" in result.output


def test_v3_development_custody_cannot_be_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from providers_test import allocate, endpoint, estimated_settings

    from latinitas_cards import hosted_accounting

    profile, objectives = production_fixture(tmp_path)
    raw = json.loads(profile.read_bytes())
    settings = estimated_settings(endpoint())
    monkeypatch.setattr(hosted_accounting, "state_root", lambda: tmp_path / "campaigns")
    allocate(settings)
    pinned_versions(monkeypatch)
    raw["processing"].update(mode="estimated", retries=0, accounting=settings.model_dump(mode="json"))
    write(profile, raw)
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
        "--library-resources",
        str(synthetic_resources(tmp_path / "models")),
    )
    root = output / "run"
    custody = (root / "accounting-custody.json").read_bytes()
    before = (root / "run.json").read_bytes()
    raw["processing"].update(mode="ordinary")
    raw["processing"].pop("accounting")
    write(profile, raw)
    csv = tmp_path / "denied.csv"
    for arguments, reason in (
        (["resume", "--run", str(root), "--profile", str(profile)], "immutable"),
        (["export", "--run", str(root), "--profile", str(profile), "--output", str(csv)], "isolated"),
    ):
        result = runner.invoke(app, ["pipeline", *arguments, "--json"])
        assert result.exit_code != 0 and reason in result.output, result.output
    assert not csv.exists()
    assert (root / "accounting-custody.json").read_bytes() == custody
    assert (root / "run.json").read_bytes() == before


def test_v3_multisense_target_still_needs_meaning_authority(tmp_path: Path) -> None:
    profile, objectives = production_fixture(tmp_path)
    data = json.loads((tmp_path / "inputs.json").read_bytes())
    first = data["entries"][0]["senses"][0]
    data["entries"][0]["senses"].append({**first, "key": "other", "meaning": "a distinct selected sense"})
    rebind(profile, data)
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
    assert card.answer == "amās" and "lieben" not in card.prompt
    assert all(check.result != "pass" for check in rule_checks(load_source(profile, saved.profile), card, root))
