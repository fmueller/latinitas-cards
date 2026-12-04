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
        # Every comparison disagrees (exact ADV, stripped verb): complete independent support resolves it.
        (True, "verb_production", "disagreement"),
        # Genuine writer, consistent records: resolutions bound to another checker, assertion set or comparison.
        (True, "verb_production", "resolution-checker"),
        (True, "verb_production", "resolution-assertions"),
        (True, "verb_production", "resolution-rebound"),
        # Only the reader refuses these: the comparisons are unknown, so the rule checks still pass.
        (True, "verb_production", "resolution-unresolved"),
        (True, "verb_production", "resolution-reference"),
        # Fixed public inputs for unattested laudō; a writer forges passing checks and claims a shared section.
        (True, "verb_production", "resolution-applicability"),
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
        disagreeing = forged in ("disagreement", "resolution-checker", "resolution-assertions", "resolution-rebound")
        adverb = disagreeing and text != text.replace("ā", "a").replace("ō", "o")
        return WorkerResult(
            normalized=text,
            tokens=(
                Token(
                    text=text,
                    start=0,
                    end=len(text),
                    lemma=text if adverb else {"v": "amo", "n": "porta", "a": "bonus"}[entry],
                    upos="ADV" if adverb else {"v": "VERB", "n": "NOUN", "a": "ADJ"}[entry],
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
    if forged == "resolution-applicability":
        data = json.loads((tmp_path / "inputs.json").read_bytes())
        for form in data["entries"][0]["forms"]:
            form["text"] = form["text"].replace("am", "laud")
        path = tmp_path / "deck.csv"
        path.write_text(path.read_text().replace("amō", "laudō").replace("amāre", "laudāre"))
        rebind(profile, data)
    if forged and forged.startswith("resolution-"):
        from latinitas_cards import cltk_resolution
        from latinitas_cards import pipeline_orchestration as orchestration
        from latinitas_cards.cltk_resolution import resolve

        previous: list[Any] = []

        def misbound(comparison: Any, assertions: Any, checks: Any, checker: str, **scope: Any) -> Any:
            if forged == "resolution-unresolved":
                return resolve(comparison, assertions, checks[:-1], checker, **scope)
            if forged == "resolution-applicability":
                from latinitas_cards.latin_library import bennett_sections

                genuine_applicable = cltk_resolution.applicable_references
                shared = bennett_sections(23)
                monkeypatch.setattr(
                    cltk_resolution, "applicable_references", lambda a, view=None: {x.id: shared for x in a}
                )
                try:
                    return resolve(comparison, assertions, checks, checker, **scope)
                finally:
                    monkeypatch.setattr(cltk_resolution, "applicable_references", genuine_applicable)
            if forged == "resolution-reference":
                from latinitas_cards.latin_library import bennett_sections

                # A valid pinned section the passing checks never cited.
                other = tuple(c.model_copy(update={"evidence": bennett_sections(185)}) for c in checks)
                return resolve(comparison, assertions, other, checker, **scope)
            genuine = resolve(comparison, assertions, checks, checker, **scope)
            if forged == "resolution-checker":
                return genuine.model_copy(update={"checker_sha256": "0" * 64})
            if forged == "resolution-assertions":
                return genuine.model_copy(update={"assertions_sha256": digest(assertions[:-1])})
            previous.append(genuine)
            # Each comparison carries the previous comparison's (valid, same-status) resolution.
            return previous[-2] if len(previous) > 1 else genuine

        monkeypatch.setattr(orchestration, "resolve", misbound)
        if forged == "resolution-applicability":
            genuine_rules = orchestration.rule_checks  # type: ignore[attr-defined]

            def passing(*args: Any) -> Any:
                return tuple(c.model_copy(update={"result": "pass", "objections": ()}) for c in genuine_rules(*args))

            monkeypatch.setattr(orchestration, "rule_checks", passing)
    elif forged and forged != "disagreement":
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
    resolved = forged == "disagreement"
    assert shown["state"] == ("accepted" if enabled and (resolved or not forged) else "withheld")
    if resolved:
        from latinitas_cards.cltk_resolution import ResolutionV2, bound

        evidence = (e for c in Analysis.read_json(card.analysis_path.read_bytes()).checks for e in c.evidence)
        pairs = bound(evidence)
        # Each source/target disagreement is retained raw and resolved on its own.
        assert len(pairs) == 3
        assert all(isinstance(r, ResolutionV2) and r.evidence_view.revision == "bennett/1" for _, r in pairs)
        assert {(c.outcome, r.status) for c, r in pairs} == {("disagreement", "reference-resolved")}
        assert [[(o.query.text, o.outcome) for o in c.observations] for c, _ in pairs] == [
            [("amō", "incompatible"), ("amo", "unknown")],
            [("amāre", "incompatible"), ("amare", "compatible")],
            [("amās", "incompatible"), ("amas", "unknown")],
        ]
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


@pytest.mark.parametrize("case", ["caveat", "unavailable", "relabelled"])
def test_v3_unresolved_disagreement_and_unavailable_analysis_stay_withheld(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    from pipeline_human_review_test import evidence_file, packet, review

    from latinitas_cards.cltk_resolution import bound

    profile, objectives = production_fixture(tmp_path)
    if case in ("caveat", "relabelled"):
        # A displayed caveat without independent support is a linguistic gap, not an analyzer failure.
        raw = json.loads(objectives.read_bytes())
        raw["forms"][0]["caveats"] = ["Required distinction needing independent review"]
        write(objectives, raw)

    def analyze(self: Any, text: str) -> WorkerResult:
        if case == "unavailable":
            return WorkerResult(normalized="", tokens=(), models=(), error="backend crashed", network_attempts=0)
        adverb = text != text.replace("ā", "a").replace("ō", "o")
        reading = (text, "ADV") if adverb else ("amo", "VERB")
        token = Token(text=text, start=0, end=len(text), lemma=reading[0], upos=reading[1], feats="")
        return WorkerResult(normalized=text, tokens=(token,), models=(), error=None, network_attempts=0)

    resources = install_v2(monkeypatch, tmp_path, analyze)
    output = tmp_path / "workflow"
    arguments = ("--profile", str(profile), "--objectives", str(objectives), "--output", str(output))
    call("run", *arguments, "--prepare-only", "--offline", *resources)
    root = output / "run"
    call("stage", "analyze", "--run", str(root))
    saved = load_run(root)
    card = current_cards(profile, saved.profile, saved.objectives, root)[0][0]
    analysis = Analysis.read_json(card.analysis_path.read_bytes())
    pairs = bound(e for c in analysis.checks for e in c.evidence)
    expected = ("unavailable", "unavailable") if case == "unavailable" else ("disagreement", "unresolved")
    assert pairs and {(c.outcome, r.status) for c, r in pairs} == {expected}
    assert all(c.result != "pass" for c in analysis.checks)
    shown = call("preview", "--run", str(root))["cards"][0]
    assert shown["state"] == "withheld"
    fresh = packet(root, shown)
    attest = ("--decision", "accepted", "--attest-human-review")
    # Analyzer output offered as the reviewer's evidence is never independent evidence.
    dependent = evidence_file(
        tmp_path / "dependent.json", fresh, evidence=[json.loads(canonical(pairs[0][0].evidence()))]
    )
    result = runner.invoke(app, review(root, shown, fresh["reviewed_sha256"], dependent, *attest))
    refusal = "required_cltk_analysis" if case == "unavailable" else "not independent evidence"
    assert result.exit_code != 0 and refusal in result.output
    if case == "relabelled":
        from latinitas_cards import human_review

        comparison = pairs[0][0].evidence()
        relabelled = [{"source": "CLTK analyzer", "reference": "retained run", "version": "1", "text": comparison.text}]
        disguised = evidence_file(tmp_path / "disguised.json", fresh, evidence=relabelled)
        result = runner.invoke(app, review(root, shown, fresh["reviewed_sha256"], disguised, *attest))
        assert result.exit_code != 0 and "not independent evidence" in result.output
        # A writer that skipped its guard (its first analysis read sees nothing): the retained
        # provenance reader still refuses the decision before it is saved.
        genuine, reads = human_review._analysis_evidence, iter((False,))
        monkeypatch.setattr(human_review, "_analysis_evidence", lambda path: genuine(path) if next(reads, True) else ())
        result = runner.invoke(app, review(root, shown, fresh["reviewed_sha256"], disguised, *attest))
        assert result.exit_code != 0 and "review_not_recordable" in result.output
        assert call("preview", "--run", str(root))["cards"][0]["state"] == "withheld"
        return
    evidence = evidence_file(tmp_path / "fresh.json", fresh)
    result = runner.invoke(app, review(root, shown, fresh["reviewed_sha256"], evidence, *attest))
    if case == "unavailable":
        # Integrity/setup failures are non-bypassable through the human route.
        assert result.exit_code != 0 and "required_cltk_analysis" in result.output
        assert call("preview", "--run", str(root))["cards"][0]["state"] == "withheld"
        return
    assert result.exit_code == 0, result.output
    assert call("preview", "--run", str(root))["cards"][0]["state"] == "accepted"
    # A wrong-quantity rendering stays unresolved however the analyzer reads it.
    from latinitas_cards.cltk_resolution import resolve

    wrong = replace(card, answer=card.answer.replace("amās", "amas"))
    checks = rule_checks(load_source(profile, saved.profile), wrong, root)
    misquoted = resolve(pairs[-1][0], wrong.claims.assertions, checks, "c" * 64)
    assert misquoted.status == "unresolved"
    assert next(a for a in misquoted.assertions if a.assertion_id == "rendered").result == "fail"
    # Changed isolation turns the analysis unavailable and invalidates the earlier approval.
    from cltk_fakes import FakeRunner

    from latinitas_cards import cltk_execution

    verb = lambda t: (t, (Token(text=t, start=0, end=len(t), lemma="amo", upos="VERB", feats=""),))  # noqa: E731
    monkeypatch.setattr(cltk_execution, "run_isolated", FakeRunner(verb, None, established=False))
    call("stage", "analyze", "--run", str(root))
    reanalyzed = Analysis.read_json(card.analysis_path.read_bytes())
    assert {r.status for _, r in bound(e for c in reanalyzed.checks for e in c.evidence)} == {"unavailable"}
    assert call("preview", "--run", str(root))["cards"][0]["state"] == "withheld"
    result = runner.invoke(app, review(root, shown, fresh["reviewed_sha256"], evidence, *attest))
    assert result.exit_code != 0 and "stale_review" in result.output
    # A fresh packet and fresh evidence still cannot accept unavailable analysis.
    latest = packet(root, shown)
    renewed = evidence_file(tmp_path / "renewed.json", latest)
    result = runner.invoke(app, review(root, shown, latest["reviewed_sha256"], renewed, *attest))
    assert result.exit_code != 0 and "required_cltk_analysis" in result.output


@pytest.mark.parametrize(
    "analyzer,checks,accepted",
    [
        # Baseline human route: an independent fail with corroborating or unknown analysis stays reviewable.
        ("corroboration", "fail", True),
        ("unknown", "fail", True),
        # New disagreement route: only an uncontradicted gap, never an explicit independent fail.
        ("disagreement", "gap", True),
        ("disagreement", "fail", False),
    ],
)
def test_v3_human_route_authority_by_raw_outcome_and_independent_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, analyzer: str, checks: str, accepted: bool
) -> None:
    from pipeline_human_review_test import evidence_file, packet, review

    from latinitas_cards import pipeline_orchestration
    from latinitas_cards.acceptance import AcceptanceReader
    from latinitas_cards.cltk_resolution import bound

    profile, objectives = production_fixture(tmp_path)
    genuine_checks = rule_checks
    if checks == "gap":
        raw = json.loads(objectives.read_bytes())
        raw["forms"][0]["caveats"] = ["Required distinction needing independent review"]
        write(objectives, raw)
    else:
        # Branch counterexample, not a real wrong-quantity fixture: the target check is forced to fail.
        def failing(*args: Any) -> Any:
            return tuple(
                c.model_copy(update={"result": "fail", "objections": ("source_bound_target_contradiction",)})
                if c.id == "target"
                else c
                for c in genuine_checks(*args)
            )

        monkeypatch.setattr(pipeline_orchestration, "rule_checks", failing)

    def analyze(self: Any, text: str) -> WorkerResult:
        adverb = analyzer == "disagreement" and text != text.replace("ā", "a").replace("ō", "o")
        lemma, upos = (text, "ADV") if adverb else ("amo", "VERB")
        token = Token(text=text, start=0, end=len(text), lemma=lemma, upos=upos, feats="")
        return WorkerResult(normalized=text, tokens=(token,), models=(), error=None, network_attempts=0)

    resources = install_v2(monkeypatch, tmp_path, analyze)
    if analyzer == "corroboration":
        # Complete matching features on the target query corroborate; the bare cue readings stay unknown.
        from cltk_fakes import FakeRunner, token

        from latinitas_cards import cltk_execution

        verb = "Mood=Ind|Number=Sing|Person=2|Tense=Pres|VerbForm=Fin|Voice=Act"
        runner_ = FakeRunner(lambda t: (t, (token(t, 0, "amo", "VERB", verb if t in ("amās", "amas") else ""),)))
        monkeypatch.setattr(cltk_execution, "run_isolated", runner_)
    output = tmp_path / "workflow"
    arguments = ("--profile", str(profile), "--objectives", str(objectives), "--output", str(output))
    call("run", *arguments, "--prepare-only", "--offline", *resources)
    root = output / "run"
    call("stage", "analyze", "--run", str(root))
    saved = load_run(root)
    card = current_cards(profile, saved.profile, saved.objectives, root)[0][0]
    pairs = bound(e for c in Analysis.read_json(card.analysis_path.read_bytes()).checks for e in c.evidence)
    assert analyzer in {c.outcome for c, _ in pairs} and {r.status for _, r in pairs} == {"unresolved"}
    target = {a.assertion_id: a.result for a in pairs[-1][1].assertions}["target"]
    assert target == ("fail" if checks == "fail" else "pass")
    shown = call("preview", "--run", str(root))["cards"][0]
    assert shown["state"] == "withheld"
    fresh = packet(root, shown)
    evidence = evidence_file(tmp_path / "fresh.json", fresh)
    attest = ("--decision", "accepted", "--attest-human-review")
    result = runner.invoke(app, review(root, shown, fresh["reviewed_sha256"], evidence, *attest))
    if accepted:
        assert result.exit_code == 0, result.output
        assert call("preview", "--run", str(root))["cards"][0]["state"] == "accepted"
        return
    assert result.exit_code != 0 and "required_cltk_analysis" in result.output
    # A writer that skipped the record guard: the retained acceptance reader still withholds the decision.
    genuine, calls = AcceptanceReader.required_analysis_current, iter((True,))
    monkeypatch.setattr(
        AcceptanceReader, "required_analysis_current", lambda self, **kw: next(calls, None) or genuine(self, **kw)
    )
    result = runner.invoke(app, review(root, shown, fresh["reviewed_sha256"], evidence, *attest))
    assert result.exit_code == 0, result.output
    assert call("preview", "--run", str(root))["cards"][0]["state"] == "withheld"
