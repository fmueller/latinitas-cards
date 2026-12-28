import json
from pathlib import Path
from typing import Any, cast

import pytest
from typer.testing import CliRunner

from latinitas_cards.claim_review import Evidence, review_claim
from latinitas_cards.cli import app
from latinitas_cards.destination_state import BoundDestination, ReconciliationRequired, schema_contract
from latinitas_cards.form_parsing import (
    PARSING_FIELDS,
    ParsingCase,
    ParsingFeature,
    ParsingInput,
    ParsingProposal,
    generate_parsing,
    parsing_csv,
)
from latinitas_cards.profile import DeckProfile


def test_documented_reviewed_example_cli_contract(tmp_path: Path) -> None:
    runner = CliRunner()
    source = tmp_path / "cases.json"
    sample = Path(__file__).parents[2] / "docs/examples/form-parsing-cases.json"
    source.write_bytes(sample.read_bytes())
    preview = runner.invoke(app, ["form-parsing", "preview", str(source)])
    assert preview.exit_code == 0, preview.output
    (result,) = json.loads(preview.stdout)
    assert result["eligible"] is True and result["skips"] == []
    assert result["semantic_key"] == "form_parsing:contextual_analysis"
    assert result["latinitas_id"] == "latinitas-v2-ea8b6ea917204b230894b6b0f5ca2edc91201a958b1734092aea51b1d796e9ef"
    assert result["form"] == "puellae" and result["context"] == "Puellae rosas portant."
    assert [(c["feature"], c["value"], c["status"]) for c in result["claims"]] == [
        ("lemma", "puella", "accepted"),
        ("case", "nominativus", "accepted"),
        ("number", "pluralis", "accepted"),
        ("gender", "femininum", "withheld"),
    ]
    assert result["answer"] == (
        '<section class="morphology-v1 morphology-muted morphology-light">'
        "Lemma: puella<br>Casus: nominativus<br>Numerus: pluralis</section>"
    )
    output = tmp_path / "parsing.csv"
    args = ["form-parsing", "export", str(source), str(output)]
    refused = runner.invoke(app, args)
    assert refused.exit_code == 2 and not output.exists()
    assert "scheduling migration/apply" in refused.output
    exported = runner.invoke(app, [*args, "--approve-fresh-import"])
    assert exported.exit_code == 0, exported.output
    payload = output.read_bytes()
    assert b"Personal Notes" not in payload and b"femininum" not in payload
    assert b"Latinitas Contextual Form Parsing v1" in payload
    overwritten = runner.invoke(app, [*args, "--approve-fresh-import"])
    assert overwritten.exit_code == 2 and output.read_bytes() == payload
    data = json.loads(source.read_text())
    data["cases"][0]["context"] = "Rosam puellae dat."
    source.write_text(json.dumps(data), encoding="utf-8")
    stale = runner.invoke(app, ["form-parsing", "preview", str(source)])
    (changed,) = json.loads(stale.stdout)
    assert changed["latinitas_id"] == result["latinitas_id"]
    assert changed["eligible"] is False and changed["answer"] == ""
    assert all(c["status"] == "withheld" for c in changed["claims"])
    empty = tmp_path / "stale.csv"
    assert (
        runner.invoke(app, ["form-parsing", "export", str(source), str(empty), "--approve-fresh-import"]).exit_code == 0
    )
    assert b"puellae" not in empty.read_bytes()


def example() -> ParsingInput:
    return ParsingInput(
        profile=DeckProfile.default(note_type="Latin", lexical_entry_field="Lemma", principal_parts_field="Forms"),
        cases=(
            ParsingCase(
                source_identity="reviewed-sentence-17",
                source_scope="sanitized-latin/v1",
                object_key="token-2",
                form="puellae",
                context="Puellae rosas portant.",
                applicable_features=("lemma", "case", "number", "gender"),
                required_features=("lemma", "case", "number"),
                proposals=tuple(
                    ParsingProposal(
                        feature=cast(ParsingFeature, feature),
                        value=value,
                        alternatives=alternatives,
                        analyzer="individual-review/v1",
                        evidence=(Evidence("reviewed Latin", "sentence 17", "v1", "Subject of plural portant"),),
                    )
                    for feature, value, alternatives in (
                        ("lemma", "puella", ()),
                        ("case", "nominativus", ("genetivus singularis", "dativus singularis")),
                        ("number", "pluralis", ("singularis",)),
                        ("gender", "femininum", ()),
                    )
                ),
            ),
        ),
    )


def approve(data: ParsingInput, features: tuple[str, ...]) -> ParsingInput:
    case = data.cases[0]
    proposals = tuple(
        proposal.model_copy(
            update={
                "decision": review_claim(
                    proposal.to_claim(case, data.profile),
                    status="accepted",
                    reviewer="fixture reviewer",
                    reason="Reviewed this token in its plural subject context",
                )
            }
        )
        if proposal.feature in features
        else proposal
        for proposal in case.proposals
    )
    return data.model_copy(update={"cases": (case.model_copy(update={"proposals": proposals}),)})


def test_terminology_override_preserves_review_and_identity(tmp_path: Path) -> None:
    data = approve(example(), ("lemma", "case", "number"))
    latin = generate_parsing(data)[0]
    german_profile = data.profile.apply_overrides({"morphology": {"terminology": {"language": "user"}}})
    german = generate_parsing(data.model_copy(update={"profile": german_profile}))[0]
    assert "Kasus: Nominativ" in german["answer"] and "Numerus: Plural" in german["answer"]
    assert "Casus: nominativus" in latin["answer"]
    assert {k: v for k, v in latin.items() if k != "answer"} == {k: v for k, v in german.items() if k != "answer"}
    source = tmp_path / "cases.json"
    source.write_text(data.model_dump_json())
    result = CliRunner().invoke(app, ["form-parsing", "preview", str(source), "--terminology", "user"])
    assert result.exit_code == 0, result.output
    assert "Effective terminology v1: user (de); source: override" in result.stderr
    assert json.loads(result.stdout)[0]["answer"] == german["answer"]
    for option, origin in (((), "profile"), (("--terminology", "latin"), "override")):
        result = CliRunner().invoke(app, ["form-parsing", "preview", str(source), *option])
        assert f"Effective terminology v1: latin (la); source: {origin}" in result.stderr
    english_profile = data.profile.apply_overrides(
        {"language_tag": "en-GB", "morphology": {"terminology": {"language": "user"}}}
    )
    english_data = approve(data.model_copy(update={"profile": english_profile}), ("lemma", "case", "number"))
    english = generate_parsing(english_data)[0]
    assert english["answer"] == (
        '<section class="morphology-v1 morphology-muted morphology-light">'
        "Lemma: puella<br>Case: Nominative<br>Number: Plural</section>"
    )
    assert (english["latinitas_id"], english["semantic_key"]) == (latin["latinitas_id"], latin["semantic_key"])
    # The Latin-first prompt is not localized.
    assert english["prompt"] == latin["prompt"] and english["prompt"].endswith("<br>Formam resolve.")


def test_controlled_terminology_all_features_and_reviewed_free_text() -> None:
    # Expectations are authored independently of the production mapping.
    vocabulary = (
        (
            "case",
            "Casus",
            "Kasus",
            (
                ("nominativus", "Nominativ"),
                ("genetivus", "Genitiv"),
                ("dativus", "Dativ"),
                ("accusativus", "Akkusativ"),
                ("ablativus", "Ablativ"),
                ("vocativus", "Vokativ"),
                ("locativus", "Lokativ"),
            ),
        ),
        ("number", "Numerus", "Numerus", (("singularis", "Singular"), ("pluralis", "Plural"))),
        ("person", "Persona", "Person", (("prima", "1. Person"), ("secunda", "2. Person"), ("tertia", "3. Person"))),
        (
            "tense",
            "Tempus",
            "Tempus",
            (
                ("praesens", "Präsens"),
                ("imperfectum", "Imperfekt"),
                ("futurum", "Futur I"),
                ("perfectum", "Perfekt"),
                ("plusquamperfectum", "Plusquamperfekt"),
                ("futurum exactum", "Futur II"),
            ),
        ),
        (
            "mood",
            "Modus",
            "Modus",
            (
                ("indicativus", "Indikativ"),
                ("coniunctivus", "Konjunktiv"),
                ("imperativus", "Imperativ"),
                ("infinitivus", "Infinitiv"),
                ("participium", "Partizip"),
            ),
        ),
        ("voice", "Vox", "Genus verbi", (("activa", "Aktiv"), ("passiva", "Passiv"))),
        (
            "gender",
            "Genus",
            "Genus",
            (("masculinum", "Maskulinum"), ("femininum", "Femininum"), ("neutrum", "Neutrum")),
        ),
    )
    base = example()
    for feature, latin_name, german_name, values in vocabulary:
        for canonical, german_value in (*values, ("<i>individual review</i>", "&lt;i&gt;individual review&lt;/i&gt;")):
            proposal = base.cases[0].proposals[1].model_copy(update={"feature": feature, "value": canonical})
            case = base.cases[0].model_copy(
                update={
                    "applicable_features": ("lemma", feature),
                    "required_features": ("lemma", feature),
                    "proposals": (base.cases[0].proposals[0], proposal),
                }
            )
            unreviewed = base.model_copy(update={"cases": (case,)})
            assert not generate_parsing(unreviewed)[0]["eligible"]
            reviewed = approve(unreviewed, ("lemma", feature))
            latin = generate_parsing(reviewed)[0]
            german = generate_parsing(
                reviewed.model_copy(
                    update={
                        "profile": reviewed.profile.apply_overrides(
                            {"morphology": {"terminology": {"language": "user"}}}
                        )
                    }
                )
            )[0]
            expected_latin = canonical if not canonical.startswith("<") else german_value
            assert f"{latin_name}: {expected_latin}" in latin["answer"]
            assert f"{german_name}: {german_value}" in german["answer"]
            assert latin["claims"] == german["claims"]
            if canonical.startswith("<"):
                assert "Outside controlled vocabulary" in german["claims"][1]["reason"]


def test_precision_first_withheld_preview_exposes_alternatives_and_no_card() -> None:
    result = generate_parsing(example())
    assert result[0]["eligible"] is False
    assert result[0]["answer"] == ""
    assert result[0]["claims"][1]["alternatives"] == ["genetivus singularis", "dativus singularis"]
    assert "explicit claim review required" in result[0]["claims"][1]["reason"]


def test_only_individually_accepted_applicable_features_are_asserted() -> None:
    data = approve(example(), ("lemma", "case", "number"))
    result = generate_parsing(data)[0]
    assert result["eligible"] is True
    assert "puellae" in result["prompt"] and "Puellae rosas portant." in result["prompt"]
    assert "nominativus" in result["answer"] and "pluralis" in result["answer"]
    assert "femininum" not in result["answer"] and "genetivus" not in result["answer"]
    assert "tense" not in result["answer"]
    assert result["semantic_key"] == "form_parsing:contextual_analysis"


def test_context_changes_invalidate_review_without_rekeying_note() -> None:
    data = approve(example(), ("lemma", "case", "number"))
    before = generate_parsing(data)[0]
    changed = data.model_copy(update={"cases": (data.cases[0].model_copy(update={"context": "Rosam puellae dat."}),)})
    after = generate_parsing(changed)[0]
    assert after["latinitas_id"] == before["latinitas_id"]
    assert after["eligible"] is False
    other = data.model_copy(update={"cases": (data.cases[0].model_copy(update={"object_key": "token-5"}),)})
    assert generate_parsing(other)[0]["latinitas_id"] != before["latinitas_id"]


def test_missing_required_rejected_and_unsupported_features_block_cards() -> None:
    data = approve(example(), ("lemma", "case", "number"))
    case = data.cases[0]
    for proposals in (
        case.proposals[:2],
        tuple(p.model_copy(update={"supported": False}) if p.feature == "case" else p for p in case.proposals),
        tuple(
            p.model_copy(
                update={
                    "decision": review_claim(
                        p.to_claim(case, data.profile),
                        status="withheld",
                        reviewer="reviewer",
                        reason="Ambiguous in this context",
                    )
                }
            )
            if p.feature == "number"
            else p
            for p in case.proposals
        ),
    ):
        changed = data.model_copy(update={"cases": (case.model_copy(update={"proposals": proposals}),)})
        assert generate_parsing(changed)[0]["answer"] == ""


def test_duplicate_contextual_bindings_and_inapplicable_features_are_rejected() -> None:
    data = example()
    with pytest.raises(ValueError, match="duplicate"):
        ParsingInput.model_validate({**data.model_dump(), "cases": [data.cases[0], data.cases[0]]})
    with pytest.raises(ValueError, match="applicable"):
        ParsingCase.model_validate({**data.cases[0].model_dump(), "applicable_features": ["lemma", "gender"]})


def test_cli_preview_export_requires_fresh_setup_and_never_exports_withheld(tmp_path: Path) -> None:
    runner = CliRunner()
    source = tmp_path / "cases.json"
    source.write_text(example().model_dump_json(), encoding="utf-8")
    preview = runner.invoke(app, ["form-parsing", "preview", str(source)])
    assert preview.exit_code == 0 and '"eligible": false' in preview.stdout
    output = tmp_path / "parsing.csv"
    refused = runner.invoke(app, ["form-parsing", "export", str(source), str(output)])
    assert refused.exit_code == 2 and not output.exists()
    data = approve(example(), ("lemma", "case", "number"))
    # Serializable review decisions are separately authored, not an export-time approval switch.
    decision = data.cases[0].proposals[0].decision
    assert decision is not None and decision.reviewer == "fixture reviewer"
    source.write_text(data.model_dump_json(), encoding="utf-8")
    stream = tmp_path / "p.json.streams" / "stream-1"
    stream.mkdir(parents=True)
    args = ["form-parsing", "export", str(source), str(stream / "new.csv"), "--approve-fresh-import"]
    assert runner.invoke(app, args).exit_code == 2 and not list(stream.iterdir())
    args[3] = str(tmp_path / "p.csv.claims.json")
    assert runner.invoke(app, args).exit_code == 2 and not Path(args[3]).exists()
    exported = runner.invoke(app, ["form-parsing", "export", str(source), str(output), "--approve-fresh-import"])
    assert exported.exit_code == 0, exported.output
    assert "Latinitas Contextual Form Parsing v1" in output.read_text()
    assert "nominativus" in output.read_text() and "femininum" not in output.read_text()


def test_export_omits_personal_notes_and_managed_binding_refuses_contextual_schema() -> None:
    data = approve(example(), ("lemma", "case", "number"))
    assert b"Personal Notes" not in parsing_csv(data)
    schema = schema_contract("17")
    schema["fields"] = list(PARSING_FIELDS)
    with pytest.raises(ReconciliationRequired, match="unknown schema"):
        BoundDestination("test", "profile", schema, {}).payload()


def test_conflicting_reviewed_alternatives_are_not_rendered_as_facts() -> None:
    data = approve(example(), ("lemma", "case", "number"))
    case = data.cases[0]
    alternative = case.proposals[1].model_copy(update={"value": "dativus", "decision": None})
    alternative = alternative.model_copy(
        update={
            "decision": review_claim(
                alternative.to_claim(case, data.profile),
                status="accepted",
                reviewer="other reviewer",
                reason="Conflicting review",
            )
        }
    )
    changed = data.model_copy(
        update={"cases": (case.model_copy(update={"proposals": (*case.proposals, alternative)}),)}
    )
    result = generate_parsing(changed)[0]
    assert result["eligible"] is False and result["answer"] == ""
    assert result["skips"] == ["Conflicting accepted alternatives: case"]


def test_source_markup_is_escaped_and_theme_does_not_rekey_or_revoke_reviews() -> None:
    data = example()
    data = data.model_copy(
        update={"cases": (data.cases[0].model_copy(update={"context": "<script>alert(1)</script>"}),)}
    )
    data = approve(data, ("lemma", "case", "number"))
    before = generate_parsing(data)[0]
    assert "<script>" not in before["prompt"] and "&lt;script&gt;" in before["prompt"]
    morphology = data.profile.morphology.model_copy(update={"theme": "monochrome", "appearance": "dark"})
    after = generate_parsing(
        data.model_copy(update={"profile": data.profile.model_copy(update={"morphology": morphology})})
    )[0]
    assert after["latinitas_id"] == before["latinitas_id"] and after["eligible"]
    assert "morphology-monochrome morphology-dark" in after["answer"]


@pytest.mark.parametrize("field", ["value", "analyzer"])
def test_cli_nonblank_claim_validation_is_a_normal_input_error(tmp_path: Path, field: str) -> None:
    payload = example().model_dump(mode="json")
    payload["cases"][0]["proposals"][0][field] = " \t"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = CliRunner().invoke(app, ["form-parsing", "preview", str(path)])
    assert result.exit_code == 2
    assert "nonblank" in result.output


def test_cli_preview_bidi_controls_are_visible_and_json_remains_lossless(tmp_path: Path) -> None:
    payload = example().model_dump(mode="json")
    text = "safe\u202e.gpj ā"
    payload["cases"][0]["context"] = text
    payload["cases"][0]["proposals"][0]["evidence"][0]["text"] = text
    path = tmp_path / "bidi.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = CliRunner().invoke(app, ["form-parsing", "preview", str(path)])
    assert result.exit_code == 0
    assert "\u202e" not in result.stdout and "\\u202e" in result.stdout
    parsed = json.loads(result.stdout)
    assert parsed[0]["context"] == text
    assert parsed[0]["claims"][0]["evidence"][0]["text"] == text


EVIDENCE = [{"source": "Grammar", "reference": "1", "version": "1", "text": "Subject"}]
OTHER_EVIDENCE = [{**EVIDENCE[0], "text": "Other"}]


def review_decision(fingerprint: str, status: str, reviewer: str = "Embedded") -> dict[str, str]:
    return {"claim_fingerprint": fingerprint, "status": status, "reviewer": reviewer, "reason": "Checked"}


def rejection_case(tmp_path: Path, embedded: tuple[str | None, ...], stored: tuple[str, ...]) -> tuple[Path, str]:
    """The documented sample, with the case claim listed once per embedded decision and per stored entry."""
    source = tmp_path / "cases.json"
    data = json.loads((Path(__file__).parents[2] / "docs/examples/form-parsing-cases.json").read_text())
    (case,) = data["cases"]
    index = next(i for i, p in enumerate(case["proposals"]) if p["feature"] == "case")
    proposal = case["proposals"][index]
    fingerprint = proposal["decision"]["claim_fingerprint"]

    def decision(status: str, reviewer: str) -> dict[str, str]:
        bound = "0" * 64 if status.startswith("stale ") else fingerprint
        return review_decision(bound, status.removeprefix("stale "), reviewer)

    case["proposals"][index : index + 1] = [
        {**proposal, "decision": status and decision(status, "Embedded")} for status in embedded
    ]
    source.write_text(json.dumps(data))
    if stored:
        entries = [
            {"base_fingerprint": fingerprint, "decision": decision(status, f"Stored {i}")}
            for i, status in enumerate(stored)
        ]
        Path(f"{source}.claims.json").write_text(json.dumps({"version": 1, "decisions": entries}))
    return source, fingerprint


def exported_cards(source: Path) -> tuple[int, str]:
    """Rows in a new export, which must agree with the preview, and what the preview said on stderr."""
    runner = CliRunner()
    output = source.with_name(f"out-{len(list(source.parent.iterdir()))}.csv")
    result = runner.invoke(app, ["form-parsing", "export", str(source), str(output), "--approve-fresh-import"])
    assert result.exit_code == 0, result.output
    rows = sum(not line.startswith("#") for line in output.read_text().splitlines())
    preview = runner.invoke(app, ["form-parsing", "preview", str(source)])
    assert [card["eligible"] for card in json.loads(preview.stdout)] == [rows == 1]
    return rows, preview.stderr


def claims_json(*args: str) -> tuple[int, dict[str, Any]]:
    result = CliRunner().invoke(app, ["claims", *args, "--json"])
    return result.exit_code, json.loads(result.stdout)


def record_items(source: Path, *items: tuple[str, str, list[dict[str, str]] | None]) -> tuple[int, dict[str, Any]]:
    batch = source.with_name("batch.json")
    batch.write_text(
        json.dumps(
            [
                {"fingerprint": fingerprint, "status": status, "reviewer": "Learner", "reason": "Checked"}
                | ({"value": "nominativus", "evidence": evidence} if evidence else {})
                for fingerprint, status, evidence in items
            ]
        )
    )
    return claims_json("record", str(source), "--batch", str(batch))


def case_claims(source: Path) -> list[tuple[str, str]]:
    listed = claims_json("list", str(source))[1]["claims"]
    return [(c["fingerprint"], c["review_status"]) for c in listed if c["feature"] == "case"]


def add_case_proposal(source: Path, *, first: bool = False, **changes: object) -> None:
    """List a changed copy of the case proposal directly before or after the original."""
    data = json.loads(source.read_text())
    proposals = data["cases"][0]["proposals"]
    index = next(i for i, p in enumerate(proposals) if p["feature"] == "case")
    proposals.insert(index if first else index + 1, {**proposals[index], **changes})
    source.write_text(json.dumps(data))


@pytest.mark.parametrize(
    ("embedded", "stored", "ignored"),
    [
        (("withheld",), (), []),
        ((None,), ("withheld",), []),
        (("accepted",), ("withheld",), []),
        (("withheld",), ("accepted",), [0]),
        (("withheld",), ("accepted", "accepted"), [0, 1]),
        (("accepted",), ("withheld", "withheld"), [0]),
        ((None,), ("withheld", "withheld"), [0]),
        (("accepted",), ("accepted", "withheld"), [0]),
        (("accepted",), ("withheld", "accepted"), [1]),
        (("accepted", "accepted"), ("withheld", "withheld"), [0]),
        (("accepted", "withheld"), (), [None]),
        (("withheld", "accepted"), (), [None]),
    ],
)
def test_a_rejection_wins_until_the_learner_releases_it(
    tmp_path: Path, embedded: tuple[str | None, ...], stored: tuple[str, ...], ignored: list[int | None]
) -> None:
    source, fingerprint = rejection_case(tmp_path, embedded, stored)
    sidecar, original = Path(f"{source}.claims.json"), source.read_bytes()
    before = sidecar.read_bytes() if stored else None

    listed = claims_json("list", str(source))[1]
    assert {c["review_status"] for c in listed["claims"] if c["feature"] == "case"} == {"withheld"}
    assert [(d["code"], d["item"]) for d in listed["diagnostics"]] == [("duplicate", item) for item in ignored]
    assert all(
        f"Stored decision {item} " in listed["diagnostics"][i]["message"]
        for i, item in enumerate(ignored)
        if item is not None
    )
    rows, messages = exported_cards(source)
    assert rows == 0
    assert all(messages.count(d["message"]) == 1 and fingerprint in d["message"] for d in listed["diagnostics"])

    learner = ("--reviewer", "Learner", "--reason", "Checked again")
    record = ("record", str(source), "--fingerprint", fingerprint, "--status", "accepted", *learner)
    code, refused = claims_json(*record)
    assert code == 1 and [(d["code"], d["item"]) for d in refused["diagnostics"]] == [("conflict", 0)]
    assert "--value" in refused["diagnostics"][0]["message"] and "--evidence" in refused["diagnostics"][0]["message"]
    assert (sidecar.read_bytes() if sidecar.exists() else None) == before

    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps(EVIDENCE))
    code, released = claims_json(*record, "--value", "nominativus", "--evidence", str(evidence))
    assert code == 0, released
    assert exported_cards(source)[0] == 1 and source.read_bytes() == original
    assert claims_json("list", str(source))[1]["diagnostics"] == []
    assert len(json.loads(sidecar.read_text())["decisions"]) == 1


def test_correcting_the_input_releases_an_embedded_rejection(tmp_path: Path) -> None:
    source, _ = rejection_case(tmp_path, ("withheld",), ("accepted",))
    assert exported_cards(source)[0] == 0
    rejection_case(tmp_path, ("accepted",), ())
    assert exported_cards(source)[0] == 1


@pytest.mark.parametrize("embedded", [("stale withheld",), ("stale withheld", "accepted")])
@pytest.mark.parametrize("stored", [(), ("accepted",)])
def test_a_stale_embedded_rejection_is_counted_but_does_not_withhold(
    tmp_path: Path, embedded: tuple[str, ...], stored: tuple[str, ...]
) -> None:
    source, _ = rejection_case(tmp_path, embedded, stored)
    listed = claims_json("list", str(source))[1]
    assert [d["code"] for d in listed["diagnostics"]] == ["stale"] and listed["stale_rejections"] == 1
    rows, messages = exported_cards(source)
    assert rows == ("accepted" in (*embedded, *stored)) and "Stale rejections: 1" in messages


def test_several_stored_acceptances_still_cancel_out(tmp_path: Path) -> None:
    source, _ = rejection_case(tmp_path, ("accepted",), ("accepted", "accepted"))
    assert exported_cards(source)[0] == 1
    assert [d["code"] for d in claims_json("list", str(source))[1]["diagnostics"]] == ["conflict"]


def test_several_authored_acceptances_do_not_release_a_rejection(tmp_path: Path) -> None:
    source, fingerprint = rejection_case(tmp_path, ("withheld",), ())
    assert record_items(source, (fingerprint, "accepted", EVIDENCE))[0] == 0
    assert exported_cards(source)[0] == 1
    sidecar = Path(f"{source}.claims.json")
    stored = json.loads(sidecar.read_text())
    sidecar.write_text(json.dumps({**stored, "decisions": stored["decisions"] * 2}))
    assert exported_cards(source)[0] == 0


@pytest.mark.parametrize("rejected_first", [True, False])
@pytest.mark.parametrize("embedded", [True, False])
def test_a_rejection_wins_over_an_acceptance_authored_for_another_proposal(
    tmp_path: Path, rejected_first: bool, embedded: bool
) -> None:
    source, fingerprint = rejection_case(tmp_path, ("accepted",), ())
    sidecar = Path(f"{source}.claims.json")
    assert record_items(source, (fingerprint, "accepted", EVIDENCE))[0] == 0
    ((authored, _),) = case_claims(source)
    if embedded:
        rejection = review_decision(authored, "withheld")
        same_claim = {"analyzer": "reviewer-authored/v1", "evidence": EVIDENCE, "decision": rejection}
        add_case_proposal(source, first=rejected_first, **same_claim)
    else:
        add_case_proposal(source, first=rejected_first, analyzer="another/v1", decision=None)
        (untouched,) = (claim for claim, _ in case_claims(source) if claim != authored)
        assert record_items(source, (untouched, "withheld", EVIDENCE))[0] == 0

    def assert_withheld() -> None:
        assert exported_cards(source)[0] == 0
        assert {status for _, status in case_claims(source)} == {"withheld"}
        assert {d["code"] for d in claims_json("list", str(source))[1]["diagnostics"]} <= {"duplicate"}

    assert_withheld()
    assert record_items(source, (authored, "withheld", None))[0] == 0
    assert_withheld()

    # Other evidence makes this a rejection of another claim. If it would replace the only
    # rejection of the accepted claim, it is refused.
    before = sidecar.read_bytes()
    code, report = record_items(source, (authored, "withheld", OTHER_EVIDENCE))
    if embedded or rejected_first:
        assert code == 0
    else:
        assert code == 1 and [(d["code"], d["item"]) for d in report["diagnostics"]] == [("conflict", 0)]
        assert sidecar.read_bytes() == before
    assert_withheld()

    rejected = case_claims(source)[0][0]
    assert record_items(source, (rejected, "accepted", [{**EVIDENCE[0], "text": "Released"}]))[0] == 0
    assert exported_cards(source)[0] == 1


def test_a_new_rejection_replaces_one_that_no_other_proposal_needs(tmp_path: Path) -> None:
    source, plain = rejection_case(tmp_path, ("accepted",), ())
    assert record_items(source, (plain, "withheld", EVIDENCE))[0] == 0
    ((first, _),) = case_claims(source)
    assert record_items(source, (first, "withheld", OTHER_EVIDENCE))[0] == 0
    ((second, status),) = case_claims(source)
    assert second != first and status == "withheld"


def test_a_new_rejection_does_not_end_one_that_the_input_still_needs(tmp_path: Path) -> None:
    source, plain = rejection_case(tmp_path, ("accepted",), ())
    sidecar = Path(f"{source}.claims.json")
    add_case_proposal(source, first=True, analyzer="reviewer-authored/v1", evidence=EVIDENCE, decision=None)
    assert record_items(source, (plain, "withheld", EVIDENCE))[0] == 0
    shared = case_claims(source)[-1][0]
    before = sidecar.read_bytes()

    code, report = record_items(source, (shared, "withheld", OTHER_EVIDENCE))
    (conflict,) = report["diagnostics"]
    assert code == 1 and (conflict["code"], conflict["item"]) == ("conflict", 0)
    assert f"Claim {shared} is already rejected" in conflict["message"] and "To release" not in conflict["message"]
    assert record_items(source, (shared, "accepted", None))[0] == 1
    assert sidecar.read_bytes() == before and exported_cards(source)[0] == 0

    assert record_items(source, (shared, "accepted", OTHER_EVIDENCE))[0] == 0
    assert exported_cards(source)[0] == 1


@pytest.mark.parametrize("keep", [True, False])
def test_releasing_one_claim_does_not_end_a_hidden_rejection_that_the_input_still_needs(
    tmp_path: Path, keep: bool
) -> None:
    source, plain = rejection_case(tmp_path, ("accepted",), ("withheld",))
    sidecar = Path(f"{source}.claims.json")
    (own,) = json.loads(sidecar.read_text())["decisions"]
    assert record_items(source, (plain, "withheld", EVIDENCE))[0] == 0
    ((shared, _),) = case_claims(source)
    (authored,) = json.loads(sidecar.read_text())["decisions"]
    sidecar.write_text(json.dumps({"version": 1, "decisions": [authored, own]}))
    add_case_proposal(source, first=True, analyzer="reviewer-authored/v1", evidence=EVIDENCE, decision=None)
    before = sidecar.read_bytes()

    release = (plain, "accepted", OTHER_EVIDENCE)
    # A plain acceptance of the hidden claim in the same batch is not a release either.
    for items, advice in (
        ([release], f"first reject claim {shared}"),
        ([release, (shared, "accepted", None)], f"To release claim {shared}"),
    ):
        code, report = record_items(source, *items)
        (conflict,) = report["diagnostics"]
        assert code == 1 and (conflict["code"], conflict["item"]) == ("conflict", len(items) - 1)
        assert advice in conflict["message"]
        assert sidecar.read_bytes() == before

    if keep:  # The way out that the message names.
        assert record_items(source, (shared, "withheld", None))[0] == 0
    else:  # The other proposal hides the claim behind its own rejection until that is released.
        assert record_items(source, (shared, "withheld", [{**EVIDENCE[0], "text": "Third"}]))[0] == 0
        code, report = record_items(source, release)
        assert code == 1 and f"first reject claim {shared} in the input" in report["diagnostics"][0]["message"]
        other = case_claims(source)[0][0]
        assert record_items(source, (other, "accepted", [{**EVIDENCE[0], "text": "Released"}]))[0] == 0
    assert record_items(source, release)[0] == 0
    assert exported_cards(source)[0] == 1 and ((shared, "withheld") in case_claims(source)) is keep


@pytest.mark.parametrize("authored_first", [True, False])
def test_every_stored_rejection_counts_in_any_order(tmp_path: Path, authored_first: bool) -> None:
    source, fingerprint = rejection_case(tmp_path, ("accepted",), ("withheld",))
    sidecar = Path(f"{source}.claims.json")
    (plain,) = json.loads(sidecar.read_text())["decisions"]
    assert record_items(source, (fingerprint, "withheld", EVIDENCE))[0] == 0
    (own,) = json.loads(sidecar.read_text())["decisions"]
    ((authored, _),) = case_claims(source)
    acceptance = review_decision(authored, "accepted")
    decisions = [own, plain] if authored_first else [plain, own]
    sidecar.write_text(json.dumps({"version": 1, "decisions": decisions}))
    before = sidecar.read_bytes()

    # The report says that the first rejection still counts, and it cannot be lifted with its own evidence.
    ((shown, _),) = case_claims(source)
    (hidden,) = claims_json("list", str(source))[1]["diagnostics"]
    assert f"still rejects claim {decisions[0]['decision']['claim_fingerprint']}" in hidden["message"]
    assert "also removes this hidden rejection" in hidden["message"]
    code, refused = record_items(source, (shown, "accepted", EVIDENCE))
    assert code == 1 and [(d["code"], d["item"]) for d in refused["diagnostics"]] == [("conflict", 0)]
    assert f"To release claim {shown}" in refused["diagnostics"][0]["message"]
    assert sidecar.read_bytes() == before

    add_case_proposal(source, analyzer="reviewer-authored/v1", evidence=EVIDENCE, decision=acceptance)
    assert exported_cards(source)[0] == 0


def test_a_malformed_stored_rejection_is_named(tmp_path: Path) -> None:
    source, _ = rejection_case(tmp_path, ("accepted",), ("withheld", "withheld"))
    sidecar = Path(f"{source}.claims.json")
    data = json.loads(sidecar.read_text())
    data["decisions"][1]["evidence"] = EVIDENCE  # Evidence without a value.
    sidecar.write_text(json.dumps(data))
    code, report = claims_json("list", str(source))
    assert code == 1 and "Stored decision 1: " in report["diagnostics"][0]["message"]
