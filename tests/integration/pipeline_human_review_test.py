"""Public whole-card human review: synthetic decisions only, never a real approval."""

import csv
import json
import shutil
from dataclasses import asdict, replace
from html import escape
from pathlib import Path
from typing import Any

import pytest
from grammar_pipeline_test import EVIDENCE, call, configure_pipeline_http, fixture, rebind, runner, write

import latinitas_cards.acceptance_policy as acceptance_policy
import latinitas_cards.pipeline_consumers as consumers
import latinitas_cards.pipeline_orchestration as orchestration
from latinitas_cards.acceptance import Acceptance, load_acceptance
from latinitas_cards.acceptance_records import Assertion, Binding, digest
from latinitas_cards.cli import app
from latinitas_cards.grammar_layout import GRAMMAR_LAYOUT
from latinitas_cards.phrase_inputs import PhraseInputV2
from latinitas_cards.pipeline_consumers import Rendered, current_cards, load_run, review_path
from latinitas_cards.profile import DeckProfile


def packet(run: Path, card: dict[str, Any]) -> dict[str, Any]:
    return call("review-packet", "--run", str(run), "--note-id", card["note_id"], "--card-key", card["card_key"])


def evidence_file(path: Path, shown: dict[str, Any], **changes: object) -> Path:
    template = shown["evidence_template"]
    filled = {
        **template,
        "prepared_by": {"kind": "agent", "identity": "synthetic coding agent"},
        "evidence": [asdict(EVIDENCE)],
        **changes,
    }
    write(path, filled)
    return path


def review(run: Path, card: dict[str, Any], sha: str, evidence: Path, *extra: str) -> list[str]:
    return [
        "pipeline",
        "review",
        "--run",
        str(run),
        "--note-id",
        card["note_id"],
        "--card-key",
        card["card_key"],
        "--reviewed-sha256",
        sha,
        "--evidence",
        str(evidence),
        "--reviewer",
        "synthetic reviewer (NOT human approval)",
        "--reason",
        "Disposable engineering control",
        *extra,
        "--json",
    ]


def states(run: Path) -> dict[tuple[str, str], tuple[str, str]]:
    return {
        (c["note_id"], c["card_key"]): (c["state"], c["reason"]) for c in call("preview", "--run", str(run))["cards"]
    }


def offline_run(tmp_path: Path) -> tuple[Path, str, list[dict[str, Any]]]:
    profile, objectives, _ = fixture(tmp_path)
    output = tmp_path / "workflow"
    result = call(
        "run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(output), "--offline"
    )
    return output, result["file_export"]["receipt_id"], call("preview", "--run", str(output / "run"))["cards"]


def export_after_run(run: Path, receipt: str, csv_path: Path) -> dict[str, Any]:
    """A changed selection after the run's own (empty) export needs explicit reconciliation."""
    return call("export", "--run", str(run), "--output", str(csv_path), "--reconcile-receipt", receipt)


def test_reviewed_card_alone_exports_from_llm_off_run(tmp_path: Path) -> None:
    output, receipt, cards = offline_run(tmp_path)
    run = output / "run"
    inputs = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    assert {c["reason"] for c in cards} == {"policy_not_enabled"} and len(cards) == 6
    card, other = cards[0], cards[1]
    shown = packet(run, card)
    # The digest covers the complete current binding and assertion set, as Human records it.
    binding = Binding.read_json(json.dumps(shown["binding"]))
    # Captured at 08d4cfa, before the profile got its `presentation` setting: an unchanged profile keeps it.
    mapping = "d89fa2371cc8009f1bbaec4ad3dd43d6e51f0fb13bf21c1b99d0f8feef879789"
    assert shown["binding"]["mapping_sha256"] == mapping
    data = PhraseInputV2.model_validate_json(inputs["inputs.json"])
    deck = DeckProfile.model_validate_json(inputs["deck-profile.json"])
    for section, setting, value, same in (
        ("presentation", "meaning_front", "show", True),
        ("presentation", "meaning_front", "hide", False),
        ("presentation", "meaning_back", "inline", True),
        ("presentation", "meaning_back", "disclosure", False),
        ("presentation", "withheld_analysis", "placeholders", True),
        ("presentation", "withheld_analysis", "neutral", False),
        ("morphology", "terminology", {"language": "user"}, True),
        ("morphology", "terminology", {"language": "latin"}, False),
    ):
        changed = deck.apply_overrides({section: {setting: value}})
        assert (consumers.input_binding(data, changed, b"", "scope").mapping_sha256 == mapping) is same
    assertions = tuple(Assertion.read_json(json.dumps(a)) for a in shown["assertions"])
    assert [a["id"] for a in shown["assertions"]] == [a["id"] for a in card["assertions"]]
    assert shown["reviewed_sha256"] == digest({"binding": binding, "assertions": assertions})
    assert shown["current"] == {"state": "withheld", "origin": "automatic", "reason": "policy_not_enabled"}
    template = json.dumps(shown["evidence_template"])
    assert not {"decision", "reviewer", "reason", "accepted"} & set(shown["evidence_template"])
    assert "accepted" not in template and shown["evidence_template"]["evidence"] == []
    sha = shown["reviewed_sha256"]
    good = evidence_file(tmp_path / "evidence.json", shown)
    decisions = {p: p.read_bytes() for p in (run / "decisions").rglob("*.json")}
    partial = digest({"binding": binding, "assertions": assertions[:-1]})
    write(tmp_path / "template.json", shown["evidence_template"])
    attest = ("--decision", "accepted", "--attest-human-review")
    empty = evidence_file(tmp_path / "empty.json", shown, evidence=[])
    other_card = evidence_file(tmp_path / "other.json", shown, note_id=other["note_id"])
    for args, prefix in (
        (review(run, card, sha, good, "--decision", "accepted"), "attestation_required"),
        (review(run, card, partial, good, *attest), "stale_review"),
        (review(run, card, sha, tmp_path / "template.json", *attest), "invalid_evidence"),
        (review(run, card, sha, empty, *attest), "invalid_evidence"),
        (review(run, card, sha, tmp_path / "absent.json", *attest), "invalid_evidence"),
        (review(run, card, sha, other_card, *attest), "evidence_mismatch"),
        (review(run, {**card, "card_key": "unrelated"}, sha, good, *attest), "unknown_card"),
    ):
        rejected = runner.invoke(app, args)
        assert rejected.exit_code == 1 and prefix in rejected.output, (args, rejected.output)
        assert {p: p.read_bytes() for p in (run / "decisions").rglob("*.json")} == decisions

    recorded = runner.invoke(app, review(run, card, sha, good, "--decision", "accepted", "--attest-human-review"))
    assert recorded.exit_code == 0, recorded.output
    result = json.loads(recorded.stdout)
    assert result["state"] == "accepted" and result["decision"] == "accepted"
    assert result["prepared_by"] == {"kind": "agent", "identity": "synthetic coding agent"}
    assert result["identity"] == "self-asserted" and result["applied_to_anki"] is False
    stored = load_acceptance(Path(result["decision_path"]))
    assert stored.origin == "human" and stored.reason == "human-review-1-accepted"
    assert [c.assertion_ids for c in stored.checks] == [(a.id,) for a in assertions]
    assert {c.method for c in stored.checks} == {"human"}
    assert stored.stage_ids == (*result["check_stage_ids"], result["provenance_stage_id"])
    # Only that card changes; every earlier decision record is untouched.
    assert all(p.read_bytes() == data for p, data in decisions.items())
    after = states(run)
    ref = (card["note_id"], card["card_key"])
    assert after.pop(ref) == ("accepted", "accepted")
    assert set(after.values()) == {("withheld", "policy_not_enabled")}
    # The supported select write refreshes both derived reports; report only reads.
    report = json.loads((output / "report.json").read_bytes())
    outcome = next(o for o in report["outcome_report"]["details"]["outcomes"] if (o["note_id"], o["card_key"]) == ref)
    assert outcome["origin"] == "human" and outcome["reason"] == "export_not_run"
    assert result["report"]["review"]["state"] == "current"
    again = runner.invoke(app, review(run, card, sha, good, "--decision", "withheld", "--attest-human-review"))
    assert again.exit_code == 1 and "review_exists" in again.output
    # Editing review.md approves or withdraws nothing, for any card.
    before = states(run)
    (output / "review.md").write_text("accepted everything\n")
    assert states(run) == before

    exported = export_after_run(run, receipt, tmp_path / "cards.csv")
    assert exported["exported"] == 1 and exported["cards"] == [{"note_id": ref[0], "card_key": ref[1]}]
    assert exported["export_receipt"]["cards"][0]["acceptance"] == "human"
    assert exported["export_receipt"]["cards"][0]["decision_ids"] == [stored.decision_id]
    lines = (tmp_path / "cards.csv").read_text().splitlines()
    columns = next(line.removeprefix("#columns:").split(",") for line in lines if line.startswith("#columns:"))
    rows = list(csv.DictReader((line for line in lines if not line.startswith("#")), fieldnames=columns))
    slot = next(t.slot for t in GRAMMAR_LAYOUT if t.slot.recipe == shown["recipe"])
    assert len(rows) == 1 and (rows[0]["LatinitasID"], rows[0]["CardKey"]) == ref and rows[0][slot.enabled_field] == "1"
    for line in (*shown["prompt"].splitlines(), *shown["answer"].splitlines()):
        assert escape(line, quote=False) in rows[0][slot.prompt_field] + rows[0][slot.answer_field], line
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file() and p.name in inputs} == inputs


def rendered(run: Path) -> dict[tuple[str, str], Rendered]:
    saved = load_run(run)
    cards = current_cards(Path(saved.profile_path), saved.profile, saved.objectives, run)[0]
    return {(c.claims.note_id, c.claims.card_key): c for c in cards}


def record_review(run: Path, target: dict[str, Any], choice: str, evidence_dir: Path) -> dict[str, Any]:
    shown = packet(run, target)
    evidence = evidence_file(evidence_dir / f"{choice}.json", shown)
    args = review(run, target, shown["reviewed_sha256"], evidence, "--decision", choice, "--attest-human-review")
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return dict(json.loads(result.stdout))


def test_resume_replays_only_current_reconciled_exports(tmp_path: Path) -> None:
    profile, objectives, _ = fixture(tmp_path)
    raw = json.loads(objectives.read_bytes())
    write(objectives, {**raw, "forms": [raw["forms"][0], raw["forms"][2]]})
    output = tmp_path / "workflow"
    run = output / "run"
    first = call(
        "run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(output), "--offline"
    )
    receipt = first["file_export"]["receipt_id"]
    resume = ["resume", "--run", str(run), "--offline"]
    data = json.loads((tmp_path / "inputs.json").read_bytes())
    invalidated: set[tuple[str, str, str]] = set()
    cards = call("preview", "--run", str(run))["cards"]
    assert len(cards) == 2
    for card in cards:
        identity = packet(run, card)["binding"]["source_identity"]
        record_review(run, card, "accepted", tmp_path)
        refused = runner.invoke(app, ["pipeline", *resume, "--json"])
        assert refused.exit_code == 1 and "reconciliation required" in refused.output
        exported = export_after_run(run, receipt, tmp_path / f"{identity}.csv")
        files = {p: p.read_bytes() for p in tmp_path.rglob("*.csv")}
        assert call(*resume)["file_export"] == exported
        assert {p: p.read_bytes() for p in tmp_path.rglob("*.csv")} == files

        if not invalidated:
            index = run / "selection/index.json"
            original = index.read_bytes()
            index.write_bytes(original.replace(exported["receipt_id"].encode(), receipt.encode()))
            redirected = runner.invoke(app, ["pipeline", *resume, "--json"])
            assert redirected.exit_code == 1 and "request mismatch" in redirected.output
            index.write_bytes(original)

            settings = json.loads(profile.read_bytes())
            alternate = tmp_path / "alternate.json"
            write(alternate, {**settings, "selection": {**settings["selection"], "variants_per_binding": 2}})
            call(*resume, "--profile", str(alternate), "--reconcile-receipt", exported["receipt_id"])
            assert call(*resume, "--profile", str(profile), "--reconcile-receipt", receipt)["file_export"] == exported
            assert call(*resume)["file_export"] == exported

        # Each evidence change returns to the same empty selection with a different manual handoff.
        entry = next(e for e in data["entries"] if e["identity"] == identity)
        entry["evidence"][0]["text"] = "Revised synthetic reference"
        rebind(profile, data)
        changed = call(*resume, "--profile", str(profile), "--reconcile-receipt", exported["receipt_id"])["file_export"]
        invalidated.add((card["note_id"], card["card_key"], "manual"))
        assert changed["exported"] == 0
        assert {
            (h["note_id"], h["card_key"], h["resolution"]) for h in changed["export_receipt"]["ineligible"]
        } == invalidated
        assert call(*resume)["file_export"] == changed
        receipt = changed["receipt_id"]

    branch = export_after_run(run, receipt, tmp_path / "branch.csv")
    ambiguous = runner.invoke(app, ["pipeline", *resume, "--json"])
    assert ambiguous.exit_code == 1 and "multiple reconciled exports" in ambiguous.output
    assert call(*resume, "--reconcile-receipt", receipt)["file_export"] == branch


def test_withheld_tampered_and_cross_run_reviews_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output, receipt, cards = offline_run(tmp_path)
    run = output / "run"
    held, accepted, unrelated = cards[0], cards[1], cards[2]
    # A card whose automatic decision is not yet written stays that way: reviewing others writes no decision for it.
    pending = rendered(run)[unrelated["note_id"], unrelated["card_key"]].claims.decisions[0].path
    pending.unlink()
    record_review(run, held, "withheld", tmp_path)
    path = Path(record_review(run, accepted, "accepted", tmp_path)["decision_path"])
    assert not pending.exists() and states(run)[unrelated["note_id"], unrelated["card_key"]][0] == "withheld"
    ref = (accepted["note_id"], accepted["card_key"])
    assert states(run)[held["note_id"], held["card_key"]] == ("withheld", "human-review-1-withheld")
    assert states(run)[ref] == ("accepted", "accepted")
    assert export_after_run(run, receipt, tmp_path / "one.csv")["exported"] == 1

    original = path.read_bytes()
    decision = load_acceptance(path)
    provenance = decision.stage_ids[-1]
    fields = decision.model_dump(exclude={"decision_id"})

    def forged(**changes: object) -> bytes:
        return Acceptance.create(**{**fields, **changes}).model_dump_json().encode()

    merged = decision.checks[0].model_copy(update={"assertion_ids": tuple(a.id for a in decision.assertions)})
    for damage in (
        forged(stage_ids=decision.stage_ids[:-1]),
        forged(checks=(decision.checks[0].model_copy(update={"method": "rule"}), *decision.checks[1:])),
        forged(checks=(merged,), stage_ids=(decision.stage_ids[0], provenance)),
        forged(reason="accepted"),
    ):
        path.write_bytes(damage)
        assert states(run)[ref] == ("withheld", "invalid_review_provenance")
    path.write_bytes(original)
    artifact = run / "artifacts" / f"{provenance}.json"
    saved = artifact.read_bytes()
    artifact.write_bytes(saved.replace(b"synthetic reviewer", b"another reviewer"))
    assert states(run)[ref] == ("withheld", "invalid_review_provenance")
    artifact.write_bytes(saved)
    assert states(run)[ref] == ("accepted", "accepted")
    # A copied store is another run: its cards ignore the original review and can be reviewed afresh,
    # and the original review placed at the copy's own key fails its run-bound provenance.
    copy = tmp_path / "copied-run"
    shutil.copytree(run, copy)
    assert states(copy)[ref] == ("withheld", "policy_not_enabled")
    copied = rendered(copy)[ref]
    moved = review_path(
        copy, copied.claims.decisions[0].path.parent, copied.binding, copied.versions, copied.claims.assertions
    )
    moved.write_bytes(original)
    assert states(copy)[ref] == ("withheld", "invalid_review_provenance")

    reader = rendered(run)[ref].claims.decisions[0].reader
    curated = tuple(c.model_copy(update={"material": "curated/1"}) for c in reader.cells)
    unsupported = tuple(c.model_copy(update={"material": "unknown/1"}) for c in reader.cells)
    assert replace(reader, cells=curated).read(path)[1].reason == "human_approval_required"
    assert replace(reader, cells=unsupported).read(path)[1].reason == "unrepresentable_claim"
    # A code or model change invalidates the review without stranding the card: it can be reviewed again.
    for module in (acceptance_policy, consumers, orchestration):
        monkeypatch.setattr(module, "implementation_digest", lambda: "changed-implementation")
    assert states(run)[ref][0] == "withheld"
    assert record_review(run, accepted, "accepted", tmp_path)["state"] == "accepted"
    assert states(run)[ref] == ("accepted", "accepted") and path.read_bytes() == original


def test_policy_only_card_review_exports_on_local_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import grammar_pipeline_test as fixtures
    from grammar_pipeline_test import rebind, synthetic_pipeline_http
    from meaning_evidence_test import captured_answer, meaning_fixture

    monkeypatch.setattr(fixtures, "provider_answer", captured_answer)
    profile, objectives = meaning_fixture(tmp_path, "en")
    data = json.loads((tmp_path / "inputs.json").read_text())
    data["entries"][0]["forms"] = data["entries"][0]["forms"][:1]
    rebind(profile, data)
    raw = json.loads(objectives.read_text())
    raw["forms"].append({**raw["forms"][0], "object_key": "prose", "explanation": "Unchecked prose."})
    write(objectives, raw)
    with synthetic_pipeline_http() as (url, requests, _):
        configure_pipeline_http(profile, url)
        settings = json.loads(profile.read_text())
        settings["selection"]["entries"] = ["v"]
        settings["processing"]["max_source_units"] = None
        write(profile, settings)
        result = call(
            "run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(tmp_path / "w")
        )
        dispatched = len(requests)
    run = tmp_path / "w" / "run"
    held = {o["hold"]: o for o in result["outcome_report"]["details"]["outcomes"] if o["card_key"]}
    policy_only, linguistic = held["policy_only"], held["linguistic"]
    shown = packet(run, policy_only)
    evidence = evidence_file(tmp_path / "evidence.json", shown)
    args = review(
        run, policy_only, shown["reviewed_sha256"], evidence, "--decision", "accepted", "--attest-human-review"
    )
    assert runner.invoke(app, args).exit_code == 0
    assert states(run)[linguistic["note_id"], linguistic["card_key"]] == ("withheld", "policy_not_enabled")
    exported = export_after_run(run, result["file_export"]["receipt_id"], tmp_path / "cards.csv")
    assert exported["cards"] == [{"note_id": policy_only["note_id"], "card_key": policy_only["card_key"]}]
    assert len(requests) == dispatched  # Review and export dispatch nothing.


def test_development_custody_run_stays_unexportable_after_review(tmp_path: Path) -> None:
    profile, objectives, _ = fixture(tmp_path)
    configure_pipeline_http(profile, "http://127.0.0.1:9/v1/chat/completions")
    raw = json.loads(profile.read_text())
    raw["version"] = 2
    pricing = {
        "endpoint_sha256": digest(raw["providers"]["proposal"]),
        "input_microdollars_per_million": 1000000,
        "output_microdollars_per_million": 3000000,
        "source_url": "https://example.invalid/pricing",
        "checked_at": "2020-01-01T00:00:00Z",
        "expires_at": "2099-01-01T00:00:00Z",
    }
    raw["processing"].update(
        retries=0,
        accounting={
            "format": "latinitas-estimated-accounting",
            "version": 1,
            "kind": "estimated",
            "campaign_id": digest("development-replay"),
            "phase": "development",
            "purpose": "development",
            "estimator": "wire-padded/1",
            "service_revision": None,
            "acknowledges_no_guaranteed_cap": True,
            "pricing": [pricing],
        },
    )
    write(profile, raw)
    run = tmp_path / "development"
    call(
        "adapt",
        "--kind",
        "phrase-inputs",
        "--profile",
        str(profile),
        "--objectives",
        str(objectives),
        "--output",
        str(run),
    )
    card = call("preview", "--run", str(run))["cards"][0]
    shown = packet(run, card)
    evidence = evidence_file(tmp_path / "evidence.json", shown)
    args = review(run, card, shown["reviewed_sha256"], evidence, "--decision", "accepted", "--attest-human-review")
    recorded = runner.invoke(app, args)
    assert recorded.exit_code == 0, recorded.output
    assert json.loads(recorded.stdout)["report"] is None
    custody = (run / "accounting-custody.json").read_bytes()
    rejected = runner.invoke(
        app, ["pipeline", "export", "--run", str(run), "--output", str(tmp_path / "x.csv"), "--json"]
    )
    assert rejected.exit_code != 0 and "isolated" in rejected.output
    assert not (tmp_path / "x.csv").exists() and (run / "accounting-custody.json").read_bytes() == custody
