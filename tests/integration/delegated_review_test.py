"""Delegated agent review through the public commands; every agent and judgment here is synthetic."""

import csv
import hashlib
import json
import os
import re
import shutil
import sqlite3
import zipfile
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, Self

import click
import pytest
from cltk_fakes import install_v2
from grammar_pipeline_test import call, fixture, rebind, runner, write
from pipeline_human_review_test import record_review, states
from production_presentation_test import production_fixture

import latinitas_cards.acceptance_policy as acceptance_policy
import latinitas_cards.delegation_store as delegation_store
import latinitas_cards.pipeline_consumers as consumers
import latinitas_cards.pipeline_orchestration as orchestration
import latinitas_cards.preview_export as preview_export
from latinitas_cards.acceptance_presentation import layout_digest
from latinitas_cards.acceptance_records import digest
from latinitas_cards.cli import app
from latinitas_cards.cltk_library import Token, WorkerResult
from latinitas_cards.delegation_records import instant
from latinitas_cards.phrase_inputs import PhraseInputV2
from latinitas_cards.pipeline_batches import Batches
from latinitas_cards.pipeline_profile import RecipeOverrides, resolve_recipes
from latinitas_cards.profile import DeckProfile

TAG = "latinitas::acceptance::agent-delegated"
DONE = "2026-01-02T03:04:05Z"
type Json = dict[str, Any]


def delegation(*args: str) -> Json:
    result = runner.invoke(app, ["delegation", *args, "--json"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    return dict(json.loads(result.stdout))


def refused(code: str, *args: str) -> str:
    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == 1 and code in result.output, (args, result.output, result.exception)
    return result.output


def scope_entry(*recipes: str, scope: str = "synthetic-scope") -> Json:
    return {
        "input_kind": "pipeline",
        "source_name": "Synthetic deck",
        "inventory": {"kind": "csv-scope", "source_scope": scope},
        "recipes": list(recipes) or ["noun_declension"],
    }


def create(directory: Path, *entries: Json, extra: tuple[str, ...] = ()) -> str:
    scope = directory.parent / f"scope-{digest(entries)[:8]}.json"
    directory.parent.mkdir(parents=True, exist_ok=True)
    write(scope, list(entries) or [scope_entry()])
    made = delegation(
        "create",
        *("--project", "Synthetic project", "--commissioned-by", "Synthetic person"),
        *("--reference", "synthetic message", "--scope", str(scope), "--delegation", str(directory)),
        *("--confirm-statement", *extra),
    )
    return str(made["mandate"]["mandate_id"])


def two_nouns(root: Path) -> tuple[Path, Path, list[Json]]:
    """A run with two cards of one noun entry; no provider is configured."""
    profile, objectives, run = fixture(root)
    raw = json.loads(objectives.read_bytes())
    write(objectives, {**raw, "forms": [f for f in raw["forms"] if f["recipe"] == "noun_declension"]})
    call(
        *("adapt", "--kind", "phrase-inputs", "--profile", str(profile)),
        *("--objectives", str(objectives), "--output", str(run)),
    )
    return profile, run, call("preview", "--run", str(run))["cards"]


def request(run: Path, card: Json, stage: str = "blind") -> Json:
    ref = ("--note-id", card["note_id"], "--card-key", card["card_key"])
    return call("review-request", "--run", str(run), *ref, "--stage", stage)


def block(shown: Json, session: str, objects_to: str | None = None) -> Json:
    source = shown["packet"]["source_material"][0]
    quote = {"source": source["name"], "reference": "row", "version": "1", "text": source["text"]}
    return {
        "agent": {
            "name": f"agent {session}",
            "model": "synthetic-model/1",
            "configuration_sha256": digest("synthetic configuration"),
            "session_id": session,
        },
        "judgments": [
            {
                "assertion_id": a["id"],
                "verdict": "object" if a["id"] == objects_to else "pass",
                "reason": f"Not supported, says {session}." if a["id"] == objects_to else "Supported.",
                "evidence": [quote],
            }
            for a in shown["packet"]["projection"]["assertions"]
        ],
        "completed_at": DONE,
    }


def item(shown: Json, sessions: str, objects_to: str | None = None) -> Json:
    """One card's submission: an author session and one blind reviewer session."""
    review = {"stage": "blind", "input_sha256": shown["input_sha256"], **block(shown, f"{sessions}-blind", objects_to)}
    return {
        "projection": shown["packet"]["projection"],
        "excerpts": [],
        "author": block(shown, f"{sessions}-author"),
        "reviews": [review],
        "resolutions": [],
        "observations": [],
    }


def escalated(run: Path, card: Json, old: Json, session: str, disposition: str = "refuted") -> Json:
    """The same reviews with a second reviewer who answers every open objection."""
    shown = request(run, card, "escalation")
    judged = block(shown, session)
    return {
        **old,
        "reviews": [*old["reviews"], {"stage": "escalation", "input_sha256": shown["input_sha256"], **judged}],
        "resolutions": [
            {
                "objection_sha256": o["objection_sha256"],
                "disposition": disposition,
                "evidence": judged["judgments"][0]["evidence"],
                "confirmed_by_session": session,
                "withdrawal": {"session_id": o["session_id"], "withdrawn_at": DONE, "reason": "The quote settles it."}
                if disposition == "refuted"
                else None,
                "reason": "Checked against the quoted field.",
            }
            for o in shown["objections"]
        ],
    }


def submit(run: Path, mandate: str, *items: Json, extra: tuple[str, ...] = ()) -> Json:
    path = run.parent / "submission.json"
    write(path, list(items))
    return call("record-delegated", "--run", str(run), "--mandate", mandate, "--submission", str(path), *extra)


def outcome(run: Path, mandate: str, *items: Json) -> list[tuple[str, str]]:
    return [(c["state"], c["reason"]) for c in submit(run, mandate, *items)["cards"]]


def export(run: Path, name: str, *extra: str) -> Json:
    return call("export", "--run", str(run), "--output", str(run.parent / name), *extra)


def rows(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    columns = next(line.removeprefix("#columns:").split(",") for line in lines if line.startswith("#columns:"))
    return list(csv.DictReader((line for line in lines if not line.startswith("#")), fieldnames=columns))


def files(root: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def beside(profile: Path) -> Path:
    return profile.parent / ".latinitas" / "delegation"


def test_mandate_to_csv_with_one_card_blocked_until_its_objection_is_closed(tmp_path: Path) -> None:
    profile, run, (first, second) = two_nouns(tmp_path)
    mandate = create(beside(profile))
    # A mandate alone changes nothing: no new keys, a v1 receipt and no tag.
    untouched = call("preview", "--run", str(run))
    assert "delegation" not in untouched and "origin" not in untouched["cards"][0]
    empty = export(run, "empty.csv")
    assert empty["export_receipt"]["version"] == 1 and "delegation" not in empty
    before = files(run)

    shown = [request(run, c) for c in (first, second)]
    assert files(run) == before
    assert {m["name"] for m in shown[0]["packet"]["source_material"]} == {"n/ID", "n/Lemma", "n/Parts", "n/Meaning"}
    objected = item(shown[1], "two", objects_to="rendered")
    recorded = submit(run, mandate, item(shown[0], "one"), objected)
    assert (recorded["recorded"], recorded["accepted"], recorded["applied_to_anki"]) == (2, 1, False)
    assert [(c["state"], c["reason"]) for c in recorded["cards"]] == [
        ("accepted", "delegated-review/1-accepted"),
        ("withheld", "escalation_missing"),
    ]
    assert recorded["origin"] == "agent-delegated" and not any(c["warnings"] for c in recorded["cards"])
    assert before.items() <= files(run).items()

    current = call("preview", "--run", str(run))
    assert [(c["state"], c["reason"], c["origin"]) for c in current["cards"]] == [
        ("accepted", "accepted", "agent-delegated"),
        ("withheld", "escalation_missing", "agent-delegated"),
    ]
    held = current["delegation"]["cards"][1]
    assert [o["text"] for o in held["open_objections"]] == ["Not supported, says two-blind."]

    one = export(run, "one.csv", "--reconcile-receipt", empty["receipt_id"])
    (card,) = one["export_receipt"]["cards"]
    assert one["export_receipt"]["version"] == 2
    assert (card["acceptance"], card["mandate_id"], card["owned_tags"]) == ("agent-delegated", mandate, [TAG])
    assert card["decision_ids"] == [recorded["cards"][0]["decision_id"]]
    (row,) = rows(tmp_path / "one.csv")
    assert (row["LatinitasID"], row["CardKey"], row["Tags"]) == (first["note_id"], first["card_key"], TAG)

    # Two against one does not close an objection; its reviewer has to withdraw it.
    assert outcome(run, mandate, escalated(run, second, objected, "three", "unresolved")) == [
        ("withheld", "objection_unresolved")
    ]
    # A fresh pair of sessions cannot drop the objection either.
    assert outcome(run, mandate, item(shown[1], "four")) == [("withheld", "escalation_missing")]
    assert outcome(run, mandate, escalated(run, second, objected, "five")) == [
        ("accepted", "delegated-review/1-accepted")
    ]
    both = export(run, "both.csv", "--reconcile-receipt", one["receipt_id"])
    # The row that an earlier receipt holds is unchanged, so only the new one is written.
    assert [c["note_id"] for c in both["reconciliation"]["retained"]] == [first["note_id"]]
    assert both["export_receipt"]["ineligible"] == []
    assert [(r["LatinitasID"], r["Tags"]) for r in rows(tmp_path / "both.csv")] == [(second["note_id"], TAG)]


@pytest.fixture
def reviewed(tmp_path: Path) -> tuple[Path, Path, list[Json], Callable[..., Json]]:
    """A run with unreviewed cards and a builder whose items always use new sessions."""
    profile, run, cards = two_nouns(tmp_path)
    count = iter(range(1000))

    def fresh(card: Json = cards[0], objects_to: str | None = None) -> Json:
        return item(request(run, card), f"s{next(count)}", objects_to)

    return profile, run, cards, fresh


type Reviewed = tuple[Path, Path, list[Json], Callable[..., Json]]


def test_mandate_refusals_beside_an_eligible_control(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    store = beside(profile)
    noun = scope_entry()
    revoked = create(store, noun, extra=("--expires-at", "2098-01-01T00:00:00Z"))
    delegation(*("revoke", revoked, "--revoked-by", "Synthetic person", "--reason", "Test", "--delegation", str(store)))
    stream = {**noun, "inventory": {"kind": "stream", "stream_id": "synthetic-stream"}}
    package = {**noun, "inventory": {"kind": "files", "sha256s": [digest("package")]}}
    for mandate, code in (
        (digest("nobody made this"), "mandate_missing"),
        (create(store, noun, extra=("--expires-at", "2026-01-01T00:00:00Z")), "mandate_expired"),
        (revoked, "mandate_revoked"),
        (create(store, scope_entry("verb_production")), "mandate_scope"),
        (create(store, scope_entry("noun_declension", scope="Synthetic-Scope")), "mandate_scope"),
        # This CSV belongs to no stream.
        (create(store, stream), "mandate_scope"),
        (create(store, package), "mandate_scope"),
    ):
        assert outcome(run, mandate, fresh()) == [("withheld", code)]
        assert states(run)[card["note_id"], card["card_key"]] == ("withheld", code)
    # An extension that removes the recipe or lets the time run out ends the old mandate's effect.
    good = create(store, noun)
    assert outcome(run, good, fresh()) == [("accepted", "delegated-review/1-accepted")]
    extend = ("--reference", "second message", "--confirm-statement", "--delegation", str(store))
    longer = delegation("extend", good, "--expires-at", "2099-01-01T00:00:00Z", *extend)["mandate"]
    assert (longer["scope"], longer["previous_mandate_id"]) == ([noun], good)
    assert states(run)[card["note_id"], card["card_key"]] == ("accepted", "accepted")
    refused("mandate_conflict", "delegation", "extend", good, *extend)
    narrow = store.parent / "narrow.json"
    write(narrow, [scope_entry("verb_production")])
    delegation("extend", longer["mandate_id"], "--scope", str(narrow), *extend)
    assert states(run)[card["note_id"], card["card_key"]] == ("withheld", "mandate_scope")
    shown = delegation("show", good, "--delegation", str(store))
    assert [c["state"] for c in shown["chains"]] == ["active"] and len(shown["chains"][0]["mandates"]) == 3


def test_review_refusals_beside_an_eligible_control(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    mandate = create(beside(profile))

    same = fresh()
    same["reviews"][0]["agent"] = {**same["author"]["agent"], "name": "another name", "model": "another-model"}
    leaked = fresh()
    packet = request(run, card)["packet"]
    leaked["reviews"][0]["input_sha256"] = digest({**packet, "author": leaked["author"]})
    alone = {**fresh(), "reviews": []}
    partial = fresh()
    partial["reviews"][0]["judgments"].pop()
    invented = fresh()
    invented["author"]["judgments"][0]["evidence"][0] = {
        **invented["author"]["judgments"][0]["evidence"][0],
        "text": "not in the row",
    }
    for bad, code in (
        (same, "same_session"),
        (leaked, "review_input_mismatch"),
        (alone, "independent_review_missing"),
        (partial, "incomplete_coverage"),
        (invented, "evidence_not_in_source"),
    ):
        assert outcome(run, mandate, bad) == [("withheld", code)]
    # Refused records stay stored and do not lock the card for new sessions.
    assert outcome(run, mandate, fresh()) == [("accepted", "delegated-review/1-accepted")]
    assert len(list(run.glob("decisions/*/delegated-*.json"))) == 6

    before = files(run)
    own_state = {**fresh(), "state": "accepted"}
    write(run.parent / "bad.json", [fresh(), own_state])
    arguments = ("--run", str(run), "--mandate", mandate, "--submission", str(run.parent / "bad.json"))
    refused("submission_invalid", "pipeline", "record-delegated", *arguments)
    assert files(run) == before

    # An objection to the current wording counts even if its record is refused for another reason.
    assert outcome(run, digest("unknown"), fresh(objects_to="rendered")) == [("withheld", "mandate_missing")]
    assert states(run)[card["note_id"], card["card_key"]] == ("withheld", "mandate_missing")
    report = call("preview", "--run", str(run))["delegation"]["cards"][0]
    assert len(report["open_objections"]) == 1

    # Another source row changes what the reviewers saw.
    data = json.loads((run.parent / "inputs.json").read_bytes())
    data["entries"][1]["evidence"][0]["text"] = "Revised synthetic reference"
    old = fresh()
    rebind(profile, data)
    assert outcome(run, mandate, old) == [("withheld", "projection_changed")]


def test_damage_refuses_the_export_and_revokes_nothing(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    store = beside(profile)
    mandate = create(store)
    recorded = submit(run, mandate, fresh())
    done = export(run, "cards.csv")
    decision = Path(recorded["cards"][0]["decision_path"])
    revocation = store / "revocations" / f"{digest('damaged')}.json"
    ref = {"note_id": card["note_id"], "card_key": card["card_key"]}

    def damaged(code: str) -> None:
        before = files(run)
        refused(code, "pipeline", "export", "--run", str(run), "--output", str(run.parent / "cards.csv"))
        refused(
            code,
            *("pipeline", "export", "--run", str(run), "--output", str(run.parent / "new.csv")),
            *("--reconcile-receipt", done["receipt_id"]),
        )
        assert files(run) == before and not (run.parent / "new.csv").exists()
        listed = call("handoff", "--run", str(run))
        assert (listed["ineligible"], listed["undetermined"]) == ([], [ref])
        assert listed["delegation"]["export_refused"]["code"] == code

    original = decision.read_bytes()
    decision.write_bytes(original[:-20])
    damaged("digest_mismatch")
    decision.unlink()
    damaged("digest_mismatch")
    decision.write_bytes(original)
    revocation.parent.mkdir(exist_ok=True)
    revocation.write_text("{")
    damaged("delegation_store_damaged")
    revocation.unlink()
    (store / "mandates").rename(store / "moved")
    damaged("mandate_missing")
    (store / "moved").rename(store / "mandates")
    assert export(run, "cards.csv")["export_receipt"] == done["export_receipt"]
    # Two copies of the directory that extended one mandate do not merge.
    copy = store.with_name("copy")
    shutil.copytree(store, copy)
    for directory, year in ((store, 2098), (copy, 2099)):
        delegation(
            *("extend", mandate, "--expires-at", f"{year}-01-01T00:00:00Z", "--reference", "second message"),
            *("--confirm-statement", "--delegation", str(directory)),
        )
    before_merge = files(store)
    shutil.copytree(copy, store, dirs_exist_ok=True)
    damaged("mandate_conflict")
    for path in set(files(store)) - set(before_merge):
        path.unlink()
    assert export(run, "cards.csv")["export_receipt"] == done["export_receipt"]
    # The same directory under another name works once it is named.
    elsewhere = store.with_name("elsewhere")
    store.rename(elsewhere)
    refused("mandate_missing", "pipeline", "export", "--run", str(run), "--output", str(run.parent / "cards.csv"))
    again = export(run, "cards.csv", "--delegation", str(elsewhere))
    assert again["export_receipt"] == done["export_receipt"]


def test_damaged_card_without_an_export_waits_while_the_rest_is_exported(reviewed: Reviewed) -> None:
    profile, run, (card, sibling), fresh = reviewed
    mandate = create(beside(profile))
    record_review(run, sibling, "accepted", run.parent)
    decision = Path(submit(run, mandate, fresh())["cards"][0]["decision_path"])
    original = decision.read_bytes()
    decision.write_bytes(b"{")
    one = export(run, "one.csv")
    assert [c["note_id"] for c in one["export_receipt"]["cards"]] == [sibling["note_id"]]
    assert one["delegation"]["notes_kept_out_until_repair"] == [card["note_id"]]
    decision.write_bytes(original)
    both = export(run, "both.csv", "--reconcile-receipt", one["receipt_id"])
    assert [c["note_id"] for c in both["export_receipt"]["cards"]] == [card["note_id"]]
    assert both["export_receipt"]["version"] == 2 and both["export_receipt"]["ineligible"] == []


def test_revocation_lists_manual_work_and_a_new_mandate_reuses_the_reviews(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    store = beside(profile)
    old, control = create(store), create(store, extra=("--expires-at", "2099-01-01T00:00:00Z"))
    first = submit(run, old, fresh())["cards"][0]["decision_id"]
    done = export(run, "cards.csv")
    revoke = ("--revoked-by", "Synthetic person", "--reason", "Withdrawn", "--delegation", str(store))
    delegation("revoke", old, *revoke)
    ref = (card["note_id"], card["card_key"])
    assert states(run)[ref] == ("withheld", "mandate_revoked")
    refused("mandate_revoked", "delegation", "reauthorize", "--run", str(run), "--mandate", old)
    (action,) = call("handoff", "--run", str(run))["ineligible"]
    assert (action["reason"], action["resolution"]) == ("mandate_revoked", "manual")
    assert action["previous_decision_ids"] == [first]

    renewed = delegation("reauthorize", "--run", str(run), "--mandate", control)
    (row,) = renewed["cards"]
    assert (row["state"], row["reauthorized_from"], renewed["reauthorized"]) == ("accepted", first, 1)
    assert states(run)[ref] == ("accepted", "accepted")
    repeated = delegation("reauthorize", "--run", str(run), "--mandate", control)
    assert repeated["reauthorized"] == 0 and repeated["cards"][0]["state"] == "unchanged"
    # The installed card was exported under the revoked mandate, so its note still needs a person.
    left = export(run, "after.csv", "--reconcile-receipt", done["receipt_id"])
    assert left["exported"] == 0 and left["export_receipt"]["version"] == 2
    assert [a["note_id"] for a in left["export_receipt"]["ineligible"]] == [card["note_id"]]


def test_a_person_overrides_agents_in_both_directions(reviewed: Reviewed) -> None:
    profile, run, (card, sibling), fresh = reviewed
    mandate = create(beside(profile))
    submit(run, mandate, fresh(), fresh(sibling))
    ref, other = ((c["note_id"], c["card_key"]) for c in (card, sibling))
    record_review(run, card, "withheld", run.parent)
    assert states(run) == {ref: ("withheld", "human_refused"), other: ("accepted", "accepted")}
    assert outcome(run, mandate, fresh()) == [("withheld", "human_refused")]
    record_review(run, sibling, "accepted", run.parent)
    done = export(run, "cards.csv")
    # A human decision outranks the delegated one, so the row carries no delegated tag.
    (exported,) = done["export_receipt"]["cards"]
    assert (exported["note_id"], exported["acceptance"]) == (other[0], "human")
    assert [r["Tags"] for r in rows(run.parent / "cards.csv")] == [""]


def test_package_changes_keep_delegated_decisions_and_rule_changes_end_them(
    reviewed: Reviewed, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, run, (card, sibling), fresh = reviewed
    submit(run, create(beside(profile)), fresh())
    record_review(run, sibling, "accepted", run.parent)
    ref, human = ((c["note_id"], c["card_key"]) for c in (card, sibling))
    assert {s for s, _ in states(run).values()} == {"accepted"}
    with monkeypatch.context() as upgraded:
        for module in (acceptance_policy, consumers, orchestration):
            upgraded.setattr(module, "implementation_digest", lambda: "changed-implementation")
        assert states(run)[ref] == ("accepted", "accepted") and states(run)[human][0] == "withheld"
    with monkeypatch.context() as edited:
        edited.setattr(delegation_store, "_rules_sha256", lambda: digest("edited rules"))
        assert states(run)[ref] == ("withheld", "policy_changed") and states(run)[human] == ("accepted", "accepted")
    # A copied run is another run: its decisions were made elsewhere.
    copy = run.with_name("copied-run")
    shutil.copytree(run, copy)
    assert states(copy)[ref] == ("withheld", "run_mismatch") and states(run)[ref] == ("accepted", "accepted")


def test_a_person_can_lift_the_refusal_of_a_damaged_delegated_file(reviewed: Reviewed) -> None:
    profile, run, (card, sibling), fresh = reviewed
    mandate = create(beside(profile))
    recorded = submit(run, mandate, fresh(), fresh(sibling))
    done = export(run, "cards.csv")
    Path(recorded["cards"][0]["decision_path"]).write_bytes(b"{")
    again = ("--run", str(run), "--output", str(run.parent / "new.csv"), "--reconcile-receipt", done["receipt_id"])
    message = refused("digest_mismatch", "pipeline", "export", *again)
    assert "a person's acceptance" in message and "leaves this run for good" in message
    record_review(run, card, "accepted", run.parent)
    # The receipt names the damaged decision, so the note leaves; its sibling note stays.
    left = export(run, "new.csv", "--reconcile-receipt", done["receipt_id"])
    assert [a["note_id"] for a in left["export_receipt"]["ineligible"]] == [card["note_id"]]
    assert [c["note_id"] for c in left["reconciliation"]["retained"]] == [sibling["note_id"]]
    assert left["delegation"]["unreadable_decision_files"] == [recorded["cards"][0]["decision_path"]]


def test_the_exported_decision_keeps_its_id_until_it_no_longer_qualifies(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    store = beside(profile)
    ending, lasting = create(store), create(store, extra=("--expires-at", "2099-01-01T00:00:00Z"))
    first, second = (submit(run, m, fresh())["cards"][0]["decision_id"] for m in (ending, lasting))

    def used() -> str:
        return str(call("preview", "--run", str(run))["delegation"]["cards"][0]["decision_id"])

    assert used() == first
    narrow = store.parent / "narrow.json"
    write(narrow, [scope_entry("verb_production")])
    common = ("--reference", "later", "--confirm-statement", "--delegation", str(store))
    narrowed = delegation("extend", ending, "--scope", str(narrow), *common)["mandate"]["mandate_id"]
    assert used() == second
    done = export(run, "cards.csv")
    # The first decision qualifies again, yet the exported card does not change.
    write(narrow, [scope_entry()])
    delegation("extend", narrowed, "--scope", str(narrow), *common)
    assert used() == second
    assert call("handoff", "--run", str(run))["ineligible"] == []
    assert export(run, "cards.csv")["export_receipt"] == done["export_receipt"]


def test_run_resume_and_stage_export_share_the_checks_and_reports(tmp_path: Path) -> None:
    profile, objectives, _ = fixture(tmp_path)
    raw = json.loads(objectives.read_bytes())
    write(objectives, {**raw, "forms": [f for f in raw["forms"] if f["recipe"] == "noun_declension"]})
    output, inputs = tmp_path / "workflow", ("--profile", str(profile), "--objectives", str(objectives))
    started = call("run", *inputs, "--output", str(output), "--offline")
    assert "delegation" not in started and "Delegated" not in (output / "review.md").read_text()
    run = output / "run"
    card, sibling = call("preview", "--run", str(run))["cards"]
    mandate = create(beside(profile))
    recorded = submit(run, mandate, item(request(run, card), "a"), item(request(run, sibling), "b", "rendered"))
    exported = call(
        *("resume", "--run", str(run), "--offline"),
        *("--reconcile-receipt", started["file_export"]["receipt_id"]),
    )
    receipt = exported["file_export"]["export_receipt"]
    assert receipt["version"] == 2 and [c["mandate_id"] for c in receipt["cards"]] == [mandate]
    review_md = (output / "review.md").read_text()
    report = json.loads((output / "report.json").read_bytes())
    outcomes = {o["note_id"]: o for o in report["outcome_report"]["details"]["outcomes"] if o["card_key"]}
    accepted, held = outcomes[card["note_id"]], outcomes[sibling["note_id"]]
    assert accepted["origin"] == "agent-delegated" and accepted["policy_id"] == "delegated-review"
    assert (held["hold"], held["reason"]) == ("delegated_review", "escalation_missing")
    assert any("Not supported, says b-blind." in o for o in held["objections"])
    assert report["undetermined"] == [] and mandate in review_md and "not general linguistic validation" in review_md

    Path(recorded["cards"][0]["decision_path"]).write_bytes(b"{")
    before = files(output)
    refused("digest_mismatch", "pipeline", "resume", "--run", str(run), "--offline")
    refused("digest_mismatch", "pipeline", "stage", "export", "--run", str(run), "--offline")
    assert files(output) == before
    ref = ("--note-id", card["note_id"], "--card-key", card["card_key"])
    shown = call("review-packet", "--run", str(run), *ref)
    assert shown["undetermined"] == [{"note_id": card["note_id"], "card_key": card["card_key"]}]
    assert shown["current"]["reason"] == "digest_mismatch"
    # Refreshing the stored report exports nothing, so damage does not stop it.
    printed = call("stage", "select", "--run", str(run), "--offline")
    assert printed["undetermined"] == shown["undetermined"] and printed["installed_handoff"] == []


def test_acceptance_layout_shows_agents_and_never_a_person(tmp_path: Path) -> None:
    profile, objectives, run = fixture(tmp_path)
    raw = json.loads(objectives.read_bytes())
    write(objectives, {**raw, "forms": [f for f in raw["forms"] if f["recipe"] == "noun_declension"]})
    settings = json.loads(profile.read_bytes())
    layout = {"id": "acceptance-1", "version": 1, "template_sha256": layout_digest("grammar")}
    write(profile, {**settings, "layout": layout})
    call("confirm-layout", "--profile", str(profile), "--installed")
    call(
        *("adapt", "--kind", "phrase-inputs", "--profile", str(profile)),
        *("--objectives", str(objectives), "--output", str(run)),
    )
    card, sibling = call("preview", "--run", str(run))["cards"]
    mandate = create(beside(profile))
    objected = item(request(run, card), "a", "rendered")
    submit(run, mandate, objected)
    submit(run, mandate, escalated(run, card, objected, "b"))
    record_review(run, sibling, "accepted", tmp_path)
    receipt = export(run, "cards.csv")["export_receipt"]
    assert {c["note_id"]: c["acceptance"] for c in receipt["cards"]} == {
        card["note_id"]: "agent-delegated",
        sibling["note_id"]: "human",
    }
    text = {row["LatinitasID"]: row for row in rows(tmp_path / "cards.csv")}
    delegated, human = text[card["note_id"]], text[sibling["note_id"]]
    assert TAG in delegated["Tags"].split() and TAG not in human["Tags"].split()
    answer = " ".join(delegated.values())
    assert "Von Agenten im Auftrag geprüft" in answer and "keine allgemeine sprachliche Bestätigung" in answer
    # The first reviewer objected and withdrew it later, so the card must not claim a plain pass.
    assert "Agent (Autor): bestanden" in answer and "Agent (erste Prüfung): bestanden" not in answer
    assert "Menschlich geprüft" not in answer and "Agenten" not in " ".join(human.values())


def test_a_required_analysis_survives_upgrades_but_not_other_language_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def analyze(_: Any, text: str) -> WorkerResult:
        word = Token(text=text, start=0, end=len(text), lemma="amo", upos="VERB", feats="")
        return WorkerResult(normalized=text, tokens=(word,), models=(), error=None, network_attempts=0)

    profile, objectives = production_fixture(tmp_path)
    resources = install_v2(monkeypatch, tmp_path, analyze)
    inputs = ("--profile", str(profile), "--objectives", str(objectives), "--output", str(tmp_path / "workflow"))
    call("run", *inputs, "--prepare-only", "--offline", *resources)
    run = tmp_path / "workflow" / "run"
    mandate = create(beside(profile), scope_entry("verb_production"))
    (card,) = call("preview", "--run", str(run))["cards"]
    ref = (card["note_id"], card["card_key"])
    assert outcome(run, mandate, item(request(run, card), "early")) == [("withheld", "required_cltk_analysis")]
    call("stage", "analyze", "--run", str(run))
    # The analysis is checked for the current card; the reviewers' input does not depend on it.
    assert outcome(run, mandate, item(request(run, card), "later")) == [("accepted", "delegated-review/1-accepted")]
    assert states(run)[ref] == ("accepted", "accepted")
    with monkeypatch.context() as upgraded:
        for module in (acceptance_policy, consumers, orchestration):
            upgraded.setattr(module, "implementation_digest", lambda: "f" * 64)
        assert states(run)[ref] == ("accepted", "accepted")
    model = next((tmp_path / "models").rglob("*.pt"))
    trained = model.read_bytes()
    model.write_bytes(b"other synthetic model")
    assert states(run)[ref] == ("withheld", "required_cltk_analysis")
    model.write_bytes(trained)
    assert states(run)[ref] == ("accepted", "accepted")
    (analysis,) = (run / "analyses").glob("*.json")
    genuine = analysis.read_bytes()
    foreign = json.loads(genuine)
    foreign["versions"]["analyzer"] = "none/1"
    write(analysis, foreign)
    assert states(run)[ref] == ("withheld", "required_cltk_analysis")
    analysis.write_bytes(genuine)
    analysis.write_bytes(analysis.read_bytes()[:-2])
    assert states(run)[ref] == ("withheld", "required_cltk_analysis")


def test_mandate_commands_need_a_statement_and_an_intact_store(tmp_path: Path) -> None:
    store, scope = tmp_path / "delegation", tmp_path / "scope.json"
    write(scope, [scope_entry()])
    named = ("--project", "P", "--commissioned-by", "Someone", "--reference", "message", "--scope", str(scope))
    unconfirmed = runner.invoke(app, ["delegation", "create", *named, "--delegation", str(store)])
    assert unconfirmed.exit_code == 2 and "--confirm-statement" in click.unstyle(unconfirmed.output)
    refused("choose exactly one", "delegation", "create", *named, "--confirm-statement")
    refused("timestamp", "delegation", "create", *named, "--delegation", str(store), "--expires-at", "tomorrow")
    unknown = tmp_path / "unknown.json"
    for name in ("noun_declination", "authored/vocab"):
        write(unknown, [scope_entry("noun_declension", name)])
        wrong = (*named[:-1], str(unknown), "--delegation", str(store), "--confirm-statement")
        shown = refused(f"no pipeline card has the recipe '{name}'", "delegation", "create", *wrong)
        assert "noun_declension, adjective_declension" in shown and "curated/1" not in shown
    assert not store.exists()
    made = delegation("create", *named, "--delegation", str(store), "--confirm-statement")
    mandate, path = made["mandate"]["mandate_id"], Path(made["path"])
    authored = ("--input", str(tmp_path / "cards.jsonl"), "--namespace", "synthetic")
    refused("no reviews to reuse", "delegation", "reauthorize", "--mandate", mandate, *authored)
    revoke = ("--revoked-by", "Someone", "--reason", "Done", "--delegation", str(store))
    refused("mandate_missing", "delegation", "revoke", digest("other"), *revoke)
    again = ("--reference", "again", "--confirm-statement", "--delegation", str(store))
    refused("noun_declension, adjective", "delegation", "extend", mandate, *again, "--scope", str(unknown))
    # A damaged mandate can still be ended, but nothing else is written beside it.
    intact = path.read_bytes()
    path.write_bytes(b"{")
    extend = ("--reference", "again", "--confirm-statement", "--delegation", str(store))
    refused("delegation_store_damaged", "delegation", "extend", mandate, *extend)
    delegation("revoke", mandate, *revoke)
    path.write_bytes(intact)
    (chain,) = delegation("show", "--delegation", str(store))["chains"]
    assert chain["state"] == "mandate_revoked"
    refused("mandate_revoked", "delegation", "extend", mandate, *extend)


def test_a_recovered_export_keeps_the_history_at_receipt_version_2(
    reviewed: Reviewed, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, run, (human, agents), fresh = reviewed
    record_review(run, human, "accepted", run.parent)
    submit(run, create(beside(profile)), fresh(agents))

    def interrupted(*_: object) -> None:
        raise OSError("synthetic interruption")

    with monkeypatch.context() as stopped:
        stopped.setattr(Batches, "_finish", interrupted)
        everything = ("--run", str(run), "--output", str(run.parent / "all.csv"))
        refused("synthetic interruption", "pipeline", "export", *everything)
    # This request first completes the interrupted export, which holds the delegated card.
    one = export(run, "one.csv", "--output-limit", "1")["export_receipt"]
    assert len(rows(run.parent / "all.csv")) == 2
    assert [c["acceptance"] for c in one["cards"]] == ["human"] and one["version"] == 2


def test_a_repeated_export_reports_todays_delegated_state(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    mandate = create(beside(profile))
    record_review(run, card, "accepted", run.parent)
    first = export(run, "cards.csv")
    assert "delegation" not in first
    decision = Path(submit(run, mandate, fresh(objects_to="rendered"))["cards"][0]["decision_path"])
    repeated = export(run, "cards.csv")
    assert repeated["export_receipt"] == first["export_receipt"]
    assert [len(c["open_objections"]) for c in repeated["delegation"]["cards"]] == [1]
    decision.write_bytes(b"{")
    assert export(run, "cards.csv")["delegation"]["unreadable_decision_files"] == [str(decision)]


def test_an_unreadable_receipt_does_not_stop_objections_or_refusals(reviewed: Reviewed) -> None:
    profile, run, (card, sibling), fresh = reviewed
    mandate = create(beside(profile))
    submit(run, mandate, fresh(), fresh(sibling))
    receipt = run / "selection" / f"{export(run, 'cards.csv')['receipt_id']}.json"
    receipt.write_bytes(receipt.read_bytes()[:-20])
    assert outcome(run, mandate, fresh(objects_to="rendered")) == [("withheld", "escalation_missing")]
    assert record_review(run, sibling, "withheld", run.parent)["state"] == "withheld"
    again = ("--run", str(run), "--output", str(run.parent / "cards.csv"))
    refused(receipt.name, "pipeline", "export", *again)
    stopped = call("preview", "--run", str(run))["delegation"]["export_refused"]
    assert (stopped["code"], stopped["causes"]) == ("export_receipt_unreadable", [str(receipt)])


def test_one_card_that_cannot_be_written_does_not_drop_the_others(
    reviewed: Reviewed, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, run, (card, sibling), fresh = reviewed
    mandate = create(beside(profile))
    path = run.parent / "submission.json"
    write(path, [fresh(), fresh(sibling, objects_to="rendered")])
    genuine = delegation_store.save_decision

    def failing(folder: Any, record: Any) -> Path:
        if record.projection.note_id == card["note_id"]:
            raise OSError("synthetic full disk")
        return genuine(folder, record)

    monkeypatch.setattr("latinitas_cards.delegated_pipeline.save_decision", failing)
    arguments = ("--run", str(run), "--mandate", mandate, "--submission", str(path), "--json")
    result = runner.invoke(app, ["pipeline", "record-delegated", *arguments])
    assert result.exit_code == 1
    listed = json.loads(result.stdout)
    assert [c["state"] for c in listed["cards"]] == ["not_stored", "withheld"] and listed["recorded"] == 1
    assert "synthetic full disk" in listed["cards"][0]["reason"]
    assert len(list(run.glob("decisions/*/delegated-*.json"))) == 1


def test_an_unreadable_decision_folder_is_damage_and_not_a_missing_decision(reviewed: Reviewed) -> None:
    profile, run, (card, sibling), fresh = reviewed
    submit(run, create(beside(profile)), fresh())
    folder = Path(record_review(run, sibling, "accepted", run.parent)["decision_path"]).parent
    done = export(run, "cards.csv")
    again = ("--run", str(run), "--output", str(run.parent / "new.csv"), "--reconcile-receipt", done["receipt_id"])
    folder.chmod(0)
    try:
        refused("digest_mismatch", "pipeline", "export", *again)
        listed = call("handoff", "--run", str(run))
    finally:
        folder.chmod(0o755)
    waiting = {"note_id": sibling["note_id"], "card_key": sibling["card_key"]}
    assert (listed["ineligible"], listed["undetermined"]) == ([], [waiting])
    repaired = call("handoff", "--run", str(run))
    assert (repaired["ineligible"], repaired["undetermined"]) == ([], [])


def test_repeated_reauthorization_stores_one_copy_beside_a_live_mandate(reviewed: Reviewed) -> None:
    profile, run, _, fresh = reviewed
    store = beside(profile)
    old, new = create(store), create(store, extra=("--expires-at", "2099-01-01T00:00:00Z"))
    first = submit(run, old, fresh())["cards"][0]["decision_id"]
    results = [delegation("reauthorize", "--run", str(run), "--mandate", new) for _ in range(2)]
    assert [r["cards"][0]["state"] for r in results] == ["accepted", "unchanged"]
    copied = {p: json.loads(p.read_bytes()) for p in run.glob("decisions/*/delegated-*.json")}
    assert sorted(r["reauthorized_from"] or "" for r in copied.values()) == ["", first]


def test_damage_to_the_record_of_a_closed_objection_gives_no_manual_action(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    mandate = create(beside(profile))
    objection = Path(submit(run, mandate, fresh(objects_to="rendered"))["cards"][0]["decision_path"])
    assert outcome(run, mandate, escalated(run, card, fresh(), "second")) == [
        ("accepted", "delegated-review/1-accepted")
    ]
    export(run, "cards.csv")
    objection.write_bytes(b"{")
    listed = call("handoff", "--run", str(run))
    assert listed["ineligible"] == []
    assert listed["undetermined"] == [{"note_id": card["note_id"], "card_key": card["card_key"]}]


def test_a_human_refusal_keeps_its_origin_and_damage_to_it_is_no_acceptance(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    submit(run, create(beside(profile)), fresh())
    refusal = Path(record_review(run, card, "withheld", run.parent)["decision_path"])
    ref = (card["note_id"], card["card_key"])
    shown = call("review-packet", "--run", str(run), "--note-id", ref[0], "--card-key", ref[1])
    assert (shown["current"]["origin"], shown["current"]["reason"]) == ("human", "human_refused")
    assert shown["guidance"]["category"] == "linguistic"
    (report,) = call("preview", "--run", str(run))["delegation"]["cards"]
    assert report["human_refusal"]["decision_id"] and report["human_refusal"]["reviewer"]
    refusal.write_bytes(refusal.read_bytes()[:-20])
    assert states(run)[ref] == ("withheld", "digest_mismatch")


@pytest.mark.parametrize("event", ["revocation", "damage"])
def test_a_change_during_an_export_stops_the_publication(
    reviewed: Reviewed, monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    profile, run, _, fresh = reviewed
    store = beside(profile)
    mandate = create(store)
    submit(run, mandate, fresh())
    genuine = preview_export.serialize_anki_csv

    def interfering(*args: Any) -> bytes:
        if event == "revocation":
            named = ("--revoked-by", "Synthetic person", "--reason", "Withdrawn", "--delegation", str(store))
            delegation("revoke", mandate, *named)
        else:
            (store / "revocations").mkdir()
            (store / "revocations" / f"{digest('damaged')}.json").write_text("{")
        return genuine(*args)

    monkeypatch.setattr("latinitas_cards.pipeline_consumers.serialize_anki_csv", interfering)
    code = "eligibility changed" if event == "revocation" else "delegation_store_damaged"
    refused(code, "pipeline", "export", "--run", str(run), "--output", str(run.parent / "cards.csv"))
    assert not (run.parent / "cards.csv").exists()


def test_objections_that_look_alike_after_redaction_do_not_block_reports(tmp_path: Path) -> None:
    profile, objectives, _ = fixture(tmp_path)
    raw = json.loads(objectives.read_bytes())
    write(objectives, {**raw, "forms": [f for f in raw["forms"] if f["recipe"] == "noun_declension"]})
    output, inputs = tmp_path / "workflow", ("--profile", str(profile), "--objectives", str(objectives))
    call("run", *inputs, "--output", str(output), "--offline")
    run = output / "run"
    card = call("preview", "--run", str(run))["cards"][0]
    objected = item(request(run, card), "a")
    for number, judgment in enumerate(objected["reviews"][0]["judgments"][:2]):
        judgment.update(verdict="object", reason=f"Bearer token{number}")
    submit(run, create(beside(profile)), objected)
    report = call("stage", "select", "--run", str(run), "--offline")
    assert "token0" not in json.dumps(report)
    outcomes = report["outcome_report"]["details"]["outcomes"]
    held = next(o for o in outcomes if o["note_id"] == card["note_id"] and o["card_key"])
    assert len([o for o in held["objections"] if "agent-delegated" in o]) == 2


def two_cards_of_one_note(root: Path, layout: str = "grammar-v1", *, workflow: bool = False) -> tuple[Path, Path, Json]:
    """A run whose notes have a recognition and a translation card each: {note ID: [card, card]}."""
    profile, objectives, run = fixture(root, preset=None)
    choices = RecipeOverrides(include=("form_recognition",), exclude=("ppp_translation", "phrase_translation"))
    settings = json.loads(profile.read_bytes())
    settings.update(recipe_overrides=choices.model_dump(), recipes=resolve_recipes(None, choices))
    settings["selection"]["entries"] = ["n"]
    if layout == "acceptance-1":
        settings["layout"] = {"id": layout, "version": 1, "template_sha256": layout_digest("grammar")}
    write(profile, settings)
    write(objectives, {**json.loads(objectives.read_bytes()), "forms": []})
    if layout == "acceptance-1":
        call("confirm-layout", "--profile", str(profile), "--installed")
    inputs = ("--profile", str(profile), "--objectives", str(objectives))
    if workflow:
        call("run", *inputs, "--output", str(root / "workflow"), "--offline")
        run = root / "workflow" / "run"
    else:
        call("adapt", "--kind", "phrase-inputs", *inputs, "--output", str(run))
    notes: Json = {}
    for card in call("preview", "--run", str(run))["cards"]:
        notes.setdefault(card["note_id"], []).append(card)
    return profile, run, {note: cards for note, cards in notes.items() if len(cards) == 2}


FORMS = scope_entry("form_translation", "form_recognition")


@pytest.mark.parametrize("layout", ["grammar-v1", "acceptance-1"])
def test_two_origins_on_one_note_and_a_human_refusal_beside_a_damaged_store(tmp_path: Path, layout: str) -> None:
    profile, run, notes = two_cards_of_one_note(tmp_path, layout)
    (note, (agents, human)), *_ = notes.items()
    mandate = create(beside(profile), FORMS)
    recorded = submit(run, mandate, item(request(run, agents), "a"))
    record_review(run, human, "accepted", tmp_path)
    done = export(run, "cards.csv")["export_receipt"]
    origins = {c["card_key"]: c["acceptance"] for c in done["cards"]}
    assert origins == {agents["card_key"]: "agent-delegated", human["card_key"]: "human"}
    # `grammar-v1` marks a note with any delegated card; `acceptance-1` summarizes its cards.
    summary = TAG if layout == "grammar-v1" else "latinitas::acceptance::mixed"
    assert [r["Tags"].split()[0] for r in rows(tmp_path / "cards.csv")] == [summary]

    decision = Path(recorded["cards"][0]["decision_path"])
    original = decision.read_bytes()
    decision.write_bytes(b"{")
    listed = call("handoff", "--run", str(run))
    assert listed["ineligible"] == []
    assert {"note_id": note, "card_key": agents["card_key"]} in listed["undetermined"]
    decision.write_bytes(original)
    # Damage elsewhere does not hide what a person decided.
    store = beside(profile) / "revocations"
    store.mkdir(exist_ok=True)
    (store / f"{digest('damaged')}.json").write_text("{")
    record_review(run, agents, "withheld", tmp_path)
    listed = call("handoff", "--run", str(run))
    refusals = [a["reason"] for a in listed["ineligible"] if a["card_key"] == agents["card_key"]]
    assert refusals == ["human_refused"]
    assert agents["card_key"] not in [u["card_key"] for u in listed["undetermined"]]


def test_a_note_waits_whole_for_a_repair_and_later_batches_carry_its_tag(tmp_path: Path) -> None:
    _, _, notes = two_cards_of_one_note(tmp_path)
    (note, cards), *_ = notes.items()
    # A batch of one card: whichever is exported first, the note's tag must survive the second import.
    results = []
    for agents, human in (cards, cards[::-1]):
        copy = tmp_path / f"case-{agents['card_key'].split(':')[0]}"
        case_profile, case_run, _ = two_cards_of_one_note(copy)
        mandate = create(beside(case_profile), FORMS)
        recorded = submit(case_run, mandate, item(request(case_run, agents), "a"))
        record_review(case_run, human, "accepted", copy)
        decision = Path(recorded["cards"][0]["decision_path"])
        original = decision.read_bytes()
        decision.write_bytes(b"{")
        waiting = export(case_run, "waiting.csv")
        assert waiting["export_receipt"]["cards"] == []
        assert waiting["delegation"]["notes_kept_out_until_repair"] == [note]
        decision.write_bytes(original)
        first = export(case_run, "first.csv", "--reconcile-receipt", waiting["receipt_id"], "--output-limit", "1")
        export(case_run, "second.csv", "--after-receipt", first["receipt_id"], "--output-limit", "1")
        results.append((first["cards"][0]["card_key"] == agents["card_key"], rows(copy / "first.csv")[0]["Tags"]))
        assert [r["Tags"] for r in rows(copy / "second.csv")] == [TAG]
    assert sorted(results) == [(False, ""), (True, TAG)]


def test_an_intact_revocation_counts_beside_damage(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    store = beside(profile)
    mandate = create(store)
    decision = Path(submit(run, mandate, fresh())["cards"][0]["decision_path"])
    export(run, "cards.csv")
    named = ("--revoked-by", "Synthetic person", "--reason", "Withdrawn", "--delegation", str(store))
    delegation("revoke", mandate, *named)
    assert call("preview", "--run", str(run))["delegation"]["notes_leaving_run_at_next_export"] == [card["note_id"]]
    original = decision.read_bytes()
    extra = store / "revocations" / f"{digest('damaged')}.json"
    for damage in (decision, extra):
        damage.write_bytes(b"{")
        listed = call("handoff", "--run", str(run))
        assert [a["reason"] for a in listed["ineligible"]] == ["mandate_revoked"] and listed["undetermined"] == []
        decision.write_bytes(original)


@pytest.mark.parametrize("sibling_exported", [True, False])
def test_a_revoked_sibling_changes_the_summary_tag_whatever_else_is_damaged(
    tmp_path: Path, sibling_exported: bool
) -> None:
    profile, run, notes = two_cards_of_one_note(tmp_path, "acceptance-1")
    (note, (agents, human)), *_ = notes.items()
    store = beside(profile)
    mandate = create(store, FORMS)
    recorded = submit(run, mandate, item(request(run, agents), "a"))
    record_review(run, human, "accepted", tmp_path)
    done = export(run, "cards.csv", *(() if sibling_exported else ("--output-limit", "1")))
    both = [{"note_id": note, "card_key": c["card_key"]} for c in done["export_receipt"]["cards"]]
    assert len(both) == 1 + sibling_exported and human["card_key"] in [c["card_key"] for c in both]
    revocations = store / "revocations"
    revocations.mkdir(exist_ok=True)
    damage = revocations / f"{digest('damaged')}.json"
    damage.write_text("{")

    def by_key(refs: list[Json]) -> list[Json]:
        return sorted(refs, key=lambda r: str(r["card_key"]))

    # The human card differs only by the note's tag, so it waits with the damaged one.
    listed = call("handoff", "--run", str(run))
    assert (listed["ineligible"], by_key(listed["undetermined"])) == ([], by_key(both))
    damage.unlink()
    assert recorded["accepted"] == 1 and call("handoff", "--run", str(run))["undetermined"] == []
    named = ("--revoked-by", "Synthetic person", "--reason", "Withdrawn", "--delegation", str(store))
    delegation("revoke", mandate, *named)
    damage.write_text("{")
    listed = call("handoff", "--run", str(run))
    assert {a["card_key"] for a in listed["ineligible"]} == {c["card_key"] for c in both}
    assert listed["undetermined"] == []


def test_a_note_that_waits_for_a_repair_is_not_reported_as_exported(tmp_path: Path) -> None:
    profile, run, notes = two_cards_of_one_note(tmp_path, workflow=True)
    (note, (agents, human)), (_, (other, _)), *_ = notes.items()
    recorded = submit(run, create(beside(profile), FORMS), item(request(run, agents), "a"))
    for card in (human, other):
        record_review(run, card, "accepted", tmp_path)
    Path(recorded["cards"][0]["decision_path"]).write_bytes(b"{")
    (first,) = set(json.loads((run / "selection" / "index.json").read_bytes())["requests"].values())
    resumed = call("resume", "--run", str(run), "--offline", "--reconcile-receipt", first)
    assert [c["note_id"] for c in resumed["file_export"]["cards"]] == [other["note_id"]]
    assert resumed["file_export"]["delegation"]["notes_kept_out_until_repair"] == [note]
    outcomes = {(o["note_id"], o["card_key"]): o for o in resumed["outcome_report"]["details"]["outcomes"]}
    assert outcomes[other["note_id"], other["card_key"]]["outcome"] == "exported"
    waiting = outcomes[note, human["card_key"]]
    assert (waiting["outcome"], waiting["reason"]) == ("withheld", "note_waits_for_repair")
    assert (waiting["origin"], waiting["hold"]) == ("human", "delegated_review")
    assert waiting["guidance"]["reason"] == "note_waits_for_repair"


def test_reauthorization_copies_only_accepted_records_and_the_oldest_first(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    store = beside(profile)
    good = create(store)
    # A record that its mandate never covered was refused; another mandate cannot turn it into an acceptance.
    assert outcome(run, create(store, scope_entry("verb_production")), fresh()) == [("withheld", "mandate_scope")]
    before = files(run)
    refused_copy = delegation("reauthorize", "--run", str(run), "--mandate", good)
    assert (refused_copy["reauthorized"], refused_copy["cards"][0]["state"]) == (0, "withheld")
    assert files(run) == before
    first = submit(run, good, fresh())["cards"][0]["decision_id"]
    submit(run, good, fresh())
    new = create(store, extra=("--expires-at", "2099-01-01T00:00:00Z"))
    (row,) = delegation("reauthorize", "--run", str(run), "--mandate", new)["cards"]
    (path,) = run.glob(f"decisions/*/delegated-{row['decision_id']}.json")
    assert json.loads(path.read_bytes())["reauthorized_from"] == row["reauthorized_from"] == first


def test_reviewers_see_no_objections_before_the_escalation(reviewed: Reviewed) -> None:
    profile, run, (card, sibling), fresh = reviewed
    mandate = create(beside(profile))
    unbound = fresh(objects_to="rendered")
    unbound["reviews"][0]["input_sha256"] = digest("another packet")
    (row,) = submit(run, mandate, unbound)["cards"]
    assert [w["code"] for w in row["warnings"]] == ["review_input_unconfirmed"]
    shown = request(run, card)
    assert shown["objections"] == [] and "Not supported" not in json.dumps(shown)
    assert len(request(run, card, "escalation")["objections"]) == 1
    ref = ("--note-id", sibling["note_id"], "--card-key", sibling["card_key"], "--stage", "escalation")
    refused("review_input_mismatch", "pipeline", "review-request", "--run", str(run), *ref)
    Path(row["decision_path"]).write_bytes(b"{")
    ref = ("--note-id", card["note_id"], "--card-key", card["card_key"], "--stage", "escalation")
    refused("digest_mismatch", "pipeline", "review-request", "--run", str(run), *ref)


def test_a_late_objection_is_stored_while_the_source_file_is_missing(reviewed: Reviewed) -> None:
    profile, run, (card, _), fresh = reviewed
    mandate = create(beside(profile))
    late = fresh(objects_to="rendered")
    submit(run, mandate, fresh())
    deck = run.parent / "deck.csv"
    original = deck.read_bytes()
    deck.unlink()
    recorded = submit(run, mandate, late)
    assert recorded["cards"][0]["reason"] == "projection_changed" and recorded["current_cards_unavailable"]
    deck.write_bytes(original)
    # The card was accepted before; the objection withholds it now.
    assert states(run)[card["note_id"], card["card_key"]][0] == "withheld"
    (report,) = call("preview", "--run", str(run))["delegation"]["cards"]
    assert len(report["open_objections"]) == 1


def test_a_named_delegation_directory_is_used_by_every_command(reviewed: Reviewed) -> None:
    _, run, (card, _), fresh = reviewed
    store = run.parent / "shared" / "delegation"
    mandate, ref = create(store), (card["note_id"], card["card_key"])
    # Without the option the mandate is missing, and the refused record stays refused.
    assert outcome(run, mandate, fresh()) == [("withheld", "mandate_missing")]
    named = ("--delegation", str(store))
    assert call("preview", "--run", str(run), *named)["cards"][0]["reason"] == "recorded_withheld"
    assert submit(run, mandate, fresh(), extra=named)["accepted"] == 1
    export(run, "cards.csv", *named)
    assert call("preview", "--run", str(run), *named)["cards"][0]["state"] == "accepted"
    assert states(run)[ref] == ("withheld", "mandate_missing")
    listed = call("handoff", "--run", str(run), *named)
    assert (listed["undetermined"], listed["delegation"]["directory"]) == ([], str(store))


def test_no_export_goes_among_the_mandates(reviewed: Reviewed, monkeypatch: pytest.MonkeyPatch) -> None:
    profile, run, _, fresh = reviewed
    named = run.parent / "shared" / "agents"
    mandate = create(named)
    submit(run, mandate, fresh(), extra=("--delegation", str(named)))
    create(beside(profile))
    alias, folder_alias = run.parent / "alias", run.parent / "folder-alias"
    alias.symlink_to(named / "mandates")
    folder_alias.symlink_to(beside(profile).parent)
    monkeypatch.chdir(run.parent)
    before = files(run.parent)
    for folder in (
        named / "mandates",
        alias,
        folder_alias / "delegation" / "mandates",
        beside(profile),
        Path(os.path.relpath(beside(profile) / "mandates", run.parent)),
    ):
        output = folder / "cards.json"
        shown = refused(
            "among the delegation mandates",
            *("pipeline", "export", "--run", str(run), "--output", str(output), "--delegation", str(named)),
        )
        assert "cards.json" in shown
    started = ("--profile", str(profile), "--output", str(beside(profile) / "mandates" / "new"), "--offline")
    refused("among the delegation mandates", "pipeline", "run", *started)
    streams = ("--profile", str(profile), "--output", "deck.json.streams/stream-1/new", "--offline")
    refused("source stream", "pipeline", "run", *streams)
    named_like_state = ("--profile", str(profile), "--output", "deck.csv.claims.json", "--offline")
    refused("own files", "pipeline", "run", *named_like_state)
    assert files(run.parent) == before
    # A named directory can be a project folder; only the folders in it that hold the records are closed.
    assert export(run, "shared/agents/cards.csv", "--delegation", str(named))["exported"] == 1


def test_a_csv_mandate_needs_the_identity_file_beside_the_source(tmp_path: Path) -> None:
    profile, objectives, run = fixture(tmp_path)
    raw = json.loads(objectives.read_bytes())
    write(objectives, {**raw, "forms": [f for f in raw["forms"] if f["recipe"] == "noun_declension"]})
    (tmp_path / "other.json").write_bytes((tmp_path / "deck.csv.latinitas.json").read_bytes())
    inputs = {**json.loads((tmp_path / "inputs.json").read_bytes()), "manifest": "other.json"}
    rebind(profile, inputs)
    arguments = ("--profile", str(profile), "--objectives", str(objectives), "--output", str(run))
    call("adapt", "--kind", "phrase-inputs", *arguments)
    card = call("preview", "--run", str(run))["cards"][0]
    shown = item(request(run, card), "a")
    assert outcome(run, create(beside(profile)), shown) == [("withheld", "mandate_scope")]


def test_a_package_is_covered_only_by_its_exact_bytes(tmp_path: Path) -> None:
    profile, objectives, run = fixture(tmp_path)
    raw = json.loads(objectives.read_bytes())
    write(objectives, {**raw, "forms": [f for f in raw["forms"] if f["recipe"] == "noun_declension"]})
    header, *notes = csv.reader((tmp_path / "deck.csv").open(encoding="utf-8"))
    collection, package = tmp_path / "collection.anki2", tmp_path / "deck.apkg"
    with closing(sqlite3.connect(collection)) as db, db:
        db.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, guid TEXT, mid INTEGER, tags TEXT, flds TEXT)")
        db.execute("CREATE TABLE notetypes (id INTEGER PRIMARY KEY, name TEXT)")
        db.execute("CREATE TABLE fields (ntid INTEGER, ord INTEGER, name TEXT)")
        db.execute("INSERT INTO notetypes VALUES (10, 'Vocabulary')")
        db.executemany("INSERT INTO fields VALUES (10, ?, ?)", enumerate(header))
        values = [(i, note[0], "\x1f".join(note)) for i, note in enumerate(notes, 1)]
        db.executemany("INSERT INTO notes VALUES (?, ?, 10, '', ?)", values)
    with zipfile.ZipFile(package, "w") as archive:
        archive.write(collection, collection.name)
    inputs = {**json.loads((tmp_path / "inputs.json").read_bytes()), "source": package.name, "manifest": None}
    deck = DeckProfile.model_validate_json((tmp_path / "deck-profile.json").read_bytes())
    bound = consumers.input_binding(PhraseInputV2.model_validate(inputs), deck, package.read_bytes(), "synthetic-scope")
    write(tmp_path / "inputs.json", {**inputs, "binding": bound.model_dump()})
    settings = json.loads(profile.read_bytes())
    for listed in settings["inputs"]:
        listed["path"] = package.name if listed["path"] == "deck.csv" else listed["path"]
        listed["sha256"] = hashlib.sha256((tmp_path / listed["path"]).read_bytes()).hexdigest()
    write(profile, settings)
    arguments = ("--profile", str(profile), "--objectives", str(objectives), "--output", str(run))
    call("adapt", "--kind", "phrase-inputs", *arguments)
    card = call("preview", "--run", str(run))["cards"][0]
    for number, (content, expected) in enumerate(
        (
            (b"another package", ("withheld", "mandate_scope")),
            (package.read_bytes(), ("accepted", "delegated-review/1-accepted")),
        )
    ):
        inventory = {"kind": "files", "sha256s": [hashlib.sha256(content).hexdigest()]}
        mandate = create(beside(profile), {**scope_entry(), "inventory": inventory})
        assert outcome(run, mandate, item(request(run, card), f"s{number}")) == [expected]


def test_a_reworded_card_needs_manual_work_even_if_its_decision_file_is_damaged(tmp_path: Path) -> None:
    profile, run, notes = two_cards_of_one_note(tmp_path)
    (note, (agents, human)) = next(
        (n, cards) for n, cards in notes.items() if any("puellam" in c["prompt"] for c in cards)
    )
    recorded = submit(run, create(beside(profile), FORMS), item(request(run, agents), "a"))
    record_review(run, human, "accepted", tmp_path)
    export(run, "cards.csv")
    deck = tmp_path / "deck.csv"
    deck.write_text(deck.read_text(encoding="utf-8").replace("puellam", "pueram"), encoding="utf-8")
    inputs = json.loads((tmp_path / "inputs.json").read_text(encoding="utf-8").replace("puellam", "pueram"))
    rebind(profile, inputs)
    Path(recorded["cards"][0]["decision_path"]).write_bytes(b"{")
    listed = call("handoff", "--run", str(run), "--profile", str(profile))
    assert {(a["note_id"], a["card_key"]) for a in listed["ineligible"]} == {
        (note, c["card_key"]) for c in (agents, human)
    }
    assert listed["undetermined"] == []


def test_a_sibling_that_a_person_refused_changes_the_summary_tag_beside_a_damaged_store(tmp_path: Path) -> None:
    profile, run, notes = two_cards_of_one_note(tmp_path, "acceptance-1")
    (_, (agents, human)), *_ = notes.items()
    store = beside(profile)
    submit(run, create(store, FORMS), item(request(run, agents), "a"))
    record_review(run, human, "accepted", tmp_path)
    (exported,) = export(run, "cards.csv", "--output-limit", "1")["export_receipt"]["cards"]
    assert exported["card_key"] == human["card_key"]
    record_review(run, agents, "withheld", tmp_path)
    (mandate,) = (store / "mandates").glob("*.json")
    for damaged in (False, True):
        if damaged:
            mandate.write_bytes(b"{")
        listed = call("handoff", "--run", str(run))
        assert [a["card_key"] for a in listed["ineligible"]] == [human["card_key"]]
        assert listed["undetermined"] == []


def test_an_open_objection_counts_beside_a_missing_mandate(reviewed: Reviewed) -> None:
    profile, run, _, fresh = reviewed
    store = beside(profile)
    mandate = create(store)
    submit(run, mandate, fresh())
    export(run, "cards.csv")
    submit(run, mandate, fresh(objects_to="rendered"))
    (store / "mandates").rename(store / "moved")
    listed = call("handoff", "--run", str(run))
    assert [a["reason"] for a in listed["ineligible"]] == ["escalation_missing"] and listed["undetermined"] == []


def test_a_damaged_file_of_an_unknown_card_names_no_note(reviewed: Reviewed) -> None:
    profile, run, _, fresh = reviewed
    submit(run, create(beside(profile)), fresh())
    stray = run / "decisions" / digest("unknown card") / f"delegated-{digest('stray')}.json"
    stray.parent.mkdir()
    stray.write_bytes(b"{")
    report = call("preview", "--run", str(run))["delegation"]
    assert (report["notes_kept_out_until_repair"], report["export_refused"]) == ([], None)
    assert report["unreadable_decision_files"] == [str(stray)]


@pytest.mark.parametrize(("whole", "mode"), [(False, 0), (True, 0), (True, 0o400)])
def test_an_unreadable_folder_with_the_only_delegated_record_stops_the_export(
    reviewed: Reviewed, whole: bool, mode: int
) -> None:
    profile, run, (card, _), fresh = reviewed
    record_review(run, card, "accepted", run.parent)
    done = export(run, "cards.csv")
    objection = submit(run, create(beside(profile)), fresh(objects_to="rendered"))["cards"][0]
    folder = Path(objection["decision_path"]).parent
    locked = folder.parent if whole else folder
    again = ("--run", str(run), "--output", str(run.parent / "new.csv"), "--reconcile-receipt", done["receipt_id"])
    locked.chmod(mode)
    try:
        refused("digest_mismatch", "pipeline", "export", *again)
        listed = call("handoff", "--run", str(run))
        assert {c["state"] for c in call("preview", "--run", str(run))["cards"]} == {"withheld"}
    finally:
        locked.chmod(0o755)
    waiting = {"note_id": card["note_id"], "card_key": card["card_key"]}
    assert (listed["ineligible"], listed["undetermined"]) == ([], [waiting])
    # With mode 0400 the folder can still be listed, so the report names the card's own folder.
    named = folder.parent if whole and mode == 0 else folder
    assert str(named) in listed["delegation"]["unreadable_decision_files"]
    # The person's acceptance still outranks the agents' objection after the repair.
    repaired = export(run, "new.csv", "--reconcile-receipt", done["receipt_id"])
    assert repaired["export_receipt"]["ineligible"] == []


def test_an_unreadable_folder_does_not_stop_the_review_of_other_cards(reviewed: Reviewed) -> None:
    profile, run, (card, sibling), fresh = reviewed
    folder = Path(record_review(run, sibling, "accepted", run.parent)["decision_path"]).parent
    mandate, reviews = create(beside(profile)), fresh()
    folder.chmod(0)
    try:
        assert outcome(run, mandate, reviews) == [("accepted", "delegated-review/1-accepted")]
        assert request(run, card)["input_sha256"] == reviews["reviews"][0]["input_sha256"]
        ref = ("--note-id", card["note_id"], "--card-key", card["card_key"])
        assert call("review-packet", "--run", str(run), *ref)["current"]["origin"] == "agent-delegated"
    finally:
        folder.chmod(0o755)


@pytest.mark.parametrize("exported", [True, False])
def test_decisions_that_cannot_be_listed_leave_no_manual_action_after_the_repair(
    tmp_path: Path, exported: bool
) -> None:
    profile, run, notes = two_cards_of_one_note(tmp_path, "acceptance-1")
    (_, (agents, human)), *_ = notes.items()
    store = beside(profile)
    submit(run, create(store, FORMS), item(request(run, agents), "a"))
    record_review(run, human, "accepted", tmp_path)
    earlier: tuple[str, ...] = ()
    if exported:
        done = export(run, "one.csv", "--output-limit", "1")
        assert [c["card_key"] for c in done["export_receipt"]["cards"]] == [human["card_key"]]
        earlier = ("--reconcile-receipt", done["receipt_id"])
    again = ("--run", str(run), "--output", str(tmp_path / "new.csv"), *earlier)
    (mandate,) = (store / "mandates").glob("*.json")
    original = mandate.read_bytes()
    # The files can still be opened by name, but nobody can tell which ones there are.
    (run / "decisions").chmod(0o300)
    try:
        refused("digest_mismatch", "pipeline", "export", *again)
        shown = call("preview", "--run", str(run))["delegation"]
        assert shown["unreadable_decision_files"] == shown["export_refused"]["causes"] == [str(run / "decisions")]
        assert call("handoff", "--run", str(run))["ineligible"] == []
        # A damaged decision comes before a damaged delegation directory.
        mandate.write_bytes(b"{")
        refused("digest_mismatch", "pipeline", "export", *again)
    finally:
        (run / "decisions").chmod(0o755)
        mandate.write_bytes(original)
    assert not (tmp_path / "new.csv").exists()
    assert export(run, "new.csv", *earlier)["export_receipt"]["ineligible"] == []


@pytest.mark.parametrize("stored_as", ["review", "unanalysed", "damaged", "damaged with an old time"])
def test_a_human_refusal_counts_although_the_clock_was_set_back(
    reviewed: Reviewed, monkeypatch: pytest.MonkeyPatch, stored_as: str
) -> None:
    profile, run, (card, sibling), fresh = reviewed
    submit(run, create(beside(profile)), fresh(), fresh(sibling))
    acceptance = Path(record_review(run, card, "accepted", run.parent)["decision_path"])
    if stored_as == "unanalysed":
        acceptance = acceptance.rename(acceptance.with_name("unanalysed.json"))
    content = acceptance.read_bytes()
    accepted_at = json.loads(content)["created_at"]
    if stored_as.startswith("damaged"):
        acceptance.write_bytes(b"{")
    if stored_as.endswith("old time"):
        # The clock was already set back when the file was damaged.
        yesterday = acceptance.stat().st_mtime - 86_400
        os.utime(acceptance, (yesterday, yesterday))
    # An upgrade makes the acceptance outdated, so the card can be reviewed again.
    for module in (acceptance_policy, consumers, orchestration):
        monkeypatch.setattr(module, "implementation_digest", lambda: "changed-implementation")

    class SetBack(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Self:
            return super().now(tz) - timedelta(days=1)

    monkeypatch.setattr("latinitas_cards.human_review.datetime", SetBack)
    refusal = json.loads(Path(record_review(run, card, "withheld", run.parent)["decision_path"]).read_bytes())
    acceptance.write_bytes(content)
    assert instant(refusal["created_at"]) > instant(accepted_at)
    ref, other = ((c["note_id"], c["card_key"]) for c in (card, sibling))
    assert states(run) == {ref: ("withheld", "human_refused"), other: ("accepted", "accepted")}
    report = next(
        c for c in call("preview", "--run", str(run))["delegation"]["cards"] if c["note_id"] == card["note_id"]
    )
    assert report["human_refusal"]["decision_id"] == refusal["decision_id"]
    assert [c["note_id"] for c in export(run, "cards.csv")["export_receipt"]["cards"]] == [sibling["note_id"]]


def test_a_card_folder_replaced_by_a_file_stops_the_export_until_the_repair(reviewed: Reviewed) -> None:
    profile, run, (card, sibling), fresh = reviewed
    submit(run, create(beside(profile)), fresh())
    folder = Path(record_review(run, sibling, "accepted", run.parent)["decision_path"]).parent
    done = export(run, "cards.csv")
    again = ("--run", str(run), "--output", str(run.parent / "new.csv"), "--reconcile-receipt", done["receipt_id"])
    moved = folder.rename(run.parent / "moved")
    folder.write_text("not a folder")
    assert str(folder) in refused("digest_mismatch", "pipeline", "export", *again)
    listed = call("handoff", "--run", str(run))
    waiting = {"note_id": sibling["note_id"], "card_key": sibling["card_key"]}
    assert (listed["ineligible"], listed["undetermined"]) == ([], [waiting])
    folder.unlink()
    moved.rename(folder)
    repaired = export(run, "new.csv", "--reconcile-receipt", done["receipt_id"])
    assert repaired["export_receipt"]["ineligible"] == []
    assert {c["note_id"] for c in repaired["reconciliation"]["retained"]} == {card["note_id"], sibling["note_id"]}


def test_a_dangling_decisions_link_stops_the_export_until_the_repair(reviewed: Reviewed) -> None:
    profile, run, (card, sibling), fresh = reviewed
    record_review(run, card, "accepted", run.parent)
    done = export(run, "cards.csv")
    # The only delegated record belongs to another card than the exported one.
    submit(run, create(beside(profile)), fresh(sibling, objects_to="rendered"))
    again = ("--run", str(run), "--output", str(run.parent / "new.csv"), "--reconcile-receipt", done["receipt_id"])
    decisions = run / "decisions"
    moved = decisions.rename(run.parent / "moved")
    decisions.symlink_to(run.parent / "missing")
    assert str(decisions) in refused("digest_mismatch", "pipeline", "export", *again)
    listed = call("handoff", "--run", str(run))
    waiting = {"note_id": card["note_id"], "card_key": card["card_key"]}
    assert (listed["ineligible"], listed["undetermined"]) == ([], [waiting])
    decisions.unlink()
    moved.rename(decisions)
    repaired = export(run, "new.csv", "--reconcile-receipt", done["receipt_id"])
    assert repaired["export_receipt"]["ineligible"] == []
    assert [c["note_id"] for c in repaired["reconciliation"]["retained"]] == [card["note_id"]]


def test_a_recognition_card_passes_with_a_quote_from_the_packaged_grammar(tmp_path: Path) -> None:
    profile, objectives, run = fixture(tmp_path)
    settings = json.loads(profile.read_bytes())
    chosen = RecipeOverrides(include=("form_recognition",), exclude=())
    recipes = resolve_recipes(settings["preset"], chosen)
    write(profile, {**settings, "recipe_overrides": chosen.model_dump(), "recipes": recipes})
    inputs = ("--profile", str(profile), "--objectives", str(objectives), "--output", str(run))
    call("adapt", "--kind", "phrase-inputs", *inputs)
    card = next(c for c in call("preview", "--run", str(run))["cards"] if c["prompt"].startswith("puellā\nBestimme"))
    shown = request(run, card)
    assert (
        "Ablativ" in shown["packet"]["projection"]["answer"] and "Femininum" in shown["packet"]["projection"]["answer"]
    )
    reference = "Bennett, New Latin Grammar (1918), section 20"
    analysis = {
        "source": reference,
        "reference": "Porta",
        "version": "1918",
        "text": "Abl.\nportā\nwith, by, from, in a gate",
    }
    gender = {**analysis, "reference": "Rule", "text": "are of the Feminine Gender"}
    reviews = item(shown, "a")
    for judged in (reviews["author"], *reviews["reviews"]):
        for judgment in judged["judgments"]:
            if judgment["assertion_id"] != "source":
                judgment["evidence"] = [analysis, gender]
    mandate = create(beside(profile), scope_entry("form_recognition"))
    assert outcome(run, mandate, reviews) == [("accepted", "delegated-review/1-accepted")]


def test_the_example_in_the_guide_closes_its_objection(reviewed: Reviewed) -> None:
    profile, run, (card, _), _ = reviewed
    guide = (Path(__file__).parents[2] / "docs/delegated-review.md").read_text(encoding="utf-8")
    section = guide.split("### Example with a closed objection", 1)[1]
    (example,) = json.loads(section.split("```json\n", 1)[1].split("```", 1)[0])
    blind = request(run, card)
    example["projection"] = blind["packet"]["projection"]
    example["reviews"][0]["input_sha256"] = blind["input_sha256"]
    mandate = create(beside(profile))
    first = {**example, "reviews": example["reviews"][:1], "resolutions": [], "observations": []}
    assert outcome(run, mandate, first) == [("withheld", "escalation_missing")]
    escalation = request(run, card, "escalation")
    example["reviews"][1]["input_sha256"] = escalation["input_sha256"]
    (objection,) = escalation["objections"]
    example["resolutions"][0]["objection_sha256"] = objection["objection_sha256"]
    assert "COPY" not in json.dumps(example)
    assert outcome(run, mandate, example) == [("accepted", "delegated-review/1-accepted")]


def test_only_objections_that_the_delegated_decision_closes_are_shown_as_closed(tmp_path: Path) -> None:
    profile, objectives, _ = fixture(tmp_path)
    raw = json.loads(objectives.read_bytes())
    write(objectives, {**raw, "forms": [f for f in raw["forms"] if f["recipe"] == "noun_declension"]})
    output, inputs = tmp_path / "workflow", ("--profile", str(profile), "--objectives", str(objectives))
    call("run", *inputs, "--output", str(output), "--offline")
    run = output / "run"
    card, sibling = call("preview", "--run", str(run))["cards"]
    mandate = create(beside(profile))
    objected = item(request(run, card), "a", objects_to="rendered")
    submit(run, mandate, objected, item(request(run, sibling), "b", objects_to="rendered"))

    def sessions(objections: list[Json]) -> list[str]:
        return [o["session_id"] for o in objections]

    def shown() -> tuple[list[tuple[list[str], list[str]]], list[str], list[list[str]]]:
        """The preview, the lines of `review.md` and the outcomes of `report.json`, in card order."""
        listed = {c["note_id"]: c for c in call("preview", "--run", str(run))["delegation"]["cards"]}
        call("stage", "select", "--run", str(run), "--offline")
        report = json.loads((output / "report.json").read_bytes())
        outcomes = {o["note_id"]: o for o in report["outcome_report"]["details"]["outcomes"] if o["card_key"]}
        notes = [card["note_id"], sibling["note_id"]]
        lines = (output / "review.md").read_text(encoding="utf-8").splitlines()
        return (
            [(sessions(listed[n]["open_objections"]), sessions(listed[n]["closed_objections"])) for n in notes],
            sorted(re.sub(r"[-`: ]+", " ", line.split(":")[0]).strip() for line in lines if " objection of " in line),
            [[o.split(":")[0].split()[-1] for o in outcomes[n]["objections"] if "agent-delegated" in o] for n in notes],
        )

    assert shown() == (
        [(["a-blind"], []), (["b-blind"], [])],
        ["Open objection of a blind", "Open objection of b blind"],
        [["a-blind"], ["b-blind"]],
    )
    # A person's acceptance does not answer an agent's objection.
    record_review(run, sibling, "accepted", tmp_path)
    assert outcome(run, mandate, escalated(run, card, objected, "second")) == [
        ("accepted", "delegated-review/1-accepted")
    ]
    assert states(run) == {(c["note_id"], c["card_key"]): ("accepted", "accepted") for c in (card, sibling)}
    assert shown() == (
        [([], ["a-blind"]), (["b-blind"], [])],
        ["Closed objection of a blind", "Open objection of b blind"],
        [[], ["b-blind"]],
    )
    submit(run, mandate, item(request(run, card), "late", objects_to="rendered"))
    assert [(sorted(o), c) for o, c in shown()[0]] == [(["a-blind", "late-blind"], []), (["b-blind"], [])]


def test_a_stream_mandate_survives_every_temporary_fault_of_the_stream(reviewed: Reviewed, tmp_path: Path) -> None:
    profile, run, (card, _), fresh = reviewed
    deck = ("--profile", str(tmp_path / "deck-profile.json"))
    confirmed = ("--input", str(tmp_path / "deck.csv"), *deck, "--new", "Schule", "--confirmed-by", "S", "--confirm")
    made = runner.invoke(app, ["streams", "confirm", *confirmed, "--json"])
    assert made.exit_code == 0, made.output
    shown = json.loads(made.stdout)
    stream = Path(shown["directory"])
    entry = {**scope_entry(), "inventory": {"kind": "stream", "stream_id": shown["stream_id"]}}
    mandate = create(beside(profile), entry)
    other = create(beside(profile), {**entry, "inventory": {"kind": "stream", "stream_id": "stream-other"}})
    assert outcome(run, other, fresh()) == [("withheld", "mandate_scope")]
    assert outcome(run, mandate, fresh()) == [("accepted", "delegated-review/1-accepted")]
    first = export(run, "first.csv")
    assert [c["mandate_id"] for c in first["export_receipt"]["cards"]] == [mandate]
    ref = {"note_id": card["note_id"], "card_key": card["card_key"]}
    again = ("--run", str(run), "--output", str(tmp_path / "again.csv"), "--reconcile-receipt", first["receipt_id"])

    def faulty(code: str) -> str:
        before = files(run)
        message = refused(code, "pipeline", "export", *again)
        assert "no receipt was written" in message
        listed = call("handoff", "--run", str(run))
        assert (listed["ineligible"], listed["undetermined"]) == ([], [ref])
        assert listed["delegation"]["export_refused"]["code"] == code
        assert files(run) == before and not (tmp_path / "again.csv").exists()
        return message

    record = stream / "stream.json"
    kept = record.read_bytes()
    record.write_text("{")
    message = faulty("stream_corrupt")
    assert "for good" in message and "and start a new stream" not in message
    record.write_bytes(kept)
    stream.parent.chmod(0)
    message = faulty("stream_corrupt")
    stream.parent.chmod(0o700)
    assert str(tmp_path / "deck-profile.json") in message and "None" not in message
    (stream / "pending.json").write_text("{}")
    faulty("stream_incomplete")
    (stream / "pending.json").unlink()
    moved = stream.parent.rename(tmp_path / "elsewhere")
    faulty("source_stream_unconfirmed")
    # Another stream of the profile does not help either: this file still matches none.
    (tmp_path / "deck-profile.json.streams" / "stream-x").mkdir(parents=True)
    write(
        tmp_path / "deck-profile.json.streams" / "stream-x" / "stream.json",
        {**json.loads(kept), "stream_id": "stream-x", "source_scope": "another-scope"},
    )
    faulty("source_stream_unconfirmed")
    shutil.rmtree(tmp_path / "deck-profile.json.streams")
    moved.rename(stream.parent)
    repaired = export(run, "repaired.csv", "--reconcile-receipt", first["receipt_id"])
    assert repaired["export_receipt"] is None or repaired["export_receipt"]["ineligible"] == []
    assert call("handoff", "--run", str(run))["ineligible"] == []
    # A deliberate end of the mandate is no fault, also while the stream is away.
    delegation(
        *("revoke", mandate, "--revoked-by", "Synthetic person", "--reason", "Test"),
        *("--delegation", str(beside(profile))),
    )
    stream.parent.rename(tmp_path / "elsewhere")
    assert [a["reason"] for a in call("handoff", "--run", str(run))["ineligible"]] == ["mandate_revoked"]
    export(run, "revoked.csv", "--reconcile-receipt", first["receipt_id"])


def test_a_damaged_stream_stops_only_runs_with_delegated_review(reviewed: Reviewed, tmp_path: Path) -> None:
    profile, run, _, fresh = reviewed
    record = tmp_path / "deck-profile.json.streams" / "stream-x" / "stream.json"
    record.parent.mkdir(parents=True)
    write(record, {"format": "unknown"})
    empty = export(run, "empty.csv")
    assert outcome(run, create(beside(profile)), fresh()) == [("accepted", "delegated-review/1-accepted")]
    again = ("--run", str(run), "--output", str(tmp_path / "x.csv"), "--reconcile-receipt", empty["receipt_id"])
    # No card needs a stream, so nothing is said against a new one.
    assert "for good" not in refused("stream_corrupt", "pipeline", "export", *again)
    shutil.rmtree(record.parent)
    assert len(export(run, "x.csv", "--reconcile-receipt", empty["receipt_id"])["export_receipt"]["cards"]) == 1


def test_a_stream_fault_hides_no_other_cause_and_a_new_stream_is_no_repair(reviewed: Reviewed, tmp_path: Path) -> None:
    profile, run, (card, other), fresh = reviewed
    store = beside(profile)
    deck = ("--input", str(tmp_path / "deck.csv"), "--profile", str(tmp_path / "deck-profile.json"))
    made = runner.invoke(app, ["streams", "confirm", *deck, "--new", "S", "--confirmed-by", "S", "--confirm", "--json"])
    shown = json.loads(made.stdout)
    entry = {**scope_entry(), "inventory": {"kind": "stream", "stream_id": shown["stream_id"]}}
    mandate, narrowed, unrelated = create(store, entry), create(store), create(store, scope_entry("noun_declension"))
    assert outcome(run, mandate, fresh()) == [("accepted", "delegated-review/1-accepted")]
    assert outcome(run, narrowed, fresh(other)) == [("accepted", "delegated-review/1-accepted")]
    export(run, "first.csv")
    Path(shown["directory"]).parent.rename(tmp_path / "elsewhere")
    message = refused(
        "source_stream_unconfirmed", "pipeline", "export", "--run", str(run), "--output", str(tmp_path / "x.csv")
    )
    assert shown["stream_id"] in message and "--new" in message and unrelated not in message
    waiting = {"note_id": card["note_id"], "card_key": card["card_key"]}

    def listed() -> tuple[list[tuple[str, str]], list[Json]]:
        now = call("handoff", "--run", str(run))
        return [(a["card_key"], a["reason"]) for a in now["ineligible"]], now["undetermined"]

    assert listed() == ([], [waiting])
    # Another mandate accepts the same card now, but the exported decision can still come back.
    assert outcome(run, unrelated, fresh()) == [("accepted", "delegated-review/1-accepted")]
    assert listed() == ([], [waiting])
    scope = tmp_path / "narrow.json"
    write(scope, [scope_entry("verb_production")])
    delegation(
        *("extend", narrowed, "--reference", "x", "--scope", str(scope)),
        *("--delegation", str(store), "--confirm-statement"),
    )
    assert listed() == ([(other["card_key"], "mandate_scope")], [waiting])
    # A later record under the lost stream changes nothing about the exported one.
    assert outcome(run, mandate, fresh(other))[0][1] == "mandate_scope"
    assert listed() == ([(other["card_key"], "mandate_scope")], [waiting])
    # A missing mandate is reported first, but the stream is still away.
    (used,) = [p for p in (store / "mandates").iterdir() if narrowed.removeprefix("sha256:") in p.name]
    used.unlink()
    assert waiting in listed()[1]
    # A person's acceptance replaces the exported decision, whether or not the stream comes back.
    record_review(run, card, "accepted", tmp_path)
    assert (card["card_key"], "acceptance_or_rendering_changed") in listed()[0]
