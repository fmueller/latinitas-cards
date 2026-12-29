"""Delegated review of authored cards through the public commands; every judgment here is synthetic."""

import json
import os
import re
import shlex
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from authored_import_test import row, write_rows
from delegated_review_test import TAG, block, create, delegation, files, refused, rows
from grammar_pipeline_test import runner

import latinitas_cards.authored_export as authored_export
import latinitas_cards.delegated_authored as delegated_authored
import latinitas_cards.delegated_pipeline as delegated_pipeline
import latinitas_cards.delegation_store as delegation_store
from latinitas_cards.acceptance_records import digest
from latinitas_cards.cli import app
from latinitas_cards.delegation_records import instant

type Json = dict[str, Any]
MATERIAL = [{"name": "Kursheft, Seite 3", "text": "amō, amāre: lieben. amāvērunt: sie liebten. Ein Kasus."}]
CONTRACT = Path(__file__).parents[2] / "docs/examples/v0.5.1-contracts"


def call(*args: str) -> Json:
    result = runner.invoke(app, ["authored", *args, "--json"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    return dict(json.loads(result.stdout))


def scope(path: str = "../../notes.jsonl", *recipes: str, namespace: str = "course") -> Json:
    return {
        "input_kind": "authored",
        "source_name": "Own cards",
        "inventory": {"kind": "authored-file", "namespace": namespace, "path": path},
        "recipes": list(recipes) or ["authored/vocab", "authored/form", "authored/qa"],
    }


class Course:
    """One authored file; each item built here uses new sessions."""

    def __init__(self, folder: Path, *items: Json, name: str = "notes.jsonl") -> None:
        folder.mkdir(exist_ok=True)
        self.folder, self.path, self.sessions = folder, folder / name, 0
        self.out = folder / "out"
        self.out.mkdir(exist_ok=True)
        self.write(*(items or (row(), row("form"), row("qa"))))
        (folder / "material.json").write_text(json.dumps(MATERIAL), encoding="utf-8")

    @property
    def store(self) -> Path:
        return self.folder / ".latinitas" / "delegation"

    @property
    def review(self) -> Path:
        return Path(f"{self.path}.latinitas-review")

    def write(self, *items: Json) -> None:
        write_rows(self.path, items)

    def args(self, *extra: str, namespace: str = "course") -> tuple[str, ...]:
        return (str(self.path), "--namespace", namespace, *extra)

    def preview(self, *extra: str) -> Json:
        return call("preview", *self.args("--delegated", *extra))

    def card(self, kind: str = "vocab") -> Json:
        return next(c for c in self.preview()["cards"] if c["recipe"] == f"authored/{kind}")

    def state(self, kind: str = "vocab") -> tuple[str, str]:
        card = self.card(kind)
        return card["state"], card["reason"]

    def request_args(self, card: Json, stage: str = "blind") -> tuple[str, ...]:
        ref = ("--note-id", card["note_id"], "--card-key", card["card_key"])
        return self.args(*ref, "--stage", stage, "--material", str(self.folder / "material.json"))

    def item(self, kind: str = "vocab", objects_to: str | None = None) -> Json:
        self.sessions += 1
        shown = call("review-request", *self.request_args(self.card(kind)))
        review = block(shown, f"reviewer-{self.sessions}", objects_to)
        return {
            "projection": shown["packet"]["projection"],
            "excerpts": shown["packet"]["source_material"],
            "author": block(shown, f"author-{self.sessions}"),
            "reviews": [{"stage": "blind", "input_sha256": shown["input_sha256"], **review}],
            "resolutions": [],
            "observations": [],
        }

    def escalated(self, kind: str, old: Json) -> Json:
        self.sessions += 1
        session = f"second-{self.sessions}"
        shown = call("review-request", *self.request_args(self.card(kind), "escalation"))
        judged = block(shown, session)
        return {
            **old,
            "reviews": [*old["reviews"], {"stage": "escalation", "input_sha256": shown["input_sha256"], **judged}],
            "resolutions": [
                {
                    "objection_sha256": o["objection_sha256"],
                    "disposition": "refuted",
                    "evidence": judged["judgments"][0]["evidence"],
                    "confirmed_by_session": session,
                    "withdrawal": {
                        "session_id": o["session_id"],
                        "withdrawn_at": judged["completed_at"],
                        "reason": "The quote settles it.",
                    },
                    "reason": "Checked against the excerpt.",
                }
                for o in shown["objections"]
            ],
        }

    def submission(self, *items: Json) -> str:
        path = self.folder / "submission.json"
        path.write_text(json.dumps(items), encoding="utf-8")
        return str(path)

    def record(self, mandate: str, *items: Json, extra: tuple[str, ...] = ()) -> list[tuple[str, str]]:
        shown = call(
            "record-delegated", *self.args("--mandate", mandate, "--submission", self.submission(*items)), *extra
        )
        assert not any(c["warnings"] for c in shown["cards"] if c["state"] == "accepted")
        return [(c["state"], c["reason"]) for c in shown["cards"]]

    def revoke(self, mandate: str, *store: str) -> None:
        where = store or ("--input", str(self.path))
        delegation("revoke", mandate, "--revoked-by", "P", "--reason", "Done", *where)

    def export_args(self, *extra: str) -> tuple[str, ...]:
        return self.args("--output-dir", str(self.out), "--deck", "Latin", "--delegated", *extra)

    def export(self, *extra: str) -> Json:
        return call("export", *self.export_args(*extra))

    def refuse_export(self, code: str, *extra: str) -> str:
        before = files(self.folder)
        text = refused(code, "authored", "export", *self.export_args(*extra))
        assert files(self.folder) == before
        return text

    def receipts(self) -> list[Json]:
        return [json.loads(p.read_bytes()) for p in (self.review / "receipts").glob("*.json")]


ACCEPTED = ("accepted", "delegated-review/1-accepted")


@pytest.fixture
def course(tmp_path: Path) -> Course:
    return Course(tmp_path / "course")


@pytest.fixture
def exported(course: Course) -> tuple[Course, str]:
    """A file whose vocabulary card is accepted and exported."""
    mandate = create(course.store, scope())
    assert course.record(mandate, course.item()) == [ACCEPTED]
    course.export()
    return course, mandate


def test_mandate_to_csv_and_handoff_after_a_revocation(course: Course) -> None:
    course.write(row(tags=["lesson::1"]), row("form"), row("qa"))
    before = files(course.folder)
    first = course.preview()
    assert {(c["state"], c["reason"]) for c in first["cards"]} == {("withheld", "independent_review_missing")}
    assert [c["card_key"] for c in first["cards"]] == ["authored-1:form", "authored-1:qa", "authored-1:vocab"]
    items = [course.item(), course.item("form", objects_to="analysis"), course.item("qa")]
    assert files(course.folder) == before, "preview and review-request write nothing"

    mandate = create(course.store, scope())
    # A blocked card does not stop the others, and structural validity accepts nothing.
    assert course.record(mandate, *items) == [ACCEPTED, ("withheld", "escalation_missing"), ACCEPTED]
    shown = course.preview()
    accepted = next(c for c in shown["cards"] if c["recipe"] == "authored/vocab")
    assert (accepted["origin"], accepted["mandate"]["mandate_id"]) == ("agent-delegated", mandate)
    assert "not general linguistic validation" in shown["delegation"]["notice"]

    report = course.export()
    assert {p.name for p in course.out.iterdir()} == {"vocab.csv", "qa.csv"}
    assert rows(course.out / "vocab.csv")[0]["Tags"] == f"lesson::1 {TAG}"
    (held,) = report["withheld"]
    assert (held["card_key"], held["reason"], held["human_refusal"]) == ("authored-1:form", "escalation_missing", None)
    assert [o["assertion_id"] for o in held["open_objections"]] == ["analysis"]
    receipt = report["export_receipt"]
    assert (receipt["version"], receipt["previous_receipt_id"]) == (2, None)
    assert receipt["run_id"] == digest(str(course.review.resolve())) and report["applied_to_anki"] is False
    assert {(c["card_key"], c["acceptance"], c["mandate_id"]) for c in receipt["cards"]} == {
        ("authored-1:vocab", "agent-delegated", mandate),
        ("authored-1:qa", "agent-delegated", mandate),
    }
    # Repeating an unchanged export adds no receipt.
    again = course.export()
    assert again["export_receipt"] == receipt and len(course.receipts()) == 1

    # Closing the objection makes the third card eligible.
    assert course.record(mandate, course.escalated("form", items[1])) == [ACCEPTED]
    form = course.card("form")
    assert form["open_objections"] == [] and len(form["closed_objections"]) == 1

    course.revoke(mandate)
    preview = course.preview()
    assert {(c["state"], c["reason"]) for c in preview["cards"]} == {("withheld", "mandate_revoked")}
    assert {a["reason"] for a in preview["manual_actions"]} == {"mandate_revoked"}
    csv = files(course.out)
    ended = course.export()
    assert (ended["exported"], ended["files"], files(course.out)) == (0, [], csv)
    assert ended["export_receipt"]["previous_receipt_id"] == receipt["receipt_id"]
    actions = ended["export_receipt"]["ineligible"]
    assert {(a["card_key"], a["reason"], a["resolution"]) for a in actions} == {
        ("authored-1:vocab", "mandate_revoked", "manual"),
        ("authored-1:qa", "mandate_revoked", "manual"),
    }
    assert "No action has been applied" in actions[0]["required_action"]

    # Only a new mandate revives the reviews, and the old action stays (D28).
    renewed = create(course.store, scope(), extra=("--expires-at", "2999-01-01T00:00:00Z"))
    args = ("--input", str(course.path), "--namespace", "course", "--mandate", renewed)
    assert delegation("reauthorize", *args)["reauthorized"] == 3
    last = course.export()
    assert last["exported"] == 3
    assert {a["card_key"] for a in last["export_receipt"]["ineligible"]} == {"authored-1:vocab", "authored-1:qa"}


def test_projection_matches_the_approved_example(tmp_path: Path) -> None:
    course = Course(tmp_path / "example", name="authored-input.jsonl")
    shutil.copy(CONTRACT / "authored-input.jsonl", course.path)
    example = json.loads((CONTRACT / "delegated-review.json").read_bytes())["review_requests"]["authored_blind"]
    material = course.folder / "material.json"
    material.write_text(json.dumps(example["packet"]["source_material"]), encoding="utf-8")
    projection = example["packet"]["projection"]
    ref = ("--note-id", projection["note_id"], "--card-key", projection["card_key"], "--material", str(material))
    shown = call("review-request", *course.args(*ref, namespace="synthetic-namespace"))
    assert shown["packet"]["projection"] == projection
    assert shown["packet"]["source_material"] == example["packet"]["source_material"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"meaning": "gernhaben"}, "projection_changed"),
        ({"provenance": {"document": "Another book", "section": "  Freier Abschnitt  "}}, "projection_changed"),
        ({"language_tag": "la"}, "projection_changed"),
        ({"status": "skip"}, "human_refused"),
        ({"tags": ["Latinitas::Acceptance::human"]}, "reserved_tag"),
    ],
)
def test_a_changed_item_leaves_the_export_and_needs_manual_work(
    exported: tuple[Course, str], change: Json, reason: str
) -> None:
    course, _ = exported
    original = course.path.read_bytes()
    course.write(row(**change), row("form"), row("qa"))
    assert course.state() == ("withheld", reason)
    preview = course.preview()
    assert [a["reason"] for a in preview["manual_actions"]] == [reason]
    # Restoring the item before any export leaves no trace.
    course.path.write_bytes(original)
    assert course.state()[0] == "accepted" and course.preview()["manual_actions"] == []
    course.write(row(**change), row("form"), row("qa"))
    report = course.export()
    assert report["exported"] == 0 and [a["reason"] for a in report["export_receipt"]["ineligible"]] == [reason]


def test_a_skipped_item_is_refused_whatever_else_happened_to_it(exported: tuple[Course, str]) -> None:
    course, mandate = exported
    again, objected = course.item(), course.item("form", objects_to="analysis")
    course.record(mandate, objected)
    course.write(row(status="skip"), row("form", status="skip"), row("qa", status="skip"))
    cards = {c["recipe"]: c for c in course.preview()["cards"]}
    assert {(c["state"], c["reason"]) for c in cards.values()} == {("withheld", "human_refused")}
    assert all(c["human_refusal"]["reason"] == "status is skip" for c in cards.values())
    assert len(cards["authored/form"]["open_objections"]) == 1
    assert [c["recipe"] for c in course.preview("--kind", "qa")["cards"]] == ["authored/qa"]
    assert course.record(mandate, again) == [("withheld", "human_refused")]

    def actions() -> list[str]:
        shown = course.preview()
        assert shown["undetermined"] == []
        return [a["reason"] for a in shown["manual_actions"]]

    # No repair and no new mandate lifts the refusal, so it stays the reason.
    course.revoke(mandate)
    assert actions() == ["human_refused"]
    renewed = create(course.store, scope(), extra=("--expires-at", "2999-01-01T00:00:00Z"))
    copied = delegation("reauthorize", "--input", str(course.path), "--namespace", "course", "--mandate", renewed)
    assert {(c["state"], c["reason"]) for c in copied["cards"]} == {("withheld", "human_refused")}
    stray = course.store / "mandates" / "other.json"
    stray.write_bytes(b"{")
    assert actions() == ["human_refused"]
    stray.unlink()
    for file in (course.review / "decisions").rglob("*.json"):
        file.write_bytes(b"{")
    assert actions() == ["human_refused"]
    assert course.state() == ("withheld", "digest_mismatch") and course.card()["human_refusal"] is not None


def test_a_removed_item_needs_manual_work_but_a_filtered_one_does_not(exported: tuple[Course, str]) -> None:
    course, _ = exported
    filtered = course.export("--kind", "qa")
    assert filtered["exported"] == 0 and filtered["manual_actions"] == []
    course.write(row("form"), row("qa"))
    assert [a["reason"] for a in course.export()["manual_actions"]] == ["projection_changed"]


def test_a_corrected_card_is_exported_again_and_the_old_action_stays(exported: tuple[Course, str]) -> None:
    course, mandate = exported
    (first,) = course.receipts()
    course.write(row(meaning="lieben, gernhaben"), row("form"), row("qa"))
    assert course.record(mandate, course.item()) == [ACCEPTED]
    second = course.export()["export_receipt"]
    assert rows(course.out / "vocab.csv")[0]["Meaning"] == "lieben, gernhaben"
    (action,) = second["ineligible"]
    assert action["previous_decision_ids"] == first["cards"][0]["decision_ids"]
    assert course.export()["export_receipt"] == second, "a repeated export adds nothing"


def test_other_versions_languages_and_unknown_cards_are_refused(course: Course) -> None:
    card = course.card()
    asked = ("authored", "review-request", *course.request_args(card))
    good = course.path.read_bytes()
    for bad in (row(schema_version=2), {**row(), "kind": "cloze"}):
        course.write(bad, row("qa"))
        refused("unsupported_input", *asked)
        refused("unsupported_input", "authored", "preview", *course.args("--delegated"))
        course.refuse_export("unsupported_input")
    course.write(row(language_tag="la"))
    refused("unsupported_input", *asked)
    assert course.state() == ("withheld", "independent_review_missing")
    course.write(row(status="skip"))
    refused("human_refused", *asked)
    course.path.write_bytes(good)
    refused("unknown_card", *("authored", "review-request"), *course.request_args({**card, "card_key": "other"}))
    refused("review_input_mismatch", "authored", "review-request", *course.request_args(card, "escalation"))
    reference = [{"name": "Bennett, New Latin Grammar (1918), section 17", "text": "x"}]
    for value in ([], MATERIAL * 2, [{"name": "x"}], {"name": "x", "text": "y"}, reference):
        (course.folder / "material.json").write_text(json.dumps(value), encoding="utf-8")
        refused("material_invalid", *asked)


def test_a_stored_mandate_with_an_unknown_recipe_keeps_its_effect(
    course: Course, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = scope("../../notes.jsonl", "authored/vocab", "vocab")
    path = course.folder / "scope.json"
    path.write_text(json.dumps([entry]))
    named = ("--project", "P", "--commissioned-by", "C", "--reference", "R", "--confirm-statement")
    made = ("delegation", "create", *named, "--scope", str(path), "--delegation", str(course.store))
    refused("choose from authored/vocab, authored/form, authored/qa", *made)
    # Before this check, the tool stored such a mandate.
    monkeypatch.setitem(delegation_store._RECIPES, "authored", ("authored/vocab", "vocab"))
    mandate = create(course.store, entry)
    monkeypatch.undo()
    assert course.record(mandate, course.item()) == [ACCEPTED]
    extended = runner.invoke(
        app, ["delegation", "extend", mandate, *named[4:], "--no-expiry", "--delegation", str(course.store), "--json"]
    )
    assert extended.exit_code == 0 and '"vocab"' in extended.output


def test_recipes_and_curated_cards_outside_a_mandate(course: Course) -> None:
    vocab_only = create(course.store, scope("../../notes.jsonl", "authored/vocab", "curated/1"))
    form = course.item("form")
    assert course.record(vocab_only, form) == [("withheld", "mandate_scope")]
    assert course.record(vocab_only, course.item()) == [ACCEPTED]
    curated = course.item()
    curated["projection"].update(note_id="a curated note", material="curated/1", recipe="curated/1")
    assert course.record(vocab_only, curated) == [("withheld", "human_approval_required")]


def test_changed_excerpts_refuse_only_their_own_card(course: Course) -> None:
    mandate = create(course.store, scope())
    changed, twice = course.item(), course.item("form")
    changed["excerpts"] = [{**MATERIAL[0], "text": MATERIAL[0]["text"] + " amō"}]
    twice["excerpts"] = MATERIAL * 2
    twice["reviews"][0]["judgments"][0]["verdict"] = "object"
    states = course.record(mandate, changed, twice, course.item("qa"))
    # Duplicate names cannot be rebuilt into a packet, but the objection beside them is stored.
    assert states == [("withheld", "projection_changed"), ("withheld", "projection_changed"), ACCEPTED]
    assert len(course.card("form")["open_objections"]) == 1


def test_a_mandate_covers_only_its_file_and_namespace(course: Course, tmp_path: Path) -> None:
    mandate = create(course.store, scope())
    twin = Course(course.folder, name="twin.jsonl")
    assert twin.record(mandate, twin.item()) == [("withheld", "mandate_scope")]
    shown = call("preview", *course.args("--delegated", namespace="other"))
    card = next(c for c in shown["cards"] if c["recipe"] == "authored/vocab")
    ref = ("--note-id", card["note_id"], "--card-key", card["card_key"])
    material = ("--material", str(course.folder / "material.json"))
    asked = call("review-request", *course.args(*ref, *material, namespace="other"))
    item = {**course.item(), "projection": asked["packet"]["projection"]}
    item["reviews"][0]["input_sha256"] = asked["input_sha256"]
    args = ("--mandate", mandate, "--submission", course.submission(item))
    recorded = call("record-delegated", *course.args(*args, namespace="other"))
    assert recorded["cards"][0]["reason"] == "mandate_scope"

    # An alias reaches the same decisions; a hard link or a copy is another file.
    assert course.record(mandate, course.item()) == [ACCEPTED]
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(course.path)
    through = call("preview", str(alias), "--namespace", "course", "--delegated")
    assert through["review_directory"] == str(course.review)
    assert "accepted" in {c["state"] for c in through["cards"]}
    assert not Path(f"{alias}.latinitas-review").exists()


def test_paths_follow_the_real_delegation_directory(course: Course, tmp_path: Path) -> None:
    # A path through a link names the real file, also from a linked directory.
    linked = course.folder / "linked"
    linked.symlink_to(course.folder)
    mandate = create(course.store, scope("../../linked/notes.jsonl"))
    assert course.record(mandate, course.item()) == [ACCEPTED]
    door = tmp_path / "door"
    door.symlink_to(course.store)
    assert "accepted" in {c["state"] for c in course.preview("--delegation", str(door))["cards"]}

    # A moved directory covers the file at the same place next to it, not the old one.
    moved = tmp_path / "moved" / ".latinitas" / "delegation"
    shutil.copytree(course.store, moved)
    away = course.preview("--delegation", str(moved))
    assert {c["reason"] for c in away["cards"] if c["recipe"] == "authored/vocab"} == {"mandate_scope"}
    sibling = Course(tmp_path / "moved")
    (sibling.folder / "linked").symlink_to(sibling.folder)
    assert sibling.record(mandate, sibling.item()) == [ACCEPTED]

    absolute = course.folder / "absolute.json"
    absolute.write_text(json.dumps([scope(str(course.path))]), encoding="utf-8")
    named = ("--project", "P", "--commissioned-by", "P", "--reference", "R", "--confirm-statement")
    refused("relative", "delegation", "create", *named, "--scope", str(absolute), "--input", str(course.path))


def test_a_moved_review_directory_is_another_run(exported: tuple[Course, str], tmp_path: Path) -> None:
    course, _ = exported
    target = course.folder.rename(tmp_path / "elsewhere")
    course.folder, course.path, course.out = target, target / "notes.jsonl", target / "out"
    assert course.state() == ("withheld", "run_mismatch")
    preview = course.preview()
    assert preview["delegation"]["export_refused"]["code"] == "run_mismatch"
    assert preview["manual_actions"] == [] and preview["manual_actions_incomplete"] is not None
    course.refuse_export("run_mismatch")


def test_plain_commands_ignore_reviews_and_delegation(course: Course) -> None:
    def plain() -> list[tuple[int, str]]:
        shared = course.args()
        export = (*shared, "--output-dir", str(course.out), "--deck", "Latin")
        commands = (("validate", *shared), ("preview", *shared), ("export", *export))
        return [(r.exit_code, r.output) for r in (runner.invoke(app, ["authored", *c]) for c in commands)]

    before, csv = plain(), files(course.out)
    mandate = create(course.store, scope())
    course.record(mandate, course.item(objects_to="meaning"))
    assert (plain(), files(course.out)) == (before, csv)
    assert not (course.review / "receipts").exists()
    (course.store / "mandates" / f"{mandate}.json").write_bytes(b"{")
    assert (plain(), files(course.out)) == (before, csv)
    for option in (("--delegation", str(course.store)), ("--json",)):
        result = runner.invoke(app, ["authored", "preview", *course.args(*option)])
        assert result.exit_code == 1 and "--delegated" in result.output


def _file(path: Path) -> None:
    shutil.rmtree(path)
    path.write_text("not a folder")


def _dangling(path: Path) -> None:
    shutil.rmtree(path)
    path.symlink_to(path.parent / "nowhere")


def _garbled(path: Path) -> None:
    next(path.rglob("*.json")).write_bytes(b"{")


def _emptied(path: Path) -> None:
    for file in path.rglob("*.json"):
        file.unlink()


@pytest.mark.parametrize(
    ("part", "damage", "code"),
    [
        ("", _file, "digest_mismatch"),
        *[(part, _dangling, "digest_mismatch") for part in ("", "decisions", "card")],
        ("decisions", _garbled, "digest_mismatch"),
        ("decisions", _emptied, "digest_mismatch"),
        *[("receipts", d, "export receipts") for d in (_file, _dangling, _garbled)],
        *[("store", d, "delegation_store_damaged") for d in (_dangling, _garbled)],
        ("store", _emptied, "mandate_missing"),
    ],
)
def test_damage_stops_the_export_and_leaves_no_trace_after_the_repair(
    exported: tuple[Course, str], tmp_path: Path, part: str, damage: Callable[[Path], None], code: str
) -> None:
    course, _ = exported
    (card,) = (course.review / "decisions").iterdir()
    target = {"": course.review, "card": card, "store": course.store}.get(part, course.review / part)
    backup = tmp_path / "backup"
    shutil.copytree(course.folder, backup)
    damage(target)
    course.refuse_export(code)
    preview = course.preview()
    assert preview["delegation"]["export_refused"] is not None
    # Damage is not a revocation, so nothing asks for manual work.
    assert preview["manual_actions"] == []
    assert (preview["manual_actions_incomplete"] is not None) == (part in ("", "receipts"))
    accepted = [c["recipe"] for c in preview["cards"] if c["state"] == "accepted"]
    assert accepted == (["authored/vocab"] if part == "receipts" else [])
    if part == "card":
        assert course.state() == ("withheld", "digest_mismatch")
    if target.is_symlink() or target.is_file():
        target.unlink()
    shutil.copytree(backup, course.folder, dirs_exist_ok=True)
    assert course.export()["manual_actions"] == [] and len(course.receipts()) == 1


def test_an_unreadable_receipts_folder_stops_the_export(exported: tuple[Course, str]) -> None:
    course, _ = exported
    folder = course.review / "receipts"
    folder.chmod(0o300)
    try:
        refused("cannot be read", "authored", "export", *course.export_args())
    finally:
        folder.chmod(0o755)
    assert len(course.receipts()) == 1


def test_decisions_that_cannot_be_listed_stop_the_export_but_not_the_review(exported: tuple[Course, str]) -> None:
    course, mandate = exported
    course.record(mandate, course.item("form", objects_to="analysis"), course.item("qa"))
    form, decisions = course.card("form"), course.review / "decisions"
    course.revoke(mandate)
    renewed = create(course.store, scope(), extra=("--expires-at", "2999-01-01T00:00:00Z"))
    args = ("--input", str(course.path), "--namespace", "course", "--mandate", renewed, "--json")
    # The files can still be opened by name, but nobody can tell which ones there are.
    decisions.chmod(0o300)
    try:
        assert str(decisions) in refused("digest_mismatch", "authored", "export", *course.export_args())
        # The card's own folder is complete, so no objection can be missing from this packet.
        asked = call("review-request", *course.request_args(form, "escalation"))
        assert [o["assertion_id"] for o in asked["objections"]] == ["analysis"]
        result = runner.invoke(app, ["delegation", "reauthorize", *args])
    finally:
        decisions.chmod(0o755)
    # Only the exported card is known by name; the report must say that others may be missing.
    assert result.exit_code == 1
    known, unlisted = json.loads(result.stdout)["cards"]
    assert (known["card_key"], known["state"]) == ("authored-1:vocab", "accepted")
    assert (unlisted["decision_folder"], unlisted["state"]) == (str(decisions), "not_stored")
    assert {c["state"] for c in delegation("reauthorize", *args[:-1])["cards"]} == {"unchanged", "withheld", "accepted"}

    course.review.rename(course.folder / "moved")
    course.review.symlink_to(course.folder / "nowhere")
    refused("digest_mismatch", "authored", "review-request", *course.request_args(form, "escalation"))


def test_a_damaged_card_without_an_export_waits_while_the_rest_is_exported(course: Course) -> None:
    mandate = create(course.store, scope())
    course.record(mandate, course.item(), course.item("qa"))
    broken = next(p for p in course.review.rglob("*.json") if "authored-1:qa" in p.read_text())
    broken.write_bytes(b"{")
    report = course.export()
    assert report["exported"] == 1 and report["manual_actions"] == []
    assert course.state("qa") == ("withheld", "digest_mismatch")


def test_a_preview_without_every_receipt_says_that_its_actions_are_incomplete(exported: tuple[Course, str]) -> None:
    course, mandate = exported
    course.revoke(mandate)
    assert course.preview()["manual_actions_incomplete"] is None
    (receipt,) = (course.review / "receipts").iterdir()
    good = receipt.read_bytes()

    def incomplete(cause: Path) -> None:
        shown = course.preview()
        assert shown["manual_actions"] == shown["undetermined"] == []
        assert shown["manual_actions_incomplete"]["causes"] == [str(cause)]

    receipt.write_bytes(b"{")
    incomplete(receipt)
    receipt.write_bytes(good)
    moved = course.review.rename(course.folder / "moved")
    course.review.write_text("not a folder")
    incomplete(course.review)
    course.review.unlink()
    moved.rename(course.review)
    assert [a["reason"] for a in course.preview()["manual_actions"]] == ["mandate_revoked"]


def test_a_revocation_counts_beside_damage(exported: tuple[Course, str]) -> None:
    course, mandate = exported
    course.revoke(mandate)

    def shown(namespace: str = "course") -> tuple[str, list[str], list[Json]]:
        preview = call("preview", *course.args("--delegated", namespace=namespace))
        refusal = preview["delegation"]["export_refused"]["code"]
        return refusal, [a["reason"] for a in preview["manual_actions"]], preview["undetermined"]

    stray = course.store / "mandates" / "other.json"
    stray.write_bytes(b"{")
    assert shown() == ("delegation_store_damaged", ["mandate_revoked"], [])
    stray.unlink()
    # The receipt names the mandate, so neither the record nor the item is needed to know this.
    _garbled(course.review / "decisions")
    assert shown() == shown("other") == ("digest_mismatch", ["mandate_revoked"], [])
    course.write(row("form"), row("qa"))
    assert shown() == ("digest_mismatch", ["mandate_revoked"], [])


def test_damage_after_a_corrected_export_names_no_false_cause(exported: tuple[Course, str]) -> None:
    course, mandate = exported
    course.write(row(meaning="gernhaben"), row("form"), row("qa"))
    course.record(mandate, course.item())
    second = course.export()["export_receipt"]
    (course.store / "mandates" / "other.json").write_bytes(b"{")
    preview = course.preview()
    # Only the action that the receipt already holds; the current version is just unknown.
    assert preview["manual_actions"] == second["ineligible"]
    assert [u["card_key"] for u in preview["undetermined"]] == ["authored-1:vocab"]


def test_two_newest_receipts_and_a_missing_one_stop_the_export(exported: tuple[Course, str]) -> None:
    course, mandate = exported
    (first,) = course.receipts()
    course.write(row(meaning="gernhaben"), row("form"), row("qa"))
    course.record(mandate, course.item())
    course.export()
    folder = course.review / "receipts"
    lost = folder / f"{first['receipt_id']}.json"
    kept = lost.read_bytes()
    lost.unlink()
    course.refuse_export("missing")
    assert str(lost) in course.preview()["manual_actions_incomplete"]["causes"][0]
    lost.write_bytes(kept)
    branch = {**{k: v for k, v in first.items() if k != "receipt_id"}, "created_at": "2026-01-01T00:00:00Z"}
    (folder / f"{digest(branch)}.json").write_text(json.dumps({**branch, "receipt_id": digest(branch)}))
    course.refuse_export("two newest")


def test_a_clock_set_back_keeps_objections_and_the_order_of_receipts(
    exported: tuple[Course, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    course, mandate = exported
    (first,) = course.receipts()
    course.write(row(meaning="gernhaben"), row("form"), row("qa"))
    item, objection = course.item(), course.item(objects_to="meaning")
    for module in (delegation_store, delegated_pipeline, delegated_authored):
        monkeypatch.setattr(module, "utc_now", lambda: "2026-02-01T00:00:00Z")
    assert course.record(mandate, item) == [ACCEPTED]
    second = course.export()["export_receipt"]
    assert instant(second["created_at"]) > instant(first["created_at"])
    assert course.record(mandate, objection) == [("withheld", "escalation_missing")]
    assert course.state() == ("withheld", "escalation_missing")
    assert course.export()["exported"] == 0


def test_a_late_objection_is_stored_although_the_input_is_broken_or_gone(course: Course) -> None:
    mandate = create(course.store, scope())
    course.record(mandate, course.item())
    late, nested, later = (course.item(objects_to=name) for name in ("meaning", "meaning", "lemma"))
    original = course.path.read_bytes()
    # The second one exceeds the recursion limit of the JSON reader.
    for broken, item in ((b"{", late), (b"[" * 200_000, nested)):
        course.path.write_bytes(broken)
        assert course.record(mandate, item) == [("withheld", "projection_changed")]
    course.path.unlink()
    assert course.record(mandate, later) == [("withheld", "projection_changed")]
    course.path.write_bytes(original)
    assert len(course.card()["open_objections"]) == 3 and course.state() == ("withheld", "escalation_missing")
    # A mistyped name must not create a review directory.
    args = ("--namespace", "course", "--mandate", mandate, "--submission", course.submission(late))
    (course.folder / "folder").mkdir()
    for typo in ("typo.jsonl", "folder"):
        refused("does not exist", "authored", "record-delegated", str(course.folder / typo), *args)
        assert not (course.folder / f"{typo}.latinitas-review").exists()


@pytest.mark.parametrize("kind", ["no permission", "directory", "link to itself"])
def test_a_late_objection_is_stored_although_the_input_cannot_be_read(course: Course, kind: str) -> None:
    mandate = create(course.store, scope())
    course.record(mandate, course.item())
    late, kept = course.item(objects_to="meaning"), course.folder / "kept.jsonl"
    course.path.rename(kept)
    if kind == "directory":
        course.path.mkdir()
    elif kind == "link to itself":
        course.path.symlink_to(course.path.name)
    else:
        course.path.touch(mode=0o000)
    args = course.args("--mandate", mandate, "--submission", course.submission(late))
    shown = call("record-delegated", *args)
    assert [(c["state"], c["reason"]) for c in shown["cards"]] == [("withheld", "projection_changed")]
    assert shown["current_cards_unavailable"]
    if kind == "directory":
        course.path.rmdir()
    kept.replace(course.path)
    assert course.state() == ("withheld", "escalation_missing") and len(course.card()["open_objections"]) == 1


def test_a_link_to_a_missing_file_never_stores_an_objection_among_other_reviews(course: Course) -> None:
    mandate = create(course.store, scope())
    course.record(mandate, course.item())
    late = course.item(objects_to="meaning")
    course.path.unlink()
    course.path.symlink_to("unmounted.jsonl")
    args = course.args("--mandate", mandate, "--submission", course.submission(late))
    before = files(course.folder)
    refused("remove the link", "authored", "record-delegated", *args)
    assert files(course.folder) == before
    # The step that the message names works.
    course.path.unlink()
    assert course.record(mandate, late) == [("withheld", "projection_changed")]


def test_one_card_that_cannot_be_written_does_not_drop_the_others(
    course: Course, monkeypatch: pytest.MonkeyPatch
) -> None:
    mandate = create(course.store, scope())
    items = [course.item(), course.item("form", objects_to="analysis"), course.item("qa")]
    real, calls = delegation_store.save_decision, []

    def full(folder: Any, record: Any) -> Path:
        calls.append(record)
        if len(calls) == 1:
            raise OSError(28, "disk full")
        return real(folder, record)

    monkeypatch.setattr(delegated_pipeline, "save_decision", full)
    args = course.args("--mandate", mandate, "--submission", course.submission(*items), "--json")
    result = runner.invoke(app, ["authored", "record-delegated", *args])
    assert result.exit_code == 1
    assert [c["state"] for c in json.loads(result.stdout)["cards"]] == ["not_stored", "withheld", "accepted"]


def test_exports_replace_only_their_own_files(exported: tuple[Course, str], tmp_path: Path) -> None:
    course, _ = exported
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "vocab.csv").write_text("another file")
    streams = tmp_path / "deck.toml.streams" / ("a" * 32)
    streams.mkdir(parents=True)
    (streams / "stream.json").write_text(json.dumps({"format": "latinitas-source-stream"}))
    link = tmp_path / "link"
    link.symlink_to(course.review)
    for out in (foreign, streams, course.review, course.store, link, course.review / "receipts"):
        before = files(tmp_path)
        args = course.args("--output-dir", str(out), "--deck", "Latin", "--delegated")
        refused("output", "authored", "export", *args)
        assert files(tmp_path) == before
    own = course.out / "vocab.csv"
    own.write_text("edited by hand")
    course.refuse_export("not written by this run")
    own.unlink()
    course.export()
    assert own.is_file() and len(course.receipts()) == 1


def test_an_earlier_receipt_still_proves_who_wrote_a_file(exported: tuple[Course, str]) -> None:
    course, mandate = exported
    course.record(mandate, course.item("qa"))
    course.export("--kind", "qa")
    course.write(row(meaning="gernhaben"), row("form"), row("qa"))
    course.record(mandate, course.item())
    course.export("--kind", "vocab")
    assert rows(course.out / "vocab.csv")[0]["Meaning"] == "gernhaben"


def test_no_export_goes_into_a_linked_review_directory(course: Course, tmp_path: Path) -> None:
    course.out = tmp_path / "plain"
    course.out.mkdir()
    course.review.symlink_to(course.out)
    course.record(create(course.store, scope()), course.item())
    course.refuse_export("among reviews")
    # The review directory of another file, also a link.
    course.out = tmp_path / "twin.jsonl.latinitas-review"
    (tmp_path / "other").mkdir()
    course.out.symlink_to(tmp_path / "other")
    course.refuse_export("among reviews")


def test_every_command_uses_the_named_directory_and_only_its_namespace(course: Course) -> None:
    store = course.folder / "shared" / "delegation"
    both = (scope("../../notes.jsonl"), scope("../../notes.jsonl", namespace="other"))
    mandate, named = create(store, *both), ("--delegation", str(store))
    assert course.record(mandate, course.item(), extra=named) == [ACCEPTED]
    material = ("--material", str(course.folder / "material.json"))
    cards = call("preview", *course.args("--delegated", namespace="other"))["cards"]
    card = next(c for c in cards if c["recipe"] == "authored/vocab")
    ref = ("--note-id", card["note_id"], "--card-key", card["card_key"])
    asked = call("review-request", *course.args(*ref, *material, namespace="other"))
    item = {**course.item(), "projection": asked["packet"]["projection"]}
    item["reviews"][0]["input_sha256"] = asked["input_sha256"]
    args = ("--mandate", mandate, "--submission", course.submission(item), *named)
    assert call("record-delegated", *course.args(*args, namespace="other"))["accepted"] == 1
    assert course.export(*named)["exported"] == 1

    course.revoke(mandate, *named)
    renewed = create(store, *both, extra=("--expires-at", "2999-01-01T00:00:00Z"))
    target = ("--input", str(course.path), "--namespace", "course", "--mandate", renewed)
    (copied,) = delegation("reauthorize", *target, *named)["cards"]
    assert copied["state"] == "accepted" and copied["note_id"] != card["note_id"]


def test_no_export_goes_among_mandates_that_it_does_not_use(course: Course, tmp_path: Path) -> None:
    named = tmp_path / "named"
    path = os.path.relpath(course.path, named)
    course.record(create(named, scope(path)), course.item(), extra=("--delegation", str(named)))
    unused = create(course.store, scope())
    assert (course.store / "mandates" / f"{unused}.json").is_file()
    foreign = tmp_path / "other course" / ".latinitas" / "delegation"
    foreign.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(course.store / "mandates")
    foreign_alias = tmp_path / "foreign alias"
    foreign_alias.symlink_to(foreign)
    for out in (course.store / "mandates", course.store, alias, foreign, foreign_alias):
        course.out = out
        course.refuse_export("among the delegation mandates", "--delegation", str(named))
    # The default directory can be a link to one with another name.
    real = course.store.rename(tmp_path / "plain")
    course.store.symlink_to(real)
    course.out = real / "mandates"
    course.refuse_export("among the delegation mandates", "--delegation", str(named))
    # So can a folder inside it, or one inside the review directory.
    course.out = tmp_path / "out"
    course.out.mkdir()
    course.export("--delegation", str(named))
    course.revoke(create(named, scope("../other.jsonl")), "--delegation", str(named))
    (card,) = (course.review / "decisions").iterdir()
    folders = (named / "mandates", named / "revocations", card, course.review / "decisions", course.review / "receipts")
    for folder in folders:
        course.out = folder.rename(tmp_path / f"plain {folder.name}")
        folder.symlink_to(course.out)
        course.refuse_export("among reviews or mandates", "--delegation", str(named))


def test_the_input_is_never_replaced(tmp_path: Path) -> None:
    course = Course(tmp_path / "course", name="vocab.csv")
    course.out = course.folder
    mandate = create(course.store, scope("../../vocab.csv"))
    assert course.record(mandate, course.item()) == [ACCEPTED]
    course.refuse_export("authored input")


def test_a_failed_csv_write_leaves_no_receipt(course: Course, monkeypatch: pytest.MonkeyPatch) -> None:
    mandate = create(course.store, scope())
    course.record(mandate, course.item(), course.item("qa"))
    real, calls = os.replace, []

    def fail(source: Any, target: Any) -> None:
        calls.append(target)
        if str(target).endswith("vocab.csv"):
            raise OSError(28, "disk full")
        real(source, target)

    monkeypatch.setattr(os, "replace", fail)
    result = runner.invoke(app, ["authored", "export", *course.export_args(), "--json"])
    assert result.exit_code == 1 and calls
    assert course.receipts() == [] and list(course.out.iterdir()) == []


def test_a_change_during_the_export_stops_it(course: Course, monkeypatch: pytest.MonkeyPatch) -> None:
    mandate = create(course.store, scope())
    course.record(mandate, course.item())
    real = authored_export.csv_payloads

    def revoke_meanwhile(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(delegated_authored, "csv_payloads", real)
        delegation("revoke", mandate, "--revoked-by", "P", "--reason", "Stop", "--input", str(course.path))
        return real(*args, **kwargs)

    monkeypatch.setattr(delegated_authored, "csv_payloads", revoke_meanwhile)
    refused("changed", "authored", "export", *course.export_args())
    assert course.receipts() == [] and list(course.out.iterdir()) == []


def test_reviews_that_appear_during_the_export_stop_it(course: Course, monkeypatch: pytest.MonkeyPatch) -> None:
    course.record(create(course.store, scope()), course.item())
    away = course.review.rename(course.folder / "away")
    real = delegated_authored.open_authored

    def restored_meanwhile(*args: Any) -> Any:
        if away.exists():
            away.rename(course.review)
        return real(*args)

    monkeypatch.setattr(delegated_authored, "open_authored", restored_meanwhile)
    refused("changed", "authored", "export", *course.export_args())
    assert course.receipts() == [] and list(course.out.iterdir()) == []


def test_exports_of_another_namespace_are_not_reported_as_changed(exported: tuple[Course, str]) -> None:
    course, _ = exported
    shown = call("preview", *course.args("--delegated", namespace="typo"))
    assert shown["manual_actions"] == [] and {c["state"] for c in shown["cards"]} == {"withheld"}


def test_the_guide_leads_from_mandate_to_handoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    guide = (CONTRACT.parents[1] / "delegated-authored-review.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^ *```(json|bash)\n(.*?)^ *```", guide, re.DOTALL | re.MULTILINE)
    notes, scope_file, material, submission = (text for kind, text in blocks if kind == "json")
    monkeypatch.chdir(tmp_path)
    Path("notes.jsonl").write_text(notes, encoding="utf-8")
    Path("scope.json").write_text(scope_file, encoding="utf-8")
    Path("material.json").write_text(material, encoding="utf-8")
    Path("delegated-csv").mkdir()
    mandate = ""
    shown: list[Json] = []
    for command in "".join(text for kind, text in blocks if kind == "bash").replace("\\\n", " ").splitlines():
        program, *args = shlex.split(command.split(" > ")[0].replace("$MANDATE", mandate)) or [""]
        if program != "latinitas-cards":
            continue
        if args[1] == "create":
            args.append("--confirm-statement")
        if args[1] == "record-delegated":
            (item,) = json.loads(submission)
            item["projection"] = shown[-1]["packet"]["projection"]
            item["reviews"][0]["input_sha256"] = shown[-1]["input_sha256"]
            assert "COPY" not in json.dumps(item)
            Path("submission.json").write_text(json.dumps([item]), encoding="utf-8")
        if args[1] == "reauthorize":
            args[-1] = create(tmp_path / ".latinitas/delegation", *json.loads(scope_file))
        result = runner.invoke(app, [*args, *([] if "--json" in args else ["--json"])])
        assert result.exit_code == 0, (command, result.output)
        shown.append(json.loads(result.stdout))
        mandate = mandate or shown[0]["mandate"]["mandate_id"]
    assert [s["exported"] for s in shown if "exported" in s] == [1, 0]
    assert [len(s["manual_actions"]) for s in shown if "manual_actions" in s] == [0, 0, 0, 1, 1]
    assert shown[-1]["reauthorized"] == 1
