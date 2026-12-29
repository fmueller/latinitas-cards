"""Approved new cards for disabled slots, through the public managed commands and synthetic captures."""

import csv
import hashlib
import io
import json
import re
import shlex
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from card_lifecycle_test import capture, fixture, generated
from nominal_cards_test import generate, notes, write_deck
from typer.testing import CliRunner
from withheld_analysis_test import APPROVE, decide, review_data, save

from latinitas_cards.cards import render_cards
from latinitas_cards.cli import app
from latinitas_cards.destination_state import _digest, adopt, load_state, save_state, schema_contract
from latinitas_cards.identity import derive_latinitas_id
from latinitas_cards.managed_application import missing_target_deck
from latinitas_cards.managed_layouts import layout_version
from latinitas_cards.managed_plans import approve_plan, compose_plan
from latinitas_cards.nominal_cards import NOMINAL_LAYOUT
from latinitas_cards.principal_parts import ParsedPrincipalParts, PrincipalPartValue
from latinitas_cards.reference_templates import NOMINAL_BACK_VARIANTS, REFERENCE_BACK_VARIANTS
from latinitas_cards.terminology import card_text

RECIPES = ("principal_part_completion", "principal_part_recognition")
PPP = ("Completion PPP", "Recognition PPP")
PROFILE = {"generated_note_type": "Latinitas", "target_deck": "Latin"}
NEW_CARD = dict.fromkeys(("type", "queue", "ivl", "factor", "reps", "lapses", "left", "odue", "odid", "flags"), 0)
NO_OWNERS: dict[str, list[str]] = {key: [] for key in ("source_tags", "configured_tags", "keep_tags", "keep_fields")}


def card(slot: Any, card_id: str, **changes: Any) -> dict[str, Any]:
    binding = {"semantic_key": slot.semantic_key, "ordinal": slot.ordinal, "template_name": slot.template_name}
    return {**NEW_CARD, "id": card_id, **binding, "suspended": False, "due": 1, **changes}


class Handoff:
    """One note in a managed destination, moved through the commands by JSON files as a learner does."""

    def __init__(self, root: Path, data: dict[str, Any], proposed: dict[str, str], owners: Any = NO_OWNERS) -> None:
        self.root, self.data, self.proposed = root, data, proposed
        self.layout = layout_version(data["schema"]["version"])
        self.note = data["notes"][0]
        self.identity = self.note["identity"]
        self.extra: dict[str, Any] = {}
        self.profile: dict[str, Any] = PROFILE
        self.journal = root / "baseline.json"
        self.adopt(owners)

    @property
    def binding(self) -> dict[str, Any]:
        return {key: self.data[key] for key in ("destination", "profile", "schema", "managed_set")}

    def snapshot(self) -> Any:
        return capture(self.data)

    def adopt(self, owners: Any = NO_OWNERS) -> None:
        save_state(self.journal, adopt(self.snapshot(), {self.identity: owners}, "reviewed"))

    def run(self, command: str, value: object | None, *options: str, ok: bool = True) -> Any:
        path = self.root / f"{command}-input.json"
        path.write_text(json.dumps(value))
        result = CliRunner().invoke(app, ["managed", command, str(path), *options])
        assert result.exit_code == (0 if ok else 1), result.output
        return result

    def plan(self) -> dict[str, Any]:
        proposal = {"identity": self.identity, "fields": self.proposed, "contributions": {}, **self.extra}
        request = {
            "binding": self.binding,
            "snapshot": self.data,
            "baseline": load_state(self.journal),
            "proposals": [proposal],
            "effective_profile": self.profile,
        }
        self.planned = self.run("plan", request)
        plan: dict[str, Any] = json.loads(self.planned.stdout)
        return plan

    def approve(self, plan: dict[str, Any], *operations: str, ok: bool = True) -> Any:
        options = [part for operation in operations for part in ("--operation", operation)]
        return self.run("approve", plan, *options, "--review", "checked", ok=ok)

    def emit(self, plan: Any, approval: Any, *, ok: bool = True) -> Any:
        backup = self.root / "backup.anki2"
        backup.write_bytes(b"synthetic")
        handoff = {
            **{"binding": self.binding, "snapshot": self.data, "plan": plan, "approval": approval},
            **{"backup": str(backup), "recovery": "restore", "note_type": "Latinitas"},
            "deck": self.profile["target_deck"],
        }
        options = ("--state", str(self.journal), "--output", str(self.root / "updates.csv"))
        return self.run("emit", handoff, *options, ok=ok)

    def observe(self, plan: dict[str, Any], after: Any, *options: str) -> Any:
        value = {"binding": self.binding, "snapshot": after, "plan_id": plan["plan_id"], "report": "imported"}
        return self.run("observe", value, "--state", str(self.journal), *(options or ("--interval-confirmed",)))

    def imported(self, approval: dict[str, Any]) -> dict[str, Any]:
        """What Anki holds after it imported exactly the approved rows."""
        after = deepcopy(self.data)
        after.update(snapshot_id="after", artifact_sha256="b" * 64)
        target = approval["targets"][self.identity]
        after["notes"][0].update(fields=target["fields"], tags=target["tags"])
        for added in target.get("additions", []):
            slot = self.layout.slots[added["ordinal"]]
            after["notes"][0]["cards"]["rows"].append(card(slot, f"new-{slot.ordinal}"))
        return after


def operations(plan: dict[str, Any], kind: str = "add") -> list[dict[str, Any]]:
    return [op for op in plan["notes"][0]["operations"] if op["kind"] == kind]


def verb(ppp: str | None) -> dict[str, str]:
    parts = [("present_1s", "dūcō"), ("perfect_1s", "dūxī"), *([("perfect_passive_participle", ppp)] if ppp else [])]
    parsed = ParsedPrincipalParts("dūcere", "dūcere", tuple(PrincipalPartValue(r, t, t) for r, t in parts))
    fields = {}
    for rendered in render_cards(parsed, selected_recipes=RECIPES, meaning="führen"):
        slot = rendered.slot
        fields.update({slot.enabled_field: rendered.guard, slot.prompt_field: rendered.prompt})
        fields[slot.answer_field] = rendered.answer
    return fields


@pytest.fixture
def ducere(tmp_path: Path) -> Handoff:
    """A studied note without a PPP, one of whose cards the user suspended, and a proposal with the PPP."""
    data = fixture(generated(recipes=RECIPES))[0].payload
    note = data["notes"][0]
    note["fields"].update({"Lemma": "dūcere", "Principal Parts": "dūcō, dūxī", **verb(None)})
    slots = [slot for slot in layout_version("3").slots if note["fields"][slot.enabled_field]]
    studied = {"type": 2, "queue": 2, "ivl": 12, "reps": 5, "factor": 2300, "due": 90}
    note["cards"]["rows"] = [card(slot, f"old-{slot.ordinal}", **studied) for slot in slots]
    note["cards"]["rows"][1].update(queue=-1, suspended=True)
    proposed = {**note["fields"], "Principal Parts": "dūcō, dūxī, ductum", "Meaning": "führen", **verb("ductum")}
    return Handoff(tmp_path, data, proposed)


@pytest.mark.parametrize("backs", ["disclosure-de-1", "custom"])
def test_both_ppp_cards_are_approved_added_and_confirmed(ducere: Handoff, backs: str) -> None:
    published = REFERENCE_BACK_VARIANTS.get(backs, ("<b>own</b>",) * 10)
    ducere.data["schema"]["css_digest"] = "c" * 64
    for template, back in zip(ducere.data["schema"]["templates"], published, strict=True):
        template["back_digest"] = hashlib.sha256(back.encode()).hexdigest()
    ducere.adopt()
    plan = ducere.plan()
    assert plan["version"] == 2
    additions = operations(plan)
    assert [(op["template_name"], op["ordinal"], op["supported"]) for op in additions] == [
        ("Completion PPP", 3, True),
        ("Recognition PPP", 8, True),
    ]
    completion = additions[0]
    assert completion["semantic_key"] == "principal_part_completion:perfect_passive_participle"
    assert completion["id"] == f"{ducere.identity}/card/{completion['semantic_key']}"
    names = [f"CompletionPPP{part}" for part in ("Enabled", "Prompt", "Answer")]
    assert completion["values"] == {name: ducere.proposed[name] for name in names}
    assert completion["baseline"] == completion["destination"] == dict.fromkeys(names, "")
    # The slot fields belong to the addition alone.
    assert not any("PPP" in op["field"] for op in operations(plan, "field"))

    # The printed command approves exactly the offered cards.
    (ducere.root / "plan.json").write_text(ducere.planned.stdout)
    (command,) = [line for line in ducere.planned.stderr.splitlines() if "managed approve" in line]
    prefix, _, receipt = command.strip().removeprefix("uv run latinitas-cards ").partition(" > ")
    assert receipt == "approval.json"
    arguments = [str(ducere.root / part) if part == "plan.json" else part for part in shlex.split(prefix)]
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    approval = json.loads(result.stdout)
    assert approval["selected_operations"] == sorted(op["id"] for op in additions)
    assert "Approved: 2 new cards. Nothing has changed in Anki yet." in result.stderr

    before = load_state(ducere.journal)["anchors"]
    emitted = ducere.emit(plan, approval)
    assert json.loads(emitted.stdout)["pending"] == approval["selected_operations"]
    assert load_state(ducere.journal)["anchors"] == before
    lines = [line for line in (ducere.root / "updates.csv").read_text().splitlines() if not line.startswith("#")]
    (row,) = csv.reader(io.StringIO("\n".join(lines)))
    written = dict(zip(approval["import_columns"], row, strict=True))
    assert {name: written[name] for name in names} == completion["values"]
    assert (written["Principal Parts"], written["Meaning"]) == ("dūcō, dūxī", "old")

    after = ducere.imported(approval)
    observed = ducere.observe(plan, after)
    assert json.loads(observed.stdout)["observed"] == approval["selected_operations"]
    assert "Confirmed: 2 new cards in Anki" in observed.stderr
    anchor = load_state(ducere.journal)["anchors"][ducere.identity]
    assert anchor["cards"]["rows"] == sorted(after["notes"][0]["cards"]["rows"], key=lambda row: row["id"])
    assert anchor["history"] == ducere.note["history"]
    # The new values are the reviewed baseline; the content that was not approved keeps its old one.
    assert anchor["fields"] == after["notes"][0]["fields"] and "observed_fields" not in anchor
    assert observed.stderr.endswith("You can study again.\n")
    # The next plan starts from the new cards and offers none again.
    ducere.data = after
    again = ducere.plan()
    assert again["version"] == 1 and operations(again) == [] and "New cards" not in ducere.planned.stderr


def test_only_the_approved_operation_enables_its_slot(ducere: Handoff) -> None:
    plan = ducere.plan()
    first, second = operations(plan)
    content = [op["id"] for op in operations(plan, "field")]
    # The other fronts and the list of forms change with the new form and stay approvable beside it.
    assert {f"{ducere.identity}/field/{name}" for name in ("CompletionPresentPrompt", "Meaning")} <= set(content)
    assert all(op["supported"] for op in operations(plan, "field"))
    target = json.loads(ducere.approve(plan, *content).stdout)["targets"][ducere.identity]
    assert "additions" not in target
    assert not any(target["fields"][name] for name in target["fields"] if "PPP" in name)
    target = json.loads(ducere.approve(plan, first["id"]).stdout)["targets"][ducere.identity]
    assert target["fields"]["CompletionPPPEnabled"] == "1" and not target["fields"]["RecognitionPPPEnabled"]
    assert [added["ordinal"] for added in target["additions"]] == [first["ordinal"]]
    assert second["id"] not in json.dumps(target)


def rows(after: dict[str, Any]) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = after["notes"][0]["cards"]["rows"]
    return cards


UNEXPECTED: dict[str, Callable[[dict[str, Any]], object]] = {
    "missing": lambda after: rows(after).pop(),
    "extra": lambda after: rows(after).append(card(layout_version("3").slots[4], "new-4")),
    "twice": lambda after: rows(after).append({**rows(after)[-1], "id": "new-twin"}),
    "other-slot": lambda after: rows(after)[-1].update(ordinal=9, template_name="Recognition Supine"),
    "studied": lambda after: rows(after)[-1].update(reps=1),
    "suspended": lambda after: rows(after)[-1].update(suspended=True, queue=-1),
    "unknown-schedule": lambda after: rows(after)[-1].pop("type"),
    "review-log": lambda after: after["notes"][0]["history"]["rows"].append({"id": "log-new", "cid": "new-8"}),
    "sibling-schedule": lambda after: rows(after)[0].update(ivl=1),
    "sibling-unsuspended": lambda after: rows(after)[1].update(suspended=False, queue=2),
    "sibling-replaced": lambda after: rows(after)[0].update(id="other"),
    "personal-notes": lambda after: after["notes"][0].update(personal_digest="other"),
    "guid": lambda after: after["notes"][0].update(guid="other"),
    "tags": lambda after: after["notes"][0].update(tags=["later"]),
    "deck-options": lambda after: after.update(deck_options={"bury": False}),
}


@pytest.mark.parametrize("change", UNEXPECTED)
def test_any_other_result_stays_unresolved(ducere: Handoff, change: str) -> None:
    plan = ducere.plan()
    approval = json.loads(ducere.approve(plan, *(op["id"] for op in operations(plan))).stdout)
    ducere.emit(plan, approval)
    before = load_state(ducere.journal)["anchors"]
    after = ducere.imported(approval)
    UNEXPECTED[change](after)
    result = ducere.observe(plan, after)
    report = json.loads(result.stdout)
    assert report["unresolved"] == approval["selected_operations"] and report["observed"] == []
    assert "Not confirmed: 2 new cards." in result.stderr and "do not import the CSV file again" in result.stderr
    assert "study again" not in result.stderr
    assert load_state(ducere.journal)["anchors"] == before


def test_an_open_plan_is_never_replayed_and_can_still_be_confirmed(ducere: Handoff) -> None:
    plan = ducere.plan()
    approval = json.loads(ducere.approve(plan, *(op["id"] for op in operations(plan))).stdout)
    ducere.emit(plan, approval)
    after = ducere.imported(approval)
    rows(after).pop()
    ducere.observe(plan, after)
    (ducere.root / "updates.csv").unlink()
    refused = ducere.emit(plan, approval, ok=False).output
    # The plan is still open, so the advice is not to plan again.
    assert "do not import its file twice" in refused and "plan again" not in refused
    assert not (ducere.root / "updates.csv").exists()
    # A later capture of the exact result still confirms it, without another import.
    confirmed = ducere.observe(plan, ducere.imported(approval))
    assert json.loads(confirmed.stdout)["observed"] == approval["selected_operations"]


def review(side: dict[str, str], status: str, *decisions: tuple[str, str]) -> None:
    """Store the review of the PPP in the list of forms, as the generator does; decisions are (kind, status)."""
    claims = [{"claim": {"kind": kind}, "decision": {"status": decided}} for kind, decided in decisions]
    role = {"role": "perfect_passive_participle", "form": "ductum", "status": status, "claims": claims}
    stored = json.dumps({"roles": [role]})
    side["Principal Parts"] += f'<span hidden class="principal-part-review">{stored}</span>'


REJECTED = ("withheld", ("label", "withheld"))
REJECTION = "an earlier review rejected a form in this place; accept the current form to get this card"


REFUSED: dict[str, tuple[Callable[[Handoff], object], str]] = {
    "retired-note": (lambda h: h.note["tags"].append("Latinitas::Retired"), "retired note"),
    "retired-card": (
        lambda h: h.note["cards"]["rows"][0].update(
            retirement={
                **{"approval": "reviewed", "pre_suspended": False, "tool_suspended": False},
                "observed": h.snapshot().reference,
            }
        ),
        "retired card",
    ),
    "switched-off-by-hand": (lambda h: h.note["fields"].update(CompletionPPPAnswer="ductum"), "switched this card off"),
    "proposal-withholds-it": (lambda h: review(h.proposed, "withheld"), "withholds this form"),
    "rejected-before": (lambda h: review(h.note["fields"], *REJECTED), REJECTION),
    "retirement-proposed": (
        lambda h: h.extra.update(contributions={"lifecycle_tags": ["latinitas::retired"]}),
        "retired note",
    ),
    "sibling-would-retire": (lambda h: h.proposed.update(CompletionPresentEnabled=""), "take away an existing card"),
    "enabled-without-card": (lambda h: h.note["cards"]["rows"].pop(0), "switched on but missing"),
    "keep-destination": (
        lambda h: h.extra.update(
            decisions={"field:CompletionPPPEnabled": {"action": "keep_destination", "approval": "no such card"}}
        ),
        "kept field or a reviewed decision",
    ),
    "blank-for-anki": (
        lambda h: h.extra.update(
            decisions={
                "field:CompletionPPPPrompt": {"action": "replacement", "value": "<div><br></div>", "approval": "me"}
            }
        ),
        "without text",
    ),
    "odd-guard": (lambda h: h.proposed.update(CompletionPPPEnabled="<br>"), "switched off or without text"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_unsafe_additions_are_listed_with_a_reason_and_refused(ducere: Handoff, case: str) -> None:
    change, reason = REFUSED[case]
    change(ducere)
    owners = {**NO_OWNERS, "keep_tags": ducere.note["tags"]}
    ducere.adopt(owners)
    plan = ducere.plan()
    (operation,) = [op for op in operations(plan) if op["template_name"] == "Completion PPP"]
    assert operation["supported"] is False and reason in operation["reason"]
    assert reason in ducere.planned.stderr and f"--operation {operation['id']}" not in ducere.planned.stderr
    assert reason in ducere.approve(plan, operation["id"], ok=False).output


def test_an_unresolved_retirement_offers_no_card(ducere: Handoff) -> None:
    """The learner removed the tag that the tool had set, and the proposal still asks for it."""
    tag = "latinitas::retired"
    ducere.note["tags"] = [tag]
    ducere.adopt({**NO_OWNERS, "lifecycle_tags": [tag]})
    ducere.note["tags"] = []
    ducere.extra["contributions"] = {"lifecycle_tags": [tag]}
    plan = ducere.plan()
    assert plan["notes"][0]["classification"] == "conflict"
    assert [op["supported"] for op in operations(plan)] == [False, False]


@pytest.mark.parametrize(
    ("proposed", "offered"),
    [
        (("present", ("label", "accepted")), True),
        (("withheld", ("label", "withheld")), False),
    ],
)
def test_a_newer_decision_replaces_a_rejection(ducere: Handoff, proposed: Any, offered: bool) -> None:
    review(ducere.note["fields"], *REJECTED)
    review(ducere.proposed, *proposed)
    ducere.adopt()
    assert [op["supported"] for op in operations(ducere.plan())] == [offered, offered]


def test_a_rejected_segmentation_does_not_withhold_the_card(ducere: Handoff) -> None:
    review(ducere.note["fields"], "present", ("segmentation", "withheld"))
    ducere.adopt()
    assert all(op["supported"] for op in operations(ducere.plan()))


def test_cards_that_a_plan_could_not_check_are_reported(ducere: Handoff) -> None:
    """The learner studied after the last capture, which is the normal state of a note in use."""
    ducere.note["cards"]["rows"][0].update(reps=6)
    plan = ducere.plan()
    assert operations(plan) == [] and plan["version"] == 1
    assert "dūcere, 2 new cards: changed identity/card evidence requires reconciliation." in ducere.planned.stderr
    assert "run managed reconcile with this one" in ducere.planned.stderr
    # The advice works.
    snapshot = {"binding": ducere.binding, "snapshot": ducere.data}
    request = {**snapshot, "ownership": {ducere.identity: NO_OWNERS}, "review": "studied"}
    ducere.run("reconcile", request, "--state", str(ducere.journal))
    assert all(op["supported"] for op in operations(ducere.plan()))


def test_accepting_only_the_segmentation_does_not_lift_a_rejection(ducere: Handoff) -> None:
    review(ducere.note["fields"], *REJECTED)
    review(ducere.proposed, "present", ("segmentation", "accepted"))
    ducere.adopt()
    assert [op["reason"] for op in operations(ducere.plan())] == [REJECTION] * 2


@pytest.mark.parametrize("rewritten", ["by an approved update", "in Anki", "by the editor of Anki"])
def test_a_rejection_outlives_the_text_that_stored_it(ducere: Handoff, rewritten: str) -> None:
    """The export with the stale rejection replaces the list of forms, or the learner edits it."""
    review(ducere.note["fields"], *REJECTED)
    ducere.adopt()
    fields = ducere.note["fields"]
    if rewritten == "in Anki":
        fields["Principal Parts"] = "dūcō, dūxī!"
    elif rewritten == "by the editor of Anki":
        fields["Principal Parts"] = fields["Principal Parts"].replace("hidden", 'hidden=""')
        ducere.adopt()
    else:
        cards = ducere.proposed
        ducere.proposed = {**cards, **{name: "" for name in cards if "PPP" in name}}
        plan = ducere.plan()
        approval = json.loads(ducere.approve(plan, f"{ducere.identity}/field/Principal Parts").stdout)
        ducere.emit(plan, approval)
        ducere.data = ducere.imported(approval)
        ducere.observe(plan, ducere.data)
        ducere.proposed = cards
    assert [op["reason"] for op in operations(ducere.plan())] == [REJECTION] * 2
    review(ducere.proposed, "present", ("label", "accepted"))
    assert all(op["supported"] for op in operations(ducere.plan()))


def test_a_rejection_outlives_a_restored_backup(ducere: Handoff) -> None:
    """An approved update wrote the rejection into the note, and then the learner went back to the older note."""
    restored, cards = deepcopy(ducere.data), dict(ducere.proposed)
    ducere.proposed.update({name: "" for name in cards if "PPP" in name})
    review(ducere.proposed, *REJECTED)
    plan = ducere.plan()
    approval = json.loads(ducere.approve(plan, f"{ducere.identity}/field/Principal Parts").stdout)
    ducere.emit(plan, approval)
    ducere.observe(plan, ducere.imported(approval))
    request = {"binding": ducere.binding, "snapshot": restored, "ownership": {ducere.identity: NO_OWNERS}}
    ducere.run("reconcile", {**request, "review": "restored"}, "--state", str(ducere.journal))
    ducere.proposed = cards
    assert [op["reason"] for op in operations(ducere.plan())] == [REJECTION] * 2


def test_a_kept_field_is_never_filled_by_an_addition(ducere: Handoff) -> None:
    ducere.adopt({**NO_OWNERS, "keep_fields": ["CompletionPPPEnabled"]})
    completion, recognition = operations(ducere.plan())
    assert not completion["supported"] and recognition["supported"]


@pytest.mark.parametrize("status", ["withheld", "missing", "ambiguous"])
def test_a_withheld_proposal_offers_no_card(ducere: Handoff, status: str) -> None:
    ducere.extra["status"] = status
    assert operations(ducere.plan()) == []


def reidentified(plan: dict[str, Any], change: Callable[[dict[str, Any]], object]) -> dict[str, Any]:
    changed = deepcopy(plan)
    del changed["plan_id"]
    change(operations(changed)[0])
    return changed | {"plan_id": _digest(changed)}


@pytest.mark.parametrize("stale", ["snapshot", "baseline", "approval", "ordinal", "template", "slot", "value"])
def test_stale_or_changed_evidence_is_refused_before_anything_is_written(ducere: Handoff, stale: str) -> None:
    plan = ducere.plan()
    selected = [op["id"] for op in operations(plan)]
    approval = json.loads(ducere.approve(plan, *selected).stdout)
    changes: dict[str, Callable[[dict[str, Any]], object]] = {
        "ordinal": lambda op: op.update(ordinal=4),
        "template": lambda op: op.update(template_name="Completion Supine"),
        "slot": lambda op: op.update(semantic_key="principal_part_completion:gerund"),
        "value": lambda op: op["values"].update(CompletionPPPAnswer="other"),
    }
    if stale == "snapshot":
        ducere.note["cards"]["rows"][0].update(reps=6)
    elif stale == "baseline":
        ducere.adopt({**NO_OWNERS, "keep_fields": ["Meaning"]})
    elif stale == "approval":
        approval["targets"][ducere.identity]["additions"].pop()
    elif stale == "slot":
        plan = reidentified(plan, changes[stale])
        assert "unknown or repurposed" in ducere.approve(plan, *selected, ok=False).output
    else:
        plan = reidentified(plan, changes[stale])
        approval = json.loads(ducere.approve(plan, *selected).stdout)
    before = ducere.journal.read_bytes()
    output = ducere.emit(plan, approval, ok=False).output
    assert any(word in output for word in ("stale", "replan", "changed approval"))
    assert ducere.journal.read_bytes() == before and not (ducere.root / "updates.csv").exists()


def test_plans_saved_before_additions_existed_keep_their_meaning(ducere: Handoff) -> None:
    """The plan identity comes from the version before card additions, for the same request."""
    proposal = {"identity": ducere.identity, "fields": ducere.proposed, "contributions": {}}
    saved = compose_plan(ducere.snapshot(), load_state(ducere.journal), [proposal], PROFILE, offer_additions=False)
    assert saved["plan_id"] == "f52cde76bffdd3d62eb96360ec1c548eaeec45dd98bf991dc3f0ea3dd06c87c0"
    assert not any(op["supported"] for op in operations(saved))
    approval = approve_plan(saved, [f"{ducere.identity}/field/Meaning"], "checked")
    assert json.loads(ducere.emit(saved, approval).stdout)["emitted"] == approval["selected_operations"]
    assert '"additions"' not in ducere.journal.read_text()


def test_a_journal_with_an_unknown_added_slot_does_not_load(ducere: Handoff) -> None:
    plan = ducere.plan()
    ducere.emit(plan, json.loads(ducere.approve(plan, operations(plan)[0]["id"]).stdout))
    journal = json.loads(ducere.journal.read_text())
    (pending,) = journal["plans"][plan["plan_id"]]["operations"].values()
    pending["target"]["additions"][0]["ordinal"] = 4
    ducere.journal.write_text(json.dumps(journal))
    with pytest.raises(ValueError, match="unknown, repurposed or repeated slot"):
        load_state(ducere.journal)


def test_a_marker_that_no_operation_corrects_is_reported(ducere: Handoff) -> None:
    marked = f"dūcō, dūxī, ductum {card_text('part_review_required', 'de')}"
    ducere.note["fields"]["Principal Parts"] = marked
    ducere.adopt({**NO_OWNERS, "keep_fields": ["Principal Parts"]})
    plan = ducere.plan()
    assert [op["review_marker"] for op in operations(plan)] == [{"field": "Principal Parts", "operation": None}] * 2
    assert "This plan cannot correct it" in ducere.planned.stderr
    # Readable review data that marks another form says nothing about this one.
    review(ducere.note["fields"], "present")
    ducere.adopt()
    assert not any("review_marker" in op for op in operations(ducere.plan()))


@pytest.fixture
def pair(ducere: Handoff) -> dict[str, Any]:
    """A second managed note beside the first one, whose last card was never studied."""
    first = ducere.note
    both = fixture(generated(recipes=RECIPES), generated(recipes=RECIPES, sense="other"))[0].payload
    (other,) = [note for note in both["notes"] if note["identity"] != first["identity"]]
    second = {**deepcopy(first), **{key: other[key] for key in ("identity", "source", "guid", "local_id")}}
    second["fields"].update({"LatinitasID": second["identity"], "Lemma": "capere"})
    second["cards"]["rows"] = [{**row, "id": f"second-{row['id']}"} for row in second["cards"]["rows"]]
    second["cards"]["rows"][-1].update(NEW_CARD, suspended=False)
    ducere.data.update(notes=[first, second], managed_set=both["managed_set"], expected_count=2)
    owners = dict.fromkeys((first["identity"], second["identity"]), NO_OWNERS)
    save_state(ducere.journal, adopt(ducere.snapshot(), owners, "reviewed"))
    return second


def test_study_waits_until_every_note_of_the_plan_is_confirmed(ducere: Handoff, pair: dict[str, Any]) -> None:
    update = {"identity": pair["identity"], "fields": {**pair["fields"], "Meaning": "fangen"}, "contributions": {}}
    requests = [*ducere.plan()["requests"], update]
    plan = compose_plan(ducere.snapshot(), load_state(ducere.journal), requests, PROFILE)
    (added, _) = [op["id"] for note in plan["notes"] for op in note["operations"] if op["kind"] == "add"]
    approval = approve_plan(plan, [added, f"{pair['identity']}/field/Meaning"], "checked")
    ducere.emit(plan, approval)
    after = ducere.imported(approval)
    result = ducere.observe(plan, after)
    assert json.loads(result.stdout)["observed"] == [added]
    assert "Confirmed: 1 new card" in result.stderr and "Not confirmed: other changes" in result.stderr
    assert "Do not review, edit or sync yet" in result.stderr and "study again" not in result.stderr
    after["notes"][1].update(fields=approval["targets"][pair["identity"]]["fields"])
    assert "You can study again." in ducere.observe(plan, after).stderr
    # Observing it once more while a later plan is open must not release the learner.
    ducere.data = after
    later = compose_plan(ducere.snapshot(), load_state(ducere.journal), requests, PROFILE)
    (ducere.root / "updates.csv").unlink()
    remaining = [op["id"] for note in later["notes"] for op in note["operations"] if op["supported"]]
    ducere.emit(later, approve_plan(later, remaining, "checked"))
    again = ducere.observe(plan, after).stderr
    assert "Another plan is still open." in again and "study again" not in again


def test_a_card_taken_from_another_note_is_not_new(ducere: Handoff, pair: dict[str, Any]) -> None:
    plan = ducere.plan()
    approval = json.loads(ducere.approve(plan, operations(plan)[0]["id"]).stdout)
    ducere.emit(plan, approval)
    after = ducere.imported(approval)
    rows(after)[-1]["id"] = after["notes"][1]["cards"]["rows"].pop()["id"]
    assert "Not confirmed: 1 new card." in ducere.observe(plan, after).stderr


@pytest.mark.parametrize("version", ["corpus-v1", "phrase-v1"])
def test_note_types_without_a_lemma_or_forms_pass_every_step(tmp_path: Path, version: str) -> None:
    layout = layout_version(version)
    data = fixture(generated())[0].payload
    data["schema"] = schema_contract("model", version)
    note = data["notes"][0]
    fields = {name: note["fields"].get(name, "") if "Source" in name else "" for name in layout.managed_fields}
    first, added = layout.slots[0], layout.slots[-1]
    fields.update({"LatinitasID": note["identity"], "Note Schema": version})
    fields.update({first.enabled_field: "1", first.prompt_field: "q", first.answer_field: "a"})
    note.update(fields=fields)
    note["cards"]["rows"] = [card(first, "old")]
    proposed = {**fields, added.enabled_field: "1", added.prompt_field: "new q", added.answer_field: "new a"}
    handoff = Handoff(tmp_path, data, proposed)
    plan = handoff.plan()
    approval = json.loads(handoff.approve(plan, operations(plan)[0]["id"]).stdout)
    emitted = handoff.emit(plan, approval)
    observed = handoff.observe(plan, handoff.imported(approval))
    name = f"  note {handoff.identity}: {added.template_name}\n"
    assert all(name in step.stderr for step in (handoff.planned, emitted, observed))


@pytest.mark.parametrize("version", ["3", NOMINAL_LAYOUT])
def test_a_source_id_with_html_characters_can_gain_a_card(tmp_path: Path, version: str) -> None:
    layout = layout_version(version)
    data = fixture(generated())[0].payload
    note = data["notes"][0]
    key = note["source"][2]
    scope, source_id = 's&"<1>"', "a&amp;b"
    identity = derive_latinitas_id(source_id, key, source_scope=scope)
    data["schema"] = schema_contract("model", version)
    data["managed_set"] = {"scope": scope, "members": [[identity, scope, source_id, key]]}
    first, added = layout.slots[0], layout.slots[1]
    fields = dict.fromkeys(layout.managed_fields, "") | {"LatinitasID": identity, "Note Schema": version}
    fields |= {"Source Scope": "s&amp;&quot;&lt;1&gt;&quot;", "Source ID": "a&amp;amp;b"}
    fields |= {first.enabled_field: "1", first.prompt_field: "q", first.answer_field: "a"}
    note.update(identity=identity, source=[scope, source_id, key], fields=fields)
    note["cards"]["rows"] = [card(first, "old")]
    proposed = {**fields, added.enabled_field: "1", added.prompt_field: "new q", added.answer_field: "new a"}
    handoff = Handoff(tmp_path, data, proposed)
    handoff.profile = {**PROFILE, "nominal": {"generated_note_type": "Latinitas"}}
    plan = handoff.plan()
    assert [(op["kind"], op["supported"]) for op in plan["notes"][0]["operations"]] == [("add", True)]
    approval = json.loads(handoff.approve(plan, operations(plan)[0]["id"]).stdout)
    handoff.emit(plan, approval)
    assert ",a&amp;amp;b," in (tmp_path / "updates.csv").read_text()
    observed = json.loads(handoff.observe(plan, handoff.imported(approval)).stdout)
    assert observed["observed"] == approval["selected_operations"] and not observed["unresolved"]

    # This is the raw ID, but as a stored value it belongs to the source a&b.
    handoff.data = handoff.imported(approval)
    handoff.proposed = {**proposed, "Source ID": "a&amp;b"}
    (refused,) = handoff.plan()["notes"]
    assert refused["blocked"] == ["proposal identity/object requires confirmation"] and not refused["operations"]

    # An approval from before this fix has this result for a note whose quotes Anki's editor rewrote.
    handoff.proposed = proposed
    handoff.data["notes"][0]["fields"]["Source Scope"] = 's&amp;"&lt;1&gt;"'
    (refused,) = handoff.plan()["notes"]
    assert refused["blocked"] == ["proposal identity/object requires confirmation"] and not refused["operations"]


def decks(*names: str, filtered: str = "") -> dict[str, Any]:
    """Deck rows as capture stores them: levels joined by U+001F, and a filtered deck by its kind."""
    rows = [{"id": 1700000000000 + index, "name": name, "kind": "0a020801"} for index, name in enumerate(names)]
    return {"decks": [*rows, {"id": 5, "name": filtered, "kind": "1200"}] if filtered else rows, "deck_config": []}


@pytest.mark.parametrize(
    ("target", "existing"),
    [
        ("Latin::Latinitas", ["Latin", "Latin\x1fLatinitas"]),
        ("latin :: LATINITAS", ["Latin", "Latin\x1fLatinitas"]),
        ("STRASSE", ["Straße"]),
        ("U\u0308bung", ["\u00dcbung"]),
        ("Latin::::x", ["Latin\x1fblank\x1fx"]),
        ("02024", ["2024"]),
        ("007", ["007"]),
        ("Latin:", ["Latin"]),
        ("1700000000000", ["Other"]),
    ],
)
def test_a_target_deck_is_found_as_anki_finds_it(ducere: Handoff, target: str, existing: list[str]) -> None:
    ducere.data["deck_options"] = decks(*existing)
    assert missing_target_deck(ducere.snapshot(), {"target_deck": target}) is None


@pytest.mark.parametrize(
    ("target", "evidence"),
    [
        ("Latin::Latinitas", decks("Latin", "Latinitas", "Latin\x1fLatinitas\x1fOld")),
        ("Latin", decks("Default", filtered="Latin")),
        ("7", decks("007")),
    ],
)
def test_a_missing_target_deck_is_refused_before_anything_is_written(
    ducere: Handoff, target: str, evidence: Any
) -> None:
    """The import would create the deck, and the changed deck evidence would leave every card unconfirmed."""
    ducere.data["deck_options"] = evidence
    ducere.profile = {**PROFILE, "target_deck": target}
    ducere.adopt()
    plan = ducere.plan()
    expected = f'no normal deck named "{target}"'
    assert expected in ducere.planned.stderr.partition("New cards:")[0]
    approval = json.loads(ducere.approve(plan, *(op["id"] for op in operations(plan))).stdout)
    before = ducere.journal.read_bytes()
    output = ducere.emit(plan, approval, ok=False).output
    assert expected in output and "set target_deck" in output and "wrote nothing" in output
    assert ducere.journal.read_bytes() == before and not (ducere.root / "updates.csv").exists()


def test_study_before_planning_names_the_step_that_helps(ducere: Handoff) -> None:
    """A review of any card changes the deck rows; an edit of Personal Notes changes only the note."""
    ducere.data["deck_options"] = {"bury": False}
    request: dict[str, Any] = {"binding": ducere.binding, "snapshot": ducere.data}
    request["baseline"] = load_state(ducere.journal)
    request |= {"proposals": [], "effective_profile": PROFILE}
    assert "Run managed reconcile with this capture" in ducere.run("plan", request, ok=False).output
    elsewhere = {**ducere.data, "destination": "other"}
    request |= {"binding": {**ducere.binding, "destination": "other"}, "snapshot": elsewhere}
    output = ducere.run("plan", request, ok=False).output
    assert "wrong destination" in output and "reconcile" not in output
    assert "adopt this capture into a new journal" in output

    ducere.adopt()
    ducere.note["personal_digest"] = "edited"
    plan = ducere.plan()
    approval = json.loads(ducere.approve(plan, operations(plan)[0]["id"]).stdout)
    assert "Run managed reconcile with this capture" in ducere.emit(plan, approval, ok=False).output


def test_study_while_a_plan_is_open_asks_to_observe_it_first(ducere: Handoff) -> None:
    plan = ducere.plan()
    ducere.emit(plan, json.loads(ducere.approve(plan, operations(plan)[0]["id"]).stdout))
    ducere.data["deck_options"] = {"bury": False}
    request = {"binding": ducere.binding, "snapshot": ducere.data, "baseline": load_state(ducere.journal)}
    output = ducere.run("plan", {**request, "proposals": [], "effective_profile": PROFILE}, ok=False).output
    assert "An emitted plan is still open" in output and "observe the result" in output


def test_a_forgotten_observation_or_confirmation_is_named(ducere: Handoff) -> None:
    plan = ducere.plan()
    approval = json.loads(ducere.approve(plan, *(op["id"] for op in operations(plan))).stdout)
    ducere.emit(plan, approval)
    after = ducere.imported(approval)
    request = {"binding": ducere.binding, "snapshot": after, "plan_id": plan["plan_id"], "report": "imported"}
    unconfirmed = ducere.run("observe", request, "--state", str(ducere.journal)).stderr
    assert "repeat managed observe with --interval-confirmed" in unconfirmed
    ducere.data = after
    ducere.plan()
    assert f"observe the result with plan_id {plan['plan_id']}." in ducere.planned.stderr


def _study(after: dict[str, Any]) -> None:
    rows(after)[-1].update(type=1, queue=1, reps=1)
    after["notes"][0]["history"]["rows"].append({"id": "log-new", "cid": "new-8"})
    after["deck_options"] = {"bury": False}


# Whether the learner also studied, what else differs, and whether reconciling is the right advice.
LATER: dict[str, tuple[bool, Callable[[dict[str, Any]], object], bool]] = {
    "study": (True, lambda after: None, True),
    "tag": (False, lambda after: after["notes"][0]["tags"].append("mine"), True),
    "personal-notes": (False, lambda after: after["notes"][0].update(personal_digest="edited"), True),
    "study-and-missing-card": (True, lambda after: rows(after).pop(), False),
    "study-and-extra-card": (True, UNEXPECTED["extra"], False),
    "study-and-lost-earlier-card": (True, lambda after: rows(after).pop(0), False),
    "lost-review": (False, lambda after: after["notes"][0]["history"]["rows"].clear(), False),
    "wrong-field": (False, lambda after: after["notes"][0]["fields"].update(Meaning="from another column"), False),
    "lost-tag": (False, lambda after: after["notes"][0].update(tags=[]), False),
}


@pytest.mark.parametrize("change", LATER)
def test_only_a_complete_import_with_later_work_is_kept(ducere: Handoff, change: str) -> None:
    ducere.note["tags"] = ["own"]
    ducere.adopt({**NO_OWNERS, "keep_tags": ["own"]})
    plan = ducere.plan()
    approval = json.loads(ducere.approve(plan, *(op["id"] for op in operations(plan))).stdout)
    ducere.emit(plan, approval)
    after = ducere.imported(approval)
    studied, alter, kept = LATER[change]
    if studied:
        _study(after)
    alter(after)
    stderr = ducere.observe(plan, after).stderr
    assert "Not confirmed: 2 new cards." in stderr
    assert ("Do not restore a backup" in stderr) is kept
    assert ("Personal Notes also changed: dūcere." in stderr) is (change == "personal-notes")
    if kept:
        owners = {ducere.identity: {**NO_OWNERS, "keep_tags": after["notes"][0]["tags"]}}
        request = {"binding": ducere.binding, "snapshot": after, "ownership": owners, "review": "studied"}
        ducere.run("reconcile", request, "--state", str(ducere.journal))
        ducere.data = after
        assert operations(ducere.plan()) == []


@pytest.mark.parametrize(
    "opening",
    [
        '<span class="principal-part-review" hidden="">',
        "<SPAN HIDDEN CLASS='principal-part-review'>",
        '<span hidden="hidden" style="color: red" class="x principal-part-review">',
    ],
)
def test_a_rejection_is_read_however_the_editor_writes_its_markup(ducere: Handoff, opening: str) -> None:
    fields = ducere.note["fields"]
    fields["Principal Parts"] += f" {card_text('part_review_required', 'de')}"
    review(fields, *REJECTED)
    text = fields["Principal Parts"].replace('<span hidden class="principal-part-review">', opening)
    text = text.replace(": ", ":&nbsp;")
    fields["Principal Parts"] = text.replace("</span>", "</SPAN>") if opening.startswith("<SPAN") else text
    ducere.adopt()
    assert [op["reason"] for op in operations(ducere.plan())] == [REJECTION] * 2


REVIEW = '<span hidden class="principal-part-review">'
UNREADABLE = "a review stored for this note cannot be read; accept the current form to get this card"


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (lambda text: text.replace(REVIEW, f"<span hidden>lost end tag{REVIEW}"), REJECTION),
        (lambda text: text.replace(REVIEW, f'{REVIEW}{{"roles": []}}</span>{REVIEW}'), REJECTION),
        # The generator writes a control character of the source so, which JSON does not know.
        (lambda text: text.replace("ductum", r"ductum\x93"), REJECTION),
        (lambda text: f"<!-- {text}", UNREADABLE),
        (lambda text: text.replace('{"roles"', "[" * 200_000), UNREADABLE),
        (lambda text: text.replace("{", "", 1), UNREADABLE),
        (lambda text: re.sub(r'"role": ("[^"]+")', r'"role": [\1]', text), UNREADABLE),
    ],
)
def test_a_damaged_review_never_hides_a_rejection(ducere: Handoff, damage: Callable[[str], str], reason: str) -> None:
    review(ducere.note["fields"], *REJECTED)
    ducere.note["fields"]["Principal Parts"] = damage(ducere.note["fields"]["Principal Parts"])
    ducere.adopt()
    assert [op["reason"] for op in operations(ducere.plan())] == [reason] * 2


def test_long_texts_are_shortened_but_not_the_command(ducere: Handoff) -> None:
    ducere.proposed.update(CompletionPPPPrompt="p" * 200_000, CompletionPPPAnswer="a" * 200_000)
    plan = ducere.plan()
    assert len(ducere.planned.stderr) < 6_000
    assert ducere.planned.stderr.count("shortened from 200000 characters") == 2
    assert all(f"--operation {op['id']} " in ducere.planned.stderr for op in operations(plan))
    assert operations(plan)[0]["values"]["CompletionPPPPrompt"] == "p" * 200_000


def test_import_advice_needs_a_safely_recorded_emission(ducere: Handoff, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = ducere.plan()
    approval = json.loads(ducere.approve(plan, operations(plan)[0]["id"]).stdout)
    saves = []

    def save_then_fail(path: Path, state: Any) -> None:
        save_state(path, state)
        saves.append(path)
        if len(saves) == 2:
            raise OSError("fsync failed")

    monkeypatch.setattr("latinitas_cards.managed_application.save_state", save_then_fail)
    result = ducere.emit(plan, approval, ok=False)
    assert json.loads(result.stdout)["emission"]["status"] == "unknown"
    assert "Next: import" not in result.stderr and "Do not import a file from this path" in result.stderr


def test_an_existing_output_file_is_reported_and_kept(ducere: Handoff) -> None:
    output = ducere.root / "updates.csv"
    output.write_text("earlier file")
    plan = ducere.plan()
    approval = json.loads(ducere.approve(plan, operations(plan)[0]["id"]).stdout)
    result = ducere.emit(plan, approval, ok=False)
    assert "was not written safely" in result.stderr and "another --output name" in result.stderr
    assert output.read_text() == "earlier file"
    error = json.loads(result.stdout)["emission"]["error"]
    assert error == f"File exists: {output}" and ".updates.csv." not in result.output


def test_generated_notes_offer_the_marker_update_and_never_a_rejected_card(tmp_path: Path) -> None:
    """A real PPP starts withheld; accepting its label offers both cards, rejecting it offers none."""
    source, saved = write_deck(tmp_path, [("dūcere, dūcō, dūxī, ductum", "Verb")])
    save(saved, "placeholders")
    generate(source, saved, *APPROVE)

    def exported() -> dict[str, str]:
        (row,) = notes(tmp_path / "verbs.csv").values()
        row.pop("Tags")
        return row

    old = exported()
    layout = layout_version("3")
    data = fixture(generated())[0].payload
    member = [old["LatinitasID"], old["Source Scope"], old["Source ID"], "lexeme-1"]
    data["managed_set"] = {"scope": old["Source Scope"], "members": [member]}
    slots = [slot for slot in layout.slots if old[slot.enabled_field]]
    data["notes"][0].update(
        identity=member[0],
        source=member[1:],
        fields=old,
        cards={"complete": True, "rows": [card(slot, f"old-{slot.ordinal}") for slot in slots]},
    )
    decide(source, saved, ("ductum", "label", "withheld", None))
    generate(source, saved, *APPROVE)
    handoff = Handoff(tmp_path, data, exported())
    assert operations(handoff.plan()) == []

    (Path(f"{source}.claims.json")).unlink()
    decide(source, saved, ("ductum", "label", "accepted", None))
    generate(source, saved, *APPROVE)
    handoff.proposed = exported()
    assert "ductum" in review_data(handoff.proposed["Principal Parts"])["roles"][3]["form"]
    plan = handoff.plan()
    marker = {"field": "Principal Parts", "operation": f"{member[0]}/field/Principal Parts"}
    assert [(op["template_name"], op["supported"], op["review_marker"]) for op in operations(plan)] == [
        (name, True, marker) for name in PPP
    ]
    # A field name has a space, so the printed option is quoted.
    assert f"  --operation '{marker['operation']}'\n" in handoff.planned.stderr
    assert "Answer: ductum\n" in handoff.planned.stderr
    target = json.loads(handoff.approve(plan, operations(plan)[0]["id"]).stdout)["targets"][member[0]]
    assert target["fields"]["Principal Parts"] == old["Principal Parts"]


def test_nominal_notes_gain_cards_the_same_way(tmp_path: Path) -> None:
    layout = layout_version(NOMINAL_LAYOUT)
    data = fixture(generated())[0].payload
    data["schema"] = schema_contract("model", NOMINAL_LAYOUT)
    for template, back in zip(data["schema"]["templates"], NOMINAL_BACK_VARIANTS["disclosure-de-1"], strict=True):
        template["back_digest"] = hashlib.sha256(back.encode()).hexdigest()
    note = data["notes"][0]
    enabled = {name: "" for name in layout.managed_fields}
    first, added = layout.slots[0], layout.slots[1]
    enabled.update({first.enabled_field: "1", first.prompt_field: "partis", first.answer_field: "pars"})
    for name in ("LatinitasID", "Source ID", "Source Scope"):
        enabled[name] = note["fields"][name]
    enabled.update({"Note Schema": NOMINAL_LAYOUT, "Lemma": "pars", "Dictionary Form": "pars, partis f."})
    note.update(fields=enabled)
    note["cards"]["rows"] = [card(first, "old", type=2, queue=2, reps=3)]
    proposed = {**enabled, added.enabled_field: "1", added.prompt_field: "pars, ____", added.answer_field: "partis"}
    handoff = Handoff(tmp_path, data, proposed)
    handoff.profile = {**PROFILE, "generated_note_type": "Verbs", "nominal": {"generated_note_type": "Latinitas"}}
    plan = handoff.plan()
    (operation,) = operations(plan)
    assert (operation["template_name"], operation["supported"]) == ("Nominal Completion GenSg", True)
    approval = json.loads(handoff.approve(plan, operation["id"]).stdout)
    handoff.emit(plan, approval)
    observed = handoff.observe(plan, handoff.imported(approval))
    assert json.loads(observed.stdout)["observed"] == [operation["id"]]
    assert "pars: Nominal Completion GenSg" in observed.stderr
