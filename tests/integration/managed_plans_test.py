"""Sanitized offline plans; no fixture constitutes native import proof."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from card_lifecycle_test import capture, fixture, generated
from corpus_exercises_test import profile
from corpus_facts_test import Fixture, text
from corpus_notes_test import LINES, rendered
from typer.testing import CliRunner

from latinitas_cards.cli import app
from latinitas_cards.destination_state import (
    BoundDestination,
    DestinationSnapshot,
    ReconciliationRequired,
    _digest,
    _encoded,
    adopt,
    read_snapshot,
)
from latinitas_cards.managed_plans import approve_plan, compose_plan, verify_approval
from latinitas_cards.reference_templates import REFERENCE_BACK_VARIANTS


def adopted_layout(version: str, answer: str) -> tuple[dict[str, Any], DestinationSnapshot, dict[str, Any], Any]:
    """A destination with one note of the layout, whose only card is the one with ``answer``."""
    from latinitas_cards.destination_state import schema_contract
    from latinitas_cards.managed_layouts import layout_version

    original, _ = fixture(generated())
    data = original.payload
    layout = layout_version(version)
    data["schema"] = schema_contract("model", version)
    note = data["notes"][0]
    slot = next(s for s in layout.slots if s.answer_field == answer)
    note["fields"] = {name: note["fields"].get(name, "") for name in layout.managed_fields}
    if "Note Schema" in note["fields"]:
        note["fields"]["Note Schema"] = version
    for sibling in layout.slots:
        note["fields"][sibling.enabled_field] = ""
    note["fields"].update({slot.enabled_field: "1", slot.prompt_field: "Latin prompt", answer: "old answer"})
    note["cards"]["rows"] = [
        {
            "id": "retained",
            "semantic_key": slot.semantic_key,
            "ordinal": slot.ordinal,
            "template_name": slot.template_name,
            "suspended": False,
            "due": 73,
        }
    ]
    snapshot = capture(data)
    state = adopt(
        snapshot,
        {
            note["identity"]: {
                "source_tags": [],
                "configured_tags": [],
                "keep_tags": [],
                "keep_fields": [],
            }
        },
        "explicit adoption",
    )
    return data, snapshot, state, slot


@pytest.mark.parametrize(
    "version,answer",
    [
        ("3", "RecognitionPerfectAnswer"),
        ("phrase-v1", "PhraseTranslationAnswer"),
        ("parsing-v1", "ParsingAnswer"),
        ("nominal-v1", "NominalRecognitionMascFemAnswer"),
    ],
)
def test_retained_payloads_use_bound_layout_and_reject_structural_changes(
    tmp_path: Path, version: str, answer: str
) -> None:
    from latinitas_cards.destination_state import load_state, reconcile, save_state
    from latinitas_cards.managed_application import emit_updates, observe_updates

    data, snapshot, state, slot = adopted_layout(version, answer)
    note = data["notes"][0]
    proposal = {"identity": note["identity"], "fields": dict(note["fields"], **{answer: "new answer"})}
    profile: dict[str, Any] = {"generated_note_type": "Latinitas", "target_deck": "Latin"}
    if version == "nominal-v1":
        profile.update(generated_note_type="Verbs", nominal={"generated_note_type": "Latinitas"})
    plan = compose_plan(snapshot, state, [proposal], profile)
    operation = next(op for op in plan["notes"][0]["operations"] if op.get("field") == answer)
    assert operation["supported"] is True
    approved = approve_plan(plan, [operation["id"]], "separate write review")
    assert approved["targets"][note["identity"]]["fields"][answer] == "new answer"
    assert "Personal Notes" not in approved["import_columns"]
    verify_approval(plan, approved, snapshot, state)
    journal = tmp_path / "state.json"
    save_state(journal, state)
    backup = tmp_path / "backup.bin"
    backup.write_bytes(b"operator-attested synthetic backup; not native proof")
    output = tmp_path / "updates.csv"
    emitted = emit_updates(plan, approved, snapshot, journal, backup, "restore fixture", output, "Latinitas", "Latin")
    assert emitted["observed"] == []
    assert load_state(journal)["anchors"][note["identity"]]["fields"][answer] == "old answer"
    after = deepcopy(data)
    after.update(snapshot_id="after", artifact_sha256="b" * 64)
    after["notes"][0]["fields"][answer] = "new answer"
    observed = capture(after)
    result = observe_updates(journal, plan["plan_id"], observed, "manual synthetic import", interval_confirmed=True)
    assert result["observed"] == [operation["id"]]
    updated = load_state(journal)
    assert updated["anchors"][note["identity"]]["fields"][answer] == "new answer"
    assert updated["anchors"][note["identity"]]["cards"] == note["cards"]
    assert updated["anchors"][note["identity"]]["history"] == note["history"]
    assert reconcile(observed, updated) == ()
    proposal["fields"][answer] = "third answer"
    with pytest.raises(ReconciliationRequired, match="changed"):
        verify_approval(compose_plan(snapshot, state, [proposal], {}), approved, snapshot, state)
    proposal["fields"][slot.enabled_field] = ""
    withdrawn = compose_plan(snapshot, state, [proposal], {})
    assert any(op["kind"] == "retire" and not op["supported"] for op in withdrawn["notes"][0]["operations"])
    with pytest.raises(ReconciliationRequired, match="unsupported"):
        approve_plan(withdrawn, [op["id"] for op in withdrawn["notes"][0]["operations"]], "review")
    # User styling is captured as observed but never matches a baseline of other styling.
    stale = deepcopy(data)
    stale["schema"]["css_digest"] = "0" * 64
    with pytest.raises(ReconciliationRequired, match="wrong destination"):
        compose_plan(capture(stale), state, [proposal], {})
    stale["schema"]["templates"][slot.ordinal]["front_digest"] = "0" * 64
    with pytest.raises(ReconciliationRequired, match="layout"):
        capture(stale)


def test_nominal_plans_name_their_own_backs_and_never_the_verb_note_type(tmp_path: Path) -> None:
    from latinitas_cards.destination_state import save_state
    from latinitas_cards.managed_application import emit_updates

    answer = "NominalRecognitionMascFemAnswer"
    data, snapshot, state, _ = adopted_layout("nominal-v1", answer)
    note = data["notes"][0]
    profile = {
        "generated_note_type": "Verbs",
        "target_deck": "Latin",
        "presentation": {"version": 1, "meaning_back": "disclosure"},
    }
    asked = {
        "binding": state["binding"],
        "snapshot": snapshot.payload,
        "baseline": state,
        "proposals": [{"identity": note["identity"], "fields": dict(note["fields"], **{answer: "new answer"})}],
        "effective_profile": profile,
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(asked))
    result = CliRunner().invoke(app, ["managed", "plan", str(path)])
    assert "replace all 19 in Anki by hand (docs/nominal-cards.md)" in result.stderr

    # Without nominal settings nothing names the note type of these rows.
    plan = json.loads(result.stdout)
    (operation,) = [op["id"] for op in plan["notes"][0]["operations"] if op.get("field") == answer]
    journal, backup, output = tmp_path / "state.json", tmp_path / "backup.bin", tmp_path / "updates.csv"
    save_state(journal, state)
    backup.write_bytes(b"operator-attested synthetic backup; not native proof")
    approved = approve_plan(plan, [operation], "review")
    with pytest.raises(ReconciliationRequired, match="nominal"):
        emit_updates(plan, approved, snapshot, journal, backup, "restore fixture", output, "Verbs", "Latin")
    assert not output.exists()


def request(snapshot: DestinationSnapshot, *, meaning: str = "new", lemma: str = "new lemma") -> dict[str, Any]:
    fields = snapshot.payload["notes"][0]["fields"].copy()
    fields.update(Meaning=meaning, Lemma=lemma)
    return {"identity": fields["LatinitasID"], "fields": fields, "contributions": {}}


def test_deterministic_subset_uses_destination_values_and_full_tags() -> None:
    old = generated()
    sibling = generated(sense="other")
    snapshot, state = fixture(old, sibling)
    data = snapshot.payload
    data["notes"][0]["fields"]["Lemma"] = "destination B"
    data["notes"][0]["tags"] = ["user-only"]
    snapshot = capture(data)
    proposed = request(snapshot)
    other_fields = snapshot.payload["notes"][1]["fields"].copy()
    other_fields["Meaning"] = "unapproved other note"
    other = {"identity": other_fields["LatinitasID"], "fields": other_fields}
    plan = compose_plan(snapshot, state, [proposed, other], {"theme": "muted"})
    assert plan == compose_plan(snapshot, state, [other, proposed], {"theme": "muted"})
    note = plan["notes"][0]
    assert note["classification"] == "conflict"
    operation = next(op["id"] for op in note["operations"] if op.get("field") == "Meaning")
    approval = approve_plan(plan, [operation], "explicit apply review")
    target = approval["targets"][proposed["identity"]]
    assert target["fields"]["Meaning"] == "new"
    assert target["fields"]["Lemma"] == "destination B"
    assert target["tags"] == ["user-only"]
    assert "Personal Notes" not in target["fields"]
    assert len(approval["targets"]) == 1
    columns = approval["import_columns"]
    row = approval["import_rows"][0]
    assert row[columns.index("Meaning")] == "new"
    assert row[columns.index("Lemma")] == "destination B"
    assert row[columns.index("Tags")] == "user-only"
    assert "Personal Notes" not in columns
    assert len(approval["import_rows"]) == 1
    verify_approval(plan, approval, snapshot, state)
    changed = deepcopy(plan)
    changed["effective_profile"]["theme"] = "monochrome"
    with pytest.raises(ReconciliationRequired, match="changed|identity"):
        verify_approval(changed, approval, snapshot, state)
    data["notes"][0]["tags"].append("later")
    with pytest.raises(ReconciliationRequired, match="stale"):
        verify_approval(plan, approval, capture(data), state)


def test_noop_and_convergence_have_no_writes() -> None:
    snapshot, state = fixture(generated())
    proposal = request(snapshot, meaning="old", lemma="amo")
    plan = compose_plan(snapshot, state, [proposal], {})
    assert plan["notes"][0]["classification"] == "unchanged"
    assert not plan["notes"][0]["operations"]
    assert approve_plan(plan, [], "review")["targets"] == {}
    data = snapshot.payload
    data["notes"][0]["fields"]["Meaning"] = "convergent"
    snapshot = capture(data)
    proposal = request(snapshot, meaning="convergent", lemma="amo")
    assert compose_plan(snapshot, state, [proposal], {})["notes"][0]["classification"] == "unchanged"


def test_anchored_absence_is_conflict_but_never_anchored_absence_is_create() -> None:
    snapshot, state = fixture(generated())
    proposal = request(snapshot)
    data = snapshot.payload
    data["notes"] = []
    data["expected_count"] = 0
    empty = capture(data)
    before = deepcopy(state)
    entry = compose_plan(empty, state, [proposal], {})["notes"][0]
    assert entry["classification"] == "conflict"
    assert entry["reasons"] == ["previously anchored note absent; destination reconciliation required"]
    assert entry["blocked"] == entry["reasons"]
    assert entry["operations"] == entry["card_effects"] == []
    assert state == before
    never_anchored = deepcopy(state)
    never_anchored["anchors"] = {}
    assert compose_plan(empty, never_anchored, [proposal], {})["notes"][0]["classification"] == "create"
    data["complete"] = False
    with pytest.raises(ReconciliationRequired, match="incomplete"):
        capture(data)


def test_retire_keeps_underlying_field_and_tag_conflicts_visible() -> None:
    snapshot, state = fixture(generated())
    identity = generated().latinitas_id
    state["anchors"][identity]["configured_tags"] = ["managed"]
    state["anchors"][identity]["tags"] = ["managed"]
    data = snapshot.payload
    data["notes"][0]["fields"]["Meaning"] = "user meaning"
    snapshot = capture(data)
    proposal = request(snapshot)
    proposal.update(retire=True, contributions={"configured_tags": ["managed"]})
    entry = compose_plan(snapshot, state, [proposal], {})["notes"][0]
    assert entry["classification"] == "retire"
    assert "field:Meaning" in entry["reasons"]
    assert "tag:managed" in entry["reasons"]
    assert all(not operation["supported"] for operation in entry["operations"])


def test_card_reactivation_is_inspectable_but_refused_at_approval() -> None:
    old = generated()
    snapshot, state = fixture(old)
    data = snapshot.payload
    row = data["notes"][0]["cards"]["rows"][1]
    row.update(
        suspended=True,
        retirement={
            "approval": "retire-review",
            "pre_suspended": False,
            "tool_suspended": True,
            "observed": snapshot.reference,
        },
    )
    snapshot = capture(data)
    state = adopt(snapshot, {old.latinitas_id: state["anchors"][old.latinitas_id]}, "review")
    before = deepcopy(state)
    entry = compose_plan(snapshot, state, [request(snapshot, meaning="old", lemma="amo")], {})
    note = entry["notes"][0]
    effect = note["card_effects"][1]
    assert (effect["effect"], effect["card_id"], effect["unsuspend"]) == ("reactivate", "card-love-7", True)
    operation = next(op for op in note["operations"] if op["kind"] == "reactivate")
    assert operation["id"] == f"{old.latinitas_id}/card/principal_part_recognition:perfect_1s"
    assert not operation["supported"]
    with pytest.raises(ReconciliationRequired, match="unsupported"):
        approve_plan(entry, [operation["id"]], "review")
    assert state == before
    assert snapshot.payload == data


def test_missing_baseline_and_create_retire_are_inspectable_not_applicable() -> None:
    snapshot, state = fixture(generated())
    proposal = request(snapshot)
    plan = compose_plan(snapshot, None, [proposal], {})
    assert plan["notes"][0]["classification"] == "conflict"
    assert "baseline" in " ".join(plan["notes"][0]["reasons"])
    data = snapshot.payload
    data["notes"] = []
    data["expected_count"] = 0
    empty = capture(data)
    plan = compose_plan(empty, None, [proposal], {})
    assert plan["notes"][0]["classification"] == "create"
    with pytest.raises(ReconciliationRequired, match="unsupported"):
        approve_plan(plan, [plan["notes"][0]["operations"][0]["id"]], "review")
    proposal["retire"] = True
    plan = compose_plan(snapshot, state, [proposal], {})
    assert plan["notes"][0]["classification"] == "retire"
    assert any(effect["effect"] == "retire" for effect in plan["notes"][0]["card_effects"])
    assert plan["notes"][0]["proposed_tags"]["lifecycle_tags"] == ["latinitas::retired"]
    operation = next(op for op in plan["notes"][0]["operations"] if op["kind"] == "tags")
    assert "latinitas::retired" in operation["value"]
    assert not operation["supported"]
    with pytest.raises(ReconciliationRequired, match="unsupported"):
        approve_plan(plan, [operation["id"]], "review")


@pytest.mark.parametrize("mutation", ["wrong", "duplicate", "incomplete", "stale"])
def test_cli_rejects_unsafe_snapshot(tmp_path: Path, mutation: str) -> None:
    snapshot, state = fixture(generated())
    data = snapshot.payload
    binding = state["binding"]
    if mutation == "wrong":
        data["destination"] = "elsewhere"
    elif mutation == "duplicate":
        data["notes"].append(deepcopy(data["notes"][0]))
        data["expected_count"] = 2
    else:
        data["complete" if mutation == "incomplete" else "fresh"] = False
    payload = {"binding": binding, "snapshot": data, "baseline": state, "proposals": [], "effective_profile": {}}
    source = tmp_path / "request.json"
    source.write_text(json.dumps(payload))
    result = CliRunner().invoke(app, ["managed", "plan", str(source)])
    assert result.exit_code == 1, result.output
    assert "error" in result.output.lower()


def with_backs(snapshot: DestinationSnapshot, backs: tuple[str, ...]) -> DestinationSnapshot:
    data = snapshot.payload
    for template, back in zip(data["schema"]["templates"], backs, strict=True):
        template["back_digest"] = hashlib.sha256(back.encode()).hexdigest()
    changed: DestinationSnapshot = capture(data)
    return changed


def test_plan_reports_backs_that_differ_from_the_profile_and_still_updates_content() -> None:
    original, _ = fixture(generated())
    inline, german = REFERENCE_BACK_VARIANTS["inline-1"], REFERENCE_BACK_VARIANTS["disclosure-de-1"]
    english = REFERENCE_BACK_VARIANTS["disclosure-en-1"]
    disclosure = {"presentation": {"version": 1, "meaning_back": "disclosure"}}
    ownership: dict[str, list[str]] = {
        key: [] for key in ("source_tags", "configured_tags", "keep_tags", "keep_fields")
    }
    for backs, captured, settings, wanted in (
        (inline, "inline-1", {}, None),
        (inline, "inline-1", disclosure, "disclosure-de-1"),
        (german, "disclosure-de-1", disclosure, None),
        (german, "disclosure-de-1", {**disclosure, "language_tag": "en-GB"}, "disclosure-en-1"),
        (english, "disclosure-en-1", {**disclosure, "language_tag": "en"}, None),
        (german, "disclosure-de-1", {}, "inline-1"),
        (("<b>own</b>", *german[1:]), "custom", disclosure, "disclosure-de-1"),
    ):
        snapshot = with_backs(original, backs)
        proposal = request(snapshot)
        state = adopt(snapshot, {proposal["identity"]: ownership}, "reviewed")
        plan = compose_plan(snapshot, state, [proposal], settings)
        if wanted is None:
            assert "card_backs" not in plan
        else:
            assert plan["card_backs"] == {"captured": captured, "profile": wanted}
        operations = [op["id"] for op in plan["notes"][0]["operations"] if op.get("field") == "Meaning"]
        approval = approve_plan(plan, operations, "reviewed")
        verify_approval(plan, approval, snapshot, state)
        assert approval["targets"][proposal["identity"]]["fields"]["Meaning"] == "new"


def test_replaced_backs_make_earlier_evidence_stale_and_say_what_to_do() -> None:
    before, state = fixture(generated())
    after = with_backs(before, REFERENCE_BACK_VARIANTS["disclosure-de-1"])
    proposal = request(before)
    ownership: dict[str, list[str]] = {
        key: [] for key in ("source_tags", "configured_tags", "keep_tags", "keep_fields")
    }
    adopted = adopt(after, {proposal["identity"]: ownership}, "reviewed")

    def approved(snapshot: DestinationSnapshot, journal: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        plan = compose_plan(snapshot, journal, [proposal], {})
        operations = [op["id"] for op in plan["notes"][0]["operations"] if op.get("field") == "Meaning"]
        return plan, approve_plan(plan, operations, "reviewed")

    # Either side can be the older one, so the error names both and gives a step for each case.
    for snapshot, has, other, journal, expected in (
        (after, "disclosure-de-1", before, state, "inline-1"),
        (before, "inline-1", after, adopted, "disclosure-de-1"),
    ):
        differ = f"card backs differ: {has} in the snapshot, {expected} in the"
        steps = (
            "If the snapshot is older, capture again. If the {0} is older, use {1} with .*new journal. "
            "Only to finish a pending plan"
        )
        plan, approval = approved(other, journal)
        with pytest.raises(
            ReconciliationRequired, match=f"stale snapshot.*{differ} plan. {steps.format('plan', 'a journal')}"
        ):
            verify_approval(plan, approval, snapshot, journal)
        with pytest.raises(
            ReconciliationRequired, match=f"wrong dest.*{differ} journal. {steps.format('journal', 'a journal')}"
        ):
            compose_plan(snapshot, journal, [proposal], {})
        with pytest.raises(
            ReconciliationRequired,
            match=f"wrong dest.*{differ} binding. {steps.format('binding', 'the binding of a journal')}",
        ):
            read_snapshot(snapshot.payload, BoundDestination(**journal["binding"]))
    styled = before.payload
    styled["schema"]["css_digest"] = "0" * 64
    with pytest.raises(ReconciliationRequired, match="card backs or CSS differ between the snapshot and the journal"):
        compose_plan(DestinationSnapshot(json.dumps(styled)), state, [proposal], {})
    plan, approval = approved(before, state)
    # A malformed plan is refused like any other mismatch.
    malformed: tuple[object, ...] = (None, {}, plan["binding"] | {"schema": {}}, plan["binding"] | {"schema": None})
    for binding in malformed:
        broken = {key: value for key, value in plan.items() if key != "plan_id"} | {"binding": binding}
        broken["plan_id"] = _digest(broken)
        with pytest.raises(ReconciliationRequired, match="replan and renew approval$"):
            verify_approval(broken, approval, after, state)
    # Another collection is not explained as a changed back.
    elsewhere = after.payload | {"destination": "other"}
    with pytest.raises(
        ReconciliationRequired, match="wrong destination.*Use the journal and selection of this collection"
    ):
        compose_plan(DestinationSnapshot(json.dumps(elsewhere)), state, [proposal], {})


def test_cli_review_and_explicit_approval(tmp_path: Path) -> None:
    snapshot, state = fixture(generated())
    payload = {
        "binding": state["binding"],
        "snapshot": snapshot.payload,
        "baseline": state,
        "proposals": [request(snapshot, lemma="amo")],
        "effective_profile": {"presentation_version": 1},
    }
    source = tmp_path / "request.json"
    runner = CliRunner()
    wanted = {"presentation": {"version": 1, "meaning_back": "disclosure"}}
    source.write_text(json.dumps(payload | {"effective_profile": wanted}))
    result = runner.invoke(app, ["managed", "plan", str(source)])
    assert result.exit_code == 0 and "card_backs" in json.loads(result.stdout)
    assert "Card backs: inline-1; the profile asks for disclosure-de-1" in result.stderr
    assert "finish this plan first" in result.stderr
    custom = with_backs(snapshot, ("<b>own</b>",) * 10).payload
    changed = payload | {
        "snapshot": custom,
        "binding": {**payload["binding"], "schema": custom["schema"]},
        "baseline": None,
        "effective_profile": [],
    }
    source.write_text(json.dumps(changed))
    result = runner.invoke(app, ["managed", "plan", str(source)])
    assert result.exit_code == 0, result.output
    assert "Card backs: custom, which cannot be compared; the profile asks for inline-1" in result.stderr
    source.write_text(json.dumps(payload))
    result = runner.invoke(app, ["managed", "plan", str(source)])
    assert result.exit_code == 0, result.output
    plan = json.loads(result.output)
    assert plan["notes"][0]["classification"] == "update"
    operation = plan["notes"][0]["operations"][0]["id"]
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(result.output)
    result = runner.invoke(app, ["managed", "approve", str(plan_path), "--operation", operation])
    assert result.exit_code != 0
    result = runner.invoke(
        app, ["managed", "approve", str(plan_path), "--operation", operation, "--review", "explicit apply review"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["selected_operations"] == [operation]


def test_reconcile_resolves_a_conflict_with_markup_that_the_editor_rewrote(tmp_path: Path) -> None:
    snapshot, state = fixture(generated())
    data = snapshot.payload
    identity = data["notes"][0]["identity"]
    data["notes"][0]["fields"]["Meaning"] = "rewritten in Anki"
    observed = capture(data)
    paths = {name: tmp_path / f"{name}.json" for name in ("request", "reconciliation", "baseline")}
    paths["baseline"].write_text(json.dumps(state))
    runner = CliRunner()

    def plan() -> Any:
        request_ = {
            "binding": state["binding"],
            "snapshot": observed.payload,
            "baseline": json.loads(paths["baseline"].read_text()),
            "proposals": [request(snapshot)],
            "effective_profile": {},
        }
        paths["request"].write_text(json.dumps(request_))
        result = runner.invoke(app, ["managed", "plan", str(paths["request"])])
        assert result.exit_code == 0, result.output
        return result

    first = plan()
    assert "Unresolved conflict" in first.stderr and ": Meaning\n" in first.stderr
    assert ": Lemma\n" not in first.stderr and "Run managed reconcile with this capture" in first.stderr
    assert "managed reconcile" not in first.stdout
    anchor = state["anchors"][identity]
    names = ("source_tags", "configured_tags", "keep_tags", "keep_fields")
    ownership = {identity: {name: anchor.get(name, []) for name in names}}
    reconciliation = {
        "binding": state["binding"],
        "snapshot": observed.payload,
        "ownership": ownership,
        "review": "reviewed each tag",
    }
    paths["reconciliation"].write_text(json.dumps(reconciliation))
    arguments = ["managed", "reconcile", str(paths["reconciliation"]), "--state", str(paths["baseline"])]
    assert runner.invoke(app, arguments).exit_code == 0
    second = plan()
    (meaning,) = (op for op in json.loads(second.stdout)["notes"][0]["operations"] if op.get("field") == "Meaning")
    assert meaning["supported"] and "Unresolved conflict" not in second.stderr


def test_plan_names_a_note_whose_source_fields_the_editor_rewrote(tmp_path: Path) -> None:
    snapshot, state = fixture(generated(source_id='a"b'))
    stored = snapshot.payload["notes"][0]["fields"]
    assert stored["Source ID"] == 'a"b'
    path = tmp_path / "request.json"

    def plan(**fields: str) -> tuple[Any, str]:
        proposal = request(snapshot)
        proposal["fields"].update(fields)
        payload = {
            "binding": state["binding"],
            "snapshot": snapshot.payload,
            "baseline": state,
            "proposals": [proposal],
            "effective_profile": {},
        }
        path.write_text(json.dumps(payload))
        result = CliRunner().invoke(app, ["managed", "plan", str(path)])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)["notes"][0], result.stderr

    # The export always writes the quote in this way.
    note, told = plan(**{"Source ID": "a&quot;b"})
    assert note["blocked"] == ["proposal identity/object requires confirmation"]
    assert "rewrote quotes in the source fields: amo. Copy Source Scope and Source ID from the snapshot" in told
    note, told = plan(**{name: stored[name] for name in ("Source Scope", "Source ID")})
    assert not note["blocked"] and "source fields" not in told
    # Another source is not a matter of quotes.
    note, told = plan(**{"Source ID": "c"})
    assert note["blocked"] and "source fields" not in told
    data = snapshot.payload
    data["notes"][0]["fields"]["Source ID"] = "c"
    snapshot = capture(data)
    note, told = plan()
    assert note["blocked"] and "source fields" not in told


def test_cli_unicode_review_is_escaped_without_changing_canonical_data(tmp_path: Path) -> None:
    field_controls = "\u2028\u2029\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
    controls = "".join(chr(code) for code in range(0x80, 0xA0)) + field_controls
    proposed = "proposed ā Ω " + field_controls + " end A"
    destination = "destination é " + field_controls[::-1] + " end B"
    profile = {"theme": "profile 漢 " + controls + " end C"}
    review = "review ü " + controls[::-1] + " end D"
    snapshot, state = fixture(generated())
    data = snapshot.payload
    data["notes"][0]["fields"]["Lemma"] = destination
    snapshot = capture(data)
    proposal = request(snapshot, meaning=proposed, lemma=destination)
    expected_plan = compose_plan(snapshot, state, [proposal], profile)
    canonical = json.dumps(expected_plan, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert _encoded(expected_plan) == canonical
    assert _digest(expected_plan) == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    source = tmp_path / "request.json"
    source.write_text(
        json.dumps(
            {
                "binding": state["binding"],
                "snapshot": snapshot.payload,
                "baseline": state,
                "proposals": [proposal],
                "effective_profile": profile,
            }
        )
    )
    runner = CliRunner()
    result = runner.invoke(app, ["managed", "plan", str(source)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == expected_plan
    assert all(char.encode("utf-8") not in result.stdout_bytes for char in controls)
    assert result.stdout_bytes == (json.dumps(expected_plan) + "\n").encode("ascii")
    source.write_text(result.stdout)
    operation = next(op["id"] for op in expected_plan["notes"][0]["operations"] if op.get("field") == "Meaning")
    result = runner.invoke(app, ["managed", "approve", str(source), "--operation", operation, "--review", review])
    assert result.exit_code == 0, result.output
    approval = json.loads(result.stdout)
    expected_approval = approve_plan(expected_plan, [operation], review)
    assert approval == expected_approval
    assert approval["review"] == review
    assert approval["targets"][proposal["identity"]]["fields"]["Meaning"] == proposed
    assert approval["targets"][proposal["identity"]]["fields"]["Lemma"] == destination
    assert all(char.encode("utf-8") not in result.stdout_bytes for char in controls)
    assert result.stdout_bytes == (json.dumps(expected_approval) + "\n").encode("ascii")
    verify_approval(expected_plan, approval, snapshot, state)


def test_verification_recomputes_capabilities_not_only_an_editable_hash() -> None:
    snapshot, state = fixture(generated())
    proposal = request(snapshot, lemma="amo")
    plan = compose_plan(snapshot, state, [proposal], {})
    plan["notes"][0]["operations"][0]["value"] = "unreviewed replacement"
    del plan["plan_id"]
    plan["plan_id"] = _digest(plan)
    operation = plan["notes"][0]["operations"][0]["id"]
    approval = approve_plan(plan, [operation], "review")
    with pytest.raises(ReconciliationRequired, match="recomputed|derived"):
        verify_approval(plan, approval, snapshot, state)


def test_resolution_and_presentation_require_new_approval() -> None:
    snapshot, state = fixture(generated())
    data = snapshot.payload
    data["notes"][0]["fields"]["Meaning"] = "destination edit"
    snapshot = capture(data)
    proposal = request(snapshot, lemma="amo")
    proposal["decisions"] = {"field:Meaning": {"action": "accept_proposal", "approval": "claim review"}}
    plan = compose_plan(snapshot, state, [proposal], {"theme": "muted"})
    assert plan["notes"][0]["classification"] == "update"
    operation = plan["notes"][0]["operations"][0]["id"]
    approval = approve_plan(plan, [operation], "apply review")
    proposal["decisions"]["field:Meaning"].update(action="replacement", value="replacement")
    changed = compose_plan(snapshot, state, [proposal], {"theme": "muted"})
    with pytest.raises(ReconciliationRequired, match="changed"):
        verify_approval(changed, approval, snapshot, state)
    changed = compose_plan(snapshot, state, [proposal], {"theme": "monochrome"})
    assert changed["plan_id"] != plan["plan_id"]
    # The mode alone needs a new approval, also if no proposed field differs.
    neutral, hide = (
        compose_plan(snapshot, state, [proposal], {"presentation": {"version": 1, "withheld_analysis": mode}})
        for mode in ("neutral", "hide")
    )
    neutral_approval = approve_plan(neutral, [neutral["notes"][0]["operations"][0]["id"]], "apply review")
    verify_approval(neutral, neutral_approval, snapshot, state)
    with pytest.raises(ReconciliationRequired, match="changed"):
        verify_approval(hide, neutral_approval, snapshot, state)
    from latinitas_cards.cards import render_cards
    from latinitas_cards.principal_parts import ParsedPrincipalParts, PrincipalPartValue
    from latinitas_cards.profile import MorphologySettings, TerminologySettings

    cards = render_cards(
        ParsedPrincipalParts("amo", "amo", (PrincipalPartValue("perfect_1s", "amavi", "amavi"),)),
        selected_recipes=("principal_part_recognition",),
        morphology=MorphologySettings(terminology=TerminologySettings(language="user")),
    )
    card = next(c for c in cards if c.eligible)
    proposal["fields"][card.slot.answer_field] = card.answer
    changed = compose_plan(snapshot, state, [proposal], {"terminology": {"version": 1, "language": "user"}})
    with pytest.raises(ReconciliationRequired, match="changed"):
        verify_approval(changed, approval, snapshot, state)
    operation = next(op for op in changed["notes"][0]["operations"] if op.get("field") == card.slot.answer_field)
    assert operation["supported"] is True
    renewed = approve_plan(changed, [operation["id"]], "presentation review, not linguistic review")
    assert renewed["targets"][proposal["identity"]]["fields"][card.slot.answer_field] == card.answer
    verify_approval(changed, renewed, snapshot, state)


def test_personal_and_kept_fields_never_become_approved_writes() -> None:
    snapshot, state = fixture(generated())
    proposal = request(snapshot)
    proposal["fields"]["Personal Notes"] = "unowned"
    with pytest.raises(ReconciliationRequired, match="user-owned"):
        compose_plan(snapshot, state, [proposal], {})
    del proposal["fields"]["Personal Notes"]
    state["anchors"][proposal["identity"]]["keep_fields"] = ["Meaning"]
    plan = compose_plan(snapshot, state, [proposal], {})
    assert not any(op.get("field") == "Meaning" for op in plan["notes"][0]["operations"])


def test_card_loss_subset_retains_actual_card_payload_and_blocks_slot_writes() -> None:
    snapshot, state = fixture(generated())
    proposal = request(snapshot, lemma="amo")
    from latinitas_cards.cards import TEMPLATE_REGISTRY

    slot = next(slot for slot in TEMPLATE_REGISTRY if slot.role == "perfect_1s" and slot.recipe.endswith("recognition"))
    for field in (slot.enabled_field, slot.prompt_field, slot.answer_field):
        proposal["fields"][field] = ""
    plan = compose_plan(snapshot, state, [proposal], {})
    note = plan["notes"][0]
    assert any(effect["effect"] == "retire" for effect in note["card_effects"])
    content = next(op["id"] for op in note["operations"] if op.get("field") == "Meaning")
    approval = approve_plan(plan, [content], "content-only review")
    assert approval["targets"][proposal["identity"]]["fields"][slot.enabled_field] == "1"
    verify_approval(plan, approval, snapshot, state)
    structural = next(op["id"] for op in note["operations"] if op["kind"] == "retire")
    with pytest.raises(ReconciliationRequired, match="unsupported"):
        approve_plan(plan, [structural], "review")
    proposal["fields"][slot.enabled_field] = "1"
    proposal["fields"][slot.prompt_field] = snapshot.payload["notes"][0]["fields"][slot.prompt_field]
    proposal["fields"][slot.answer_field] = "changed answer presentation"
    plan = compose_plan(snapshot, state, [proposal], {})
    answer = next(op for op in plan["notes"][0]["operations"] if op.get("field") == slot.answer_field)
    assert answer["supported"] is True
    proposal["fields"][slot.enabled_field] = " 1"
    plan = compose_plan(snapshot, state, [proposal], {})
    answer = next(op for op in plan["notes"][0]["operations"] if op.get("field") == slot.answer_field)
    assert answer["supported"] is False


def test_tag_diff_exposes_baseline_removals_and_preserved_destination_tags() -> None:
    snapshot, state = fixture(generated())
    identity = snapshot.payload["notes"][0]["identity"]
    state["anchors"][identity].update(tags=["source-old"], source_tags=["source-old"])
    data = snapshot.payload
    data["notes"][0]["tags"] = ["source-old", "user-only"]
    snapshot = capture(data)
    proposal = request(snapshot, meaning="old", lemma="amo")
    proposal["contributions"] = {"source_tags": ["source-new"]}
    plan = compose_plan(snapshot, state, [proposal], {})
    note = plan["notes"][0]
    assert note["baseline_tags"] == ["source-old"]
    assert note["tag_diff"] == {
        "additions": ["source-new"],
        "removals": ["source-old"],
        "removal_candidates": ["source-old"],
    }
    assert note["resolved_tags"] == ["source-new", "user-only"]
    approval = approve_plan(plan, [note["operations"][0]["id"]], "review")
    assert approval["targets"][identity]["tags"] == ["source-new", "user-only"]


@pytest.mark.parametrize("tag", ["user tag", "user\ttag", "user\x1btag", "user\x7ftag"])
def test_unrepresentable_csv_tag_fails_closed(tag: str) -> None:
    snapshot, state = fixture(generated())
    data = snapshot.payload
    data["notes"][0]["tags"] = [tag]
    snapshot = capture(data)
    with pytest.raises(ReconciliationRequired, match="tag.*whitespace|tag.*control"):
        compose_plan(snapshot, state, [request(snapshot, lemma="amo")], {})


def test_corpus_passage_correction_plans_approves_and_applies(tmp_path: Path) -> None:
    from latinitas_cards.destination_state import begin_observation, load_state, reconcile, save_state, schema_contract
    from latinitas_cards.managed_application import emit_updates, observe_updates
    from latinitas_cards.managed_layouts import layout_version

    (tmp_path / "corpus").mkdir()
    facts = Fixture(tmp_path / "corpus", LINES)
    facts.decide("accepted", facts.add(0, "translation", text("en", "Marcus sees his friend."), (0, 20)))
    candidate, fields = next(item for item in rendered(facts, profile()) if not item[0].reasons)
    assert candidate.recipe == "corpus_sentence_translation" and candidate.object_key is not None
    identity, layout = fields["LatinitasID"], layout_version("corpus-v1")
    slot = next(s for s in layout.slots if s.recipe == candidate.recipe)
    data = fixture(generated())[0].payload
    data["schema"] = schema_contract("model", "corpus-v1")
    data["managed_set"] = {
        "scope": "corpus-passage-v1",
        "members": [[identity, "corpus-passage-v1", candidate.passage_id, candidate.object_key]],
    }
    note = data["notes"][0]
    note.update(identity=identity, source=["corpus-passage-v1", candidate.passage_id, candidate.object_key])
    note["fields"] = fields
    row = {"semantic_key": slot.semantic_key, "ordinal": slot.ordinal, "template_name": slot.template_name}
    note["cards"]["rows"] = [{"id": "card", **row, "suspended": False, "due": 9}]
    snapshot = capture(data)
    ownership: dict[str, list[str]] = {"source_tags": [], "configured_tags": [], "keep_tags": [], "keep_fields": []}
    state = adopt(snapshot, {identity: ownership}, "explicit adoption")
    corrected = "Marcus amicum videt. Amicus rīdet."
    changes = {
        "Passage": corrected,
        "Citation": "p000001 (facts, corrected)",
        "Language": "en-GB",
        "Profile": "reader-b",
        "Generator": "corpus-v2",
    }
    proposal = {"identity": identity, "fields": {**fields, **changes}}
    plan = compose_plan(snapshot, state, [proposal], {"generated_note_type": "Corpus", "target_deck": "Latin"})
    operations = {op["field"]: op for op in plan["notes"][0]["operations"]}
    assert {name: op["supported"] for name, op in operations.items()} == {
        "Passage": True,
        "Citation": True,
        "Language": False,
        "Profile": False,
        "Generator": False,
    }
    with pytest.raises(ReconciliationRequired, match="unsupported"):
        approve_plan(plan, [operations["Language"]["id"]], "review")
    approved = approve_plan(plan, [operations["Passage"]["id"]], "separate write review")
    assert approved["import_columns"] == [*layout.fields[:-1], "Tags"]
    assert approved["import_rows"] == [[*{**fields, "Passage": corrected}.values(), ""]]
    journal = tmp_path / "state.json"
    save_state(journal, state)
    backup = tmp_path / "backup.bin"
    backup.write_bytes(b"operator-attested synthetic backup; not native proof")
    output = tmp_path / "updates.csv"
    emit_updates(plan, approved, snapshot, journal, backup, "restore fixture", output, "Corpus", "Latin")
    assert "Personal Notes" not in output.read_text()
    after = deepcopy(data)
    after.update(snapshot_id="after", artifact_sha256="b" * 64)
    after["notes"][0]["fields"]["Passage"] = corrected
    observed = capture(after)
    result = observe_updates(journal, plan["plan_id"], observed, "manual synthetic import", interval_confirmed=True)
    assert result["observed"] == [operations["Passage"]["id"]]
    assert load_state(journal)["anchors"][identity]["fields"]["Passage"] == corrected
    assert reconcile(observed, load_state(journal)) == ()
    # Application accepts only the bound layout's content fields, independently of planning.
    for name, allowed in (("Latin", True), ("Citation", True), ("Language", False), ("Profile", False)):
        target = {"fields": {**fields, name: "changed"}, "tags": [], **ownership}
        if allowed:
            begin_observation(state, snapshot, f"plan-{name}", {identity: target}, "approval")
        else:
            with pytest.raises(ReconciliationRequired, match="unsupported identity/schema/slot"):
                begin_observation(state, snapshot, f"plan-{name}", {identity: target}, "approval")
