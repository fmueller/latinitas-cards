"""Deterministic offline review and operation-bound approval, never application.

Full-width import targets start from destination values, not regenerated ones.
Retained-slot payload writes require unchanged eligibility and complete observed
card bindings. A disabled slot can gain its card only through its own approved
operation; every other structural change remains unsupported.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from .card_additions import addition_operation, known_rejections, note_refusal, review_marker, slot_refusal
from .card_lifecycle import plan_card_lifecycle
from .destination_reconciliation import ORIGINS, reconcile_note
from .destination_state import (
    RECONCILE_FIRST,
    RETIRED_TAG,
    DestinationSnapshot,
    ReconciliationRequired,
    _binding,
    _digest,
    _encoded,
    _fields,
    _object,
    _state,
    _strings,
    _text,
    approved_slots,
    open_plan_advice,
    presentation_difference,
    require_content_only_card_set,
    slot_fields,
)
from .managed_layouts import captured_backs, layout_fields, layout_version
from .profile import DEFAULT_LANGUAGE_TAG, tag_character_violation
from .reference_templates import reference_back_variant


def _back_difference(schema: Mapping[str, Any], profile: Mapping[str, Any]) -> dict[str, str] | None:
    """Report backs that do not show the meaning as the profile asks; this never refuses a plan."""
    captured = captured_backs(schema)
    presentation = profile.get("presentation")
    meaning_back = presentation.get("meaning_back") if isinstance(presentation, Mapping) else None
    language = profile.get("language_tag")
    wanted = reference_back_variant(
        "disclosure" if meaning_back == "disclosure" else "inline",
        language if isinstance(language, str) else DEFAULT_LANGUAGE_TAG,
    )
    if captured is None or captured == wanted:
        return None
    return {"captured": captured, "profile": wanted}


def compose_plan(
    snapshot: DestinationSnapshot,
    state: object,
    proposals: Sequence[Mapping[str, Any]],
    effective_profile: Mapping[str, Any],
    *,
    offer_additions: bool = True,
) -> dict[str, Any]:
    """Compose an explicitly selected proposal set; omission is never retirement.

    Proposal records carry complete managed fields, tag contributions, optional
    reconciliation decisions, status, and explicit object-retirement intent.
    Review evidence on a decision is not apply approval. Personal fields are
    rejected rather than exposed as choices. The effective profile includes its
    presentation settings and is independently bound into the plan identity.

    A plan has version 2 if a note could gain a card, and version 1 otherwise.
    Without ``offer_additions`` the result is what version 1 always said about
    such a note, so that saved plans can still be recomputed.
    """
    data = snapshot.payload
    layout = layout_version(data["schema"]["version"])
    baseline = _state(state) if state is not None else None
    if baseline is not None and baseline["binding"] != _binding(data):
        raise ReconciliationRequired(
            "wrong destination"
            + (
                presentation_difference(baseline["binding"], "journal", _binding(data))
                or ": the journal belongs to another collection, profile, note type or set of notes. "
                "Use the journal and selection of this collection. If you added notes to Anki since, "
                "adopt this capture into a new journal and pass that one as --state from then on"
            )
        )
    if baseline is not None and baseline["deck_options"] != data["deck_options"]:
        raise ReconciliationRequired(
            "the decks or their options are not as the journal last recorded them. Every review changes them, "
            "also one of another note type. " + (open_plan_advice(baseline) or RECONCILE_FIRST)
        )
    notes = {note["identity"]: note for note in data["notes"]}
    members = {member[0]: member for member in data["managed_set"]["members"]}
    tag_sets = [note["tags"] for note in notes.values()]
    if baseline is not None:
        tag_sets.extend(
            anchor.get(key, [])
            for anchor in baseline["anchors"].values()
            for key in ("tags", *ORIGINS, "keep_tags", "suppressed_tags")
        )
    if any(tag_character_violation(tag) for tags in tag_sets for tag in tags):
        raise ReconciliationRequired("CSV tags cannot contain whitespace or control characters")
    selected: set[str] = set()
    entries: list[dict[str, Any]] = []
    can_gain_cards = False
    for proposal in proposals:
        identity = _text(proposal.get("identity"))
        if identity in selected or identity not in members:
            raise ReconciliationRequired("duplicate or unbound proposal identity")
        selected.add(identity)
        fields = _fields(proposal.get("fields"), identity)
        if layout_fields(fields) != layout or len(members[identity]) != 4:
            raise ReconciliationRequired("coherent-object membership and bound layout required")
        card_keys = {slot.semantic_key for slot in layout.slots if fields[slot.enabled_field].strip()}
        contributions = _object(proposal.get("contributions", {}))
        if set(contributions) - set(ORIGINS):
            raise ReconciliationRequired("unknown tag origin")
        contributions = {key: _strings(contributions.get(key, [])) for key in ORIGINS}
        if any(tag_character_violation(tag) for tags in contributions.values() for tag in tags):
            raise ReconciliationRequired("CSV tags cannot contain whitespace or control characters")
        decisions = _object(proposal.get("decisions", {}))
        retire = proposal.get("retire", False)
        if type(retire) is not bool:
            raise ReconciliationRequired("retirement intent must be explicit boolean")
        destination = notes.get(identity)
        entry: dict[str, Any] = {
            "identity": identity,
            "classification": "unchanged",
            "reasons": [],
            "proposed_fields": fields,
            "proposed_tags": contributions,
            "decisions": decisions,
            "destination_fields": destination["fields"] if destination else None,
            "destination_tags": destination["tags"] if destination else [],
            "baseline_tags": baseline["anchors"].get(identity, {}).get("tags") if baseline else None,
            "card_effects": [],
            "operations": [],
            "blocked": [],
        }
        entries.append(entry)
        if destination is None:
            if baseline is not None and identity in baseline["anchors"]:
                reason = "previously anchored note absent; destination reconciliation required"
                entry.update(classification="conflict", reasons=[reason], blocked=[reason])
                continue
            entry.update(classification="create", reasons=["absent in complete bound destination"])
            entry["operations"] = [
                {
                    "id": f"{identity}/create",
                    "kind": "create",
                    "supported": False,
                    "reason": "structural creation unsupported by selected transport",
                }
            ]
            entry["card_effects"] = [{"semantic_key": key, "effect": "add"} for key in sorted(card_keys)]
            continue
        if baseline is None or identity not in baseline["anchors"]:
            entry.update(classification="conflict", reasons=["missing applied baseline; explicit adoption required"])
            entry["blocked"] = entry["reasons"][:]
            continue
        try:
            # Tokens here express proposals for inspection only. They are never
            # forwarded as permission or as retirement receipts to an applier.
            lifecycle = plan_card_lifecycle(
                snapshot,
                baseline,
                identity,
                fields,
                proposal_status=proposal.get("status", "approved"),
                approvals={
                    slot.semantic_key: "inspection-only"
                    for slot in layout.slots
                    if slot.semantic_key in card_keys
                    or any(
                        row.get("semantic_key") == slot.semantic_key
                        for row in (destination.get("cards") or {}).get("rows", [])
                    )
                },
                retire_object="inspection-only" if retire else None,
            )
            entry["card_effects"] = lifecycle["effects"]
            for effect in entry["card_effects"]:
                effect.pop("approval", None)
            entry["blocked"] = lifecycle["blocked"]
            contributions["lifecycle_tags"] = sorted(
                set(contributions["lifecycle_tags"]) | set(lifecycle["lifecycle_tags"])
            )
            reconciliation = reconcile_note(snapshot, baseline, identity, fields, contributions, decisions)
        except ReconciliationRequired as exc:
            entry.update(classification="conflict", reasons=[str(exc)], blocked=[str(exc)])
            continue
        entry["resolved_fields"] = reconciliation["fields"]
        entry["resolved_tags"] = reconciliation["tags"]
        entry["tag_diff"] = {
            "additions": sorted(set(reconciliation["tags"]) - set(destination["tags"])),
            "removals": sorted(set(destination["tags"]) - set(reconciliation["tags"])),
            "removal_candidates": reconciliation["removals"],
        }
        entry["ownership"] = reconciliation["ownership"]
        entry["decisions"] = reconciliation["decisions"]
        conflicts = reconciliation["conflicts"]
        retention_unsafe = any("retention" in reason or "uncertain" in reason for reason in entry["blocked"])
        # Slot -> why it is not offered, or None for a card that can be approved.
        additions: dict[str, str | None] = {}
        if offer_additions and (enabled := {e["semantic_key"] for e in entry["card_effects"] if e["effect"] == "add"}):
            # An unresolved retirement is only visible in what the proposal contributes.
            tags = {*reconciliation["tags"], *(tag for origin in contributions.values() for tag in origin)}
            refusal = note_refusal(destination, entry["card_effects"], entry["blocked"], tags)
            rejections = known_rejections(baseline, identity, destination["fields"])
            additions = {
                slot.semantic_key: refusal
                or slot_refusal(slot, destination["fields"], fields, reconciliation["fields"], conflicts, rejections)
                for slot in layout.slots
                if slot.semantic_key in enabled
            }
            can_gain_cards = True
        else:
            refusal = None if all(effect["effect"] == "retain" for effect in entry["card_effects"]) else "structural"
        offered = {
            name for slot in layout.slots if additions.get(slot.semantic_key, "") is None for name in slot_fields(slot)
        }
        for name in layout.managed_fields:
            if name in offered:
                continue
            d, p, value = destination["fields"][name], fields[name], reconciliation["fields"][name]
            conflict = f"field:{name}" in conflicts
            if d == value and not conflict and f"field:{name}" not in reconciliation["decisions"]:
                continue
            supported = name in layout.content_fields and not conflict and not retention_unsafe and not retire
            if name in layout.payload_fields:
                slot = next(slot for slot in layout.slots if name in (slot.prompt_field, slot.answer_field))
                supported = (
                    not conflict
                    and not retire
                    and not entry["blocked"]
                    and refusal is None
                    and bool(destination["fields"][slot.enabled_field].strip())
                    and fields[slot.enabled_field] == destination["fields"][slot.enabled_field]
                    and bool(value.strip())
                )
            entry["operations"].append(
                {
                    "id": f"{identity}/field/{name}",
                    "kind": "field",
                    "field": name,
                    "baseline": baseline["anchors"][identity]["fields"][name],
                    "destination": d,
                    "proposal": p,
                    "value": value,
                    "supported": supported,
                    "reason": "unresolved conflict"
                    if conflict
                    else "record reviewed field decision without changing destination"
                    if supported and d == value
                    else "compatible content"
                    if supported
                    else "unsupported identity/schema/slot or unsafe retention effect",
                }
            )
        anchor = baseline["anchors"][identity]
        ownership_changed = any(
            reconciliation["ownership"].get(key, []) != anchor.get(key, [])
            for key in ("source_tags", "configured_tags", "lifecycle_tags", "keep_tags", "suppressed_tags")
        )
        if (
            reconciliation["tag_write"]
            or ownership_changed
            or any(key.startswith("tag:") for key in (*conflicts, *reconciliation["decisions"]))
        ):
            lifecycle_tag = (RETIRED_TAG in destination["tags"]) != (RETIRED_TAG in reconciliation["tags"])
            supported = not conflicts and not lifecycle_tag and not retention_unsafe and not retire
            entry["operations"].append(
                {
                    "id": f"{identity}/tags",
                    "kind": "tags",
                    "destination": destination["tags"],
                    "value": reconciliation["tags"],
                    "baseline_ownership": {key: anchor.get(key, []) for key in reconciliation["ownership"]},
                    "ownership": reconciliation["ownership"],
                    "supported": supported,
                    "reason": "unresolved or unsupported tag effect"
                    if not supported
                    else "reconciled full tag set"
                    if reconciliation["tag_write"]
                    else "record reviewed tag decision or ownership without changing destination",
                }
            )
        for effect in entry["card_effects"]:
            if effect["semantic_key"] in additions:
                slot = next(slot for slot in layout.slots if slot.semantic_key == effect["semantic_key"])
                entry["operations"].append(
                    addition_operation(
                        identity,
                        slot,
                        additions[slot.semantic_key],
                        baseline["anchors"][identity]["fields"],
                        destination["fields"],
                        reconciliation["fields"],
                    )
                    | review_marker(destination["fields"], slot, entry["operations"])
                )
            elif effect["effect"] != "retain":
                entry["operations"].append(
                    {
                        "id": f"{identity}/card/{effect['semantic_key']}",
                        "kind": effect["effect"],
                        "supported": False,
                        "reason": "structural/lifecycle application unsupported",
                    }
                )
        entry["classification"] = (
            "retire"
            if retire
            else "conflict"
            if conflicts or entry["blocked"]
            else ("update" if entry["operations"] else "unchanged")
        )
        entry["reasons"] = sorted(set(conflicts + entry["blocked"])) or [
            "reconciled differences" if entry["operations"] else "destination already equals resolved proposal"
        ]
    plan: dict[str, Any] = {
        "format": "latinitas-managed-plan",
        "version": 2 if can_gain_cards else 1,
        "binding": _binding(data),
        "snapshot": snapshot.reference,
        "baseline_version": baseline["version"] if baseline else None,
        "baseline_digest": _digest(baseline),
        "effective_profile": dict(effective_profile),
        "requests": sorted(proposals, key=lambda proposal: proposal["identity"]),
        "transport": {
            "name": "csv",
            "content_only": not can_gain_cards,
            **({"card_additions": True} if can_gain_cards else {}),
            "structural": False,
            "lifecycle": False,
            "application_implemented": True,
            "application_mode": "offline CSV emission; manual native import; observed-result reconciliation",
            "automated_collection_apply": False,
            "native_preservation_proven": False,
            "slot_payload_changes": True,
        },
        "notes": sorted(entries, key=lambda entry: entry["identity"]),
    }
    if (difference := _back_difference(data["schema"], plan["effective_profile"])) is not None:
        plan["card_backs"] = difference
    plan["plan_id"] = _digest(plan)
    return _object(json.loads(_encoded(plan)))


def _checked_plan(value: object) -> dict[str, Any]:
    plan = _object(json.loads(_encoded(value)))
    identity = plan.pop("plan_id", None)
    if plan.get("format") != "latinitas-managed-plan" or plan.get("version") not in (1, 2) or identity != _digest(plan):
        raise ReconciliationRequired("changed or invalid plan identity; renew approval")
    plan["plan_id"] = identity
    return plan


def approve_plan(plan: object, selected_operations: Sequence[str], review: str) -> dict[str, Any]:
    """Bind explicit selected operations and exact full-column write footprint.

    This receipt is not a signature or authorization by another principal. No
    generation/profile/claim confirmation is consulted. No writes are performed.
    """
    data = _checked_plan(plan)
    layout = layout_version(data["binding"]["schema"]["version"])
    _text(review)
    selected = _strings(list(selected_operations))
    remaining = set(selected)
    targets: dict[str, Any] = {}
    for note in data["notes"]:
        chosen = [operation for operation in note["operations"] if operation["id"] in remaining]
        if not chosen:
            continue
        target = {"fields": dict(note["destination_fields"] or {}), "tags": note["destination_tags"][:]}
        for operation in chosen:
            remaining.remove(operation["id"])
            if not operation["supported"]:
                why = f": {operation['reason']}" if operation["kind"] == "add" else ""
                raise ReconciliationRequired(f"unsupported or unresolved selected operation{why}")
            if operation["kind"] == "field":
                name = operation["field"]
                if name not in layout.content_fields | layout.payload_fields:
                    raise ReconciliationRequired("unsupported or personal field")
                target["fields"][name] = operation["value"]
            elif operation["kind"] == "tags":
                target["tags"] = operation["value"][:]
            elif operation["kind"] == "add":
                slot = next((slot for slot in layout.slots if slot.semantic_key == operation["semantic_key"]), None)
                if slot is None or set(operation["values"]) != set(slot_fields(slot)):
                    raise ReconciliationRequired("unknown or repurposed card slot")
                target["fields"].update(operation["values"])
                target.setdefault("additions", []).append(
                    {name: operation[name] for name in ("semantic_key", "template_name", "ordinal")}
                )
            else:
                raise ReconciliationRequired("unsupported operation kind")
        _fields(target["fields"], note["identity"])
        targets[note["identity"]] = target
    if remaining:
        raise ReconciliationRequired("unknown selected operation")
    return {
        "format": "latinitas-managed-approval",
        "version": 1,
        "plan_id": data["plan_id"],
        "selected_operations": selected,
        "review": review,
        "targets": targets,
        "write_footprint_digest": _digest(targets),
        "import_columns": list(layout.columns),
        "import_rows": [
            [" ".join(target["tags"]) if name == "Tags" else target["fields"][name] for name in layout.columns]
            for _, target in sorted(targets.items())
        ],
    }


def verify_approval(plan: object, approval: object, snapshot: DestinationSnapshot, state: object) -> None:
    """Revalidate before any future transport; never advance the observed baseline."""
    data = _checked_plan(plan)
    receipt = _object(approval)
    baseline = _state(state) if state is not None else None
    current = _binding(snapshot.payload)
    if (
        data["snapshot"] != snapshot.reference
        or data["binding"] != current
        or data["baseline_digest"] != _digest(baseline)
    ):
        advice = ""
        if data["version"] == 2:
            advice = ". The collection or the journal changed since the plan. This command wrote nothing. " + (
                (baseline is not None and open_plan_advice(baseline))
                or "Capture again, plan again and approve the new plan"
            )
        raise ReconciliationRequired(
            "stale snapshot/baseline; replan and renew approval"
            + advice
            + presentation_difference(data["binding"], "plan", current)
        )
    recomputed = compose_plan(
        snapshot, baseline, data["requests"], data["effective_profile"], offer_additions=data["version"] == 2
    )
    if data != recomputed:
        raise ReconciliationRequired("plan differs from recomputed derived operations; replan")
    expected = approve_plan(data, receipt.get("selected_operations", []), receipt.get("review", ""))
    if receipt != expected:
        raise ReconciliationRequired("changed approval/payload; renew approval")
    notes = {note["identity"]: note for note in snapshot.payload["notes"]}
    for identity, target in expected["targets"].items():
        additions = approved_slots(target.get("additions", []), layout_version(current["schema"]["version"]))
        require_content_only_card_set(notes[identity], target["fields"], additions)
