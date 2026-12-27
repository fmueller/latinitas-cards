"""Offline CSV handoff: emission is pending, never successful application."""

import hashlib
import os
import re
import tempfile
import unicodedata
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from .destination_state import (
    DestinationSnapshot,
    ReconciliationRequired,
    _text,
    begin_observation,
    load_state,
    observe,
    save_state,
)
from .managed_plans import verify_approval
from .nominal_cards import NOMINAL_LAYOUT
from .preview_export import serialize_anki_csv


def _deck_key(name: str) -> str:
    """The stored form of a deck name, compared as Anki does: by level, without case, outer spaces and colons."""
    levels = (re.sub(r"^[\s:]+|[\s:]+$", "", unicodedata.normalize("NFC", level)) for level in name.split("::"))
    return "\x1f".join(level or "blank" for level in levels).casefold()


def missing_target_deck(snapshot: DestinationSnapshot, profile: Mapping[str, Any]) -> str | None:
    """Explain that the captured collection lacks the target deck; None if it has it or shows no decks.

    An import creates a missing deck. That changes the deck evidence, so no result could be confirmed.
    """
    evidence, name = snapshot.payload["deck_options"], profile.get("target_deck")
    rows = evidence.get("decks") if isinstance(evidence, dict) else None
    if not isinstance(rows, list) or not isinstance(name, str):
        return None
    # The stored kind is a protobuf choice whose first byte names it: 0x12 is a filtered deck.
    normal = [row for row in rows if isinstance(row, dict) and not str(row.get("kind", "")).startswith("12")]
    known = {str(row.get("name")).casefold() for row in normal} | {str(row.get("id")) for row in normal}
    # Anki also reads a whole number as a deck ID, without leading zeros.
    number = int(name) if re.fullmatch(r"[+-]?[0-9]{1,30}", name) else None
    if _deck_key(name) in known or (number is not None and abs(number) < 2**63 and str(number) in known):
        return None
    return (
        f'Anki has no normal deck named "{name}" in this capture. The import would create it, and then no result '
        "could be confirmed. Create this deck in Anki, or set target_deck in effective_profile, and deck in "
        "handoff.json, to an existing deck that is not a filtered deck. Then capture and plan again. After creating "
        "a deck, run managed reconcile with the new capture before you plan"
    )


def application_report(state: dict[str, Any], plan_id: str) -> dict[str, Any]:
    plan = state["plans"][plan_id]
    selected = plan["selected_operations"]
    statuses = {
        operation: plan["operations"][
            operation.rsplit("/", 1)[0] if operation.endswith("/tags") else operation.rsplit("/", 2)[0]
        ]["status"]
        for operation in selected
    }
    return {
        "plan_id": plan_id,
        "approved": selected,
        "emitted": selected if plan["emission"]["status"] == "emitted" else [],
        "failed": selected if plan["emission"]["status"] == "failed" else [],
        "pending": [operation for operation, status in statuses.items() if status == "pending"],
        "observed": [operation for operation, status in statuses.items() if status == "confirmed"],
        "unresolved": [operation for operation, status in statuses.items() if status == "unresolved"],
        "emission": plan["emission"],
        "backup": plan["backup"],
        "backup_assurance": (
            "Recoverability is operator-attested; a nonempty file and its hash are not proof of native recoverability."
        ),
        "native_safety": (
            "Supported offline CSV emission, manual native import, then observed-result reconciliation; "
            "no automated collection apply or unconditional native safety certification. "
            "Follow the verified client/version/settings checklist."
        ),
        "interval": (
            "Freshness and no edits/reviews/sync on any device through import and observation are operator-attested; "
            "no snapshot age bound or collection lock is enforced. "
            "unknown interval requires reconciliation/replan."
        ),
    }


def emit_updates(
    plan: dict[str, Any],
    approval: dict[str, Any],
    snapshot: DestinationSnapshot,
    state_path: Path,
    backup_path: Path,
    recovery: str,
    output: Path,
    note_type: str,
    deck: str,
) -> dict[str, Any]:
    """Persist pending effects before publishing an atomic CSV artifact.

    The backup is a local operator-attested recoverable collection export, not
    inferred native validity from a file extension. Existing files are refused.
    """
    state = load_state(state_path)
    verify_approval(plan, approval, snapshot, state)
    profile = plan["effective_profile"]
    settings = profile
    if snapshot.payload["schema"]["version"] == NOMINAL_LAYOUT:
        settings = profile.get("nominal")
        if not settings:
            raise ReconciliationRequired("the approved effective profile has no nominal settings")
    if settings.get("generated_note_type") != note_type or profile.get("target_deck") != deck:
        raise ReconciliationRequired("import mapping differs from approved effective profile; renew approval")
    if (missing := missing_target_deck(snapshot, profile)) is not None:
        raise ReconciliationRequired(f"{missing}. This command wrote nothing")
    _text(recovery)
    if output.resolve() in (state_path.resolve(), backup_path.resolve()):
        raise ReconciliationRequired("output must not overwrite baseline or backup")
    if backup_path.samefile(state_path):
        raise ReconciliationRequired("recoverable destination backup must not alias the baseline journal")
    backup_bytes = backup_path.read_bytes()
    if not backup_bytes:
        raise ReconciliationRequired("empty recoverable backup")
    payload = serialize_anki_csv(
        note_type, deck, tuple(approval["import_columns"]), (tuple(row) for row in approval["import_rows"])
    )
    targets = {}
    notes = {note["identity"]: note for note in plan["notes"]}
    for identity, target in approval["targets"].items():
        anchor = state["anchors"][identity]
        if f"{identity}/tags" in approval["selected_operations"]:
            ownership = notes[identity]["ownership"]
        else:
            # Observed tags are not a reviewed ownership decision. Retain the
            # prior tag baseline until the tags operation is selected.
            ownership = {
                **{
                    key: anchor[key]
                    for key in (
                        "source_tags",
                        "configured_tags",
                        "keep_fields",
                        "keep_tags",
                        "lifecycle_tags",
                        "suppressed_tags",
                    )
                    if key in anchor
                },
                "baseline_tags": anchor["tags"],
            }
        # An approved card carries the values of its three slot fields itself.
        selected_fields = {
            name
            for operation in notes[identity]["operations"]
            if operation["id"] in approval["selected_operations"]
            for name in (operation["values"] if operation["kind"] == "add" else [operation.get("field")])
        }
        decisions = {
            key: choice
            for key, choice in notes[identity]["decisions"].items()
            if (key.startswith("field:") and key.removeprefix("field:") in selected_fields)
            or (key.startswith("tag:") and f"{identity}/tags" in approval["selected_operations"])
        }
        # Ordinary convergence may advance automatically, but reviewed decisions
        # require their own selection even when the destination value is unchanged.
        note = notes[identity]
        baseline_fields = {
            name: target["fields"][name]
            if name in selected_fields
            or (
                note["destination_fields"][name] == note["proposed_fields"][name]
                and f"field:{name}" not in note["decisions"]
            )
            else anchor["fields"][name]
            for name in target["fields"]
        }
        targets[identity] = {
            **target,
            **ownership,
            "decisions": {**anchor.get("decisions", {}), **decisions},
            "baseline_fields": baseline_fields,
        }
    journal = begin_observation(state, snapshot, plan["plan_id"], targets, approval["review"], reviewed_changes=True)
    pending = journal["plans"][plan["plan_id"]]
    pending.update(
        selected_operations=approval["selected_operations"],
        backup={
            "path": str(backup_path.resolve()),
            "sha256": hashlib.sha256(backup_bytes).hexdigest(),
            "recovery": recovery,
        },
        emission={"status": "pending", "path": str(output.resolve()), "sha256": hashlib.sha256(payload).hexdigest()},
    )
    save_state(state_path, journal)
    name = None
    try:
        try:
            descriptor, name = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            # Hard-link publishes without clobbering an existing artifact.
            os.link(name, output)
            pending["emission"]["status"] = "emitted"
        except OSError as exc:
            pending["emission"].update(status="failed", error=f"{exc.strerror or exc}: {output}")
        try:
            save_state(state_path, journal)
        except OSError:
            pending["emission"].update(
                status="unknown",
                error=(
                    "Journal persistence uncertain; artifact may exist. Reload journal, "
                    "inspect artifact/hash and destination before retry."
                ),
            )
    finally:
        if name is not None:
            with suppress(FileNotFoundError):
                os.unlink(name)
    return application_report(journal, plan["plan_id"])


def observe_updates(
    state_path: Path,
    plan_id: str,
    snapshot: DestinationSnapshot | None,
    report: str,
    *,
    interval_confirmed: bool,
) -> dict[str, Any]:
    """Reacquire actual state before any retry; persist anchors and receipts together."""
    state = observe(load_state(state_path), plan_id, snapshot, report, interval_confirmed=interval_confirmed)
    save_state(state_path, state)
    return application_report(state, plan_id)
