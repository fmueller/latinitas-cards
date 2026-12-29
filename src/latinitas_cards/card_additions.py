"""Which disabled card slots of an existing note a plan may offer, and how each step says so.

An offer is a proposal, never permission: every new card needs its own approval, and only a
later capture shows that Anki created it. Anything unclear is refused with a reason.
"""

import html
import json
import re
import shlex
from collections.abc import Collection, Mapping, Sequence
from functools import lru_cache
from html.parser import HTMLParser
from typing import Any

from .cards import GUARD_VALUE, CardSlot
from .destination_state import RETIRED_TAG, only_later_work_differs, open_plan_advice, slot_binding, slot_fields
from .html_text import generated_html_to_text
from .managed_layouts import layout_fields
from .preview_export import plain_quotes
from .profile_setup import encode_unsafe_controls
from .terminology import card_text

GUIDE = "docs/managed-capture-and-adoption.md#adding-cards-for-disabled-slots"
_SHOWN = 500
_SOURCE_FIELDS = ("Source Scope", "Source ID")
_OTHER_SOURCE = "proposal identity/object requires confirmation"
_REVIEW_CLASS = "principal-part-review"
# The generator writes a control character of the source as \xNN, which is no JSON escape.
_JSON_ESCAPE = re.compile(r"\\(?:x([0-9a-f]{2})|.)", re.DOTALL)
# Anki creates no card for a front of only such markup, and one of only &nbsp; would be blank.
_BLANK = re.compile(r"(?:\s|&nbsp;|</?(?:br|div)\s*/?>)*", re.IGNORECASE)


def forms_field(fields: Mapping[str, str]) -> str | None:
    """The field that lists all forms of the note, with a review marker behind each withheld one."""
    return next((name for name in ("Principal Parts", "Dictionary Form") if name in fields), None)


class _FieldParser(HTMLParser):
    """Split a stored field into the visible markup and the hidden review data of the generator.

    Anki's editor can rewrite a tag, so attribute order, quoting and case say nothing.
    """

    def __init__(self) -> None:
        super().__init__()
        self.visible: list[str] = []
        self.reviews: list[list[str]] = []
        self._depth = 0  # Open spans, counted from the outermost hidden one.
        self._review_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        review = tag == "span" and _REVIEW_CLASS in (values.get("class") or "").split()
        if not self._depth and not review and not (tag == "span" and "hidden" in values):
            self.visible.append(self.get_starttag_text() or "")
            return
        self._depth += tag == "span"
        if review:
            self.reviews.append([])
            self._review_depth = self._depth

    def handle_endtag(self, tag: str) -> None:
        if not self._depth:
            self.visible.append(f"</{tag}>")
            return
        self._depth -= tag == "span"
        if self._depth < self._review_depth:
            self._review_depth = 0

    def handle_data(self, data: str) -> None:
        if not self._depth:
            self.visible.append(html.escape(data, quote=False))
        elif self._review_depth:
            self.reviews[-1].append(data)


@lru_cache(maxsize=64)
def _split_field(markup: str) -> tuple[str, tuple[str, ...]]:
    parser = _FieldParser()
    parser.feed(markup)
    parser.close()
    return "".join(parser.visible), tuple("".join(parts) for parts in parser.reviews)


def _stored_review(fields: Mapping[str, str]) -> tuple[list[dict[str, Any]], bool]:
    """The form decisions that the generator stored in the note, and whether none of them is unreadable."""
    name = forms_field(fields)
    markup = fields[name] if name else ""
    roles: list[dict[str, Any]] = []
    readable = 0
    for review in _split_field(markup)[1]:
        text = _JSON_ESCAPE.sub(lambda match: f"\\u00{match[1]}" if match[1] else match[0], review)
        try:
            # The editor can turn a space into &nbsp;, which JSON does not accept between values.
            entries = [dict(entry) for entry in json.loads(text.replace("\xa0", " "))["roles"]]
            if not all(isinstance(entry["role"], str) for entry in entries):
                continue
        except (ValueError, KeyError, TypeError, RecursionError):
            continue
        roles += entries
        readable += 1
    # A comment or a broken tag can hide a review from the parser.
    return roles, readable == markup.count(_REVIEW_CLASS)


def _reviewed_role(fields: Mapping[str, str], role: str) -> dict[str, Any] | None:
    return next((entry for entry in _stored_review(fields)[0] if entry["role"] == role), None)


def _label_decided(reviewed: Mapping[str, Any] | None, status: str) -> bool:
    """Whether someone decided so on the form itself; its segmentation or translation says nothing about a card."""
    claims = reviewed.get("claims") if reviewed else None
    return isinstance(claims, list) and any(
        isinstance(item, dict)
        and isinstance(item.get("claim"), dict)
        and item["claim"].get("kind") == "label"
        and isinstance(item.get("decision"), dict)
        and item["decision"].get("status") == status
        for item in claims
    )


def known_rejections(baseline: Mapping[str, Any], identity: str, destination: Mapping[str, str]) -> dict[str, str]:
    """Why each role needs an accepted form: the note or its journal stored a rejection, or an unreadable review.

    A new list of forms replaces the stored review, so the note alone forgets a rejection. The journal keeps
    the note as it was before each emitted plan, and as the plan wanted it.
    """
    texts = [destination, baseline["anchors"][identity]["fields"]]
    texts += [
        plan["operations"][identity][side]["fields"]
        for plan in baseline["plans"].values()
        if identity in plan["operations"]
        for side in ("before", "target")
    ]
    reviews = [_stored_review(fields) for fields in texts]
    reasons: dict[str, str] = {}
    if not all(readable for _, readable in reviews):
        unreadable = "a review stored for this note cannot be read; accept the current form to get this card"
        reasons = {slot.role: unreadable for slot in layout_fields(destination).slots}
    rejected = "an earlier review rejected a form in this place; accept the current form to get this card"
    return reasons | {
        entry["role"]: rejected for roles, _ in reviews for entry in roles if _label_decided(entry, "withheld")
    }


def shows_review_marker(fields: Mapping[str, str], role: str) -> bool:
    """Whether the visible list of forms still marks this one as withheld."""
    name = forms_field(fields)
    visible = _split_field(fields[name])[0] if name else ""
    markers = [card_text(key, tag) for key in ("part_review_required", "part_unresolved") for tag in ("de", "en")]
    if not any(marker in visible for marker in markers):
        return False
    reviewed = _reviewed_role(fields, role)
    # Without readable review data the marker could belong to any form.
    return reviewed is None or reviewed.get("status") == "withheld"


def note_refusal(
    destination: Mapping[str, Any], effects: Sequence[Mapping[str, Any]], blocked: Sequence[str], tags: Collection[str]
) -> str | None:
    """Why this note cannot gain any card now; ``tags`` are all proposed and resolved tags."""
    # Anki compares tags without case and may store another spelling.
    if RETIRED_TAG in {tag.casefold() for tag in (*destination["tags"], *tags)} or any(
        row.get("retirement") for row in destination["cards"]["rows"]
    ):
        return "a retired note or a note with a retired card cannot gain cards"
    if blocked:
        return "the note first needs a review: " + "; ".join(blocked)
    if any(effect["effect"] not in ("retain", "add") for effect in effects):
        return "the proposal would also take away an existing card, which is unsupported"
    present = {row["semantic_key"] for row in destination["cards"]["rows"]}
    for slot in layout_fields(destination["fields"]).slots:
        if destination["fields"][slot.enabled_field].strip() and slot.semantic_key not in present:
            return f"the card {slot.template_name} is switched on but missing in Anki; it is never created again"
    return None


def slot_refusal(
    slot: CardSlot,
    destination: Mapping[str, str],
    proposed: Mapping[str, str],
    resolved: Mapping[str, str],
    conflicts: Sequence[str],
    rejections: Mapping[str, str],
) -> str | None:
    """Why this one slot is not offered although the proposal enables it."""
    names = slot_fields(slot)
    # The generator leaves all three fields of a disabled slot empty.
    if any(destination[name].strip() for name in names):
        return "someone switched this card off in Anki, because its text is still there"
    if any(f"field:{name}" in conflicts for name in names):
        return "the card's fields were changed in Anki; resolve the conflict first"
    if resolved[slot.enabled_field] != GUARD_VALUE or any(_BLANK.fullmatch(resolved[name]) for name in names):
        return "a kept field or a reviewed decision leaves this card switched off or without text"
    reviewed = _reviewed_role(proposed, slot.role)
    if reviewed is not None and reviewed.get("status") == "withheld":
        return "the review of the proposed note withholds this form"
    if slot.role in rejections and not _label_decided(reviewed, "accepted"):
        return rejections[slot.role]
    return None


def addition_operation(
    identity: str,
    slot: CardSlot,
    refusal: str | None,
    baseline: Mapping[str, str],
    destination: Mapping[str, str],
    resolved: Mapping[str, str],
) -> dict[str, Any]:
    """One card that can be approved by itself, bound to its frozen slot and exact field values."""
    names = slot_fields(slot)
    return {
        "id": f"{identity}/card/{slot.semantic_key}",
        "kind": "add",
        **slot_binding(slot),
        "guard_field": slot.enabled_field,
        "prompt_field": slot.prompt_field,
        "answer_field": slot.answer_field,
        "baseline": {name: baseline[name] for name in names},
        "destination": {name: destination[name] for name in names},
        "values": {name: resolved[name] for name in names},
        "supported": refusal is None,
        "reason": refusal or "adds exactly this one new card; existing cards stay unchanged",
    }


def review_marker(fields: Mapping[str, str], slot: CardSlot, operations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Say that the list of forms would still mark the added form, and which operation corrects it."""
    if not shows_review_marker(fields, slot.role):
        return {}
    name = forms_field(fields)
    update = next(
        (op["id"] for op in operations if op["kind"] == "field" and op["field"] == name and op["supported"]), None
    )
    return {"review_marker": {"field": name, "operation": update}}


def _plain(markup: str) -> str:
    text = " / ".join(line for line in generated_html_to_text(markup).split("\n") if line.strip())
    text = encode_unsafe_controls(text, preserve_line_breaks=False)
    if len(text) <= _SHOWN:
        return text
    return f"{text[:_SHOWN]}… [shortened from {len(text)} characters; the plan file has the full text]"


def _answer(markup: str) -> str:
    """The tested answer; its explanation starts with a section, which is all that some cards have."""
    return _plain(markup.partition("<section")[0]) or _plain(_split_field(markup)[0])


def _label(fields: Mapping[str, str]) -> str:
    """The word or text of the note; not every note type has a lemma."""
    return next((text for name in ("Lemma", "Latin", "Form") if (text := _plain(fields.get(name, "")))), "") or (
        f"note {fields['LatinitasID']}"
    )


def _command(*arguments: str) -> str:
    return "  " + shlex.join(("uv", "run", "latinitas-cards", "managed", *arguments))


def _count(number: int) -> str:
    return f"{number} new card{'' if number == 1 else 's'}"


def _unchecked(plan: Mapping[str, Any]) -> list[str]:
    """Notes whose proposal has more cards, but that the plan could not compare at all."""
    lines = []
    for note in plan["notes"]:
        fields = note["destination_fields"]
        # Only a note that the plan could compare has resolved fields.
        if fields is None or "resolved_fields" in note:
            continue
        number = sum(
            bool(note["proposed_fields"][slot.enabled_field].strip()) and not fields[slot.enabled_field].strip()
            for slot in layout_fields(fields).slots
        )
        if number:
            lines.append(f"  {_label(fields)}, {_count(number)}: {'; '.join(note['blocked'])}.")
    if not lines:
        return []
    return [
        "New cards that this plan could not check:",
        *lines,
        "Before you approve anything: if no emitted plan is open and you have studied or edited since the last",
        "recorded capture, run managed reconcile with this one. For any other reason, correct the request.",
        f"Then plan again ({GUIDE}).",
    ]


def source_field_summary(plan: Mapping[str, Any]) -> list[str]:
    """Name the notes that the plan blocks only because Anki's editor writes their source fields in another way."""
    notes = []
    for note in plan["notes"]:
        stored, proposed = note["destination_fields"], note["proposed_fields"]
        if _OTHER_SOURCE not in note["blocked"] or not {*_SOURCE_FIELDS} <= {*stored} & {*proposed}:
            continue
        rewritten = any(stored[name] != proposed[name] for name in _SOURCE_FIELDS)
        if rewritten and all(plain_quotes(stored[name]) == plain_quotes(proposed[name]) for name in _SOURCE_FIELDS):
            notes.append(_label(stored))
    if not notes:
        return []
    return [
        f"Blocked, because Anki's editor rewrote quotes in the source fields: {', '.join(notes)}. Copy Source Scope "
        "and Source ID from the snapshot into the proposal, then plan again; do so for every later plan "
        "(docs/managed-capture-and-adoption.md)."
    ]


def conflict_summary(plan: Mapping[str, Any]) -> list[str]:
    """Name the fields that differ from both the journal and the proposal, and the way on."""
    fields = [
        f"  {_label(note['destination_fields'])}: {op['field']}"
        for note in plan["notes"]
        for op in note["operations"]
        if op["kind"] == "field" and op["reason"] == "unresolved conflict"
    ]
    if not fields:
        return []
    return [
        "Unresolved conflict: these fields changed in Anki since the journal last recorded them. Anki's editor also "
        "rewrites markup when it only shows a note.",
        *fields,
        "Run managed reconcile with this capture and plan again with the updated journal. The plan then offers to "
        "replace the text in Anki if it can update that field. To keep a text of your own, add its field to "
        "keep_fields in the ownership.",
    ]


def plan_summary(plan: Mapping[str, Any]) -> list[str]:
    """Name each offered or refused card of a plan and the command that approves the offered ones."""
    cards: list[str] = []
    markers: list[str] = []
    offered: list[str] = []
    others = 0
    for note in plan["notes"]:
        additions = [op for op in note["operations"] if op["kind"] == "add"]
        if not additions:
            continue
        lemma = _label(note["destination_fields"])
        marker = None
        for op in additions:
            cards.append(f"  {lemma}: {op['template_name']}")
            if not op["supported"]:
                cards.append(f"    Not offered: {op['reason']}.")
                continue
            offered.append(op["id"])
            marker = marker or op.get("review_marker")
            cards += [
                f"    Front: {_plain(op['values'][op['prompt_field']])}",
                f"    Answer: {_answer(op['values'][op['answer_field']])}",
            ]
        if marker:
            markers.append(f"The field {marker['field']} of {lemma} would still show a review marker for the new form.")
            if marker["operation"]:
                markers.append("To correct this text as well, add this to the command below:")
                markers.append("  " + shlex.join(("--operation", marker["operation"])))
            else:
                markers.append("This plan cannot correct it; plan.json says why if the field is not one you keep.")
        others += sum(op["kind"] != "add" and op["supported"] for op in note["operations"])
    unchecked = _unchecked(plan)
    if not cards:
        return unchecked
    if not offered:
        return ["New cards: this plan can add none.", *cards, *unchecked, f"More about new cards: {GUIDE}"]
    if others:
        changes = "1 other change" if others == 1 else f"{others} other changes"
        markers.append(f"For these notes the plan file also lists {changes}. Approving those adds no card.")
    options = [part for operation in offered for part in ("--operation", operation)]
    return [
        f"New cards: this plan can add {_count(len(offered))} to existing notes. Each one needs your approval.",
        *cards,
        *unchecked,
        *markers,
        "Next: check the cards. If you saved this plan as plan.json, this command approves all offered cards.",
        "Leave out the --operation of a card you do not want.",
        _command("approve", "plan.json", *options, "--review", "I checked each new card") + " > approval.json",
    ]


def _cards(targets: Mapping[str, Mapping[str, Any]]) -> list[str]:
    return [
        f"  {_label(target['fields'])}: {binding['template_name']}"
        for _, target in sorted(targets.items())
        for binding in target.get("additions", [])
    ]


def approval_summary(approval: Mapping[str, Any]) -> list[str]:
    cards = _cards(approval["targets"])
    if not cards:
        return []
    return [
        f"Approved: {_count(len(cards))}. Nothing has changed in Anki yet.",
        *cards,
        f"Next: put this approval, the plan and the snapshot into handoff.json ({GUIDE}) and run:",
        _command("emit", "handoff.json", "--state", "baseline.json", "--output", "updates.csv"),
    ]


def emission_summary(plan: Mapping[str, Any], emission: Mapping[str, Any]) -> list[str]:
    cards = _cards({identity: operation["target"] for identity, operation in plan["operations"].items()})
    if not cards:
        return []
    if emission["status"] != "emitted":
        return [
            f"The CSV file was not written safely: {emission['error']}",
            "Do not import a file from this path. Capture again and run managed reconcile.",
            "Then plan and approve again, and give the next emit another --output name.",
        ]
    return [
        f"The CSV file adds {_count(len(cards))} when you import it. Nothing has changed in Anki yet.",
        *cards,
        "Next: import the file once in Anki. Update existing notes, matched by LatinitasID and note type.",
        f"Do not review, edit or sync before you have captured the result ({GUIDE}).",
    ]


def observation_summary(state: Mapping[str, Any], plan_id: str) -> list[str]:
    """Report the approved cards of each note as confirmed or not; one note is confirmed only as a whole."""
    plan = state["plans"][plan_id]
    unresolved = {i: op for i, op in plan["operations"].items() if op["status"] == "unresolved"}
    confirmed_cards = _cards({i: op["target"] for i, op in plan["operations"].items() if op["status"] == "confirmed"})
    unresolved_cards = _cards({i: op["target"] for i, op in unresolved.items()})
    if not confirmed_cards and not unresolved_cards:
        return []
    lines: list[str] = []
    if confirmed_cards:
        lines += [
            f"Confirmed: {_count(len(confirmed_cards))} in Anki, and no others in these notes.",
            *confirmed_cards,
            "The existing cards of these notes are still there, with the same schedule and reviews.",
        ]
    if not unresolved:
        if open_plan_advice(state):
            return [
                *lines,
                "Another plan is still open. Do not review, edit or sync before you have observed or reconciled it.",
            ]
        return [*lines, "You can study again."]
    if unresolved_cards:
        lines += [
            f"Not confirmed: {_count(len(unresolved_cards))}.",
            *unresolved_cards,
            "Anki does not hold exactly the approved result, or you did not confirm that nothing else changed.",
        ]
    else:
        lines.append("Not confirmed: other changes of this plan.")
    warning = "Do not review, edit or sync yet"
    if all(only_later_work_differs(state, identity, op) for identity, op in unresolved.items()):
        seen = [(op["before"], op["observations"][-1]) for op in unresolved.values()]
        lines.append("All approved cards are there, and no earlier card or review of these notes is missing.")
        if not all(last["interval_confirmed"] for _, last in seen):
            lines.append("If nothing else changed since the import, repeat managed observe with --interval-confirmed.")
        lines += [
            "Do not restore a backup: that deletes later reviews. If you only studied or edited since the import,",
            "run managed reconcile with a new capture instead.",
        ]
        personal = [
            _label(last["actual"]["fields"])
            for before, last in seen
            if before["personal_digest"] != last["actual"]["personal_digest"]
        ]
        if personal:
            lines += [
                f"Personal Notes also changed: {', '.join(personal)}. If you did not edit them, the import replaced",
                "them. Copy them from the backup, opened in a separate Anki profile, before you capture.",
            ]
            warning = "Apart from that, do not review, edit or sync yet"
    return [
        *lines,
        f"{warning}, and do not import the CSV file again.",
        f"Capture a new backup and follow {GUIDE}.",
    ]
