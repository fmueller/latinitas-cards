"""When a run that uses delegated review may publish; shared by pipeline and authored exports.

Damage is not a revocation. A receipt carries every manual action into all later ones, so
a receipt written while a file is damaged would keep a note out after the repair too. This
module therefore refuses such an export. It never decides acceptance, and editing it does
not invalidate decisions.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from .delegated_rules import Authority, mandate_code
from .delegation_records import ORIGIN, DelegatedAcceptance
from .export_receipts import AnyExportReceipt, ExportCardV2

DELEGATED_TAG = "latinitas::acceptance::" + ORIGIN
type DecisionOrigin = Literal["human", "automatic", "agent-delegated"]
RANK: dict[str, int] = {ORIGIN: 0, "automatic": 1, "human": 2}
# The states of a card that come from a damaged, missing or merged file and not from a decision.
DAMAGE_CODES = frozenset({"digest_mismatch", "delegation_store_damaged", "mandate_missing", "mandate_conflict"})


@dataclass(frozen=True)
class DamagedDecision:
    """One decision file that does not parse or has a wrong digest; an outdated file is not damaged."""

    note_id: str
    origin: DecisionOrigin
    file: str
    # The ID in the file name of a delegated record.
    decision_id: str | None
    # The origin of the decision that accepts the card today, if any.
    accepted_by: str | None

    @property
    def outranked(self) -> bool:
        """Whether the card's acceptance would stay the same if this file were readable again."""
        return self.accepted_by is not None and RANK.get(self.accepted_by, -1) >= RANK[self.origin]


@dataclass(frozen=True)
class ExportState:
    code: str | None
    # The files or mandate IDs that cause `code`.
    causes: tuple[str, ...] = ()
    # Notes that no receipt contains; they wait for the repair while the rest is exported.
    kept_out: frozenset[str] = frozenset()


def delegated_cards(receipts: Iterable[AnyExportReceipt]) -> tuple[ExportCardV2, ...]:
    return tuple(
        card
        for receipt in receipts
        for card in receipt.cards
        if isinstance(card, ExportCardV2) and card.acceptance == ORIGIN
    )


def export_state(
    receipts: Sequence[AnyExportReceipt],
    records: Sequence[DelegatedAcceptance],
    damaged: Sequence[DamagedDecision],
    authority: Authority,
    store_files: Sequence[str] = (),
) -> ExportState:
    """Check a whole run before anything is written, and again directly before publishing."""
    exported = delegated_cards(receipts)
    if not (records or exported or any(d.origin == ORIGIN for d in damaged)):
        return ExportState(None)
    notes = {card.note_id for receipt in receipts for card in receipt.cards}
    blocking = [d for d in damaged if not d.outranked]
    present = {r.decision_id for r in records} | {d.decision_id for d in damaged}
    causes = [d.file for d in blocking if d.note_id in notes] + [
        f"delegated-{identity}.json (missing)"
        for identity in sorted({i for card in exported for i in card.decision_ids} - present)
    ]
    if causes:
        return ExportState("digest_mismatch", tuple(dict.fromkeys(causes)))
    if authority.damaged:
        return ExportState("delegation_store_damaged", tuple(store_files))
    needed = {card.mandate_id for card in exported if card.mandate_id is not None}
    needed |= {r.mandate_id for r in records if r.state == "accepted"}
    codes = {identity: mandate_code(identity, authority)[0] for identity in sorted(needed)}
    for code in ("mandate_missing", "mandate_conflict"):
        if code in codes.values():
            return ExportState(code, tuple(i for i, found in codes.items() if found == code))
    return ExportState(None, kept_out=frozenset(d.note_id for d in blocking if d.note_id))


def row_tag(origins: Iterable[str]) -> str:
    """The `Tags` cell of a `grammar-v1` row: "at least one delegated card", or empty as before."""
    return DELEGATED_TAG if ORIGIN in origins else ""
