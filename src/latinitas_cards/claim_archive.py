"""Archive stale and duplicate deck decisions inside their file, with a copy of the file they came from."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from .atomic_io import atomic_replace
from .claim_sidecar import (
    ArchivedDecision,
    ArchivedDeckDecision,
    ArchivedSidecar,
    BoundClaim,
    DecidedClaim,
    DeckSidecar,
    HeldWriter,
    PreviousFile,
    RecordedDecision,
    RecordedSidecar,
    Sidecar,
    StoredDecision,
    decisions_lock,
    entry_sha256,
    parse_sidecar,
    resolve_decisions,
    write_sidecar,
)
from .review_adapters import ReviewState, stale_positions

_NOTES = {
    "acceptance": (
        "Stale acceptance: --all archives it, also if it would count again once an earlier setting or note "
        "returned. An archived one never does."
    ),
    "rejection": (
        "Stale rejection: --all leaves it in place, because it withholds cards again if its note or setting "
        "returns, and an archived one never does. It cannot count again if a newer version labels the note "
        "differently or skips it; decide on the new claims, if there are any. Archive it with --entry."
    ),
    "duplicate": (
        "Another entry decides the same claim. --entry archives this one, but another profile of the source may use it."
    ),
    "counting_acceptance": "This entry decides the claim, which other entries name too.",
    "counting_rejection": (
        "This rejection decides the claim. If you archive it, another entry can count and its cards can return."
    ),
    "cancelled": (
        "Stale acceptance that another one cancels, so another decision counts. Archive them only "
        "together, because one that is left would count instead: {}"
    ),
    "unavailable": "Archive nothing now: entries can look stale only because a reference is missing or damaged.",
    "undecided": "The entries of this claim cancel each other. If you archive one, another can count.",
}


@dataclass(frozen=True, slots=True)
class ListedEntry:
    """A stored decision that can be archived."""

    entry_sha256: str
    # The zero-based position in the decision file, which moves when the file changes.
    position: int
    why: Literal["stale", "duplicate"]
    status: str
    reviewer: str
    reason: str
    value: str | None
    # Whether it is the one entry that decides its claim now.
    counts: bool
    # The claim. For a stale entry these are the note, role and kind that it records, if it does.
    identity: str | None
    form: str | None
    role: str | None
    kind: str | None
    # Where the note is now, and the CSV row that the entry records.
    location: str | None
    recorded_row: int | None
    note: str


@dataclass(frozen=True, slots=True)
class Archived:
    listed: tuple[ListedEntry, ...]
    entries: tuple[ListedEntry, ...]
    # The copy of the replaced file; absent if nothing was archived.
    previous_file: PreviousFile | None


def input_digests(paths: Iterable[Path]) -> dict[Path, str | None]:
    """The content of the files that decide which entries are stale; an absent file has none."""
    return {path: hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None for path in paths}


def _claim(entry: ListedEntry) -> tuple[str | None, ...]:
    return entry.identity, entry.role, entry.kind


def unavailable_reference(listed: Sequence[ListedEntry], states: Sequence[ReviewState]) -> str | None:
    """Why no entry can be archived now: a damaged reference may be the only reason why one looks stale."""
    if all(entry.why != "stale" for entry in listed):
        return None
    return next((state.unavailable for state in states if state.unavailable), None)


def _cancelled(sidecar: DeckSidecar, states: Sequence[ReviewState]) -> list[tuple[int, ...]]:
    """The entries that cancel each other, so that another decision counts; one that is left would replace it."""
    return [
        positions
        for state in states
        for positions in resolve_decisions(state.cancelled, sidecar).positions.values()
        if len(positions) > 1
    ]


def _options(sidecar: DeckSidecar, positions: Iterable[int]) -> str:
    return " ".join(
        f"--entry {digest}" for digest in dict.fromkeys(entry_sha256(sidecar.decisions[i]) for i in positions)
    )


def list_entries(sidecar: DeckSidecar, states: Sequence[ReviewState]) -> tuple[ListedEntry, ...]:
    """Every entry that is stale in all readings, or that shares its claim with another one."""
    resolutions = [resolve_decisions(state.bases, sidecar, state.refused, state.absent) for state in states]
    stale = set.intersection(*(stale_positions(resolution.diagnostics) for resolution in resolutions))
    locations = {base.identity: base.claim.evidence[0].reference for state in reversed(states) for base in state.bases}
    # The first reading in which each note makes claims.
    readings = {
        base.identity: resolution
        for state, resolution in zip(reversed(states), reversed(resolutions), strict=True)
        for base in state.bases
    }
    together = {position: group for group in _cancelled(sidecar, states) for position in group}
    # The claim of each duplicate, and the entry that counts for it.
    duplicates: dict[int, tuple[BoundClaim, StoredDecision | None]] = {}
    for state, resolution in zip(states, resolutions, strict=True):
        bases = {base.claim.fingerprint: base for base in state.bases}
        for key, positions in resolution.positions.items():
            if len(positions) > 1:
                duplicates |= dict.fromkeys(positions, (bases[key], resolution.counting.get(key)))
    listed = []
    for position, entry in enumerate(sidecar.decisions):
        if position not in stale and position not in duplicates:
            continue
        bound, counting = duplicates.get(position, (None, None))
        note = "rejection" if entry.decision.status == "withheld" else "acceptance"
        if bound and counting is None:
            note = "undecided"
        elif bound:
            note = f"counting_{note}" if entry is counting else "duplicate"
        text = _NOTES[note]
        if position in together:
            text = _NOTES["cancelled"].format(_options(sidecar, together[position]))
        recorded = entry.claim if isinstance(entry, RecordedDecision) else None
        # A setting that leaves the note out is not why the entry is stale: the other readings ignore it.
        reading = readings.get(recorded.note, resolutions[0]) if recorded else resolutions[0]
        if not bound and (reason := reading.stale_reasons.get(position)):
            text = f"{text} {reason.rstrip('.')}."
        about = DecidedClaim.of(bound.claim) if bound else recorded
        listed.append(
            ListedEntry(
                entry_sha256=entry_sha256(entry),
                position=position,
                why="duplicate" if bound else "stale",
                status=entry.decision.status,
                reviewer=entry.decision.reviewer,
                reason=entry.decision.reason,
                value=entry.value,
                counts=entry is counting,
                identity=about.note if about else None,
                form=bound.claim.candidate_text if bound else None,
                role=about.role if about else None,
                kind=about.kind if about else None,
                location=locations.get(about.note) if about else None,
                recorded_row=recorded.row if recorded else None,
                note=text,
            )
        )
    if unavailable_reference(listed, states) is not None:
        return tuple(replace(entry, note=_NOTES["unavailable"]) for entry in listed)
    return tuple(listed)


def archive_entries(
    path: Path,
    states: Sequence[ReviewState],
    *,
    inputs: Mapping[Path, str | None],
    every_stale: bool,
    named: Collection[str],
    announce: Callable[[Sequence[ListedEntry]], None],
    held: HeldWriter | None = None,
) -> Archived:
    """Move entries to ``archived`` after ``announce`` has shown every entry that could be.

    ``every_stale`` leaves rejections and duplicates out; these must be named by their digest. ``inputs``
    are the ``input_digests`` from before ``states`` were read; nothing is written if they have changed.
    """
    with decisions_lock(path) if held is None else nullcontext():
        payload = path.read_bytes() if path.exists() else None
        sidecar = Sidecar() if payload is None else parse_sidecar(payload)
        listed = list_entries(sidecar, states)
        announce(listed)
        if (cause := unavailable_reference(listed, states)) is not None:
            raise ValueError(cause)
        chosen = {e.position: e for e in listed if every_stale and e.why == "stale" and e.status == "accepted"}
        for name in named:
            matching = [entry for entry in listed if entry.entry_sha256 == name]
            if not matching:
                raise ValueError(
                    f"No stale or duplicate entry has the digest {name}. An entry stays in place if it alone decides "
                    "its claim, is archived already, or is hidden only by the tag filter, by its word class or because "
                    "nominal cards are off"
                )
            if matching[0].why == "duplicate" and len(matching) > 1:
                del matching[-1]  # One of several identical entries stays.
            chosen |= {entry.position: entry for entry in matching}
        kept = {_claim(entry) for entry in listed if entry.why == "duplicate" and entry.position not in chosen}
        if any(entry.why == "duplicate" and _claim(entry) not in kept for entry in chosen.values()):
            raise ValueError("One entry of each claim must stay; name fewer of its duplicates")
        for group in _cancelled(sidecar, states):
            if 0 < sum(position in chosen for position in group) < len(group):
                raise ValueError(
                    "An entry that is left could replace the decision that counts now. Archive these entries "
                    f"together: {_options(sidecar, group)}"
                )
        if payload is None or not chosen:
            return Archived(listed, (), None)
        if input_digests(inputs) != inputs:
            raise ValueError("The deck or its profile has changed meanwhile; run the command again")
        digest = hashlib.sha256(payload).hexdigest()
        previous = PreviousFile(name=f"{path.name}.{digest}.json", sha256=digest)
        atomic_replace(path.with_name(previous.name), payload)
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        entries = tuple(chosen[position] for position in sorted(chosen))
        remaining = tuple(entry for i, entry in enumerate(sidecar.decisions) if i not in chosen)
        moved = [(sidecar.decisions[e.position], e.why) for e in entries]
        updated: DeckSidecar
        if isinstance(sidecar, RecordedSidecar):
            newly = (ArchivedDeckDecision(entry=entry, archived_at=now, reason=why) for entry, why in moved)
            updated = RecordedSidecar(decisions=remaining, archived=(*sidecar.archived, *newly), previous_file=previous)
        else:
            old = sidecar.archived if isinstance(sidecar, ArchivedSidecar) else ()
            plain = (ArchivedDecision(entry=entry, archived_at=now, reason=why) for entry, why in moved)
            updated = ArchivedSidecar(decisions=remaining, archived=(*old, *plain), previous_file=previous)
        write_sidecar(path, updated, held)
        return Archived(listed, entries, previous)
