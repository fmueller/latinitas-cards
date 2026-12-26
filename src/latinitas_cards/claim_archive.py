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
    ArchivedSidecar,
    BoundClaim,
    DeckSidecar,
    HeldWriter,
    PreviousFile,
    Sidecar,
    StoredDecision,
    decisions_lock,
    entry_sha256,
    parse_sidecar,
    resolve_decisions,
    write_sidecar,
)
from .preview_export import PrincipalPartExportResult, prepare_principal_part_export
from .review_adapters import ReviewState, nominal_readings, principal_review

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
    "undecided": "The entries of this claim cancel each other. If you archive one, another can count.",
}
# Notes that the program cannot read, so their decisions match no claim although the note is still there.
_UNREADABLE = ("invalid_source_tags", "source_identity_unresolved", "duplicate_source_identity")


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
    # The claim of a duplicate. The file does not record which claim a stale entry was about.
    identity: str | None
    form: str | None
    role: str | None
    kind: str | None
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


def readings(result: PrincipalPartExportResult) -> tuple[ReviewState, ...]:
    """The claims of the deck, then those of every note read as a verb, and as a noun and an adjective.

    The last two ignore the source-tag filter and the word classes. An entry that is current in one of the
    readings can count again. Refuses while a note cannot be read.
    """
    if result.manifest_reviews:
        raise ValueError("Some rows wait for an identity decision, so their decisions only look stale; decide first")
    profile = result.profile
    settings = {"include_source_tag": profile.include_source_tag, "nominal": profile.nominal}
    verbs = prepare_principal_part_export(
        result.source_path,
        profile.model_copy(update=dict.fromkeys(settings)),
        profile_path=result.profile_path,
        read_review_sidecar=False,
        require_checkpoint=False,
    )
    unreadable = [
        f"{skip.source_location} ({skip.code})" for skip in verbs.generation.skips if skip.code in _UNREADABLE
    ]
    if unreadable:
        raise ValueError(
            "Some notes cannot be read, so their decisions only look stale; "
            f"repair them in the source first: {', '.join(unreadable)}"
        )

    def restored(claims: Sequence[BoundClaim]) -> tuple[BoundClaim, ...]:
        # Fingerprints of v0.5.0 can contain the tag, so the claims keep the settings of the profile.
        return tuple(
            replace(b, claim=replace(b.claim, profile=b.claim.profile.model_copy(update=settings))) for b in claims
        )

    states = (principal_review(result), principal_review(verbs), nominal_readings(verbs))
    return tuple(replace(s, bases=restored(s.bases), refused=restored(s.refused)) for s in states)


def _claim(entry: ListedEntry) -> tuple[str | None, ...]:
    return entry.identity, entry.role, entry.kind


def list_entries(sidecar: DeckSidecar, states: Sequence[ReviewState]) -> tuple[ListedEntry, ...]:
    """Every entry that is stale in all readings, or that shares its claim with another one."""
    resolutions = [resolve_decisions(state.bases, sidecar, state.refused) for state in states]
    stale = set.intersection(*({d.item for d in r.diagnostics if d.code == "stale"} for r in resolutions))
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
                identity=bound.identity if bound else None,
                form=bound.claim.candidate_text if bound else None,
                role=bound.feature if bound else None,
                kind=bound.claim.kind if bound else None,
                note=_NOTES[note],
            )
        )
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
        kept = {_claim(entry) for entry in listed if entry.position not in chosen}
        if any(entry.why == "duplicate" and _claim(entry) not in kept for entry in chosen.values()):
            raise ValueError("One entry of each claim must stay; name fewer of its duplicates")
        if payload is None or not chosen:
            return Archived(listed, (), None)
        if input_digests(inputs) != inputs:
            raise ValueError("The deck or its profile has changed meanwhile; run the command again")
        digest = hashlib.sha256(payload).hexdigest()
        previous = PreviousFile(name=f"{path.name}.{digest}.json", sha256=digest)
        atomic_replace(path.with_name(previous.name), payload)
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        entries = tuple(chosen[position] for position in sorted(chosen))
        moved = (ArchivedDecision(entry=sidecar.decisions[e.position], archived_at=now, reason=e.why) for e in entries)
        earlier = sidecar.archived if isinstance(sidecar, ArchivedSidecar) else ()
        updated = ArchivedSidecar(
            decisions=tuple(entry for i, entry in enumerate(sidecar.decisions) if i not in chosen),
            archived=(*earlier, *moved),
            previous_file=previous,
        )
        write_sidecar(path, updated, held)
        return Archived(listed, entries, previous)
