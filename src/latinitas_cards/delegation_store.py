"""Files of delegated review: mandates, packaged policies and decision records.

Loading separates what is readable from what is damaged and never drops a damaged file
silently, because it might be a revocation, an objection or a refusal. Nothing here is
ever changed or deleted; a missing file cannot be detected.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from . import delegated_rules
from .acceptance import load_acceptance
from .acceptance_records import Acceptance, Record, canonical, decode_json, digest
from .authored_notes import AUTHORED_NOTE_TYPES
from .delegated_export import DecisionOrigin
from .delegated_rules import Authority, Card, Stored, card_code, record_code
from .delegation_records import (
    ACCEPTED_REASON,
    ORIGIN,
    AuthoredFile,
    CheckingPolicy,
    Criterion,
    DelegatedAcceptance,
    DelegationError,
    Mandate,
    NamedText,
    PolicyReference,
    Revocation,
    ScopeEntry,
    SubmissionItem,
    instant,
)
from .export_receipts import AnyExportReceipt
from .pipeline_batches import _atomic
from .pipeline_profile import RECIPES
from .state_files import DEFAULT_DIRECTORY

POLICIES = Path(__file__).parent / "delegated_policies"
UNREADABLE = (OSError, ValueError, TypeError, RecursionError)
_RECIPES: dict[str, tuple[str, ...]] = {
    "pipeline": tuple(RECIPES),
    "authored": tuple(f"authored/{kind}" for kind in AUTHORED_NOTE_TYPES),
}
# The material of curated cards, not a recipe. A mandate may name it; those cards need a person all the same.
_CURATED = "curated/1"


class PackagedReference(Record):
    name: str
    file: str


class PackagedPolicy(Record):
    criteria: tuple[Criterion, ...]
    references: tuple[PackagedReference, ...]


@lru_cache(maxsize=1)
def _rules_sha256() -> str:
    return hashlib.sha256(Path(delegated_rules.__file__).read_bytes()).hexdigest()


def load_policy(recipe: str) -> tuple[CheckingPolicy, tuple[NamedText, ...]]:
    """One recipe's packaged policy and reference texts; no option replaces them.

    An unknown recipe gets a policy without criteria, which accepts nothing. Its record can
    then still be stored with every objection in it.
    """
    path = next((p for p in POLICIES.glob("*.json") if p.stem == recipe.replace("/", "-")), None)
    packaged = PackagedPolicy.read_json(path.read_bytes()) if path else PackagedPolicy(criteria=(), references=())
    texts = tuple(
        NamedText(name=r.name, text=(POLICIES / "references" / r.file).read_bytes().decode("utf-8"))
        for r in packaged.references
    )
    return CheckingPolicy(
        recipe=recipe,
        criteria=packaged.criteria,
        references=tuple(
            PolicyReference(name=t.name, sha256=hashlib.sha256(t.text.encode("utf-8")).hexdigest()) for t in texts
        ),
        rules_sha256=_rules_sha256(),
    ), texts


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def produced_by() -> str:
    return "latinitas-cards " + version("latinitas-cards")


def default_directory(beside: Path) -> Path:
    """The delegation directory next to a pipeline profile or an authored input file."""
    return beside.resolve().parent.joinpath(*DEFAULT_DIRECTORY)


@contextmanager
def locked(directory: Path) -> Iterator[None]:
    """Hold one directory while its records are read and written."""
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _write(path: Path, record: Record) -> Path:
    # Written beside the target and renamed, so an interrupted write never leaves a damaged record.
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(record)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"immutable record conflict: {path}")
    else:
        _atomic(path, data)
    return path


@dataclass(frozen=True)
class DelegationStore:
    directory: Path
    mandates: dict[str, Mandate]
    revocations: tuple[Revocation, ...]
    damaged: tuple[str, ...]

    def authority(self, now: str) -> Authority:
        return Authority(self.mandates, self.revocations, bool(self.damaged), now)

    def require_intact(self) -> None:
        if self.damaged:
            raise DelegationError(
                "delegation_store_damaged",
                f"unreadable files in {self.directory}: {', '.join(self.damaged)}. Restore them from a backup; "
                "a deleted file might have been a revocation, and the tool cannot notice that.",
            )

    def save(self, record: Mandate | Revocation) -> Path:
        if isinstance(record, Mandate):
            return _write(self.directory / "mandates" / f"{record.mandate_id}.json", record)
        return _write(self.directory / "revocations" / f"{record.revocation_id}.json", record)


def load_store(directory: Path) -> DelegationStore:
    mandates: dict[str, Mandate] = {}
    revocations: dict[str, Revocation] = {}
    damaged: list[str] = []

    def files(folder: Path) -> Sequence[Path]:
        try:
            return sorted(p for p in folder.iterdir() if p.suffix == ".json")
        except FileNotFoundError:
            # A dangling link is not an empty folder.
            if os.path.lexists(folder) or os.path.lexists(directory) and not directory.is_dir():
                damaged.append(str(folder))
        except OSError:
            damaged.append(str(folder))
        return ()

    for path in files(directory / "mandates"):
        try:
            mandate = Mandate.read_json(path.read_bytes())
            mandates[mandate.mandate_id] = mandate
        except UNREADABLE:
            damaged.append(str(path))
    for path in files(directory / "revocations"):
        try:
            revocation = Revocation.read_json(path.read_bytes())
            revocations[revocation.revocation_id] = revocation
        except UNREADABLE:
            damaged.append(str(path))
    return DelegationStore(directory, mandates, tuple(revocations.values()), tuple(damaged))


def read_scope(data: bytes) -> tuple[ScopeEntry, ...]:
    """The scope of a new mandate. Stored mandates are not read here, so an unknown recipe in them stays readable."""
    try:
        raw = decode_json(data)
    except RecursionError:
        raise ValueError("scope is nested too deeply") from None
    if not isinstance(raw, list) or not raw:
        raise ValueError("scope must be a JSON array with at least one entry")
    entries = tuple(ScopeEntry.read_json(canonical(entry)) for entry in raw)
    for entry in entries:
        if (entry.inventory.kind == "authored-file") != (entry.input_kind == "authored"):
            raise ValueError(f"inventory {entry.inventory.kind} does not fit input_kind {entry.input_kind}")
        if isinstance(entry.inventory, AuthoredFile) and Path(entry.inventory.path).is_absolute():
            raise ValueError("path must be relative to the delegation directory, such as ../../notes.jsonl")
        valid = _RECIPES[entry.input_kind]
        if unknown := [recipe for recipe in entry.recipes if recipe not in (*valid, _CURATED)]:
            raise ValueError(
                f"no {entry.input_kind} card has the recipe {', '.join(map(repr, unknown))}; choose from "
                f"{', '.join(valid)}"
            )
    return entries


@dataclass(frozen=True)
class UnreadableDecision:
    path: Path
    origin: DecisionOrigin

    @property
    def decision_id(self) -> str | None:
        return self.path.stem.removeprefix("delegated-") if self.origin == ORIGIN else None


@dataclass(frozen=True)
class DecisionFolder:
    """All decision files of one note and card key, whatever its wording was."""

    path: Path
    records: tuple[DelegatedAcceptance, ...]
    humans: tuple[Acceptance, ...]
    unreadable: tuple[UnreadableDecision, ...]

    @property
    def stored(self) -> Stored:
        # A damaged automatic decision could be neither an objection nor a refusal.
        return Stored(self.records, self.humans, any(u.origin != "automatic" for u in self.unreadable))

    @property
    def uses_delegation(self) -> bool:
        return bool(self.records) or any(u.origin == ORIGIN for u in self.unreadable)


def card_folder_name(note_id: str, card_key: str) -> str:
    return digest({"note": note_id, "card": card_key})


def load_folder(path: Path) -> DecisionFolder:
    records: list[DelegatedAcceptance] = []
    humans: list[Acceptance] = []
    unreadable: list[UnreadableDecision] = []
    try:
        files = sorted(p for p in path.iterdir() if p.suffix == ".json")
    except OSError as error:
        # Only a folder that does not exist is empty; any other might hold a refusal or an objection.
        # Below a dangling link, every folder seems not to exist.
        missing = isinstance(error, FileNotFoundError) and not os.path.lexists(path)
        if missing and (path.parent.is_dir() or not os.path.lexists(path.parent)):
            return DecisionFolder(path, (), (), ())
        return DecisionFolder(path, (), (), (UnreadableDecision(path, "human"), UnreadableDecision(path, ORIGIN)))
    for file in files:
        origin: DecisionOrigin = "automatic"
        if file.name.startswith("delegated-"):
            origin = "agent-delegated"
        elif file.name.startswith("review-") or file.name == "unanalysed.json":
            origin = "human"
        try:
            if origin == ORIGIN:
                record = DelegatedAcceptance.read_json(file.read_bytes())
                card = card_folder_name(record.projection.note_id, record.projection.card_key)
                # A renamed or misplaced record would be missing where its card and its receipt look for it.
                if file.stem != f"delegated-{record.decision_id}" or card != path.name:
                    raise ValueError("record belongs to another file or card")
                records.append(record)
            else:
                decision = load_acceptance(file)
                if decision.origin == "human":
                    instant(decision.created_at)
                    humans.append(decision)
        except UNREADABLE:
            unreadable.append(UnreadableDecision(file, origin))
    return DecisionFolder(path, tuple(records), tuple(humans), tuple(unreadable))


def read_submission(data: bytes, input_kind: str, now: str) -> tuple[SubmissionItem, ...]:
    """Read a whole submission file or refuse all of it; nothing is stored from an invalid file."""
    try:
        raw = decode_json(data)
        if not isinstance(raw, list) or not raw:
            raise ValueError("a submission is a JSON array with one object per card")
        items = tuple(SubmissionItem.read_json(canonical(item)) for item in raw)
        cards = {(i.projection.note_id, i.projection.card_key) for i in items}
        if len(cards) != len(items):
            raise ValueError("the same note and card key occurs twice")
        for item in items:
            if item.projection.input_kind != input_kind:
                raise ValueError(f"this command records only {input_kind} cards")
            if bool(item.excerpts) != (input_kind == "authored"):
                raise ValueError("excerpts are required for an authored card and empty for a pipeline card")
            times = [item.author.completed_at, *(r.completed_at for r in item.reviews)]
            times += [r.withdrawal.withdrawn_at for r in item.resolutions if r.withdrawal is not None]
            if any(instant(time) > instant(now) for time in times):
                raise ValueError("completed_at or withdrawn_at is later than now")
    except (ValueError, TypeError, RecursionError) as error:
        raise DelegationError("submission_invalid", f"nothing was stored: {error}") from None
    return items


def next_time(records: Sequence[Acceptance | DelegatedAcceptance | AnyExportReceipt], now: str) -> str:
    """`now`, or a time later than every given record if the clock was set back."""
    newest = max((instant(r.created_at) for r in records), default=None)
    if newest is None or instant(now) > newest:
        return now
    later = newest[0] + timedelta(microseconds=int(newest[1] * 1_000_000) + 1)
    return later.isoformat() + "Z"


def refused_code(card: Card, stored: Stored, authority: Authority) -> str:
    """Why a card that the learner refuses in the input itself is withheld; only a card code comes first."""
    return card_code(card, stored, authority) or "human_refused"


def decide(
    item: SubmissionItem,
    card: Card | None,
    folder: DecisionFolder,
    authority: Authority,
    *,
    run_id: str,
    mandate_id: str,
    policy_sha256: str,
    reauthorized_from: str | None = None,
    refused: bool = False,
) -> DelegatedAcceptance:
    """Build the record that would be stored now, with the state that today's rules give it.

    `refused` says that the learner refuses this card without a stored human decision.
    """

    def record(state: str, reason: str) -> DelegatedAcceptance:
        return DelegatedAcceptance.create(
            **item.model_dump(mode="json", include=set(SubmissionItem.model_fields)),
            run_id=run_id,
            state=state,
            reason=reason,
            policy_sha256=policy_sha256,
            mandate_id=mandate_id,
            reauthorized_from=reauthorized_from,
            produced_by=produced_by(),
            created_at=next_time(folder.records, authority.now),
        )

    accepted = record("accepted", ACCEPTED_REASON)
    if card is None:
        code: str | None = "projection_changed"
    elif refused:
        code = refused_code(card, folder.stored, authority)
    else:
        code = card_code(card, folder.stored, authority) or record_code(accepted, card, folder.stored, authority)
    return accepted if code is None else record("withheld", code)


def save_decision(folder: DecisionFolder, record: DelegatedAcceptance) -> Path:
    """Call inside `locked(folder.path)`, with the folder loaded under the same lock."""
    return _write(folder.path / f"delegated-{record.decision_id}.json", record)
