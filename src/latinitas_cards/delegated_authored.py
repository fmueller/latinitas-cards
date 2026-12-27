"""Delegated agent review of authored cards: requests, records, preview and export with receipts.

Reviews and receipts are in `<input>.latinitas-review/`. The rules, records and checks are those
of pipeline cards. Plain `authored` commands never reach this module, so a structural export
neither needs nor grants acceptance. Nothing here contacts a model or Anki.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Literal

from . import delegated_rules as rules
from .acceptance_records import Assertion, canonical, decode_json, digest
from .authored_export import csv_payloads
from .authored_identity import IdentifiedAuthoredItem, reconcile_authored_import
from .authored_import import AuthoredImportError, AuthoredImportResult, load_authored_import
from .authored_notes import AUTHORED_NOTE_SCHEMA_VERSION, AUTHORED_NOTE_TYPES
from .authored_preview import AuthoredCardPreview, AuthoredFilters, render_authored_card
from .claim_review import ClaimKind
from .delegated_export import DELEGATED_TAG, DamagedDecision, ExportState, delegated_cards
from .delegated_pipeline import (
    LIMITS,
    NOTICES,
    RunDelegation,
    card_report,
    damaged_decisions,
    delegated_cause,
    folder_names,
    reauthorize_folders,
    review_input,
    store_items,
    stored_report,
    stored_state,
    usable_family,
)
from .delegation_records import (
    ORIGIN,
    AuthoredFile,
    DelegatedAcceptance,
    DelegationError,
    Evidence,
    NamedText,
    Projection,
    SubmissionItem,
    instant,
)
from .delegation_store import (
    DEFAULT_DIRECTORY,
    UNREADABLE,
    DelegationStore,
    card_folder_name,
    default_directory,
    load_folder,
    load_policy,
    load_store,
    locked,
    next_time,
    read_submission,
    refused_code,
    utc_now,
)
from .export_receipts import (
    IMPORT_ACTION,
    Assessment,
    ExportCardV2,
    ExportFile,
    ExportReceiptV2,
    Handoff,
    as_v2,
    invalidated_cards,
    read_receipt,
)
from .pipeline_batches import CardRef
from .preview_export import commit_csv_artifacts
from .source_streams import leads_to_streams

REVIEW_SUFFIX = ".latinitas-review"
MATERIAL = "authored/1"
AUTHORED_LIMITS = (*LIMITS, "The tool cannot check that a supplied excerpt really comes from the source it names.")
# Any field that is not a translation is a label; only a translation has a selected sense.
TRANSLATIONS = frozenset({"meaning", "translation"})
LANGUAGES = ("de", "en")
# The learner's refusal has no stored decision that a report could name.
SKIPPED = {"decision_id": None, "reviewer": None, "reason": "status is skip"}


@dataclass(frozen=True)
class AuthoredRun(RunDelegation):
    """One reading of everything stored for one authored file."""

    # Receipts of another directory, for example after the file was moved together with its reviews.
    foreign_receipts: tuple[str, ...] = ()
    # Receipts without a successor; more than one means that two histories were mixed.
    newest_receipts: tuple[str, ...] = ()


@dataclass(frozen=True)
class AuthoredCard:
    """One current card and what the rules say about it today."""

    note: IdentifiedAuthoredItem
    namespace: str
    rendered: AuthoredCardPreview
    facts: rules.Card
    verdict: rules.Verdict
    # Why a skipped item is withheld; None for an included one.
    refusal: str | None

    @property
    def ref(self) -> CardRef:
        return CardRef(note_id=self.note.latinitas_id, card_key=card_key(self.note.item.kind))

    @property
    def folder_name(self) -> str:
        return card_folder_name(self.ref.note_id, self.ref.card_key)

    @property
    def decision(self) -> DelegatedAcceptance | None:
        return None if self.refusal else self.verdict.decision

    @property
    def reason(self) -> str:
        return self.refusal or self.verdict.reason

    @cached_property
    def assertion_ids(self) -> tuple[str, ...]:
        return tuple(a.id for a in self.facts.project(()).assertions)

    @cached_property
    def export_card(self) -> ExportCardV2 | None:
        if self.decision is None:
            return None
        return ExportCardV2(
            note_id=self.ref.note_id,
            card_key=self.ref.card_key,
            decision_ids=(self.decision.decision_id,),
            assertion_ids=self.assertion_ids,
            rendered_sha256=self.rendered_sha256,
            acceptance=ORIGIN,
            owned_fields=tuple(f.name for f in AUTHORED_NOTE_TYPES[self.note.item.kind].fields if f.exported),
            owned_tags=(DELEGATED_TAG,),
            mandate_id=self.decision.mandate_id,
        )

    @property
    def rendered_sha256(self) -> str:
        return digest((self.rendered.front, self.rendered.back))


def card_key(kind: str) -> str:
    return f"{AUTHORED_NOTE_SCHEMA_VERSION}:{kind}"


def review_directory(path: Path) -> Path:
    """Beside the real file, so that a link to it reaches the same decisions and objections."""
    return Path(f"{path.resolve()}{REVIEW_SUFFIX}")


# Reading ---------------------------------------------------------------------------------------------


def _read_receipts(root: Path, run_id: str) -> tuple[tuple[ExportReceiptV2, ...], dict[str, tuple[str, ...]]]:
    """The receipts of this run, oldest first, and by kind what is wrong with the folder."""
    folder = root / "receipts"
    receipts: dict[str, ExportReceiptV2] = {}
    unreadable, foreign = [], []
    try:
        with os.scandir(folder) as entries:
            files = sorted(Path(e.path) for e in entries if e.name.endswith(".json"))
    except OSError as error:
        files = []
        # Only a folder that does not exist is empty; a dangling link or a file in its place is not.
        if not isinstance(error, FileNotFoundError) or os.path.lexists(folder):
            unreadable.append(str(folder))
    for file in files:
        try:
            receipt = read_receipt(decode_json(file.read_bytes()))
            instant(receipt.created_at)
            if not isinstance(receipt, ExportReceiptV2) or file.stem != receipt.receipt_id:
                raise ValueError("not a receipt of this folder")
        except UNREADABLE:
            unreadable.append(str(file))
            continue
        if receipt.run_id == run_id:
            receipts[receipt.receipt_id] = receipt
        else:
            foreign.append(str(file))
    named = {r.previous_receipt_id for r in receipts.values() if r.previous_receipt_id is not None}
    lost = [] if unreadable else [f"{folder / name}.json (missing)" for name in sorted(named - set(receipts))]
    return tuple(sorted(receipts.values(), key=lambda r: instant(r.created_at))), {
        "unreadable_receipts": (*unreadable, *lost),
        "foreign_receipts": tuple(foreign),
        "newest_receipts": tuple(sorted(set(receipts) - named)),
    }


def open_authored(path: Path, delegation: Path | None = None) -> AuthoredRun:
    root = review_directory(path)
    run_id = digest(str(root.resolve()))
    store = load_store(delegation or default_directory(path))
    receipts: tuple[ExportReceiptV2, ...] = ()
    problems: dict[str, tuple[str, ...]] = {}
    names: list[str] = []
    # Below a dangling link or a file, every folder seems not to exist.
    unlisted: tuple[str, ...] = (str(root),)
    if root.is_dir() or not os.path.lexists(root):
        receipts, problems = _read_receipts(root, run_id)
        names, unlisted = folder_names(root, receipts)
    return AuthoredRun(
        root=root,
        run_id=run_id,
        store=store,
        authority=store.authority(utc_now()),
        folders={name: load_folder(root / "decisions" / name) for name in names},
        receipts=receipts,
        unlisted=unlisted,
        **problems,
    )


def _load_items(path: Path) -> AuthoredImportResult:
    """The whole file or a refusal; `unsupported_input` names another version or kind."""
    try:
        loaded = load_authored_import(path)
    except RecursionError:
        raise ValueError(f"{path}: a line is nested too deeply") from None
    unsupported = tuple(e for e in loaded.errors if e.field == "kind" or e.field.split(".")[-1] == "schema_version")
    if unsupported:
        raise DelegationError("unsupported_input", str(AuthoredImportError(unsupported)))
    loaded.require_valid()
    return loaded


def _covered_paths(store: DelegationStore, source: Path) -> tuple[str, ...]:
    """Every inventory path in the mandates that leads from the delegation directory to this file."""
    paths = {
        e.inventory.path for m in store.mandates.values() for e in m.scope if isinstance(e.inventory, AuthoredFile)
    }

    def leads_here(path: str) -> bool:
        try:
            # An absolute path would still name the old file from a copy of the directory.
            return not Path(path).is_absolute() and (store.directory / path).resolve() == source
        except (OSError, ValueError, RuntimeError):
            return False

    return tuple(sorted(path for path in paths if leads_here(path)))


def _facts(source: rules.SourceFacts, note: IdentifiedAuthoredItem, card: AuthoredCardPreview) -> rules.Card:
    item, schema = note.item, AUTHORED_NOTE_TYPES[note.item.kind]
    recipe = f"authored/{item.kind}"
    language = item.language_tag.split("-")[0].lower()
    cited = item.provenance.reference
    reference = cited if cited and cited.strip() else item.provenance.section
    values = {name: getattr(item, name) for _, name in schema.content_fields}

    def kind(name: str) -> ClaimKind:
        return "translation" if name in TRANSLATIONS else "label"

    def project(excerpts: tuple[NamedText, ...]) -> Projection:
        # A stored record can hold repeated or blank excerpts. It must stay readable, because it may hold an objection.
        usable = (e for e in excerpts if e.name.strip() and e.text.strip())
        evidence = tuple(dict.fromkeys(Evidence(e.name, reference, "1", e.text) for e in usable))
        fields: dict[str, object] = {
            "input_kind": "authored",
            "note_id": note.latinitas_id,
            "card_key": card_key(item.kind),
            "recipe": recipe,
            "material": MATERIAL,
            "language": language,
            "source_scope": source.namespace,
            "source_identity": item.key,
            "source_sha256": digest(
                {"namespace": source.namespace, "provenance": item.provenance, "material": excerpts}
            ),
            "content_sha256": digest(item),
            "task_sha256": digest({"recipe": recipe, "schema_version": item.schema_version}),
            "note_mapping_sha256": digest({"note_type": schema.name, "fields": schema.field_names}),
            "prompt": card.front,
            "answer": card.back,
            "assertions": tuple(
                Assertion(
                    id=name,
                    kind=kind(name),
                    value=values[name],
                    selected_sense="authored" if name in TRANSLATIONS else None,
                    alternatives=(),
                    evidence=evidence,
                )
                for name in sorted(values)
                # A blank optional field states nothing; the content digest still covers it.
                if values[name] and values[name].strip()
            ),
        }
        # No record can hold another language, so every stored review of this card is `projection_changed`.
        return Projection.model_validate(fields) if language in LANGUAGES else Projection.model_construct(**fields)  # type: ignore[arg-type]

    policy, references = load_policy(recipe)
    return rules.Card(source=source, project=project, policy=policy, references=references)


def _cards(run: RunDelegation, path: Path, namespace: str) -> tuple[AuthoredCard, ...]:
    """Every card of the file, also skipped ones, before any filter applies."""
    source = path.resolve()
    loaded = _load_items(source)
    file_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    paths = _covered_paths(run.store, source)
    exported = {i for c in delegated_cards(run.receipts) for i in c.decision_ids}
    # Another namespace gives other note IDs, so its exported cards would otherwise look removed.
    others = {
        r.projection.source_scope for f in run.folders.values() for r in f.records if r.decision_id in exported
    } - {namespace}
    result = []
    for name in (namespace, *sorted(others)):
        for note in reconcile_authored_import(name, loaded).require_valid():
            facts_source = rules.SourceFacts(
                run_id=run.run_id,
                source_type="authored",
                file_sha256=file_sha256,
                namespace=name,
                paths=paths,
                item_tags=note.item.tags,
            )
            rendered = render_authored_card(note)
            facts = _facts(facts_source, note, rendered)
            key = card_key(note.item.kind)
            stored = run.folder(note.latinitas_id, key).stored
            verdict = rules.assess(facts, stored, run.authority, exported=run.exported_decision(note.latinitas_id, key))
            # Setting `status` to `skip` is how a learner refuses an authored card.
            refusal = refused_code(facts, stored, run.authority) if note.item.status == "skip" else None
            result.append(AuthoredCard(note, name, rendered, facts, verdict, refusal))
    return tuple(result)


def _find(cards: Sequence[AuthoredCard], namespace: str, note_id: str, key: str) -> AuthoredCard | None:
    ref = CardRef(note_id=note_id, card_key=key)
    return next((c for c in cards if c.namespace == namespace and c.ref == ref), None)


# Review ----------------------------------------------------------------------------------------------


def read_material(data: bytes) -> tuple[NamedText, ...]:
    try:
        raw = decode_json(data)
        if not isinstance(raw, list) or not raw:
            raise ValueError("a JSON array with at least one {name, text} is required")
        excerpts = tuple(NamedText.read_json(canonical(entry)) for entry in raw)
        if not all(e.name.strip() and e.text.strip() for e in excerpts):
            raise ValueError("an excerpt needs a name and a text")
        return excerpts
    except (ValueError, TypeError, RecursionError) as error:
        raise DelegationError("material_invalid", str(error)) from None


def review_request(
    path: Path, namespace: str, note_id: str, key: str, stage: Literal["blind", "escalation"], material: Path
) -> dict[str, object]:
    """Print the exact input of one reviewer; it records nothing."""
    excerpts = read_material(material.read_bytes())
    run = open_authored(path)
    if stage == "escalation" and os.path.lexists(run.root) and not run.root.is_dir():
        # Below a dangling link, a card with objections would look like one without any.
        raise DelegationError("digest_mismatch", f"{run.root} is not a directory; restore it")
    card = _find(_cards(run, path, namespace), namespace, note_id, key)
    if card is None:
        raise ValueError("unknown_card: not a current card of this file and namespace")
    if card.note.item.status == "skip":
        raise DelegationError("human_refused", "the item has status skip; set it to include before a review")
    language = card.note.item.language_tag
    if card.facts.project(()).language not in LANGUAGES:
        raise DelegationError("unsupported_input", f"language_tag {language} is not supported; use de or en")
    return review_input(run, card.facts, excerpts, stage)


def record_delegated(
    path: Path, namespace: str, *, mandate_id: str, submission: Path, delegation: Path | None = None
) -> dict[str, object]:
    """Store every record of a valid submission, also refused ones, and decide each card separately."""
    if re.fullmatch(r"[0-9a-f]{64}", mandate_id) is None:
        raise ValueError("nothing was stored: --mandate must be a mandate ID of 64 hexadecimal digits")
    if not namespace.strip():
        raise ValueError("nothing was stored: --namespace must not be empty")
    root = review_directory(path)
    if not path.is_file() and not os.path.lexists(root):
        if path.is_symlink():
            # Reviews beside the link may be older ones, so storing there could hide an objection.
            raise ValueError(
                f"nothing was stored: {path} is a link, and {path.resolve()} does not exist or is not a file. Restore "
                "that file or, if the link took the place of the reviewed file, remove the link. Then record again"
            )
        raise ValueError(f"nothing was stored: {path} does not exist or is not a file")
    if os.path.lexists(root) and not root.is_dir():
        raise DelegationError("digest_mismatch", f"nothing was stored: {root} is not a directory; restore it")
    items = read_submission(submission.read_bytes(), "authored", utc_now())
    with locked(root):
        run = open_authored(path, delegation)
        unavailable = None
        try:
            cards = _cards(run, path, namespace)
        except (OSError, ValueError) as error:
            # A late objection must not be lost because the file changed or cannot be read meanwhile.
            unavailable, cards = str(error), ()

        def facts_of(item: SubmissionItem) -> rules.Card | None:
            projection = item.projection
            if projection.material == "curated/1":
                # Let the rules refuse it as a curated card, whichever file it claims to come from.
                policy, references = load_policy(projection.recipe)
                claimed = rules.SourceFacts(run_id=run.run_id, source_type="authored", file_sha256="")
                return rules.Card(claimed, lambda _: projection, policy, references)
            card = _find(cards, namespace, projection.note_id, projection.card_key)
            return None if card is None else card.facts

        return {
            **store_items(run, items, mandate_id, facts_of, {c.folder_name for c in cards if c.refusal}),
            "review_directory": str(root),
            "current_cards_unavailable": unavailable,
            "limits": list(AUTHORED_LIMITS),
            "applied_to_anki": False,
        }


def reauthorize(path: Path, namespace: str, *, mandate_id: str, delegation: Path | None = None) -> dict[str, object]:
    """Copy each card's oldest accepted record that qualifies under a new mandate; no review is repeated."""
    root = review_directory(path)
    if not root.is_dir():
        raise ValueError(f"no reviews to reuse: {root} is not a directory")
    with locked(root):
        run = open_authored(path, delegation)
        family = usable_family(run, mandate_id)
        cards = {c.folder_name: c for c in _cards(run, path, namespace) if c.namespace == namespace}
        facts = {name: c.facts for name, c in cards.items()}
        refused = {name for name, c in cards.items() if c.refusal}
        folders = {
            name: folder
            for name, folder in run.folders.items()
            if not folder.records or any(r.projection.source_scope == namespace for r in folder.records)
        }
        return {
            **reauthorize_folders(run, mandate_id, family, folders, facts.get, refused),
            "limits": list(AUTHORED_LIMITS),
            "applied_to_anki": False,
        }


# Today's state ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Refusal:
    code: str
    causes: tuple[str, ...]
    text: str

    def error(self) -> ValueError:
        # The two receipt problems have no code in the contract.
        return (
            ValueError(self.text) if self.code.startswith("export_receipt") else DelegationError(self.code, self.text)
        )


def _refusal(run: AuthoredRun, state: ExportState) -> Refusal | None:
    """Why nothing may be exported now. A receipt written meanwhile would keep a false manual action."""
    steps = {
        "export_receipt_unreadable": "These export receipts cannot be read. Restore them from a backup.",
        "run_mismatch": "These receipts belong to another directory, so the file was moved or copied together with its "
        "reviews. Move both back, or rename the review directory to start again without its reviews, objections and "
        "manual actions.",
        "export_receipt_conflict": "There are two newest receipts, so two histories were mixed. Restore the receipts "
        "directory from before that.",
        "digest_mismatch": "Restore the named files or folders from a backup, or the permissions of a named folder.",
        "delegation_store_damaged": "Restore the named files from a backup.",
        "mandate_missing": "Name the directory that contains these mandates with --delegation, or restore them. If "
        "they are in several directories, copy the files of mandates/ and of revocations/ into one of them; without "
        "the revocations a revoked card could be accepted again.",
        "mandate_conflict": "These mandates were extended twice, for example because two copies of the directory were "
        "merged. Restore the directory from before the merge.",
    }
    code, causes = state.code, state.causes
    if run.unreadable_receipts:
        code, causes = "export_receipt_unreadable", run.unreadable_receipts
    elif run.foreign_receipts:
        code, causes = "run_mismatch", run.foreign_receipts
    elif len(run.newest_receipts) > 1:
        code, causes = "export_receipt_conflict", run.newest_receipts
    if code is None:
        return None
    return Refusal(
        code,
        causes,
        f"nothing was exported and no receipt was written. {steps[code]} Cause: {', '.join(causes)}. "
        f"Delegation directory: {run.store.directory}. Do not delete a damaged file: that can bring back a revoked "
        "card or lose an objection, and the tool cannot notice it.",
    )


def _settled(
    run: AuthoredRun, cards: Sequence[AuthoredCard], state: ExportState, damaged: Sequence[DamagedDecision]
) -> tuple[dict[CardRef, Assessment], frozenset[CardRef]]:
    """Every current or exported card as an export would commit to it, and those that only damage changed."""
    by_ref = {c.ref: c for c in cards}
    current = {ref: Assessment(c.export_card, c.reason) for ref, c in by_ref.items()}
    # Earlier versions of a card already have their action in the receipt that holds the newer one.
    newest = {CardRef(note_id=old.note_id, card_key=old.card_key): as_v2(old) for r in run.receipts for old in r.cards}
    for ref in newest.keys() - current.keys():
        current[ref] = Assessment(None, "projection_changed")
    if state.code is None:
        return current, frozenset()

    undetermined = set()
    for ref, old in newest.items():
        now, card = current[ref], by_ref.get(ref)
        if now.card is not None and as_v2(now.card) == old:
            continue
        folder = run.folder(ref.note_id, ref.card_key)
        if card is None:
            # Without the record, the namespace of the card is unknown, and it might still exist there.
            known = any(r.decision_id in old.decision_ids for r in folder.records)
            revoked = old.mandate_id is not None and rules.is_revoked(old.mandate_id, run.authority)
            cause = "mandate_revoked" if revoked else None
            if known:
                cause = now.reason
        elif card.refusal:
            # No repair lifts the learner's refusal.
            stored, authority = replace(folder.stored, damaged=False), replace(run.authority, damaged=False)
            cause = refused_code(card.facts, stored, authority)
        else:
            own = [d for d in damaged if folder.path in (Path(d.file), Path(d.file).parent)]
            reworded = (card.rendered_sha256, card.assertion_ids) != (old.rendered_sha256, old.assertion_ids)
            cause = delegated_cause(run, card.facts, old, now, own, reworded=reworded)
        if cause is None:
            undetermined.add(ref)
        elif now.card is None:
            current[ref] = Assessment(None, cause)
    return current, frozenset(undetermined)


@dataclass(frozen=True)
class Today:
    """Everything that preview and export need, from one reading of all files."""

    run: AuthoredRun
    cards: tuple[AuthoredCard, ...]
    state: ExportState
    refusal: Refusal | None
    actions: tuple[Handoff, ...]
    undetermined: tuple[CardRef, ...]


def _today(path: Path, namespace: str, delegation: Path | None) -> Today:
    run = open_authored(path, delegation)
    cards = _cards(run, path, namespace)
    damaged = damaged_decisions(run, {c.ref: None if c.decision is None else ORIGIN for c in cards})
    state = stored_state(run, damaged)
    current, undetermined = _settled(run, cards, state, damaged)
    return Today(
        run,
        tuple(c for c in cards if c.namespace == namespace),
        state,
        _refusal(run, state),
        invalidated_cards(run.receipts, current, undetermined),
        tuple(sorted(undetermined, key=lambda r: (r.note_id, r.card_key))),
    )


def _incomplete_actions(run: AuthoredRun) -> dict[str, object] | None:
    """Only receipts name the exported cards, so without them an empty list does not mean that nothing is to do."""
    causes = [*run.unreadable_receipts, *run.foreign_receipts]
    if str(run.root) in run.unlisted:
        causes.append(str(run.root))
    if not causes:
        return None
    return {
        "causes": causes,
        "next_step": "Exported cards can be missing from manual_actions and undetermined, also cards whose mandate "
        "was revoked. Follow export_refused, then repeat this command to see every manual action.",
    }


def _report(today: Today) -> dict[str, object]:
    refusal = today.refusal
    return {
        "review_directory": str(today.run.root),
        "manual_actions_incomplete": _incomplete_actions(today.run),
        "manual_actions": [a.model_dump(mode="json") for a in today.actions],
        "undetermined": [ref.model_dump() for ref in today.undetermined],
        "delegation": {
            "directory": str(today.run.store.directory),
            "notice": NOTICES["en"],
            "limits": list(AUTHORED_LIMITS),
            "export_refused": None
            if refusal is None
            else {"code": refusal.code, "causes": list(refusal.causes), "next_step": refusal.text},
            **stored_report(today.run, today.state),
        },
        "application": {"state": "not_applied", "resolution": "manual", "required_action": IMPORT_ACTION},
        "applied_to_anki": False,
    }


def _row(run: AuthoredRun, card: AuthoredCard) -> dict[str, object]:
    hidden = ("delegated_state", "delegated_reason")
    report = card_report(run, card.ref.note_id, card.ref.card_key, card.verdict)
    return {
        "key": card.note.item.key,
        "recipe": f"authored/{card.note.item.kind}",
        "language_tag": card.note.item.language_tag,
        "language_supported": card.facts.project(()).language in LANGUAGES,
        "prompt": card.rendered.front,
        "answer": card.rendered.back,
        "state": "withheld" if card.decision is None else "accepted",
        "reason": card.reason,
        "origin": None if card.decision is None else ORIGIN,
        **{name: value for name, value in report.items() if name not in hidden},
        **({"human_refusal": SKIPPED} if card.refusal else {}),
    }


def preview(
    path: Path, namespace: str, filters: AuthoredFilters, *, delegation: Path | None = None
) -> dict[str, object]:
    """Every selected card, also a skipped one, with its state today and the manual actions; writes nothing."""
    today = _today(path, namespace, delegation)
    return {
        "input": str(path.resolve()),
        "namespace": namespace,
        "cards": [_row(today.run, c) for c in today.cards if filters.selects(c.note.item)],
        "skipped_items": sum(c.note.item.status == "skip" for c in today.cards),
        **_report(today),
    }


# Export ----------------------------------------------------------------------------------------------


def _layout_sha256() -> str:
    return digest(
        {
            "schema": AUTHORED_NOTE_SCHEMA_VERSION,
            "note_types": {
                kind: {"name": t.name, "fields": t.field_names, "front": t.front_template, "back": t.back_template}
                for kind, t in AUTHORED_NOTE_TYPES.items()
            },
        }
    )


def _among_records(path: Path) -> bool:
    """Whether a path has the name of any file's review directory or default delegation directory."""
    return any(p.name.endswith(REVIEW_SUFFIX) or p.parts[-2:] == DEFAULT_DIRECTORY for p in path.parents)


def _check_outputs(today: Today, source: Path, payloads: Sequence[tuple[Path, bytes]]) -> None:
    """Refuse a destination that is not free and not an earlier export of this run."""
    own = {(f.path, f.sha256) for r in today.run.receipts for f in r.files}
    for path, payload in payloads:
        real = path.resolve()
        if leads_to_streams(path):
            raise ValueError(f"the output {path} is in a source stream; choose another directory")
        # Each of these can be a link to a directory with another name. With --delegation, the default can exist too.
        records = (
            *(today.run.root / name for name in ("", "decisions", "receipts")),
            *(folder.path for folder in today.run.folders.values()),
            *(
                store / name
                for store in (today.run.store.directory, default_directory(source))
                for name in ("", "mandates", "revocations")
            ),
        )
        inside = any(real.is_relative_to(d.resolve()) for d in records)
        if inside or _among_records(real) or _among_records(path.absolute()):
            raise ValueError(f"the output {path} is among reviews or mandates; choose another directory")
        if path.exists():
            existing = path.read_bytes()
            if existing != payload and (str(real), hashlib.sha256(existing).hexdigest()) not in own:
                raise ValueError(f"the output {path} exists and was not written by this run; choose another directory")


@dataclass(frozen=True)
class Plan:
    """What one reading of all files would publish. Two equal plans mean that nothing changed between them."""

    selected: tuple[AuthoredCard, ...]
    payloads: tuple[tuple[Path, bytes], ...]
    record: Mapping[str, object]

    @property
    def commitment(self) -> tuple[object, ...]:
        return self.payloads, canonical(self.record)


def _plan(today: Today, source: Path, output_dir: Path, deck: str, filters: AuthoredFilters) -> Plan:
    if today.refusal is not None:
        raise today.refusal.error()
    selected = tuple(
        c
        for c in today.cards
        if c.export_card is not None and filters.matches(c.note.item) and c.ref.note_id not in today.state.kept_out
    )
    payloads = csv_payloads([c.note for c in selected], source, output_dir, deck, extra_tag=DELEGATED_TAG)
    _check_outputs(today, source, payloads)
    cards = tuple(c.export_card for c in selected if c.export_card is not None)
    newest = today.run.newest_receipts
    return Plan(
        selected,
        payloads,
        {
            "format": "latinitas-export-receipt",
            "version": 2,
            "run_id": today.run.run_id,
            "previous_receipt_id": newest[0] if newest else None,
            "selection_sha256": digest(
                {
                    "deck": deck,
                    "filters": [filters.kinds, filters.sections, filters.references, filters.tags],
                    "cards": cards,
                }
            ),
            "layout_sha256": _layout_sha256(),
            "files": tuple(
                ExportFile(path=str(path.resolve()), sha256=hashlib.sha256(payload).hexdigest())
                for path, payload in payloads
            ),
            "cards": cards,
            "ineligible": today.actions,
            "batch_cursor": None,
        },
    )


def _publish(today: Today, plan: Plan) -> ExportReceiptV2 | None:
    """Write the CSV files and their receipt together, or only what is missing if the receipt exists already."""
    newest = next(
        (r for r in today.run.receipts if isinstance(r, ExportReceiptV2) and r.receipt_id in today.run.newest_receipts),
        None,
    )
    if not plan.selected and today.actions == (newest.ineligible if newest else ()):
        return None
    if newest is not None:
        repeated = {**plan.record, "previous_receipt_id": newest.previous_receipt_id}
        if canonical(repeated) == canonical(newest.model_dump(mode="json", exclude={"receipt_id", "created_at"})):
            commit_csv_artifacts(plan.payloads)
            return newest
    record = {**plan.record, "created_at": next_time(today.run.receipts, today.run.authority.now)}
    receipt = ExportReceiptV2.model_validate({**record, "receipt_id": digest(record)})
    target = today.run.root / "receipts" / f"{receipt.receipt_id}.json"
    target.parent.mkdir(exist_ok=True)
    # The receipt comes first: after a crash it may name cards that were not written, never the reverse.
    commit_csv_artifacts(((target, canonical(receipt)), *plan.payloads))
    return receipt


def export(
    path: Path,
    namespace: str,
    filters: AuthoredFilters,
    *,
    output_dir: Path,
    deck: str,
    delegation: Path | None = None,
) -> dict[str, object]:
    """Write the accepted cards of the selection and a receipt, or only new manual actions."""

    def planned() -> tuple[Today, Plan]:
        today = _today(path, namespace, delegation)
        return today, _plan(today, path, output_dir, deck, filters)

    changed = "the input or its reviews changed during the export; nothing was written"
    root = review_directory(path)
    if not root.is_dir():
        # Nothing to lock: no card was ever reviewed, or the directory is damaged and the plan is refused.
        today, plan = planned()
        receipt = None
        if plan.selected or today.actions:
            raise ValueError(changed)
    else:
        with locked(root):
            _, first = planned()
            today, plan = planned()
            if plan.commitment != first.commitment:
                raise ValueError(changed)
            receipt = _publish(today, plan)
    chosen = {c.ref for c in plan.selected}
    return {
        "exported": len(plan.selected),
        "files": [str(p) for p, _ in plan.payloads],
        "cards": [c.ref.model_dump() for c in plan.selected],
        "origin": ORIGIN,
        "accepted_unselected": [
            c.ref.model_dump() for c in today.cards if c.decision is not None and c.ref not in chosen
        ],
        "withheld": [
            {name: row[name] for name in ("note_id", "card_key", "reason", "human_refusal", "open_objections")}
            for row in (_row(today.run, c) for c in today.cards if c.decision is None)
        ],
        "export_receipt": None if receipt is None else receipt.model_dump(mode="json"),
        "receipt_path": None if receipt is None else str(today.run.root / "receipts" / f"{receipt.receipt_id}.json"),
        **_report(today),
    }
