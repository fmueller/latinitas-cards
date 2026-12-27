"""Delegated agent review of pipeline cards: requests, records, today's state and reports.

Nothing here contacts a model or Anki. A run without delegated review never reaches
this code past `open_run`, which then returns None, so its output keeps its bytes.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Mapping, Sequence, Set
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import typer

from . import delegated_rules as rules
from .acceptance import Eligibility
from .acceptance_records import Binding, digest
from .checkpoint import GLOBAL_SOURCE_SCOPE
from .delegated_export import (
    DAMAGE_CODES,
    DamagedDecision,
    ExportState,
    delegated_cards,
    export_state,
)
from .delegation_records import (
    ORIGIN,
    DelegatedAcceptance,
    DelegationError,
    NamedText,
    Objection,
    Projection,
    SourceStream,
    SubmissionItem,
    instant,
)
from .delegation_store import (
    UNREADABLE,
    DecisionFolder,
    DelegationStore,
    card_folder_name,
    decide,
    default_directory,
    load_folder,
    load_policy,
    load_store,
    locked,
    read_submission,
    refused_code,
    save_decision,
    utc_now,
)
from .export_receipts import AnyExportCard, AnyExportReceipt, Assessment, ExportCardV2, as_v2, read_receipt
from .pipeline_batches import CardRef, Index, Receipt, run_lock
from .source_streams import StreamError, find_stream

if TYPE_CHECKING:
    from .pipeline_consumers import Rendered, Source

NOTICES = {
    "de": "Agenten haben diese Karte im Auftrag geprüft. Das ist keine allgemeine sprachliche Bestätigung.",
    "en": "Agents reviewed this card on request. This is not general linguistic validation.",
}
NOT_STORED = "not_stored"
# An empty file in the run directory, written before the first delegated record. Without it, a run
# whose only delegated record is in an unreadable folder would look like a run without any.
MARKER = "delegated-review"
LIMITS = (
    "Names, sessions, mandates and withdrawals are self-asserted. The tool cannot prove them, and it cannot see "
    "what else a reviewer received.",
    "Decisions, objections and human refusals belong to this run directory. A new run contains none of them.",
    "The tool cannot detect a missing file. A copy of the delegation directory made before a revocation does not "
    "contain that revocation.",
    "Leaving a card out of a CSV never updates, suspends or removes an installed card.",
)


@dataclass(frozen=True)
class RunDelegation:
    """One reading of everything delegated in a run; every command and every export check makes its own."""

    root: Path
    run_id: str
    store: DelegationStore
    authority: rules.Authority
    folders: Mapping[str, DecisionFolder]
    receipts: tuple[AnyExportReceipt, ...]
    # Export refuses while one of these is damaged; reading and recording reviews go on.
    unreadable_receipts: tuple[str, ...] = ()
    # The `decisions` folder if it cannot be listed: it might hold a record of any card.
    unlisted: tuple[str, ...] = ()

    @cached_property
    def analysis_configurations(self) -> tuple[dict[str, object], dict[str, object] | None]:
        """The stored CLTK configuration and today's, which hashes every model file; None if it cannot be built."""
        from .cltk_configuration import AnalysisConfiguration, build_configuration
        from .latin_library import ProcessingUnavailable
        from .pipeline_orchestration import load_execution

        stored = AnalysisConfiguration.read_json((self.root / "analysis-config.json").read_bytes())
        try:
            resources = Path(load_execution(self.root).library_resources or "")
            current = build_configuration(resources, stored.package).model_dump(mode="json")
        except (OSError, ValueError, ProcessingUnavailable):
            current = None
        return stored.model_dump(mode="json"), current

    def folder(self, note_id: str, card_key: str) -> DecisionFolder:
        name = card_folder_name(note_id, card_key)
        return self.folders.get(name) or load_folder(self.root / "decisions" / name)

    @cached_property
    def _exports(self) -> dict[tuple[str, str], list[tuple[AnyExportReceipt, AnyExportCard]]]:
        """Every exported version of each card, in the order of the receipts."""
        exports: dict[tuple[str, str], list[tuple[AnyExportReceipt, AnyExportCard]]] = {}
        for receipt in self.receipts:
            for card in receipt.cards:
                exports.setdefault((card.note_id, card.card_key), []).append((receipt, card))
        return exports

    def exported_decision(self, note_id: str, card_key: str) -> str | None:
        """The delegated decision that the newest receipt with this card names."""
        named = self._exports.get((note_id, card_key))
        if named is None:
            return None
        newest = max(named, key=lambda item: instant(item[0].created_at))[1]
        return newest.decision_ids[0] if newest.acceptance == ORIGIN else None


@dataclass(frozen=True)
class DelegatedCard:
    """The delegated side of one card; `CardClaims` asks it only when no other decision accepts."""

    run: RunDelegation
    folder: DecisionFolder
    rendered: Rendered
    source: Source

    @cached_property
    def facts(self) -> rules.Card:
        return card_facts(self.run, self.rendered, self.source)

    @cached_property
    def verdict(self) -> rules.Verdict:
        exported = self.run.exported_decision(self.rendered.claims.note_id, self.rendered.claims.card_key)
        return rules.assess(self.facts, self.folder.stored, self.run.authority, exported=exported)

    @property
    def decision(self) -> DelegatedAcceptance:
        if self.verdict.decision is None:
            raise ValueError("card has no accepted delegated decision")
        return self.verdict.decision

    def assess(self) -> Eligibility:
        reason = self.verdict.reason
        return Eligibility(self.verdict.decision is not None, "human" if reason == "human_refused" else ORIGIN, reason)


def _receipts(root: Path) -> tuple[tuple[AnyExportReceipt, ...], tuple[str, ...]]:
    """Earlier export receipts and the unreadable files, without creating or repairing anything."""
    path = root / "selection" / "index.json"
    if not path.exists():
        return (), ()
    try:
        identities = sorted(set(Index.read_json(path.read_bytes()).requests.values()))
    except UNREADABLE:
        return (), (str(path),)
    result, unreadable = [], []
    for identity in identities:
        file = root / "selection" / f"{identity}.json"
        try:
            receipt = Receipt.read_json(file.read_bytes())
            if digest(receipt) != identity:
                raise ValueError("stale or foreign predecessor receipt")
            raw = receipt.result.get("export_receipt")
            if raw is not None:
                result.append(read_receipt(raw))
        except UNREADABLE:
            unreadable.append(str(file))
    return tuple(result), tuple(unreadable)


def _mentions_delegation(root: Path) -> bool:
    if (root / MARKER).exists() or any(root.glob("decisions/*/delegated-*.json")):
        return True
    return any(ORIGIN.encode() in p.read_bytes() for p in root.glob("selection/*.json") if p.is_file())


def folder_names(root: Path, receipts: tuple[AnyExportReceipt, ...]) -> tuple[list[str], tuple[str, ...]]:
    """Every card folder, or those of the exported cards and the `decisions` folder if that cannot be listed."""
    decisions = root / "decisions"
    try:
        with os.scandir(decisions) as entries:
            # A plain file with the name of a card folder took the place of that folder.
            return sorted(
                e.name
                for e in entries
                if e.is_symlink() or e.is_dir(follow_symlinks=False) or re.fullmatch(r"[0-9a-f]{64}", e.name)
            ), ()
    except OSError as error:
        # A dangling link is not an empty folder.
        if isinstance(error, FileNotFoundError) and not os.path.lexists(decisions):
            return [], ()
        names = {card_folder_name(c.note_id, c.card_key) for r in receipts for c in r.cards}
        return sorted(names), (str(decisions),)


def _read_run(root: Path, directory: Path) -> RunDelegation:
    store = load_store(directory)
    receipts, unreadable = _receipts(root)
    names, unlisted = folder_names(root, receipts)
    return RunDelegation(
        root=root,
        run_id=digest(str(root.resolve())),
        store=store,
        authority=store.authority(utc_now()),
        folders={name: load_folder(root / "decisions" / name) for name in names},
        receipts=receipts,
        unreadable_receipts=unreadable,
        unlisted=unlisted,
    )


def open_run(root: Path, profile_path: Path, directory: Path | None = None) -> RunDelegation | None:
    """None unless the run has a delegated decision file, readable or not, or exported a delegated card."""
    if not _mentions_delegation(root):
        return None
    run = _read_run(root, directory or default_directory(profile_path))
    used = (
        delegated_cards(run.receipts)
        or run.unreadable_receipts
        or run.unlisted
        or any(folder.uses_delegation for folder in run.folders.values())
    )
    return run if used else None


def attach(run: RunDelegation, cards: tuple[Rendered, ...], source: Source) -> tuple[Rendered, ...]:
    """Let each card with a delegated record fall back to it; other cards stay as they are."""
    result = []
    for card in cards:
        folder = run.folder(card.claims.note_id, card.claims.card_key)
        if folder.uses_delegation:
            claims = replace(card.claims, delegated=DelegatedCard(run, folder, card, source))
            card = replace(card, claims=claims)
        result.append(card)
    return tuple(result)


def _entries(card: Rendered) -> tuple[str, ...]:
    from .pipeline_consumers import FormObjective

    if isinstance(card.objective, FormObjective):
        return (card.objective.entry,)
    return tuple(dict.fromkeys(b.entry for b in card.objective.selection.bindings))


def _adjacent_scope(source: Source) -> str | None:
    """The scope in the identity file directly next to a CSV, if the phrase input uses that file."""
    adjacent = Path(f"{source.path}.latinitas.json")
    if source.path.suffix.lower() != ".csv" or source.identity_file is None:
        return None
    return source.scope if source.identity_file.resolve() == adjacent.resolve() else None


def _source_stream(source: Source) -> tuple[str | None, StreamError | None]:
    """The confirmed stream of the source file, and why it has none if the streams themselves are the reason."""
    is_csv = source.path.suffix.lower() == ".csv"
    try:
        found = find_stream(
            source.deck_path,
            source.deck,
            source.path,
            lambda: _adjacent_scope(source) if is_csv else GLOBAL_SOURCE_SCOPE,
        )
    except StreamError as error:
        return None, error
    return (None if found is None else found.record.stream_id), None


def card_facts(run: RunDelegation, card: Rendered, source: Source) -> rules.Card:
    deck = source.deck
    projection = Projection(
        input_kind="pipeline",
        note_id=card.claims.note_id,
        card_key=card.claims.card_key,
        recipe=card.recipe,
        material=card.material,
        language=card.binding.language,
        source_scope=card.binding.source_scope,
        source_identity=card.binding.source_identity,
        source_sha256=card.binding.source_sha256,
        content_sha256=card.binding.extraction_sha256,
        task_sha256=card.binding.task_sha256,
        note_mapping_sha256=digest({"note_type": deck.note_type, "fields": deck.fields}),
        prompt=card.prompt,
        answer=card.answer,
        assertions=card.claims.assertions,
    )

    def escaped(name: str) -> str:
        return name.replace("~", "~0").replace("/", "~1")

    policy, references = load_policy(card.recipe)
    adjacent_scope = _adjacent_scope(source)
    return rules.Card(
        source=rules.SourceFacts(
            run_id=run.run_id,
            source_type="csv" if source.path.suffix.lower() == ".csv" else "package",
            file_sha256=hashlib.sha256(source.path.read_bytes()).hexdigest(),
            adjacent_scope=adjacent_scope,
            uses_adjacent_identity_file=adjacent_scope is not None,
            stream_id=_source_stream(source)[0],
        ),
        project=lambda _: projection,
        policy=policy,
        references=references,
        fields=tuple(
            NamedText(name=f"{escaped(entry)}/{escaped(field)}", text=text)
            for entry in _entries(card)
            for field, text in source.records[entry].fields.items()
            if text.strip()
        ),
        analysis=_analysis_facts(run, card),
    )


def _analysis_facts(run: RunDelegation, card: Rendered) -> rules.AnalysisFacts | None:
    """Compare a stored CLTK analysis with today's card and language models, not with the package digest."""
    from .pipeline_consumers import Analysis

    reader = card.claims.decisions[0].reader
    if not reader.needs_cltk_analysis():
        return None

    def state(binding: Binding, assertions: object, configuration: Mapping[str, object]) -> rules.AnalysisState:
        return rules.AnalysisState(
            binding.source_sha256,
            binding.extraction_sha256,
            binding.task_sha256,
            binding.language,
            digest(assertions),
            configuration,
        )

    try:
        analysis = Analysis.read_json(card.analysis_path.read_bytes())
        stored: Mapping[str, object] = {"analyzer": analysis.versions.analyzer}
        current: Mapping[str, object] | None = {"analyzer": card.versions.analyzer}
        if card.versions.analyzer.startswith("cltk-latin/2:"):
            stored, current = run.analysis_configurations
        own = replace(
            reader,
            binding=analysis.binding,
            versions=analysis.versions,
            assertions=analysis.assertions,
            implementation=analysis.versions.checker.removeprefix("grammar-card/2:"),
        )
        return rules.AnalysisFacts(
            state(analysis.binding, analysis.assertions, stored),
            None if current is None else state(card.binding, card.claims.assertions, current),
            # An analysis that names another analyzer would skip every check of a CLTK analysis.
            analysis.versions.analyzer.split(":")[0] == card.versions.analyzer.split(":")[0]
            and own.required_analysis_current(human=True),
        )
    except (OSError, ValueError, TypeError, KeyError):
        return rules.AnalysisFacts(None, None, False)


def damaged_decisions(run: RunDelegation, accepted: Mapping[CardRef, str | None]) -> tuple[DamagedDecision, ...]:
    """Every unreadable decision file; `accepted` gives each current card the origin that accepts it today."""
    origins = {card_folder_name(ref.note_id, ref.card_key): origin for ref, origin in accepted.items()}
    notes = {
        card_folder_name(c.note_id, c.card_key): c.note_id
        for c in (*(c for r in run.receipts for c in r.cards), *accepted)
    }
    notes |= {name: f.records[0].projection.note_id for name, f in run.folders.items() if f.records}
    return tuple(
        DamagedDecision(notes.get(name, ""), u.origin, str(u.path), u.decision_id, origins.get(name))
        for name, folder in run.folders.items()
        for u in folder.unreadable
    )


def _damaged(run: RunDelegation, cards: tuple[Rendered, ...]) -> tuple[DamagedDecision, ...]:
    today = {CardRef(note_id=c.claims.note_id, card_key=c.claims.card_key): c.claims.assess() for c in cards}
    return damaged_decisions(run, {ref: a.origin if a.eligible else None for ref, a in today.items()})


def _needed_streams(run: RunDelegation, facts: rules.Card, record: DelegatedAcceptance) -> tuple[str, ...]:
    """The mandate of this record with each stream that alone would let it cover the card."""
    code, mandate = rules.mandate_code(record.mandate_id, run.authority)
    if facts.source.stream_id is not None or record.state != "accepted" or code is not None or mandate is None:
        return ()
    if any(rules.covers(entry, facts.source, record.projection) for entry in mandate.scope):
        return ()
    return tuple(
        f"{mandate.mandate_id} (stream {entry.inventory.stream_id})"
        for entry in mandate.scope
        if isinstance(entry.inventory, SourceStream)
        and rules.covers(entry, replace(facts.source, stream_id=entry.inventory.stream_id), record.projection)
    )


def _waits_for_stream(run: RunDelegation, card: Rendered) -> tuple[str, ...]:
    """What would cover this card if its source file were found in the named stream."""
    delegated = card.claims.delegated
    if delegated is None or delegated.verdict.human_refusal is not None:
        return ()
    today = card.claims.assess()
    if today.eligible and today.origin != ORIGIN:
        return ()
    return tuple(need for r in delegated.folder.records for need in _needed_streams(run, delegated.facts, r))


def _stream_refusal(run: RunDelegation, cards: tuple[Rendered, ...], source: Source) -> ExportState | None:
    """Refuse while a stream cannot be read or found: a receipt would make that fault permanent."""
    _, problem = _source_stream(source)
    causes = [*dict.fromkeys(need for card in cards for need in _waits_for_stream(run, card))]
    if problem is not None and problem.code in ("stream_corrupt", "stream_incomplete"):
        # The full advice includes a new stream, which would lose the cards that wait for this one.
        lost = causes and problem.code == "stream_corrupt" and problem.path is not None
        advice = f"{problem.path} cannot be read; restore it from a backup" if lost else str(problem)
        return ExportState(problem.code, (*causes, advice))
    if not causes:
        return None
    return ExportState("source_stream_unconfirmed", (*causes, *([] if problem is None else [str(problem)])))


def stored_state(run: RunDelegation, damaged: Sequence[DamagedDecision]) -> ExportState:
    """What the stored files alone keep from exporting."""
    records = [r for folder in run.folders.values() for r in folder.records]
    state = export_state(run.receipts, records, damaged, run.authority, run.store.damaged)
    if not run.unlisted:
        return state
    # Any card might have a record there, so no part of the run can be exported.
    causes = state.causes if state.code == "digest_mismatch" else ()
    return ExportState("digest_mismatch", (*run.unlisted, *causes))


def run_export_state(run: RunDelegation, cards: tuple[Rendered, ...], source: Source | None) -> ExportState:
    """What keeps the run from exporting; without ``source``, its streams are not checked."""
    state = stored_state(run, _damaged(run, cards))
    if state.code is not None or source is None:
        return state
    return _stream_refusal(run, cards, source) or state


def _refusal_text(run: RunDelegation, state: ExportState) -> str:
    other_stream = (
        "Do not start a new stream with --new instead: these mandates do not cover it, and unless you extend them to "
        "it first, the next export removes the exported notes from this run for good."
    )
    steps = {
        "digest_mismatch": "Restore the named decision files from a backup, or the permissions of a named folder. "
        "If only a damaged delegated file "
        "causes this, a person's acceptance of the card (pipeline review) also lifts the refusal; if an earlier "
        "receipt names that delegated decision, the note then leaves this run for good.",
        "delegation_store_damaged": "Restore the named files from a backup.",
        "mandate_missing": "Name the directory that contains these mandates with pipeline export --delegation, or "
        "restore them. If the mandates of this run are in several directories, copy the files of mandates/ and of "
        "revocations/ into one of them; without the revocations a revoked card could be accepted again.",
        "mandate_conflict": "These mandates were extended twice, for example because two copies of the directory "
        "were merged. Restore the directory from before the merge.",
        "stream_corrupt": "Exported notes keep their state until then."
        # The first causes name what waits for a stream, if anything does.
        + (f" {other_stream}" if len(state.causes) > 1 else ""),
        "stream_incomplete": "Exported notes keep their state until then.",
        "source_stream_unconfirmed": "These mandates cover only files of the named source streams, and the source file "
        "was found in none. Restore the *.streams directory next to the deck profile, or add the file to that same "
        f"stream with streams confirm --continue. {other_stream} If the file should no longer be covered, revoke these "
        "mandates.",
    }
    return (
        f"nothing was exported and no receipt was written. Cause: {', '.join(state.causes)}. "
        f"Delegation directory: {run.store.directory}. {steps[state.code or '']} "
        "Do not delete a damaged file: that can bring back a revoked card or lose an objection, and the tool cannot "
        "notice it."
    )


def _receipt_text(run: RunDelegation) -> str:
    return (
        "nothing was exported and no receipt was written. Restore these unreadable export receipts from a "
        f"backup: {', '.join(run.unreadable_receipts)}"
    )


def _export_refused(run: RunDelegation, state: ExportState) -> dict[str, object] | None:
    """Why an export would refuse today, in the order in which `check_export` looks."""
    if run.unreadable_receipts:
        causes = list(run.unreadable_receipts)
        return {"code": "export_receipt_unreadable", "causes": causes, "next_step": _receipt_text(run)}
    if state.code is None:
        return None
    return {"code": state.code, "causes": list(state.causes), "next_step": _refusal_text(run, state)}


def check_export(run: RunDelegation | None, cards: tuple[Rendered, ...], source: Source) -> frozenset[str]:
    """Refuse a run whose damage would become permanent; otherwise give the notes that wait for a repair."""
    if run is None:
        return frozenset()
    if run.unreadable_receipts:
        raise ValueError(_receipt_text(run))
    state = run_export_state(run, cards, source)
    if state.code is not None:
        raise DelegationError(state.code, _refusal_text(run, state))
    return state.kept_out


def settle(
    run: RunDelegation,
    current: Mapping[CardRef, Assessment],
    cards: tuple[Rendered, ...],
    renderings: Mapping[CardRef, str],
    source: Source,
) -> tuple[dict[CardRef, Assessment], frozenset[CardRef]]:
    """Separate exported cards that only damage changed from those with a cause of their own.

    Returns the assessments, with the real cause where damage hid it, and the undetermined
    cards. Without a reason to refuse an export there is nothing to separate.
    """
    result = dict(current)
    if run_export_state(run, cards, source).code is None:
        return result, frozenset()

    by_ref = {CardRef(note_id=c.claims.note_id, card_key=c.claims.card_key): c for c in cards}
    blocked: dict[str, list[DamagedDecision]] = {}
    for damage in _damaged(run, cards):
        if not damage.outranked:
            file = Path(damage.file)
            # Damage to a whole folder names the folder itself.
            name = file.name if file.name in run.folders else file.parent.name
            blocked.setdefault(name, []).append(damage)
    undetermined: set[CardRef] = set()
    # Cards with a cause of their own in any receipt get their action, whatever another receipt says.
    definite: set[CardRef] = set()
    tag_only: set[CardRef] = set()

    for receipt in run.receipts:
        for exported in receipt.cards:
            ref = CardRef(note_id=exported.note_id, card_key=exported.card_key)
            now, old = current.get(ref), as_v2(exported)
            if now is None:
                definite.add(ref)
                continue
            if now.card is not None:
                changed = as_v2(now.card)
                if changed == old:
                    continue
                if changed.model_copy(update={"owned_tags": old.owned_tags}) == old:
                    tag_only.add(ref)
                    continue
            damaged = blocked.get(card_folder_name(ref.note_id, ref.card_key), [])
            cause = _own_cause(run, by_ref[ref], old, now, damaged, renderings.get(ref))
            if cause is None:
                undetermined.add(ref)
            else:
                definite.add(ref)
                if now.card is None:
                    result[ref] = Assessment(None, cause)

    affected = {ref.note_id for ref in undetermined} | {
        ref.note_id
        for ref, card in by_ref.items()
        if card_folder_name(ref.note_id, ref.card_key) in blocked
        or (
            (card.claims.assess().reason in DAMAGE_CODES or _waits_for_stream(run, card))
            and not _surely_refused(run, ref, card)
        )
    }
    changed_notes = {ref.note_id for ref in definite}
    undetermined |= {ref for ref in tag_only if ref.note_id in affected - changed_notes}
    return result, frozenset(undetermined - definite)


def _surely_refused(run: RunDelegation, ref: CardRef, card: Rendered) -> bool:
    """Whether a person refused the card or every accepted record is revoked, so that no repair restores it."""
    if card.claims.delegated is not None and card.claims.delegated.verdict.human_refusal is not None:
        return True
    accepted = [r for r in run.folder(ref.note_id, ref.card_key).records if r.state == "accepted"]
    return bool(accepted) and all(rules.is_revoked(r.mandate_id, run.authority) for r in accepted)


def _own_cause(
    run: RunDelegation,
    card: Rendered,
    old: ExportCardV2,
    now: Assessment,
    damaged: list[DamagedDecision],
    rendering: str | None,
) -> str | None:
    """Why this exported card changed apart from any damage, or None if a repair could restore it."""
    changed = "acceptance_or_rendering_changed"
    reworded = rendering not in (None, old.rendered_sha256) or old.assertion_ids != tuple(
        a.id for a in card.claims.assertions
    )
    if old.mandate_id is None:
        if reworded:
            return changed
        if any(d.origin != ORIGIN for d in damaged):
            return None
        return changed if now.card is not None else card.claims.assess_decisions().reason
    delegated = card.claims.delegated
    return delegated_cause(run, None if delegated is None else delegated.facts, old, now, damaged, reworded=reworded)


def delegated_cause(
    run: RunDelegation,
    facts: rules.Card | None,
    old: ExportCardV2,
    now: Assessment,
    damaged: Sequence[DamagedDecision],
    *,
    reworded: bool,
) -> str | None:
    """The same for a card that was exported under a mandate."""
    changed = "acceptance_or_rendering_changed"
    if old.mandate_id is not None and rules.is_revoked(old.mandate_id, run.authority):
        return "mandate_revoked"
    folder = run.folder(old.note_id, old.card_key)
    record = next((r for r in folder.records if r.decision_id in old.decision_ids), None)
    if record is None:
        is_damaged = any(u.decision_id in old.decision_ids for u in folder.unreadable)
        return changed if reworded or (is_damaged and now.card is not None) else None
    waits = facts is not None and bool(_needed_streams(run, facts, record))
    if now.card is not None:
        # An acceptance by a person stands whether or not the stream comes back.
        return None if waits and not reworded and as_v2(now.card).mandate_id is not None else changed
    if facts is None:
        return now.reason
    stored = replace(folder.stored, damaged=False)
    authority = replace(run.authority, damaged=False)
    code = rules.card_code(facts, stored, authority) or rules.record_code(record, facts, stored, authority)
    # A damaged file could be the missing extension, the human acceptance that lifts a refusal, or
    # the record that first held an answered objection or a copied review.
    unknown = set(DAMAGE_CODES)
    if waits:
        unknown.add("mandate_scope")
    if run.authority.damaged:
        unknown |= {"mandate_extension_invalid", "mandate_expired", "mandate_scope"}
    if any(d.origin == "human" for d in damaged):
        unknown.add("human_refused")
    if any(d.origin == ORIGIN for d in damaged):
        unknown |= {"objection_unresolved", "same_session"}
    if code not in unknown:
        return code
    # No repair closes a readable objection that this record does not answer.
    projection = record.projection
    objections = rules.open_objections(folder.records, projection.prompt, projection.answer)
    if set(objections) <= {r.objection_sha256 for r in record.resolutions}:
        return None
    escalated = any(r.stage == "escalation" for r in record.reviews)
    return "objection_unresolved" if escalated else "escalation_missing"


def _objection(objection: Objection) -> dict[str, object]:
    return {"objection_sha256": digest(objection), **objection.model_dump(mode="json")}


def split_objections(verdict: rules.Verdict) -> tuple[list[Objection], list[Objection]]:
    """The open objections to the current wording, and those that the qualifying delegated decision closes.

    A decision qualifies only while it closes every standing objection. A later objection ends that,
    and then all of them are open again.
    """
    answered = {r.objection_sha256 for r in verdict.decision.resolutions} if verdict.decision else set()
    still_open = [o for o in verdict.objections if digest(o) not in answered]
    return still_open, [o for o in verdict.objections if digest(o) in answered]


def card_report(run: RunDelegation, note_id: str, card_key: str, verdict: rules.Verdict) -> dict[str, object]:
    decision = verdict.decision
    still_open, closed = split_objections(verdict)
    mandate = run.store.mandates.get(decision.mandate_id) if decision else None
    refusal = verdict.human_refusal
    return {
        "note_id": note_id,
        "card_key": card_key,
        "delegated_state": "accepted" if decision else "withheld",
        "delegated_reason": verdict.reason,
        "decision_id": decision.decision_id if decision else None,
        "mandate": {
            "mandate_id": mandate.mandate_id,
            "project": mandate.project,
            "commissioned_by": mandate.commissioned_by,
            "mandate_reference": mandate.mandate_reference,
        }
        if mandate
        else None,
        "agents": [{"role": role, **block.agent.model_dump(mode="json")} for role, block in rules.blocks(decision)]
        if decision
        else [],
        "observations": [o.model_dump(mode="json") for o in decision.observations] if decision else [],
        "human_refusal": {
            "decision_id": refusal.decision_id,
            "reviewer": refusal.human.reviewer if refusal.human else None,
            "reason": refusal.human.reason if refusal.human else refusal.reason,
        }
        if refusal
        else None,
        "open_objections": [_objection(o) for o in still_open],
        "closed_objections": [_objection(o) for o in closed],
        "objections_to_earlier_wordings": [_objection(o) for o in verdict.earlier_objections],
    }


def stored_report(run: RunDelegation, state: ExportState) -> dict[str, object]:
    """The notes that wait for a repair and every file that cannot be read."""
    return {
        "notes_kept_out_until_repair": sorted(state.kept_out),
        "unreadable_decision_files": list(
            dict.fromkeys([*run.unlisted, *(str(u.path) for f in run.folders.values() for u in f.unreadable)])
        ),
        "unreadable_delegation_files": list(run.store.damaged),
        "unreadable_export_receipts": list(run.unreadable_receipts),
    }


def run_report(run: RunDelegation, cards: tuple[Rendered, ...], source: Source | None) -> dict[str, object]:
    """What every report of a run with delegated review adds, whatever today's state is."""
    state = run_export_state(run, cards, source)
    return {
        "directory": str(run.store.directory),
        "notice": NOTICES["en"],
        "limits": list(LIMITS),
        "export_refused": _export_refused(run, state),
        **stored_report(run, state),
        "cards": [
            card_report(run, c.claims.note_id, c.claims.card_key, c.claims.delegated.verdict)
            for c in cards
            if c.claims.delegated is not None
        ],
    }


def _read_for_command(root: Path, profile_path: Path | None = None, delegation: Path | None = None) -> RunDelegation:
    """The run with the named delegation directory, or the one next to the given or saved profile."""
    from .pipeline_consumers import load_run

    return _read_run(root, delegation or default_directory(profile_path or Path(load_run(root).profile_path)))


def _load_cards(root: Path, run: RunDelegation) -> tuple[Source, tuple[Rendered, ...]]:
    from .pipeline_consumers import current_cards, load_run, load_source

    saved = load_run(root)
    path = Path(saved.profile_path)
    cards, _ = current_cards(path, saved.profile, saved.objectives, root, delegation=run)
    return load_source(path, saved.profile), cards


def _find(cards: tuple[Rendered, ...], note_id: str, card_key: str) -> Rendered | None:
    return next((c for c in cards if (c.claims.note_id, c.claims.card_key) == (note_id, card_key)), None)


def review_request(root: Path, note_id: str, card_key: str, stage: Literal["blind", "escalation"]) -> dict[str, object]:
    """Print the exact input of one reviewer; it records nothing."""
    run = _read_for_command(root)
    source, cards = _load_cards(root, run)
    card = _find(cards, note_id, card_key)
    if card is None:
        raise ValueError("unknown_card: not a current card of this run")
    if card.material == "curated/1":
        raise DelegationError("human_approval_required", "curated cards use curated review")
    return review_input(run, card_facts(run, card, source), (), stage)


def review_input(
    run: RunDelegation, facts: rules.Card, excerpts: tuple[NamedText, ...], stage: Literal["blind", "escalation"]
) -> dict[str, object]:
    """One reviewer's packet with its digest, and the objections that an escalation must answer."""
    projection = facts.project(excerpts)
    folder = run.folder(projection.note_id, projection.card_key)
    objections = [o for o, _ in rules.open_objections(folder.records, projection.prompt, projection.answer).values()]
    if stage == "escalation":
        if any(u.origin == ORIGIN for u in folder.unreadable):
            raise DelegationError(
                "digest_mismatch", f"a damaged decision file in {folder.path} might contain another objection"
            )
        if not objections:
            raise DelegationError("review_input_mismatch", "this card has no open objection to escalate")
    packet = rules.review_packet(
        stage, run.run_id, projection, facts.material(excerpts), facts.policy, facts.references, objections
    )
    return {
        "packet": packet.model_dump(mode="json"),
        "input_sha256": digest(packet),
        "objections": [_objection(o) for o in packet.objections],
    }


def _input_warnings(
    record: DelegatedAcceptance, facts: rules.Card | None, folder: DecisionFolder
) -> list[dict[str, str]]:
    """Name each review whose input cannot be confirmed for the wording in the submission."""
    projection = record.projection
    objections = rules.open_objections((record, *folder.records), projection.prompt, projection.answer)
    warnings = []
    for review in record.reviews:
        own = digest(review)
        expected = None
        # Another source row or excerpt means other packet material, which can no longer be rebuilt.
        if facts is not None and facts.project(record.excerpts).source_sha256 == projection.source_sha256:
            others = [o for o, _ in objections.values() if o.judged_in_sha256 != own]
            # Material with repeated names never was a packet.
            with suppress(DelegationError):
                expected = digest(
                    rules.review_packet(
                        review.stage,
                        facts.source.run_id,
                        projection,
                        facts.material(record.excerpts),
                        facts.policy,
                        facts.references,
                        others,
                    )
                )
        if expected != review.input_sha256:
            warnings.append(
                {
                    "code": "review_input_unconfirmed",
                    "message": f"The {review.stage} review of session {review.agent.session_id} does not match a "
                    "packet that the tool can rebuild for this wording. Its objections may belong to another wording.",
                }
            )
    return warnings


def record_delegated(
    root: Path,
    *,
    mandate_id: str,
    submission: Path,
    profile_path: Path | None = None,
    delegation: Path | None = None,
) -> dict[str, object]:
    """Store every record of a valid submission, also refused ones, and decide each card separately."""
    if re.fullmatch(r"[0-9a-f]{64}", mandate_id) is None:
        raise ValueError("nothing was stored: --mandate must be a mandate ID of 64 hexadecimal digits")
    with run_lock(root):
        run = _read_for_command(root, profile_path, delegation)
        items = read_submission(submission.read_bytes(), "pipeline", run.authority.now)
        unavailable = None
        try:
            source, cards = _load_cards(root, run)
        except (OSError, ValueError) as error:
            # A late objection must not be lost because the source file changed meanwhile.
            unavailable, cards = str(error), ()
        (root / MARKER).touch()

        def facts_of(item: SubmissionItem) -> rules.Card | None:
            card = _find(cards, item.projection.note_id, item.projection.card_key)
            return card_facts(run, card, source) if card is not None else None

        return {
            **store_items(run, items, mandate_id, facts_of),
            "current_cards_unavailable": unavailable,
            "limits": list(LIMITS),
            "applied_to_anki": False,
        }


def store_items(
    run: RunDelegation,
    items: Sequence[SubmissionItem],
    mandate_id: str,
    facts_of: Callable[[SubmissionItem], rules.Card | None],
    refused: Set[str] = frozenset(),
) -> dict[str, object]:
    """Decide and store each card separately; `facts_of` gives None for a card that no longer exists.

    `refused` has the folder names of the cards that the learner refuses in the input itself.
    """
    rows: list[dict[str, object]] = []
    for item in items:
        note_id, card_key = item.projection.note_id, item.projection.card_key
        identity: dict[str, object] = {"note_id": note_id, "card_key": card_key}
        try:
            facts = facts_of(item)
            policy = facts.policy if facts else load_policy(item.projection.recipe)[0]
            path = run.root / "decisions" / card_folder_name(note_id, card_key)
            with locked(path):
                folder = load_folder(path)
                record = decide(
                    item,
                    facts,
                    folder,
                    run.authority,
                    run_id=run.run_id,
                    mandate_id=mandate_id,
                    policy_sha256=digest(policy),
                    refused=path.name in refused,
                )
                warnings = _input_warnings(record, facts, folder)
                saved = save_decision(folder, record)
        except (OSError, ValueError) as error:
            # The other cards' objections must still be stored.
            rows.append({**identity, "state": NOT_STORED, "reason": str(error)})
            continue
        rows.append(
            {
                **identity,
                "decision_id": record.decision_id,
                "decision_path": str(saved),
                "state": record.state,
                "reason": record.reason,
                "warnings": warnings,
            }
        )
    return {
        "recorded": sum(row["state"] != NOT_STORED for row in rows),
        "accepted": sum(row["state"] == "accepted" for row in rows),
        "origin": ORIGIN,
        "mandate_id": mandate_id,
        "directory": str(run.store.directory),
        "cards": rows,
    }


def reauthorize(
    root: Path, *, mandate_id: str, profile_path: Path | None = None, delegation: Path | None = None
) -> dict[str, object]:
    """Copy each card's oldest accepted record that qualifies under a new mandate; no review is repeated."""
    with run_lock(root):
        run = _read_for_command(root, profile_path, delegation)
        # Refused before the source is read, which can take long.
        family = usable_family(run, mandate_id)
        source, cards = _load_cards(root, run)
        by_folder = {card_folder_name(c.claims.note_id, c.claims.card_key): c for c in cards}

        def facts_of(name: str) -> rules.Card | None:
            return card_facts(run, by_folder[name], source) if name in by_folder else None

        return {
            **reauthorize_folders(run, mandate_id, family, run.folders, facts_of),
            "limits": list(LIMITS),
            "applied_to_anki": False,
        }


def usable_family(run: RunDelegation, mandate_id: str) -> frozenset[str]:
    """The chain of a mandate that can authorize a review today; any other mandate is refused."""
    run.store.require_intact()
    code, _ = rules.mandate_code(mandate_id, run.authority)
    if code is not None:
        raise DelegationError(code, f"mandate {mandate_id} in {run.store.directory} cannot authorize a review")
    return rules.mandate_family(mandate_id, run.store.mandates)


def reauthorize_folders(
    run: RunDelegation,
    mandate_id: str,
    family: frozenset[str],
    folders: Mapping[str, DecisionFolder],
    facts_of: Callable[[str], rules.Card | None],
    refused: Set[str] = frozenset(),
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for name, listed in folders.items():
        if not listed.uses_delegation:
            continue
        try:
            facts = facts_of(name)
            with locked(listed.path):
                folder = load_folder(listed.path)
                rows.append(_reauthorize_card(run, folder, facts, mandate_id, family, refused=name in refused))
        except (OSError, ValueError) as error:
            rows.append({"decision_folder": name, "state": NOT_STORED, "reason": str(error)})
    # Only the exported cards are known then; the others must not be left out without a word.
    unlisted = "digest_mismatch: this folder cannot be listed, so cards may be missing here; restore it and repeat"
    rows += [{"decision_folder": path, "state": NOT_STORED, "reason": unlisted} for path in run.unlisted]
    return {
        "reauthorized": sum(row["state"] == "accepted" for row in rows),
        "origin": ORIGIN,
        "mandate_id": mandate_id,
        "directory": str(run.store.directory),
        "cards": rows,
    }


def require_stored(result: Mapping[str, object]) -> None:
    """End a command with status 1 after its report if a card could not be written."""
    rows = result["cards"]
    if isinstance(rows, list) and any(row["state"] == NOT_STORED for row in rows):
        raise typer.Exit(1)


def _reauthorize_card(
    run: RunDelegation,
    folder: DecisionFolder,
    facts: rules.Card | None,
    mandate_id: str,
    family: frozenset[str],
    *,
    refused: bool,
) -> dict[str, object]:
    ordered = sorted(folder.records, key=lambda r: (instant(r.created_at), r.decision_id))
    identity: dict[str, object] = {"decision_folder": folder.path.name}
    if ordered:
        identity = {"note_id": ordered[0].projection.note_id, "card_key": ordered[0].projection.card_key}
    if facts is not None and refused:
        code = refused_code(facts, folder.stored, run.authority)
        return {**identity, "state": "withheld", "reason": code, "decision_id": None}
    if facts is not None and rules.card_code(facts, folder.stored, run.authority) is None:
        for record in (r for r in ordered if r.mandate_id in family):
            if rules.record_code(record, facts, folder.stored, run.authority) is None:
                return {
                    **identity,
                    "state": "unchanged",
                    "reason": "already_authorized",
                    "decision_id": record.decision_id,
                }
    reason = "digest_mismatch" if folder.stored.damaged else "independent_review_missing"
    for record in (r for r in ordered if r.state == "accepted"):
        copied = decide(
            record,
            facts,
            folder,
            run.authority,
            run_id=record.run_id,
            mandate_id=mandate_id,
            policy_sha256=record.policy_sha256,
            reauthorized_from=record.decision_id,
        )
        reason = copied.reason
        if copied.state == "accepted":
            save_decision(folder, copied)
            return {
                **identity,
                "state": "accepted",
                "reason": copied.reason,
                "decision_id": copied.decision_id,
                "reauthorized_from": record.decision_id,
            }
    # Nothing is written for this card; its earlier records keep their state.
    return {**identity, "state": "withheld", "reason": reason, "decision_id": None}


def receipt_version(run: RunDelegation | None, cards: tuple[AnyExportCard, ...]) -> Literal[1, 2]:
    """Version 2 from the first export with a delegated card on, and for every later one of that run."""
    if run is None:
        return 1
    delegated = any(isinstance(c, ExportCardV2) for c in cards)
    return 2 if delegated or any(r.version == 2 for r in run.receipts) else 1


__all__ = [
    "NOTICES",
    "DelegatedCard",
    "RunDelegation",
    "attach",
    "check_export",
    "open_run",
    "reauthorize",
    "receipt_version",
    "record_delegated",
    "review_request",
    "run_report",
    "settle",
]
