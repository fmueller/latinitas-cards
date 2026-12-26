"""The complete note-level skip report ``latinitas-skip-report`` v1: one row per source note.

JSON, table and CSV are written from the same rows, so their totals cannot differ. Recipes and
roles never add rows.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Literal

from .atomic_io import atomic_replace, reject_aliases
from .canonical import digest
from .cards import SUPPORTED_RECIPES, card_is_eligible
from .claim_sidecar import RematchedDecision, StoredDecision, sidecar_path
from .cli_contract import ContractError
from .generation import (
    GenerationSkip,
    LearningObjectGenerationResult,
    entry_refusals,
    generate_learning_object_notes,
    has_confirmed_tag,
    nominal_reading,
    profile_digest,
    tag_refusal,
)
from .html_text import source_html_to_text
from .nominal_cards import NOMINAL_REGISTRY, nominal_card_is_possible
from .nominal_forms import ClassEvidence, NominalEntry, route
from .preview_export import PrincipalPartExportResult, protected_files
from .principal_parts import (
    ParsedPrincipalParts,
    PrincipalPartParseFailure,
    PrincipalPartParseResult,
    refused_text,
)
from .profile import DeckProfile
from .profile_setup import safe_source_value
from .review_adapters import principal_assessments, principal_review
from .source_extraction import SourceExtraction
from .sources import CanonicalSourceRecord, read_source_records
from .usage_notes import POET_RULE

type Outcome = Literal["productive", "fully_skipped", "out_of_scope"]
type Comparison = Literal["recovered", "residual", "newly_skipped", "unchanged_productive"]

_FORMAT = "latinitas-skip-report"
_VERSION = 1
# The primary code is the first that applies. Every code that is not listed comes from a parser
# and belongs between the two groups.
_BEFORE_PARSER = (
    "source_scope_unconfirmed",
    "identity_review_required",
    "source_identity_unresolved",
    "duplicate_source_identity",
    "invalid_source_tags",
    "word_class_conflict",
    "word_class_missing",
    "not_a_verb_entry",
)
_AFTER_PARSER = (
    "multi_object_source",
    "duplicate_logical_identity",
    "unresolved_source_evidence",
    "linguistic_review_required",
    "omitted_principal_part",
    "identical_forms",
    "no_selected_recipe",
)
_COMPARISONS: tuple[Comparison, ...] = ("recovered", "residual", "newly_skipped", "unchanged_productive")
_SCOPE_MEANING = "filter chosen in the profile, not proof of word class"
_NOT_EVALUABLE = "not_evaluable"
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r", "＝", "＋", "－", "＠", "'")
_MAX_PADDING = 60


@dataclass(frozen=True, slots=True)
class SkipRow:
    """What became of one source note."""

    source_note: str
    location: str
    lemma: str
    outcome: Outcome
    primary_code: str | None
    related: tuple[Mapping[str, object], ...]
    fragments: tuple[Mapping[str, object], ...]
    word_class: Mapping[str, str | None]
    cards: int
    # Absent out of scope, and while the note waits for scope confirmation or an identity decision.
    comparison: Comparison | None


@dataclass(frozen=True, slots=True)
class SkipReport:
    profile: DeckProfile
    rows: tuple[SkipRow, ...]
    rematched_decisions: tuple[Mapping[str, str], ...]
    # The source field that supplies the identities. A package uses its note GUIDs, whatever the profile says.
    identity_field: str | None

    def totals(self) -> dict[str, Any]:
        outcomes = Counter(row.outcome for row in self.rows)
        in_scope = [row for row in self.rows if row.outcome != "out_of_scope"]
        comparisons = Counter(row.comparison for row in in_scope)
        return {
            "notes_read": len(self.rows),
            "in_scope": len(in_scope),
            "productive": outcomes["productive"],
            "fully_skipped": outcomes["fully_skipped"],
            "out_of_scope": outcomes["out_of_scope"],
            "by_primary_code": dict(sorted(Counter(r.primary_code for r in in_scope if r.primary_code).items())),
            "comparison": {**{label: comparisons[label] for label in _COMPARISONS}, "not_compared": comparisons[None]},
        }

    def to_machine_readable(self) -> dict[str, Any]:
        return {
            "format": _FORMAT,
            "version": _VERSION,
            "profile_digest": profile_digest(self.profile),
            "scope": {
                "include_source_tag": self.profile.include_source_tag,
                "nominal": self.profile.nominal is not None,
                "meaning": _SCOPE_MEANING,
            },
            "compared_with": {
                "kind": "same_profile_without_new_parsing",
                # Only the released v0.4.0 package on the original source could tell.
                "released_v0_4_0_baseline": _NOT_EVALUABLE,
            },
            "rematched_decisions": list(self.rematched_decisions),
            "totals": self.totals(),
            "notes": [asdict(row) for row in self.rows],
        }

    def to_csv(self) -> bytes:
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\r\n")
        names = [field.name for field in fields(SkipRow)]
        writer.writerow(["schema", *names])
        for row in self.rows:
            cells = (escape_cell(_csv_text(getattr(row, name))) for name in names)
            writer.writerow([f"{_FORMAT}/{_VERSION}", *cells])
        return output.getvalue().encode("utf-8-sig")

    def summary(self) -> str:
        """The totals as text, for the table and beside a CSV file."""
        totals = self.totals()
        tag = self.profile.include_source_tag
        lines = [
            f"Skip report ({_FORMAT} v{_VERSION})",
            f"{totals['notes_read']} notes read: {totals['in_scope']} in scope, {totals['out_of_scope']} out of scope",
            f"In scope: {totals['productive']} productive, {totals['fully_skipped']} fully skipped",
            *self._class_lines(),
            f"Source tag: {'none' if tag is None else _in_full(tag, 'tag')} ({_SCOPE_MEANING})",
            "Fully skipped by primary code:",
            *(f"  {code}: {count}" for code, count in totals["by_primary_code"].items()),
            "Compared with the same profile without usage notes, compound pipes and deponent layouts:",
            *(f"  {label}: {count}" for label, count in totals["comparison"].items()),
            f"Compared with the released v0.4.0 baseline: {_NOT_EVALUABLE}",
        ]
        return "\n".join(lines)

    def _class_lines(self) -> list[str]:
        """The outcomes per word class, if the profile tells the classes apart."""
        if self.profile.nominal is None:
            return []
        counts = Counter((row.word_class["value"], row.outcome) for row in self.rows)
        classes = (("Verbs", "verb"), ("Nouns", "noun"), ("Adjectives", "adjective"), ("Without a word class", None))
        return [
            f"  {name}: {counts[value, 'productive']} productive, {counts[value, 'fully_skipped']} fully skipped"
            for name, value in classes
        ]

    def to_table(self) -> str:
        """The totals and every row in full, safe for a terminal.

        Text from a source field with a sensitive name is redacted, but nothing else in its row.
        """
        lexical_field = self.profile.fields.lexical_entry_field
        identity_field = self.identity_field or "identity"
        header = (
            *("source_note", "location", "lemma", "outcome", "primary_code", "related"),
            *("word_class", "cards", "comparison", "fragments"),
        )
        body = [
            (
                _in_full(row.source_note, "location" if row.source_note == row.location else identity_field),
                _in_full(row.location, "location"),
                _in_full(row.lemma, lexical_field),
                row.outcome,
                row.primary_code or "-",
                _in_full("; ".join(_related_text(item) for item in row.related) or "-", "roles"),
                _in_full(f"{row.word_class['value'] or '-'} ({row.word_class['basis'] or '-'})", "class"),
                str(row.cards),
                row.comparison or "-",
                "; ".join(_fragment_text(item) for item in row.fragments) or "-",
            )
            for row in self.rows
        ]
        widths = [min(_MAX_PADDING, max(map(_width, column))) for column in zip(header, *body, strict=True)]
        rule = tuple("-" * width for width in widths)
        table = (
            "  ".join(cell + " " * (width - _width(cell)) for cell, width in zip(line, widths, strict=True)).rstrip()
            for line in (header, rule, *body)
        )
        return "\n".join((self.summary(), "", *table))


def build_skip_report(result: PrincipalPartExportResult, recipes: Sequence[str] | None = None) -> SkipReport:
    """Describe every source note of a prepared preview; ``recipes`` is the filter it was prepared with."""
    profile = result.profile if recipes is None else result.profile.apply_overrides({"selected_recipes": recipes})
    identity = profile.source_identity
    records = read_source_records(
        result.source_path, source_id_field=identity.field if identity.strategy == "source_id_field" else None
    )
    skips: dict[str | None, list[GenerationSkip]] = defaultdict(list)
    for skip in result.generation.skips:
        skips[skip.source_location].append(skip)
    identities = {skip.source_location: skip.source_identity for skip in result.generation.skips} | {
        note.provenance.location: note.provenance.source_identity for note in result.generation.all_notes
    }
    cards = _cards(result.generation)
    earlier = _cards(_without_new_parsing(result, records, profile, identities))
    rows = []
    for record in records:
        location = record.provenance.location
        name = identities.get(location) or ""
        rows.append(
            _row(
                record,
                profile,
                name if name.strip() else location,  # A blank source ID is no identity.
                skips[location],
                cards.get(location),
                had_cards=bool(earlier.get(location)),
                scope_pending=result.scope_pending,
            )
        )
    notes = {note.latinitas_id: note.provenance.source_identity or "" for note in result.generation.all_notes}
    return SkipReport(
        profile=profile,
        rows=tuple(rows),
        rematched_decisions=tuple(_rematched(item, notes) for item in result.rematched_decisions),
        identity_field=identity.field if all(record.source_kind == "csv" for record in records) else None,
    )


def entry_sha256(entry: StoredDecision) -> str:
    """The digest of one whole stored decision, which names it in reports and for ``archive-stale --entry``."""
    return digest(entry.model_dump(mode="json")).removeprefix("sha256:")


def escape_cell(text: str) -> str:
    """Keep a spreadsheet from reading the text as a formula."""
    return f"'{text}" if text.startswith(_FORMULA_STARTS) else text


def write_report_csv(report: SkipReport, target: Path, result: PrincipalPartExportResult) -> None:
    """Write or replace the CSV report, but none of the files that belong to the source."""
    try:
        reject_aliases(target, protected_files(result))
        atomic_replace(target, report.to_csv())
    except ContractError as error:
        raise ValueError(f"The skip report was not written: {error}") from error


def _cards(generation: LearningObjectGenerationResult) -> dict[str, int]:
    """The number of eligible cards of every generated note, by location."""
    return {note.provenance.location: len(note.card_keys) for note in generation.all_notes}


def _row(
    record: CanonicalSourceRecord,
    profile: DeckProfile,
    identity: str,
    skips: Sequence[GenerationSkip],
    cards: int | None,
    *,
    had_cards: bool,
    scope_pending: bool,
) -> SkipRow:
    """Describe one note, which is named by its location if it has no identity.

    ``cards`` is absent if generation made no note from it. ``had_cards`` tells about the run without new parsing.
    """
    location = record.provenance.location
    lexical = record.fields.get(profile.fields.lexical_entry_field, "")

    def not_compared(lemma: str, outcome: Outcome, code: str | None, basis: str | None) -> SkipRow:
        return SkipRow(identity, location, lemma, outcome, code, (), (), {"value": None, "basis": basis}, 0, None)

    if record.note_type is not None and record.note_type != profile.note_type:
        return not_compared(lexical, "out_of_scope", None, "another note type")
    evidence = None if profile.nominal is None else route(record, profile.nominal)
    reading = _read(record, profile, evidence)
    lemma = reading.lemma
    if (evidence is None or evidence.word_class == "verb") and not has_confirmed_tag(record, profile):
        return not_compared(lemma, "out_of_scope", None, f"no source tag {profile.include_source_tag}")
    if scope_pending:
        return not_compared(lemma, "fully_skipped", "source_scope_unconfirmed", None)
    if cards is None and not skips:
        return not_compared(lemma, "fully_skipped", "identity_review_required", None)

    codes = {skip.code: skip.roles for skip in skips}
    if cards is None:
        # Generation stops at its first reason, but the report names every one.
        invalid_tag = tag_refusal(record, None)
        codes |= {skip.code: skip.roles for skip in (*reading.refusals, invalid_tag) if skip is not None}
    withheld = codes.get("linguistic_review_required", ())
    # Every skipped note needs a code. Without any other, all its roles have names that no recipe knows.
    if cards == 0 and (not codes or _another_recipe_makes_a_card(reading.entry, withheld)):
        codes["no_selected_recipe"] = ()
    ordered = sorted(codes, key=_rank)
    primary = None if cards else ordered.pop(0)
    tag = profile.include_source_tag
    if evidence is None:
        evidence = ClassEvidence("profile without a source tag" if tag is None else f"source tag {tag}", "verb")
    return SkipRow(
        source_note=identity,
        location=location,
        lemma=lemma,
        outcome="productive" if cards else "fully_skipped",
        primary_code=primary,
        related=tuple({"code": code, **({"roles": codes[code]} if codes[code] else {})} for code in ordered),
        fragments=reading.fragments,
        word_class={"value": evidence.word_class, "basis": evidence.basis},
        cards=cards or 0,
        comparison=_compared(bool(cards), had_cards),
    )


@dataclass(frozen=True, slots=True)
class _Reading:
    """What the report says about the text of one note; without ``entry``, it was refused."""

    lemma: str
    refusals: tuple[GenerationSkip, ...]
    fragments: tuple[Mapping[str, object], ...]
    entry: ParsedPrincipalParts | NominalEntry | None = None


def _read(record: CanonicalSourceRecord, profile: DeckProfile, evidence: ClassEvidence | None) -> _Reading:
    lexical = record.fields.get(profile.fields.lexical_entry_field, "")
    if evidence is None or evidence.word_class == "verb":
        parsed, refusals = entry_refusals(record, profile, None)
        fragments = _fragments(parsed, profile)
        if isinstance(parsed, PrincipalPartParseFailure):
            return _Reading(lexical, refusals, fragments)
        return _Reading(parsed.value.lexical_entry, refusals, fragments, parsed.value)
    # The lexical field of these notes is shown, but nothing is read from it.
    lemma = source_html_to_text(lexical)
    entry = nominal_reading(record, profile, evidence, None)
    if isinstance(entry, GenerationSkip):
        refused = _refused(profile.fields.principal_parts_field, entry.fragment)
        return _Reading(lemma, (entry,), refused)
    return _Reading(lemma, (), _separated(entry.evidence, profile), entry)


def _another_recipe_makes_a_card(entry: ParsedPrincipalParts | NominalEntry | None, withheld: Sequence[str]) -> bool:
    """Whether a note without cards would get one if every recipe were selected."""
    if entry is None:
        return False
    if isinstance(entry, NominalEntry):
        return any(nominal_card_is_possible(slot, entry, withheld) for slot in NOMINAL_REGISTRY)
    return any(
        card_is_eligible(recipe, part, entry, selected_recipes=SUPPORTED_RECIPES, withheld_roles=withheld)
        for recipe in SUPPORTED_RECIPES
        for part in entry.parts
    )


def _rank(code: str) -> int:
    if code in _AFTER_PARSER:
        return len(_BEFORE_PARSER) + 1 + _AFTER_PARSER.index(code)
    return _BEFORE_PARSER.index(code) if code in _BEFORE_PARSER else len(_BEFORE_PARSER)


def _fragments(parsed: PrincipalPartParseResult, profile: DeckProfile) -> tuple[Mapping[str, object], ...]:
    names = {"lexical": profile.fields.lexical_entry_field, "principal_parts": profile.fields.principal_parts_field}
    if isinstance(parsed, PrincipalPartParseFailure):
        return _refused(names[parsed.field or "principal_parts"], refused_text(parsed, profile.principal_parts))
    return () if parsed.value.evidence is None else _separated(parsed.value.evidence, profile)


def _refused(field: str, text: str | None) -> tuple[Mapping[str, object], ...]:
    return ({"field": field, "position": None, "text": text, "rule": None},) if text else ()


def _separated(evidence: SourceExtraction, profile: DeckProfile) -> tuple[Mapping[str, object], ...]:
    names = {"lexical": profile.fields.lexical_entry_field, "principal_parts": profile.fields.principal_parts_field}
    if not evidence.hints:
        return ()
    # Usage-note rules come last, one per hint. Without them, the poet. line is the only hint.
    separated = profile.principal_parts.usage_notes is not None
    rules = evidence.rules[-len(evidence.hints) :] if separated else (POET_RULE,) * len(evidence.hints)
    return tuple(
        {
            "field": names["principal_parts" if hint.position else "lexical"],
            "position": hint.position,
            "text": hint.text,
            "rule": rule,
        }
        for hint, rule in zip(evidence.hints, rules, strict=True)
    )


def _without_new_parsing(
    result: PrincipalPartExportResult,
    records: Sequence[CanonicalSourceRecord],
    profile: DeckProfile,
    identities: Mapping[str | None, str | None],
) -> LearningObjectGenerationResult:
    """Run the same notes, identities and decisions through the profile without the new parsing settings."""
    layout = profile.principal_parts.without_new_parsing()
    if result.scope_pending or layout == profile.principal_parts:
        return result.generation
    earlier = profile.model_copy(update={"principal_parts": layout})
    known = [record for record in records if record.provenance.location in identities]
    manifest = [identities[record.provenance.location] for record in known]

    def generate(**reviewed: Any) -> LearningObjectGenerationResult:
        return generate_learning_object_notes(
            known,
            earlier,
            manifest_identities=manifest if earlier.source_identity.strategy == "manifest" else None,
            source_scope=result.source_scope,
            **reviewed,
        )

    generation = generate()
    if not sidecar_path(result.source_path).exists():
        return generation
    state = principal_review(replace(result, profile=earlier, generation=generation))
    return generate(claim_assessments=principal_assessments(state))


def _compared(now: bool, before: bool) -> Comparison:
    if now:
        return "unchanged_productive" if before else "recovered"
    return "newly_skipped" if before else "residual"


def _rematched(item: RematchedDecision, notes: Mapping[str, str]) -> Mapping[str, str]:
    return {
        "entry_sha256": entry_sha256(item.entry),
        "source_note": notes[item.claim.identity],
        "role": item.claim.feature,
        "kind": item.claim.claim.kind,
        "status": item.entry.decision.status,
    }


def _in_full(text: str, field_name: str) -> str:
    """Text that is safe for a terminal and never cut off."""
    return safe_source_value(text, field_name, limit=sys.maxsize)


def _csv_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (Mapping, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def _related_text(item: Mapping[str, Any]) -> str:
    roles = ", ".join(item.get("roles", ()))
    return f"{item['code']} ({roles})" if roles else str(item["code"])


def _fragment_text(item: Mapping[str, object]) -> str:
    """One fragment, safe for a terminal; only its text comes from the source field."""
    field = _in_full(str(item["field"]), "field")
    text = _in_full(str(item["text"]), str(item["field"]))
    if item["rule"] is None:
        return f"{field}: refused: {text}"
    return f"{field}, part {item['position']}: {text} [{item['rule']}]"


def _width(text: str) -> int:
    return sum(not unicodedata.combining(character) for character in text)


__all__ = ["SkipReport", "SkipRow", "build_skip_report", "entry_sha256", "escape_cell", "write_report_csv"]
