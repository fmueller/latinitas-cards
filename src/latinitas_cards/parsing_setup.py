"""What setup shows about the parsing settings before a learner saves them."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .claim_sidecar import sidecar_path
from .generation import LearningObjectGenerationResult, generate_learning_object_notes
from .html_text import source_html_to_text
from .preview_export import prepare_principal_part_export
from .principal_parts import PrincipalPartParseSuccess, parse_principal_parts
from .profile import DeckProfile, PrincipalPartLayout
from .profile_setup import safe_source_value
from .review_adapters import ReviewState, principal_review
from .sources import CanonicalSourceRecord
from .usage_notes import POET_LINE, contains_usage_note

_COMPARISON_SCOPE = "setup-comparison"
_MAX_EXAMPLES = 3


@dataclass(frozen=True, slots=True)
class DetectedParsing:
    """Which parsing settings the source gives a reason to ask about, with examples."""

    usage_notes: tuple[str, ...] = ()
    pipes: tuple[str, ...] = ()
    poet_hints: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NewlySkipped:
    """A note that makes cards without the new parsing settings, but none with them."""

    location: str
    lexical_entry: str
    code: str
    refused_text: str | None


@dataclass(frozen=True, slots=True)
class LostRejection:
    """A recorded rejection that stops counting once the changed settings are saved."""

    form: str
    feature: str
    kind: str


@dataclass(frozen=True, slots=True)
class ParsingCheck:
    newly_skipped: tuple[NewlySkipped, ...] = ()
    lost_rejections: tuple[LostRejection, ...] = ()
    # Why the recorded rejections could not be checked.
    unchecked: str | None = None

    def to_machine_readable(self) -> dict[str, Any]:
        return {
            "newly_skipped": [asdict(item) for item in self.newly_skipped],
            "lost_rejections": [asdict(item) for item in self.lost_rejections],
            "rejections_unchecked": self.unchecked,
        }


def parsing_settings(layout: PrincipalPartLayout) -> tuple[object, ...]:
    return (
        layout.usage_notes,
        layout.compound_pipes,
        layout.pipe_alternatives,
        layout.trailing_poet_hint,
        layout.deponent_layouts,
    )


def detect_parsing(records: Sequence[CanonicalSourceRecord], profile: DeckProfile) -> DetectedParsing:
    """Look for text that the settings are about, except deponents; see ``detect_deponents``."""
    layout = profile.principal_parts
    usage_notes, pipes, poet_hints = [], [], []
    for record in _records(records, profile):
        for field in (profile.fields.lexical_entry_field, profile.fields.principal_parts_field):
            text = source_html_to_text(record.fields.get(field, ""))
            shown = safe_source_value(text, field)
            if contains_usage_note(text, layout.separators):
                usage_notes.append(shown)
            if "|" in text and not any("|" in separator for separator in layout.separators):
                pipes.append(shown)
            if re.search(rf"\n{re.escape(POET_LINE)}(?!\w)", text):
                poet_hints.append(shown)
    return DetectedParsing(*(tuple(found[:_MAX_EXAMPLES]) for found in (usage_notes, pipes, poet_hints)))


def detect_deponents(records: Sequence[CanonicalSourceRecord], profile: DeckProfile) -> tuple[str, ...]:
    """Examples of three-part entries that fit a deponent pattern under the other settings of ``profile``."""
    layout = profile.principal_parts
    if not layout.fits_deponents:
        return ()
    reading = profile.model_copy(update={"principal_parts": layout.model_copy(update={"deponent_layouts": True})})
    field = profile.fields.principal_parts_field
    found = []
    for record in _records(records, profile):
        parsed = parse_principal_parts(record, reading)
        if isinstance(parsed, PrincipalPartParseSuccess) and parsed.value.verb_class is not None:
            found.append(safe_source_value(source_html_to_text(record.fields.get(field, "")), field))
    return tuple(found[:_MAX_EXAMPLES])


def _records(records: Sequence[CanonicalSourceRecord], profile: DeckProfile) -> list[CanonicalSourceRecord]:
    return [record for record in records if record.note_type in (None, profile.note_type)]


def check_parsing(
    source: Path, records: Sequence[CanonicalSourceRecord], saved: DeckProfile | None, effective: DeckProfile
) -> ParsingCheck | None:
    """Compare the profile with its earlier readings, or return nothing if no parsing setting matters."""
    layout = effective.principal_parts
    changed = saved is not None and parsing_settings(saved.principal_parts) != parsing_settings(layout)
    if not changed and layout == layout.without_new_parsing():
        return None
    skipped = _newly_skipped(records, effective)
    if saved is None or not changed or not sidecar_path(source).exists():
        return ParsingCheck(skipped)
    try:
        return ParsingCheck(skipped, _lost_rejections(source, saved, effective))
    except (OSError, ValueError) as error:
        return ParsingCheck(skipped, unchecked=str(error))


def _newly_skipped(records: Sequence[CanonicalSourceRecord], profile: DeckProfile) -> tuple[NewlySkipped, ...]:
    """Run the current code twice, with a temporary scope and identities that are never saved."""
    layout = profile.principal_parts.without_new_parsing()
    before = _generate(records, profile.model_copy(update={"principal_parts": layout}))
    after = _generate(records, profile)
    productive = {note.provenance.location for note in after.notes if note.card_keys}
    lost = {note.provenance.location for note in before.notes if note.card_keys} - productive
    lexical_field = profile.fields.lexical_entry_field
    fields = f"{lexical_field}, {profile.fields.principal_parts_field}"
    result = []
    for record in records:
        if record.provenance.location not in lost:
            continue
        skips = [skip for skip in after.skips if skip.source_location == record.provenance.location]
        # An omitted role is only a remark; another code says why no card is left.
        skip = min(skips, key=lambda item: item.code == "omitted_principal_part")
        lexical_entry = safe_source_value(source_html_to_text(record.fields.get(lexical_field, "")), lexical_field)
        refused = None if skip.fragment is None else safe_source_value(skip.fragment, fields)
        result.append(NewlySkipped(record.provenance.location, lexical_entry, skip.code, refused))
    return tuple(result)


def _generate(records: Sequence[CanonicalSourceRecord], profile: DeckProfile) -> LearningObjectGenerationResult:
    return generate_learning_object_notes(
        records,
        profile,
        manifest_identities=[str(index) for index in range(len(records))],
        source_scope=_COMPARISON_SCOPE,
    )


def _lost_rejections(source: Path, saved: DeckProfile, effective: DeckProfile) -> tuple[LostRejection, ...]:
    before, after = (_review(source, profile).rejected_claims for profile in (saved, effective))
    lost = [bound for position, bound in before.items() if position not in after]
    field = saved.fields.principal_parts_field
    return tuple(
        LostRejection(safe_source_value(bound.claim.candidate_text, field), bound.feature, bound.claim.kind)
        for bound in lost
    )


def _review(source: Path, profile: DeckProfile) -> ReviewState:
    return principal_review(prepare_principal_part_export(source, profile, read_review_sidecar=False))
