"""What setup knows about noun and adjective cards: typical class tags and a summary of the settings."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from .nominal_forms import WordClass
from .profile import DeckProfile, NominalSettings
from .sources import CanonicalSourceRecord

_TYPICAL_TAGS: dict[WordClass, frozenset[str]] = {
    "noun": frozenset({"substantiv", "nomen", "noun"}),
    "adjective": frozenset({"adjektiv", "adjective"}),
    "verb": frozenset({"verb", "verbum"}),
}


def detect_class_tags(
    records: Sequence[CanonicalSourceRecord], profile: DeckProfile
) -> dict[WordClass, dict[str, int]]:
    """Count the source tags that usually name a word class; finding one never turns anything on."""
    tags = Counter(
        tag for record in records if record.note_type in (None, profile.note_type) for tag in set(record.source_tags)
    )
    return {
        word_class: {tag: tags[tag] for tag in sorted(tags) if tag.casefold() in typical}
        for word_class, typical in _TYPICAL_TAGS.items()
    }


def nominal_summary(settings: NominalSettings) -> str:
    source = settings.class_source
    values = (("noun", source.noun), ("adjective", source.adjective), ("verb", source.verb))
    named = "; ".join(f"{name}: {', '.join(found)}" for name, found in values if found)
    place = "source tags" if source.field is None else f"field {source.field}"
    return f"{place} ({named}); note type {settings.generated_note_type}; recipes {', '.join(settings.recipes)}"
