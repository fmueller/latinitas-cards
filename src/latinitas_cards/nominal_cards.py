"""The card contract of the ``nominal-v1`` layout: slots, fields and wholly guarded card text.

Slots, names, ordinals and the registry digest are frozen in
``docs/examples/v0.5.1-contracts/nominal-layout.json``. The verb registry stays separate, so nouns
and adjectives never renumber or add a verb slot.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Collection, Mapping, Sequence

from .cards import (
    BLANK_MARKER,
    GUARD_VALUE,
    CardSlot,
    RenderedCard,
    escape_text,
    registry_digest,
    render_comparison,
    role_display_label,
)
from .identity import derive_card_semantic_key
from .nominal_forms import NOMINAL_ROLES, NominalEntry
from .principal_relationships import PrincipalPartComparison
from .profile import MorphologySettings, WithheldAnalysis
from .terminology import card_text, gender_answer, role_label

NOMINAL_LAYOUT = "nominal-v1"
NOMINAL_OBJECT_KEY = "nominal-lexeme-1"
NOMINAL_REGISTRY_VERSION = 1

COMPLETION_RECIPE = "nominal_completion"
RECOGNITION_RECIPE = "nominal_recognition"

_ROLE_NAMES = dict(
    zip(
        NOMINAL_ROLES,
        ("NomSg", "GenSg", "Gender", "NomPl", "GenPl", "Masc", "Fem", "Neut", "MascFem", "AllGenders"),
        strict=True,
    )
)


def _build_registry() -> tuple[CardSlot, ...]:
    # Gender has no recognition card, because its prompt would only be ``f.``.
    pairs = [
        (recipe, label, role)
        for recipe, label in ((COMPLETION_RECIPE, "Completion"), (RECOGNITION_RECIPE, "Recognition"))
        for role in NOMINAL_ROLES
        if (recipe, role) != (RECOGNITION_RECIPE, "gender")
    ]
    return tuple(
        CardSlot(
            semantic_key=derive_card_semantic_key(recipe, role),
            recipe=recipe,
            role=role,
            template_name=f"Nominal {label} {_ROLE_NAMES[role]}",
            ordinal=ordinal,
            enabled_field=f"Nominal{label}{_ROLE_NAMES[role]}Enabled",
            prompt_field=f"Nominal{label}{_ROLE_NAMES[role]}Prompt",
            answer_field=f"Nominal{label}{_ROLE_NAMES[role]}Answer",
        )
        for ordinal, (recipe, label, role) in enumerate(pairs)
    )


NOMINAL_REGISTRY: tuple[CardSlot, ...] = _build_registry()
NOMINAL_REGISTRY_DIGEST = registry_digest("nominal-registry", NOMINAL_REGISTRY)

#: The fields of the note type in their exact order; ``Personal Notes`` belongs to the learner.
NOMINAL_FIELDS: tuple[str, ...] = (
    *("LatinitasID", "Lemma", "Dictionary Form", "Word Class", "Meaning"),
    *("Source ID", "Source Scope", "Source Kind", "Source Location", "Source Path"),
    *("Note Schema", "Generator", "Profile"),
    *(name for slot in NOMINAL_REGISTRY for name in (slot.enabled_field, slot.prompt_field, slot.answer_field)),
    "Personal Notes",
)
#: The CSV columns: ``Tags`` follows ``Meaning``, as for verbs, and ``Personal Notes`` is never exported.
NOMINAL_COLUMNS: tuple[str, ...] = tuple(
    column
    for name in NOMINAL_FIELDS
    if name != "Personal Notes"
    for column in ((name, "Tags") if name == "Meaning" else (name,))
)


def identical_roles(entry: NominalEntry) -> tuple[str, ...]:
    """The roles that share their form with another one, so a recognition front would have two answers."""
    forms = {role: unicodedata.normalize("NFC", form) for role, form in entry.by_role.items() if role != "gender"}
    counts = Counter(forms.values())
    return tuple(role for role, form in forms.items() if counts[form] > 1)


def nominal_card_is_possible(slot: CardSlot, entry: NominalEntry, withheld: Collection[str]) -> bool:
    """Whether the entry makes this card if its recipe is selected."""
    if slot.role not in entry.by_role or slot.role in withheld:
        return False
    if slot.recipe == RECOGNITION_RECIPE:
        return slot.role not in identical_roles(entry)
    # As for verbs, a front needs at least one other role as context.
    return any(role != slot.role and role not in withheld for role in entry.by_role)


def render_nominal_cards(
    entry: NominalEntry,
    comparison: PrincipalPartComparison,
    *,
    recipes: Sequence[str],
    meaning: str,
    morphology: MorphologySettings,
    language_tag: str,
    withheld_analysis: WithheldAnalysis,
) -> tuple[RenderedCard, ...]:
    """Render every slot in registry order; a card that must not exist has no content at all."""
    withheld = {role.role for role in comparison.roles if role.status == "withheld"}
    gloss = [escape_text(meaning)] if meaning.strip() else []
    shown = {
        role: gender_answer(form, morphology.terminology, language_tag) if role == "gender" else form
        for role, form in entry.by_role.items()
    }
    cards = []
    for slot in NOMINAL_REGISTRY:
        if slot.recipe not in recipes or not nominal_card_is_possible(slot, entry, withheld):
            cards.append(RenderedCard(slot, eligible=False, guard="", prompt="", answer=""))
            continue
        role, form = slot.role, entry.by_role[slot.role]
        if slot.recipe == COMPLETION_RECIPE:
            lines = _completion_lines(entry.by_role, role, withheld, language_tag)
            answer = shown[role]
        else:
            lines = [f"<strong>{escape_text(form)}</strong>", escape_text(entry.lemma)]
            answer = role_label(role, morphology.terminology, language_tag)
        panel = render_comparison(
            comparison,
            role,
            morphology,
            language_tag,
            lemma=entry.lemma,
            shown=shown,
            withheld_analysis=withheld_analysis,
            heading="compare_nominal_forms",
        )
        prompt = "<br>".join((*lines, *gloss))
        cards.append(RenderedCard(slot, True, GUARD_VALUE, prompt, escape_text(answer) + panel))
    return tuple(cards)


def _completion_lines(by_role: Mapping[str, str], asked: str, withheld: set[str], language_tag: str) -> list[str]:
    lines = []
    for role, form in by_role.items():
        value = escape_text(form)
        if role == asked:
            value = BLANK_MARKER
        elif role in withheld:
            value = card_text("blank_review_required", language_tag)
        lines.append(f"<strong>{escape_text(role_display_label(role, language_tag))}:</strong> {value}")
    return lines


__all__ = [
    "NOMINAL_COLUMNS",
    "NOMINAL_FIELDS",
    "NOMINAL_LAYOUT",
    "NOMINAL_OBJECT_KEY",
    "NOMINAL_REGISTRY",
    "NOMINAL_REGISTRY_DIGEST",
    "NOMINAL_REGISTRY_VERSION",
    "RECOGNITION_RECIPE",
    "identical_roles",
    "nominal_card_is_possible",
    "render_nominal_cards",
]
