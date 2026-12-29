"""The manual reference note-type setup derived from the authoritative contract.

T-033 consumes the T-029/T-030 generated-schema and slot contract; this module
never redefines a field or slot.  The reference field list, the guarded card
templates, and the shared styling are derived from the authoritative note
schema and the frozen template registry, so the published manual setup cannot
drift from what the exporter emits.  This is manual reference material for the
docs, ``reference-setup`` and the package comparison, not automated note-type
provisioning (that is v0.6.0 roadmap work).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

from .cards import TEMPLATE_REGISTRY, TEMPLATE_REGISTRY_DIGEST, TEMPLATE_REGISTRY_VERSION, CardSlot
from .nominal_cards import (
    NOMINAL_FIELDS,
    NOMINAL_LAYOUT,
    NOMINAL_REGISTRY,
    NOMINAL_REGISTRY_DIGEST,
    NOMINAL_REGISTRY_VERSION,
)
from .notes import AUTHORITATIVE_NOTE_FIELDS, NOTE_SCHEMA_VERSION
from .profile import DEFAULT_GENERATED_NOTE_TYPE, DEFAULT_NOMINAL_NOTE_TYPE
from .terminology import CardLanguage, card_language

#: The note type covers every authoritative field except transport metadata:
#: `Tags` stays the special CSV tags column, never a regular note field.
REFERENCE_NOTE_TYPE_FIELDS: tuple[str, ...] = tuple(
    field.name for field in AUTHORITATIVE_NOTE_FIELDS if field.ownership != "transport"
)


@dataclass(frozen=True, slots=True)
class ReferenceCardTemplate:
    """One copyable card template of the reference note type."""

    slot: CardSlot
    front: str
    back: str


def _front(slot: CardSlot) -> str:
    return f"{{{{#{slot.enabled_field}}}}}{{{{{slot.prompt_field}}}}}{{{{/{slot.enabled_field}}}}}"


def _back(slot: CardSlot, forms_field: str = "Principal Parts") -> str:
    return (
        f"{{{{#{slot.enabled_field}}}}}\n"
        f'<div class="latinitas-answer">{{{{{slot.answer_field}}}}}</div>\n'
        f'<div class="latinitas-context">{{{{Lemma}}}} &#183; {{{{{forms_field}}}}}'
        "{{#Meaning}} &#183; {{Meaning}}{{/Meaning}}</div>\n"
        '{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}\n'
        f"{{{{/{slot.enabled_field}}}}}"
    )


REFERENCE_CARD_TEMPLATES: tuple[ReferenceCardTemplate, ...] = tuple(
    ReferenceCardTemplate(slot=slot, front=_front(slot), back=_back(slot)) for slot in TEMPLATE_REGISTRY
)

# Qt handles reviewer shortcuts before DOM keydown unless focus is in an input context.
# Keep that context non-editable via beforeinput/paste/drop.
DISCLOSURE_SUMMARY_ATTRIBUTES = (
    'contenteditable="true" spellcheck="false" '
    'onbeforeinput="return false" onpaste="return false" ondrop="return false" '
    'onkeydown="if (event.target !== this || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) '
    "return; "
    "if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); event.stopPropagation(); "
    'if (!event.repeat) this.parentElement.open = !this.parentElement.open;}"'
)

# The Meaning control of the deck backs also releases the focus for every key except Enter, Space and Tab, so that
# review keys work. In Anki 26.9.3, after a click, a plain blur() lets Shift+Tab stop at the control again, and focus()
# on the focused control does nothing; hence blur, focus, blur.
# A page cannot refuse the text of an input method, so oninput puts the label back.
# The acceptance panel keeps the text above, because accepted cards are bound to its bytes.
_MEANING_SUMMARY_ATTRIBUTES = (
    'contenteditable="true" spellcheck="false" '
    'onbeforeinput="return false" onpaste="return false" ondrop="return false" '
    'onfocus="this.label ??= this.textContent" oninput="this.textContent = this.label" '
    "onkeydown=\"if (event.target !== this || event.key === 'Tab') return; "
    "if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); event.stopPropagation(); "
    "if (!event.repeat) this.parentElement.open = !this.parentElement.open;} "
    'else {this.blur(); this.focus({preventScroll: true}); this.blur();}"'
)


def _disclosure_back(slot: CardSlot, language: CardLanguage, forms_field: str = "Principal Parts") -> str:
    label = "Meaning" if language == "en" else "Bedeutung"
    return (
        f"{{{{#{slot.enabled_field}}}}}\n"
        f'<div class="latinitas-answer">{{{{{slot.answer_field}}}}}</div>\n'
        f'<div class="latinitas-context">{{{{Lemma}}}} &#183; {{{{{forms_field}}}}}</div>\n'
        f'{{{{#Meaning}}}}<details class="latinitas-context" lang="{language}">'
        f"<summary {_MEANING_SUMMARY_ATTRIBUTES}>{label}</summary>"
        "<div>{{Meaning}}</div></details>{{/Meaning}}\n"
        '{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}\n'
        f"{{{{/{slot.enabled_field}}}}}"
    )


#: Published backs of layout 3 in registry order. A released set never changes; a new wording needs a new name.
REFERENCE_BACK_VARIANTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "inline-1": tuple(template.back for template in REFERENCE_CARD_TEMPLATES),
        "disclosure-de-1": tuple(_disclosure_back(slot, "de") for slot in TEMPLATE_REGISTRY),
        "disclosure-en-1": tuple(_disclosure_back(slot, "en") for slot in TEMPLATE_REGISTRY),
    }
)


_NOMINAL_FORMS = "Dictionary Form"
NOMINAL_CARD_TEMPLATES: tuple[ReferenceCardTemplate, ...] = tuple(
    ReferenceCardTemplate(slot, _front(slot), _back(slot, _NOMINAL_FORMS)) for slot in NOMINAL_REGISTRY
)
#: Published backs of ``nominal-v1`` in registry order, under the same names and rules.
NOMINAL_BACK_VARIANTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "inline-1": tuple(template.back for template in NOMINAL_CARD_TEMPLATES),
        "disclosure-de-1": tuple(_disclosure_back(slot, "de", _NOMINAL_FORMS) for slot in NOMINAL_REGISTRY),
        "disclosure-en-1": tuple(_disclosure_back(slot, "en", _NOMINAL_FORMS) for slot in NOMINAL_REGISTRY),
    }
)


def reference_back_variant(meaning_back: str, language_tag: str) -> str:
    """Name the published backs that show the meaning as the profile asks."""
    return f"disclosure-{card_language(language_tag)}-1" if meaning_back == "disclosure" else "inline-1"


def manual_back_step(meaning_back: str, language_tag: str, *, nominal: bool = False) -> str:
    """The step in Anki that a profile setting cannot do, to append to a printed value."""
    if meaning_back == "inline":
        return ""
    variant = reference_back_variant(meaning_back, language_tag)
    backs, guide = "ten card backs", "docs/reference-note-type.md"
    if nominal:
        backs, guide = "ten verb and 19 nominal card backs", f"{guide}, docs/nominal-cards.md"
    return f"; replace the {backs} in Anki by hand with {variant} ({guide})"


REFERENCE_STYLE_VERSION = 4

REFERENCE_CARD_CSS = """\
/* Latinitas reference styling v4; morphology markup v1. Manual setup only. */
.card {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 22px;
  text-align: center;
  color: #1a1a1a;
  background-color: #ffffff;
}

.latinitas-answer {
  font-size: 30px;
  font-weight: bold;
}

.latinitas-context {
  margin-top: 0.6em;
  font-size: 18px;
  color: #444444;
}

.latinitas-personal-notes {
  margin-top: 1em;
  padding-top: 0.5em;
  border-top: 1px solid #cccccc;
  font-size: 16px;
  font-style: italic;
  color: #666666;
  text-align: left;
}

/* Surrounding text follows the client, independently of fixed panel appearance. */
.nightMode .latinitas-context {
  color: #dddddd;
}
.nightMode .latinitas-personal-notes {
  color: #bbbbbb;
}

.morphology-v1 {
  --stem: #356357;
  --marker: #785523;
  --ending: #5d5079;
  margin: 0.8em auto 0;
  padding: 1em;
  max-width: 42em;
  font-size: 18px;
  line-height: 1.5;
  font-weight: normal;
  text-align: left;
  color: #222222;
  background: #f7f7f4;
  border: 1px solid #bdbdb7;
  border-radius: 0.3em;
  overflow-wrap: anywhere;
}
/* Both Desktop and AnkiMobile use .nightMode; fixed modes do not follow it.
   :where keeps specificity equal to monochrome's later variable override. */
.morphology-v1.morphology-dark,
.nightMode .morphology-v1:where(:not(.morphology-light):not(.morphology-dark)) {
  --stem: #9bc9b9;
  --marker: #e1bf85;
  --ending: #c4b5e1;
  color: #eeeeee;
  background: #222526;
  border-color: #666666;
}
.morphology-v1.morphology-monochrome {
  --stem: currentColor;
  --marker: currentColor;
  --ending: currentColor;
}
.morphology-lemma { font-style: italic; }
.morphology-stem { color: var(--stem); font-weight: bold; }
.morphology-marker { color: var(--marker); border-bottom: 1px dotted; }
.morphology-ending { color: var(--ending); text-decoration: underline; }
.tested-form-explanation, .related-stems { margin-top: 0.5em; }
.morphology-v1 summary, .morphology-static h3 {
  margin: 0.8em 0 0.3em;
  font-size: 1em;
  font-weight: bold;
}
.morphology-v1 summary { cursor: pointer; }
.morphology-role { margin: 0.4em 0; }
"""


#: SHA-256 of every published ``REFERENCE_CARD_CSS``, by style version. A changed text needs a new version here.
PUBLISHED_CSS_SHA256: Mapping[str, str] = MappingProxyType(
    {
        "1": "33537b058efb761197355cfa32fc66745eaf2c5bdb0ddb65eab0a4166f265bad",  # v0.1.0 and v0.1.1
        "2": "a038b778ed678d932d44ec27714d387e9d5b786675a1c5d4d1e2f1d10649d752",  # v0.2.0
        "3": "a8c7933902ec92d57d52579c9bb188b597241e8daf1ac82b9e8badee385033a8",  # commit 3937d89, never released
        "4": "18cd5b7d2e5b50f90ac017db225d49f7ff11fa57a35058487300e4b56457945e",  # since v0.2.1
    }
)


@dataclass(frozen=True, slots=True)
class ReferenceLayout:
    """One published note type with everything that a learner needs to build it."""

    version: str
    note_type: str
    cards: str
    registry_version: int
    registry_digest: str
    fields: tuple[str, ...]
    templates: tuple[ReferenceCardTemplate, ...]
    back_variants: Mapping[str, tuple[str, ...]]

    def with_backs(self, variant: str) -> tuple[ReferenceCardTemplate, ...]:
        backs = self.back_variants[variant]
        return tuple(replace(template, back=back) for template, back in zip(self.templates, backs, strict=True))


LayoutName = Literal["verb", "nominal"]
REFERENCE_LAYOUTS: Mapping[LayoutName, ReferenceLayout] = MappingProxyType(
    {
        "verb": ReferenceLayout(
            version=NOTE_SCHEMA_VERSION,
            note_type=DEFAULT_GENERATED_NOTE_TYPE,
            cards="verb cards",
            registry_version=TEMPLATE_REGISTRY_VERSION,
            registry_digest=TEMPLATE_REGISTRY_DIGEST,
            fields=REFERENCE_NOTE_TYPE_FIELDS,
            templates=REFERENCE_CARD_TEMPLATES,
            back_variants=REFERENCE_BACK_VARIANTS,
        ),
        "nominal": ReferenceLayout(
            version=NOMINAL_LAYOUT,
            note_type=DEFAULT_NOMINAL_NOTE_TYPE,
            cards="noun and adjective cards",
            registry_version=NOMINAL_REGISTRY_VERSION,
            registry_digest=NOMINAL_REGISTRY_DIGEST,
            fields=NOMINAL_FIELDS,
            templates=NOMINAL_CARD_TEMPLATES,
            back_variants=NOMINAL_BACK_VARIANTS,
        ),
    }
)


def reference_setup_data(layout: ReferenceLayout, variant: str) -> dict[str, object]:
    """The setup of one layout and one set of backs in the ``latinitas-reference-setup`` format."""
    return {
        "format": "latinitas-reference-setup",
        "version": 1,
        "layout": layout.version,
        "back_variant": variant,
        "css_version": str(REFERENCE_STYLE_VERSION),
        "css": REFERENCE_CARD_CSS,
        "css_sha256": hashlib.sha256(REFERENCE_CARD_CSS.encode()).hexdigest(),
        "registry_digest": layout.registry_digest,
        "fields": list(layout.fields),
        "templates": [
            {
                "name": template.slot.template_name,
                "ordinal": template.slot.ordinal,
                "semantic_key": template.slot.semantic_key,
                "front": template.front,
                "back": template.back,
            }
            for template in layout.with_backs(variant)
        ],
    }


def reference_setup_steps(layout: ReferenceLayout, variant: str) -> str:
    """The same setup as instructions that a learner can follow in Anki without any other document."""
    count, first = len(layout.templates), layout.templates[0].slot.template_name
    where = "inside" if layout.version == NOMINAL_LAYOUT else "outside"
    return "\n".join(
        [
            f"# Note type for {layout.cards}",
            "",
            "Create this note type in Anki yourself. This command changes nothing in Anki.",
            "",
            "1. Under Tools > Manage Note Types, add a note type based on Basic. Name it",
            f"   `{layout.note_type}`. If your profile has another name in `generated_note_type`",
            f"   {where} its `nominal` section, use that name.",
            "2. Under Fields, create exactly the fields listed below, in this order, and no others.",
            f"3. Under Cards, create exactly {count} card types in the order below. Rename `Card 1`, which Basic",
            "   already has, to the first name and add the others. The name is the first text in each heading,",
            f"   such as `{first}`; you do not need the rest. Paste the front and the back of each one.",
            "4. Under Styling, replace the whole text with the styling below. All card types share it.",
            "",
            "If you already have cards of this note type, back up your collection before you change it.",
            "Replace backs only as a complete set, and never change a field, a name, the order or a front.",
            "",
            f"### Fields ({len(layout.fields)}, exact order)",
            "",
            "```text",
            *layout.fields,
            "```",
            "",
            f"### Card templates ({count}, exact order)",
            "",
            *(block.replace("&#8212;", "-") for block in _template_blocks(layout.with_backs(variant))),
            "### Styling",
            "",
            "```css",
            REFERENCE_CARD_CSS.rstrip("\n"),
            "```",
            "",
            "### Versions",
            "",
            "You need these only for questions about this setup.",
            "",
            f"Layout `{layout.version}`, template registry `v{layout.registry_version}` "
            f"(`{layout.registry_digest}`), backs `{variant}`, styling version {REFERENCE_STYLE_VERSION}.",
        ]
    )


def _template_blocks(templates: tuple[ReferenceCardTemplate, ...]) -> list[str]:
    lines = []
    for template in templates:
        slot = template.slot
        lines += [
            f"#### `{slot.template_name}` &#8212; ordinal {slot.ordinal} &#8212; `{slot.semantic_key}`",
            *("", "Front:", "", "```html", template.front, "```"),
            *("", "Back:", "", "```html", template.back, "```", ""),
        ]
    return lines


def nominal_setup_markdown() -> str:
    """Render the copyable setup of the noun and adjective note type for its published guide."""

    def context(variant: str) -> str:
        # Everything between the answer and the personal notes; it is the same in every back of a set.
        return "\n".join(NOMINAL_BACK_VARIANTS[variant][0].split("\n")[2:-2])

    lines = [
        f"Setup of layout `{NOMINAL_LAYOUT}`, template registry `v{NOMINAL_REGISTRY_VERSION}` "
        f"(digest `{NOMINAL_REGISTRY_DIGEST}`).",
        "This block is generated; a test fails if this copy drifts. Do not edit it by hand.",
        "",
        f"### Fields ({len(NOMINAL_FIELDS)}, exact order)",
        "",
        "```text",
        *NOMINAL_FIELDS,
        "```",
        "",
        f"### Card templates ({len(NOMINAL_CARD_TEMPLATES)}, exact order)",
        "",
        *_template_blocks(NOMINAL_CARD_TEMPLATES),
        "### Backs that hide the meaning",
        "",
        "The backs above are the set `inline-1`. For another set, replace these lines in all",
        f"{len(NOMINAL_CARD_TEMPLATES)} backs and change nothing else:",
        "",
        "```html",
        context("inline-1"),
        "```",
    ]
    for variant, label in (("disclosure-de-1", "German label"), ("disclosure-en-1", "English label")):
        lines += ["", f"`{variant}`, {label}:", "", "```html", context(variant), "```"]
    return "\n".join(lines)


def reference_setup_markdown() -> str:
    """Render the copyable reference setup block for the published docs."""

    lines = [
        f"Reference setup for note schema `{NOTE_SCHEMA_VERSION}` and template registry "
        f"`v{TEMPLATE_REGISTRY_VERSION}` (digest `{TEMPLATE_REGISTRY_DIGEST}`).",
        "This block is generated from the authoritative contract; a test fails if this",
        "published copy drifts from it. Do not hand-edit inside the markers.",
        f"Reference styling `v{REFERENCE_STYLE_VERSION}` supports morphology markup `v1`.",
        "CSV carries managed markup, never installs CSS or provisions/rebinds templates.",
        "Existing destinations keep their own CSS and backs; a different field, template name,",
        "ordinal or front is blocked for separately reviewed manual setup. Replace backs only by",
        "hand and as a complete set of ten; never rewrite the front of a scheduled template.",
        "",
        f"### Reference fields ({len(REFERENCE_NOTE_TYPE_FIELDS)}, exact order)",
        "",
        "Create exactly these fields, in this order, on the dedicated note type.",
        "`LatinitasID` must stay the first field: Anki matches notes for update by the",
        "first field. `Personal Notes` stays last. `Tags` is deliberately absent: it is",
        "the special CSV transport column, never a note-type field.",
        "",
        "```text",
        *REFERENCE_NOTE_TYPE_FIELDS,
        "```",
        "",
        f"### Card templates ({len(REFERENCE_CARD_TEMPLATES)}, frozen registry order)",
        "",
        "Create one card template per entry below with exactly this name, front, and",
        "back. Every front is wholly guarded by its per-card `Enabled` field, so a form",
        "the exporter marks ineligible renders an empty front and creates no card",
        "instead of a blank or label-only card. Every back is guarded the same way and",
        "renders the managed answer, shared managed context (`Lemma`, `Principal Parts`,",
        "optional `Meaning`), and the note-level, user-owned `Personal Notes`.",
        "",
    ]
    lines.extend(_template_blocks(REFERENCE_CARD_TEMPLATES))
    lines.extend(
        [
            "### Shared styling (paste once into the note type's Styling)",
            "",
            "```css",
            REFERENCE_CARD_CSS.rstrip("\n"),
            "```",
            "",
            "### Back variants",
            "",
            "The backs above are the set `inline-1`. The sets below put `Meaning` into a closed",
            "disclosure and change nothing else; an empty `Meaning` shows no control. Names, fronts,",
            "fields and styling stay as above.",
        ]
    )
    for variant, label in (("disclosure-de-1", "German label"), ("disclosure-en-1", "English label")):
        lines.extend(["", f"#### `{variant}` &#8212; {label}"])
        for template, back in zip(REFERENCE_CARD_TEMPLATES, REFERENCE_BACK_VARIANTS[variant], strict=True):
            lines.extend(["", f"`{template.slot.template_name}`, back:", "", "```html", back, "```"])
    return "\n".join(lines)


__all__ = [
    "DISCLOSURE_SUMMARY_ATTRIBUTES",
    "NOMINAL_BACK_VARIANTS",
    "NOMINAL_CARD_TEMPLATES",
    "PUBLISHED_CSS_SHA256",
    "REFERENCE_BACK_VARIANTS",
    "REFERENCE_CARD_CSS",
    "REFERENCE_CARD_TEMPLATES",
    "REFERENCE_LAYOUTS",
    "REFERENCE_NOTE_TYPE_FIELDS",
    "LayoutName",
    "ReferenceCardTemplate",
    "ReferenceLayout",
    "manual_back_step",
    "nominal_setup_markdown",
    "reference_back_variant",
    "reference_setup_data",
    "reference_setup_markdown",
    "reference_setup_steps",
]
