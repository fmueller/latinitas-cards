"""The manual reference note-type setup derived from the authoritative contract.

T-033 consumes the T-029/T-030 generated-schema and slot contract; this module
never redefines a field or slot.  The reference field list, the guarded card
templates, and the shared styling are derived from the authoritative note
schema and the frozen template registry, so the published manual setup cannot
drift from what the exporter emits.  This is manual reference material for the
docs, not automated note-type provisioning (that is v0.6.0 roadmap work).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .cards import TEMPLATE_REGISTRY, TEMPLATE_REGISTRY_DIGEST, TEMPLATE_REGISTRY_VERSION, CardSlot
from .nominal_cards import (
    NOMINAL_FIELDS,
    NOMINAL_LAYOUT,
    NOMINAL_REGISTRY,
    NOMINAL_REGISTRY_DIGEST,
    NOMINAL_REGISTRY_VERSION,
)
from .notes import AUTHORITATIVE_NOTE_FIELDS, NOTE_SCHEMA_VERSION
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


def _disclosure_back(slot: CardSlot, language: CardLanguage, forms_field: str = "Principal Parts") -> str:
    label = "Meaning" if language == "en" else "Bedeutung"
    return (
        f"{{{{#{slot.enabled_field}}}}}\n"
        f'<div class="latinitas-answer">{{{{{slot.answer_field}}}}}</div>\n'
        f'<div class="latinitas-context">{{{{Lemma}}}} &#183; {{{{{forms_field}}}}}</div>\n'
        f'{{{{#Meaning}}}}<details class="latinitas-context" lang="{language}">'
        f"<summary {DISCLOSURE_SUMMARY_ATTRIBUTES}>{label}</summary>"
        "<div>{{Meaning}}</div></details>{{/Meaning}}\n"
        '{{#Personal Notes}}<div class="latinitas-personal-notes">{{Personal Notes}}</div>{{/Personal Notes}}\n'
        f"{{{{/{slot.enabled_field}}}}}"
    )


#: Published backs of layout 3 in registry order. A published set never changes; a new wording needs a new name.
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
    "REFERENCE_BACK_VARIANTS",
    "REFERENCE_CARD_CSS",
    "REFERENCE_CARD_TEMPLATES",
    "REFERENCE_NOTE_TYPE_FIELDS",
    "ReferenceCardTemplate",
    "manual_back_step",
    "nominal_setup_markdown",
    "reference_back_variant",
    "reference_setup_markdown",
]
