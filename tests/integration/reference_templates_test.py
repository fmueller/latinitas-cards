"""Reference note-type publication checks.

External expectations are written as literal data — the note-type field order,
the ten template fronts, the docs-embedded copy, and the synthetic
missing-form eligibility sets — instead of being derived from the production
helpers, so schema, registry, or guidance drift cannot silently re-authorize
itself.
"""

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from latinitas_cards.cards import TEMPLATE_REGISTRY, TEMPLATE_REGISTRY_DIGEST
from latinitas_cards.destination_state import _digest
from latinitas_cards.generation import generate_learning_object_notes
from latinitas_cards.notes import AUTHORITATIVE_NOTE_FIELDS, CSV_EXPORT_FIELD_NAMES
from latinitas_cards.profile import DeckProfile, SourceIdentityConfig
from latinitas_cards.reference_templates import (
    NOMINAL_BACK_VARIANTS,
    REFERENCE_BACK_VARIANTS,
    REFERENCE_CARD_CSS,
    REFERENCE_CARD_TEMPLATES,
    REFERENCE_NOTE_TYPE_FIELDS,
    reference_setup_markdown,
)
from latinitas_cards.sources import CanonicalSourceRecord, SourceProvenance

DOCS_PATH = Path(__file__).parents[2] / "docs" / "reference-note-type.md"
EXPORT_DOCS_PATH = Path(__file__).parents[2] / "docs" / "deterministic-csv-export.md"
README_PATH = Path(__file__).parents[2] / "README.md"

EXPECTED_NOTE_TYPE_FIELDS = (
    "LatinitasID",
    "Lemma",
    "Principal Parts",
    "Meaning",
    # Tags is deliberately absent: it is the special CSV transport column.
    "Source ID",
    "Source Scope",
    "Source Kind",
    "Source Location",
    "Source Path",
    "Note Schema",
    "Generator",
    "Profile",
    "CompletionPresentEnabled",
    "CompletionPresentPrompt",
    "CompletionPresentAnswer",
    "CompletionInfinitiveEnabled",
    "CompletionInfinitivePrompt",
    "CompletionInfinitiveAnswer",
    "CompletionPerfectEnabled",
    "CompletionPerfectPrompt",
    "CompletionPerfectAnswer",
    "CompletionPPPEnabled",
    "CompletionPPPPrompt",
    "CompletionPPPAnswer",
    "CompletionSupineEnabled",
    "CompletionSupinePrompt",
    "CompletionSupineAnswer",
    "RecognitionPresentEnabled",
    "RecognitionPresentPrompt",
    "RecognitionPresentAnswer",
    "RecognitionInfinitiveEnabled",
    "RecognitionInfinitivePrompt",
    "RecognitionInfinitiveAnswer",
    "RecognitionPerfectEnabled",
    "RecognitionPerfectPrompt",
    "RecognitionPerfectAnswer",
    "RecognitionPPPEnabled",
    "RecognitionPPPPrompt",
    "RecognitionPPPAnswer",
    "RecognitionSupineEnabled",
    "RecognitionSupinePrompt",
    "RecognitionSupineAnswer",
    "Personal Notes",
)

EXPECTED_TEMPLATE_IDENTITIES = (
    ("Completion Present", "principal_part_completion:present_1s", 0),
    ("Completion Infinitive", "principal_part_completion:present_infinitive", 1),
    ("Completion Perfect", "principal_part_completion:perfect_1s", 2),
    ("Completion PPP", "principal_part_completion:perfect_passive_participle", 3),
    ("Completion Supine", "principal_part_completion:supine", 4),
    ("Recognition Present", "principal_part_recognition:present_1s", 5),
    ("Recognition Infinitive", "principal_part_recognition:present_infinitive", 6),
    ("Recognition Perfect", "principal_part_recognition:perfect_1s", 7),
    ("Recognition PPP", "principal_part_recognition:perfect_passive_participle", 8),
    ("Recognition Supine", "principal_part_recognition:supine", 9),
)

EXPECTED_FRONTS = {
    "Completion Present": "{{#CompletionPresentEnabled}}{{CompletionPresentPrompt}}{{/CompletionPresentEnabled}}",
    "Completion Infinitive": (
        "{{#CompletionInfinitiveEnabled}}{{CompletionInfinitivePrompt}}{{/CompletionInfinitiveEnabled}}"
    ),
    "Completion Perfect": "{{#CompletionPerfectEnabled}}{{CompletionPerfectPrompt}}{{/CompletionPerfectEnabled}}",
    "Completion PPP": "{{#CompletionPPPEnabled}}{{CompletionPPPPrompt}}{{/CompletionPPPEnabled}}",
    "Completion Supine": "{{#CompletionSupineEnabled}}{{CompletionSupinePrompt}}{{/CompletionSupineEnabled}}",
    "Recognition Present": "{{#RecognitionPresentEnabled}}{{RecognitionPresentPrompt}}{{/RecognitionPresentEnabled}}",
    "Recognition Infinitive": (
        "{{#RecognitionInfinitiveEnabled}}{{RecognitionInfinitivePrompt}}{{/RecognitionInfinitiveEnabled}}"
    ),
    "Recognition Perfect": "{{#RecognitionPerfectEnabled}}{{RecognitionPerfectPrompt}}{{/RecognitionPerfectEnabled}}",
    "Recognition PPP": "{{#RecognitionPPPEnabled}}{{RecognitionPPPPrompt}}{{/RecognitionPPPEnabled}}",
    "Recognition Supine": "{{#RecognitionSupineEnabled}}{{RecognitionSupinePrompt}}{{/RecognitionSupineEnabled}}",
}

MISSING_FORM_EXAMPLES = (
    (
        "ferō",
        "ferō — ferre — tulī — lātum",
        ("present_1s", "present_infinitive", "perfect_1s", "supine"),
        (
            "Completion Present",
            "Completion Infinitive",
            "Completion Perfect",
            "Recognition Present",
            "Recognition Infinitive",
            "Recognition Perfect",
        ),
    ),
    (
        "ferō",
        "ferō — ferre —  — ",
        ("present_1s", "present_infinitive", "perfect_1s", "perfect_passive_participle"),
        (
            "Completion Present",
            "Completion Infinitive",
            "Recognition Present",
            "Recognition Infinitive",
        ),
    ),
    (
        "amō",
        "amō — amāre — <b></b> — amātum",
        ("present_1s", "present_infinitive", "perfect_1s", "supine"),
        (
            "Completion Present",
            "Completion Infinitive",
            "Recognition Present",
            "Recognition Infinitive",
        ),
    ),
)


def test_reference_note_type_fields_are_the_exact_non_transport_schema_order() -> None:
    assert REFERENCE_NOTE_TYPE_FIELDS == EXPECTED_NOTE_TYPE_FIELDS
    assert REFERENCE_NOTE_TYPE_FIELDS[0] == "LatinitasID"
    assert REFERENCE_NOTE_TYPE_FIELDS[-1] == "Personal Notes"
    assert "Tags" not in REFERENCE_NOTE_TYPE_FIELDS
    transport_fields = tuple(field.name for field in AUTHORITATIVE_NOTE_FIELDS if field.ownership == "transport")
    assert transport_fields == ("Tags",)


def test_reference_note_type_fields_align_with_the_exported_csv_columns() -> None:
    # The exported CSV keeps Tags at column 5 and never offers Personal Notes;
    # the note type keeps Personal Notes and has no Tags field.
    assert CSV_EXPORT_FIELD_NAMES[4] == "Tags"
    assert CSV_EXPORT_FIELD_NAMES[:4] + CSV_EXPORT_FIELD_NAMES[5:] + ("Personal Notes",) == EXPECTED_NOTE_TYPE_FIELDS
    assert "Personal Notes" not in CSV_EXPORT_FIELD_NAMES
    assert "Tags" not in EXPECTED_NOTE_TYPE_FIELDS


def test_one_wholly_guarded_template_per_frozen_registry_slot() -> None:
    identities = tuple(
        (template.slot.template_name, template.slot.semantic_key, template.slot.ordinal)
        for template in REFERENCE_CARD_TEMPLATES
    )
    assert identities == EXPECTED_TEMPLATE_IDENTITIES
    assert len(REFERENCE_CARD_TEMPLATES) == len(TEMPLATE_REGISTRY) == 10

    for template in REFERENCE_CARD_TEMPLATES:
        name = template.slot.template_name
        enabled = name.replace(" ", "") + "Enabled"
        assert template.front == EXPECTED_FRONTS[name]
        assert re.fullmatch(r"\{\{#\w+Enabled\}\}\{\{\w+Prompt\}\}\{\{/\w+Enabled\}\}", template.front)
        # The whole back is guarded by the same per-card eligibility field and
        # renders the managed answer, shared context, and shared Personal Notes.
        assert template.back.startswith(f"{{{{#{enabled}}}}}")
        assert template.back.endswith(f"{{{{/{enabled}}}}}")
        for referenced in re.findall(r"\{\{[#/]?([\w ]+)\}\}", template.back):
            assert referenced in EXPECTED_NOTE_TYPE_FIELDS
        assert "{{#Meaning}}" in template.back and "{{/Meaning}}" in template.back
        assert "{{#Personal Notes}}" in template.back and "{{/Personal Notes}}" in template.back
        assert template.slot.prompt_field not in template.back


def test_published_back_variants_are_the_approved_ones() -> None:
    contract = Path(__file__).parents[2] / "docs/examples/v0.5.1-contracts/reference-setup.json"
    approved = json.loads(contract.read_text())
    assert {name: _digest(list(backs)) for name, backs in REFERENCE_BACK_VARIANTS.items()} == approved["back_variants"]
    assert REFERENCE_BACK_VARIANTS["inline-1"] == tuple(template.back for template in REFERENCE_CARD_TEMPLATES)
    example = approved["example"]
    assert REFERENCE_BACK_VARIANTS[example["back_variant"]][0] == example["templates"][0]["back"]


def test_meaning_control_toggles_with_enter_and_space_and_releases_the_focus_for_other_keys() -> None:
    controls: set[str] = set()

    class Summary(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "summary":
                controls.add(json.dumps(dict(attrs)))

    for variants in (REFERENCE_BACK_VARIANTS, NOMINAL_BACK_VARIANTS):
        for name in ("disclosure-de-1", "disclosure-en-1"):
            for back in variants[name]:
                assert back.count("<summary ") == 1
                Summary().feed(back)
    (control,) = controls
    # Without an input context, Anki takes Enter and Space as grades before the page sees them.
    assert json.loads(control)["contenteditable"] == "true"
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to execute the exported HTML event handlers")
    subprocess.run(
        [
            node,
            "-e",
            """
const assert = require('node:assert/strict');
const attrs = JSON.parse(process.argv[1]);
const handle = new Function('event', attrs.onkeydown);
function press(key, options = {}, open = false) {
    const seen = [];
    const summary = {parentElement: {open}, blur() {seen.push('blur')}, focus() {seen.push('focus')}};
    handle.call(summary, {key, target: summary, repeat: false, altKey: false, ctrlKey: false, metaKey: false,
        shiftKey: false, preventDefault() {seen.push('prevent')}, stopPropagation() {seen.push('stop')}, ...options});
    return [summary.parentElement.open !== open, ...seen];
}
// Without the focus in between, Shift+Tab after a click would stop at the control again.
const released = [false, 'blur', 'focus', 'blur'];
for (const key of ['Enter', ' ']) {
    for (const open of [false, true]) {
        assert.deepEqual(press(key, {}, open), [true, 'prevent', 'stop']);
        assert.deepEqual(press(key, {repeat: true}, open), [false, 'prevent', 'stop']);
    }
    // Shift can still be held after Shift+Tab.
    assert.deepEqual(press(key, {shiftKey: true}), [true, 'prevent', 'stop']);
}
for (const key of ['1', '2', '3', '4', 'u', 'e', '-', 'Escape']) assert.deepEqual(press(key), released);
const chords = [['Shift', 'shiftKey'], ['@', 'shiftKey'], ['Control', 'ctrlKey'], ['z', 'ctrlKey']];
for (const [key, modifier] of chords)
    assert.deepEqual(press(key, {[modifier]: true}), released);
for (const shiftKey of [false, true]) assert.deepEqual(press('Tab', {shiftKey}), [false]);
assert.deepEqual(press('3', {target: {}}), [false]);
for (const name of ['onbeforeinput', 'onpaste', 'ondrop'])
    assert.equal(new Function('event', attrs[name]).call({}, {}), false);
// Text of an input method arrives although beforeinput refuses it.
const label = {textContent: 'Meaning'};
for (const text of ['Meaning\u4f60', 'Mean\u4f60ing']) {
    new Function(attrs.onfocus).call(label);
    label.textContent = text;
    new Function(attrs.oninput).call(label);
    assert.equal(label.textContent, 'Meaning');
}
""",
            control,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_back_css_classes_exist_in_the_shared_styling() -> None:
    for style_class in ("latinitas-answer", "latinitas-context", "latinitas-personal-notes"):
        assert f".{style_class}" in REFERENCE_CARD_CSS
    assert ".latinitas-prompt" not in REFERENCE_CARD_CSS


def test_docs_publish_the_generated_reference_setup_verbatim() -> None:
    docs = DOCS_PATH.read_text(encoding="utf-8")
    begin_marker = "<!-- latinitas-reference-setup begin -->\n"
    begin = docs.index(begin_marker) + len(begin_marker)
    end = docs.index("<!-- latinitas-reference-setup end -->")
    published = docs[begin:end].strip("\n")
    generated = reference_setup_markdown().strip("\n")
    assert published == generated
    for version_evidence in ("Reference styling `v4`", "v1", TEMPLATE_REGISTRY_DIGEST):
        assert version_evidence in generated
    for field_name in EXPECTED_NOTE_TYPE_FIELDS:
        assert f"\n{field_name}\n" in generated
    for front in EXPECTED_FRONTS.values():
        assert front in generated


@pytest.mark.skipif(shutil.which("agent-browser") is None, reason="Chromium/agent-browser is optional")
def test_reference_answer_context_and_personal_notes_remain_readable(tmp_path: Path) -> None:
    def luminance(rgb: list[int]) -> float:
        channels = [value / 255 for value in rgb]
        linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
        return sum(value * weight for value, weight in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))

    def browser(*arguments: str) -> str:
        return subprocess.check_output(["agent-browser", "--session", "reference-context", *arguments], text=True)

    try:
        for template in (REFERENCE_CARD_TEMPLATES[0], REFERENCE_CARD_TEMPLATES[5]):
            markup = re.sub(r"\{\{[#/][^}]+\}\}", "", template.back)
            for field, value in {
                template.slot.answer_field: "amō",
                "Lemma": "amō",
                "Principal Parts": "amō — amāre — amāvī — amātum",
                "Meaning": "love",
                "Personal Notes": "Remember the long vowel.",
            }.items():
                markup = markup.replace("{{" + field + "}}", value)
            page = tmp_path / "card.html"
            page.write_text(
                '<!doctype html><meta charset="utf-8"><style>'
                + REFERENCE_CARD_CSS
                # Native Anki supplies its own night body colors; the reference text is transparent.
                + ".card.nightMode { color: #ffffff; background-color: #2c2c2c; }"
                + '</style><body class="card">'
                + markup
                + "</body>"
            )
            browser("open", page.as_uri())
            browser("set", "viewport", "1280", "720", "2")
            for night in (False, True, False):
                actual = json.loads(
                    browser(
                        "eval",
                        r"""(() => {
                            document.body.className = CLASS;
                            const rgb = value => value.match(/\d+/g).slice(0, 3).map(Number);
                            return [...document.querySelectorAll('.latinitas-context,.latinitas-personal-notes')]
                                .map(e => [e.innerText, rgb(getComputedStyle(e).color),
                                    rgb(getComputedStyle(document.body).backgroundColor)]);
                        })()""".replace("CLASS", json.dumps("card nightMode" if night else "card")),
                    )
                )
                assert [item[0] for item in actual] == [
                    "amō · amō — amāre — amāvī — amātum · love",
                    "Remember the long vowel.",
                ]
                for text, foreground, background in actual:
                    light, dark = sorted((luminance(foreground), luminance(background)), reverse=True)
                    contrast = (light + 0.05) / (dark + 0.05)
                    assert contrast >= 4.5, (template.slot.recipe, night, text, contrast)
    finally:
        browser("close")


def _eligible_templates(lemma: str, forms: str, roles: tuple[str, ...]) -> tuple[str, ...]:
    profile = DeckProfile.default(
        note_type="Latin vocabulary",
        lexical_entry_field="Lemma",
        principal_parts_field="Principal parts",
        meaning_field="German gloss",
        source_identity=SourceIdentityConfig(strategy="source_id_field", field="Source ID"),
        principal_part_roles=roles,
        separators=(" — ",),
        selected_recipes=("principal_part_completion", "principal_part_recognition"),
    )
    record = CanonicalSourceRecord(
        source_kind="csv",
        note_type=profile.note_type,
        fields={
            "Source ID": "entry-1",
            profile.fields.lexical_entry_field: lemma,
            profile.fields.principal_parts_field: forms,
            "German gloss": "tragen",
        },
        provenance=SourceProvenance(source_path=Path("fixture.csv"), location="row 2", row_number=2),
        source_identity="entry-1",
    )
    result = generate_learning_object_notes((record,), profile, source_scope="scope-reference")
    assert len(result.notes) == 1
    note = result.notes[0]
    return tuple(card.slot.template_name for card in note.cards if card.eligible)


def test_missing_form_examples_match_generated_eligibility_and_the_published_table() -> None:
    docs = DOCS_PATH.read_text(encoding="utf-8")
    for lemma, forms, roles, expected in MISSING_FORM_EXAMPLES:
        eligible = _eligible_templates(lemma, forms, roles)
        assert eligible == expected
        published_rows = [line for line in docs.splitlines() if line.startswith(f"| `{forms}` |")]
        assert len(published_rows) == 1, f"expected exactly one docs example row for {forms!r}"
        assert ", ".join(roles) in published_rows[0]
        assert ", ".join(expected) in published_rows[0]


def test_readme_documents_the_reference_setup_guide() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    assert (
        "[Reference note type and safe import]"
        "(https://github.com/fmueller/latinitas-cards/blob/main/docs/reference-note-type.md)" in readme
    )


TAG_WARNING_REFERENCE_PINS = (
    "can replace destination-only manual tags",
    "removes a manually added tag and restores a removed exported tag",
    "tag-only reimport whose row is unchanged in every managed field is reported by",
    "Anki as **Skipped** and retains the manual tag",
    "Do not rely on either direction: treat every reimport as tag-destructive",
    "back up the collection",
    "destination-aware tag merging",
)

TAG_WARNING_EXPORT_PINS = (
    "Native tag-boundary verification (v0.1.0, Anki 26.09.3, current learning-object model)",
    "a disposable synthetic collection of the two complete objects",
    "was reported by Anki as Skipped and left the manually added destination-only tag in place",
    "updated that note and removed the manually added tag",
    "every card and review-log row stayed identical",
    "the other note's Personal Notes were preserved",
    "treat every reimport as tag-destructive",
)

OVERSTATED_TAG_CLAIM = re.compile(r"even (when|if) (every )?(other )?managed fields? (is|are) unchanged")


def _normalized_docs(text: str) -> str:
    unwrapped = "\n".join(line.removeprefix("> ") for line in text.splitlines())
    return " ".join(unwrapped.split())


def test_docs_record_the_native_tag_replacement_boundary_instead_of_a_universal_claim() -> None:
    reference = _normalized_docs(DOCS_PATH.read_text(encoding="utf-8"))
    export_text = _normalized_docs(EXPORT_DOCS_PATH.read_text(encoding="utf-8"))
    for pin in TAG_WARNING_REFERENCE_PINS:
        assert pin in reference, pin
    for pin in TAG_WARNING_EXPORT_PINS:
        assert pin in export_text, pin
    assert not OVERSTATED_TAG_CLAIM.search(reference), "reference-note-type.md"
    assert not OVERSTATED_TAG_CLAIM.search(export_text), "deterministic-csv-export.md"
    assert "26.9.3" not in reference, "reference-note-type.md"
    assert "26.9.3" not in export_text, "deterministic-csv-export.md"
