"""Thin CLI entry point for assisted deck-profile setup."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

import typer

from . import interaction
from .nominal_setup import detect_class_tags, nominal_summary
from .parsing_setup import ParsingCheck, check_parsing, detect_deponents, detect_parsing
from .profile import (
    DEFAULT_NOMINAL_NOTE_TYPE,
    DEFAULT_NOMINAL_RECIPES,
    DeckProfile,
    PrincipalPartLayout,
    ProfileOverrides,
    ProfileValidationError,
    has_user_terminology,
    load_profile,
    resolve_profile,
    suffix_warning,
)
from .profile_setup import (
    FieldChoiceRole,
    ProfileSetupError,
    ProfileSetupProposal,
    apply_profile_overrides,
    build_representative_examples,
    encode_unsafe_controls,
    forms_on_lines_warnings,
    profile_source_issues,
    propose_profile_from_inspection,
    reconfigure_proposal,
    safe_source_value,
)
from .reference_templates import manual_back_step
from .sources import CanonicalSourceError, SourceInspection, inspect_source
from .state_files import reject_state
from .terminology import terminology_language

_FIELD_CHOICE_PROMPTS: dict[FieldChoiceRole, tuple[str, str]] = {
    "lexical_entry": ("lexical-entry", "lexical_entry_field"),
    "principal_parts": ("principal-parts", "principal_parts_field"),
}


def setup(
    input: Annotated[
        Path,
        typer.Option(
            ...,
            help="Path to a CSV, .apkg, or .colpkg source to inspect",
            exists=True,
            readable=True,
        ),
    ],
    profile: Annotated[
        Path,
        typer.Option(help="JSON profile to read or save; use a name ending in .json"),
    ] = Path(".latinitas/profile.json"),
    note_type: Annotated[
        str | None,
        typer.Option(help="Explicit source note type override"),
    ] = None,
    lexical_entry_field: Annotated[
        str | None,
        typer.Option("--lexical-entry-field", "--lexical-field", help="Explicit lexical-entry field override"),
    ] = None,
    principal_parts_field: Annotated[
        str | None,
        typer.Option(help="Explicit principal-parts field override"),
    ] = None,
    include_source_tag: Annotated[
        str | None,
        typer.Option(help="Only generate from notes carrying this exact source tag, e.g. Verb"),
    ] = None,
    no_include_source_tag: Annotated[
        bool,
        typer.Option("--no-include-source-tag", help="Remove the saved source-tag filter"),
    ] = False,
    meaning_field: Annotated[
        str | None,
        typer.Option(help="Explicit optional meaning or German-gloss field override"),
    ] = None,
    without_meaning_field: Annotated[
        bool,
        typer.Option(help="Reject the optional meaning/gloss field proposal"),
    ] = False,
    meaning_front: Annotated[
        str | None,
        typer.Option(help="Meaning on completion and recognition fronts: show or hide"),
    ] = None,
    meaning_back: Annotated[
        str | None,
        typer.Option(
            help="Meaning on card backs: inline or disclosure; disclosure needs other backs, replaced in Anki by hand"
        ),
    ] = None,
    withheld_analysis: Annotated[
        str | None,
        typer.Option(help="Withheld analysis on answers: placeholders, neutral (one line) or hide"),
    ] = None,
    terminology: Annotated[
        str | None,
        typer.Option(help="Grammatical terms on answers: latin, or user for German or English by the language tag"),
    ] = None,
    separator: Annotated[
        list[str] | None,
        typer.Option("--separator", help="Principal-part separator; repeat for position-specific separators"),
    ] = None,
    role: Annotated[
        list[str] | None,
        typer.Option("--role", help="Named principal-part role; repeat in semantic order"),
    ] = None,
    usage_notes: Annotated[
        bool | None,
        typer.Option(
            "--usage-notes/--no-usage-notes",
            help="Separate recognized usage text such as + Dat. from forms and read a lone - as absent",
        ),
    ] = None,
    compound_pipes: Annotated[
        bool | None,
        typer.Option(
            "--compound-pipes/--no-compound-pipes", help="Read | inside a word as a compound marker, as in ab|esse"
        ),
    ] = None,
    pipe_alternatives: Annotated[
        bool | None,
        typer.Option("--pipe-alternatives/--no-pipe-alternatives", help="Read | as a separator of alternative forms"),
    ] = None,
    trailing_poet_hint: Annotated[
        bool | None,
        typer.Option(
            "--trailing-poet-hint/--no-trailing-poet-hint", help="Recognize a poet. line after the perfect form"
        ),
    ] = None,
    deponent_layouts: Annotated[
        bool | None,
        typer.Option(
            "--deponent-layouts/--no-deponent-layouts",
            help="Read three-part deponent entries; each needs a recorded decision on its class",
        ),
    ] = None,
    noun_tag: Annotated[
        list[str] | None,
        typer.Option("--noun-tag", help="Source tag of nouns, or with a word-class field its exact value; repeatable"),
    ] = None,
    adjective_tag: Annotated[
        list[str] | None,
        typer.Option("--adjective-tag", help="Source tag or exact field value of adjectives; repeatable"),
    ] = None,
    verb_tag: Annotated[
        list[str] | None,
        typer.Option("--verb-tag", help="Source tag or exact field value of verbs; repeatable"),
    ] = None,
    word_class_field: Annotated[
        str | None,
        typer.Option(help="Field that names the word class, instead of source tags; - returns to source tags"),
    ] = None,
    nominal_note_type: Annotated[
        str | None,
        typer.Option(help="Generated note type of noun and adjective cards"),
    ] = None,
    nominal_recipe: Annotated[
        list[str] | None,
        typer.Option("--nominal-recipe", help="nominal_completion or nominal_recognition; repeat for both"),
    ] = None,
    no_nominal: Annotated[
        bool,
        typer.Option("--no-nominal", help="Turn noun and adjective cards off"),
    ] = False,
    generated_note_type: Annotated[
        str | None,
        typer.Option(help="Generated note type override"),
    ] = None,
    target_deck: Annotated[
        str | None,
        typer.Option(help="Generated target deck override"),
    ] = None,
    tag: Annotated[
        list[str] | None,
        typer.Option("--tag", help="Generated tag; repeat for multiple tags"),
    ] = None,
    recipe: Annotated[
        list[str] | None,
        typer.Option("--recipe", help="Confirmed recipe; repeat for multiple recipes"),
    ] = None,
    language_tag: Annotated[
        str | None,
        typer.Option(help="Generated-content language tag override"),
    ] = None,
    source_identity_strategy: Annotated[
        str | None,
        typer.Option(help="Source identity strategy override: note_guid, source_id_field, or manifest"),
    ] = None,
    source_id_field: Annotated[
        str | None,
        typer.Option(help="Stable source-ID field when using source_id_field"),
    ] = None,
    non_interactive: Annotated[
        bool,
        typer.Option(help="Do not prompt; an initial save also requires --confirm"),
    ] = False,
    confirm: Annotated[
        bool,
        typer.Option("--confirm", "--yes", help="Explicitly confirm the proposed profile for saving"),
    ] = False,
    reconfigure: Annotated[
        bool,
        typer.Option(help="Change a saved profile; keeps every saved value that still fits the source"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print the effective configuration as machine-readable JSON"),
    ] = False,
) -> None:
    """Inspect a source, confirm a reusable profile, and save it safely."""

    if json_output and not non_interactive:
        _error("--json requires --non-interactive so the output remains one machine-readable document.", True)
        raise typer.Exit(code=2)
    if _paths_alias(input, profile):
        _error("The profile path must not alias the input source path.", json_output)
        raise typer.Exit(code=2)

    try:
        inspection = inspect_source(input)
        explicit_overrides = _build_overrides(
            note_type=note_type,
            lexical_entry_field=lexical_entry_field,
            principal_parts_field=principal_parts_field,
            include_source_tag=include_source_tag,
            no_include_source_tag=no_include_source_tag,
            meaning_field=meaning_field,
            without_meaning_field=without_meaning_field,
            meaning_front=meaning_front,
            meaning_back=meaning_back,
            withheld_analysis=withheld_analysis,
            terminology=terminology,
            separator=separator,
            role=role,
            usage_notes=usage_notes,
            parsing={
                "compound_pipes": compound_pipes,
                "pipe_alternatives": pipe_alternatives,
                "trailing_poet_hint": trailing_poet_hint,
                "deponent_layouts": deponent_layouts,
            },
            nominal=_nominal_overrides(
                word_class_field,
                {"noun": noun_tag, "adjective": adjective_tag, "verb": verb_tag},
                nominal_note_type,
                nominal_recipe,
            ),
            no_nominal=no_nominal,
            generated_note_type=generated_note_type,
            target_deck=target_deck,
            tag=tag,
            recipe=recipe,
            language_tag=language_tag,
            source_identity_strategy=source_identity_strategy,
            source_id_field=source_id_field,
        )
    except (CanonicalSourceError, ProfileSetupError, ProfileValidationError, ValueError) as error:
        _error(str(error), json_output)
        raise typer.Exit(code=2) from error

    if profile.exists() and not reconfigure:
        _reuse_profile(
            profile_path=profile,
            inspection=inspection,
            explicit_overrides=explicit_overrides,
            json_output=json_output,
        )
        return

    try:
        reject_state(profile, below_streams=True, any_name=profile.exists())
        saved_profile = load_profile(profile) if profile.exists() else None
        if saved_profile is not None:
            proposal = reconfigure_proposal(inspection, input, saved_profile, explicit_overrides)
        else:
            proposal = propose_profile_from_inspection(inspection, input, note_type=note_type)
            proposal = apply_profile_overrides(proposal, explicit_overrides)
        if not json_output:
            _print_proposal(proposal, status="proposal")
        suggested_meaning = proposal.profile.fields.meaning_field
        if proposal.field_choices_required and not non_interactive and not confirm:
            proposal = _prompt_for_field_choices(proposal)
            if not json_output:
                _print_proposal(proposal, status="corrected")
        if proposal.field_choices_required and confirm:
            raise ProfileSetupError(_field_choice_error(proposal))
        if not non_interactive and not confirm:
            proposal = _prompt_for_corrections(proposal, suggested_meaning, is_new=saved_profile is None)
            if not json_output:
                _print_proposal(proposal, status="corrected")
        issues = profile_source_issues(proposal.profile, inspection)
        if issues:
            raise ProfileSetupError("Profile is not compatible with the inspected source: " + "; ".join(issues))
        parsing_check = check_parsing(input, inspection.records, saved_profile, proposal.profile, profile)
    except (OSError, CanonicalSourceError, ProfileSetupError, ProfileValidationError, ValueError) as error:
        _error(str(error), json_output)
        raise typer.Exit(code=2) from error

    if parsing_check is not None and not json_output:
        _print_parsing_check(parsing_check, new_profile=saved_profile is None)

    save = confirm
    # The question comes after the warning, so that the learner can still refuse the name.
    warning = suffix_warning(profile) if confirm or not non_interactive else None
    field_warnings = [] if principal_parts_field is not None else list(forms_on_lines_warnings(proposal))
    warnings = [*([] if warning is None else [warning]), *field_warnings]
    if not json_output:
        for text in warnings:
            typer.echo(f"Warning: {text}")
    if not confirm and not non_interactive:
        if interaction._is_interactive():
            save = typer.confirm("Save this confirmed profile?", default=False)
        else:
            raise interaction.prompt_required("--confirm", "--non-interactive")
    if not save:
        _emit(
            {
                "status": "cancelled",
                "profile_path": str(profile),
                "field_choices_required": [choice.to_machine_readable() for choice in proposal.field_choices_required],
                **_differences_payload(saved_profile, proposal),
                **_parsing_payload(parsing_check),
                **({"warnings": field_warnings} if field_warnings else {}),
            },
            json_output,
            "Profile setup cancelled; no profile was saved.",
        )
        return

    try:
        profile.parent.mkdir(parents=True, exist_ok=True)
        proposal.profile.save(profile)
    except OSError as error:
        _error(f"Could not save profile: {error}", json_output)
        raise typer.Exit(code=2) from error
    payload = _result_payload("saved", profile, proposal) | _differences_payload(saved_profile, proposal)
    payload |= _parsing_payload(parsing_check)
    if warnings:
        payload["warnings"] = warnings
    _emit(payload, json_output, f"Saved confirmed profile to {profile}.")


def _reuse_profile(
    *,
    profile_path: Path,
    inspection: SourceInspection,
    explicit_overrides: ProfileOverrides,
    json_output: bool,
) -> None:
    try:
        saved_profile = load_profile(profile_path)
        effective_profile = resolve_profile(saved_profile, explicit_overrides)
        issues = profile_source_issues(effective_profile, inspection)
        if issues:
            raise ProfileSetupError(
                "Saved profile is invalid for this source: "
                + "; ".join(issues)
                + ". Re-run with --reconfigure after reviewing the proposal."
            )
        records = tuple(
            record
            for record in inspection.records
            if record.note_type is None or record.note_type == effective_profile.note_type
        )
        examples = build_representative_examples(records, effective_profile)
        proposal = ProfileSetupProposal(
            source_kind=records[0].source_kind,
            record_count=len(records),
            note_types=inspection.note_types,
            fields=tuple(sorted({field for record in records for field in record.fields})),
            profile=effective_profile,
            field_candidates=(),
            examples=examples,
            uncertainties=(
                "This confirmed profile was reused deterministically; setup prompts were not repeated.",
                "Structural principal-part matches do not confirm verb eligibility or the semantic identity "
                "of the PPP.",
                *(
                    (
                        "The given options apply to this run only and were not saved; "
                        "add --reconfigure to change the profile.",
                    )
                    if effective_profile != saved_profile
                    else ()
                ),
            ),
            recipe_suggestions=effective_profile.selected_recipes,
        )
    except (OSError, ProfileValidationError, ProfileSetupError, ValueError) as error:
        _error(str(error), json_output)
        raise typer.Exit(code=2) from error

    if not json_output:
        _print_proposal(proposal, status="reused")
    _emit(
        _result_payload("reused", profile_path, proposal),
        json_output,
        f"Reused confirmed profile from {profile_path}.",
    )


def _build_overrides(
    *,
    note_type: str | None,
    lexical_entry_field: str | None,
    principal_parts_field: str | None,
    include_source_tag: str | None,
    no_include_source_tag: bool,
    meaning_field: str | None,
    without_meaning_field: bool,
    meaning_front: str | None,
    meaning_back: str | None,
    withheld_analysis: str | None,
    terminology: str | None,
    separator: list[str] | None,
    role: list[str] | None,
    usage_notes: bool | None,
    parsing: Mapping[str, bool | None],
    nominal: dict[str, Any],
    no_nominal: bool,
    generated_note_type: str | None,
    target_deck: str | None,
    tag: list[str] | None,
    recipe: list[str] | None,
    language_tag: str | None,
    source_identity_strategy: str | None,
    source_id_field: str | None,
) -> ProfileOverrides:
    fields: dict[str, str | None] = {}
    if lexical_entry_field is not None:
        fields["lexical_entry_field"] = lexical_entry_field
    if principal_parts_field is not None:
        fields["principal_parts_field"] = principal_parts_field
    if meaning_field is not None:
        fields["meaning_field"] = meaning_field
    if without_meaning_field:
        fields["meaning_field"] = None

    principal_parts: dict[str, Any] = {name: value for name, value in parsing.items() if value is not None}
    if usage_notes is not None:
        principal_parts["usage_notes"] = "usage-notes/1" if usage_notes else None
    if role:
        principal_parts["roles"] = tuple(role)
    if separator:
        principal_parts["separators"] = tuple(separator)

    source_identity: dict[str, str] = {}
    if source_identity_strategy is not None:
        source_identity["strategy"] = source_identity_strategy
    if source_id_field is not None:
        source_identity["strategy"] = "source_id_field"
        source_identity["field"] = source_id_field

    values: dict[str, Any] = {}
    if source_identity:
        values["source_identity"] = source_identity
    if note_type is not None:
        values["note_type"] = note_type
    if fields:
        values["fields"] = fields
    if principal_parts:
        values["principal_parts"] = principal_parts
    for name, value in (
        ("include_source_tag", include_source_tag),
        ("language_tag", language_tag),
        ("generated_note_type", generated_note_type),
        ("target_deck", target_deck),
    ):
        if value is not None:
            values[name] = value
    if no_include_source_tag:
        if include_source_tag is not None:
            raise ProfileSetupError("--include-source-tag and --no-include-source-tag cannot be combined.")
        values["include_source_tag"] = None
    if nominal:
        values["nominal"] = nominal
    if no_nominal:
        if nominal:
            raise ProfileSetupError("--no-nominal cannot be combined with other options for nominal cards.")
        values["nominal"] = None
    presentation = {
        "meaning_front": meaning_front,
        "meaning_back": meaning_back,
        "withheld_analysis": withheld_analysis,
    }
    if any(value is not None for value in presentation.values()):
        values["presentation"] = presentation
    if terminology is not None:
        values["morphology"] = {"terminology": {"language": terminology}}
    if tag:
        values["tags"] = tuple(tag)
    if recipe:
        values["selected_recipes"] = tuple(recipe)
    return ProfileOverrides.from_mapping(values)


def _nominal_overrides(
    field: str | None, classes: Mapping[str, list[str] | None], note_type: str | None, recipes: list[str] | None
) -> dict[str, Any]:
    source: dict[str, Any] = {name: tuple(values) for name, values in classes.items() if values}
    if field is not None:
        source["field"] = None if field == "-" else field
    nominal: dict[str, Any] = {"class_source": source} if source else {}
    if note_type is not None:
        nominal["generated_note_type"] = note_type
    if recipes:
        nominal["recipes"] = tuple(recipes)
    return nominal


def _field_choice_error(proposal: ProfileSetupProposal) -> str:
    reasons = "; ".join(f"{required.role}: {required.reason}" for required in proposal.field_choices_required)
    return (
        "The proposed field mapping needs an explicit choice before a profile can be saved: "
        f"{reasons}. Re-run with --lexical-entry-field or --principal-parts-field."
    )


def _prompt_for_field_choices(proposal: ProfileSetupProposal) -> ProfileSetupProposal:
    if not interaction._is_interactive():
        raise interaction.prompt_required("--lexical-entry-field", "--principal-parts-field", "--confirm")
    fields: dict[str, str] = {}
    for required in sorted(proposal.field_choices_required, key=lambda choice: choice.role):
        label, override_key = _FIELD_CHOICE_PROMPTS[required.role]
        candidates = ", ".join(repr(name) for name in required.candidates)
        while True:
            answer = typer.prompt(
                f"Explicit {label} field choice (candidates: {candidates})",
                default="",
                show_default=False,
            ).strip()
            if not answer:
                raise ProfileSetupError(
                    f"An explicit {label} field choice is required before the profile can be saved."
                )
            if answer in required.candidates:
                break
            typer.echo(f"Unknown field {answer!r}; choose one of: {candidates}.", err=True)
        fields[override_key] = answer
    return apply_profile_overrides(proposal, {"fields": fields})


def _prompt_for_field(text: str, current: str, *, optional: bool = False) -> str:
    if not interaction._is_interactive():
        raise interaction.prompt_required("--confirm", "--non-interactive")
    # The name comes from the source and can hold control characters.
    shown = encode_unsafe_controls(current, preserve_line_breaks=False)
    answer: str = typer.prompt(f"{text} [{shown}]", default="", show_default=False)
    if optional and answer.strip() == "-":
        return ""
    return answer or current


def _prompt_for_names(text: str, current: tuple[str, ...]) -> tuple[str, ...]:
    if not interaction._is_interactive():
        raise interaction.prompt_required("--confirm", "--non-interactive")
    shown = ", ".join(current)
    answer = typer.prompt(text, default=shown)
    # A saved name can contain a comma, so an unchanged answer is not split.
    return current if answer == shown else tuple(value.strip() for value in answer.split(","))


def _prompt_for_choice(text: str, choices: tuple[str, ...], current: str) -> str:
    if not interaction._is_interactive():
        raise interaction.prompt_required("--confirm", "--non-interactive")
    while True:
        answer: str = typer.prompt(text, default=current).strip()
        if answer in choices:
            return answer
        typer.echo(f"Answer {', '.join(choices[:-1])} or {choices[-1]}.", err=True)


def _confirm_setting(text: str, examples: tuple[str, ...], current: bool) -> bool:
    if not interaction._is_interactive():
        raise interaction.prompt_required("--confirm", "--non-interactive")
    _echo_examples(examples)
    return typer.confirm(text, default=current)


def _echo_examples(examples: tuple[str, ...]) -> None:
    for example in examples:
        typer.echo(f"  Found: {example}")


def _prompt_for_parsing(proposal: ProfileSetupProposal, profile: DeckProfile) -> dict[str, Any]:
    """Ask only about settings that the source gives a reason for; the answer never comes from the detection."""
    layout = profile.principal_parts
    try:
        PrincipalPartLayout(roles=layout.roles, separators=layout.separators)
    except ValueError:
        return {}  # The layout just answered is invalid; the complete profile reports it.
    detected = detect_parsing(proposal.records_for_examples, profile)
    answers: dict[str, Any] = {}
    if detected.usage_notes:
        separate = _confirm_setting(
            "Separate usage notes such as + Dat. from the forms, and read a lone - as absent?",
            detected.usage_notes,
            layout.usage_notes is not None,
        )
        answers["usage_notes"] = "usage-notes/1" if separate else None
    if detected.pipes:
        _echo_examples(detected.pipes)
        saved = "compound" if layout.compound_pipes else "alternatives" if layout.pipe_alternatives else "leave"
        meaning = _prompt_for_choice(
            "Meaning of | in the source (compound marker inside a word, alternatives, or leave it unresolved)",
            ("compound", "alternatives", "leave"),
            saved,
        )
        answers |= {"compound_pipes": meaning == "compound", "pipe_alternatives": meaning == "alternatives"}
    if detected.poet_hints:
        answers["trailing_poet_hint"] = _confirm_setting(
            "Recognize a poet. line after the perfect form?", detected.poet_hints, layout.trailing_poet_hint
        )
    answered = profile.model_copy(update={"principal_parts": layout.model_copy(update=answers)})
    if deponents := detect_deponents(proposal.records_for_examples, answered):
        answers["deponent_layouts"] = _confirm_setting(
            "Read three-part entries as deponents? Each needs a recorded decision on its class",
            deponents,
            layout.deponent_layouts,
        )
    return answers


def _prompt_for_nominal(proposal: ProfileSetupProposal, profile: DeckProfile) -> dict[str, Any] | None:
    if not interaction._is_interactive():
        raise interaction.prompt_required("--confirm", "--non-interactive")
    # Typical tags are only proposed answers after a yes; they turn nothing on.
    saved = profile.nominal
    detected = detect_class_tags(proposal.records_for_examples, profile)
    if saved is None and not (detected["noun"] or detected["adjective"]):
        return None
    _echo_examples(
        tuple(
            safe_source_value(f"tag {tag} ({count} notes, {word_class})", "source tag")
            for word_class, tags in detected.items()
            for tag, count in tags.items()
        )
    )
    typer.echo("Nominal cards need confirmed evidence for the word class of every note, also of verbs.")
    typer.echo("Notes without that evidence, or with evidence for two classes, are then withheld.")
    if not typer.confirm("Make noun and adjective cards?", default=saved is not None):
        return None
    source = None if saved is None else saved.class_source
    field: str | None = _prompt_for_field(
        "Field that names the word class (- for source tags)", (source and source.field) or "-"
    ).strip()
    field = None if field == "-" else field
    proposed: dict[str, tuple[str, ...]] = {word_class: tuple(tags) for word_class, tags in detected.items()}
    if profile.include_source_tag is not None:
        proposed["verb"] = (profile.include_source_tag,)
    if source is not None:
        proposed = {"noun": source.noun, "adjective": source.adjective, "verb": source.verb}
    place = "Source tags" if field is None else "Exact field values"
    classes = {
        name: _prompt_for_names(f"{place} of {name}s, comma-separated (- for none)", proposed[name])
        for name in ("noun", "adjective", "verb")
    }
    return {
        "class_source": {
            "field": field,
            **{name: () if values == ("-",) else values for name, values in classes.items()},
        },
        "generated_note_type": typer.prompt(
            "Generated note type of nominal cards",
            default=DEFAULT_NOMINAL_NOTE_TYPE if saved is None else saved.generated_note_type,
        ),
        "recipes": _prompt_for_names(
            "Confirmed nominal recipes, comma-separated", DEFAULT_NOMINAL_RECIPES if saved is None else saved.recipes
        ),
    }


def _prompt_for_corrections(
    proposal: ProfileSetupProposal, suggested_meaning: str | None, *, is_new: bool
) -> ProfileSetupProposal:
    if not interaction._is_interactive():
        raise interaction.prompt_required("--confirm", "--non-interactive")
    current = proposal.profile
    note_type = typer.prompt("Source note type", default=current.note_type)
    lexical_field = _prompt_for_field("Lexical-entry field", current.fields.lexical_entry_field)
    principal_field = _prompt_for_field("Principal-parts field", current.fields.principal_parts_field)
    if suggested_meaning is not None and suggested_meaning in (lexical_field, principal_field):
        shown = safe_source_value(suggested_meaning, suggested_meaning)
        typer.echo(f"The meaning field {shown} is now used for another field; choose another or none.", err=True)
        suggested_meaning = None
    if (
        is_new
        and note_type != current.note_type
        and not any(
            suggested_meaning in record.fields
            for record in proposal.records_for_examples
            if record.note_type in (None, note_type)
        )
    ):
        # The note type just answered does not have this field.
        suggested_meaning = None
    if suggested_meaning is None:
        meaning_field = typer.prompt(
            "Optional German gloss/meaning field (blank for none)",
            default="",
            show_default=False,
        )
    else:
        meaning_field = _prompt_for_field(
            "Optional German gloss/meaning field (- for none)", suggested_meaning, optional=True
        )
    roles = _prompt_for_names("Named principal-part roles, comma-separated", current.principal_parts.roles)
    separators_text = typer.prompt(
        "Principal-part separators as a JSON list",
        default=json.dumps(list(current.principal_parts.separators), ensure_ascii=False),
    )
    try:
        separators = json.loads(separators_text)
    except json.JSONDecodeError as error:
        raise ProfileSetupError("Principal-part separators must be a JSON list of strings.") from error
    if not isinstance(separators, list) or not all(isinstance(value, str) for value in separators):
        raise ProfileSetupError("Principal-part separators must be a JSON list of strings.")

    parsing = _prompt_for_parsing(
        proposal,
        _with_mapping(current, note_type, lexical_field, principal_field, tuple(roles), tuple(separators)),
    )

    generated_note_type = typer.prompt("Generated note type", default=current.generated_note_type)
    target_deck = typer.prompt("Target deck", default=current.target_deck)
    language_tag = typer.prompt("Generated-content language tag", default=current.language_tag).strip()
    tags = _prompt_for_names("Generated tags, comma-separated", current.tags)
    recipes = _prompt_for_names("Confirmed recipes, comma-separated", current.selected_recipes)
    nominal = _prompt_for_nominal(proposal, current.model_copy(update={"note_type": note_type}))
    meaning_front: str = current.presentation.meaning_front
    meaning_back: str = current.presentation.meaning_back
    if meaning_field:
        meaning_front = _prompt_for_choice(
            "Meaning on completion and recognition fronts (show or hide)", ("show", "hide"), meaning_front
        )
        backs = "ten card backs" if nominal is None else "ten verb and 19 nominal card backs"
        meaning_back = _prompt_for_choice(
            f"Meaning on card backs (inline or disclosure; for disclosure, replace the {backs} in Anki by hand)",
            ("inline", "disclosure"),
            meaning_back,
        )
    withheld_analysis = _prompt_for_choice(
        "Withheld analysis on answers (placeholders, neutral for one line, or hide)",
        ("placeholders", "neutral", "hide"),
        current.presentation.withheld_analysis,
    )
    terminology: str = current.morphology.terminology.language
    while True:
        terminology = _prompt_for_choice(
            "Grammatical terms on answers (latin, or user for German or English by the language tag)",
            ("latin", "user"),
            terminology,
        )
        if terminology == "latin" or has_user_terminology(language_tag):
            break
        shown = safe_source_value(language_tag, "language tag")
        typer.echo(f"The language tag {shown} has no terms for user, only de and en have; answer latin.", err=True)
        terminology = "latin"
    overrides = {
        "note_type": note_type,
        "fields": {
            "lexical_entry_field": lexical_field,
            "principal_parts_field": principal_field,
            "meaning_field": meaning_field or None,
        },
        "principal_parts": {
            "roles": roles,
            "separators": tuple(separators),
            **parsing,
        },
        "generated_note_type": generated_note_type,
        "target_deck": target_deck,
        "language_tag": language_tag,
        "tags": tags,
        "selected_recipes": recipes,
        "nominal": nominal,
        "presentation": {
            "meaning_front": meaning_front,
            "meaning_back": meaning_back,
            "withheld_analysis": withheld_analysis,
        },
        "morphology": {"terminology": {"language": terminology}},
    }
    return apply_profile_overrides(proposal, overrides)


def _with_mapping(
    profile: DeckProfile,
    note_type: str,
    lexical_field: str,
    principal_field: str,
    roles: tuple[str, ...],
    separators: tuple[str, ...],
) -> DeckProfile:
    """The mapping answered so far, for looking at the source; it is validated only with all answers."""
    fields = profile.fields.model_copy(
        update={"lexical_entry_field": lexical_field, "principal_parts_field": principal_field}
    )
    layout = profile.principal_parts.model_copy(update={"roles": roles, "separators": separators})
    return profile.model_copy(update={"note_type": note_type, "fields": fields, "principal_parts": layout})


def _print_proposal(proposal: ProfileSetupProposal, *, status: str) -> None:
    profile = proposal.profile
    typer.echo(f"Profile {safe_source_value(status, 'status')}: inspected {proposal.record_count} record(s).")
    typer.echo(f"Source kind: {safe_source_value(proposal.source_kind, 'source kind')}")
    typer.echo(f"Note type: {safe_source_value(profile.note_type, 'note type')}")
    if profile.include_source_tag is not None:
        typer.echo(f"Required source tag: {safe_source_value(profile.include_source_tag, 'source tag')}")
    typer.echo(
        "Lexical-entry field: "
        + safe_source_value(profile.fields.lexical_entry_field, profile.fields.lexical_entry_field)
    )
    typer.echo(
        "Principal-parts field: "
        + safe_source_value(profile.fields.principal_parts_field, profile.fields.principal_parts_field)
    )
    source_identity = profile.source_identity
    identity_text: str = source_identity.strategy
    if source_identity.field is not None:
        identity_text += f" (field: {safe_source_value(source_identity.field, source_identity.field)})"
    typer.echo(f"Source identity: {identity_text}")
    meaning = profile.fields.meaning_field
    typer.echo(
        "Optional German gloss/meaning field: "
        + (safe_source_value(meaning, meaning) if meaning is not None else "(none)")
    )
    if meaning is not None:
        typer.echo(f"Meaning on completion/recognition fronts: {profile.presentation.meaning_front}")
        back = profile.presentation.meaning_back
        manual_step = manual_back_step(back, profile.language_tag, nominal=profile.nominal is not None)
        typer.echo(f"Meaning on card backs: {back}{manual_step}")
    typer.echo(f"Withheld analysis on answers: {profile.presentation.withheld_analysis}")
    terminology = profile.morphology.terminology
    typer.echo(
        f"Grammatical terms on answers: {terminology.language} "
        f"({terminology_language(terminology, profile.language_tag)})"
    )
    typer.echo(f"Separators: {list(profile.principal_parts.separators)!r}")
    typer.echo(f"Named role order: {', '.join(profile.principal_parts.roles)}")
    if parsing := _parsing_summary(profile.principal_parts):
        typer.echo(f"Confirmed parsing: {parsing}")
    if profile.nominal is not None:
        typer.echo(f"Nominal cards: {safe_source_value(nominal_summary(profile.nominal), 'nominal cards', limit=512)}")
    typer.echo(f"Generated note type: {safe_source_value(profile.generated_note_type, 'generated note type')}")
    typer.echo(f"Target deck: {safe_source_value(profile.target_deck, 'target deck')}")
    typer.echo(f"Tags: {safe_source_value(', '.join(profile.tags), 'tags')}")
    typer.echo(f"Generated-content language tag: {safe_source_value(profile.language_tag, 'language tag')}")
    typer.echo(f"Compatible recipes: {safe_source_value(', '.join(proposal.recipe_suggestions), 'recipes')}")
    if status == "proposal" and proposal.saved_differences:
        typer.echo("Saved values that a new proposal or an option would change:")
        for item in proposal.saved_differences:
            saved, proposed, effective = (
                safe_source_value(json.dumps(value, ensure_ascii=False), item.setting)
                for value in (item.saved, item.proposed, item.effective)
            )
            outcome = "kept" if item.effective == item.saved else f"now {effective}"
            typer.echo(f"  {item.setting}: saved {saved}; new proposal {proposed}; {outcome}")
    if proposal.field_candidates:
        typer.echo("Field-candidate evidence:")
        for candidate in proposal.field_candidates:
            typer.echo(
                f"  {safe_source_value(candidate.field, candidate.field)} -> {candidate.role} (score {candidate.score})"
            )
            if candidate.sample_values:
                typer.echo("    samples: " + ", ".join(f"'{value}'" for value in candidate.sample_values))
            for reason in candidate.evidence:
                typer.echo(f"    - {reason}")
    if proposal.field_choices_required:
        typer.echo("Field choice required:")
        for required in proposal.field_choices_required:
            candidates = ", ".join(repr(name) for name in required.candidates)
            typer.echo(f"  - {required.role}: {required.reason} (candidates: {candidates})")
    typer.echo("Representative examples:")
    for example in proposal.examples:
        typer.echo(
            f"  {safe_source_value(example.source_location, 'source location')}: "
            f"{example.lexical_entry} -> {example.principal_parts} "
            f"[{example.structural_status}] {example.structural_message}"
        )
    typer.echo("Uncertainty:")
    for uncertainty in proposal.uncertainties:
        typer.echo(f"  - {uncertainty}")


def _parsing_summary(layout: PrincipalPartLayout) -> str:
    settings = (
        (f"usage notes ({layout.usage_notes})", layout.usage_notes is not None),
        ("| as compound marker", layout.compound_pipes),
        ("| as alternatives", layout.pipe_alternatives),
        ("trailing poet. hint", layout.trailing_poet_hint),
        ("three-part deponents", layout.deponent_layouts),
    )
    return ", ".join(name for name, on in settings if on)


def _print_parsing_check(check: ParsingCheck, *, new_profile: bool) -> None:
    typer.echo(f"Newly skipped notes: {len(check.newly_skipped)} (they make cards without the new parsing settings)")
    for note in check.newly_skipped:
        refused = f"; refused text: {note.refused_text}" if note.refused_text else ""
        typer.echo(
            "  "
            + safe_source_value(
                f"{note.location}: {note.lexical_entry}: {note.code}{refused}", "source note", limit=512
            )
        )
    if check.lost_rejections:
        if new_profile:
            effect = "do not count with this profile"
            remedy = "They can count again with the profile they were recorded with"
        else:
            effect = "stop counting with these settings"
            remedy = "Restoring the earlier settings makes them count again"
        typer.echo(
            f"Warning: {len(check.lost_rejections)} recorded rejection(s) {effect} and may no longer withhold cards. "
            f"{remedy}:"
        )
        for lost in check.lost_rejections:
            shown = lost.reason if lost.form is None else f"{lost.form} ({lost.feature}, {lost.kind})"
            typer.echo("  " + safe_source_value(f"{shown} (entry {lost.entry_sha256})", "rejected form", limit=512))
    if check.unchecked is not None:
        typer.echo(
            "Warning: could not check whether recorded rejections still count: "
            + safe_source_value(check.unchecked, "decision file", limit=512)
        )


def _parsing_payload(check: ParsingCheck | None) -> dict[str, Any]:
    return {} if check is None else {"parsing_check": check.to_machine_readable()}


def _differences_payload(saved: DeckProfile | None, proposal: ProfileSetupProposal) -> dict[str, Any]:
    if saved is None:
        return {}
    return {"saved_differences": [item.to_machine_readable() for item in proposal.saved_differences]}


def _result_payload(status: str, profile_path: Path, proposal: ProfileSetupProposal) -> dict[str, Any]:
    effective = proposal.profile.to_machine_readable()
    return {
        "status": status,
        "profile_path": str(profile_path),
        "profile": effective,
        "effective_profile": effective,
        "field_candidates": [candidate.to_machine_readable() for candidate in proposal.field_candidates],
        "field_choices_required": [choice.to_machine_readable() for choice in proposal.field_choices_required],
        "examples": [example.to_machine_readable() for example in proposal.examples],
        "uncertainties": list(proposal.uncertainties),
        "compatible_recipes": list(proposal.recipe_suggestions),
    }


def _emit(payload: Mapping[str, Any], json_output: bool, human_message: str) -> None:
    if json_output:
        typer.echo(json.dumps(dict(payload), ensure_ascii=False, indent=2))
    else:
        typer.echo(human_message)


def _error(message: str, json_output: bool) -> None:
    if json_output:
        typer.echo(json.dumps({"status": "error", "message": message}, ensure_ascii=False), err=True)
    else:
        typer.echo(f"Error: {encode_unsafe_controls(message, preserve_line_breaks=False)}", err=True)


def _paths_alias(input_path: Path, profile_path: Path) -> bool:
    try:
        if input_path.resolve() == profile_path.resolve():
            return True
        return profile_path.exists() and os.path.samefile(input_path, profile_path)
    except OSError:
        return False


setup.__module__ = __name__
