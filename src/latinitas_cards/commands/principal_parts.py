"""Terminal boundary for profile-driven principal-part preview and export."""

from __future__ import annotations

import html
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Annotated

import typer

from .. import interaction
from ..claim_sidecar import DecisionFileError
from ..generation import GenerationSkip
from ..notes import GeneratedNote, NominalNote
from ..preview_export import (
    NOT_OVERWRITTEN,
    NotedExportError,
    PrincipalPartExportResult,
    checkpoint_advice,
    committed_scope,
    default_nominal_output,
    lacks_decisions,
    lost_decisions_advice,
    misplaced_decisions,
    prepare_principal_part_export,
    reject_checkpoint_options,
    reject_input_as_manifest,
    reject_other_manifest,
    reject_run_outputs,
    scope_advice,
    stream_of,
    write_principal_part_csv,
)
from ..profile import DeckProfile, load_profile, resolve_profile
from ..profile_setup import safe_source_value
from ..reference_templates import REFERENCE_STYLE_VERSION, manual_back_step
from ..skip_report import REPORT_NOT_WRITTEN, build_skip_report, write_report_csv
from ..source_streams import StreamError, changed_meanwhile, held_stream
from ..terminology import terminology_report
from .claims import _plain, _plain_lines
from .reference_setup import show_reference_comparison

_MAX_DIAGNOSTIC_ROWS = 50

InputOption = Annotated[
    Path,
    typer.Option(
        ...,
        help="Path to Anki CSV export or .apkg file",
        exists=True,
        readable=True,
    ),
]
UsfxOption = Annotated[
    Path | None,
    typer.Option(
        help="Experimental Latin USFX XML corpus for clozes; not used with --profile",
        exists=True,
        readable=True,
    ),
]
AnkiFrontOption = Annotated[
    str,
    typer.Option("--anki-front", help="Name of the 'Front' field to match notes for updates"),
]
MaxExamplesOption = Annotated[int, typer.Option("--max-examples", help="Max cloze examples per word")]
JoinerOption = Annotated[str, typer.Option(help="HTML separator for multiple examples")]
StopwordsOption = Annotated[
    Path | None,
    typer.Option(
        help="Optional path to a stopwords file (one word per line)",
    ),
]
WordFormsOption = Annotated[
    Path | None,
    typer.Option(help="Optional path to lemma→forms mapping file (CSV-like: lemma,form1,form2,...)"),
]
LemmasOption = Annotated[
    Path | None,
    typer.Option(
        help="Optional path to lemma/form groups (comma or whitespace separated)",
    ),
]
IgnorePatternOption = Annotated[
    list[str] | None,
    typer.Option(help="Regex pattern(s) for normalized front values to ignore; can be repeated"),
]
MultiClozePerVerseOption = Annotated[
    bool,
    typer.Option(
        "--multi-cloze-per-verse",
        help="Cloze every matching occurrence in a verse instead of just the first one",
    ),
]
ManifestOption = Annotated[
    Path | None,
    typer.Option(help="CSV identity manifest path; defaults to <input>.latinitas.json for manifest profiles"),
]
CheckpointOption = Annotated[
    Path | None,
    typer.Option(
        "--checkpoint",
        help="Card-evidence checkpoint to use instead of <input>.latinitas-cards.json or the one of the source stream",
    ),
]
NominalCheckpointOption = Annotated[
    Path | None,
    typer.Option(
        "--nominal-checkpoint",
        help="Nominal checkpoint to use instead of <input>.latinitas-nominal-cards.json or the one of the stream",
    ),
]
TargetDeckOption = Annotated[str | None, typer.Option(help="Explicit target deck/subdeck override")]
GeneratedNoteTypeOption = Annotated[str | None, typer.Option(help="Explicit generated note type override")]
TagOption = Annotated[list[str] | None, typer.Option("--tag", help="Explicit generated tag override; repeatable")]
TerminologyOption = Annotated[
    str | None, typer.Option(help="Profile terminology override: latin or user (German or English)")
]
RecipeOption = Annotated[
    list[str] | None,
    typer.Option("--recipe", help="Explicit confirmed recipe override; repeatable"),
]
NominalRecipeOption = Annotated[
    list[str] | None,
    typer.Option(
        "--nominal-recipe",
        help="Limit noun and adjective cards of this run to nominal_completion or nominal_recognition; repeatable",
    ),
]
ApproveReuseOption = Annotated[
    list[str] | None,
    typer.Option(help="Approve ID reuse as ROW=SOURCE_ID for an ID-less CSV; repeatable"),
]
ApproveAllocationOption = Annotated[
    list[int] | None,
    typer.Option(help="Approve new manifest identity allocation for a zero-based CSV row; repeatable"),
]
ApproveRemovalOption = Annotated[
    list[str] | None,
    typer.Option(help="Approve removal of a manifest source identity; repeatable"),
]
MeaningFrontOption = Annotated[
    str | None, typer.Option(help="Meaning on completion and recognition fronts, for this run: show or hide")
]
MeaningBackOption = Annotated[
    str | None,
    typer.Option(help="Meaning on card backs, for this run: inline or disclosure; the CSV does not install the backs"),
]
JsonReportOption = Annotated[
    bool, typer.Option("--json", help="Print the complete skip report as JSON instead of the preview; needs --profile")
]
CsvReportOption = Annotated[
    Path | None,
    typer.Option(help="Write the complete skip report to this CSV file instead of printing the preview"),
]
TableReportOption = Annotated[
    bool, typer.Option("--report-table", help="Print the complete skip report as a table instead of the preview")
]


def run_principal_part_preview(
    *,
    source_path: Path,
    profile_path: Path,
    manifest_path: Path | None,
    checkpoint_path: Path | None = None,
    nominal_checkpoint_path: Path | None = None,
    target_deck: str | None,
    generated_note_type: str | None,
    tags: Sequence[str] | None,
    recipes: Sequence[str] | None,
    nominal_recipes: Sequence[str] | None = None,
    approved_reuse: Sequence[str],
    approved_allocations: Iterable[int],
    approved_removals: Iterable[str],
    legacy_note_types: Sequence[str] = (),
    limit: int,
    terminology: str | None = None,
    meaning_front: str | None = None,
    meaning_back: str | None = None,
    json_report: bool = False,
    csv_report: Path | None = None,
    table_report: bool = False,
) -> None:
    """Render a profile-driven preview, or the complete skip report instead if one is requested."""

    if limit < 0:
        raise ValueError("preview limit must not be negative")
    reject_input_as_manifest(manifest_path, source_path, profile_path)
    full_report = json_report or table_report or csv_report is not None
    if csv_report is not None:
        reject_run_outputs(REPORT_NOT_WRITTEN, source_path, profile_path, csv_report)
    committed_scope(source_path, manifest_path, rows_approved=bool(approved_allocations))
    result = _prepare(
        source_path=source_path,
        profile_path=profile_path,
        manifest_path=manifest_path,
        checkpoint_path=checkpoint_path,
        nominal_checkpoint_path=nominal_checkpoint_path,
        target_deck=target_deck,
        generated_note_type=generated_note_type,
        tags=tags,
        recipes=recipes,
        nominal_recipes=nominal_recipes,
        approved_reuse=approved_reuse,
        approved_allocations=approved_allocations,
        approved_removals=approved_removals,
        legacy_note_types=legacy_note_types,
        terminology=terminology,
        meaning_front=meaning_front,
        meaning_back=meaning_back,
    )
    if full_report:
        _emit_skip_report(result, recipes, as_json=json_report, as_table=table_report, csv_path=csv_report)
        return
    render_principal_part_preview(
        result,
        limit=limit,
        terminology_override=terminology,
        meaning_front_override=meaning_front,
        meaning_back_override=meaning_back,
    )
    left_out = result.source_entry_count - _notes_shown(result, limit)
    typer.echo(
        f"Source notes not shown above: {left_out} of {result.source_entry_count}. "
        "For one row per note, use --json, --report-csv PATH or --report-table."
    )
    show_reference_comparison(source_path)
    if lacks_decisions(result):
        typer.echo("No decision file: " + _plain_lines(lost_decisions_advice(result, written=False)))


def _notes_shown(result: PrincipalPartExportResult, limit: int) -> int:
    """How many source notes the preview names, as an example, a skip or a manifest review."""
    shown: set[str | int | None] = {note.provenance.location for note in result.generation.notes[:limit]}
    shown |= {note.provenance.location for note in result.generation.nominal_notes[:limit]}
    shown |= {skip.source_location for skip in result.generation.skips[:_MAX_DIAGNOSTIC_ROWS]}
    # A row under review has no identity yet, so it is neither a note nor a skip.
    rows = {review.row_index for review in result.manifest_reviews[:_MAX_DIAGNOSTIC_ROWS]} - {None}
    return len(shown) + len(rows)


def _emit_skip_report(
    result: PrincipalPartExportResult,
    recipes: Sequence[str] | None,
    *,
    as_json: bool,
    as_table: bool,
    csv_path: Path | None,
) -> None:
    report = build_skip_report(result, recipes)
    if csv_path is not None:
        write_report_csv(report, csv_path, result)
    if as_json:
        typer.echo(json.dumps(report.to_machine_readable(), indent=2))
    else:
        typer.echo(report.to_table() if as_table else report.summary())
    for stream_note in result.stream_notes:
        typer.echo("Source stream: " + _plain(stream_note), err=True)
    if result.checkpoint_problem:
        typer.echo(
            "`generate` would write nothing. " + _plain_lines(result.checkpoint_problem.rstrip(".") + "."), err=True
        )
    nominal = result.nominal
    if nominal is not None and nominal.misplaced_decisions:
        typer.echo("`generate` would write nothing. " + _plain_lines(nominal.misplaced_decisions), err=True)
    elif nominal is not None and (why := nominal.refusal or nominal.checkpoint_problem):
        typer.echo("Nominal output: an export would withhold it. " + _plain_lines(why.rstrip(".") + "."), err=True)
    if lacks_decisions(result):
        typer.echo("No decision file: " + _plain_lines(lost_decisions_advice(result, written=False)), err=True)
    if csv_path is not None:
        typer.echo(f"Skip report: {safe_source_value(str(csv_path), 'report path', limit=4096)}", err=as_json)


def run_principal_part_export(
    *,
    source_path: Path,
    profile_path: Path,
    output_path: Path,
    manifest_path: Path | None,
    checkpoint_path: Path | None = None,
    nominal_checkpoint_path: Path | None = None,
    target_deck: str | None,
    generated_note_type: str | None,
    tags: Sequence[str] | None,
    recipes: Sequence[str] | None,
    nominal_recipes: Sequence[str] | None = None,
    approved_reuse: Sequence[str],
    approved_allocations: Iterable[int],
    approved_removals: Iterable[str],
    approve_new_scope: bool,
    approve_fresh_import: bool,
    approve_fresh_nominal_import: bool = False,
    nominal_output_path: Path | None = None,
    legacy_note_types: Sequence[str] = (),
    limit: int,
    terminology: str | None = None,
    meaning_front: str | None = None,
    meaning_back: str | None = None,
) -> None:
    """Render a preview and then write the deterministic CSV output."""

    if limit < 0:
        raise ValueError("preview limit must not be negative")
    saved = load_profile(profile_path)
    nominal_output = nominal_output_path
    if nominal_output is None and saved.nominal is not None:
        nominal_output = default_nominal_output(output_path)
    reject_run_outputs(f"{NOT_OVERWRITTEN}: ", source_path, profile_path, output_path, nominal_output)
    reject_input_as_manifest(manifest_path, source_path, profile_path)
    if manifest_path is not None:
        reject_other_manifest(manifest_path)
    committed_scope(source_path, manifest_path, rows_approved=bool(approved_allocations))
    named = (checkpoint_path, nominal_checkpoint_path)
    with held_stream(lambda: stream_of(source_path, saved, profile_path, manifest_path, *named)) as stream:
        reject_checkpoint_options(
            source_path,
            profile_path,
            manifest_path,
            stream,
            checkpoint_path,
            nominal_checkpoint_path if saved.nominal is not None and approve_fresh_nominal_import else None,
            approve_new_scope=approve_new_scope,
            decisions_first=saved.nominal is not None
            and bool(misplaced_decisions(source_path, stream, nominal_checkpoint_path)),
        )
        result = _prepare(
            source_path=source_path,
            profile_path=profile_path,
            manifest_path=manifest_path,
            checkpoint_path=checkpoint_path,
            nominal_checkpoint_path=nominal_checkpoint_path,
            target_deck=target_deck,
            generated_note_type=generated_note_type,
            tags=tags,
            recipes=recipes,
            nominal_recipes=nominal_recipes,
            approved_reuse=approved_reuse,
            approved_allocations=approved_allocations,
            approved_removals=approved_removals,
            approve_new_scope=approve_new_scope,
            approve_fresh_import=approve_fresh_import,
            approve_fresh_nominal_import=approve_fresh_nominal_import,
            legacy_note_types=legacy_note_types,
            terminology=terminology,
            meaning_front=meaning_front,
            meaning_back=meaning_back,
        )
        if result.stream != stream:
            raise changed_meanwhile(f"The stream of {source_path}")
        render_principal_part_preview(
            result,
            limit=limit,
            terminology_override=terminology,
            meaning_front_override=meaning_front,
            meaning_back_override=meaning_back,
        )
        nominal_path = write_principal_part_csv(
            result,
            output_path,
            profile_path=profile_path,
            nominal_output_path=nominal_output_path,
            stream_locked=True,
        )
    typer.echo(f"Output: {safe_source_value(str(output_path), 'output path')}")
    if nominal_path is not None:
        typer.echo(f"Nominal output: {safe_source_value(str(nominal_path), 'output path')}")
    elif result.nominal is not None:
        advice = checkpoint_advice(result, "nominal-checkpoint")
        typer.echo("Nominal output: withheld, no file was written or changed. " + _plain_lines(advice))


def render_principal_part_preview(
    result: PrincipalPartExportResult,
    *,
    limit: int,
    terminology_override: str | None = None,
    meaning_front_override: str | None = None,
    meaning_back_override: str | None = None,
) -> None:
    """Render bounded, terminal-safe representative notes and structured reasons."""

    typer.echo("Principal-part preview")
    for diagnostic in result.claim_review_diagnostics:
        typer.echo(safe_source_value(diagnostic, "claim review", limit=512))
    if result.stale_rejections:
        typer.echo(
            f"Stale rejections: {result.stale_rejections}; they do not count, so their cards can return. "
            "If you changed a setting or the note, restoring it makes them count again. If a newer version reads the "
            "entry differently, check the open claims and reject them again; `claims export-review` writes them to a "
            "sheet. An entry that is skipped now has no claims and no cards. Stale entries block no new decisions; "
            "`claims archive-stale` lists them, except those about notes that only the source-tag filter, the word "
            "classes or disabled nominal cards leave out."
        )
    if result.rejected_before_separation:
        typer.echo(
            f"Rejected before separation: {result.rejected_before_separation}; these rejections were made for a form "
            "that a parsing setting has changed. They keep counting until you decide on the new form."
        )
    if result.rematched_decisions:
        typer.echo(
            f"Matching decisions that v0.5.0 would treat as stale: {len(result.rematched_decisions)} "
            "(can include decisions recorded after the upgrade)"
        )
    morphology = result.profile.morphology
    typer.echo(f"Morphology v{morphology.version}: {morphology.theme}/{morphology.appearance}/{morphology.comparison}")
    typer.echo(terminology_report(morphology.terminology, result.profile.language_tag, terminology_override))
    presentation = result.profile.presentation
    front_source = _presentation_source(result.profile, "meaning_front", meaning_front_override)
    typer.echo(f"Meaning on completion/recognition fronts: {presentation.meaning_front}; source: {front_source}")
    back_source = _presentation_source(result.profile, "meaning_back", meaning_back_override)
    manual_step = ""
    if result.profile.fields.meaning_field is not None:
        manual_step = manual_back_step(
            presentation.meaning_back, result.profile.language_tag, nominal=result.profile.nominal is not None
        )
    typer.echo(f"Meaning on card backs: {presentation.meaning_back}; source: {back_source}{manual_step}")
    if presentation.withheld_analysis != "placeholders":
        typer.echo(f"Withheld analysis on answers: {presentation.withheld_analysis}; source: saved profile")
    typer.echo(
        "Presentation changes require renewed payload approval, not linguistic review; "
        "linguistic changes also require renewed claim review. Use individually approved retained-slot updates "
        "through managed plan/approve/emit/observe/reconcile with fresh evidence and exact layout/CSS binding. "
        "Structural creation/retirement and layout migration remain unsupported."
    )
    typer.echo(
        "Effective profile presentation (including overrides); "
        f"manual reference CSS v{REFERENCE_STYLE_VERSION} required."
    )
    typer.echo("Native Anki presentation unverified; static is the default. CSV does not install styling.")
    typer.echo(f"Source entries: {result.source_entry_count}")
    typer.echo(f"Objects: {result.object_count}")
    typer.echo(f"Notes: {result.exported_note_count}")
    typer.echo(f"Cards: {result.card_count}")
    typer.echo(f"Zero-eligible notes: {result.zero_card_note_count}")
    typer.echo(f"Skipped: {result.skipped_count}")
    typer.echo(f"Ambiguous: {result.ambiguous_count}")
    for line in _class_counts(result):
        typer.echo(line)
    typer.echo(f"Generated entries: {result.generated_count}/{result.source_entry_count}")
    typer.echo(f"Wholly skipped entries: {result.skipped_count}/{result.source_entry_count}")
    typer.echo(f"Ambiguous entries: {result.ambiguous_count}/{result.source_entry_count} (overlaps outcomes)")
    typer.echo(f"Manifest review events: {len(result.manifest_reviews)} (includes snapshot/removal reviews)")
    typer.echo(f"Generated entries with warnings: {result.generation.generated_warning_count} (overlaps generated)")
    typer.echo("Ambiguous is a review membership, not an additional disjoint outcome; cards are counted separately.")
    comparisons = (*result.generation.principal_part_comparisons, *result.generation.nominal_comparisons)
    roles = [role for comparison in comparisons for role in comparison.roles]
    claims = [claim for role in roles for claim in role.claims]
    accepted = sum(claim.status == "accepted" for claim in claims)
    withheld = sum(claim.status == "withheld" for claim in claims)
    missing = sum(role.status == "withheld" and not role.claims for role in roles)
    present = sum(role.status != "absent" for role in roles)
    typer.echo(
        f"Claim sample: {result.object_count} generated objects from {result.source_entry_count} source entries "
        "(not limited by --limit)"
    )
    typer.echo(f"Accepted reviewed claims: {accepted}/{len(claims)} bound claim assessments")
    typer.echo(f"Withheld assessed claims: {withheld}/{len(claims)} bound claim assessments")
    typer.echo(f"Withheld roles without claim assessments: {missing}/{present} non-absent comparison roles")
    typer.echo("No calibration or linguistic accuracy is measured by these counts.")
    if result.scope_pending:
        typer.echo("Source scope confirmation required: " + _plain_lines(scope_advice(result, "preview")))

    field_context = _preview_field_context(result)
    examples: tuple[GeneratedNote | NominalNote, ...] = (
        *result.generation.notes[:limit],
        *result.generation.nominal_notes[:limit],
    )
    for index, note in enumerate(examples, start=1):
        typer.echo(f"Representative note {index}:")
        typer.echo(f"  LatinitasID: {safe_source_value(note.latinitas_id, 'LatinitasID')}")
        typer.echo(f"  Lemma: {safe_source_value(note.content.lemma, field_context, limit=512)}")
        review_payload = ""
        for name, parts in note.content.layout_fields().items():
            if parts.startswith('<span hidden class="source-extraction">'):
                parts = parts.partition("</span>")[2]
            parts, _, payload = parts.partition('<span hidden class="principal-part-review">')
            review_payload = payload or review_payload
            typer.echo(f"  {name}: {safe_source_value(parts, field_context, limit=512)}")
        if review_payload:
            typer.echo(
                "  Relationship review (proposals are not assertions): "
                + safe_source_value(html.unescape(review_payload.partition("</span>")[0]), field_context, limit=4096)
            )
        typer.echo(f"  Meaning: {safe_source_value(note.content.meaning, field_context, limit=512)}")
        typer.echo(f"  Tags: {safe_source_value(' '.join(note.content.tags), field_context, limit=512)}")
        typer.echo(f"  Card Keys: {safe_source_value(' '.join(note.card_keys), 'card keys', limit=512)}")
        for card in note.cards:
            if card.eligible:
                typer.echo(f"  {card.slot.answer_field}: {safe_source_value(card.answer, field_context, limit=4096)}")
        typer.echo(
            "  Provenance: "
            + safe_source_value(
                f"{note.provenance.source_kind} {note.provenance.location} {note.provenance.source_identity or ''}",
                field_context,
            )
        )

    if result.generation.skips:
        typer.echo("Structured skips / role warnings (may overlap generated entries):")
        for skip in result.generation.skips[:_MAX_DIAGNOSTIC_ROWS]:
            _render_skip(skip, field_context)
        _render_omitted_count("structured skips", len(result.generation.skips))
    if result.manifest_reviews:
        typer.echo("Manifest reviews:")
        for review in result.manifest_reviews[:_MAX_DIAGNOSTIC_ROWS]:
            row = "none" if review.row_index is None else str(review.row_index)
            identity = "none" if review.source_identity is None else review.source_identity
            candidates = ", ".join(review.candidate_identities) or "none"
            typer.echo(
                "  "
                + _plain(
                    f"{review.kind}: row={row}; source={identity}; candidates={candidates}; {review.message}",
                    # This message holds a path and no source value, so no field name may redact it.
                    *(("state file", 4096) if review.kind == "scope_confirmation" else (field_context, 160)),
                )
            )
        _render_omitted_count("manifest reviews", len(result.manifest_reviews))
    nominal_reviews = () if result.nominal is None else result.nominal.card_eligibility_reviews
    card_reviews = sorted(
        (*result.card_eligibility_reviews, *nominal_reviews),
        key=lambda review: review.kind != "checkpoint_confirmation",
    )
    if card_reviews:
        typer.echo("Card eligibility reviews:")
        if lacks_decisions(result):
            # The ways on in this list come first otherwise, and they leave out the decisions.
            typer.echo("  If you had recorded decisions, first follow the end of the output.")
        for card_review in card_reviews[:_MAX_DIAGNOSTIC_ROWS]:
            note_id = "none" if card_review.latinitas_id is None else card_review.latinitas_id
            identity = "none" if card_review.source_identity is None else card_review.source_identity
            keys = ", ".join(card_review.card_keys) or "none"
            typer.echo(
                "  "
                + _plain(
                    f"{card_review.kind}: note={note_id}; source={identity}; affected keys={keys}; "
                    f"{card_review.message}",
                    *(("state file", 4096) if card_review.names_file else (field_context, 160)),
                )
            )
        _render_omitted_count("card eligibility reviews", len(card_reviews))
    for stream_note in result.stream_notes:
        typer.echo("Source stream: " + _plain(stream_note))


def _class_counts(result: PrincipalPartExportResult) -> list[str]:
    """Verb and nominal coverage side by side, if the profile tells the word classes apart."""
    generation = result.generation
    if result.profile.nominal is None or result.scope_pending:
        return []
    found = Counter(evidence.word_class for evidence in generation.classes.values())
    routes: tuple[tuple[str, int, Sequence[GeneratedNote | NominalNote], int], ...] = (
        ("Verb", found["verb"], result.exportable_notes, len(generation.notes)),
        (
            "Nominal",
            found["noun"] + found["adjective"],
            result.exportable_nominal_notes,
            len(generation.nominal_notes),
        ),
    )
    lines = [
        f"{name} entries: {entries}; {len(eligible)} eligible with {sum(len(note.card_keys) for note in eligible)} "
        f"cards, {generated - len(eligible)} withheld, {entries - generated} skipped"
        for name, entries, eligible, generated in routes
    ]
    if result.nominal is not None and result.nominal.withheld:
        lines[-1] += "; the nominal CSV waits for its checkpoint"
    return [*lines, f"Entries withheld without a clear word class: {found[None]}"]


def _prepare(
    *,
    source_path: Path,
    profile_path: Path,
    manifest_path: Path | None,
    checkpoint_path: Path | None = None,
    nominal_checkpoint_path: Path | None = None,
    target_deck: str | None,
    generated_note_type: str | None,
    tags: Sequence[str] | None,
    recipes: Sequence[str] | None,
    nominal_recipes: Sequence[str] | None = None,
    approved_reuse: Sequence[str],
    approved_allocations: Iterable[int],
    approved_removals: Iterable[str],
    approve_new_scope: bool = False,
    approve_fresh_import: bool = False,
    approve_fresh_nominal_import: bool = False,
    legacy_note_types: Sequence[str] = (),
    terminology: str | None = None,
    meaning_front: str | None = None,
    meaning_back: str | None = None,
) -> PrincipalPartExportResult:
    profile = _effective_profile(
        profile_path,
        target_deck=target_deck,
        generated_note_type=generated_note_type,
        tags=tags,
        terminology=terminology,
        meaning_front=meaning_front,
        meaning_back=meaning_back,
        nominal_recipes=nominal_recipes,
    )
    return prepare_principal_part_export(
        source_path,
        profile,
        recipes=recipes,
        profile_path=profile_path,
        manifest_path=manifest_path,
        checkpoint_path=checkpoint_path,
        nominal_checkpoint_path=nominal_checkpoint_path,
        approve_new_scope=approve_new_scope,
        approved_reuse=_parse_reuse_approvals(approved_reuse),
        approved_allocations=tuple(approved_allocations),
        approved_removals=tuple(approved_removals),
        approve_fresh_import=approve_fresh_import,
        approve_fresh_nominal_import=approve_fresh_nominal_import,
        legacy_note_types=legacy_note_types,
    )


def _effective_profile(
    profile_path: Path,
    *,
    target_deck: str | None,
    generated_note_type: str | None,
    tags: Sequence[str] | None,
    terminology: str | None = None,
    meaning_front: str | None = None,
    meaning_back: str | None = None,
    nominal_recipes: Sequence[str] | None = None,
) -> DeckProfile:
    profile = load_profile(profile_path)
    overrides: dict[str, object] = {}
    if target_deck is not None:
        overrides["target_deck"] = target_deck
    if generated_note_type is not None:
        overrides["generated_note_type"] = generated_note_type
    if tags is not None:
        overrides["tags"] = tuple(tags)
    if terminology is not None:
        overrides["morphology"] = {"terminology": {"language": terminology}}
    if meaning_front is not None or meaning_back is not None:
        overrides["presentation"] = {"meaning_front": meaning_front, "meaning_back": meaning_back}
    if nominal_recipes is not None:
        if profile.nominal is None:
            raise ValueError("--nominal-recipe needs a profile with nominal cards.")
        overrides["nominal"] = {"recipes": tuple(nominal_recipes)}
    return resolve_profile(profile, overrides or None)


def _error_text(error: Exception) -> str:
    # A refusal of a source stream names the expected file and the next step, which must not be cut off.
    if isinstance(error, (StreamError, NotedExportError, DecisionFileError)):
        return _plain_lines(str(error))
    return safe_source_value(str(error), "error")


def _presentation_source(profile: DeckProfile, setting: str, override: str | None) -> str:
    if override is not None:
        return "command option"
    # A dump, like a saved profile, leaves out a setting at its default.
    return "saved profile" if setting in profile.presentation.model_dump() else "default"


def _parse_reuse_approvals(values: Sequence[str]) -> Mapping[int, str]:
    approvals: dict[int, str] = {}
    for raw_value in values:
        row_text, separator, source_identity = raw_value.partition("=")
        if not separator or not source_identity:
            raise ValueError("--approve-reuse values must use ROW=SOURCE_ID")
        try:
            row_index = int(row_text)
        except ValueError as error:
            raise ValueError("--approve-reuse row indexes must be integers") from error
        if row_index in approvals:
            raise ValueError(f"--approve-reuse specifies row {row_index} more than once")
        approvals[row_index] = source_identity
    return approvals


def _preview_field_context(result: PrincipalPartExportResult) -> str:
    fields = [
        result.profile.fields.lexical_entry_field,
        result.profile.fields.principal_parts_field,
    ]
    if result.profile.fields.meaning_field is not None:
        fields.append(result.profile.fields.meaning_field)
    if result.profile.source_identity.field is not None:
        fields.append(result.profile.source_identity.field)
    return ", ".join(fields)


def _render_omitted_count(label: str, count: int) -> None:
    omitted = count - _MAX_DIAGNOSTIC_ROWS
    if omitted > 0:
        typer.echo(f"  ... {omitted} additional {label} omitted.")


def _render_skip(skip: GenerationSkip, field_context: str) -> None:
    source_identity = skip.source_identity or "none"
    source_location = skip.source_location or "none"
    typer.echo(
        "  "
        + safe_source_value(
            f"{skip.status}: {skip.code}; source={source_identity}; location={source_location}; {skip.message}",
            field_context,
        )
    )
    if skip.evidence is not None:
        if skip.fragment:
            typer.echo("  Refused text: " + safe_source_value(skip.fragment, field_context, limit=512))
        typer.echo("  Raw extraction evidence: " + safe_source_value(skip.evidence.raw, field_context, limit=512))


def generate_impl(
    input: InputOption,
    output: Annotated[Path, typer.Option(..., help="Path for the updated CSV output")],
    usfx: UsfxOption = None,
    anki_front: AnkiFrontOption = "Front",
    new_field: Annotated[
        str,
        typer.Option("--new-field", help="Name of the field to write cloze examples into"),
    ] = "VulgataCloze",
    max_examples: MaxExamplesOption = 2,
    joiner: JoinerOption = "<br><br>",
    stopwords: StopwordsOption = None,
    word_forms: WordFormsOption = None,
    lemmas: LemmasOption = None,
    ignore_pattern: IgnorePatternOption = None,
    multi_cloze_per_verse: MultiClozePerVerseOption = False,
    append: Annotated[bool, typer.Option(help="Append to existing values instead of overwriting")] = False,
    profile: Annotated[
        Path | None,
        typer.Option(
            help="Confirmed profile for principal-part preview/export; omit for the experimental USFX path",
            exists=True,
            readable=True,
        ),
    ] = None,
    manifest: ManifestOption = None,
    checkpoint: CheckpointOption = None,
    nominal_checkpoint: NominalCheckpointOption = None,
    target_deck: TargetDeckOption = None,
    generated_note_type: GeneratedNoteTypeOption = None,
    tag: TagOption = None,
    terminology: TerminologyOption = None,
    meaning_front: MeaningFrontOption = None,
    meaning_back: MeaningBackOption = None,
    recipe: RecipeOption = None,
    nominal_recipe: NominalRecipeOption = None,
    approve_reuse: ApproveReuseOption = None,
    approve_allocation: ApproveAllocationOption = None,
    approve_removal: ApproveRemovalOption = None,
    approve_scope: Annotated[
        bool,
        typer.Option(
            "--approve-scope",
            help=(
                "Approve allocating and committing a unique CSV source scope with this export "
                "(first export, fresh start after lost state, or legacy unscoped manifest migration)"
            ),
        ),
    ] = False,
    approve_fresh_import: Annotated[
        bool,
        typer.Option(
            "--approve-fresh-import",
            help=(
                "Explicitly confirm a fresh import when the prior-export card-evidence checkpoint is "
                "missing, corrupt, or incompatible; replaces retained card-evidence state. "
                "It starts a new checkpoint from this export and changes no ID or schedule; "
                "without it the checkpoint stays review-only"
            ),
        ),
    ] = False,
    approve_fresh_nominal_import: Annotated[
        bool,
        typer.Option(
            "--approve-fresh-nominal-import",
            help=(
                "Explicitly confirm a first or fresh import of noun and adjective notes when their own "
                "checkpoint is missing, corrupt, or incompatible; the verb CSV and its checkpoint do not need it"
            ),
        ),
    ] = False,
    nominal_output: Annotated[
        Path | None,
        typer.Option(help="Path for the noun and adjective CSV; defaults to the output name with .nominal before .csv"),
    ] = None,
    legacy_note_type: Annotated[
        list[str] | None,
        typer.Option(
            "--legacy-note-type",
            help=(
                "Declare a legacy note type from your destination inventory; repeatable. The export is "
                "rejected when the profile's generated note type matches one"
            ),
        ),
    ] = None,
    preview_limit: Annotated[int, typer.Option(help="Max representative principal-part notes to print")] = 5,
) -> None:
    """Export principal-part CSV with --profile, or generate experimental USFX clozes."""
    if profile is not None:
        if legacy_note_type is not None and any(not name.strip() for name in legacy_note_type):
            raise typer.BadParameter("--legacy-note-type requires a non-empty note type name.")
        if usfx is not None:
            raise typer.BadParameter("--usfx cannot be combined with --profile.")
        try:
            run_principal_part_export(
                source_path=input,
                profile_path=profile,
                output_path=output,
                manifest_path=manifest,
                checkpoint_path=checkpoint,
                nominal_checkpoint_path=nominal_checkpoint,
                target_deck=target_deck,
                generated_note_type=generated_note_type,
                tags=tag,
                recipes=recipe,
                nominal_recipes=nominal_recipe,
                approved_reuse=approve_reuse or (),
                approved_allocations=approve_allocation or (),
                approved_removals=approve_removal or (),
                approve_new_scope=approve_scope,
                approve_fresh_import=approve_fresh_import,
                approve_fresh_nominal_import=approve_fresh_nominal_import,
                nominal_output_path=nominal_output,
                legacy_note_types=legacy_note_type or (),
                limit=preview_limit,
                terminology=terminology,
                meaning_front=meaning_front,
                meaning_back=meaning_back,
            )
        except (OSError, ValueError) as error:
            typer.echo(f"Error: {_error_text(error)}", err=True)
            raise typer.Exit(code=2) from error
        return

    if any(
        value
        for value in (
            manifest,
            checkpoint,
            nominal_checkpoint,
            target_deck,
            generated_note_type,
            tag,
            recipe,
            nominal_recipe,
            terminology,
            meaning_front,
            meaning_back,
            approve_reuse,
            approve_allocation,
            approve_removal,
            approve_scope,
            approve_fresh_import,
            approve_fresh_nominal_import,
            nominal_output,
            legacy_note_type,
        )
    ):
        raise typer.BadParameter("Profile-only options require --profile.")
    if usfx is None:
        raise typer.BadParameter("--usfx is required unless --profile is provided.")
    from ..cli import update_csv_with_cloze

    interaction.refuse_state_output(output)
    update_csv_with_cloze(
        csv_input=input,
        csv_output=output,
        usfx_path=usfx,
        front_col=anki_front,
        new_field=new_field,
        max_examples=max_examples,
        joiner=joiner,
        stopwords_path=stopwords,
        word_forms_path=word_forms,
        lemmas_path=lemmas,
        ignore_patterns=ignore_pattern or [],
        multi_cloze_per_verse=multi_cloze_per_verse,
        overwrite=not append,
    )


def preview_impl(
    input: InputOption,
    usfx: UsfxOption = None,
    anki_front: AnkiFrontOption = "Front",
    max_examples: MaxExamplesOption = 2,
    joiner: JoinerOption = "<br><br>",
    stopwords: StopwordsOption = None,
    word_forms: WordFormsOption = None,
    lemmas: LemmasOption = None,
    ignore_pattern: IgnorePatternOption = None,
    multi_cloze_per_verse: MultiClozePerVerseOption = False,
    limit: Annotated[int, typer.Option("--limit", help="Max number of preview rows to print")] = 5,
    profile: Annotated[
        Path | None,
        typer.Option(
            help="Confirmed profile for principal-part preview; omit for the experimental USFX path",
            exists=True,
            readable=True,
        ),
    ] = None,
    manifest: ManifestOption = None,
    checkpoint: CheckpointOption = None,
    nominal_checkpoint: NominalCheckpointOption = None,
    target_deck: TargetDeckOption = None,
    generated_note_type: GeneratedNoteTypeOption = None,
    tag: TagOption = None,
    terminology: TerminologyOption = None,
    meaning_front: MeaningFrontOption = None,
    meaning_back: MeaningBackOption = None,
    recipe: RecipeOption = None,
    nominal_recipe: NominalRecipeOption = None,
    approve_reuse: ApproveReuseOption = None,
    approve_allocation: ApproveAllocationOption = None,
    approve_removal: ApproveRemovalOption = None,
    approve_scope: Annotated[
        bool,
        typer.Option(
            "--approve-scope",
            help="Rejected for read-only preview: scope approval commits state with generate only",
        ),
    ] = False,
    approve_fresh_import: Annotated[
        bool,
        typer.Option(
            "--approve-fresh-import",
            help="Rejected for read-only preview: fresh-import approval commits state with generate only",
        ),
    ] = False,
    legacy_note_type: Annotated[
        list[str] | None,
        typer.Option(
            "--legacy-note-type",
            help=(
                "Declare a legacy note type from your destination inventory; repeatable. The preview is "
                "rejected when the profile's generated note type matches one"
            ),
        ),
    ] = None,
    json_report: JsonReportOption = False,
    report_csv: CsvReportOption = None,
    report_table: TableReportOption = False,
) -> None:
    """Preview principal-part cards with --profile, or experimental USFX clozes, without exporting cards."""
    if json_report and report_table:
        raise typer.BadParameter("--json cannot be combined with --report-table.")
    if profile is not None:
        if legacy_note_type is not None and any(not name.strip() for name in legacy_note_type):
            raise typer.BadParameter("--legacy-note-type requires a non-empty note type name.")
        if usfx is not None:
            raise typer.BadParameter("--usfx cannot be combined with --profile.")
        if approve_scope:
            raise typer.BadParameter(
                "--approve-scope commits identity state; it is available on generate, not on a read-only preview."
            )
        if approve_fresh_import:
            raise typer.BadParameter(
                "--approve-fresh-import replaces retained card-evidence state; it is available on "
                "generate, not on a read-only preview."
            )
        try:
            run_principal_part_preview(
                source_path=input,
                profile_path=profile,
                manifest_path=manifest,
                checkpoint_path=checkpoint,
                nominal_checkpoint_path=nominal_checkpoint,
                target_deck=target_deck,
                generated_note_type=generated_note_type,
                tags=tag,
                recipes=recipe,
                nominal_recipes=nominal_recipe,
                approved_reuse=approve_reuse or (),
                approved_allocations=approve_allocation or (),
                approved_removals=approve_removal or (),
                legacy_note_types=legacy_note_type or (),
                limit=limit,
                terminology=terminology,
                meaning_front=meaning_front,
                meaning_back=meaning_back,
                json_report=json_report,
                csv_report=report_csv,
                table_report=report_table,
            )
        except (OSError, ValueError) as error:
            # As in setup, standard output stays empty and the error is one JSON document.
            message = _error_text(error)
            text = json.dumps({"status": "error", "message": message}) if json_report else f"Error: {message}"
            typer.echo(text, err=True)
            raise typer.Exit(code=2) from error
        return

    if any(
        value
        for value in (
            manifest,
            checkpoint,
            nominal_checkpoint,
            target_deck,
            generated_note_type,
            tag,
            recipe,
            nominal_recipe,
            terminology,
            meaning_front,
            meaning_back,
            approve_reuse,
            approve_allocation,
            approve_removal,
            approve_scope,
            approve_fresh_import,
            legacy_note_type,
            json_report,
            report_csv,
            report_table,
        )
    ):
        raise typer.BadParameter("Profile-only options require --profile.")
    if usfx is None:
        raise typer.BadParameter("--usfx is required unless --profile is provided.")
    from ..cli import preview_usfx_clozes

    preview_usfx_clozes(
        input,
        usfx,
        anki_front=anki_front,
        max_examples=max_examples,
        joiner=joiner,
        stopwords=stopwords,
        word_forms=word_forms,
        lemmas=lemmas,
        ignore_pattern=ignore_pattern,
        multi_cloze_per_verse=multi_cloze_per_verse,
        limit=limit,
    )


__all__ = [
    "generate_impl",
    "preview_impl",
    "render_principal_part_preview",
    "run_principal_part_export",
    "run_principal_part_preview",
]
