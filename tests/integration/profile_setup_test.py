import csv
import json
import unicodedata
from dataclasses import replace
from pathlib import Path
from typing import cast

import click
import pytest
from click.testing import CliRunner, Result
from typer.main import get_command as _typer_get_command

from latinitas_cards.cli import app
from latinitas_cards.profile import DeckProfile, load_profile, suffix_warning
from latinitas_cards.profile_setup import apply_profile_overrides, propose_profile, propose_profile_from_inspection
from latinitas_cards.sources import CanonicalSourceRecord, SourceInspection, SourceProvenance

FIXTURE = Path(__file__).parents[1] / "fixtures" / "representative-university-latin.apkg"


def _command(runner: CliRunner, arguments: list[str]) -> Result:
    return runner.invoke(cast(click.Command, _typer_get_command(app)), ["setup", *arguments])


def _write_csv(path: Path) -> None:
    path.write_text(
        "Stable ID,Lemma,Forms,German gloss,Reference\n"
        'entry-1,dīcō,"dīcere,dīcō,dīxī,dictum",sagen,synthetic-1\n'
        'entry-2,ferō,"ferre,ferō,tulī,lātum",,synthetic-2\n',
        encoding="utf-8",
    )


def _write_duplicate_id_csv(path: Path) -> None:
    path.write_text(
        "Stable ID,Lemma,Forms,German gloss,Reference\n"
        'entry-1,dīcō,"dīcere,dīcō,dīxī,dictum",sagen,synthetic-1\n'
        'entry-1,ferō,"ferre,ferō,tulī,lātum",,synthetic-2\n',
        encoding="utf-8",
    )


def _record(note_type: str, identity: str, entry: str) -> CanonicalSourceRecord:
    return CanonicalSourceRecord(
        source_kind="apkg",
        note_type=note_type,
        fields={
            "Entry": entry,
            "Forms": "ferre, ferō, tulī, lātum",
            "German gloss": "tragen",
        },
        provenance=SourceProvenance(source_path=Path("multi.apkg"), location=f"note {identity}"),
        source_identity=identity,
        note_guid=identity,
    )


def test_representative_apkg_proposal_uses_approved_roles_and_shows_uncertainty() -> None:
    proposal = propose_profile(FIXTURE)

    assert proposal.profile.note_type == "Representative Latin Vocabulary"
    assert proposal.profile.fields.lexical_entry_field == "Entry"
    assert proposal.profile.fields.principal_parts_field == "Construction hints"
    assert proposal.profile.fields.meaning_field == "German gloss"
    assert proposal.profile.principal_parts.roles == (
        "present_infinitive",
        "present_1s",
        "perfect_1s",
        "perfect_passive_participle",
    )
    assert proposal.profile.principal_parts.separators == (",",)
    assert proposal.profile.selected_recipes == (
        "principal_part_completion",
        "principal_part_recognition",
    )
    assert any("eligibility" in uncertainty.lower() for uncertainty in proposal.uncertainties)
    assert any(example.structural_status == "success" for example in proposal.examples)


@pytest.mark.parametrize("include_tag", [False, True])
def test_setup_confirmed_csv_profile_is_saved_without_mutating_source_and_reports_json(
    tmp_path: Path, include_tag: bool
) -> None:
    source = tmp_path / "source.csv"
    profile_path = tmp_path / "project" / "profile.json"
    _write_csv(source)
    source_before = source.read_bytes()

    result = _command(
        CliRunner(),
        [
            "--input",
            str(source),
            "--profile",
            str(profile_path),
            "--non-interactive",
            "--confirm",
            "--json",
            *(["--include-source-tag", "Verb"] if include_tag else []),
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "saved"
    assert payload["profile"]["source_identity"] == {"strategy": "source_id_field", "field": "Stable ID"}
    assert payload["effective_profile"]["language_tag"] == "de"
    assert payload["effective_profile"].get("include_source_tag") == ("Verb" if include_tag else None)
    assert profile_path.exists()
    saved = DeckProfile.from_json(profile_path.read_text(encoding="utf-8"))
    assert saved.fields.lexical_entry_field == "Lemma"
    assert saved.include_source_tag == ("Verb" if include_tag else None)
    assert source.read_bytes() == source_before


def test_setup_explicit_corrections_are_persisted_and_cancelled_setup_writes_nothing(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    corrected_path = tmp_path / "corrected.json"
    cancelled_path = tmp_path / "cancelled.json"
    _write_csv(source)
    source_before = source.read_bytes()

    corrected = _command(
        CliRunner(),
        [
            "--input",
            str(source),
            "--profile",
            str(corrected_path),
            "--principal-parts-field",
            "Forms",
            "--without-meaning-field",
            "--generated-note-type",
            "Corrected Principal Parts",
            "--non-interactive",
            "--confirm",
        ],
    )

    assert corrected.exit_code == 0
    saved = DeckProfile.from_json(corrected_path.read_text(encoding="utf-8"))
    assert saved.fields.principal_parts_field == "Forms"
    assert saved.fields.meaning_field is None
    assert saved.generated_note_type == "Corrected Principal Parts"
    assert source.read_bytes() == source_before

    cancelled = _command(
        CliRunner(),
        [
            "--input",
            str(source),
            "--profile",
            str(cancelled_path),
            "--non-interactive",
        ],
    )

    assert cancelled.exit_code == 0
    assert "cancelled" in cancelled.stdout.lower()
    assert not cancelled_path.exists()
    assert source.read_bytes() == source_before


def test_setup_interactive_flow_shows_examples_uncertainty_and_requires_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    source = tmp_path / "source.csv"
    profile_path = tmp_path / "interactive.json"
    _write_csv(source)
    prompts = "\n" * 15 + "y\n"

    result = CliRunner().invoke(
        cast(click.Command, _typer_get_command(app)),
        ["setup", "--input", str(source), "--profile", str(profile_path)],
        input=prompts,
    )

    assert result.exit_code == 0
    assert "Representative examples:" in result.output
    assert "Uncertainty:" in result.output
    assert "Source identity: source_id_field (field: Stable ID)" in result.output
    assert "Generated-content language tag: de" in result.output
    assert profile_path.exists()
    assert DeckProfile.from_json(profile_path.read_text(encoding="utf-8")).fields.meaning_field == "German gloss"


@pytest.mark.parametrize("meaning", ["Deutsch\x07", "-"])
def test_a_new_interactive_setup_suggests_the_fields_that_it_recognized(
    meaning: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    source, profile_path, quiet = (tmp_path / name for name in ("source.csv", "asked.json", "quiet.json"))
    source.write_text(f'ID,Latein\x07,Formen\x07,{meaning}\n1,ferre,"ferre,ferō,tulī,lātum",tragen\n', encoding="utf-8")
    arguments = ["--input", str(source), "--profile"]
    assert _command(CliRunner(), [*arguments, str(quiet), "--non-interactive", "--confirm"]).exit_code == 0

    def answer(answers: str) -> str:
        profile_path.unlink(missing_ok=True)
        command = cast(click.Command, _typer_get_command(app))
        result = CliRunner().invoke(command, ["setup", *arguments, str(profile_path)], input=answers)
        assert result.exit_code == 0, result.output
        assert "\x07" not in result.output
        return result.output

    shown = answer("\n" * 15 + "y\n")
    assert profile_path.read_bytes() == quiet.read_bytes()
    assert load_profile(profile_path).fields.meaning_field == meaning
    name = meaning.replace("\x07", "\\x07")
    assert f"Optional German gloss/meaning field (- for none) [{name}]: " in shown
    assert "Lexical-entry field [Latein\\x07]: " in shown and "Principal-parts field [Formen\\x07]: " in shown
    # Without a meaning, setup asks nothing about it.
    assert "Meaning on completion and" not in answer("\n" * 3 + "-\n" + "\n" * 9 + "y\n")
    assert load_profile(profile_path).fields.meaning_field is None


def test_a_new_interactive_setup_suggests_no_meaning_that_the_answered_note_type_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    other = replace(_record("Beta", "2", "ferre"), fields={"Entry": "ferre", "Forms": "ferre, ferō, tulī, lātum"})
    inspection = SourceInspection(
        records=(_record("Alpha", "1", "ferre"), other),
        note_types=("Alpha", "Beta"),
        fields_by_note_type={"Alpha": ("Entry", "Forms", "German gloss"), "Beta": ("Entry", "Forms")},
    )
    monkeypatch.setattr("latinitas_cards.setup_flow.inspect_source", lambda _: inspection)
    source, profile_path = tmp_path / "multi.apkg", tmp_path / "profile.json"
    source.touch()
    result = CliRunner().invoke(
        cast(click.Command, _typer_get_command(app)),
        ["setup", "--input", str(source), "--profile", str(profile_path)],
        input="Beta\n" + "\n" * 12 + "y\n",
    )
    assert result.exit_code == 0, result.output
    assert "meaning field (blank for none): " in result.output
    assert load_profile(profile_path).fields.meaning_field is None
    # A saved field is still offered, and setup then says that it does not fit.
    propose_profile_from_inspection(inspection, source).profile.save(profile_path)
    kept = _reconfigure(source, profile_path, answers="Beta\n" + "\n" * 14 + "y\n")
    assert kept.exit_code == 2 and "meaning field is missing from the source" in kept.output


def test_a_mistyped_meaning_field_stops_a_new_interactive_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    source, profile_path = tmp_path / "source.csv", tmp_path / "profile.json"
    _write_csv(source)
    arguments = ["setup", "--input", str(source), "--profile", str(profile_path), "--meaning-field", "Typo"]
    command = cast(click.Command, _typer_get_command(app))
    result = CliRunner().invoke(command, arguments, input="\n" * 15 + "y\n")
    assert result.exit_code == 2 and "meaning field is missing from the source" in result.output
    assert not profile_path.exists()


def test_correcting_note_type_rebuilds_examples_and_counts_from_all_note_types() -> None:
    records = (_record("Alpha", "alpha-guid", "alpha"), _record("Beta", "beta-guid", "beta"))
    inspection = SourceInspection(
        records=records,
        note_types=("Alpha", "Beta"),
        fields_by_note_type={"Alpha": ("Entry", "Forms", "German gloss"), "Beta": ("Entry", "Forms", "German gloss")},
    )

    proposal = propose_profile_from_inspection(inspection, Path("multi.apkg"), note_type="Alpha")
    corrected = apply_profile_overrides(proposal, {"note_type": "Beta"})

    assert corrected.record_count == 1
    assert corrected.fields == ("Entry", "Forms", "German gloss")
    assert [example.lexical_entry for example in corrected.examples] == ["beta"]


def test_setup_rejects_duplicate_source_ids_on_save_and_reuse(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    profile_path = tmp_path / "profile.json"
    _write_duplicate_id_csv(source)

    rejected = _command(
        CliRunner(),
        [
            "--input",
            str(source),
            "--profile",
            str(profile_path),
            "--source-id-field",
            "Stable ID",
            "--non-interactive",
            "--confirm",
        ],
    )

    assert rejected.exit_code != 0
    assert "unique" in rejected.output.lower()
    assert not profile_path.exists()

    valid_source = tmp_path / "valid.csv"
    _write_csv(valid_source)
    initial = _command(
        CliRunner(),
        ["--input", str(valid_source), "--profile", str(profile_path), "--non-interactive", "--confirm"],
    )
    _write_duplicate_id_csv(valid_source)
    reused = _command(
        CliRunner(),
        ["--input", str(valid_source), "--profile", str(profile_path), "--non-interactive"],
    )

    assert initial.exit_code == 0
    assert reused.exit_code != 0
    assert "unique" in reused.output.lower()


def test_json_mode_requires_non_interactive_execution(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    profile_path = tmp_path / "profile.json"
    _write_csv(source)

    result = _command(CliRunner(), ["--input", str(source), "--profile", str(profile_path), "--json"])

    assert result.exit_code != 0
    assert "--json" in result.output
    assert not profile_path.exists()


def test_setup_rejects_profile_path_that_aliases_source(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    _write_csv(source)
    before = source.read_bytes()

    result = _command(
        CliRunner(),
        [
            "--input",
            str(source),
            "--profile",
            str(source),
            "--reconfigure",
            "--non-interactive",
            "--confirm",
        ],
    )

    assert result.exit_code != 0
    assert "source" in result.output.lower() and "profile" in result.output.lower()
    assert source.read_bytes() == before


def test_setup_bounds_and_escapes_untrusted_example_values(tmp_path: Path) -> None:
    source = tmp_path / "unsafe.csv"
    source.write_text(
        "Stable ID,Lemma,Forms,German gloss,Reference\n"
        'entry-1,"amo\nINJECT\x1b[31m\u202eRTL","amare, amo, amavi, amatum",sagen,synthetic-1\n',
        encoding="utf-8",
    )
    profile_path = tmp_path / "profile.json"

    result = _command(
        CliRunner(),
        ["--input", str(source), "--profile", str(profile_path), "--non-interactive"],
    )

    assert result.exit_code == 0
    assert "\x1b[31m" not in result.output
    assert "\u202e" not in result.output
    assert "\\n" in result.output
    assert "\\u202e" in result.output


def test_setup_reports_profile_filesystem_errors_without_traceback(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    blocked_parent = tmp_path / "blocked"
    _write_csv(source)
    blocked_parent.write_text("not a directory", encoding="utf-8")

    result = _command(
        CliRunner(),
        [
            "--input",
            str(source),
            "--profile",
            str(blocked_parent / "profile.json"),
            "--non-interactive",
            "--confirm",
        ],
    )

    assert result.exit_code != 0
    assert "could not save profile" in result.output.lower()
    assert "traceback" not in result.output.lower()


def test_setup_reuses_confirmed_profiles_for_csv_and_apkg_without_repeating_setup(tmp_path: Path) -> None:
    runner = CliRunner()
    csv_source = tmp_path / "source.csv"
    csv_profile = tmp_path / "csv-profile.json"
    _write_csv(csv_source)

    initial_csv = _command(
        runner,
        [
            "--input",
            str(csv_source),
            "--profile",
            str(csv_profile),
            "--non-interactive",
            "--confirm",
        ],
    )
    reused_csv = _command(
        runner,
        ["--input", str(csv_source), "--profile", str(csv_profile), "--non-interactive", "--json"],
    )

    assert initial_csv.exit_code == 0
    assert reused_csv.exit_code == 0
    assert json.loads(reused_csv.stdout)["status"] == "reused"
    assert json.loads(reused_csv.stdout)["status"] != "proposal"

    apkg_profile = tmp_path / "apkg-profile.json"
    initial_apkg = _command(
        runner,
        [
            "--input",
            str(FIXTURE),
            "--profile",
            str(apkg_profile),
            "--non-interactive",
            "--confirm",
        ],
    )
    reused_apkg = _command(
        runner,
        ["--input", str(FIXTURE), "--profile", str(apkg_profile), "--non-interactive", "--json"],
    )

    assert initial_apkg.exit_code == 0
    assert reused_apkg.exit_code == 0
    assert json.loads(reused_apkg.stdout)["status"] == "reused"


def test_setup_reuse_reports_only_the_saved_note_type_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "multi.apkg"
    profile_path = tmp_path / "profile.json"
    source.write_bytes(b"synthetic package placeholder")
    DeckProfile.default(
        note_type="Alpha",
        lexical_entry_field="Entry",
        principal_parts_field="Forms",
        meaning_field="German gloss",
        principal_part_roles=("present_1s", "present_infinitive", "perfect_1s", "supine"),
        separators=(",",),
    ).save(profile_path)
    inspection = SourceInspection(
        records=(_record("Alpha", "alpha-guid", "alpha"), _record("Beta", "beta-guid", "beta")),
        note_types=("Alpha", "Beta"),
        fields_by_note_type={"Alpha": ("Entry", "Forms", "German gloss"), "Beta": ("Entry", "Forms", "German gloss")},
    )
    monkeypatch.setattr("latinitas_cards.setup_flow.inspect_source", lambda _: inspection)

    result = _command(
        CliRunner(),
        ["--input", str(source), "--profile", str(profile_path), "--non-interactive"],
    )

    assert result.exit_code == 0
    assert "inspected 1 record(s)" in result.stdout
    assert "inspected 2 record(s)" not in result.stdout


def test_setup_rejects_unsupported_saved_profile_schema_without_overwriting_it(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    profile_path = tmp_path / "unsupported.json"
    _write_csv(source)
    profile_path.write_text('{"schema_version": 99}\n', encoding="utf-8")
    before = profile_path.read_bytes()

    result = _command(
        CliRunner(),
        ["--input", str(source), "--profile", str(profile_path), "--non-interactive"],
    )

    assert result.exit_code != 0
    assert "Unsupported profile schema version 99" in result.output
    assert profile_path.read_bytes() == before


def _write_lesson_code_csv(path: Path) -> None:
    path.write_text(
        "LatinumB_Lektion,Latein,LatinumB_Formen\n"
        '12,amō,"amāre, amō, amāvī, amātum"\n'
        '13,ferō,"ferre, ferō, tulī, lātum"\n',
        encoding="utf-8",
    )


def _write_renamed_lesson_code_csv(path: Path) -> None:
    path.write_text(
        'Spalte A,Spalte B,Spalte C\n12,amō,"amāre, amō, amāvī, amātum"\n13,ferō,"ferre, ferō, tulī, lātum"\n',
        encoding="utf-8",
    )


def _write_misleading_name_csv(path: Path) -> None:
    path.write_text(
        "Latein Vokabel,Lektion Nr,Formen der Wörter\n"
        '12,amō,"amāre, amō, amāvī, amātum"\n'
        '13,ferō,"ferre, ferō, tulī, lātum"\n',
        encoding="utf-8",
    )


def _write_tied_lexical_csv(path: Path) -> None:
    path.write_text(
        'Wort A,Wort B,Formen\namō,amō,"amāre, amō, amāvī, amātum"\nferō,ferō,"ferre, ferō, tulī, lātum"\n',
        encoding="utf-8",
    )


def _write_sparse_lexical_csv(path: Path) -> None:
    path.write_text(
        "Lektion,Wort,Formen\n"
        '7,amō,"amāre, amō, amāvī, amātum"\n'
        '8,,"ferre, ferō, tulī, lātum"\n'
        '9,,"tollere, tollō, sustulī, lātum"\n',
        encoding="utf-8",
    )


def test_lesson_code_values_do_not_outrank_latin_content_for_lexical_entry(tmp_path: Path) -> None:
    source = tmp_path / "lesson-codes.csv"
    _write_lesson_code_csv(source)

    proposal = propose_profile(source)

    assert proposal.profile.fields.lexical_entry_field == "Latein"
    assert proposal.profile.fields.principal_parts_field == "LatinumB_Formen"
    assert proposal.field_choices_required == ()

    by_field = {candidate.field: candidate for candidate in proposal.field_candidates}
    lexical = by_field["Latein"]
    assert lexical.role == "lexical_entry"
    assert "amō" in lexical.sample_values and "ferō" in lexical.sample_values
    assert any("match a principal-part form" in reason for reason in lexical.evidence)

    lesson = by_field["LatinumB_Lektion"]
    assert lesson.role == "unmapped"
    assert any("numeric" in reason for reason in lesson.evidence)
    assert any("0/2" in reason for reason in lesson.evidence)
    assert lesson.sample_values == ("12", "13")


def test_equivalent_renamed_fixture_selects_the_same_fields(tmp_path: Path) -> None:
    source = tmp_path / "renamed.csv"
    _write_renamed_lesson_code_csv(source)

    proposal = propose_profile(source)

    assert proposal.profile.fields.lexical_entry_field == "Spalte B"
    assert proposal.profile.fields.principal_parts_field == "Spalte C"
    assert proposal.field_choices_required == ()


def test_misleading_field_names_lose_to_content_evidence(tmp_path: Path) -> None:
    source = tmp_path / "misleading.csv"
    _write_misleading_name_csv(source)

    proposal = propose_profile(source)

    assert proposal.profile.fields.lexical_entry_field == "Lektion Nr"
    assert proposal.profile.fields.principal_parts_field == "Formen der Wörter"
    assert proposal.field_choices_required == ()


def test_tied_lexical_evidence_requires_explicit_choice_before_saving(tmp_path: Path) -> None:
    source = tmp_path / "tied.csv"
    _write_tied_lexical_csv(source)

    proposal = propose_profile(source)

    assert proposal.profile.fields.lexical_entry_field in {"Wort A", "Wort B"}
    assert len(proposal.field_choices_required) == 1
    required = proposal.field_choices_required[0]
    assert required.role == "lexical_entry"
    assert required.candidates == ("Wort A", "Wort B")
    assert "tie" in required.reason.lower()


def test_tied_lexical_evidence_blocks_confirmed_save_and_explicit_choice_saves_and_reloads(
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    source = tmp_path / "tied.csv"
    profile_path = tmp_path / "tied-profile.json"
    _write_tied_lexical_csv(source)

    rejected = _command(
        runner,
        ["--input", str(source), "--profile", str(profile_path), "--non-interactive", "--confirm"],
    )
    assert rejected.exit_code != 0
    assert "explicit" in rejected.output.lower()
    assert not profile_path.exists()

    cancelled = _command(
        runner,
        ["--input", str(source), "--profile", str(profile_path), "--non-interactive"],
    )
    assert cancelled.exit_code == 0
    assert "cancelled" in cancelled.stdout.lower()
    assert "field choice required" in cancelled.stdout.lower()
    assert not profile_path.exists()

    cancelled_json = _command(
        runner,
        ["--input", str(source), "--profile", str(profile_path), "--non-interactive", "--json"],
    )
    assert cancelled_json.exit_code == 0
    cancelled_payload = json.loads(cancelled_json.stdout)
    assert cancelled_payload["status"] == "cancelled"
    assert [choice["role"] for choice in cancelled_payload["field_choices_required"]] == ["lexical_entry"]
    assert not profile_path.exists()

    saved = _command(
        runner,
        [
            "--input",
            str(source),
            "--profile",
            str(profile_path),
            "--lexical-entry-field",
            "Wort B",
            "--non-interactive",
            "--confirm",
        ],
    )
    assert saved.exit_code == 0
    persisted = DeckProfile.from_json(profile_path.read_text(encoding="utf-8"))
    assert persisted.fields.lexical_entry_field == "Wort B"

    reused = _command(
        runner,
        ["--input", str(source), "--profile", str(profile_path), "--non-interactive", "--json"],
    )
    assert reused.exit_code == 0
    assert json.loads(reused.stdout)["status"] == "reused"


def test_sparse_lexical_evidence_requires_explicit_choice_before_saving(tmp_path: Path) -> None:
    runner = CliRunner()
    source = tmp_path / "sparse.csv"
    profile_path = tmp_path / "sparse-profile.json"
    _write_sparse_lexical_csv(source)

    proposal = propose_profile(source)
    assert len(proposal.field_choices_required) == 1
    required = proposal.field_choices_required[0]
    assert required.role == "lexical_entry"
    assert "sparse" in required.reason.lower()

    rejected = _command(
        runner,
        ["--input", str(source), "--profile", str(profile_path), "--non-interactive", "--confirm"],
    )
    assert rejected.exit_code != 0
    assert "explicit" in rejected.output.lower()
    assert not profile_path.exists()

    saved = _command(
        runner,
        [
            "--input",
            str(source),
            "--profile",
            str(profile_path),
            "--lexical-entry-field",
            "Wort",
            "--non-interactive",
            "--confirm",
        ],
    )
    assert saved.exit_code == 0
    assert DeckProfile.from_json(profile_path.read_text(encoding="utf-8")).fields.lexical_entry_field == "Wort"


def test_interactive_tied_setup_requires_typing_an_explicit_field_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    source = tmp_path / "tied.csv"
    profile_path = tmp_path / "interactive-tied.json"
    _write_tied_lexical_csv(source)

    saved = CliRunner().invoke(
        cast(click.Command, _typer_get_command(app)),
        ["setup", "--input", str(source), "--profile", str(profile_path)],
        input="Wort A\n" + "\n" * 13 + "y\n",
    )

    assert saved.exit_code == 0
    assert "Field choice required" in saved.output
    assert DeckProfile.from_json(profile_path.read_text(encoding="utf-8")).fields.lexical_entry_field == "Wort A"

    empty_choice_path = tmp_path / "interactive-empty.json"
    rejected = CliRunner().invoke(
        cast(click.Command, _typer_get_command(app)),
        ["setup", "--input", str(source), "--profile", str(empty_choice_path)],
        input="\n" + "\n" * 13 + "y\n",
    )

    assert rejected.exit_code != 0
    assert "explicit" in rejected.output.lower()
    assert not empty_choice_path.exists()


def test_interactive_rejected_final_confirmation_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    source = tmp_path / "source.csv"
    profile_path = tmp_path / "rejected.json"
    _write_csv(source)

    result = CliRunner().invoke(
        cast(click.Command, _typer_get_command(app)),
        ["setup", "--input", str(source), "--profile", str(profile_path)],
        input="\n" * 15 + "n\n",
    )

    assert result.exit_code == 0
    assert "cancelled" in result.output.lower()
    assert not profile_path.exists()


def test_proposal_output_shows_candidate_values_and_reasons(tmp_path: Path) -> None:
    source = tmp_path / "lesson-codes.csv"
    profile_path = tmp_path / "reasons.json"
    _write_lesson_code_csv(source)

    result = _command(CliRunner(), ["--input", str(source), "--profile", str(profile_path), "--non-interactive"])

    assert result.exit_code == 0
    assert "Field-candidate evidence:" in result.stdout
    assert "Latein -> lexical_entry" in result.stdout
    assert "LatinumB_Lektion -> unmapped" in result.stdout
    assert "match a principal-part form" in result.stdout
    assert "'12'" in result.stdout


def _write_tied_principal_csv(path: Path) -> None:
    path.write_text(
        "Wort,Formen A,Formen B\n"
        'amō,"amāre, amō, amāvī, amātum","amāre, amō, amāvī, amātum"\n'
        'ferō,"ferre, ferō, tulī, lātum","ferre, ferō, tulī, lātum"\n',
        encoding="utf-8",
    )


def test_tied_principal_evidence_requires_explicit_choice_and_flag_remedy_saves(tmp_path: Path) -> None:
    runner = CliRunner()
    source = tmp_path / "tied-principal.csv"
    profile_path = tmp_path / "tied-principal-profile.json"
    _write_tied_principal_csv(source)

    proposal = propose_profile(source)
    assert proposal.profile.fields.principal_parts_field in {"Formen A", "Formen B"}
    assert [required.role for required in proposal.field_choices_required] == ["principal_parts"]
    assert "principal-part structure" in proposal.field_choices_required[0].reason
    assert proposal.field_choices_required[0].candidates == ("Formen A", "Formen B")

    rejected = _command(
        runner,
        ["--input", str(source), "--profile", str(profile_path), "--non-interactive", "--confirm"],
    )
    assert rejected.exit_code != 0
    assert "explicit" in rejected.output.lower()
    assert not profile_path.exists()

    saved = _command(
        runner,
        [
            "--input",
            str(source),
            "--profile",
            str(profile_path),
            "--principal-parts-field",
            "Formen A",
            "--non-interactive",
            "--confirm",
        ],
    )
    assert saved.exit_code == 0
    assert DeckProfile.from_json(profile_path.read_text(encoding="utf-8")).fields.principal_parts_field == "Formen A"


def test_missing_principal_structure_requires_explicit_principal_choice(tmp_path: Path) -> None:
    source = tmp_path / "no-structure.csv"
    source.write_text("Eintrag,Notiz\namo,kurze Notiz\n", encoding="utf-8")
    profile_path = tmp_path / "no-structure.json"

    proposal = propose_profile(source)

    assert [required.role for required in proposal.field_choices_required] == ["principal_parts"]
    assert "separator pattern" in proposal.field_choices_required[0].reason

    result = _command(
        CliRunner(),
        ["--input", str(source), "--profile", str(profile_path), "--non-interactive", "--confirm"],
    )
    assert result.exit_code != 0
    assert "explicit" in result.output.lower()
    assert not profile_path.exists()


def test_interactive_principal_choice_prompt_rejects_empty_and_unknown_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    source = tmp_path / "tied-principal.csv"
    profile_path = tmp_path / "interactive-principal.json"
    _write_tied_principal_csv(source)

    saved = CliRunner().invoke(
        cast(click.Command, _typer_get_command(app)),
        ["setup", "--input", str(source), "--profile", str(profile_path)],
        input="FormenA\nFormen A\n" + "\n" * 13 + "y\n",
    )

    assert saved.exit_code == 0
    assert "Unknown field" in saved.output
    assert DeckProfile.from_json(profile_path.read_text(encoding="utf-8")).fields.principal_parts_field == "Formen A"

    rejected_path = tmp_path / "interactive-principal-empty.json"
    rejected = CliRunner().invoke(
        cast(click.Command, _typer_get_command(app)),
        ["setup", "--input", str(source), "--profile", str(rejected_path)],
        input="\n" + "\n" * 13 + "y\n",
    )

    assert rejected.exit_code != 0
    assert "explicit" in rejected.output.lower()
    assert not rejected_path.exists()


def test_bogus_explicit_field_override_reports_clean_validation_error(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    profile_path = tmp_path / "bogus.json"
    _write_csv(source)

    result = _command(
        CliRunner(),
        [
            "--input",
            str(source),
            "--profile",
            str(profile_path),
            "--principal-parts-field",
            "Bogus",
            "--non-interactive",
            "--confirm",
        ],
    )

    assert result.exit_code == 2
    assert not isinstance(result.exception, StopIteration)
    assert "configured principal-parts field is missing from the source" in result.output
    assert not profile_path.exists()


def _record_with_fields(note_type: str, identity: str, fields: dict[str, str]) -> CanonicalSourceRecord:
    return CanonicalSourceRecord(
        source_kind="apkg",
        note_type=note_type,
        fields=fields,
        provenance=SourceProvenance(source_path=Path("multi.apkg"), location=f"note {identity}"),
        source_identity=identity,
        note_guid=identity,
    )


def test_note_type_override_with_disjoint_fields_rebuilds_evidence_safely() -> None:
    inspection = SourceInspection(
        records=(
            _record_with_fields("Alpha", "alpha-guid", {"Latein": "amō", "Forms": "amāre, amō, amāvī, amātum"}),
            _record_with_fields("Beta", "beta-guid", {"Lemma": "ferō", "Forms": "ferre, ferō, tulī, lātum"}),
        ),
        note_types=("Alpha", "Beta"),
        fields_by_note_type={
            "Alpha": ("Latein", "Forms"),
            "Beta": ("Lemma", "Forms"),
        },
    )

    proposal = propose_profile_from_inspection(inspection, Path("multi.apkg"), note_type="Alpha")
    corrected = apply_profile_overrides(proposal, {"note_type": "Beta"})

    assert corrected.record_count == 1
    assert corrected.fields == ("Forms", "Lemma")

    empty = apply_profile_overrides(proposal, {"note_type": "Gamma"})

    assert empty.record_count == 0
    assert empty.fields == ()


def test_nfd_decomposed_values_still_rank_by_content(tmp_path: Path) -> None:
    source = tmp_path / "nfd.csv"
    source.write_text(
        "Lektion,Latein,Formen\n"
        f'12,{unicodedata.normalize("NFD", "amō")},"amāre, amō, amāvī, amātum"\n'
        f'13,{unicodedata.normalize("NFD", "ferō")},"ferre, ferō, tulī, lātum"\n',
        encoding="utf-8",
    )

    proposal = propose_profile(source)

    assert proposal.profile.fields.lexical_entry_field == "Latein"
    assert proposal.field_choices_required == ()


@pytest.mark.parametrize("confirm", [False, True])
def test_reconfigure_preserves_morphology_and_applies_explicit_corrections(tmp_path: Path, confirm: bool) -> None:
    source = tmp_path / "source.csv"
    profile_path = tmp_path / "profile.json"
    _write_csv(source)
    original = propose_profile(source).profile.apply_overrides(
        {"morphology": {"theme": "monochrome", "appearance": "dark", "comparison": "disclosure"}}
    )
    original.save(profile_path)
    before = profile_path.read_bytes()
    source_before = source.read_bytes()
    arguments = [
        "--input",
        str(source),
        "--profile",
        str(profile_path),
        "--reconfigure",
        "--non-interactive",
        "--json",
        "--target-deck",
        "Reviewed Latin",
    ]
    if confirm:
        arguments.append("--confirm")
    result = _command(CliRunner(), arguments)

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == ("saved" if confirm else "cancelled")
    loaded = DeckProfile.from_json(profile_path.read_text(encoding="utf-8"))
    assert loaded.morphology == original.morphology
    assert DeckProfile.from_json(loaded.to_json()) == loaded
    assert source.read_bytes() == source_before
    if confirm:
        assert payload["effective_profile"]["morphology"] == {
            "version": 1,
            "theme": "monochrome",
            "appearance": "dark",
            "comparison": "disclosure",
            "terminology": {"version": 1, "language": "latin"},
        }
        assert loaded.target_deck == "Reviewed Latin"
        assert loaded.fields == original.fields
        reused = _command(
            CliRunner(),
            [
                "--input",
                str(source),
                "--profile",
                str(profile_path),
                "--non-interactive",
                "--json",
            ],
        )
        assert reused.exit_code == 0, reused.output
        assert json.loads(reused.stdout)["effective_profile"] == loaded.to_machine_readable()
    else:
        assert profile_path.read_bytes() == before


@pytest.mark.parametrize("reconfigure", [False, True])
def test_setup_rejects_versionless_morphology_without_overwriting_profile(tmp_path: Path, reconfigure: bool) -> None:
    source = tmp_path / "source.csv"
    profile_path = tmp_path / "profile.json"
    _write_csv(source)
    data = propose_profile(source).profile.to_machine_readable()
    data["morphology"] = {"theme": "monochrome"}
    profile_path.write_text(json.dumps(data), encoding="utf-8")
    before = profile_path.read_bytes()
    arguments = ["--input", str(source), "--profile", str(profile_path), "--non-interactive", "--confirm"]
    if reconfigure:
        arguments.append("--reconfigure")

    result = _command(CliRunner(), arguments)

    assert result.exit_code == 2, result.output
    assert "morphology" in result.output and "version" in result.output
    assert "required" in result.output
    assert profile_path.read_bytes() == before


def _reconfigure(source: Path, profile_path: Path, *options: str, answers: str | None = None) -> Result:
    arguments = ["--input", str(source), "--profile", str(profile_path), "--reconfigure", *options]
    if answers is None:
        arguments += ["--non-interactive", "--confirm"]
    return CliRunner().invoke(cast(click.Command, _typer_get_command(app)), ["setup", *arguments], input=answers)


def _customised(source: Path) -> DeckProfile:
    """Every setting differs from what a new proposal for this source gives."""

    return propose_profile(source).profile.apply_overrides(
        {
            "note_type": "Meine Vokabeln",
            "include_source_tag": "Verb",
            "source_identity": {"strategy": "source_id_field", "field": "Reference"},
            "fields": {"meaning_field": "German gloss"},
            "principal_parts": {
                "roles": ("present_infinitive", "present_1s", "perfect_1s", "supine"),
                "pipe_alternatives": True,
                "trailing_poet_hint": True,
                "separators": (",", ",", ","),
            },
            "language_tag": "en",
            "generated_note_type": "Meine Karten",
            "target_deck": "Schule::Latein",
            "tags": ("schule",),
            "selected_recipes": ("principal_part_recognition",),
            "morphology": {"theme": "monochrome", "terminology": {"language": "user"}},
        }
    )


def test_reconfigure_keeps_every_saved_value_and_shows_other_proposals(tmp_path: Path) -> None:
    source, profile_path = tmp_path / "source.csv", tmp_path / "profile.json"
    _write_csv(source)
    saved = _customised(source)
    saved.save(profile_path)
    before = profile_path.read_bytes()

    result = _reconfigure(source, profile_path)
    assert result.exit_code == 0, result.output
    assert profile_path.read_bytes() == before
    assert 'language_tag: saved "en"; new proposal "de"; kept' in result.output
    assert "Grammatical terms on answers: user (en)" in result.output
    assert 'morphology.terminology.language: saved "user"; new proposal "latin"; kept' in result.output
    assert 'target_deck: saved "Schule::Latein"; new proposal "Latin::Latinitas"; kept' in result.output

    changed = _reconfigure(
        source,
        profile_path,
        *("--meaning-front", "hide", "--meaning-back", "disclosure", "--withheld-analysis", "hide"),
        *("--language-tag", "de", "--no-include-source-tag", "--terminology", "latin", "--json"),
    )
    assert changed.exit_code == 0, changed.output
    expected = saved.apply_overrides(
        {
            "presentation": {"meaning_front": "hide", "meaning_back": "disclosure", "withheld_analysis": "hide"},
            "language_tag": "de",
            "include_source_tag": None,
            "morphology": {"terminology": {"language": "latin"}},
        }
    )
    assert load_profile(profile_path) == expected
    assert "include_source_tag" not in json.loads(profile_path.read_text())
    differences = {item["setting"]: item for item in json.loads(changed.stdout)["saved_differences"]}
    assert differences["language_tag"] == {
        "setting": "language_tag",
        "saved": "en",
        "proposed": "de",
        "effective": "de",
    }
    # One presentation setting changes without the others.
    front = _reconfigure(source, profile_path, "--meaning-front", "show")
    assert front.exit_code == 0, front.output
    assert "Withheld analysis on answers: hide" in front.output
    assert "Grammatical terms on answers: latin (la)" in front.output
    assert "Meaning on card backs: disclosure" in front.output and "by hand with disclosure-de-1" in front.output
    assert load_profile(profile_path) == expected.apply_overrides({"presentation": {"meaning_front": "show"}})
    # Turning only the new settings off again restores the rest, byte for byte.
    restored = _reconfigure(
        source,
        profile_path,
        *("--meaning-back", "inline", "--withheld-analysis", "placeholders"),
        *("--language-tag", "en", "--include-source-tag", "Verb", "--terminology", "user"),
    )
    assert restored.exit_code == 0, restored.output
    assert profile_path.read_bytes() == before


def test_reconfigure_proposes_missing_fields_again_and_stops_on_a_setting_that_no_longer_fits(tmp_path: Path) -> None:
    source, profile_path = tmp_path / "source.csv", tmp_path / "profile.json"
    _write_csv(source)
    saved = _customised(source)
    saved.save(profile_path)
    source.write_text(source.read_text().replace("Lemma", "Latein").replace("German gloss", "Bedeutung"))
    assert _reconfigure(source, profile_path).exit_code == 0
    assert load_profile(profile_path) == saved.apply_overrides(
        {"fields": {"lexical_entry_field": "Latein", "meaning_field": "Bedeutung"}}
    )

    # A saved value can use the column that is proposed for a missing one; options settle it.
    clash = saved.apply_overrides({"fields": {"lexical_entry_field": "Gone", "meaning_field": "Latein"}})
    clash.save(profile_path)
    before = profile_path.read_bytes()
    stopped = _reconfigure(source, profile_path)
    assert stopped.exit_code == 2
    message = " ".join(stopped.output.split())
    assert "lexical_entry_field and meaning_field would both use the column Latein" in message
    assert "--lexical-entry-field, --meaning-field or --without-meaning-field" in message
    assert profile_path.read_bytes() == before
    settled = _reconfigure(source, profile_path, "--lexical-entry-field", "Latein", "--meaning-field", "Bedeutung")
    assert settled.exit_code == 0, settled.output
    # Options are judged together, not against the saved values that they replace.
    moved = _reconfigure(source, profile_path, "--meaning-field", "Reference", "--source-identity-strategy", "manifest")
    assert moved.exit_code == 0, moved.output
    # An option that takes the saved meaning column must not drop the meaning silently.
    before = profile_path.read_bytes()
    for option, name in (
        ("--lexical-entry-field", "lexical_entry_field"),
        ("--principal-parts-field", "principal_parts_field"),
    ):
        stopped = _reconfigure(source, profile_path, option, "Reference")
        assert stopped.exit_code == 2, stopped.output
        message = " ".join(stopped.output.split())
        assert f"{name} and meaning_field would both use the column Reference" in message
        assert f"{option}, --meaning-field or --without-meaning-field" in message
        assert profile_path.read_bytes() == before
    for settle, meaning in ((("--without-meaning-field",), None), (("--meaning-field", "Bedeutung"), "Bedeutung")):
        profile_path.write_bytes(before)
        settled = _reconfigure(source, profile_path, "--lexical-entry-field", "Reference", *settle)
        assert settled.exit_code == 0, settled.output
        fields = load_profile(profile_path).fields
        assert (fields.lexical_entry_field, fields.meaning_field) == ("Reference", meaning)

    # Duplicate IDs must not switch the identity strategy, which would renumber every note.
    saved.apply_overrides({"fields": {"lexical_entry_field": "Latein", "meaning_field": "Bedeutung"}}).save(
        profile_path
    )
    before = profile_path.read_bytes()
    source.write_text(source.read_text().replace("synthetic-2", "synthetic-1"))
    duplicate = _reconfigure(source, profile_path)
    assert duplicate.exit_code == 2 and "source-ID field must contain unique values" in duplicate.output
    # A meaning field that the learner rejected stays rejected.
    _write_csv(source)
    without = saved.apply_overrides({"fields": {"meaning_field": None}})
    without.save(profile_path)
    assert _reconfigure(source, profile_path).exit_code == 0
    assert load_profile(profile_path) == without != DeckProfile.from_json(before.decode())


def test_reconfigure_replaces_an_identity_or_note_type_that_the_source_does_not_have(tmp_path: Path) -> None:
    source, profile_path = tmp_path / "source.csv", tmp_path / "profile.json"
    _write_csv(source)
    saved = _customised(source)
    for identity in ({"strategy": "note_guid"}, {"strategy": "source_id_field", "field": "Gone"}):
        saved.apply_overrides({"source_identity": identity}).save(profile_path)
        assert _reconfigure(source, profile_path).exit_code == 0
        assert load_profile(profile_path) == saved.apply_overrides({"source_identity": {"field": "Stable ID"}})
    # Without a saved column, the strategy option alone takes the proposed one.
    saved.apply_overrides({"source_identity": {"strategy": "manifest"}}).save(profile_path)
    assert _reconfigure(source, profile_path, "--source-identity-strategy", "source_id_field").exit_code == 0
    assert load_profile(profile_path) == saved.apply_overrides({"source_identity": {"field": "Stable ID"}})
    before = profile_path.read_bytes()
    both = _reconfigure(source, profile_path, "--include-source-tag", "Verb", "--no-include-source-tag")
    assert both.exit_code == 2 and profile_path.read_bytes() == before

    proposed = propose_profile(FIXTURE).profile
    gone = {"source_identity": {"strategy": "manifest"}, "note_type": "Gone", "target_deck": "Own"}
    proposed.apply_overrides(gone).save(profile_path)
    assert _reconfigure(FIXTURE, profile_path).exit_code == 0
    assert load_profile(profile_path) == proposed.apply_overrides({"target_deck": "Own"})


def test_interactive_reconfigure_defaults_to_saved_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    source, profile_path = tmp_path / "source.csv", tmp_path / "profile.json"
    _write_csv(source)
    # The prompt separates tags by commas, but Enter keeps a tag that contains one.
    saved = _customised(source).apply_overrides({"presentation": {"meaning_front": "hide"}, "tags": ("a,b", "c")})
    saved.save(profile_path)
    before = profile_path.read_bytes()
    # Eleven settings, the meaning on front and back, withheld analysis and terms: Enter keeps each of them.
    kept = _reconfigure(source, profile_path, answers="\n" * 15 + "y\n")
    assert kept.exit_code == 0, kept.output
    assert profile_path.read_bytes() == before
    shown = _reconfigure(
        source, profile_path, answers="\n" * 11 + "maybe\nshow\nshow\ndisclosure\nno\nneutral\ngerman\nlatin\ny\n"
    )
    assert shown.exit_code == 0, shown.output
    assert "by hand" in next(line for line in shown.output.splitlines() if "(inline or disclosure" in line)
    answered = {"meaning_front": "show", "meaning_back": "disclosure", "withheld_analysis": "neutral"}
    disclosed = saved.apply_overrides({"presentation": answered, "morphology": {"terminology": {"language": "latin"}}})
    assert load_profile(profile_path) == disclosed
    # Enter also keeps these answers.
    assert _reconfigure(source, profile_path, answers="\n" * 15 + "y\n").exit_code == 0
    assert load_profile(profile_path) == disclosed
    # An option is the default of its question, and the answer decides.
    for answer, language in (("", "user"), ("latin", "latin")):
        asked = _reconfigure(source, profile_path, "--terminology", "user", answers="\n" * 14 + f"{answer}\ny\n")
        assert asked.exit_code == 0, asked.output
        assert load_profile(profile_path).morphology.terminology.language == language
    # Setup asks for the terms in every language, and asks again after an answer that has no labels.
    # Enter keeps the saved value only the first time; after a refused answer it takes the one that works.
    for repeated in ("", "user\n"):
        saved.save(profile_path)
        french = _reconfigure(source, profile_path, answers="\n" * 8 + "fr\n" + "\n" * 6 + f"{repeated}\ny\n")
        assert french.exit_code == 0, french.output
        assert "The language tag fr has no terms for user, only de and en have; answer latin." in french.output
        assert load_profile(profile_path) == saved.apply_overrides(
            {"language_tag": "fr", "morphology": {"terminology": {"language": "latin"}}}
        )
    # A space around the tag does not count, so the saved terms stay available.
    saved.save(profile_path)
    spaced = _reconfigure(source, profile_path, answers="\n" * 8 + "de \n" + "\n" * 6 + "y\n")
    assert spaced.exit_code == 0, spaced.output
    assert load_profile(profile_path) == saved.apply_overrides({"language_tag": "de"})
    # An option that does not fit the saved terms still stops setup before the first question.
    before = profile_path.read_bytes()
    stopped = _reconfigure(source, profile_path, "--language-tag", "fr", answers="\n" * 15 + "y\n")
    assert stopped.exit_code == 2 and "Source note type [" not in stopped.output
    assert profile_path.read_bytes() == before
    # Without questions, setup still refuses the pair.
    saved.apply_overrides({"language_tag": "fr", "morphology": {"terminology": {"language": "latin"}}}).save(
        profile_path
    )
    before = profile_path.read_bytes()
    refused = _reconfigure(source, profile_path, "--terminology", "user")
    assert refused.exit_code == 2 and "Unsupported terminology user language" in refused.output
    assert profile_path.read_bytes() == before
    disclosed.save(profile_path)
    # A column answered for another field is no longer offered as the meaning, and setup says why.
    moved = _reconfigure(source, profile_path, answers="\nGerman gloss\n" + "\n" * 11 + "y\n")
    assert moved.exit_code == 0, moved.output
    fields = load_profile(profile_path).fields
    assert (fields.lexical_entry_field, fields.meaning_field) == ("German gloss", None)
    assert "The meaning field German gloss is now used for another field" in moved.output
    saved.save(profile_path)
    # Without a meaning field there is nothing to hide, so setup does not ask.
    cleared = _reconfigure(source, profile_path, answers="\n" * 3 + "-\n" + "\n" * 9 + "y\n")
    assert cleared.exit_code == 0, cleared.output
    assert load_profile(profile_path).fields.meaning_field is None

    # The same notice follows when the earlier field choice takes the saved meaning column.
    source.write_text('Stable ID,Wort,Forms,German gloss\ne1,dare,"dare,dō,dedī,datum",dare\n')
    propose_profile(source).profile.apply_overrides(
        {"fields": {"lexical_entry_field": "Gone", "meaning_field": "German gloss"}}
    ).save(profile_path)
    chosen = _reconfigure(source, profile_path, answers="German gloss\n" + "\n" * 13 + "y\n")
    assert chosen.exit_code == 0, chosen.output
    assert "The meaning field German gloss is now used for another field" in chosen.output


def test_setup_says_that_options_without_reconfigure_are_not_saved(tmp_path: Path) -> None:
    source, profile_path = tmp_path / "source.csv", tmp_path / "profile.json"
    _write_csv(source)
    arguments = ["--input", str(source), "--profile", str(profile_path), "--non-interactive"]
    assert _command(CliRunner(), [*arguments, "--confirm"]).exit_code == 0
    before = profile_path.read_bytes()
    assert "were not saved" not in _command(CliRunner(), arguments).output
    for option in (("--meaning-front", "hide"), ("--terminology", "user")):
        result = _command(CliRunner(), [*arguments, *option])
        assert result.exit_code == 0 and "were not saved; add --reconfigure" in result.output
        assert profile_path.read_bytes() == before


def test_setup_changes_only_the_terminology_and_refuses_what_generate_would_refuse(tmp_path: Path) -> None:
    source, profile_path = tmp_path / "source.csv", tmp_path / "profile.json"
    _write_csv(source)
    old = _customised(source).to_machine_readable()
    old["morphology"]["terminology"]["language"] = "latin"
    profile_path.write_text(json.dumps(old), encoding="utf-8")
    result = _reconfigure(source, profile_path, "--terminology", "user")
    assert result.exit_code == 0, result.output
    morphology = old["morphology"] | {"terminology": {"version": 1, "language": "user"}}
    assert json.loads(profile_path.read_text()) == old | {"morphology": morphology}

    before = profile_path.read_bytes()
    # The language can also change below a saved setting.
    refused = _reconfigure(source, profile_path, "--language-tag", "fr")
    assert refused.exit_code == 2 and profile_path.read_bytes() == before
    new = tmp_path / "new.json"
    refused = _reconfigure(source, new, "--language-tag", "fr", "--terminology", "user")
    assert refused.exit_code == 2 and not new.exists()
    assert "Unsupported terminology user language; German (de) or English (en) is required" in refused.output

    # The option does not migrate a profile from before the setting; `terminology upgrade` does.
    legacy = {name: value for name, value in old.items() if name != "morphology"} | {"schema_version": 1}
    profile_path.write_text(json.dumps(legacy), encoding="utf-8")
    refused = _reconfigure(source, profile_path, "--terminology", "user")
    assert refused.exit_code == 2 and "run terminology upgrade SOURCE OUTPUT" in refused.output
    assert json.loads(profile_path.read_text()) == legacy


SUFFIX_WARNING = "This file contains JSON. Use a name ending in .json."


@pytest.mark.parametrize(
    ("name", "warns"),
    [
        ("deck.toml", True),
        ("deck.json.bak", True),
        ("deck.json", False),
        ("deck.JSON", False),
        ("deck", False),
        # Python 3.14 calls the final dot a suffix, 3.13 does not.
        ("deck.", False),
    ],
)
def test_only_a_misleading_suffix_gives_a_warning(name: str, warns: bool) -> None:
    assert suffix_warning(Path(name)) == (SUFFIX_WARNING if warns else None)


@pytest.mark.parametrize(("name", "warns"), [("deck.toml", True), ("deck.json", False)])
def test_saving_a_profile_warns_about_a_misleading_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, warns: bool
) -> None:
    source, profile_path = tmp_path / "source.csv", tmp_path / name
    _write_csv(source)
    arguments = ["--input", str(source), "--profile", str(profile_path)]

    cancelled = _command(CliRunner(), [*arguments, "--non-interactive"])
    assert "no profile was saved" in cancelled.output and SUFFIX_WARNING not in cancelled.output
    cancelled = _command(CliRunner(), [*arguments, "--non-interactive", "--json"])
    assert json.loads(cancelled.stdout)["status"] == "cancelled" and "warnings" not in cancelled.stdout
    saved = _command(CliRunner(), [*arguments, "--non-interactive", "--confirm", "--json"])
    assert json.loads(saved.stdout).get("warnings") == ([SUFFIX_WARNING] if warns else None)
    content = profile_path.read_bytes()
    # The file loads under either name, and reading it is no reason to warn.
    reused = _command(CliRunner(), [*arguments, "--non-interactive"])
    assert reused.exit_code == 0 and SUFFIX_WARNING not in reused.output

    # A learner sees the warning in time to refuse the name.
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    asked = _reconfigure(source, profile_path, answers="\n" * 30).output
    assert (f"Warning: {SUFFIX_WARNING}\nSave this confirmed profile?" in asked) is warns
    assert asked.count(SUFFIX_WARNING) == warns and "no profile was saved" in asked
    assert profile_path.read_bytes() == content

    legacy = json.loads(content)
    del legacy["morphology"]["terminology"]
    (tmp_path / "legacy.json").write_text(json.dumps(legacy))
    upgrade = ["terminology", "upgrade", str(tmp_path / "legacy.json")]
    command = cast(click.Command, _typer_get_command(app))
    upgraded = CliRunner().invoke(command, [*upgrade, str(tmp_path / f"new-{name}")])
    assert upgraded.exit_code == 0 and (f"Warning: {SUFFIX_WARNING}" in upgraded.output) is warns
    assert (tmp_path / f"new-{name}").read_bytes() == content

    # Both commands warn before they try to write.
    failed = CliRunner().invoke(command, [*upgrade, str(tmp_path / "missing" / name)])
    assert failed.exit_code == 2 and (f"Warning: {SUFFIX_WARNING}" in failed.output) is warns
    monkeypatch.setattr(DeckProfile, "save", lambda *_: (_ for _ in ()).throw(OSError("full")))
    failed = _reconfigure(source, profile_path)
    assert failed.exit_code == 2 and (f"Warning: {SUFFIX_WARNING}" in failed.output) is warns


@pytest.mark.parametrize(
    "entry",
    [
        "\n\n\nīnsula, īnsulae f.",
        "īnsula,\n\n\nīnsulae f.",
        "īnsula, īnsulae f.\n\n\n",
        "\r\nīnsula,\r\nīnsulae f.\r\n",
    ],
    ids=["start", "inside", "end", "crlf"],
)
def test_line_breaks_in_a_cell_never_stop_setup(tmp_path: Path, entry: str) -> None:
    """Three breaks looked like the separator of four parts, but a profile refuses white space as one."""
    source, saved = tmp_path / "deck.csv", tmp_path / "profile.json"

    def run(cell: str, *options: str) -> dict[str, object]:
        with source.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([["Latein", "Deutsch"], [cell, "Insel"]])
        arguments = ["--input", str(source), "--profile", str(saved), "--non-interactive", "--json", *options]
        result = _command(CliRunner(), arguments)
        assert result.exit_code == 0, result.output
        return cast(dict[str, object], json.loads(result.output))

    chosen = ("--lexical-entry-field", "Deutsch", "--principal-parts-field", "Latein", "--confirm")
    plain, broken = run("īnsula, īnsulae f."), run(entry)
    assert broken["field_choices_required"] == plain["field_choices_required"] != []
    run("īnsula, īnsulae f.", *chosen)
    before = saved.read_bytes()
    run(entry, "--reconfigure", "--confirm")
    assert saved.read_bytes() == before
    saved.unlink()
    run(entry, *chosen)
    assert saved.read_bytes() == before


def test_line_breaks_beside_a_real_separator_do_not_make_the_field_a_question(tmp_path: Path) -> None:
    source = tmp_path / "deck.csv"

    def proposed(*row: str) -> tuple[str, list[tuple[str, ...]]]:
        with source.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([["Beispiel", "Formen", "Zitat"], *[row] * 3])
        proposal = propose_profile(source)
        choices = [c.candidates for c in proposal.field_choices_required if c.role == "principal_parts"]
        return proposal.profile.fields.principal_parts_field, choices

    forms, lines = "amāre, amō, amāvī, amātum", "a\nb\nc\nd"
    assert proposed(lines, forms, "") == ("Formen", [])
    assert proposed(lines, forms, lines) == ("Formen", [])
    # Two readable fields are still a question, and it does not offer the one with lines.
    assert proposed(lines, forms, forms)[1] == [("Formen", "Zitat")]


def test_a_field_that_may_hold_forms_on_lines_is_named_before_saving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, saved = tmp_path / "deck.csv", tmp_path / "profile.json"
    lines = "amāre\namō\namāvī\namātum"

    def run(gloss: str, forms: str, *options: str) -> str:
        with source.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([["Latein", "Deutsch", "Formen"], ["amāre", gloss, forms]])
        saved.unlink(missing_ok=True)
        arguments = ["--input", str(source), "--profile", str(saved), *options]
        result = _command(CliRunner(), arguments)
        assert result.exit_code == 0, result.output
        return result.output

    confirm = ("--non-interactive", "--confirm")
    gloss = "lieben, mögen, gern haben, schätzen"
    for given, forms in (
        ("lieben, mögen, gern haben", lines),
        ("lieben,\nmögen,\ngern haben", lines),
        (gloss, lines.replace("\n", "<br>")),
        (gloss, lines),
    ):
        shown = run(given, forms, *confirm).splitlines()
        assert shown[-1].startswith("Saved") and shown[-2].startswith("Warning: Field 'Formen' has values with several")
        assert load_profile(saved).fields.principal_parts_field == "Deutsch"
        [warning] = json.loads(run(given, forms, *confirm, "--json"))["warnings"]
        assert shown[-2] == f"Warning: {warning}" and "new profile" in warning
    # The way out that the warning names.
    way_out = ("--principal-parts-field", "Formen", "--meaning-field", "Deutsch")
    assert all(" ".join(way_out[i : i + 2]) in warning for i in (0, 2))
    assert "[success]" in run(gloss, lines.replace("\n", ", "), *confirm, *way_out)
    # The learner chose the field, or has notes on lines beside forms that contain the lexical entry.
    assert "Warning" not in run(gloss, lines, *confirm, "--principal-parts-field", "Formen")
    assert "Warning" not in run("amāre, amō, amāvī, amātum", "Satz\nQuelle\nSeite\nBand", *confirm)
    # Anki can leave markup in an emptied field; such a row says nothing about the chosen field.
    with source.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(
            [["Latein", "Formen", "Notiz"], ["amāre", "amāre, amō, amāvī, amātum", lines], *[["et", "<br>", lines]] * 2]
        )
    saved.unlink()
    emptied = _command(CliRunner(), ["--input", str(source), "--profile", str(saved), *confirm]).output
    assert "Saved" in emptied and "Warning" not in emptied
    run(gloss, lines, *confirm)
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    asked = _reconfigure(source, saved, answers="\n" * 30).output
    assert f"Warning: {warning}\nSave this confirmed profile?" in asked
