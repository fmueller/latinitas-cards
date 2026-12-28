import json
import os
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from latinitas_cards.profile import (
    DEFAULT_GENERATED_NOTE_TYPE,
    DEFAULT_LANGUAGE_TAG,
    DEFAULT_SELECTED_RECIPES,
    DEFAULT_TAGS,
    DEFAULT_TARGET_DECK,
    DeckProfile,
    FieldOverrides,
    PrincipalPartOverrides,
    ProfileOverrides,
    ProfileValidationError,
    SourceIdentityConfig,
    UnsupportedProfileSchemaError,
    resolve_profile,
    validate_profile,
)


def _profile() -> DeckProfile:
    return DeckProfile.default(
        note_type="Latin vocabulary",
        lexical_entry_field="Lemma",
        principal_parts_field="Principal parts",
        meaning_field="German",
        source_identity=SourceIdentityConfig(strategy="source_id_field", field="Source ID"),
        principal_part_roles=("present_1s", "present_infinitive", "perfect_1s", "supine"),
        separators=(" — ", "; ", " / "),
    )


def test_profile_round_trips_through_human_and_machine_readable_json() -> None:
    profile = _profile()

    machine = profile.to_machine_readable()
    human = profile.to_human_readable()

    assert machine["schema_version"] == 2
    assert machine["fields"]["lexical_entry_field"] == "Lemma"
    assert '"schema_version": 2' in human
    assert DeckProfile.from_human_readable(human) == profile


def test_explicit_legacy_terminology_upgrade_cli(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from latinitas_cards.cli import app

    legacy = _profile().to_machine_readable()
    legacy["morphology"].pop("terminology")
    source = tmp_path / "legacy.json"
    target = tmp_path / "upgraded.json"
    source.write_text(json.dumps(legacy))
    with pytest.raises(ProfileValidationError, match="explicit terminology upgrade"):
        DeckProfile.from_mapping(legacy)
    result = CliRunner().invoke(app, ["terminology", "upgrade", str(source), str(target)])
    assert result.exit_code == 0, result.output
    upgraded = json.loads(target.read_text())
    assert upgraded["morphology"]["terminology"] == {"version": 1, "language": "latin"}
    assert DeckProfile.from_mapping(upgraded).morphology.terminology.language == "latin"
    assert json.loads(source.read_text()) == legacy
    assert CliRunner().invoke(app, ["terminology", "upgrade", str(source), str(target)]).exit_code == 2


@pytest.mark.parametrize("setting", [{"version": 2}, {"version": True}, {"version": 1, "language": "english"}, {}])
def test_terminology_unknown_or_unversioned_settings_fail(setting: dict[str, object]) -> None:
    data = _profile().to_machine_readable()
    data["morphology"]["terminology"] = setting
    with pytest.raises(ProfileValidationError):
        DeckProfile.from_mapping(data)


@pytest.mark.parametrize("tag", ["fr", "la", "deu", "eng-US"])
def test_terminology_user_language_fails_closed_naming_supported_tags(tag: str) -> None:
    with pytest.raises(ProfileValidationError, match=r"Unsupported terminology user language.*\(de\).*\(en\)"):
        _profile().apply_overrides({"language_tag": tag, "morphology": {"terminology": {"language": "user"}}})


@pytest.mark.parametrize("tag", ["de", "de-CH", "en", "EN-gb"])
def test_terminology_user_language_accepts_german_and_english(tag: str) -> None:
    profile = _profile().apply_overrides({"language_tag": tag, "morphology": {"terminology": {"language": "user"}}})
    assert (profile.language_tag, profile.morphology.terminology.language) == (tag, "user")


def test_other_language_tags_keep_validating_with_latin_terminology() -> None:
    profile = _profile().apply_overrides({"language_tag": "fr", "morphology": {"terminology": {"language": "latin"}}})
    assert DeckProfile.from_mapping(profile.to_machine_readable()).language_tag == "fr"


def test_profile_defaults_are_explicit_and_language_tags_are_not_implicit() -> None:
    profile = DeckProfile.default(
        note_type="Vocabulary",
        lexical_entry_field="Entry",
        principal_parts_field="Forms",
    )

    assert profile.language_tag == DEFAULT_LANGUAGE_TAG == "de"
    assert profile.generated_note_type == DEFAULT_GENERATED_NOTE_TYPE
    assert profile.target_deck == DEFAULT_TARGET_DECK
    assert profile.tags == DEFAULT_TAGS
    assert profile.selected_recipes == DEFAULT_SELECTED_RECIPES

    english_profile = DeckProfile.default(
        note_type="Vocabulary",
        lexical_entry_field="Entry",
        principal_parts_field="Forms",
        language_tag="en-US",
    )
    assert english_profile.language_tag == "en-US"


def test_profile_save_uses_atomic_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile = _profile()
    destination = tmp_path / "profile.json"
    replacements: list[tuple[str, str]] = []
    original_replace = os.replace

    def record_replace(source: Any, target: Any) -> None:
        replacements.append((str(source), str(target)))
        original_replace(source, target)

    monkeypatch.setattr("latinitas_cards.profile.os.replace", record_replace)

    profile.save(destination)

    assert replacements
    assert str(replacements[-1][1]) == str(destination)
    assert DeckProfile.from_json(destination.read_text(encoding="utf-8")) == profile


def test_profile_save_through_a_link_writes_the_profile_and_keeps_the_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _profile()
    (tmp_path / "decks").mkdir()
    (tmp_path / "links").mkdir()
    real = tmp_path / "decks" / "profile.json"
    (tmp_path / "links" / "relative.json").symlink_to("../decks/profile.json")
    (tmp_path / "chain.json").symlink_to("links/relative.json")
    # A relative target counts from the real folder of the link, not from the folder that was named.
    (tmp_path / "decks" / "nested").mkdir()
    (tmp_path / "decks" / "nested" / "up.json").symlink_to("../profile.json")
    (tmp_path / "folder").symlink_to("decks/nested")
    links = [tmp_path / name for name in ("links/relative.json", "chain.json", "folder/up.json")]
    for link in links:
        # The first save finds no file behind the link, the second one replaces it.
        real.unlink(missing_ok=True)
        for deck in ("First", "Second"):
            changed = profile.apply_overrides({"target_deck": deck})
            changed.save(link)
            assert link.is_symlink() and not real.is_symlink()
            assert DeckProfile.from_json(real.read_text(encoding="utf-8")) == changed

    looped = tmp_path / "loop.json"
    looped.symlink_to("loop.json")
    with pytest.raises(OSError):
        profile.save(looped)
    assert looped.is_symlink()

    before, names = real.read_bytes(), sorted(tmp_path.rglob("*"))

    def fail(source: Any, target: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("latinitas_cards.profile.os.replace", fail)
    for link in links:
        with pytest.raises(OSError, match="disk full"):
            profile.save(link)
    assert real.read_bytes() == before and sorted(tmp_path.rglob("*")) == names
    assert all(link.is_symlink() for link in links)


def test_effective_profile_applies_explicit_overrides_deterministically() -> None:
    profile = _profile()
    overrides = ProfileOverrides(
        fields=FieldOverrides(principal_parts_field="Forms v2"),
        principal_parts=PrincipalPartOverrides(separators=(" / ",)),
        language_tag="de-AT",
        target_deck="Latin::Review",
        selected_recipes=("principal_part_recognition",),
    )

    effective_once = resolve_profile(profile, overrides)
    effective_twice = resolve_profile(profile, overrides)

    assert effective_once == effective_twice
    assert effective_once.fields.principal_parts_field == "Forms v2"
    assert effective_once.principal_parts.separators == (" / ",)
    assert effective_once.language_tag == "de-AT"
    assert effective_once.target_deck == "Latin::Review"
    assert effective_once.selected_recipes == ("principal_part_recognition",)
    assert profile.fields.principal_parts_field == "Principal parts"


def test_effective_profile_can_switch_from_field_identity_to_note_guid() -> None:
    profile = _profile()

    effective = resolve_profile(profile, {"source_identity": {"strategy": "note_guid"}})

    assert effective.source_identity == SourceIdentityConfig(strategy="note_guid")


def test_null_source_identity_strategy_override_is_a_no_op() -> None:
    profile = _profile()

    effective = resolve_profile(profile, {"source_identity": {"strategy": None}})

    assert effective == profile


def test_validation_reports_missing_values() -> None:
    with pytest.raises(ProfileValidationError) as raised:
        DeckProfile.from_mapping({"schema_version": 1})

    paths = {issue.path for issue in raised.value.issues}
    assert {"source_identity", "note_type", "fields", "principal_parts"} <= paths


def test_validation_reports_incompatible_and_contradictory_values() -> None:
    payload = _profile().to_machine_readable()
    payload["fields"]["principal_parts_field"] = "Lemma"
    payload["principal_parts"]["separators"] = [" | ", " ; "]

    with pytest.raises(ProfileValidationError) as raised:
        DeckProfile.from_mapping(payload)

    message = str(raised.value)
    assert "must be different" in message
    assert "separator" in message


def test_unsupported_schema_versions_fail_clearly() -> None:
    payload = _profile().to_machine_readable()
    payload["schema_version"] = 99

    with pytest.raises(UnsupportedProfileSchemaError, match="Unsupported profile schema version 99"):
        DeckProfile.from_mapping(payload)


def test_profiles_reject_credentials_without_echoing_secret_values() -> None:
    payload = _profile().to_machine_readable()
    payload["credentials"] = {"token": "do-not-leak"}

    with pytest.raises(ProfileValidationError) as raised:
        DeckProfile.from_mapping(payload)

    assert "credential" in str(raised.value).lower()
    assert "do-not-leak" not in str(raised.value)


def test_invalid_recipe_values_are_not_echoed_in_profile_errors() -> None:
    secret = "SENTINEL_SECRET_VALUE"
    profile_payload = _profile().to_machine_readable()
    profile_payload["selected_recipes"] = [secret]

    with pytest.raises(ProfileValidationError) as profile_error:
        DeckProfile.from_mapping(profile_payload)
    with pytest.raises(ProfileValidationError) as override_error:
        ProfileOverrides.from_mapping({"selected_recipes": [secret]})

    assert secret not in str(profile_error.value)
    assert secret not in str(override_error.value)


def test_validate_profile_returns_issues_without_deck_specific_assumptions() -> None:
    issues = validate_profile({"schema_version": 1, "note_type": "Any note type"})

    assert issues
    assert any(issue.path == "source_identity" for issue in issues)


CONTRACT_PROFILES = json.loads(
    (Path(__file__).parents[2] / "docs/examples/v0.5.1-contracts/profile-settings.json").read_text()
)


def test_presentation_is_saved_only_when_it_differs_from_the_default(tmp_path: Path) -> None:
    base = CONTRACT_PROFILES["base"]
    unchanged = DeckProfile.from_mapping(base)
    path = tmp_path / "profile.json"
    # Setting a default explicitly gives the same bytes as never setting it, also after turning it off again.
    hidden = unchanged.apply_overrides({"presentation": {"meaning_front": "hide"}})
    for same in (
        unchanged,
        DeckProfile.from_mapping({**base, "presentation": {"version": 1, "meaning_front": "show"}}),
        hidden.apply_overrides({"presentation": {"meaning_front": "show"}}),
    ):
        same.save(path)
        assert path.read_text() == json.dumps(base, ensure_ascii=False, indent=2) + "\n"
    hidden.save(path)
    assert json.loads(path.read_text()) == {**base, "presentation": {"version": 1, "meaning_front": "hide"}}
    assert DeckProfile.from_json(path.read_text()) == hidden
    assert hidden.apply_overrides({"target_deck": "Latin::New"}).presentation.meaning_front == "hide"


def test_presentation_settings_are_saved_and_overridden_independently(tmp_path: Path) -> None:
    base = CONTRACT_PROFILES["base"]
    path = tmp_path / "profile.json"
    defaults = {"meaning_front": "show", "meaning_back": "inline", "withheld_analysis": "placeholders"}
    values = (("show", "hide"), ("inline", "disclosure"), ("placeholders", "neutral", "hide"))
    for combination in product(*values):
        settings = dict(zip(defaults, combination, strict=True))
        saved = DeckProfile.from_mapping({**base, "presentation": {"version": 1, **settings}})
        saved.save(path)
        stored = {name: value for name, value in settings.items() if defaults[name] != value}
        expected = {**base, "presentation": {"version": 1, **stored}} if stored else base
        assert path.read_text() == json.dumps(expected, ensure_ascii=False, indent=2) + "\n"
        assert DeckProfile.from_json(path.read_text()) == saved
        for name, value in (("meaning_front", "hide"), *defaults.items()):
            changed = saved.apply_overrides({"presentation": {name: value}}).presentation
            assert {key: getattr(changed, key) for key in settings} == {**settings, name: value}


def test_presentation_refuses_invalid_values() -> None:
    base = CONTRACT_PROFILES["base"]
    valid = {"version": 1, "meaning_front": "hide"}
    invalid = [
        {**valid, case["path"][1]: case["value"]}
        for case in CONTRACT_PROFILES["invalid"]
        if case["path"][0] == "presentation"
    ]
    assert len(invalid) == 3
    for presentation in (
        *invalid,
        {**valid, "version": True},
        {"meaning_front": "hide"},
        {**valid, "meaning_back": "hidden"},
        {**valid, "withheld_analysis": "hidden"},
        None,
    ):
        with pytest.raises(ProfileValidationError, match="presentation"):
            DeckProfile.from_mapping({**base, "presentation": presentation})


def test_nominal_settings_are_saved_only_when_present_and_can_be_changed_and_removed(tmp_path: Path) -> None:
    base, settings = CONTRACT_PROFILES["base"], CONTRACT_PROFILES["all_new_settings"]["nominal"]
    path = tmp_path / "profile.json"
    nominal = DeckProfile.from_mapping({**base, "nominal": settings})
    nominal.save(path)
    assert json.loads(path.read_text()) == {**base, "nominal": settings}
    assert DeckProfile.from_json(path.read_text()) == nominal
    for same in (
        DeckProfile.from_mapping({**base, "nominal": None}),
        nominal.apply_overrides({"nominal": None}),
    ):
        same.save(path)
        assert path.read_text() == json.dumps(base, ensure_ascii=False, indent=2) + "\n"

    assert nominal.apply_overrides({"target_deck": "Latin::New"}).nominal == nominal.nominal
    by_field = nominal.apply_overrides({"nominal": {"class_source": {"field": "Wortart"}}})
    assert by_field.to_machine_readable()["nominal"] == {
        **settings,
        "class_source": {**settings["class_source"], "kind": "field", "field": "Wortart"},
    }
    assert by_field.apply_overrides({"nominal": {"class_source": {"field": None}}}) == nominal


@pytest.mark.parametrize(
    "case",
    [case for case in CONTRACT_PROFILES["invalid"] if case["breaks"].startswith("nominal")],
    ids=lambda case: case["name"],
)
def test_nominal_settings_refuse_invalid_evidence(case: dict[str, Any]) -> None:
    values = json.loads(json.dumps(CONTRACT_PROFILES["all_new_settings"]))
    DeckProfile.from_mapping(values)
    target = values
    for key in case["path"][:-1]:
        target = target[key]
    target[case["path"][-1]] = case["value"]
    with pytest.raises(ProfileValidationError, match=case["breaks"]):
        DeckProfile.from_mapping(values)


def test_parsing_settings_are_saved_only_when_they_are_on(tmp_path: Path) -> None:
    base, off = CONTRACT_PROFILES["base"], CONTRACT_PROFILES["explicit_defaults"]["principal_parts"]
    on = CONTRACT_PROFILES["all_new_settings"]["principal_parts"]
    path = tmp_path / "profile.json"
    enabled = DeckProfile.from_mapping({**base, "principal_parts": on})
    enabled.save(path)
    assert json.loads(path.read_text()) == {**base, "principal_parts": on}
    assert DeckProfile.from_json(path.read_text()) == enabled
    for same in (
        DeckProfile.from_mapping({**base, "principal_parts": {**base["principal_parts"], **off}}),
        enabled.apply_overrides({"principal_parts": off}),
    ):
        same.save(path)
        assert path.read_text() == json.dumps(base, ensure_ascii=False, indent=2) + "\n"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        *(
            ({case["path"][1]: case["value"]}, "usage_notes" if "version" in case["breaks"] else case["breaks"])
            for case in CONTRACT_PROFILES["invalid"]
            if case["path"][0] == "principal_parts"
        ),
        ({"separators": ["|"]}, "pipe_policy_conflict"),
        ({"roles": ["present_infinitive", "present_1s", "supine", "perfect_1s"]}, "deponent_layout_roles"),
    ],
)
def test_parsing_settings_refuse_invalid_combinations(changes: dict[str, Any], message: str) -> None:
    complete = CONTRACT_PROFILES["all_new_settings"]["principal_parts"]
    with pytest.raises(ProfileValidationError, match=message):
        DeckProfile.from_mapping({**CONTRACT_PROFILES["base"], "principal_parts": {**complete, **changes}})
