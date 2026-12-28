"""Versioned, adapter-independent deck profile domain models.

Profiles are stored as indented UTF-8 JSON. JSON keeps the project file both
human-readable and machine-readable without coupling the domain contract to a
prompting flow or a source adapter.
"""

from __future__ import annotations

import errno
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

CURRENT_PROFILE_SCHEMA_VERSION = 2
SUPPORTED_PROFILE_SCHEMA_VERSIONS = (1, CURRENT_PROFILE_SCHEMA_VERSION)

DEFAULT_LANGUAGE_TAG = "de"
DEFAULT_GENERATED_NOTE_TYPE = "Latinitas Principal Parts"
DEFAULT_TARGET_DECK = "Latin::Latinitas"
DEFAULT_TAGS = ("latinitas",)
DEFAULT_PRINCIPAL_PART_ROLES = ("present_1s", "present_infinitive", "perfect_1s", "supine")
DEFAULT_SEPARATORS = (" — ",)
DEFAULT_SELECTED_RECIPES = ("principal_part_completion", "principal_part_recognition")
DEFAULT_NOMINAL_NOTE_TYPE = "Latinitas Nominal Forms"

ProfileSchemaVersion = Literal[1, 2]
SourceIdentityStrategy = Literal["note_guid", "source_id_field", "manifest"]
MeaningFront = Literal["show", "hide"]
MeaningBack = Literal["inline", "disclosure"]
WithheldAnalysis = Literal["placeholders", "neutral", "hide"]
UsageNoteRules = Literal["usage-notes/1"]
RecipeName = Literal["principal_part_completion", "principal_part_recognition"]
NominalRecipe = Literal["nominal_completion", "nominal_recognition"]
DEFAULT_NOMINAL_RECIPES: tuple[NominalRecipe, ...] = ("nominal_completion", "nominal_recognition")

_LANGUAGE_TAG_RE = re.compile(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*$")
_CREDENTIAL_KEY_PARTS = (
    "access_key",
    "api_key",
    "credential",
    "password",
    "private_key",
    "secret",
    "token",
)
_RECIPE_ALIASES = {
    "completion": "principal_part_completion",
    "principal_part_completion": "principal_part_completion",
    "principal_parts_completion": "principal_part_completion",
    "principal_part_recognition": "principal_part_recognition",
    "principal_parts_recognition": "principal_part_recognition",
    "recognition": "principal_part_recognition",
}


def _validated_language_tag(value: str) -> str:
    if not _LANGUAGE_TAG_RE.fullmatch(value):
        raise ValueError("language_tag must be a valid language tag")
    return value


def has_user_terminology(language_tag: str) -> bool:
    """Whether the terminology ``user`` has labels for this language."""

    return language_tag.lower().split("-")[0] in {"de", "en"}


def tag_character_violation(tag: str) -> str | None:
    """Return the first whitespace or control character a tag must not contain."""

    for character in tag:
        if character.isspace() or ord(character) < 32 or 0x7F <= ord(character) <= 0x9F:
            return character
    return None


def _validated_tags(value: tuple[str, ...]) -> tuple[str, ...]:
    raw_tags = tuple(value)
    if any(tag_character_violation(tag) for tag in raw_tags):
        raise ValueError("tags must not contain whitespace or control characters")
    tags = tuple(tag.strip() for tag in raw_tags)
    if any(not tag for tag in tags):
        raise ValueError("tags must not be empty")
    if len(set(tags)) != len(tags):
        raise ValueError("tags must be distinct")
    return tags


@dataclass(frozen=True)
class ProfileIssue:
    """A safe, structured profile validation diagnostic."""

    path: str
    code: str
    message: str


class ProfileValidationError(ValueError):
    """Raised when profile data cannot satisfy the domain contract."""

    def __init__(self, issues: Sequence[ProfileIssue]) -> None:
        self.issues = tuple(issues)
        details = "; ".join(f"{issue.path}: {issue.message}" for issue in self.issues)
        super().__init__(f"Profile validation failed: {details}")

    @classmethod
    def from_pydantic(cls, error: ValidationError) -> ProfileValidationError:
        issues: list[ProfileIssue] = []
        for item in error.errors():
            location = item.get("loc", ())
            path = ".".join(str(part) for part in location) or "profile"
            message = str(item.get("msg", "invalid value"))
            error_type = str(item.get("type", "invalid"))
            if error_type == "missing":
                code = "missing"
            elif "must be different" in message or "must be distinct" in message:
                code = "contradictory"
            elif error_type.startswith(("literal", "string", "too_short", "too_long")):
                code = "incompatible"
            else:
                code = "invalid"
            issues.append(ProfileIssue(path=path, code=code, message=message))
        return cls(issues)


class UnsupportedProfileSchemaError(ProfileValidationError):
    """Raised when a profile uses a schema version this release cannot read."""

    def __init__(self, version: object) -> None:
        self.version = version
        super().__init__(
            (
                ProfileIssue(
                    path="schema_version",
                    code="unsupported_schema_version",
                    message=(
                        f"Unsupported profile schema version {version!r}; "
                        f"supported versions are {SUPPORTED_PROFILE_SCHEMA_VERSIONS}."
                    ),
                ),
            )
        )


class _ProfileModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class SourceIdentityConfig(_ProfileModel):
    """How a source record's immutable identity is obtained by an adapter."""

    strategy: SourceIdentityStrategy = "note_guid"
    field: str | None = Field(default=None, min_length=1)

    @field_validator("strategy", mode="before")
    @classmethod
    def _normalise_strategy(cls, value: object) -> object:
        aliases = {
            "source_guid": "note_guid",
            "csv_source_id": "source_id_field",
            "source_id": "source_id_field",
        }
        if isinstance(value, str):
            return aliases.get(value, value)
        return value

    @model_validator(mode="after")
    def _validate_field_for_strategy(self) -> SourceIdentityConfig:
        if self.strategy == "source_id_field" and self.field is None:
            raise ValueError("source_identity.field is required for the source_id_field strategy")
        if self.strategy != "source_id_field" and self.field is not None:
            raise ValueError("source_identity.field is only valid for the source_id_field strategy")
        return self


class SourceIdentityOverrides(_ProfileModel):
    """Partial source identity values used by explicit configuration overrides."""

    strategy: SourceIdentityStrategy | None = None
    field: str | None = Field(default=None, min_length=1)

    @field_validator("strategy", mode="before")
    @classmethod
    def _normalise_strategy(cls, value: object) -> object:
        return SourceIdentityConfig._normalise_strategy(value)


class ProfileFields(_ProfileModel):
    """Named source fields required by profile-driven generation."""

    lexical_entry_field: str = Field(min_length=1)
    principal_parts_field: str = Field(min_length=1)
    meaning_field: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_distinct_fields(self) -> ProfileFields:
        if self.lexical_entry_field == self.principal_parts_field:
            raise ValueError("lexical_entry_field and principal_parts_field must be different")
        if self.meaning_field in {self.lexical_entry_field, self.principal_parts_field}:
            raise ValueError("meaning_field must be different from the source mapping fields")
        return self


class FieldOverrides(_ProfileModel):
    """Partial source field mapping used by explicit configuration overrides."""

    lexical_entry_field: str | None = Field(default=None, min_length=1)
    principal_parts_field: str | None = Field(default=None, min_length=1)
    meaning_field: str | None = Field(default=None, min_length=1)


class PrincipalPartLayout(_ProfileModel):
    """Ordered semantic roles and separators for a principal-part field."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=False)

    roles: tuple[str, ...] = Field(min_length=2)
    separators: tuple[str, ...] = Field(min_length=1)
    pipe_alternatives: bool = False
    trailing_poet_hint: bool = False
    # Left out at their defaults, so profiles that do not use them keep their bytes and every digest.
    usage_notes: UsageNoteRules | None = Field(default=None, exclude_if=lambda value: value is None)
    compound_pipes: bool = Field(default=False, exclude_if=lambda value: not value)
    deponent_layouts: bool = Field(default=False, exclude_if=lambda value: not value)

    @field_validator("roles")
    @classmethod
    def _validate_roles(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        roles = tuple(role.strip() for role in value)
        if any(not role for role in roles):
            raise ValueError("principal-part roles must not be empty")
        if len(set(roles)) != len(roles):
            raise ValueError("principal-part roles must be distinct")
        return roles

    @field_validator("separators")
    @classmethod
    def _validate_separators(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not separator.strip() for separator in value):
            raise ValueError("principal-part separators must not be empty")
        return value

    @model_validator(mode="after")
    def _validate_separator_count(self) -> PrincipalPartLayout:
        expected = len(self.roles) - 1
        if len(self.separators) not in {1, expected}:
            raise ValueError(
                f"principal-part separators must contain one reusable separator or exactly {expected} separators"
            )
        return self

    @model_validator(mode="after")
    def _validate_parsing_settings(self) -> PrincipalPartLayout:
        if self.compound_pipes and self.pipe_alternatives:
            raise ValueError(
                "pipe_policy_conflict: compound_pipes and pipe_alternatives cannot both be on; "
                "one | cannot mean two things"
            )
        if self.compound_pipes and any("|" in separator for separator in self.separators):
            raise ValueError("pipe_policy_conflict: compound_pipes cannot be on while separators contain |")
        if self.deponent_layouts and not self.fits_deponents:
            raise ValueError(
                "deponent_layout_roles: deponent_layouts needs four roles that start with present_infinitive, "
                "present_1s and perfect_1s in any order"
            )
        return self

    @property
    def fits_deponents(self) -> bool:
        """Whether a three-part entry of this layout can be read as infinitive, present and perfect."""
        return len(self.roles) == 4 and set(self.roles[:3]) == {"present_infinitive", "present_1s", "perfect_1s"}

    def without_new_parsing(self) -> PrincipalPartLayout:
        """This layout as v0.5.0 would read it."""
        return self.model_copy(update={"usage_notes": None, "compound_pipes": False, "deponent_layouts": False})


class PrincipalPartOverrides(_ProfileModel):
    """Partial principal-part layout used by explicit configuration overrides."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=False)

    roles: tuple[str, ...] | None = Field(default=None, min_length=2)
    separators: tuple[str, ...] | None = Field(default=None, min_length=1)
    pipe_alternatives: bool | None = None
    trailing_poet_hint: bool | None = None
    usage_notes: UsageNoteRules | None = None
    compound_pipes: bool | None = None
    deponent_layouts: bool | None = None


def _canonicalise_recipes(value: tuple[str, ...]) -> tuple[str, ...]:
    recipes: list[str] = []
    for recipe in value:
        key = recipe.strip().lower().replace("-", "_").replace(" ", "_")
        canonical = _RECIPE_ALIASES.get(key)
        if canonical is None:
            raise ValueError("unsupported selected recipe")
        if canonical in recipes:
            raise ValueError("selected recipes must be distinct")
        recipes.append(canonical)
    if not recipes:
        raise ValueError("selected_recipes must not be empty")
    return tuple(recipes)


class TerminologySettings(_ProfileModel):
    """Presentation vocabulary; never part of linguistic claim binding."""

    version: Literal[1] = 1
    language: Literal["latin", "user"] = "latin"

    @field_validator("version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("terminology version must be an integer")
        return value


class TerminologyOverrides(_ProfileModel):
    version: Literal[1] | None = None
    language: Literal["latin", "user"] | None = None

    @field_validator("version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        if value is not None and type(value) is not int:
            raise ValueError("terminology version must be an integer")
        return value


class MorphologySettings(_ProfileModel):
    """Versioned presentation only; static remains the unverified-client default."""

    version: Literal[1] = 1
    theme: Literal["muted", "monochrome"] = "muted"
    appearance: Literal["light", "dark", "auto"] = "light"
    comparison: Literal["static", "disclosure"] = "static"
    terminology: TerminologySettings = Field(default_factory=TerminologySettings)

    @field_validator("terminology", mode="before")
    @classmethod
    def _explicit_terminology_version(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and "version" not in value:
            raise ValueError("terminology.version is required; upgrade legacy profiles explicitly")
        return value

    @field_validator("version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("morphology version must be an integer")
        return value


class MorphologyOverrides(_ProfileModel):
    version: Literal[1] | None = None
    theme: Literal["muted", "monochrome"] | None = None
    appearance: Literal["light", "dark", "auto"] | None = None
    comparison: Literal["static", "disclosure"] | None = None
    terminology: TerminologyOverrides | None = None

    @field_validator("version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        if value is not None and type(value) is not int:
            raise ValueError("morphology version must be an integer")
        return value


class PresentationSettings(_ProfileModel):
    """What generated cards show; never part of a linguistic claim or identity."""

    version: Literal[1] = 1
    meaning_front: MeaningFront = Field(default="show", exclude_if=lambda value: value == "show")
    meaning_back: MeaningBack = Field(default="inline", exclude_if=lambda value: value == "inline")
    withheld_analysis: WithheldAnalysis = Field(
        default="placeholders", exclude_if=lambda value: value == "placeholders"
    )

    @field_validator("version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("presentation version must be an integer")
        return value


class PresentationOverrides(_ProfileModel):
    meaning_front: MeaningFront | None = None
    meaning_back: MeaningBack | None = None
    withheld_analysis: WithheldAnalysis | None = None


class NominalClassSource(_ProfileModel):
    """Which tags, or which exact values of one field, name the word class of a source note."""

    kind: Literal["tags", "field"]
    field: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    noun: tuple[str, ...] = ()
    adjective: tuple[str, ...] = ()
    verb: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_evidence(self) -> NominalClassSource:
        if (self.kind == "field") != (self.field is not None):
            raise ValueError("nominal_class_evidence: name the class field exactly when kind is field")
        lists = (self.noun, self.adjective, self.verb)
        if not self.verb or not (self.noun or self.adjective):
            raise ValueError("nominal_class_evidence: name evidence for verbs and for nouns or adjectives")
        for values in lists:
            if self.kind == "tags":
                _validated_tags(values)
            elif not all(values) or len(set(values)) != len(values):
                raise ValueError("nominal_class_evidence: class values must be distinct and not empty")
        if len({value for values in lists for value in values}) != sum(map(len, lists)):
            raise ValueError("nominal_class_overlap: one tag or value cannot name two word classes")
        return self


class NominalSettings(_ProfileModel):
    """Noun and adjective cards from the same source note type as the verbs."""

    version: Literal[1]
    class_source: NominalClassSource
    generated_note_type: str = Field(default=DEFAULT_NOMINAL_NOTE_TYPE, min_length=1)
    recipes: tuple[NominalRecipe, ...] = Field(default=DEFAULT_NOMINAL_RECIPES, min_length=1)

    @field_validator("version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("nominal version must be an integer")
        return value

    @field_validator("recipes")
    @classmethod
    def _distinct_recipes(cls, value: tuple[NominalRecipe, ...]) -> tuple[NominalRecipe, ...]:
        if len(set(value)) != len(value):
            raise ValueError("nominal recipes must be distinct")
        return value


class NominalClassOverrides(_ProfileModel):
    # Set explicitly to ``None``, this reads the class from tags again.
    field: str | None = Field(default=None, min_length=1)
    noun: tuple[str, ...] | None = None
    adjective: tuple[str, ...] | None = None
    verb: tuple[str, ...] | None = None


class NominalOverrides(_ProfileModel):
    """Changes to the nominal settings; the first ones for a profile turn nominal cards on."""

    class_source: NominalClassOverrides | None = None
    generated_note_type: str | None = Field(default=None, min_length=1)
    recipes: tuple[NominalRecipe, ...] | None = Field(default=None, min_length=1)

    def apply(self, current: NominalSettings | None) -> dict[str, Any]:
        values: dict[str, Any] = {"version": 1} if current is None else current.model_dump(mode="python")
        changes = self.model_dump(exclude_none=True, mode="python")
        source = {**values.get("class_source", {}), **changes.pop("class_source", {})}
        if self.class_source is not None and "field" in self.class_source.model_fields_set:
            source["field"] = self.class_source.field
        source["kind"] = "field" if source.get("field") is not None else "tags"
        return {**values, **changes, "class_source": source}


class ProfileOverrides(_ProfileModel):
    """Explicit, optional values that replace profile values for one run."""

    source_identity: SourceIdentityOverrides | None = None
    note_type: str | None = Field(default=None, min_length=1)
    include_source_tag: str | None = Field(default=None, min_length=1, pattern=r"^\S+$")
    fields: FieldOverrides | None = None
    principal_parts: PrincipalPartOverrides | None = None
    language_tag: str | None = Field(default=None, min_length=1)
    generated_note_type: str | None = Field(default=None, min_length=1)
    target_deck: str | None = Field(default=None, min_length=1)
    tags: tuple[str, ...] | None = Field(default=None, min_length=1)
    selected_recipes: tuple[str, ...] | None = Field(default=None, min_length=1)
    morphology: MorphologyOverrides | None = None
    presentation: PresentationOverrides | None = None
    # Set explicitly to ``None``, this turns nominal cards off.
    nominal: NominalOverrides | None = None

    @field_validator("language_tag")
    @classmethod
    def _validate_language_tag(cls, value: str | None) -> str | None:
        return None if value is None else _validated_language_tag(value)

    @field_validator("tags", mode="before")
    @classmethod
    def _validate_tags(cls, value: object) -> object:
        if value is None or not isinstance(value, (tuple, list)) or not all(isinstance(tag, str) for tag in value):
            return value
        return _validated_tags(cast(tuple[str, ...], tuple(value)))

    @field_validator("selected_recipes")
    @classmethod
    def _validate_selected_recipes(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        return None if value is None else _canonicalise_recipes(value)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ProfileOverrides:
        _reject_credential_keys(data)
        try:
            return cls.model_validate(dict(data))
        except ValidationError as error:
            raise ProfileValidationError.from_pydantic(error) from error


class DeckProfile(_ProfileModel):
    """The versioned, adapter-independent contract for one source deck."""

    schema_version: ProfileSchemaVersion
    source_identity: SourceIdentityConfig
    note_type: str = Field(min_length=1)
    include_source_tag: str | None = Field(
        default=None, min_length=1, pattern=r"^\S+$", exclude_if=lambda value: value is None
    )
    fields: ProfileFields
    principal_parts: PrincipalPartLayout
    language_tag: str = DEFAULT_LANGUAGE_TAG
    generated_note_type: str = Field(default=DEFAULT_GENERATED_NOTE_TYPE, min_length=1)
    target_deck: str = Field(default=DEFAULT_TARGET_DECK, min_length=1)
    tags: tuple[str, ...] = Field(default=DEFAULT_TAGS, min_length=1)
    selected_recipes: tuple[str, ...] = Field(default=DEFAULT_SELECTED_RECIPES, min_length=1)
    morphology: MorphologySettings = Field(default_factory=MorphologySettings)
    # Left out at its default, so profiles that do not use it keep their bytes and every digest.
    presentation: PresentationSettings = Field(
        default_factory=PresentationSettings, exclude_if=lambda value: value == PresentationSettings()
    )
    nominal: NominalSettings | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("presentation", mode="before")
    @classmethod
    def _explicit_presentation_version(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and "version" not in value:
            raise ValueError("presentation.version is required; add version: 1")
        return value

    @field_validator("morphology", mode="before")
    @classmethod
    def _explicit_morphology_version(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and "version" not in value:
            raise ValueError("morphology.version is required; add version: 1 for supported presentation settings")
        return value

    @model_validator(mode="before")
    @classmethod
    def _upgrade_legacy(cls, value: Any) -> Any:
        if isinstance(value, dict) and type(value.get("schema_version")) is int and value["schema_version"] == 1:
            if "morphology" in value:
                raise ValueError("legacy schema 1 cannot contain morphology settings; use schema 2")
            return {**value, "schema_version": 2}
        return value

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("schema_version must be an integer")
        if value not in SUPPORTED_PROFILE_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported profile schema version {value}")
        return value

    @field_validator("language_tag")
    @classmethod
    def _validate_language_tag(cls, value: str) -> str:
        return _validated_language_tag(value)

    @field_validator("tags", mode="before")
    @classmethod
    def _validate_tags(cls, value: object) -> object:
        if not isinstance(value, (tuple, list)) or not all(isinstance(tag, str) for tag in value):
            return value
        return _validated_tags(cast(tuple[str, ...], tuple(value)))

    @field_validator("selected_recipes")
    @classmethod
    def _validate_selected_recipes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _canonicalise_recipes(value)

    @model_validator(mode="after")
    def _validate_source_identity_field(self) -> DeckProfile:
        if "morphology" not in self.model_fields_set or "terminology" not in self.morphology.model_fields_set:
            raise ValueError(
                "Legacy profile requires explicit terminology upgrade; run terminology upgrade SOURCE OUTPUT"
            )
        if self.morphology.terminology.language == "user" and not has_user_terminology(self.language_tag):
            raise ValueError("Unsupported terminology user language; German (de) or English (en) is required")
        if self.source_identity.strategy == "source_id_field":
            mapped_fields = {
                self.fields.lexical_entry_field,
                self.fields.principal_parts_field,
                self.fields.meaning_field,
            }
            if self.source_identity.field in mapped_fields:
                raise ValueError("source identity field must be distinct from mapped content fields")
        return self

    @model_validator(mode="after")
    def _validate_nominal(self) -> DeckProfile:
        if self.nominal is None:
            return self
        source = self.nominal.class_source
        if self.include_source_tag is not None and source.kind == "tags" and self.include_source_tag not in source.verb:
            raise ValueError("nominal_verb_filter: include_source_tag must be one of the tags that name verbs")
        if self.nominal.generated_note_type == self.generated_note_type:
            raise ValueError("nominal_note_type: nominal notes need a generated note type of their own")
        return self

    @classmethod
    def default(
        cls,
        *,
        note_type: str,
        lexical_entry_field: str,
        principal_parts_field: str,
        meaning_field: str | None = None,
        source_identity: SourceIdentityConfig | None = None,
        principal_part_roles: Sequence[str] = DEFAULT_PRINCIPAL_PART_ROLES,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
        language_tag: str = DEFAULT_LANGUAGE_TAG,
        generated_note_type: str = DEFAULT_GENERATED_NOTE_TYPE,
        target_deck: str = DEFAULT_TARGET_DECK,
        tags: Sequence[str] = DEFAULT_TAGS,
        selected_recipes: Sequence[str] = DEFAULT_SELECTED_RECIPES,
    ) -> DeckProfile:
        """Build a valid profile with only source-specific mappings required."""

        return cls.from_mapping(
            {
                "schema_version": CURRENT_PROFILE_SCHEMA_VERSION,
                "source_identity": source_identity or SourceIdentityConfig(),
                "note_type": note_type,
                "fields": {
                    "lexical_entry_field": lexical_entry_field,
                    "principal_parts_field": principal_parts_field,
                    "meaning_field": meaning_field,
                },
                "principal_parts": {
                    "roles": tuple(principal_part_roles),
                    "separators": tuple(separators),
                },
                "language_tag": language_tag,
                "generated_note_type": generated_note_type,
                "target_deck": target_deck,
                "tags": tuple(tags),
                "selected_recipes": tuple(selected_recipes),
                "morphology": MorphologySettings().model_dump(),
            }
        )

    @classmethod
    def upgrade_terminology(cls, data: Mapping[str, Any]) -> DeckProfile:
        """Explicitly migrate legacy schema-1/2 presentation to versioned Latin defaults."""
        values = dict(data)
        if type(values.get("schema_version")) is int and values["schema_version"] == 1 and "morphology" not in values:
            values["schema_version"] = CURRENT_PROFILE_SCHEMA_VERSION
        morphology = values.get("morphology", MorphologySettings().model_dump())
        if isinstance(morphology, Mapping):
            values["morphology"] = {
                "terminology": TerminologySettings().model_dump(),
                **morphology,
            }
        return cls.from_mapping(values)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> DeckProfile:
        """Load and validate one profile mapping without exposing secret values."""

        _reject_credential_keys(data)
        if "schema_version" not in data:
            raise ProfileValidationError((ProfileIssue("schema_version", "missing", "schema_version is required"),))
        version = data["schema_version"]
        if type(version) is int and version not in SUPPORTED_PROFILE_SCHEMA_VERSIONS:
            raise UnsupportedProfileSchemaError(version)
        try:
            return cls.model_validate(dict(data))
        except ValidationError as error:
            raise ProfileValidationError.from_pydantic(error) from error

    @classmethod
    def from_json(cls, value: str) -> DeckProfile:
        try:
            decoded: object = json.loads(value)
        except json.JSONDecodeError as error:
            raise ProfileValidationError(
                (ProfileIssue("profile", "invalid_json", "profile is not valid JSON"),)
            ) from error
        if not isinstance(decoded, Mapping):
            raise ProfileValidationError(
                (ProfileIssue("profile", "incompatible", "profile JSON must contain an object"),)
            )
        return cls.from_mapping(cast(Mapping[str, Any], decoded))

    from_human_readable = from_json

    def to_machine_readable(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    to_dict = to_machine_readable

    def to_human_readable(self) -> str:
        return json.dumps(self.to_machine_readable(), ensure_ascii=False, indent=2) + "\n"

    to_json = to_human_readable

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        if destination.is_symlink():
            # Replacing the link itself would leave the real profile, and the streams next to it, behind.
            destination = destination.resolve()
            if destination.is_symlink():
                raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
        temporary_path: str | None = None
        open_file_descriptor = -1
        try:
            open_file_descriptor, temporary_path = tempfile.mkstemp(
                prefix=f".{destination.name}.",
                dir=destination.parent,
            )
            with os.fdopen(open_file_descriptor, "w", encoding="utf-8") as profile_file:
                open_file_descriptor = -1
                profile_file.write(self.to_human_readable())
                profile_file.flush()
                os.fsync(profile_file.fileno())
            os.replace(temporary_path, destination)
            temporary_path = None
        finally:
            if open_file_descriptor >= 0:
                os.close(open_file_descriptor)
            if temporary_path is not None:
                with suppress(FileNotFoundError):
                    os.unlink(temporary_path)

    def apply_overrides(self, overrides: ProfileOverrides | Mapping[str, Any]) -> DeckProfile:
        """Return the deterministic effective profile for one explicit override set."""

        parsed = overrides if isinstance(overrides, ProfileOverrides) else ProfileOverrides.from_mapping(overrides)
        values = self.model_dump(mode="python")
        values["presentation"] = {"version": self.presentation.version, **values.get("presentation", {})}
        changes = parsed.model_dump(exclude_none=True, exclude={"nominal"}, mode="python")
        if "nominal" in parsed.model_fields_set:
            values["nominal"] = None if parsed.nominal is None else parsed.nominal.apply(self.nominal)
        for nested in ("source_identity", "fields", "principal_parts", "morphology", "presentation"):
            nested_changes = changes.pop(nested, None)
            if nested_changes is not None:
                nested_value = getattr(parsed, nested)
                if (
                    nested == "fields"
                    and nested_value is not None
                    and "meaning_field" in nested_value.model_fields_set
                    and nested_value.meaning_field is None
                ):
                    nested_changes["meaning_field"] = None
                if (
                    nested == "principal_parts"
                    and nested_value is not None
                    and "usage_notes" in nested_value.model_fields_set
                    and nested_value.usage_notes is None
                ):
                    nested_changes["usage_notes"] = None
                if nested == "source_identity":
                    source_identity = parsed.source_identity
                    if source_identity is not None:
                        strategy_changed = (
                            source_identity.strategy is not None and "strategy" in source_identity.model_fields_set
                        )
                        if strategy_changed and source_identity.strategy != "source_id_field":
                            nested_changes["field"] = None
                if nested == "morphology" and "terminology" in nested_changes:
                    values[nested]["terminology"].update(nested_changes.pop("terminology"))
                values[nested].update(nested_changes)
        values.update(changes)
        if "include_source_tag" in parsed.model_fields_set and parsed.include_source_tag is None:
            values["include_source_tag"] = None
        return DeckProfile.from_mapping(cast(Mapping[str, Any], values))


def _reject_credential_keys(data: Mapping[str, Any]) -> None:
    path = _find_credential_key(data)
    if path is not None:
        raise ProfileValidationError(
            (
                ProfileIssue(
                    path=path,
                    code="credentials_forbidden",
                    message="credential fields are not permitted in profiles",
                ),
            )
        )


def _find_credential_key(value: object, path: str = "") -> str | None:
    if not isinstance(value, Mapping):
        return None
    for raw_key, nested in value.items():
        key = str(raw_key)
        normalised = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
        child_path = f"{path}.{key}" if path else key
        if any(part in normalised.split("_") for part in _CREDENTIAL_KEY_PARTS):
            return child_path
        found = _find_credential_key(nested, child_path)
        if found is not None:
            return found
    return None


def resolve_profile(
    profile: DeckProfile | Mapping[str, Any],
    overrides: ProfileOverrides | Mapping[str, Any] | None = None,
) -> DeckProfile:
    """Load a profile and apply explicit overrides without mutating the source profile."""

    loaded = profile if isinstance(profile, DeckProfile) else DeckProfile.from_mapping(profile)
    return loaded if overrides is None else loaded.apply_overrides(overrides)


def suffix_warning(path: Path) -> str | None:
    """Warn about a name that suggests another format; a name without a suffix suggests none."""

    # A final dot is a suffix only since Python 3.14.
    if path.suffix.lower() in {"", ".", ".json"}:
        return None
    return "This file contains JSON. Use a name ending in .json."


def load_profile(path: str | Path) -> DeckProfile:
    return DeckProfile.from_json(Path(path).read_text(encoding="utf-8"))


def load_effective_profile(
    path: str | Path,
    overrides: ProfileOverrides | Mapping[str, Any] | None = None,
) -> DeckProfile:
    return resolve_profile(load_profile(path), overrides)


def validate_profile(data: Mapping[str, Any]) -> tuple[ProfileIssue, ...]:
    """Return structured diagnostics instead of raising for validation-only callers."""

    try:
        DeckProfile.from_mapping(data)
    except ProfileValidationError as error:
        return error.issues
    return ()
