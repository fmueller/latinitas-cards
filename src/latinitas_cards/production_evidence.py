"""Finite production evidence, isolated from the general attested-paradigm registry."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .acceptance_policy import ScopeCell
from .acceptance_records import Assertion, Binding, Hash, Record, Text, Versions, decode_json, digest
from .claim_review import Evidence
from .html_text import source_html_to_text
from .latin_library import ProcessingUnavailable, bennett_sections
from .phrase_inputs import Features

if TYPE_CHECKING:
    from .pipeline_consumers import FormObjective, PhraseObjective

REVISION: Literal["bounded-production-reference/1"] = "bounded-production-reference/1"
BASELINE: Literal["bennett/1"] = "bennett/1"
REFERENCES = Path(__file__).parent / "references"
MANIFEST = "production-source-manifest.json"
MANIFEST_SHA256 = "a0c6c76e2bfd212b38797799f0ee653841df42bf68989b105cc7ba78f3c5ff1e"
NOTICE_SHA256 = "a886755bae0908befd2a339226cadcc118c1dcc3ff90b830845c5f8d86477676"
SOURCE = "Wiktionary contributors"


class EvidenceView(Record):
    revision: Literal["bounded-production-reference/1", "bennett/1"]
    recipe: Text
    presentation: Literal["answer-only", "supported-details"] | None
    material: Text
    binding_sha256: Hash


def presentation_config(
    language: str, registry: str, analyzer: str | None, presentation: str | None, checker: str
) -> dict[str, object]:
    """The historical checker /1 preimage is immutable, including for modern presentations."""
    from .grammar_layout import LAYOUT_SHA256

    result: dict[str, object] = {
        "language": language,
        "layout": {"id": "grammar-v1", "version": 1, "template_sha256": LAYOUT_SHA256},
        "registry": registry,
    }
    if analyzer is not None:
        result["analyzer"] = analyzer
    if presentation is not None:
        result.update(production_presentation=presentation, assertion_protocol=2)
        if checker.startswith("grammar-card/2:"):
            result["production_evidence_view"] = REVISION if presentation == "answer-only" else BASELINE
    return result


def evidence_view(
    binding: Binding,
    versions: Versions,
    assertions: Sequence[Assertion],
    cells: Sequence[ScopeCell],
    objective: FormObjective | PhraseObjective | None,
    config: dict[str, object] | None,
    implementation: str | None = None,
) -> EvidenceView:
    """Derive scope from current trusted inputs, never a resolution's declared scope.

    `implementation` names the package that wrote a stored analysis which is checked against
    its own values. Its configuration can name an older layout, so that is not rebuilt.
    """
    from .acceptance_policy import implementation_digest
    from .pipeline_consumers import FormObjective

    checker = "grammar-card/2:" + (implementation or implementation_digest())

    if (
        not cells
        or len(cells) != len(assertions)
        or len({(c.recipe, c.material) for c in cells}) != 1
        or any(
            (c.language, c.claim_class) != (binding.language, a.kind) for c, a in zip(cells, assertions, strict=True)
        )
        or objective is None
        or digest(objective) != binding.task_sha256
        or cells[0].recipe != objective.recipe
        or config is None
        or (implementation is None and digest(config) != binding.config_sha256)
    ):
        raise ValueError("missing or mismatched trusted production scope")
    presentation = config.get("production_presentation")
    if presentation not in (None, "answer-only", "supported-details"):
        raise ValueError("invalid production presentation")
    expected = presentation_config(
        binding.language,
        str(config.get("registry")),
        versions.analyzer if "analyzer" in config else None,
        presentation,
        versions.checker,
    )
    if (implementation is None and config != expected) or (
        versions.checker.startswith("grammar-card/2:") and versions.checker != checker
    ):
        raise ValueError("invalid presentation config preimage")
    values = {a.id: decode_json(a.value) for a in assertions if a.id in ("source", "target", "rendered")}
    target = values.get("target")
    bounded = (
        versions.checker == checker
        and isinstance(objective, FormObjective)
        and objective.recipe in ("noun_declension", "verb_production")
        and cells[0].material == "source-form/1"
        and presentation == "answer-only"
        and not objective.form
        and not objective.context
        and not objective.caveats
        and isinstance(target, dict)
        and target.get("features") == objective.target.model_dump()
        and tuple(a.id for a in assertions) == ("source", "target", "rendered")
        and all(a.kind == "label" and a.selected_sense is None and not a.alternatives for a in assertions)
    )
    view = EvidenceView(
        revision=REVISION if bounded else BASELINE,
        recipe=cells[0].recipe,
        material=cells[0].material,
        presentation=presentation,
        binding_sha256=digest(binding),
    )
    if bounded and isinstance(objective, FormObjective):
        source = values.get("source")
        try:
            if not isinstance(source, dict) or production_cell(source, objective.target, view) is None:
                return view.model_copy(update={"revision": BASELINE})
        except ProcessingUnavailable as error:
            raise ValueError(str(error)) from None
    return view


def reference_evidence() -> dict[str, Evidence]:
    """Validate all installed adopted bytes and rederive excerpts before pinning any component."""
    try:
        raw = (REFERENCES / MANIFEST).read_bytes()
        if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
            raise ValueError("production manifest changed")
        if hashlib.sha256((REFERENCES / "REFERENCE-NOTICE.txt").read_bytes()).hexdigest() != NOTICE_SHA256:
            raise ValueError("production notice changed")
        manifest = json.loads(raw)
        result = {}
        for item in manifest["sources"]:
            html = (REFERENCES / item["file"]).read_bytes()
            excerpt = (REFERENCES / item["excerpt"]).read_bytes()
            if (
                len(html) != item["bytes"]
                or hashlib.sha256(html).hexdigest() != item["sha256"]
                or hashlib.sha256(excerpt).hexdigest() != item["excerpt_sha256"]
            ):
                raise ValueError("production source component changed")
            if item["file"] == "bennett-1918.html":
                text = "\n\n".join(e.text for e in bennett_sections(17, 20, 63, 101))
                if text != excerpt.decode("utf8"):
                    raise ValueError("Bennett excerpt changed")
                continue
            document = html.decode("utf8")
            guidelines = item["file"] == "wiktionary-about-latin.html"
            section = (
                document.split('<h3 id="Vowel_length_marking"', 1)[1].split('<div class="mw-heading mw-heading2', 1)[0]
                if guidelines
                else document.split('<h2 id="Latin">', 1)[1].split('<div class="mw-heading mw-heading2">', 1)[0]
            )
            text = source_html_to_text(section)
            if text != excerpt.decode("utf8"):
                raise ValueError("production excerpt does not match HTML")
            revision = item["reference"].split("&oldid=", 1)[1]
            result[item["file"]] = Evidence(
                SOURCE,
                item["reference"] + ("#Vowel_length_marking" if guidelines else "#Latin"),
                f"revision:{revision}; html-sha256:{item['sha256']}; excerpt-sha256:{item['excerpt_sha256']}",
                text,
            )
        return result
    except (OSError, ValueError, IndexError, KeyError) as error:
        raise ProcessingUnavailable(f"production reference unavailable: {error}") from None


@dataclass(frozen=True)
class ProductionCell:
    page: str
    lemma: str
    anchors: tuple[str, str]
    header: str
    surface: str
    features: Features
    pos: Literal["noun", "verb"]
    rule: str


NOUN_TARGET = Features(case="accusative", number="plural", gender="feminine")
PRESENT_1S = Features(person="1", number="singular", tense="present", mood="indicative", voice="active")
CELLS = (
    ProductionCell(
        "insula",
        "īnsula",
        ("īnsula", "īnsulae"),
        "īnsula f (genitive īnsulae); first declension",
        "īnsulās",
        NOUN_TARGET,
        "noun",
        "regular-first-declension/1",
    ),
    ProductionCell(
        "domina",
        "domina",
        ("domina", "dominae"),
        "domina f (genitive dominae, masculine dominus); first declension",
        "dominās",
        NOUN_TARGET,
        "noun",
        "regular-first-declension/1",
    ),
    ProductionCell(
        "amica",
        "amīca",
        ("amīca", "amīcae"),
        "amīca f (genitive amīcae, masculine amīcus); first declension",
        "amīcās",
        NOUN_TARGET,
        "noun",
        "regular-first-declension/1",
    ),
    ProductionCell(
        "via",
        "via",
        ("via", "viae"),
        "via f (genitive viae); first declension",
        "viās",
        NOUN_TARGET,
        "noun",
        "regular-first-declension/1",
    ),
    ProductionCell(
        "silva",
        "silva",
        ("silva", "silvae"),
        "silva f (genitive silvae); first declension",
        "silvās",
        NOUN_TARGET,
        "noun",
        "regular-first-declension/1",
    ),
    ProductionCell(
        "puella",
        "puella",
        ("puella", "puellae"),
        "puella f (genitive puellae, masculine puellus); first declension",
        "puellās",
        NOUN_TARGET,
        "noun",
        "regular-first-declension/1",
    ),
    ProductionCell(
        "amo",
        "amāre",
        ("amō", "amāre"),
        "amō (present infinitive amāre, perfect active amāvī, supine amātum); first conjugation",
        "amās",
        Features(person="2", number="singular", tense="present", mood="indicative", voice="active"),
        "verb",
        "regular-first-present-active/1",
    ),
    ProductionCell(
        "laudo",
        "laudāre",
        ("laudō", "laudāre"),
        "laudō (present infinitive laudāre, perfect active laudāvī, supine laudātum); first conjugation",
        "laudant",
        Features(person="3", number="plural", tense="present", mood="indicative", voice="active"),
        "verb",
        "regular-first-present-active/1",
    ),
)


def production_cell(
    source: dict[str, object], target: Features, view: EvidenceView
) -> tuple[ProductionCell, tuple[Evidence, ...]] | None:
    """Exact lexical/role/field/quantity matching, never a productive suffix or global alias."""
    if view.revision != REVISION:
        return None
    for cell in CELLS:
        if (source.get("lemma"), source.get("pos"), target) != (cell.lemma, cell.pos, cell.features):
            continue
        if view.recipe != ("noun_declension" if cell.pos == "noun" else "verb_production"):
            continue
        anchors = source.get("anchors")
        if (
            source.get("version") != 2
            or source.get("lemma_field") != "Latein"
            or source.get("cue") != cell.anchors[1 if cell.pos == "verb" else 0]
            or not isinstance(anchors, list)
            or len(anchors) != 2
        ):
            return None
        for index, anchor in enumerate(anchors):
            if not isinstance(anchor, dict):
                return None
            features = Features.model_validate(anchor.get("features"))
            if cell.pos == "verb":
                allowed = PRESENT_1S if index == 0 else Features(tense="present", voice="active")
                role = ("present_1s", "present_infinitive")[index]
                field = "Konstruktion_Hinweise"
            else:
                allowed = Features(
                    case="nominative" if index == 0 else "genitive", number="singular", gender="feminine"
                )
                role = "other"
                field = "Latein" if index == 0 else "Konstruktion_Hinweise"
            valid_features = features == allowed
            if cell.pos == "verb" and index == 1:
                valid_features = all(
                    getattr(allowed, name) == value for name, value in features.model_dump(exclude_none=True).items()
                )
            if (
                anchor.get("text") != cell.anchors[index]
                or anchor.get("role") != role
                or anchor.get("field") != field
                or not valid_features
            ):
                return None
        evidence = reference_evidence()
        entry = evidence[f"wiktionary-{cell.page}.html"]
        pos_section = entry.text.split(("Verb" if cell.pos == "verb" else "Noun") + "\n[edit]\n", 1)[1]
        if cell.pos == "noun":
            rows = pos_section.split("Declension\n", 1)[1].split("accusative\n", 1)[1].splitlines()
            attested_surface = rows[1]
        else:
            rows = pos_section.split("Conjugation\n", 1)[1].split("active\npresent\n", 1)[1].splitlines()
            attested_surface = rows[1 if cell.features.person == "2" else 5]
        guidelines = evidence["wiktionary-about-latin.html"]
        if (
            cell.header not in pos_section
            or attested_surface != cell.surface
            or "The convention on Wiktionary is to leave short vowels unmarked" not in guidelines.text
        ):
            raise ProcessingUnavailable("production lexical header or cell changed")
        references: tuple[Evidence, ...] = (entry, guidelines)
        if cell.page == "amo":
            references += bennett_sections(101)
        return cell, references
    return None


def applicable(assertions: Sequence[Assertion], view: EvidenceView) -> dict[str, tuple[Evidence, ...]]:
    try:
        values = {a.id: decode_json(a.value) for a in assertions}
        source, target = values["source"], values["target"]
        if not isinstance(source, dict) or not isinstance(target, dict):
            return {}
        found = production_cell(source, Features.model_validate(target["features"]), view)
        if found is None:
            return {}
        cell, references = found
        anchors = target.get("anchors")
        source_anchors = source["anchors"]
        if not isinstance(anchors, list) or not isinstance(source_anchors, list) or len(anchors) != len(source_anchors):
            return {}
        if any(
            not isinstance(a, dict)
            or not isinstance(s, dict)
            or (a.get("text"), a.get("source_role"), a.get("features"))
            != (s.get("text"), s.get("role"), s.get("features"))
            for a, s in zip(anchors, source_anchors, strict=True)
        ):
            return {}
        if (target.get("version"), target.get("surface"), target.get("rule"), target.get("source_role")) != (
            2,
            cell.surface,
            cell.rule,
            "derived",
        ):
            return {}
        rendered = values["rendered"]
        if not isinstance(rendered, dict) or (
            rendered.get("version"),
            rendered.get("presentation"),
            rendered.get("answer"),
            rendered.get("features"),
        ) != (2, "answer-only", cell.surface, cell.features.model_dump()):
            return {}
        return dict.fromkeys(("source", "target", "rendered"), references)
    except (ProcessingUnavailable, ValueError, KeyError, TypeError):
        return {}
