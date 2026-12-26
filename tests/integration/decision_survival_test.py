"""Deck decisions survive unrelated profile settings; phrase and form-parsing claims do not change."""

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import pytest
from typer.testing import CliRunner

from latinitas_cards.claim_review import Claim, Evidence, ReviewDecision, assess_claim, review_claim
from latinitas_cards.claim_sidecar import (
    BoundClaim,
    Sidecar,
    StoredDecision,
    authored_claim,
    claim_report,
    record_batch,
    resolve_decisions,
)
from latinitas_cards.cli import app
from latinitas_cards.principal_parts import parse_principal_part_value
from latinitas_cards.profile import DeckProfile, PresentationSettings, PrincipalPartLayout
from latinitas_cards.source_extraction import SourceExtraction, SourceHint

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "docs/examples/v0.5.1-contracts"
CLAIM_GOLDENS = ROOT / "tests/fixtures/goldens/claims-v1"
BASE: dict[str, Any] = json.loads((CONTRACT / "profile-settings.json").read_text())["base"]
VECTORS: dict[str, Any] = json.loads((CONTRACT / "decision-survival.json").read_text())
# Keys of later tasks. A fingerprint ignores them, so the expected values hold without them.
# Once a key has landed it is no longer left out, and the vectors then check that rule.
LANDED = {*DeckProfile.model_fields, *PresentationSettings.model_fields, *PrincipalPartLayout.model_fields}
LATER_KEYS = {
    "usage_notes",
    "compound_pipes",
    "deponent_layouts",
    "meaning_back",
    "withheld_analysis",
    "nominal",
} - LANDED
PARTS = {**BASE["principal_parts"], "pipe_alternatives": True, "trailing_poet_hint": True}
EVIDENCE = (Evidence("grammar", "section 1", "1", "Checked"),)
runner = CliRunner()


def profile(changes: dict[str, Any]) -> DeckProfile:
    def landed(value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        return {key: landed(item) for key, item in value.items() if key not in LATER_KEYS}

    return DeckProfile.from_mapping({**BASE, **landed(changes)})


def claim(data: dict[str, Any], deck: DeckProfile) -> Claim:
    raw = data["extraction"]
    extraction = raw and SourceExtraction(
        raw["raw"],
        tuple(raw["roles"]),
        raw["status"],
        tuple(tuple(slot) for slot in raw["candidates"]),
        tuple(SourceHint(**hint) for hint in raw["hints"]),
        tuple(raw["rules"]),
    )
    evidence = tuple(Evidence(**item) for item in data["evidence"])
    values = {**data, "evidence": evidence, "alternatives": tuple(data["alternatives"]), "extraction": extraction}
    return Claim(**values, profile=deck)


def stored(fingerprint: str, status: Any, reviewer: str = "Reviewer") -> StoredDecision:
    return StoredDecision(
        base_fingerprint=fingerprint, decision=ReviewDecision(fingerprint, status, reviewer, "Checked")
    )


def authored(base: Claim, value: str, status: Any = "accepted") -> StoredDecision:
    decision = review_claim(authored_claim(base, value, EVIDENCE), status=status, reviewer="Reviewer", reason="Checked")
    return StoredDecision(base_fingerprint=base.primary_fingerprint, decision=decision, value=value, evidence=EVIDENCE)


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda case: case["name"])
def test_contract_fingerprints(case: dict[str, Any]) -> None:
    current = claim(VECTORS["claim"], profile(case["changes"]))
    assert current.fingerprint == case["exact_legacy_now"]
    assert current.primary_fingerprint == case["primary_now"]
    entry = stored(case["stored"], "withheld")
    result = resolve_decisions((BoundClaim("synthetic-note", "role", current),), Sidecar(decisions=(entry,)))
    assert (result.claims[0].decision == entry.decision) is case["valid"]
    assert [item.entry for item in result.rematched] == ([entry] if case["listed"] else [])
    assert result.stale_rejections == (not case["valid"])


@pytest.mark.parametrize("case", VECTORS["other_settings"], ids=lambda case: case["name"])
def test_contract_decisions_survive_parsing_settings(case: dict[str, Any]) -> None:
    changes = dict(case["settings"])
    parts = {key: changes.pop(key) for key in ("pipe_alternatives", "trailing_poet_hint") if key in changes}
    deck = profile({**changes, "principal_parts": {**BASE["principal_parts"], **parts}})
    entries = tuple(stored(*item) for item in case["stored"])
    result = resolve_decisions(
        (BoundClaim("synthetic-note", case["role"], claim(case["claim"], deck)),), Sidecar(decisions=entries)
    )
    bound = result.claims[0]
    state = "open" if bound.decision is None else assess_claim(bound.claim, bound.decision).status
    assert state == case["state"]
    assert result.stale_rejections == (state == "open")


@pytest.mark.parametrize("note", VECTORS["separated_text"], ids=lambda note: note["principal_parts"])
def test_contract_decisions_survive_usage_notes(note: dict[str, Any]) -> None:
    today, now = profile({}), profile({"principal_parts": {**BASE["principal_parts"], "usage_notes": "usage-notes/1"}})
    cases = note["claims"]
    assert [claim(case["today"], today).fingerprint for case in cases] == [case["today_fingerprint"] for case in cases]
    entries = tuple(stored(*item) for item in note["stored"])
    result = resolve_decisions(
        tuple(BoundClaim("synthetic-note", case["role"], claim(case["with_usage_notes"], now)) for case in cases),
        Sidecar(decisions=entries),
    )
    assert [claim_report(bound)["review_status"] for bound in result.claims] == [case["state"] for case in cases]
    # A rejection never becomes stale here; an acceptance of a changed form does.
    assert result.stale_rejections == 0
    changed = {case["today_fingerprint"] for case in cases if case["today"]["candidate_text"].count("+")}
    lost = [index for index, (found, status) in enumerate(note["stored"]) if found in changed and status == "accepted"]
    assert [(d.code, d.item) for d in result.diagnostics] == [("stale", index) for index in lost]


@pytest.mark.parametrize("tag", [None, "Verb"])
@pytest.mark.parametrize("recipes", [(0, 1), (1, 0), (0,), (1,)])
def test_every_recipe_selection_and_tag_filter_of_v0_5_0_still_matches(
    recipes: tuple[int, ...], tag: str | None
) -> None:
    own = {"target_deck": "Schule::Latein"} | ({"include_source_tag": tag} if tag else {})
    selected = [BASE["selected_recipes"][index] for index in recipes]
    old = claim(VECTORS["claim"], profile({**own, "selected_recipes": selected})).fingerprint
    now = claim(VECTORS["claim"], profile({**own, "principal_parts": PARTS}))
    result = resolve_decisions(
        (BoundClaim("synthetic-note", "role", now),), Sidecar(decisions=(stored(old, "withheld"),))
    )
    assert result.claims[0].decision is not None
    # Every setting that the primary fingerprint resets, changed at once.
    changed = {**own, "selected_recipes": selected, "principal_parts": PARTS, "tags": ["x"], "generated_note_type": "X"}
    assert claim(VECTORS["claim"], profile(changed)).primary_fingerprint == VECTORS["stored_by_v0_5_0"]


def test_a_role_that_the_baseline_reads_differently_binds_only_its_own_part() -> None:
    deck = profile({"principal_parts": PARTS})
    raw, forms = "amāre, amō, amāvī, amātum|amātus", ("amātum", "amātus")
    evidence = parse_principal_part_value(raw, deck.principal_parts, lexical_entry="amāre").evidence
    participle = replace(
        claim(VECTORS["claim"], deck),
        candidate_text="amātum | amātus",
        alternatives=forms,
        supported=False,
        extraction=evidence,
    )
    # Computed from section 4 of the contract, with {raw, role, candidates} as the extraction.
    expected = "93e29472a0d26767a1049c8f5e8ff3b3113bf8c4031da7344f8373724c192044"
    assert participle.primary_fingerprint == expected


def test_a_role_name_with_a_colon_keeps_its_decision() -> None:
    def deck(pipes: bool) -> DeckProfile:
        roles = ["present_infinitive", "x:present_1s", "perfect_1s", "perfect_passive_participle"]
        return profile({"principal_parts": {**BASE["principal_parts"], "roles": roles, "pipe_alternatives": pipes}})

    def label(pipes: bool) -> Claim:
        parts = parse_principal_part_value("legere, legō, lēgī, lēctum", deck(pipes).principal_parts, lexical_entry="x")
        return replace(
            claim(VECTORS["claim"], deck(pipes)),
            candidate_id="synthetic-note:x:present_1s",
            candidate_text="legō",
            extraction=parts.evidence,
        )

    assert label(True).primary_fingerprint == label(False).fingerprint


def explanation(deck: DeckProfile) -> Claim:
    label = claim(VECTORS["claim"], deck)
    return replace(label, kind="explanation", value="No proposal", supported=False)


def test_which_of_two_matching_decisions_counts() -> None:
    deck = profile({"target_deck": "Schule::Latein"})
    base = explanation(deck)
    bound = (BoundClaim("synthetic-note", "role", base),)
    first, second = authored(base, "from legō"), authored(base, "from lēctus")

    disagreeing = resolve_decisions(bound, Sidecar(decisions=(first, second)))
    assert disagreeing.claims == bound
    assert [(d.code, d.item) for d in disagreeing.diagnostics] == [("duplicate", 0), ("duplicate", 1)]

    again = first.model_copy(update={"decision": replace(first.decision, reviewer="Second reviewer")})
    agreeing = resolve_decisions(bound, Sidecar(decisions=(first, again)))
    assert agreeing.claims[0].decision == again.decision and agreeing.diagnostics == ()

    rejection = authored(base, "from lēctus", "withheld")
    for order, accepted_at in (((first, rejection), 0), ((rejection, first), 1)):
        rejected = resolve_decisions(bound, Sidecar(decisions=order))
        assert rejected.claims[0].decision == rejection.decision
        assert rejected.claims[0].claim.value == "from lēctus"
        assert [(d.code, d.item) for d in rejected.diagnostics] == [("duplicate", accepted_at)]
    both = resolve_decisions(bound, Sidecar(decisions=(rejection, authored(base, "from legō", "withheld"))))
    assert both.claims[0].claim.value == "from legō"

    # The two fingerprints of one entry must come from the same formula; only lost rejections are counted.
    for status, lost in (("withheld", 1), ("accepted", 0)):
        mixed = authored(base, "from legō", status).model_copy(update={"base_fingerprint": base.fingerprint})
        ignored = resolve_decisions(bound, Sidecar(decisions=(mixed, stored("0" * 64, status))))
        assert ignored.claims == bound and ignored.stale_rejections == 2 * lost


def record(path: Path, bound: tuple[BoundClaim, ...], fingerprint: str, status: str, **extra: Any) -> list[str]:
    item = {"fingerprint": fingerprint, "status": status, "reviewer": "Reviewer", "reason": "Checked", **extra}
    return [d.code for d in record_batch(path, bound, [item])]


def test_recording_finds_and_replaces_decisions_through_any_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "source.csv.claims.json"
    default, own = (claim(VECTORS["claim"], profile(c)) for c in ({}, {"target_deck": "Schule::Latein"}))
    bound = (BoundClaim("synthetic-note", own.value, own),)
    legacy, primary = own.fingerprint, own.primary_fingerprint
    assert primary == default.fingerprint != legacy

    # A rejection that v0.5.0 stored is found through either fingerprint.
    path.write_text(Sidecar(decisions=(stored(legacy, "withheld"),)).model_dump_json(indent=2) + "\n")
    before = path.read_bytes()
    for fingerprint in (legacy, primary):
        assert record(path, bound, fingerprint, "accepted") == ["conflict"]
        assert record(path, bound, fingerprint, "withheld", reviewer="Somebody else") == ["conflict"]
        assert record(path, bound, fingerprint, "withheld") == []
        assert path.read_bytes() == before

    malformed = {"status": "accepted", "reviewer": "Reviewer", "reason": "Checked"}
    wrong: Any
    for wrong in (["x"], {}, None, 1):
        assert [d.code for d in record_batch(path, bound, [{**malformed, "fingerprint": wrong}])] == ["invalid"]
    assert path.read_bytes() == before

    # One batch cannot decide the same claim differently through two of its fingerprints.
    empty = tmp_path / "empty.claims.json"
    opposed = [{**malformed, "fingerprint": legacy}, {**malformed, "fingerprint": primary, "status": "withheld"}]
    assert [d.code for d in record_batch(empty, bound, opposed)] == ["conflict"] and not empty.exists()

    # Newly written evidence lifts it, and the new entry replaces every matching one.
    path.write_text(Sidecar(decisions=(stored(legacy, "withheld"), stored(primary, "accepted"))).model_dump_json())
    written = {"value": own.value, "evidence": [{"source": "a", "reference": "b", "version": "1", "text": "c"}]}
    assert record(path, bound, legacy, "accepted", **written) == []
    (entry,) = Sidecar.model_validate_json(path.read_bytes()).decisions
    assert entry.base_fingerprint == primary and entry.decision.status == "accepted"
    result = resolve_decisions(bound, Sidecar(decisions=(entry,)))
    assert result.claims[0].decision == entry.decision and result.diagnostics == ()


def test_recording_settles_two_acceptances_that_cancelled_out(tmp_path: Path) -> None:
    path = tmp_path / "source.csv.claims.json"
    base = explanation(profile({}))
    bound = (BoundClaim("synthetic-note", "role", base),)
    first = authored(base, "from legō")
    path.write_text(Sidecar(decisions=(first, authored(base, "from lēctus"))).model_dump_json())
    evidence = [asdict(item) for item in EVIDENCE]
    assert record(path, bound, base.fingerprint, "accepted", value="from legō", evidence=evidence) == []
    assert Sidecar.model_validate_json(path.read_bytes()).decisions == (first,)


def test_another_selected_sense_is_a_newly_written_value(tmp_path: Path) -> None:
    path = tmp_path / "source.csv.claims.json"
    base = replace(explanation(profile({})), kind="translation")
    written = {"value": "read", "evidence": [asdict(item) for item in EVIDENCE]}
    for sense, status, codes in (
        ("read", "withheld", []),
        ("read", "accepted", ["conflict"]),
        ("pick", "accepted", []),
    ):
        # Recording names the current claim, which contains the value written last.
        sidecar = Sidecar.model_validate_json(path.read_bytes()) if path.exists() else Sidecar()
        bound = (BoundClaim("synthetic-note", "role", base),)
        current = resolve_decisions(bound, sidecar).claims[0].claim.fingerprint
        assert record(path, bound, current, status, **written, selected_sense=sense) == codes


def command(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.stdout


def claims(*args: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(command("claims", *args, "--json")))


def decide(claim: dict[str, Any], status: str = "accepted") -> dict[str, Any]:
    return {"fingerprint": claim["fingerprint"], "status": status, "reviewer": "Reviewer", "reason": "Checked"}


def test_rejection_survives_settings_and_a_lost_one_is_counted(tmp_path: Path) -> None:
    source, deck, batch = (tmp_path / name for name in ("source.csv", "profile.json", "batch.json"))
    source.write_text('ID,Latein,Konstruktion_Hinweise,Deutsch\nn1,legere,"legere, legō, lēgī, lēctum",lesen\n')
    profile({"target_deck": "Schule::Latein"}).save(deck)
    arguments = ("--input", str(source), "--profile", str(deck))
    command("generate", *arguments, "--output", str(tmp_path / "scope.csv"), "--approve-scope")
    listed = claims("list", str(source), "--profile", str(deck))["claims"]
    infinitive = next(c for c in listed if c["feature"] == "present_infinitive" and c["kind"] == "label")
    batch.write_text(json.dumps([decide(infinitive, "withheld")]))
    record_batch_file = ("record", str(source), "--profile", str(deck), "--batch", str(batch))
    claims(*record_batch_file)

    def exported_notes(*options: str) -> int:
        output = tmp_path / "cards.csv"
        command("generate", *arguments, "--output", str(output), *options)
        return sum(not line.startswith("#") for line in output.read_text().splitlines())

    # Its cards were already exported, so the whole note waits; a fresh import does not release it.
    assert exported_notes() == exported_notes("--approve-fresh-import") == 0

    def preview(**changes: Any) -> str:
        profile(changes).save(deck)
        return command("preview", *arguments)

    for changes in (
        {"target_deck": "Schule::Latein"},
        {"target_deck": "Latein::Neu", "tags": ["neu"], "generated_note_type": "Neu"},
        {"selected_recipes": ["principal_part_recognition"], "principal_parts": PARTS},
        {"presentation": {"version": 1, "meaning_front": "hide", "meaning_back": "disclosure"}},
    ):
        text = preview(**changes)
        assert "RecognitionInfinitiveAnswer" not in text
        assert "Stale" not in text
    # The own deck name makes this new decision one that v0.5.0 would not recognize.
    assert "would treat as stale: 1 " in preview(target_deck="Schule::Latein")
    assert "would treat as stale" not in preview()

    # Another language is another claim. The cards return, but not silently.
    lost = preview(language_tag="en")
    assert "RecognitionInfinitiveAnswer" in lost and "Stale rejections: 1;" in lost
    for name in ("list", "inspect"):
        assert claims(name, str(source), "--profile", str(deck))["stale_rejections"] == 1
    refused = runner.invoke(app, ["claims", *record_batch_file, "--json"])
    assert refused.exit_code == 1 and json.loads(refused.stdout)["stale_rejections"] == 1

    # The learner releases the note by accepting the same value with new evidence.
    profile({"target_deck": "Schule::Latein"}).save(deck)
    evidence = [asdict(item) for item in EVIDENCE]
    batch.write_text(json.dumps([{**decide(infinitive), "value": infinitive["value"], "evidence": evidence}]))
    claims(*record_batch_file)
    assert exported_notes() == 1


def test_phrase_and_parsing_commands_count_stale_rejections(tmp_path: Path) -> None:
    shutil.copytree(CLAIM_GOLDENS / "phrases", tmp_path, dirs_exist_ok=True)
    for path in tmp_path.glob("*.claims.json*"):
        path.unlink()
    source, selected, recipes = (str(tmp_path / f"{name}.json") for name in ("inputs", "selected", "recipes"))
    deck, batch, new = tmp_path / "profile.json", tmp_path / "batch.json", str(tmp_path / "new")
    first = claims("list", source, "--phrase-input")["claims"][0]
    batch.write_text(json.dumps([decide(first, "withheld")]))
    claims("record", source, "--phrase-input", "--batch", str(batch))
    deck.write_text(json.dumps({**json.loads(deck.read_text()), "tags": ["neu"]}))
    for arguments in (
        ("inspect", source),
        ("preview", source, selected, recipes),
        ("export", source, selected, recipes, new),
        ("select", source, str(tmp_path / "request.json"), new),
        ("generate", source, selected),
        ("recipes", source, selected, recipes, new),
    ):
        shown = runner.invoke(app, ["phrases", *arguments, "--json"])
        assert json.loads(shown.stdout)["stale_rejections"] == 1, arguments

    parsing = tmp_path / "parsing.json"
    data = json.loads((CLAIM_GOLDENS / "form-parsing/parsing.json").read_text())
    data["cases"][0]["proposals"][0]["decision"] = {
        "claim_fingerprint": "0" * 64,
        "status": "withheld",
        "reviewer": "Reviewer",
        "reason": "Wrong case",
    }
    parsing.write_text(json.dumps(data))
    assert claims("list", str(parsing))["stale_rejections"] == 1
    assert "Stale rejections: 1" in runner.invoke(app, ["form-parsing", "preview", str(parsing)]).stderr


def test_phrase_and_parsing_claims_keep_their_v0_5_0_fingerprints(tmp_path: Path) -> None:
    shutil.copytree(CLAIM_GOLDENS / "phrases", tmp_path, dirs_exist_ok=True)
    for path in tmp_path.glob("*.claims.json*"):
        path.unlink()
    deck, source, batch = tmp_path / "profile.json", str(tmp_path / "inputs.json"), tmp_path / "batch.json"
    settings = json.loads(deck.read_text())
    settings["target_deck"] = "Schule::Latein"
    deck.write_text(json.dumps(settings))
    exercise = (source, "--selections", str(tmp_path / "selected.json"), "--recipes", str(tmp_path / "recipes.json"))
    inputs = claims("list", source, "--phrase-input")["claims"]
    # Captured with v0.5.0 code at 08d4cfa for this profile with its own deck name.
    assert inputs[0]["fingerprint"] == "c4b152a475f644ca1a1ba14b84a09bed0437fd8a6bcd4badaeb58e5c945bbf13"
    assert inputs[-1]["fingerprint"] == "b8aff5bf644e287ea9d7b62f71ce5acd3fe783ecf3a1381abe615a988690a894"
    batch.write_text(json.dumps([decide(c) for c in inputs]))
    claims("record", source, "--phrase-input", "--batch", str(batch))
    answers = claims("list", *exercise)["claims"]
    batch.write_text(json.dumps([decide(c) for c in answers]))
    claims("record", *exercise, "--batch", str(batch))
    reviewed = claims("list", *exercise)
    assert reviewed["claims"] and {c["review_status"] for c in reviewed["claims"]} == {"accepted"}

    settings["presentation"] = {"version": 1, "meaning_front": "hide"}
    deck.write_text(json.dumps(settings))
    assert claims("list", *exercise) == reviewed
    settings["tags"] = ["neu"]
    deck.write_text(json.dumps(settings))
    stale = claims("list", source, "--phrase-input")
    assert {d["code"] for d in stale["diagnostics"]} == {"stale"}

    # Stale entries stay in the file and block no decision, unless they name the same claim as it does.
    batch.write_text(json.dumps([decide(stale["claims"][0])]))
    phrase_file = Path(f"{source}.claims.json")
    data = json.loads(phrase_file.read_text())
    claims("record", source, "--phrase-input", "--batch", str(batch))
    recorded = json.loads(phrase_file.read_text())
    assert recorded["decisions"][:-1] == data["decisions"]
    damaged = recorded["decisions"][-1]
    damaged["decision"]["claim_fingerprint"] = "0" * 64
    phrase_file.write_text(json.dumps({"version": 1, "decisions": [damaged]}))
    arguments = ["claims", "record", source, "--phrase-input", "--batch", str(batch), "--json"]
    refused = runner.invoke(app, arguments)
    assert refused.exit_code == 1 and "Stored decision 0 is stale but names the same claim" in refused.stdout
    # Only deck files can hold archived entries.
    phrase_file.write_bytes((CONTRACT / "claim-archive.json").read_bytes())
    assert "unsupported_version" in runner.invoke(app, arguments).stdout

    parsing = tmp_path / "parsing.json"
    data = json.loads((CLAIM_GOLDENS / "form-parsing/parsing.json").read_text())
    data["profile"]["target_deck"] = "Schule::Latein"
    parsing.write_text(json.dumps(data))
    shown = claims("list", str(parsing))["claims"]
    data["profile"]["presentation"] = {"version": 1, "meaning_front": "hide"}
    parsing.write_text(json.dumps(data))
    assert claims("list", str(parsing))["claims"] == shown


@pytest.mark.parametrize("statuses", [("accepted", "withheld"), ("withheld", "accepted"), ("withheld", "withheld")])
def test_two_entries_for_a_phrase_claim_still_cancel_out(tmp_path: Path, statuses: tuple[str, str]) -> None:
    shutil.copytree(CLAIM_GOLDENS / "phrases", tmp_path, dirs_exist_ok=True)
    source, selected, recipes = (str(tmp_path / f"{name}.json") for name in ("inputs", "selected", "recipes"))
    path = Path(f"{recipes}.claims.json")
    exercise = (source, "--selections", selected, "--recipes", recipes)
    assert any(card["eligible"] for card in claims("inspect", *exercise)["cards"])
    data = json.loads(path.read_text())
    data["decisions"] = [
        {**entry, "decision": {**entry["decision"], "status": status}}
        for entry in data["decisions"]
        for status in statuses
    ]
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    shown = claims("inspect", *exercise)
    assert shown["cards"] and not any(card["eligible"] for card in shown["cards"])
    listed = claims("list", *exercise)
    assert {d["code"] for d in listed["diagnostics"]} == {"conflict", "unreviewed"}
    assert {claim["review_status"] for claim in listed["claims"]} == {"open"}
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps([decide(listed["claims"][0])]))
    refused = runner.invoke(app, ["claims", "record", *exercise, "--batch", str(batch), "--json"])
    assert refused.exit_code == 1 and path.read_bytes() == before
