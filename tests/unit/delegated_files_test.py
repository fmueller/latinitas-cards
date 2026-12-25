"""Submission files, export refusals, receipts and packaged policies of delegated review."""

import json
from pathlib import Path
from typing import Any

import pytest

import latinitas_cards.delegated_rules as rules
from latinitas_cards.acceptance_records import canonical, digest
from latinitas_cards.curated_cards import CURATED_RECIPES
from latinitas_cards.delegated_export import DamagedDecision, export_state, row_tag
from latinitas_cards.delegated_pipeline import RunDelegation
from latinitas_cards.delegation_records import (
    CheckingPolicy,
    DelegatedAcceptance,
    DelegationError,
    Mandate,
    NamedText,
    Projection,
    Revocation,
    instant,
)
from latinitas_cards.delegation_store import (
    POLICIES,
    DecisionFolder,
    DelegationStore,
    decide,
    load_policy,
    load_store,
    next_time,
    read_submission,
)
from latinitas_cards.export_receipts import Assessment, invalidated_cards, read_receipt
from latinitas_cards.latin_library import bennett_sections
from latinitas_cards.pipeline_batches import CardRef
from latinitas_cards.pipeline_profile import RECIPES

VECTORS: dict[str, Any] = json.loads(
    (Path(__file__).parents[2] / "docs/examples/v0.5.1-contracts/delegated-review.json").read_bytes()
)
NOW = "2026-12-23T12:30:00Z"


def record(name: str) -> DelegatedAcceptance:
    return DelegatedAcceptance.read_json(canonical(VECTORS["decisions"][name]))


def authority(names: list[str], *, damaged: bool = False, revoked: bool = False) -> rules.Authority:
    mandates = [Mandate.read_json(canonical(VECTORS[name])) for name in names]
    revocations = (Revocation.read_json(canonical(VECTORS["revocation"])),) if revoked else ()
    return rules.Authority({m.mandate_id: m for m in mandates}, revocations, damaged, NOW)


@pytest.mark.parametrize("case", VECTORS["invalid_submissions"], ids=lambda c: c["name"])
def test_one_bad_entry_refuses_the_whole_submission_file(case: dict[str, Any]) -> None:
    control = VECTORS["submissions"][case["input_kind"]]
    assert len(read_submission(canonical(control), case["input_kind"], NOW)) == len(control)
    with pytest.raises(DelegationError, match=case["breaks"]):
        read_submission(canonical(case["items"]), case["input_kind"], NOW)


def test_outdated_wording_is_stored_with_its_objection() -> None:
    example = VECTORS["outdated_submission"]
    expected = VECTORS["decisions"][example["stored_as"]]
    (item,) = read_submission(canonical([example["item"]]), "pipeline", NOW)
    current = Projection.read_json(canonical(example["current_projection"]))
    facts = VECTORS["facts"]["pipeline"]
    card = rules.Card(
        rules.SourceFacts(facts["run_id"], "csv", facts["file_sha256"], facts["adjacent_scope"]),
        lambda _: current,
        CheckingPolicy.read_json(canonical(VECTORS["policies"]["pipeline"])),
        tuple(NamedText.read_json(canonical(r)) for r in VECTORS["references"]),
        (NamedText.read_json(canonical(VECTORS["source_material"]["pipeline"])),),
    )
    empty = DecisionFolder(Path("unused"), (), (), ())
    stored = decide(
        item,
        card,
        empty,
        authority(["mandate"]),
        run_id=expected["run_id"],
        mandate_id=expected["mandate_id"],
        policy_sha256=expected["policy_sha256"],
    )
    assert (stored.state, stored.reason) == (expected["state"], expected["reason"])
    assert stored.model_dump(mode="json", include=set(example["item"])) == example["item"]
    old = item.projection
    assert len(rules.open_objections((stored,), old.prompt, old.answer)) == 1


@pytest.mark.parametrize("case", VECTORS["export_cases"], ids=lambda c: c["name"])
def test_export_is_refused_exactly_when_damage_would_become_permanent(case: dict[str, Any]) -> None:
    receipts = [
        read_receipt(VECTORS["human_only_receipt"] if name == "human_only" else VECTORS["receipts"][name])
        for name in case["receipts"]
    ]
    damaged = [
        DamagedDecision(d["note_id"], d["file"], "damaged.json", d.get("decision_id"), d["accepted_by"])
        for d in case.get("damaged_decisions", ())
    ]
    known = authority(case["mandates"], damaged="damaged_file" in case, revoked=case.get("revoked", False))
    state = export_state(receipts, [record(name) for name in case["stored"]], damaged, known)
    assert (state.code or "allowed") == case["expect"]
    assert state.kept_out == frozenset(case.get("kept_out", ()))


@pytest.mark.parametrize("case", VECTORS["grammar_tags"], ids=lambda c: c["name"])
def test_row_tag_means_at_least_one_delegated_card(case: dict[str, Any]) -> None:
    assert row_tag(origin for origin, _ in case["cards"]) == case["tags"]


def test_unchanged_v1_card_is_not_a_change_in_a_v2_history() -> None:
    old = read_receipt(VECTORS["human_only_receipt"])
    delegated = read_receipt(VECTORS["receipts"]["pipeline"])
    assert (old.version, delegated.version) == (1, 2)
    raw = {**old.model_dump(mode="json", exclude={"receipt_id"}), "version": 2}
    raw["cards"] = [{**card, "mandate_id": None} for card in raw["cards"]]
    new = read_receipt({**raw, "receipt_id": digest(raw)})
    ref = CardRef(note_id=new.cards[0].note_id, card_key=new.cards[0].card_key)
    assert invalidated_cards((old,), {ref: Assessment(new.cards[0], "accepted")}) == ()
    assert invalidated_cards((new,), {ref: Assessment(old.cards[0], "accepted")}) == ()
    # The same card under agents' authority is another card.
    (action,) = invalidated_cards((old,), {ref: Assessment(delegated.cards[0], "accepted")})
    assert action.previous_decision_ids == old.cards[0].decision_ids
    for wrong in ({"version": 3}, {"version": 1, "cards": raw["cards"]}):
        value = {**raw, **wrong}
        with pytest.raises(ValueError):
            read_receipt({**value, "receipt_id": digest(value)})
    for change in ({"mandate_id": digest("mandate")}, {"acceptance": "agent-delegated"}):
        value = {**raw, "cards": [{**raw["cards"][0], **change}]}
        with pytest.raises(ValueError, match="names its mandate"):
            read_receipt({**value, "receipt_id": digest(value)})


def test_every_agent_recipe_has_a_packaged_policy_with_readable_references() -> None:
    recipes = set(RECIPES) - set(CURATED_RECIPES)
    assert recipes >= {"noun_declension", "form_translation"}
    for recipe in recipes:
        policy, texts = load_policy(recipe)
        assert policy.recipe == recipe and policy.criteria, recipe
        assert [r.name for r in policy.references] == [t.name for t in texts]
        assert texts, "without a reference, only the learner's fields could support a card"
    # A path in a recipe name cannot select another file, and an unknown recipe accepts nothing.
    for unknown in ("no_such_recipe", "../delegated_policies/noun_declension", "curated/1"):
        assert load_policy(unknown)[0].criteria == ()


# Only these headings, which lead to the next section, may be missing at the end of a packaged section.
NEXT_HEADINGS = {
    17: "THE FIVE DECLENSIONS.",
    20: "Peculiarities of Nouns of the First Declension.",
    21: "Greek Nouns.",
    23: "Nouns in -vus, -vum, -quus.",
    25: "Exceptions to Gender in the Second Declension.",
    31: "2. STEMS IN A GUTTURAL MUTE (g, c).",
    32: "3. STEMS IN A DENTAL MUTE (d, t).",
    33: "B. Liquid Stems.",
    34: "C. Nasal Stems.",
    35: "D. s-Stems.",
    36: "II. ĭ-Stems.\nA. Masculine and Feminine ĭ-Stems.",
    38: "B. Neuter ĭ-Stems.",
    39: "III. Consonant-Stems that have partially adapted themselves\nto the Inflection of ĭ-Stems.",
    40: "IV. Stems in -ī, -ū, and Diphthongs.",
    48: "Peculiarities of Nouns of the Fourth Declension.",
    50: "FIFTH DECLENSION.\nē-Stems.",
    51: "Peculiarities of Nouns of the Fifth Declension.",
    52: "Gender in the Fifth Declension.",
    53: "DEFECTIVE NOUNS.",
    65: "Nine Irregular Adjectives.",
    68: "Adjectives of Two Terminations.",
    69: "Adjectives of One Termination.",
    70: "COMPARISON OF ADJECTIVES.",
    86: "IV. DEMONSTRATIVE PRONOUNS.",
    96: "VERB STEMS.",
    97: "THE FOUR CONJUGATIONS.",
    99: "CONJUGATION OF SUM.",
    100: "FIRST (OR Ā-) CONJUGATION.",
    102: "SECOND (OR Ē-) CONJUGATION.",
    104: "THIRD (OR CONSONANT-) CONJUGATION.",
    106: "FOURTH (OR Ī-) CONJUGATION.",
    108: "VERBS IN -IŌ OF THE THIRD CONJUGATION.",
    111: "DEPONENT VERBS.",
    114: "PERIPHRASTIC CONJUGATION.",
    117: "Formation of the Perfect Stem.",
    119: "LIST OF THE MOST IMPORTANT VERBS, WITH PRINCIPAL PARTS.\nFirst (Ā-) Conjugation.",
    132: "DEFECTIVE VERBS.\nDefective Verbs lack certain forms. The following are the most\nimportant:—",
    166: "PREDICATE NOUNS.",
    168: "APPOSITIVES.",
    187: "Dative of Reference.",
    232: "CHAPTER III.—Syntax of Adjectives.",
    254: "With Two or More Subjects.",
    340: "CHAPTER VI.—Particles.\nCOÖRDINATE CONJUNCTIONS.",
}


def test_every_reference_is_the_unchanged_text_of_the_bundled_grammar() -> None:
    used = {t.name: t.text for recipe in set(RECIPES) - set(CURATED_RECIPES) for t in load_policy(recipe)[1]}
    for name, text in used.items():
        section = int(name.removeprefix("Bennett, New Latin Grammar (1918), section "))
        (original,) = bennett_sections(section)
        assert text + NEXT_HEADINGS.get(section, "") == original.text, name
    assert len(list((POLICIES / "references").glob("*"))) == len(used)


def test_store_separates_damaged_files_from_missing_ones(tmp_path: Path) -> None:
    empty = load_store(tmp_path / "none")
    assert (empty.mandates, empty.revocations, empty.damaged) == ({}, (), ())
    mandate = Mandate.read_json(canonical(VECTORS["mandate"]))
    path = empty.save(mandate)
    assert load_store(tmp_path / "none").mandates == {mandate.mandate_id: mandate}
    path.write_bytes(path.read_bytes().replace(b"synthetic", b"Synthetic", 1))
    changed = load_store(tmp_path / "none")
    assert changed.mandates == {} and changed.damaged == (str(path),)
    with pytest.raises(DelegationError, match="delegation_store_damaged"):
        changed.require_intact()
    (tmp_path / "file").write_text("not a directory")
    assert load_store(tmp_path / "file").damaged


def test_a_new_record_is_later_than_every_stored_one_even_after_a_clock_change() -> None:
    first = record("pipeline")
    data = first.model_dump(mode="json", exclude={"decision_id"})
    fine = DelegatedAcceptance.create(**{**data, "created_at": "2026-12-23T12:30:00.1234569Z"})
    assert next_time((), NOW) == NOW
    assert next_time((fine,), "2026-12-23T12:31:00Z") == "2026-12-23T12:31:00Z"
    assert instant(next_time((fine,), NOW)) > instant(fine.created_at)


def test_the_newest_receipt_is_found_by_time_and_not_by_text() -> None:
    raw = {k: v for k, v in VECTORS["receipts"]["pipeline"].items() if k != "receipt_id"}
    card = raw["cards"][0]

    def receipt(created_at: str, decision: str) -> Any:
        value = {**raw, "created_at": created_at, "cards": [{**card, "decision_ids": [decision]}]}
        return read_receipt({**value, "receipt_id": digest(value)})

    older, newer = digest("older"), digest("newer")
    run = RunDelegation(
        root=Path("unused"),
        run_id=raw["run_id"],
        store=DelegationStore(Path("unused"), {}, (), ()),
        authority=authority([]),
        folders={},
        # As text, "...:00Z" sorts after "...:00.5Z".
        receipts=(receipt("2026-12-23T12:40:00Z", older), receipt("2026-12-23T12:40:00.5Z", newer)),
    )
    assert run.exported_decision(card["note_id"], card["card_key"]) == newer
    assert run.exported_decision(card["note_id"], "another card") is None
