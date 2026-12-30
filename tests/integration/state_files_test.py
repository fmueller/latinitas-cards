"""No output that the user names replaces a state file, whatever its name, or lands where one is read."""

import json
import os
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
import pytest
from card_lifecycle_test import fixture, generated
from nominal_cards_test import write_deck
from pipeline_human_review_test import evidence_file, offline_run, packet, review, states
from source_streams_test import CORPUS, IN, OUT, WRITERS
from typer.testing import CliRunner

from latinitas_cards.acceptance_records import canonical
from latinitas_cards.checkpoint import NOMINAL_CHECKPOINT, PriorExportCheckpoint
from latinitas_cards.cli import app
from latinitas_cards.curated import make_approval
from latinitas_cards.destination_state import save_state
from latinitas_cards.form_parsing import ParsingInput
from latinitas_cards.profile import DeckProfile
from latinitas_cards.state_files import state_kind

ROOT = Path(__file__).parents[2]
CONTRACTS = ROOT / "docs/examples/v0.5.1-contracts"
GOLDENS = ROOT / "tests/fixtures/goldens"
OLD_DECK = GOLDENS / "v0-4-0/inputs/principal-parts/de-auto-user/source.csv"
MANDATE = "ab" * 32 + ".json"


def contract(name: str, *keys: str) -> bytes:
    value: Any = json.loads((CONTRACTS / name).read_text(encoding="utf-8"))
    for key in keys:
        value = value[key]
    return canonical(value)


def journal(folder: Path) -> bytes:
    path = folder / "journal"
    save_state(path, fixture(generated(), generated(sense="other"))[1])
    data = path.read_bytes()
    path.unlink()
    return data


STATE: dict[str, tuple[str, Callable[[Path], bytes]]] = {
    "decisions-1": ("recorded decisions", lambda _: Path(f"{OLD_DECK}.claims.json").read_bytes()),
    "decisions-3": ("recorded decisions", lambda _: (CONTRACTS / "claim-archive.json").read_bytes()),
    "decisions-4": ("recorded decisions", lambda _: (CONTRACTS / "claim-decisions.json").read_bytes()),
    "no-decisions": ("recorded decisions", lambda _: b'{"version": 1, "decisions": []}\n'),
    "identity": ("identity file", lambda _: Path(f"{OLD_DECK}.latinitas.json").read_bytes()),
    "checkpoint": (
        "a verb checkpoint of an earlier export",
        lambda _: (GOLDENS / "v0-4-0/principal-de-auto-user.checkpoint.json").read_bytes(),
    ),
    "nominal-checkpoint": (
        "nominal checkpoint",
        lambda _: (
            PriorExportCheckpoint.scoped(source_scope="s", layout=NOMINAL_CHECKPOINT, objects=[("n", ("k",))])
            .to_json()
            .encode()
        ),
    ),
    "managed": ("managed state", journal),
    "mandate": ("a delegation mandate", lambda _: contract("delegated-review.json", "mandate")),
    "revocation": ("revocation", lambda _: contract("delegated-review.json", "revocation")),
    "agent-review": ("review record", lambda _: contract("delegated-review.json", "decisions", "authored")),
    "human-review": ("review record", lambda _: contract("delegated-review.json", "human_records", "refused")),
    "receipt": ("receipt", lambda _: contract("delegated-review.json", "receipts", "authored")),
    "stream": ("source stream", lambda _: contract("source-stream.json", "stream")),
}


def invoke(*arguments: object) -> tuple[int, str]:
    result = CliRunner().invoke(app, [str(argument) for argument in arguments])
    # Usage errors are drawn in a box, which breaks lines anywhere.
    return result.exit_code, "".join(re.sub(r"[│\s]", "", click.unstyle(result.output)))


def tree(folder: Path) -> dict[str, bytes | str | None]:
    """Every path with its content or link target, so that a new lock or folder counts too."""
    return {
        str(p.relative_to(folder)): str(p.readlink()) if p.is_symlink() else p.read_bytes() if p.is_file() else None
        for p in folder.rglob("*")
    }


@pytest.fixture
def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / IN).write_text("Latein,Deutsch\namāre,lieben\n")
    shutil.copy(CORPUS, tmp_path / "corpus.jsonl")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def split(output: object) -> tuple[int, str]:
    return invoke("split", "--input", IN, "--source-field", "Latein", "--output", output, "--keep-unsplit")


@pytest.mark.parametrize("name", STATE)
def test_a_state_file_is_known_by_its_content(deck: Path, name: str) -> None:
    what, content = STATE[name]
    data = content(deck)
    parsed = json.loads(data)
    target = deck / "notes.csv"
    newer = {k: 99 if k in ("version", "schema_version", "checkpoint_version") else v for k, v in parsed.items()}
    for version in (
        data,
        json.dumps(newer | {"added_later": {}}).encode(),
        b"\xef\xbb\xbf" + json.dumps(parsed, indent="\t").replace("\n", "\r\n").encode(),
        # An interrupted copy, and a conflict that a version control system left behind.
        data[: len(data) * 3 // 4] if len(data) > 100 else data[:-3],
        data + b"\n<<<<<<< HEAD\n}}]",
    ):
        target.write_bytes(version)
        before = tree(deck)
        code, shown = split("notes.csv")
        assert code == 2 and "notes.csv" in shown and what.replace(" ", "") in shown, (version[:80], shown)
        assert tree(deck) == before


ENTRY = {"base_fingerprint": "0" * 64, "decision": {"claim_fingerprint": "0" * 64, "status": "withheld"}}
ARCHIVED = {"archived_at": "2026-01-01T00:00:00Z", "entry": ENTRY, "reason": "stale"}


@pytest.mark.parametrize(
    "text, kind",
    [
        (json.dumps({"archived": [ARCHIVED] * 2000, "decisions": [ENTRY], "version": 3}), "decisions"),
        (" \n" * 50_000 + json.dumps({"version": 1, "decisions": [ENTRY]}), "decisions"),
        ('{"decisions": [], "version": 99}', "decisions"),
        ('{"version": 1, "decisions": [', "decisions"),
        # The first key of the only entry is damaged.
        (json.dumps({"version": 1, "decisions": [ENTRY]}).replace("base", "b\0se"), "decisions"),
        (json.dumps({"version": 1, "decisions": [ENTRY] * 2}).replace("[", "", 1), "decisions"),
        # Records whose format name is lost.
        (contract("delegated-review.json", "decisions", "authored").decode().partition('"excerpts"')[0], "review"),
        ('{"attestation":"I","card_key":"c","check_input_sha256s":["0"],"decision":"acc', "review"),
        ('{"version": "1.0", "decisions": [{"id": "ADR-1"}]}', None),
        ('{"version": 1, "decisions": [{"id": "ADR-1"}]}', None),
        ('{"decisions": ["adopt"], "version": 1}', None),
        ('{"version": 1, "decisions": {"ADR-1": {"status": "accepted"}}}', None),
        ('{"decision_id": "D-1", "created_at": "2026-01-01", "author": "A"}', None),
    ],
)
def test_decision_files_differ_from_similar_files_of_other_programs(
    tmp_path: Path, text: str, kind: str | None
) -> None:
    (tmp_path / "x").write_text(text)
    assert state_kind(tmp_path / "x") == kind


@pytest.mark.parametrize("name", ["checkpoint", "nominal-checkpoint"])
def test_the_order_of_keys_does_not_change_the_kind_of_a_checkpoint(tmp_path: Path, name: str) -> None:
    value = json.loads(STATE[name][1](tmp_path))
    (tmp_path / "x").write_text(json.dumps({"note_family": value["note_family"]} | value))
    assert state_kind(tmp_path / "x") == name


def test_a_review_by_a_person_survives_every_output(tmp_path: Path) -> None:
    output, _, (card, *_) = offline_run(tmp_path)
    run = output / "run"
    shown = packet(run, card)
    evidence = evidence_file(tmp_path / "evidence.json", shown)
    code, shown_text = invoke(
        *review(run, card, shown["reviewed_sha256"], evidence, "--decision", "accepted", "--attest-human-review")
    )
    assert code == 0, shown_text
    reviewed = states(run)
    assert reviewed[card["note_id"], card["card_key"]][0] == "accepted"
    words = tmp_path / "words.csv"
    words.write_text("Latein,Deutsch\namāre,lieben\n")
    (artifact,) = (run / "artifacts").glob("human-review-provenance.*.json")
    (stage,) = (run / "stages").glob("human-review-provenance.*.json")
    copy = tmp_path / "copy.json"
    shutil.copy(artifact, copy)
    before = tree(tmp_path)
    new = [run / folder / "new.csv" for folder in ("decisions", "stages", "artifacts", "analyses", "selection")]
    for target in (artifact, stage, copy, run / "run.json", *new):
        code, message = invoke("split", "--input", words, "--source-field", "Latein", "--output", target)
        assert code == 2 and target.name in message, message
    assert tree(tmp_path) == before and states(run) == reviewed
    # With a backup of this file the review counts again, so it must outlive the damage.
    (run / "run.json").write_text("{")
    assert invoke("split", "--input", words, "--source-field", "Latein", "--output", stage)[0] == 2


def test_a_history_of_curated_approvals_is_a_review_record(tmp_path: Path) -> None:
    approval = make_approval(
        supersedes=(),
        source_scope="s",
        item_key="i",
        subject="rule",
        subject_key="i",
        language="de",
        fingerprint="0" * 64,
        decision="rejected",
        reviewer="R",
        reason="checked",
        reviewed_at="2026-01-01T00:00:00Z",
    )
    path = tmp_path / "history"
    path.write_bytes(canonical((approval,)))
    assert state_kind(path) == "review"


def test_the_notes_of_a_large_journal_do_not_hide_what_it_is(tmp_path: Path) -> None:
    state = json.loads(journal(tmp_path))
    (anchor, *_) = state["anchors"].values()
    state["anchors"] = {f"{index:064}": anchor for index in range(1000)}
    path = tmp_path / "large"
    path.write_text(json.dumps(state, sort_keys=True))
    assert path.read_text().index("latinitas-observed-baseline") > 1024 * 1024
    assert state_kind(path) == "managed"
    # Nor does one long field, for example with an embedded image.
    path.write_text(json.dumps({"anchors": {"0": anchor | {"fields": {"Front": "x" * 1024 * 1024}}}}, sort_keys=True))
    assert state_kind(path) == "managed"


def test_ordinary_files_are_never_taken_for_state(tmp_path: Path) -> None:
    ordinary = [
        *(p for p in CONTRACTS.iterdir() if p.name not in ("claim-archive.json", "claim-decisions.json")),
        *(
            p
            for p in GOLDENS.rglob("*")
            if p.is_file() and not re.search(r"claims|checkpoint|manifest|latinitas", p.name)
        ),
        *(ROOT / "tests/fixtures/corpus").rglob("*.json*"),
        *(ROOT / "docs/examples").glob("*[a-z].json"),
        ROOT / "docs/examples/deck.csv",
    ]
    identity = ROOT / "docs/examples/deck.csv.latinitas.json"
    assert len(ordinary) > 100 and {p.name for p in ordinary if state_kind(p)} <= {identity.name}
    for text in ("", "{", "[", "[1]", "{{c1::amō}},x\n", '["a","{"]', "[[[", '{"decisions": "none", "a": {"b": {', "}"):
        (tmp_path / "x").write_text(text)
        assert state_kind(tmp_path / "x") is None, text


@pytest.mark.parametrize("start", [b"ID,Latein\n", b"PK\x03\x04", b'{"text":"', b'{"rows":[{"a":1},'])
def test_a_large_file_is_never_read_completely(tmp_path: Path, start: bytes) -> None:
    large = tmp_path / "large"
    large.write_bytes(start)
    # Sparse, so only reading it would need the memory.
    os.truncate(large, 64 * 1024**3)
    assert state_kind(large) is None


def test_a_long_text_with_quotes_is_recognized_quickly(tmp_path: Path) -> None:
    path = tmp_path / "earlier.json"
    path.write_text(json.dumps({"html": '<a class="x">amō</a>' * 50_000}))
    started = time.process_time()
    assert state_kind(path) is None
    # It takes milliseconds, but minutes if the search starts again at every quote.
    assert time.process_time() - started < 5


PLACES = {
    "own-decisions.json": "recordeddecisions",
    "link.csv": "recordeddecisions",
    "sub/../own-decisions.json": "recordeddecisions",
    "store/mandates/new.csv": "mandates",
    "store/REVOCATIONS/new.csv": "mandates",
    "mandates-link/new.csv": "mandates",
    ".Latinitas/Delegation/new.csv": "mandates",
    f"run/decisions/{'0a' * 32}/new.csv": "reviews",
    "course.jsonl.Latinitas-Review/new.csv": "reviews",
    "Curated-History/new.csv": "reviews",
    "run/selection/index.json": "reviews",
    "curated/selection/index.json": "reviews",
    "other.csv.CLAIMS.json": "ownfiles",
    f"other.csv.claims.json.{'0A' * 32}.json": "ownfiles",
    "other.csv.latinitas-cards.json": "ownfiles",
    "other.csv.Latinitas-Nominal-Cards.json.lock": "ownfiles",
    "other.csv.latinitas.json": "ownfiles",
    "dangling.csv": "ownfiles",
    "folder-link": "mandates",
    "decisions-link": "reviews",
}


@pytest.mark.parametrize("command", WRITERS, ids=lambda command: "-".join(command[:2]) + f"-{command.index(OUT)}")
def test_no_command_replaces_state_or_writes_among_it(deck: Path, command: tuple[str, ...]) -> None:
    folders = {"--delegation", "--run"} if command[:2] != ("pipeline", "adapt") else {"--output"}
    takes_folder = command[command.index(OUT) - 1] in folders
    for folder in ("store/mandates", ".Latinitas/Delegation", f"run/decisions/{'0a' * 32}", "sub"):
        (deck / folder).mkdir(parents=True)
    (deck / "course.jsonl.Latinitas-Review").mkdir()
    (deck / "run/selection").mkdir()
    (deck / "curated/curated-history").mkdir(parents=True)
    (deck / "run/run.json").write_text('{"format":"latinitas-grammar-run"}')
    (deck / "store/mandates" / MANDATE).write_text("{")
    (deck / "own-decisions.json").write_bytes((CONTRACTS / "claim-decisions.json").read_bytes())
    (deck / "link.csv").symlink_to("own-decisions.json")
    (deck / "mandates-link").symlink_to("store/mandates")
    (deck / "dangling.csv").symlink_to("other.csv.claims.json")
    (deck / "folder-link").symlink_to("store/mandates")
    (deck / "decisions-link").symlink_to(f"run/decisions/{'0a' * 32}")
    before = tree(deck)
    # One target for each part of the rule; the other paths need only one command.
    everywhere = ("link.csv", "mandates-link/new.csv", "other.csv.CLAIMS.json")
    for target, reason in PLACES.items():
        if command[0] != "split" and target not in everywhere:
            continue
        if takes_folder and target == "link.csv":
            continue
        path = deck / target if target == "link.csv" else target
        code, shown = invoke(*(path if part == OUT else part for part in command))
        # Some commands refuse every existing file before they look at it.
        known = reason in shown or "exists" in shown
        assert code not in (0, 70) and known and tree(deck) == before, (target, code, shown)


def test_new_folders_and_mandate_directories_stay_out_of_the_places_of_state(deck: Path) -> None:
    (deck / "scope.json").write_bytes(contract("delegated-review.json", "mandate", "scope"))
    named = ("--project", "p", "--commissioned-by", "c", "--reference", "r", "--scope", "scope.json")
    create = ("delegation", "create", *named, "--confirm-statement", "--json", "--delegation")
    code, shown = invoke(*create, ".latinitas/delegation")
    assert code == 0, shown
    mandate = next((deck / ".latinitas/delegation/mandates").iterdir()).stem
    assert invoke(*create, "work")[0] == 0
    before = tree(deck)
    revoke = ("delegation", "revoke", mandate, "--revoked-by", "c", "--reason", "r", "--delegation")
    adapt = ("pipeline", "adapt", "--profile", IN, "--objectives", IN, "--kind", "phrase-inputs", "--output")
    for target, reason in {
        ".latinitas/delegation/mandates/x.json": "mandates",
        "work/mandates/x.json": "mandates",
        "work/revocations/x.json": "mandates",
        "deck.jsonl.latinitas-review": "reviews",
        "deck.csv.claims.json": "ownfiles",
        "deck.csv.claims.json/folder": "ownfiles",
        "deck.csv.latinitas.json": "ownfiles",
    }.items():
        for command in (create, revoke, adapt):
            code, shown = invoke(*command, target)
            assert code in (1, 2) and reason in shown and tree(deck) == before, (command[:2], target, shown)
    # A directory that is there already is continued, wherever it lies.
    (deck / "work").rename(deck / "old.claims.json")
    assert invoke(*create, "old.claims.json")[0] == 0
    assert invoke(*revoke, ".latinitas/delegation")[0] == 0


def test_profile_commands_check_every_output_before_they_read_the_deck(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")])
    kept = tmp_path / "kept.csv"
    kept.write_bytes((CONTRACTS / "claim-decisions.json").read_bytes())
    source.write_bytes(b"\xff not a deck")
    before = tree(tmp_path)
    common = ("--input", source, "--profile", saved)
    for command in (
        ("preview", *common, "--report-csv", kept),
        ("preview", *common, "--json", "--report-csv", kept),
        ("generate", *common, "--output", kept),
        ("generate", *common, "--output", tmp_path / "a.csv", "--nominal-output", kept),
        *(
            ("generate", *common, "--output", tmp_path / "a.csv", "--approve-fresh-nominal-import", option, kept)
            for option in ("--manifest", "--checkpoint", "--nominal-checkpoint")
        ),
    ):
        code, shown = invoke(*command)
        assert code == 2 and "recordeddecisions" in shown and "kept.csv" in shown, shown
        if "--json" in command:
            assert json.loads(shown)["status"] == "error"
    for command in (
        ("claims", "export-review", source, "--profile", saved, "--out", kept),
        ("annotations", "segment", source, "--output", kept),
    ):
        code, shown = invoke(*command)
        assert code in (1, 3) and "recordeddecisions" in shown and "kept.csv" in shown, shown
    # A folder as corpus is still a wrong input, not an internal failure.
    assert invoke("annotations", "segment", ".")[0] == 3
    # Without the option, the nominal CSV gets a name beside the output.
    for other, reason in ((source.name.upper(), "lettercase"), ("a.nominal.csv.CLAIMS.json", "ownfiles")):
        code, shown = invoke("generate", *common, "--output", tmp_path / other)
        assert code == 2 and reason in shown and other in shown, shown
    kept.rename(tmp_path / "a.nominal.csv")
    assert "a.nominal.csv" in invoke("generate", *common, "--output", tmp_path / "a.csv")[1]
    # Options refuse a file that cannot be read, but this name comes from no option.
    (tmp_path / "a.nominal.csv").chmod(0o200)
    assert "cannotberead" in invoke("generate", *common, "--output", tmp_path / "a.csv")[1]
    (tmp_path / "a.nominal.csv").chmod(0o600)
    (tmp_path / "a.nominal.csv").rename(kept)
    assert tree(tmp_path) == before


@pytest.mark.parametrize("option", ["--manifest", "--checkpoint", "--nominal-checkpoint"])
def test_an_option_for_one_kind_of_state_never_replaces_another(tmp_path: Path, option: str) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")])
    own = tmp_path / "own.json"
    kinds = {"--manifest": "identity", "--checkpoint": "checkpoint", "--nominal-checkpoint": "nominal-checkpoint"}
    approved = ("--approve-scope", "--approve-fresh-import", "--approve-fresh-nominal-import")
    common = ("generate", "--input", source, "--profile", saved, "--output", tmp_path / "out.csv")
    # The scope is known, so that only the kind of the named file can stop the export.
    assert invoke(*common, *approved)[0] == 0
    identity = Path(f"{source}.latinitas.json")
    for name, (_, content) in STATE.items():
        if name == kinds[option]:
            continue
        own.write_bytes(content(tmp_path))
        invoke(*common, *approved, option, own)
        assert own.read_bytes() == content(tmp_path), name
    # A damaged file is known by its name.
    damaged = tmp_path / "other.csv.claims.json"
    damaged.write_text("damaged")
    missing = tmp_path / "missing.csv.claims.json"
    for named in (damaged, missing):
        code, shown = invoke(*common, *approved, option, named)
        # An existing nominal checkpoint that does not fit only holds back its own CSV.
        assert code == (0 if named == damaged and option == "--nominal-checkpoint" else 2), shown
        assert f"{named.name}hasanamethatisreservedforthistool'sownfiles" in shown, shown
    assert damaged.read_text() == "damaged" and not missing.exists()
    if option != "--manifest":
        # Its own kind is continued, also under a name of its own.
        suffix = {"--checkpoint": ".latinitas-cards.json", "--nominal-checkpoint": ".latinitas-nominal-cards.json"}
        shutil.copy(f"{source}{suffix[option]}", own)
        own.write_bytes(own.read_bytes().replace(b'"export-sha256:', b'"earlier-sha256:'))
        assert identity.exists() and invoke(*common, option, own)[0] == 0
        assert b"earlier-sha256" not in own.read_bytes()


@pytest.mark.parametrize(
    "option, reason",
    [("--checkpoint", "checkpoint_scope_mismatch"), ("--nominal-checkpoint", "notanominalcheckpoint")],
)
def test_a_wrong_checkpoint_stops_an_export_before_it_reads_the_deck(tmp_path: Path, option: str, reason: str) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")])
    fresh = ("--approve-fresh-import", "--approve-fresh-nominal-import")
    common = ("generate", "--input", source, "--profile", saved, "--output", tmp_path / "out.csv", *fresh)
    assert invoke(*common, "--approve-scope")[0] == 0
    wrong = tmp_path / "wrong.json"
    decisions = CONTRACTS / "claim-decisions.json"
    shutil.copy(decisions if option == "--checkpoint" else f"{source}.latinitas-cards.json", wrong)
    source.write_bytes(b"\xff not a deck")
    before = tree(tmp_path)
    code, shown = invoke(*common, option, wrong)
    assert code == 2 and reason in shown and "wrong.json" in shown and tree(tmp_path) == before, shown


def test_a_wrong_nominal_checkpoint_without_approval_withholds_only_the_nominal_csv(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")])
    output, wrong = tmp_path / "out.csv", tmp_path / "wrong.json"
    common = ("generate", "--input", source, "--profile", saved, "--output", output)
    assert invoke(*common, "--approve-scope", "--approve-fresh-nominal-import")[0] == 0
    shutil.copy(f"{source}.latinitas-cards.json", wrong)
    kept, verbs = wrong.read_bytes(), output.read_bytes()
    decisions, own = tmp_path / "decisions.json", Path(f"{source}.claims.json")
    shutil.copy(CONTRACTS / "claim-decisions.json", decisions)
    for target, reason in (
        (wrong, "isaverbcheckpoint"),
        (decisions, "isafilewithrecordeddecisions"),
        (tmp_path / "missing.csv.claims.json", "reservedforthistool'sownfiles"),
    ):
        output.unlink()
        own.unlink(missing_ok=True)
        if target == decisions:
            # Without a decision file of its own, the run would stop, because these could be the missing ones.
            assert invoke(*common, "--nominal-checkpoint", target)[0] == 2 and not output.exists()
            own.write_text('{"version": 1, "decisions": []}')
        code, shown = invoke(*common, "--nominal-checkpoint", target)
        assert code == 0 and "Nominaloutput:withheld" in shown and output.read_bytes() == verbs, shown
        # No approval can help, so none is offered.
        told = shown.partition("Nominaloutput:withheld")[2]
        assert reason in told and "nameanotherfile" in told and "approve" not in told, told
        assert reason in invoke("preview", *common[1:5], "--nominal-checkpoint", target)[1]
    assert wrong.read_bytes() == kept and not target.exists()
    # Two swapped files are still distinct.
    default = Path(f"{source}.latinitas-nominal-cards.json")
    default.rename(tmp_path / "nominal.json")
    shutil.copy(wrong, default)
    assert invoke(*common, "--checkpoint", default, "--nominal-checkpoint", tmp_path / "nominal.json")[0] == 0


def test_setup_saves_no_profile_where_state_is_read_but_reads_and_continues_one(deck: Path) -> None:
    (deck / IN).write_text('Latein,Deutsch,Formen\namāre,lieben,"amāre, amō, amāvī, amātum"\n')
    streams = deck / "profile.json.streams"
    (streams / "folder").mkdir(parents=True)
    setup = ("setup", "--input", IN, "--non-interactive", "--confirm", "--profile")
    before = tree(deck)
    for target in (streams / "new.json", streams / "folder/new.json", deck / "new.csv.latinitas.json"):
        code, shown = invoke(*setup, target, "--json")
        assert code == 2 and target.name in json.loads(shown)["message"] and tree(deck) == before
    assert invoke(*setup, "own.json")[0] == 0
    for target in (streams / "folder/old.json", deck / "old.latinitas.json"):
        shutil.copy("own.json", target)
        assert invoke(*setup, target)[0] == 0
    # Only the second place is one to write to: streams of a profile lie beside it.
    assert invoke(*setup, streams / "folder/old.json", "--reconfigure", "--target-deck", "New")[0] == 2
    assert invoke(*setup, deck / "old.latinitas.json", "--reconfigure", "--target-deck", "New")[0] == 0
    assert "New" in (deck / "old.latinitas.json").read_text() and "New" not in (streams / "folder/old.json").read_text()


def test_a_refused_path_cannot_control_the_terminal(deck: Path) -> None:
    parsing = ParsingInput(
        profile=DeckProfile.default(note_type="Latin", lexical_entry_field="Lemma", principal_parts_field="Forms"),
        cases=(),
    )
    (deck / "cases.json").write_text(parsing.model_dump_json())
    target = "a\x1b[2J\nb.claims.json"
    for command in (
        ("form-parsing", "export", "cases.json", target, "--approve-fresh-import"),
        ("terminology", "upgrade", IN, target),
    ):
        result = CliRunner().invoke(app, command)
        assert result.exit_code == 2 and "\x1b[2J" not in result.output, result.output
        assert "a\\x1b[2J\\x0ab" in re.sub(r"[│\s]", "", click.unstyle(result.output))


def test_ordinary_outputs_are_still_replaced(deck: Path) -> None:
    (deck / "latin.streams/first").mkdir(parents=True)
    (deck / "mandates").mkdir()
    (deck / "selection").mkdir()
    (deck / f"decisions/{'0a' * 32}").mkdir(parents=True)
    # `corpus-cards select` can leave these beside a selection with this name.
    (deck / "mine").mkdir()
    (deck / "mine/selection.lock").touch()
    (deck / "mine/run.json").touch()
    for target in (
        "out.csv",
        "latin.streams/first/out.csv",
        "mandates/out.csv",
        "selection/out.csv",
        "mine/selection",
        f"decisions/{'0a' * 32}/out.csv",
        "deck.claims.json.csv",
        "a.json",
    ):
        (deck / target).write_text('{"an earlier": "output"}')
        assert split(target)[0] == 0
        first = (deck / target).read_bytes()
        assert split(target)[0] == 0 and (deck / target).read_bytes() == first and first.startswith(b"Latein")
