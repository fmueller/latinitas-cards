"""Source streams: one checkpoint and one decision file for several exports of a collection.

The tables and shapes come from the approved v0.5.1 examples.
"""

import errno
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import click
import pytest
from nominal_cards_test import BY_FIELD, write_deck
from nominal_cards_test import profile as nominal_profile
from skip_report_test import ALL_ON, GUID, NOMINAL, Note, package, profile
from typer.testing import CliRunner
from verb_parsing_test import label, record

from latinitas_cards import interaction
from latinitas_cards.checkpoint import NOMINAL_CHECKPOINT, VERB_CHECKPOINT, PriorExportCheckpoint
from latinitas_cards.claim_sidecar import parse_sidecar
from latinitas_cards.cli import app
from latinitas_cards.commands import principal_parts
from latinitas_cards.profile import DeckProfile, load_profile
from latinitas_cards.source_streams import (
    Pending,
    StreamError,
    StreamRecord,
    file_lock,
    identity_config_sha256,
    leads_to_streams,
    write_files,
)
from latinitas_cards.stream_confirmation import Choices, decide_choices, make_plan

CORPUS = Path(__file__).resolve().parents[1] / "fixtures/corpus/wsl-three.corpus.jsonl"
CONTRACT = Path(__file__).resolve().parents[2] / "docs/examples/v0.5.1-contracts"
EXAMPLE: dict[str, Any] = json.loads((CONTRACT / "source-stream.json").read_text())
KINDS = ("checkpoint", "nominal-checkpoint", "claims")
SUFFIX = {
    "checkpoint": ".latinitas-cards.json",
    "nominal-checkpoint": ".latinitas-nominal-cards.json",
    "claims": ".claims.json",
}
SAID = ("--confirmed-by", "Synthetic Learner", "--confirm")
AMARE: Note = ("g1", "Verb", "amāre", "amāre, amō, amāvī, amātum")
DARE: Note = ("g2", "Verb", "dare", "dare, dō, dedī, datum")
MONERE: Note = ("g3", "Verb", "monēre", "monēre, moneō, monuī, monitum")
INSULA: Note = ("g4", "Substantiv", "īnsula", "īnsula, īnsulae f.")
MONERE_CHANGED: Note = ("g3", "Verb", "monēre", "monēre, moneō, monuī, monitus")


def cli(*arguments: object, exit_code: int = 0) -> str:
    # A printed command starts with the name of the program.
    given = [str(argument) for argument in arguments]
    result = CliRunner().invoke(app, given[1:] if given[0] == "latinitas-cards" else given)
    assert result.exit_code == exit_code, result.output + repr(result.exception)
    return click.unstyle(result.output)


def deck(
    folder: Path, name: str, notes: Sequence[Note] = (AMARE, DARE, MONERE), saved: DeckProfile | None = None
) -> Path:
    source, _ = package(folder, notes, saved)
    return source.rename(folder / name)


def generate(source: Path, *options: object, exit_code: int = 0, saved: str = "profile.json") -> str:
    output = source.with_name("out.csv")
    arguments = ("--input", source, "--profile", source.with_name(saved), "--output", output)
    return cli("generate", *arguments, *options, exit_code=exit_code)


def confirm(source: Path, *options: object, exit_code: int = 0, saved: str = "profile.json") -> str:
    arguments = ("--input", source, "--profile", source.with_name(saved))
    return cli("streams", "confirm", *arguments, *SAID, *options, exit_code=exit_code)


def adjacent(source: Path, kind: str) -> Path:
    return Path(f"{source}{SUFFIX[kind]}")


def stream_directory(folder: Path) -> Path:
    (found,) = [p for p in (folder / "profile.json.streams").iterdir() if p.is_dir() and not p.name.startswith(".")]
    return found


def files(folder: Path) -> dict[str, bytes]:
    """Every file that holds something, and every link that leads nowhere; locks are always empty."""
    found = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    dead = (p for p in folder.rglob("*") if p.is_symlink() and not p.exists())
    found |= {str(p.relative_to(folder)): os.fsencode(p.readlink()) for p in dead}
    return {name: data for name, data in found.items() if not name.endswith(".lock")}


def commands(shown: str) -> list[list[str]]:
    """The arguments of every ``streams`` command that a message prints, which start with ``confirm`` or ``recover``."""
    return [shlex.split(part.partition("`")[0]) for part in shown.split("`latinitas-cards streams ")[1:]]


def follow(command: Sequence[str], *more: object, **names: object) -> str:
    """Run a printed command, with a value for each word that stands for a name or a file."""
    return cli("streams", *(names.get(part, part) for part in command), *more, *SAID)


def ready(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line.split(",")[0] for line in lines if not line.startswith("#")}


@pytest.fixture
def adopted(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Export A with an accepted PPP and a rejection, and export B confirmed for the same stream."""
    a = deck(tmp_path, "collection-A.apkg")
    record(a, tmp_path / "profile.json", {"amātum": "accepted", "dedī": "withheld", "monitum": "accepted"})
    generate(a, "--approve-fresh-import")
    confirm(a, "--new", "Schule", "--adopt-state")
    b = deck(tmp_path, "collection-B.apkg", (AMARE, DARE, MONERE_CHANGED))
    confirm(b, "--continue", "Schule")
    return a, b, stream_directory(tmp_path)


def test_a_renamed_export_keeps_the_checkpoint_and_every_valid_decision(tmp_path: Path) -> None:
    a = deck(tmp_path, "collection-A.apkg")
    saved = tmp_path / "profile.json"
    record(a, saved, {"amātum": "accepted", "dedī": "withheld", "monitum": "accepted"})
    generate(a, "--approve-fresh-import")
    before = {kind: adjacent(a, kind).read_bytes() for kind in ("checkpoint", "claims")}
    cards_of_a = json.loads(before["checkpoint"])["objects"]
    confirm(a, "--new", "Schule", "--adopt-state")
    b = deck(tmp_path, "collection-B.apkg", (AMARE, DARE, MONERE_CHANGED))

    # Equal GUIDs are no proof, so nothing runs before the learner has confirmed the file.
    assert "source_stream_unconfirmed" in generate(b, "--approve-fresh-import", exit_code=2)
    assert "source_stream_unconfirmed" in cli("claims", "list", b, "--profile", saved, "--json", exit_code=1)
    shown = confirm(b, "--continue", "Schule")
    assert "3 shared, 0 missing, 1 changed" in shown

    generate(b)
    stream = stream_directory(tmp_path)
    after = json.loads((stream / "checkpoint.json").read_text())
    assert after["source_stream"] == stream.name
    kept = {o["latinitas_id"]: o["card_keys"] for o in after["objects"]}
    assert {o["latinitas_id"] for o in cards_of_a} == set(kept)
    # monēre lost its PPP cards with the changed form, so its whole row waits; the other two are exported.
    assert len(ready(tmp_path / "out.csv")) == 2
    listed = json.loads(cli("claims", "list", b, "--profile", saved, "--json"))
    state = {(c["form"], c["kind"]): c["review_status"] for c in listed["claims"]}
    assert state["amātum", "label"] == "accepted" and state["dedī", "label"] == "withheld"
    assert state["monitus", "label"] == "open" and [d["code"] for d in listed["diagnostics"]] == ["stale"]

    record(b, saved, {"monitus": "accepted"})
    generate(b)
    assert len(ready(tmp_path / "out.csv")) == 3
    assert {k: adjacent(a, k).read_bytes() for k in before} == before
    assert not any(adjacent(b, kind).exists() for kind in KINDS)
    # Export A still belongs to the stream too.
    generate(a)


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checkpoint(scope: str, mark: str, *, nominal: bool = False, stream: str | None = None) -> bytes:
    layout = NOMINAL_CHECKPOINT if nominal else VERB_CHECKPOINT
    made = PriorExportCheckpoint.scoped(
        source_scope=scope, layout=layout, export_fingerprint=mark, source_stream=stream
    )
    return made.to_json().encode()


def _claims(mark: str) -> bytes:
    return b'{"version": 1, "decisions": []}' + b" " * int(mark[0], 16)


class _Case:
    """One compact case of the contract as real files; placeholder hashes become those of real content."""

    def __init__(self, folder: Path, case: dict[str, Any]) -> None:
        self.case, self.folder = case, folder
        self.kind = "nominal-checkpoint" if case.get("family") == "nominal" else "checkpoint"
        scope = case["input_scope"]
        self.csv = scope != "global"
        nominal = BY_FIELD if self.csv else NOMINAL
        if self.csv:
            self.input, made = write_deck(folder, [("amāre, amō, amāvī, amātum", "Verb")])
            if scope is not None:
                generate(self.input, "--approve-scope", "--approve-fresh-nominal-import")
                for kind in KINDS:
                    adjacent(self.input, kind).unlink(missing_ok=True)
        else:
            self.input = deck(folder, "deck.apkg", (AMARE,), profile(**GUID, nominal=nominal))
            made = folder / "profile.json"
        self.scope = (
            json.loads(Path(f"{self.input}.latinitas.json").read_text())["source_scope"]
            if scope and self.csv
            else scope
        )
        config = identity_config_sha256(load_profile(made))
        self.saved = made.rename(folder / "work.json").rename(folder / case["profile"])
        for item in case["streams"]:
            self._stream(item, config if item["identity_config"] == case["identity_config"] else "f" * 64)
            if item.get("profile_exists", True) and item["profile"] != case["profile"]:
                shutil.copy(self.saved, folder / item["profile"])
        if "checkpoint_option" in case and not case.get("option_absent"):
            named = self._scope(case.get("option_scope", case["input_scope"]))
            (folder / "elsewhere.json").write_bytes(_checkpoint(named, "dd", stream=case.get("option_stream")))
        for key, kind in (("legacy_checkpoint", self.kind), ("adjacent_claims", "claims")):
            if key in case:
                adjacent(self.input, kind).write_bytes(self._content(kind, case[key]))

    def _scope(self, scope: str) -> str:
        return self.scope if scope == self.case["input_scope"] else scope

    def _content(self, kind: str, mark: str, stream: str | None = None) -> bytes:
        if mark == "corrupt":
            return b"{"
        if kind == "claims":
            return _claims(mark)
        scope = "elsewhere" if mark == "incompatible" else str(self.scope)
        return _checkpoint(scope, mark, nominal=kind != "checkpoint", stream=stream)

    def _stream(self, item: dict[str, Any], config: str) -> None:
        directory = self.folder / f"{item['profile']}.streams" / item["stream_id"]
        directory.mkdir(parents=True)
        known = {self.case["input_sha256"]: _hash(self.input)}
        listed = [
            {"name": "old", "sha256": hashlib.sha256(self._content(kind, mark)).hexdigest(), "kind": kind}
            for mark in item["migrated"]
            for kind in KINDS
        ]
        value = {
            **EXAMPLE["stream"],
            "stream_id": item["stream_id"],
            "source_scope": self._scope(item["source_scope"]),
            "identity_config_sha256": config,
            "sources": [
                {"sha256": known.get(s, s), "name": "x.apkg", "confirmed_at": "2026-12-23T12:00:00Z"}
                for s in item["sources"]
            ],
            "migrated_from": [{**entry, "disposition": "adopted"} for entry in listed],
            "holds": item.get("holds", [self.kind] if item["checkpoint"] else []),
        }
        corrupt = item.get("unreadable") or self.case.get("stream_record") == "corrupt"
        (directory / "stream.json").write_text("{" if corrupt else json.dumps(value))
        for kind, mark in ((self.kind, item["checkpoint"]), ("claims", item.get("claims"))):
            if mark:
                (directory / f"{kind}.json").write_bytes(self._content(kind, mark))
        if self.case.get("pending"):
            (directory / "pending.json").write_text(json.dumps(EXAMPLE["pending"]))

    def run(self) -> tuple[int, str]:
        case, options = self.case, []
        if case.get("approve_fresh_import"):
            options.append("--approve-fresh-nominal-import" if case.get("family") else "--approve-fresh-import")
        if case.get("family"):
            options.append("--approve-fresh-import")
        if "checkpoint_option" in case:
            options += [f"--{self.kind}", str(self.folder / "elsewhere.json")]
        arguments = ["--input", self.input, "--profile", self.saved, "--output", self.folder / "new.csv", *options]
        result = CliRunner().invoke(app, ["generate", *map(str, arguments)])
        return result.exit_code, result.output


@pytest.mark.parametrize("case", EXAMPLE["cases"], ids=lambda case: case["name"])
def test_the_approved_table_decides_which_checkpoint_counts(case: dict[str, Any], tmp_path: Path) -> None:
    prepared = _Case(tmp_path, case)
    before = files(tmp_path)
    code, output = prepared.run()
    changed = {name for name, data in files(tmp_path).items() if before.get(name) != data}
    expect, stream = case["expect"], case["streams"][0]["stream_id"] if case["streams"] else ""
    own = f"{case['profile']}.streams/{stream}/{prepared.kind}.json"
    beside = f"{prepared.input.name}{SUFFIX[prepared.kind]}"
    written = {
        "stable": own,
        "fresh": own,
        "legacy": beside,
        "explicit": "elsewhere.json",
    }
    if expect in written:
        assert code == 0, output
        assert written[expect] in changed
        assert {own, beside, "elsewhere.json"} & changed == {written[expect]}
    elif expect == "scope_approval":
        assert code == 2 and "scope" in output and "source_stream" not in output and not changed
    elif expect == "missing":
        assert code == 2 and "--approve-fresh-import" in output and not changed
    elif prepared.kind == "nominal-checkpoint":
        # Only the nominal CSV waits, as without a stream, and its approval does not override the refusal.
        assert code == 0 and expect in output and own not in changed and beside not in changed
        assert "new.nominal.csv" not in changed and "new.csv" in changed
    else:
        assert code == 2 and expect in output and not changed


@pytest.mark.parametrize("case", EXAMPLE["state_cases"], ids=lambda case: case["name"])
def test_the_choice_of_state_follows_the_approved_cases(case: dict[str, Any]) -> None:
    actions: dict[str | None, Any] = {"adopt": "adopted", "replace": "replaced", "ignore": "ignored", None: None}
    found = {kind: f["adjacent"] for kind, f in case["files"].items()}
    stored = {kind: f["stream"] for kind, f in case["files"].items() if f["stream"]}
    listed: Any = {(kind, sha) for kind in KINDS for sha in case["migrated"]}
    choices = Choices(actions[case["option"]], {k: actions[a] for k, a in case.get("named", {}).items()})
    if "breaks" in case:
        with pytest.raises(StreamError) as refusal:
            decide_choices(found, stored, listed, choices)
        assert refusal.value.code == case["breaks"]
    else:
        assert decide_choices(found, stored, listed, choices) == case["effect"]


@pytest.mark.parametrize("case", EXAMPLE["new_stream_cases"], ids=lambda case: case["name"])
def test_a_new_stream_follows_the_approved_cases(case: dict[str, Any], tmp_path: Path) -> None:
    full = {
        **case,
        "input_sha256": case["input"],
        "input_scope": "csv-scope" if case["input"] == "csv-scope" else "global",
        "profile": "profile.json" if case["streams"][0].get("profile_exists", True) else "renamed.json",
        "identity_config": EXAMPLE["stream"]["identity_config_sha256"],
    }
    prepared = _Case(tmp_path, full)
    before = files(tmp_path)
    options = ["--new", "Another", *(["--separate-collection"] if case.get("separate") else [])]
    output = confirm(prepared.input, *options, exit_code=1 if "breaks" in case else 0, saved=full["profile"])
    if "breaks" in case:
        assert case["breaks"] in output and files(tmp_path) == before
    else:
        assert len(files(tmp_path)) == len(before) + 1 and before.items() <= files(tmp_path).items()


def test_the_approved_shapes_are_read_and_written_unchanged() -> None:
    assert json.loads(StreamRecord.model_validate_json(json.dumps(EXAMPLE["stream"])).to_json()) == EXAMPLE["stream"]
    assert json.loads(Pending.model_validate_json(json.dumps(EXAMPLE["pending"])).to_json()) == EXAMPLE["pending"]
    assert PriorExportCheckpoint.from_mapping(EXAMPLE["checkpoint"]).to_mapping() == EXAMPLE["checkpoint"]
    config = {"note_type": "Vokabel", "source_identity": {"field": None, "strategy": "note_guid"}}
    saved = profile(**{**GUID, "note_type": config["note_type"]})
    assert identity_config_sha256(saved) == EXAMPLE["stream"]["identity_config_sha256"]


# An interruption -------------------------------------------------------------------------------------

_STEPS = ("replace", "unlink", "rename", "link", "symlink", "fsync", "mkdir")
# A child needs about a second. It can deadlock, because other tests can leave threads in this process.
_CHILD_LIMIT_SECONDS = 60.0


def _killed_after(steps: int, action: Callable[..., object], *arguments: object) -> bool:
    """Call ``action`` in a child process that is killed before its n-th change of the file system."""
    child = os.fork()
    if child == 0:
        left = [steps]

        def counted(real: Callable[..., Any]) -> Callable[..., Any]:
            def call(*args: Any, **kwargs: Any) -> Any:
                if left[0] == 0:
                    os.kill(os.getpid(), signal.SIGKILL)
                left[0] -= 1
                return real(*args, **kwargs)

            return call

        for name in _STEPS:
            setattr(os, name, counted(getattr(os, name)))
        try:
            action(*arguments)
            os._exit(0)
        finally:
            os._exit(4)
    deadline = time.monotonic() + _CHILD_LIMIT_SECONDS
    while (ended := os.waitpid(child, os.WNOHANG))[0] == 0:
        if time.monotonic() > deadline:
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)
            command = " ".join(map(str, arguments))
            pytest.fail(f"The child process hung for {_CHILD_LIMIT_SECONDS:g} s at step {steps} of: {command}")
        time.sleep(0.005)
    status = ended[1]
    if os.WIFSIGNALED(status):
        return True
    assert os.waitstatus_to_exitcode(status) == 0
    return False


def _visible(folder: Path) -> dict[str, bytes]:
    """The files that count; hidden staged files, backups and temporary directories are ignored by every command."""

    def hidden(name: str) -> bool:
        parts = Path(name).parts
        return any(part.startswith(".") for part in parts) or "backup" in parts

    return {name: data for name, data in files(folder).items() if not hidden(name)}


def _without_times(state: dict[str, bytes]) -> dict[str, bytes]:
    return {name: data for name, data in state.items() if not name.endswith("stream.json")} | {
        name: json.dumps(
            {k: v for k, v in json.loads(data).items() if k != "sources"}
            | {"sources": [s["sha256"] for s in json.loads(data)["sources"]]}
        ).encode()
        for name, data in state.items()
        if name.endswith("stream.json")
    }


def _interrupt_everywhere(folder: Path, arguments: Sequence[object]) -> list[str]:
    """Kill a command before every step; says for each whether the files were ``old``, ``new`` or ``recovered``."""
    original, trial = folder / "original", folder / "trial"
    (folder / "work").rename(original)

    def restore(source: Path = original) -> None:
        shutil.rmtree(trial, ignore_errors=True)
        shutil.copytree(source, trial, symlinks=True)

    moved = [str(a).replace(str(folder / "work"), str(trial)) for a in arguments]
    recovery = ("streams", "recover", "--profile", trial / "profile.json", "--name", "Schule")
    restore()
    old = _visible(trial)
    cli(*moved)
    new = _without_times(_visible(trial))
    assert new != _without_times(old)
    seen: list[str] = []
    killed = True
    while killed:
        restore()
        killed = _killed_after(len(seen), cli, *moved)
        now = _visible(trial)
        if (stopped := [name for name in now if name.endswith("pending.json")]) and "recovered" not in seen:
            (source,) = (path for name in ("b.apkg", "source.csv") if (path := trial / name).exists())
            listing = ("claims", "list", source, "--profile", trial / "profile.json")
            assert "stream_incomplete" in cli(*listing, exit_code=1)
        if stopped:
            shutil.rmtree(folder / "half", ignore_errors=True)
            shutil.copytree(trial, folder / "half", symlinks=True)
            cli(*recovery)
            assert _visible(trial) == old
        assert stopped or now == old or _without_times(now) == new
        outcome = "recovered" if stopped else "old" if now == old else "new"
        if outcome != "new" and outcome not in seen:
            # What an interruption leaves behind never blocks the same command.
            cli(*moved)
            assert _without_times(_visible(trial)) == new
        seen.append(outcome)
    # The last half-written state has the most to put back, so its recovery is killed at every step as well.
    step, killed = 0, True
    while killed:
        restore(folder / "half")
        killed = _killed_after(step, cli, *recovery)
        if any(name.endswith("pending.json") for name in _visible(trial)):
            cli(*recovery)
        assert _visible(trial) == old
        step += 1
    assert step > 5
    return seen


def _work(folder: Path) -> Path:
    work = folder / "work"
    work.mkdir()
    return work


def test_a_killed_export_is_all_old_all_new_or_recoverable(tmp_path: Path) -> None:
    work = _work(tmp_path)
    rows = [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")]
    by_row = nominal_profile(source_identity={"strategy": "manifest"})
    source, _ = write_deck(work, rows, by_row)
    approved = ("--approve-allocation", "0", "--approve-allocation", "1")
    generate(source, "--approve-scope", *approved)
    confirm(source, "--new", "Schule", "--adopt-state")
    # A new row changes the identity file, and the first nominal export of the stream changes stream.json.
    write_deck(work, [*rows, ("dare, dō, dedī, datum", "Verb")], by_row)
    arguments = ("--input", source, "--profile", work / "profile.json", "--output", work / "out.csv")
    options = ("--approve-allocation", "2", "--approve-fresh-nominal-import")
    seen = _interrupt_everywhere(tmp_path, ("generate", *arguments, *options))
    assert set(seen) == {"old", "recovered", "new"} and seen.count("recovered") > 12


def test_a_killed_first_decision_is_all_old_all_new_or_recoverable(tmp_path: Path) -> None:
    work = _work(tmp_path)
    source = deck(work, "b.apkg", (AMARE,))
    confirm(source, "--new", "Schule")
    claim = label(source, work / "profile.json", "amātum")["fingerprint"]
    decision = ("--fingerprint", claim, "--status", "accepted", "--reviewer", "R", "--reason", "x")
    seen = _interrupt_everywhere(tmp_path, ("claims", "record", source, "--profile", work / "profile.json", *decision))
    assert set(seen) == {"old", "recovered", "new"}


@pytest.mark.parametrize("new", [True, False], ids=["new", "continue"])
def test_a_killed_confirmation_is_all_old_all_new_or_recoverable(new: bool, tmp_path: Path) -> None:
    work = _work(tmp_path)
    source = deck(work, "b.apkg", (AMARE,))
    generate(source, "--approve-fresh-import")
    record(source, work / "profile.json", {"amātum": "accepted"})
    if not new:
        # Another file started the stream with other state, which the command replaces.
        other = deck(work, "a.apkg", (AMARE, DARE))
        generate(other, "--approve-fresh-import")
        confirm(other, "--new", "Schule", "--adopt-state")
    arguments = ("--input", source, "--profile", work / "profile.json", *SAID)
    options = ("--new", "Schule", "--adopt-state") if new else ("--continue", "Schule", "--replace-state")
    command = ("streams", "confirm", *arguments, *options)
    if new:
        # A new stream appears in one rename, so its ID differs in each run and nothing needs recovery.
        original = work.rename(tmp_path / "original")
        moved = [str(a).replace(str(work), str(tmp_path / "trial")) for a in command]
        step, killed = 0, True
        while killed:
            shutil.rmtree(tmp_path / "trial", ignore_errors=True)
            shutil.copytree(original, tmp_path / "trial")
            killed = _killed_after(step, cli, *moved)
            now = _visible(tmp_path / "trial")
            added = {Path(name).name for name in now.keys() - _visible(original).keys()}
            assert added in (set(), {"stream.json", "checkpoint.json", "claims.json"})
            if not added:
                cli(*moved)
            step += 1
        assert step > 5
    else:
        assert set(_interrupt_everywhere(tmp_path, command)) == {"old", "recovered", "new"}


@pytest.mark.parametrize("damage", ["damaged", "dead link"])
def test_a_killed_removal_of_an_unusable_file_is_all_old_all_new_or_recoverable(damage: str, tmp_path: Path) -> None:
    work = _work(tmp_path)
    source = deck(work, "b.apkg", (AMARE,))
    confirm(source, "--new", "Schule")
    record(source, work / "profile.json", {"amātum": "withheld"})
    own = stream_directory(work) / "claims.json"
    if damage == "damaged":
        own.write_text("{")
    else:
        own.unlink()
        own.symlink_to("gone.json")
    arguments = ("--input", source, "--profile", work / "profile.json", *SAID)
    command = ("streams", "confirm", *arguments, "--continue", "Schule", "--without-state", "claims")
    assert set(_interrupt_everywhere(tmp_path, command)) == {"old", "recovered", "new"}


def test_recovery_puts_a_link_back_and_leaves_a_target_that_returned(tmp_path: Path) -> None:
    work, trial = _work(tmp_path), tmp_path / "trial"
    confirm(deck(work, "b.apkg", (AMARE,)), "--new", "Schule")
    stream = trial / stream_directory(work).relative_to(work)
    own, target = stream / "claims.json", trial / "synced.json"
    recovery = ("streams", "recover", "--profile", trial / "profile.json", "--name", "Schule")
    step, returned = 0, False
    while not own.exists() or own.is_symlink():
        shutil.rmtree(trial, ignore_errors=True)
        shutil.copytree(work, trial)
        own.symlink_to("../../synced.json")
        assert _killed_after(step, write_files, stream, stream.name, "Schule", {own: b"new"})
        step += 1
        if own.is_symlink() and (stream / "pending.json").exists():
            target.write_text("returned")
            cli(*recovery)
            returned = own.is_symlink() and target.read_text() == "returned"
            assert returned
            target.unlink()
    assert returned
    (backup,) = (stream / "backup").iterdir()
    moved = backup.rename(tmp_path / "moved")
    half = shutil.copytree(stream, tmp_path / "half")
    assert f"{own} was a link to a missing file" in cli(*recovery, exit_code=1) and own.read_bytes() == b"new"
    own.rename(tmp_path / "aside")
    own.symlink_to("../../synced.json")
    cli(*recovery)
    assert own.is_symlink() and not (stream / "pending.json").exists()
    shutil.rmtree(stream)
    half.rename(stream)
    moved.rename(backup)
    cli(*recovery)
    assert own.is_symlink() and not target.exists()
    # Nobody chose to give up a file that returns after the command was planned.
    target.write_text("returned")
    with pytest.raises(StreamError, match="stream_changed"):
        write_files(stream, stream.name, "Schule", {own: None})
    assert own.is_symlink() and target.read_text() == "returned"


def test_recovery_changes_nothing_if_another_program_wrote_a_file_meanwhile(
    adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _, b, stream = adopted
    arguments = ("--input", b, "--profile", tmp_path / "profile.json", "--output", tmp_path / "out.csv")
    step = 0
    while not (stream / "pending.json").exists():
        assert _killed_after(step, cli, "generate", *arguments, "--target-deck", "Other")
        step += 1
    recovery = ("streams", "recover", "--profile", tmp_path / "profile.json", "--name", "Schule")
    output, own = tmp_path / "out.csv", (tmp_path / "out.csv").read_bytes()
    output.write_text("written by another program")
    before = files(tmp_path)
    assert "stream_recovery_conflict" in cli(*recovery, exit_code=1) and files(tmp_path) == before
    output.rename(tmp_path / "moved.csv")
    # The missing file comes back from its backup, unless that is damaged.
    (backup,) = [p for p in (stream / "backup").iterdir() if p.read_bytes() == own]
    backup.write_text("damaged")
    assert "stream_recovery_conflict" in cli(*recovery, exit_code=1)
    backup.write_bytes(own)
    cli(*recovery)
    assert output.read_bytes() == own and not (stream / "pending.json").exists()
    generate(b)


def test_recovery_after_a_move_names_the_missing_folder_and_changes_nothing(tmp_path: Path) -> None:
    work, moved = _work(tmp_path), tmp_path / "moved"
    source = deck(work, "b.apkg", (AMARE,))
    generate(source, "--approve-fresh-import")
    confirm(source, "--new", "Schule", "--adopt-state")
    before = _visible(work)
    arguments = ("--input", source, "--profile", work / "profile.json", "--output", work / "out.csv")
    checkpoint = stream_directory(work) / "checkpoint.json"
    recovery = ("streams", "recover", "--profile", work / "profile.json", "--name", "Schule")
    step, old = 0, checkpoint.read_bytes()
    # The checkpoint is written after the CSV, so a recovery that starts to restore files would show.
    while checkpoint.read_bytes() == old:
        cli(*recovery)
        assert _killed_after(step, cli, "generate", *arguments, "--target-deck", "Other")
        step += 1
    work.rename(moved)
    half = files(moved)
    shown = cli("streams", "recover", "--profile", moved / "profile.json", "--name", "Schule", exit_code=1)
    assert "stream_recovery_conflict" in shown and f"{work} no longer exists" in shown and "Errno" not in shown
    assert files(moved) == half and not work.exists()
    moved.rename(work)
    cli(*recovery)
    assert _visible(work) == before


def test_recovery_after_a_move_names_a_new_file_that_it_cannot_check(tmp_path: Path) -> None:
    work, moved = _work(tmp_path), tmp_path / "moved"
    source = deck(work, "b.apkg", (AMARE,))
    confirm(source, "--new", "Schule")
    before = _visible(work)
    arguments = ("--input", source, "--profile", work / "profile.json", "--output", work / "out.csv")
    step = 0
    while not (stream_directory(work) / "pending.json").exists():
        assert _killed_after(step, cli, "generate", *arguments, "--approve-fresh-import")
        step += 1
    work.rename(moved)
    shown = cli("streams", "recover", "--profile", moved / "profile.json", "--name", "Schule")
    assert f"{work / 'out.csv'} was not checked" in shown and "do not import" in shown
    assert _visible(moved) == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root can open every folder")
def test_recovery_changes_nothing_while_the_folder_of_a_new_file_is_closed(tmp_path: Path) -> None:
    work = _work(tmp_path)
    source, outer = deck(work, "b.apkg", (AMARE,)), work / "outer"
    output = outer / "inner" / "out.csv"
    output.parent.mkdir(parents=True)
    confirm(source, "--new", "Schule")
    before = _visible(work)
    arguments = ("--input", source, "--profile", work / "profile.json", "--output", output, "--approve-fresh-import")
    step = 0
    while not output.exists():
        cli("streams", "recover", "--profile", work / "profile.json", "--name", "Schule")
        assert _killed_after(step, cli, "generate", *arguments)
        step += 1
    half = files(work)
    recovery = ("streams", "recover", "--profile", work / "profile.json", "--name", "Schule")
    # The CSV is still there, so it must not count as removed.
    for closed in (output.parent, outer):
        closed.chmod(0)
        try:
            shown = cli(*recovery, exit_code=1)
        finally:
            closed.chmod(0o700)
        assert "nothing was changed" in shown and files(work) == half
    assert "cannot be opened" in shown
    cli(*recovery)
    assert _visible(work) == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root can change every folder")
def test_recovery_names_a_restricted_folder_before_it_changes_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _work(tmp_path)
    rows = [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")]
    source, saved = write_deck(work, rows)
    verbs, nouns = work / "verbs" / "out.csv", work / "nouns" / "out.csv"
    for output in (verbs, nouns):
        output.parent.mkdir()
    arguments = ("--input", source, "--profile", saved, "--output", verbs, "--nominal-output", nouns)
    cli("generate", *arguments, "--approve-scope", "--approve-fresh-nominal-import")
    confirm(source, "--new", "Schule", "--adopt-state")
    write_deck(work, [*rows, ("dare, dō, dedī, datum", "Verb"), ("stēlla, stēllae f.", "Substantiv")])
    before = _visible(work)
    recovery = ("streams", "recover", "--profile", saved, "--name", "Schule")
    step = 0
    while before["nouns/out.csv"] == nouns.read_bytes() or before["verbs/out.csv"] == verbs.read_bytes():
        cli(*recovery)
        assert _killed_after(step, cli, "generate", *arguments)
        step += 1
    half = files(work)
    for folder in (verbs.parent, nouns.parent, stream_directory(work)):
        # Closed, read-only, and writable but not listable; a closed stream cannot be found by its name.
        for mode in (0, 0o500, 0o300) if folder != stream_directory(work) else (0o500,):
            folder.chmod(mode)
            try:
                shown = cli(*recovery, exit_code=1)
            finally:
                folder.chmod(0o700)
            assert f"The folder {folder} cannot be opened, listed or changed" in shown and "Restore the access" in shown
            assert files(work) == half

    def full(descriptor: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    # Such an error names no file itself.
    with monkeypatch.context() as patched:
        patched.setattr(os, "fsync", full)
        shown = cli(*recovery, exit_code=1)
    assert f"in the folder {verbs.parent}: " in shown and "No space left" in shown
    cli(*recovery)
    assert _visible(work) == before
    # Before the CSV is replaced, its folder only holds a staged file, which can be removed without listing it.
    step = 0
    while not (stream_directory(work) / "pending.json").exists():
        assert _killed_after(step, cli, "generate", *arguments)
        step += 1
    pending = json.loads((stream_directory(work) / "pending.json").read_bytes())
    (staged,) = [Path(f["staged"]) for f in pending["files"] if f["path"] == str(nouns)]
    assert staged.exists() and nouns.read_bytes() == before["nouns/out.csv"]
    nouns.parent.chmod(0o300)
    try:
        cli(*recovery)
    finally:
        nouns.parent.chmod(0o700)
    assert _visible(work) == before and not staged.exists()


def test_recovery_touches_only_files_of_an_interrupted_write_into_this_stream(
    adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    *_, stream = adopted
    note = tmp_path / "note.txt"
    note.write_text("mine")
    entry = {"path": "x.json", "old_sha256": None, "new_sha256": _hash(note), "backup": None, "staged": None}
    for stream_id, changed in (
        (stream.name, {"staged": str(note)}),
        (stream.name, {"path": "checkpoint.json", "old_sha256": _hash(note), "backup": str(note)}),
        ("stream-other", {}),
    ):
        pending = {"stream_id": stream_id, "name": "Schule", "files": [{**entry, **changed}]}
        (stream / "pending.json").write_text(json.dumps(pending))
        before = files(tmp_path)
        recovery = ("streams", "recover", "--profile", tmp_path / "profile.json", "--name", "Schule")
        assert "stream_recovery_conflict" in cli(*recovery, exit_code=1) and files(tmp_path) == before


def test_recovery_keeps_the_mode_of_a_file_and_the_link_to_it(adopted: tuple[Path, Path, Path], tmp_path: Path) -> None:
    *_, stream = adopted
    real, link = tmp_path / "real.csv", tmp_path / "link.csv"
    real.write_text("old")
    real.chmod(0o640)
    link.symlink_to(real)

    def recover() -> None:
        cli("streams", "recover", "--profile", tmp_path / "profile.json", "--name", "Schule")

    written = {link: b"new", stream / "other.json": b"new"}
    step = 0
    while real.read_text() == "old":
        assert _killed_after(step, write_files, stream, stream.name, "Schule", written)
        if real.read_text() == "old":
            recover()
        step += 1
    recover()
    assert link.is_symlink() and real.read_text() == "old" and real.stat().st_mode & 0o777 == 0o640
    assert not (stream / "other.json").exists()


def test_a_failed_write_puts_everything_back(
    adopted: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, b, stream = adopted
    before, real = files(tmp_path), os.replace

    def failing(first: Any, second: Any) -> None:
        if Path(second).name == "checkpoint.json" and "staged" in Path(first).name and not failed:
            failed.append(True)
            raise OSError("disk full")
        real(first, second)

    failed: list[bool] = []
    monkeypatch.setattr(os, "replace", failing)
    assert "No output or state was changed" in generate(b, "--target-deck", "Other", exit_code=2)
    assert failed and files(tmp_path) == before


def test_a_command_waits_for_a_write_that_is_still_running(adopted: tuple[Path, Path, Path], tmp_path: Path) -> None:
    _, b, stream = adopted
    arguments = ["--input", b, "--profile", tmp_path / "profile.json", "--output", tmp_path / "out.csv"]
    results: list[int] = []
    other = threading.Thread(
        target=lambda: results.append(CliRunner().invoke(app, ["generate", *map(str, arguments)]).exit_code)
    )
    with file_lock(stream / "stream.json.lock"):
        (stream / "pending.json").write_text(json.dumps(EXAMPLE["pending"]))
        other.start()
        other.join(timeout=1.5)
        assert other.is_alive() and not results
        (stream / "pending.json").unlink()
    other.join(timeout=30)
    assert results == [0]


def test_generate_stops_if_another_program_changes_the_stream_meanwhile(
    adopted: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An editor or a sync tool takes no lock, so the stream can change after ``generate`` has locked it."""
    _, b, stream = adopted
    prepare, before = principal_parts._prepare, files(tmp_path)

    def changed(**options: Any) -> Any:
        record = json.loads((stream / "stream.json").read_text())
        (stream / "stream.json").write_text(json.dumps({**record, "confirmed_by": "Edited"}))
        return prepare(**options)

    monkeypatch.setattr(principal_parts, "_prepare", changed)
    assert f"stream_changed: The stream of {b} changed meanwhile" in generate(b, exit_code=2)
    record = str((stream / "stream.json").relative_to(tmp_path))
    assert {**files(tmp_path), record: before[record]} == before


@pytest.mark.parametrize("kind", ["checkpoint", "nominal-checkpoint"])
def test_an_option_never_replaces_the_state_of_another_source(kind: str, tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")])
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    confirm(source, "--new", "Schule", "--adopt-state")
    generate(source)
    record(source, saved, {"amātum": "withheld"})
    stream, note = stream_directory(tmp_path), tmp_path / "note.txt"
    note.write_text("mine")
    identity = Path(f"{source}.latinitas.json")
    scoped = identity.read_bytes()
    kept = stream / f"{kind}.json.{'0' * 64}.json"
    shutil.copy(stream / f"{kind}.json", kept)
    approved = ("--approve-fresh-import", "--approve-fresh-nominal-import")
    arguments = ("--input", source, "--profile", saved, "--output", tmp_path / "out.csv")

    def refused(message: str, *options: object) -> None:
        before = files(stream) | {"note": note.read_bytes()}
        # A refused nominal checkpoint holds back only the nominal CSV.
        result = CliRunner().invoke(app, ["generate", *map(str, (*arguments, *approved, *options))])
        assert message in result.output and result.exit_code in ((2,) if kind == "checkpoint" else (0, 2))
        assert files(stream) | {"note": note.read_bytes()} == before
        identity.write_bytes(scoped)

    # A kept copy names the stream, but its name says which content it has.
    refused("lies in a source stream", f"--{kind}", kept)
    for path in (stream / f"{kind}.json", stream / "claims.json", stream / "stream.json", note):
        identity.unlink()
        refused("checkpoint_scope_mismatch", "--approve-scope", f"--{kind}", path)
    identity.unlink()
    refused("lies in a source stream", "--approve-scope", f"--{kind}", stream / "pending.json")
    refused("lies in a source stream", "--approve-scope", "--manifest", stream / "pending.json")
    # A second profile with the same scope has no part in the stream either.
    shutil.copy(saved, tmp_path / "second.json")
    arguments = ("--input", source, "--profile", tmp_path / "second.json", "--output", tmp_path / "out.csv")
    refused("lies in a source stream", f"--{kind}", stream / f"{kind}.json")
    # The directory of the first profile can be a link to a folder with any name.
    stream.parent.rename(tmp_path / "synced")
    (tmp_path / "profile.json.streams").symlink_to(tmp_path / "synced")
    refused("lies in a source stream", f"--{kind}", stream / f"{kind}.json")
    # Without stream.json, only the ID tells that this is a stream.
    (stream / "stream.json").unlink()
    synced = tmp_path / "synced" / stream.name
    refused("lies in a source stream", f"--{kind}", synced / f"{kind}.json")
    for option in (f"--{kind}", "--manifest"):
        identity.unlink()
        refused("lies in a source stream", "--approve-scope", option, synced / "pending.json")


def test_no_output_leads_into_a_stream_of_any_profile(adopted: tuple[Path, Path, Path], tmp_path: Path) -> None:
    *_, stream = adopted
    school = tmp_path / "school"
    school.mkdir()
    source = deck(school, "b.apkg", (AMARE,), profile(**GUID, nominal=NOMINAL))
    common = ("--input", source, "--profile", school / "profile.json")
    approved = ("--approve-fresh-import", "--approve-fresh-nominal-import")

    def refused(folder: Path, names: Sequence[str] = ("claims.json", "new.csv")) -> None:
        before = files(tmp_path)
        for name in names:
            path = folder / name
            for command in (
                ("claims", "export-review", source, "--profile", school / "profile.json", "--out", path),
                ("preview", *common, "--report-csv", path),
                ("generate", *common, *approved, "--output", path),
                ("generate", *common, *approved, "--output", school / "out.csv", "--nominal-output", path),
            ):
                result = CliRunner().invoke(app, [str(argument) for argument in command])
                assert result.exit_code in (1, 2) and "source stream" in result.output, command
        assert files(tmp_path) == before

    refused(stream)
    # The lock of the whole directory lies next to the streams.
    refused(stream.parent, (".lock",))
    (stream.parent / ".lock").unlink()
    refused(stream.parent, (".lock",))
    assert not (stream.parent / ".lock").exists()
    (school / "locks").mkdir()
    (school / "locks" / "lock.csv").symlink_to(stream.parent / ".lock")
    refused(school / "locks", ("lock.csv",))
    # The same name elsewhere means nothing.
    cli("preview", *common, "--report-csv", school / "locks" / ".lock")
    # A file of the stream can itself be a link that leads out of it.
    (stream / "claims.json").rename(tmp_path / "kept.json")
    (stream / "claims.json").symlink_to(tmp_path / "kept.json")
    refused(stream)
    (school / "link").symlink_to(stream)
    refused(school / "link")
    # The stream directory can be a link to a folder with any name.
    stream.rename(tmp_path / "elsewhere")
    stream.symlink_to(tmp_path / "elsewhere")
    for folder in (stream, school / "link", tmp_path / "elsewhere"):
        refused(folder)
    stream.unlink()
    (tmp_path / "elsewhere").rename(stream)
    # This path leaves the stream directory again.
    cli("preview", *common, "--report-csv", stream / ".." / ".." / "report.csv")
    assert (tmp_path / "report.csv").exists()
    # The other profile may be out of reach for this user, except for writing.
    stream.parent.chmod(0o300)
    try:
        refused(stream)
    finally:
        stream.parent.chmod(0o700)
    # A report replaces the link that it is written to.
    shutil.copy(school / "profile.json", school / "work.json")
    for name, target in (("stream-link", stream), ("work.json.streams", stream.parent)):
        link = school / name
        link.symlink_to(target)
        for command in (
            ("claims", "export-review", source, "--profile", school / "profile.json", "--out", link),
            ("preview", *common, "--report-csv", link),
        ):
            result = CliRunner().invoke(app, [str(argument) for argument in command])
            assert result.exit_code in (1, 2) and "source stream" in result.output and link.is_symlink(), command
    # The disk that holds the streams can be missing for a while.
    link.unlink()
    link.symlink_to(tmp_path / "not-mounted")
    for output in (("--output", link), ("--output", school / "out.csv", "--nominal-output", link)):
        assert "source stream" in cli("generate", *common, *approved, *output, exit_code=2) and link.is_symlink()
    assert "source stream" in cli("preview", *common, "--report-csv", link, exit_code=2) and link.is_symlink()
    link.unlink()
    # A stream that was renamed by hand and lost its stream.json still holds decisions.
    (stream / "claims.json").unlink()
    (tmp_path / "kept.json").rename(stream / "claims.json")
    record_of_stream = (stream / "stream.json").read_bytes()
    (stream / "stream.json").unlink()
    refused(stream.rename(stream.parent / "mine"))
    (stream.parent / "mine").rename(stream)
    (stream / "stream.json").write_bytes(record_of_stream)
    stream.parent.rename(tmp_path / "synced")
    (tmp_path / "profile.json.streams").symlink_to(tmp_path / "synced")
    (stream / "stream.json").unlink()
    refused(tmp_path / "synced" / stream.name)
    refused(tmp_path / "synced", (".lock",))


IN, OUT, NEW = "deck.csv", "<output>", "unused"
NORMALIZE = ("corpus", "normalize", IN, "--adapter", "text", "--corpus-id", "c", "--language", "la", "--output")
CURATED = ("curated", "export", IN, "--permissions", IN, "--plan", IN)
ADAPT = ("pipeline", "adapt", "--profile", IN, "--objectives", IN, "--kind", "phrase-inputs")
WRITERS: tuple[tuple[str, ...], ...] = (
    ("setup", "--input", IN, "--profile", OUT, "--non-interactive", "--confirm", "--reconfigure"),
    ("split", "--input", IN, "--source-field", "Latein", "--output", OUT),
    ("annotate", "--input", IN, "--output", OUT),
    ("cloze", "--input", IN, "--corpus", IN, "--output", OUT),
    ("generate", "--input", IN, "--usfx", IN, "--output", OUT),
    ("terminology", "upgrade", IN, OUT),
    ("managed", "adopt", IN, "--ownership", IN, "--review", "r", "--state", OUT),
    ("managed", "emit", IN, "--state", IN, "--output", OUT),
    (*NORMALIZE, OUT),
    (*NORMALIZE, NEW, "--manifest", OUT),
    ("corpus", "normalize", IN, "--adapter", "usfx", "--corpus-id", "c", "--language", "la", "--output", OUT),
    ("annotations", "segment", "corpus.jsonl", "--output", OUT),
    ("corpus-cards", "select", IN, "--corpus", IN, "--selection", OUT, "--report", NEW),
    ("corpus-cards", "select", IN, "--corpus", IN, "--selection", NEW, "--report", OUT),
    ("corpus-cards", "deselect", OUT, "--exercise", "e", "--reason", "r"),
    ("corpus-cards", "export", IN, "--corpus", IN, "--selection", IN, "--output", OUT),
    ("corpus-cards", "plan", IN, IN, IN, "--corpus", IN, "--selection", IN, "--output", OUT),
    ("curated", "preview", IN, "--permissions", IN, "--html", OUT),
    ("curated", "preview", IN, "--permissions", IN, "--save-profile", OUT),
    ("curated", "review", IN, "--permissions", IN, "--decisions", IN, "--output", OUT),
    (*CURATED, "--run", NEW, "--output", OUT),
    (*CURATED, "--output", NEW, "--run", OUT),
    (*CURATED, "--run", NEW, "--output", NEW, "--save-profile", OUT),
    (*CURATED, "--run", NEW, "--output", "cards.csv", "--profile", IN)
    + ("--production-run", "other", "--production-output", OUT),
    (*ADAPT, "--output", OUT),
    (*ADAPT, "--output", NEW, "--save-profile", OUT),
    ("delegation", "create", "--project", "p", "--commissioned-by", "c", "--reference", "r")
    + ("--scope", IN, "--confirm-statement", "--delegation", OUT),
    ("pipeline", "preview", "--run", NEW, "--save-profile", OUT),
    ("pipeline", "export", "--run", NEW, "--output", OUT),
)


@pytest.mark.parametrize("command", WRITERS, ids=lambda command: "-".join(command[:2]) + f"-{command.index(OUT)}")
def test_no_command_writes_into_a_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: tuple[str, ...]
) -> None:
    stream = tmp_path / "profile.json.streams" / f"stream-{'0a' * 16}"
    stream.mkdir(parents=True)
    (stream / "claims.json").write_text("recorded")
    (tmp_path / IN).write_text("Latein,Deutsch\namāre,lieben\n")
    shutil.copy(CORPUS, tmp_path / "corpus.jsonl")
    (tmp_path / "file-link").symlink_to(stream / "claims.json")
    (tmp_path / "folder-link").symlink_to(stream.parent)
    monkeypatch.chdir(tmp_path)
    before, names = files(tmp_path), sorted(tmp_path.rglob("*"))
    for target in (
        stream / "claims.json",
        Path("file-link"),
        Path("folder-link") / stream.name / "new.json",
        # The deck would take a new folder here for a damaged stream.
        stream.parent / "new" / "file.json",
    ):
        result = CliRunner().invoke(app, [str(target) if part == OUT else part for part in command])
        # Usage errors are drawn in a box, which breaks lines anywhere.
        shown = "".join(re.sub(r"[│\s]", "", click.unstyle(result.output)))
        assert result.exit_code not in (0, 70) and "sourcestream" in shown, (target, result.output)
        assert target.name in shown
        # The names show that no lock was left behind either.
        assert files(tmp_path) == before and sorted(tmp_path.rglob("*")) == names


def test_letter_case_does_not_hide_a_stream(tmp_path: Path) -> None:
    generated = "STREAM-" + "0A" * 16
    for path in (
        "p.json.STREAMS/stream-1/x",
        "p.json.STREAMS/.LOCK",
        "p.Streams/Stream-1/x",
        f"elsewhere/{generated}/x",
    ):
        assert leads_to_streams(tmp_path / path), path
    (tmp_path / "p.json.STREAMS" / "other").mkdir(parents=True)
    for path in ("p.json.STREAMS/other/x", "elsewhere/.LOCK", "elsewhere/STREAM-1/x"):
        assert not leads_to_streams(tmp_path / path), path


def test_a_directory_with_folders_of_a_command_is_not_a_streams_directory(tmp_path: Path) -> None:
    scope, streams = tmp_path / "scope.json", tmp_path / "p.json.streams"
    scope.write_text("{}")
    (streams / "new").mkdir(parents=True)
    named = ("--project", "p", "--commissioned-by", "c", "--reference", "r", "--scope", scope, "--confirm-statement")
    shown = cli("delegation", "create", *named, "--delegation", streams, exit_code=1)
    assert f"reserved for source streams, choose another path: {streams}" in " ".join(shown.split())
    revoke = ("delegation", "revoke", "0" * 64, "--revoked-by", "a", "--reason", "r", "--delegation")
    assert "source stream" in cli(*revoke, streams / "missing", exit_code=1)
    # Creating the parent folders of this path would leave the first one behind.
    assert "source stream" in cli(
        "delegation", "create", *named, "--delegation", streams / "x/y/../../../d", exit_code=1
    )
    assert [path.name for path in streams.iterdir()] == ["new"]


def test_a_path_that_leaves_a_stream_again_is_free_also_behind_a_link(tmp_path: Path) -> None:
    stream = tmp_path / "real" / "p.json.streams" / "stream-1"
    stream.mkdir(parents=True)
    (tmp_path / "here").symlink_to("real")
    assert not leads_to_streams(tmp_path / "here" / "p.json.streams" / "stream-1" / ".." / ".." / "out.csv")
    # A writer would replace this link, which lies in the stream.
    (stream / "claims.json").symlink_to("../../kept.json")
    assert leads_to_streams(tmp_path / "here" / "p.json.streams" / "stream-1" / "claims.json")


def test_a_path_that_cannot_be_looked_up_is_not_an_error(tmp_path: Path) -> None:
    link = tmp_path / "link"
    link.symlink_to("x" * 300)
    assert not leads_to_streams(link)


def test_a_report_never_replaces_a_link_on_the_way_to_the_streams(
    adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _, b, stream = adopted
    folder = tmp_path.with_name(f"{tmp_path.name}-links")
    folder.mkdir()
    for name, target in (("to-deck", tmp_path), ("to-streams", stream.parent)):
        link = folder / name
        link.symlink_to(target)
        for saved in (tmp_path / "profile.json", folder / "to-deck" / "profile.json"):
            cli("preview", "--input", b, "--profile", saved, "--report-csv", link, exit_code=2)
            assert link.is_symlink()


# Decisions -------------------------------------------------------------------------------------------


def test_every_claims_command_uses_the_decision_file_of_the_stream(
    adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    a, b, stream = adopted
    saved, sheet = tmp_path / "profile.json", tmp_path / "sheet.csv"
    untouched = {p: p.read_bytes() for p in (adjacent(a, "claims"), adjacent(a, "checkpoint"))}
    cli("claims", "export-review", b, "--profile", saved, "--out", sheet)
    lines = sheet.read_text(encoding="utf-8-sig").splitlines()
    chosen = [i for i, line in enumerate(lines) if ",monitus," in line and ",label," in line]
    lines[chosen[0]] = lines[chosen[0]].removesuffix(",,") + ",accept,Synthetic Learner,"
    lines[chosen[0]] = lines[chosen[0]].replace(",,accept", ",accept")
    sheet.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert (
        json.loads(cli("claims", "import-review", b, "--profile", saved, "--sheet", sheet, "--json"))["accepted"] == 1
    )
    assert label(b, saved, "monitus")["review_status"] == "accepted"
    # The archive keeps its copy in the stream.
    earlier = (stream / "claims.json").read_bytes()
    cli("claims", "archive-stale", b, "--profile", saved, "--all")
    archived = parse_sidecar((stream / "claims.json").read_bytes())
    assert archived.version == 4 and len(archived.archived) == 1
    (copy,) = stream.glob("claims.json.*.json")
    assert copy.read_bytes() == earlier
    generate(b)
    record(b, saved, {"monuī": "withheld"})
    assert {p: p.read_bytes() for p in untouched} == untouched
    # No report or export may replace a file of the stream, also not a copy of the archive or with another profile.
    shutil.copy(saved, tmp_path / "second.json")
    names = ("stream.json", "checkpoint.json", "claims.json", "pending.json")
    for used in (saved, tmp_path / "second.json"):
        for target in (copy, *(stream / name for name in names)):
            before = files(tmp_path)
            cli("claims", "export-review", b, "--profile", used, "--out", target, exit_code=1)
            cli("preview", "--input", b, "--profile", used, "--report-csv", target, exit_code=2)
            cli("generate", "--input", b, "--profile", used, "--output", target, "--approve-fresh-import", exit_code=2)
            assert files(tmp_path) == before


def test_a_folder_that_is_only_named_like_streams_changes_nothing(tmp_path: Path) -> None:
    folder = tmp_path / "latin.streams" / "first"
    folder.mkdir(parents=True)
    source, _ = write_deck(folder, [("amāre, amō, amāvī, amātum", "Verb")])
    generate(source, "--approve-scope", "--checkpoint", folder / "checkpoint.json")
    generate(source, "--checkpoint", folder / "checkpoint.json")
    # Next to an input, such a folder is no stream without a profile either.
    generate(deck(tmp_path, "a.apkg", (AMARE,)), "--approve-fresh-import")


def test_archived_decisions_can_be_adopted(tmp_path: Path) -> None:
    source = deck(tmp_path, "a.apkg", (AMARE, MONERE))
    saved = tmp_path / "profile.json"
    record(source, saved, {"monitum": "accepted", "amātum": "accepted"})
    source = deck(tmp_path, "a.apkg", (AMARE, MONERE_CHANGED))
    cli("claims", "archive-stale", source, "--profile", saved, "--all")
    confirm(source, "--new", "Schule", "--adopt-state")
    assert (stream_directory(tmp_path) / "claims.json").read_bytes() == adjacent(source, "claims").read_bytes()
    assert label(source, saved, "amātum")["review_status"] == "accepted"


def test_a_checkpoint_problem_never_blocks_the_claims_commands(
    adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _, b, stream = adopted
    (stream / "checkpoint.json").write_text("{")
    record(b, tmp_path / "profile.json", {"monitus": "accepted"})
    assert "checkpoint_corrupt" in generate(b, exit_code=2)


@pytest.mark.parametrize("problem", ["review_state_conflict", "review_state_corrupt", "review_state_lost"])
def test_unusable_decisions_stop_every_command_until_the_learner_chooses(
    problem: str, adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _, b, stream = adopted
    saved = tmp_path / "profile.json"
    if problem == "review_state_conflict":
        adjacent(b, "claims").write_bytes(b'{"version": 1, "decisions": []}')
    elif problem == "review_state_corrupt":
        (stream / "claims.json").write_text("{")
    else:
        (stream / "claims.json").unlink()
    before = files(tmp_path)
    assert problem in generate(b, "--approve-fresh-import", exit_code=2)
    for command in (("list",), ("archive-stale",), ("export-review", "--out", tmp_path / "x.csv")):
        name, *options = command
        assert problem in cli("claims", name, b, "--profile", saved, *options, exit_code=1)
    decision = ("--fingerprint", "0" * 64, "--status", "accepted", "--reviewer", "R", "--reason", "x")
    assert problem in cli("claims", "record", b, "--profile", saved, *decision, exit_code=1)
    assert files(tmp_path) == before
    if problem == "review_state_conflict":
        shown = confirm(b, "--continue", "Schule", "--ignore-adjacent-state")
    else:
        shown = confirm(b, "--continue", "Schule", "--without-state", "claims")
        assert "rejections no longer count" in shown
        kept = list(stream.glob("claims.json.*.json"))
        assert len(kept) == (problem == "review_state_corrupt")
    generate(b)


# Confirmation ----------------------------------------------------------------------------------------


def test_state_next_to_a_later_export_needs_a_choice_and_nothing_is_merged(
    adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    a, b, stream = adopted
    first = json.loads((stream / "checkpoint.json").read_text())
    older = PriorExportCheckpoint.from_mapping({**first, "export_fingerprint": "older"}).to_json()
    adjacent(b, "checkpoint").write_text(older)
    before = files(tmp_path)
    assert "checkpoint_conflict" in generate(b, "--approve-fresh-import", exit_code=2)
    assert "state_choice_required" in confirm(b, "--continue", "Schule", exit_code=1)
    assert "stream_state_differs" in confirm(b, "--continue", "Schule", "--adopt-state", exit_code=1)
    assert files(tmp_path) == before
    old = (stream / "checkpoint.json").read_bytes()
    shown = confirm(b, "--continue", "Schule", "--replace-state", "checkpoint")
    assert "may be missing" in shown
    assert (stream / "checkpoint.json").read_text() == older
    assert (stream / f"checkpoint.json.{hashlib.sha256(old).hexdigest()}.json").read_bytes() == old
    generate(b)
    # The adopted original also restores a damaged file, although it is listed already.
    (stream / "checkpoint.json").write_text("{")
    assert "checkpoint_corrupt" in generate(b, "--approve-fresh-import", exit_code=2)
    confirm(a, "--continue", "Schule", "--replace-state", "checkpoint")
    generate(b)
    (stream / "checkpoint.json").unlink()
    assert "checkpoint_lost" in generate(b, "--approve-fresh-import", exit_code=2)
    confirm(b, "--continue", "Schule", "--without-state", "checkpoint")
    assert "--approve-fresh-import" in generate(b, exit_code=2)
    generate(b, "--approve-fresh-import")
    readable = confirm(b, "--continue", "Schule", "--without-state", "checkpoint", exit_code=1)
    assert "readable" in readable


def test_the_learner_is_told_which_decisions_and_exports_a_choice_loses(
    adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    a, b, stream = adopted
    record(b, tmp_path / "profile.json", {"amō": "withheld", "dō": "withheld"})
    stored, good = stream / "claims.json", (stream / "claims.json").read_bytes()
    replace = ("--continue", "Schule", "--replace-state", "claims")
    assert "also 2 rejection(s)" in confirm(a, *replace)
    stored.write_bytes(good[:-20])
    assert "cannot be counted" in confirm(a, *replace)
    for option in ("--replace-state", "--adopt-state"):
        stored.unlink()
        shown = confirm(a, "--continue", "Schule", option, "claims")
        assert "Decisions made after" in shown and "also rejections" in shown
    (stream / "checkpoint.json").unlink()
    assert "Exports made after" in confirm(a, "--continue", "Schule", "--adopt-state", "checkpoint")
    adjacent(b, "claims").write_bytes(good[:-20])
    assert "cannot be counted" in confirm(b, "--continue", "Schule", "--ignore-adjacent-state")


def test_two_damaged_files_are_replaced_in_one_command(adopted: tuple[Path, Path, Path]) -> None:
    a, b, stream = adopted
    for kind in ("checkpoint", "claims"):
        (stream / f"{kind}.json").write_text("{")
    shown = generate(b, exit_code=2)
    assert "can be combined" in shown
    replace, without = (shlex.split(command) for command in shown.split("`")[1::2])
    assert without[-3:] == ["--without-state", "checkpoint", "claims"]
    damaged = {kind: (stream / f"{kind}.json").read_bytes() for kind in ("checkpoint", "claims")}
    cli(*(a if part == "FILE" else part for part in replace), *SAID)
    generate(b)
    for kind, content in damaged.items():
        (stream / f"{kind}.json").write_bytes(content)
    cli(*(b if part == "FILE" else part for part in without), *SAID)
    assert not (stream / "claims.json").exists()


def test_a_checkpoint_of_another_stream_is_not_taken_over(adopted: tuple[Path, Path, Path], tmp_path: Path) -> None:
    _, b, stream = adopted
    # The adopted file names no stream before the first export into the stream.
    other = deck(tmp_path, "other.apkg", (AMARE,))
    options = ("--checkpoint", stream / "checkpoint.json", "--adopt-state")
    assert "checkpoint_stream_mismatch" in confirm(other, "--new", "Andere", *options, exit_code=1)
    # A copy that the stream itself kept can come back.
    generate(b)
    first = stream / f"checkpoint.json.{_hash(stream / 'checkpoint.json')}.json"
    shutil.copy(stream / "checkpoint.json", first)
    (stream / "checkpoint.json").write_text("{")
    confirm(b, "--continue", "Schule", "--checkpoint", first, "--replace-state", "checkpoint")
    generate(b)


def test_an_unreadable_export_is_not_confirmed(adopted: tuple[Path, Path, Path], tmp_path: Path) -> None:
    a, b, _ = adopted
    damaged = tmp_path / "damaged.apkg"
    damaged.write_bytes(b.read_bytes()[:-200])
    before = files(tmp_path)
    confirm(damaged, "--continue", "Schule", exit_code=1)
    assert files(tmp_path) == before
    # Without an earlier export or checkpoint, there is nothing to compare with.
    changed = deck(tmp_path, "c.apkg", (AMARE,))
    a.unlink()
    b.unlink()
    (stream_directory(tmp_path) / "checkpoint.json").unlink()
    assert "no earlier export" in confirm(changed, "--continue", "Schule")


def test_preview_shows_in_full_why_the_nominal_export_waits(tmp_path: Path) -> None:
    source = deck(tmp_path, "a.apkg", (AMARE,), profile(**GUID, nominal=NOMINAL))
    generate(source, "--approve-fresh-import", "--approve-fresh-nominal-import")
    confirm(source, "--new", "Schule", "--adopt-state")
    adjacent(source, "nominal-checkpoint").write_bytes(_checkpoint("global", "dd", nominal=True))
    report = tmp_path / "report.csv"
    for options in ((), ("--json",), ("--report-table",), ("--report-csv", report)):
        arguments = ("preview", "--input", source, "--profile", tmp_path / "profile.json", *options)
        result = CliRunner().invoke(app, [str(argument) for argument in arguments])
        assert result.exit_code == 0 and result.output.count("--ignore-adjacent-state nominal-checkpoint") == 1
        assert options != ("--json",) or json.loads(result.stdout)
        review = result.output.partition("checkpoint_confirmation: ")[2].partition("\n")[0]
        assert options or "--ignore-adjacent-state nominal-checkpoint" in review
    assert "checkpoint_conflict" not in report.read_text()


@pytest.mark.parametrize("problem", ["does not exist", "cannot be read", "another kind"])
@pytest.mark.parametrize("kind", ["checkpoint", "nominal-checkpoint"])
@pytest.mark.parametrize("package_source", [True, False])
def test_a_checkpoint_error_names_the_file_and_ways_on_that_work(
    package_source: bool, kind: str, problem: str, tmp_path: Path
) -> None:
    if package_source:
        source = deck(tmp_path, "a.apkg", (AMARE,), profile(**GUID, nominal=NOMINAL))
    else:
        source, _ = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")])
    fresh = {"checkpoint": "--approve-fresh-import", "nominal-checkpoint": "--approve-fresh-nominal-import"}
    generate(source, *(() if package_source else ("--approve-scope",)), *fresh.values())
    expected, copy = adjacent(source, kind), tmp_path / "backup.json"
    expected.rename(copy)
    if problem != "does not exist":
        (other,) = {"checkpoint", "nominal-checkpoint"} - {kind}
        expected.write_bytes(b"{" if problem == "cannot be read" else adjacent(source, other).read_bytes())
    before = files(tmp_path)
    listed = cli("preview", "--input", source, "--profile", tmp_path / "profile.json")
    if package_source or kind == "nominal-checkpoint" or problem != "does not exist":
        # The golden previews hold the text for the case left out, which names no file.
        line = listed.partition("checkpoint_confirmation: ")[2].partition("\n")[0]
        said = "is a " if problem == "another kind" else problem
        assert (
            0
            < line.index(str(expected))
            < line.index(said)
            < line.index("restore it")
            < line.index(f"with {fresh[kind]}")
        )
        assert package_source or f"{source}.latinitas.json" in line
    # Only the verb checkpoint stops the run; the nominal one holds back its own CSV.
    shown = generate(source, exit_code=2 if kind == "checkpoint" else 0)
    assert kind != "checkpoint" or files(tmp_path) == before
    told = shown.rpartition("Error: " if kind == "checkpoint" else "Nominal output: ")[2]
    told = told.partition(f" {expected} ")[2]
    if problem == "another kind":
        names = {"checkpoint": "a verb checkpoint", "nominal-checkpoint": "a nominal checkpoint"}
        assert told.startswith(
            f"is {names[other]} of an earlier export, not {names[kind]} of an earlier export. Before you go on"
        )
    else:
        assert told.startswith(problem)
    # Every situation has a line of its own, and the most common one comes first after the one of lost decisions.
    lines = told.splitlines()
    if kind == "nominal-checkpoint":
        assert lines.pop(1).startswith("- If you had recorded decisions, do not import the verb CSV of this run:")
    (restore,) = (line for line in lines if f"restore {expected} from a backup" in line)
    (approve,) = (line for line in lines if f"add {fresh[kind]}" in line)
    assert lines[0].endswith("Find your case:") and lines[1] == restore
    # The IDs do not come from the checkpoint, so an approval costs no learning progress.
    assert "changes no ID" in approve and "neither a backup nor an earlier file" in approve
    assert "scheduling" not in told and "learning progress" not in told
    assert all(line.startswith("- ") for line in lines[1:]) and lines.index(approve) > 2
    # A file that is in the way is renamed before another one takes its place.
    placed = [line for line in lines if f"restore {expected} " in line or f"to {expected}. " in line]
    assert len(placed) == (1 if package_source else 2)
    for line in placed:
        assert ("rename the file there to a name that no file has yet, then" in line) == (problem == "cannot be read")
    if package_source:
        # The command for a copy at another path, which comes last, can be pasted.
        assert (f"rename {expected} to a name that no file has yet" in told) == (problem == "cannot be read")
        assert "A command stops because the checkpoint for the" in lines[-1]
        assert ("use that version" in told) == (problem == "cannot be read")
        expected.unlink(missing_ok=True)
        follow(commands(told)[-1], NAME="Schule", FILE=copy)
        assert "withheld, no file" not in generate(source)
    else:
        assert str(tmp_path / "source.csv.latinitas.json") in told
        assert "withheld, no file" not in generate(source, f"--{kind}", copy)


def test_the_command_for_a_stream_without_a_checkpoint_names_the_identity_file(tmp_path: Path) -> None:
    source, _ = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb")])
    manifest = ("--manifest", tmp_path / "own identity.json")
    generate(source, "--approve-scope", "--approve-fresh-nominal-import", *manifest)
    unnamed = confirm(source, "--new", "Schule", exit_code=1)
    assert f"{source}.latinitas.json. If you run generate with --manifest" in unnamed
    assert unnamed.index("restore that file") < unnamed.index("--approve-scope")
    ignored = [part for kind in ("checkpoint", "nominal-checkpoint") for part in ("--ignore-adjacent-state", kind)]
    confirm(source, "--new", "Schule", *manifest, *ignored)
    shown = generate(source, *manifest, exit_code=2)
    assert f"checkpoint {stream_directory(tmp_path) / 'checkpoint.json'} does not exist" in shown
    follow(commands(shown)[0], FILE=source)
    generate(source, *manifest)


def test_following_the_advice_for_a_stream_without_a_checkpoint_keeps_earlier_rejections(tmp_path: Path) -> None:
    a, saved = deck(tmp_path, "a.apkg"), tmp_path / "profile.json"
    record(a, saved, {"dedī": "withheld"})
    generate(a, "--approve-fresh-import")
    b = deck(tmp_path, "b.apkg")
    confirm(b, "--new", "Schule")
    shown = generate(b, exit_code=2)
    assert "do not move a file with decisions away" in shown
    command = [str(a) if part == "FILE" else part for part in commands(shown)[0]]
    # The decisions of the earlier export need a choice of their own, which the command asks for.
    assert "claims file next to the input needs a choice" in cli("streams", *command, *SAID, exit_code=1)
    cli("streams", *command, "--adopt-state", "claims", *SAID)
    generate(b)
    assert label(b, saved, "dedī")["review_status"] == "withheld"


def test_errors_about_the_identity_file_or_a_missing_folder_name_the_file(tmp_path: Path) -> None:
    source, _ = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")])
    identity, gone = Path(f"{source}.latinitas.json"), tmp_path / "gone" / "state.json"
    shown = generate(source, exit_code=2)
    assert f"{identity} does not exist" in shown and shown.index("--manifest") < shown.rindex("add --approve-scope")
    assert str(gone) in generate(source, "--approve-scope", "--manifest", gone, exit_code=2)
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    approvals = ("--approve-fresh-import", "--approve-fresh-nominal-import")
    before = files(tmp_path)
    for option in ("--checkpoint", "--nominal-checkpoint"):
        shown = generate(source, *approvals, option, gone, exit_code=2)
        assert str(gone) in shown and f"another file with {option}" in shown
    identity.write_text("{")
    shown = generate(source, exit_code=2)
    assert f"{identity} cannot be read: manifest is not valid JSON" in shown and "scheduling" not in shown
    assert 0 < shown.index("restore it from a backup") < shown.index("--manifest") < shown.index("--approve-scope")
    assert files(tmp_path) == before | {identity.name: b"{"}


def test_a_lost_identity_file_is_named_by_preview_and_every_claims_command(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb")])
    identity, sheet, deck_profile = Path(f"{source}.latinitas.json"), tmp_path / "sheet.csv", ("--profile", saved)
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    cli("claims", "export-review", source, *deck_profile, "--out", sheet)
    (claim, *_) = json.loads(cli("claims", "list", source, *deck_profile, "--json"))["claims"]
    decision = ("--fingerprint", claim["fingerprint"], "--status", "withheld", "--reviewer", "L", "--reason", "r")
    kept = identity.read_bytes()
    identity.unlink()
    before = files(tmp_path)

    def advises(text: str) -> bool:
        return (
            0
            <= text.index(f"{identity} does not exist")
            < text.index(f"restore {identity} from a backup")
            < text.index("nor an earlier export: run generate with --approve-scope")
        )

    shown = cli("preview", "--input", source, *deck_profile)
    assert advises(shown) and "--manifest" in shown
    assert str(identity) in shown.partition("scope_confirmation: ")[2].partition("\n")[0]
    for command, options, exit_code in (
        ("list", (), 0),
        ("inspect", (), 0),
        ("inspect", ("--check",), 1),
        ("record", decision, 1),
        ("export-review", ("--out", tmp_path / "new.csv"), 1),
        ("import-review", ("--sheet", sheet), 1),
        ("archive-stale", (), 1),
        ("archive-stale", ("--all",), 1),
    ):
        report = json.loads(cli("claims", command, source, *deck_profile, *options, "--json", exit_code=exit_code))
        (diagnostic,) = report["diagnostics"]
        assert advises(diagnostic["message"]) and "--manifest" not in diagnostic["message"]
        assert "You keep the identity file elsewhere: copy it to this place" in diagnostic["message"]
        assert diagnostic["code"] == "source_scope_unconfirmed" and "look stale" not in diagnostic["message"]
    assert advises(cli("claims", "list", source, *deck_profile))
    assert files(tmp_path) == before
    old = json.loads(kept) | {"schema_version": 1}
    del old["source_scope"]
    identity.write_text(json.dumps(old))
    for shown in (
        cli("claims", "list", source, *deck_profile),
        cli("preview", "--input", source, *deck_profile),
        generate(source, exit_code=2),
    ):
        assert f"{identity} comes from an old version and has none" in shown
    # Only an existing decision file has decisions that look stale.
    adjacent(source, "claims").write_text('{"version": 1, "decisions": []}')
    assert "stored decisions look stale" in cli("claims", "list", source, *deck_profile)
    adjacent(source, "claims").unlink()
    # The first step of the advice brings the claims back.
    identity.write_bytes(kept)
    cli("claims", "record", source, *deck_profile, *decision)


def test_archive_stale_says_what_to_do_with_an_unreadable_identity_file(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb")])
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    identity = Path(f"{source}.latinitas.json")
    identity.chmod(0)
    if os.access(identity, os.R_OK):
        pytest.skip("this user can read every file")
    for options in ((), ("--all",)):
        shown = cli("claims", "archive-stale", source, "--profile", saved, *options, exit_code=1)
        assert f"The identity file {identity} cannot be read" in shown and "restore it from a backup" in shown


def test_preview_says_what_a_checkpoint_option_of_another_kind_is(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")])
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    for kind, other in (("checkpoint", "nominal-checkpoint"), ("nominal-checkpoint", "checkpoint")):
        wrong = tmp_path / f"{other}.json"
        shutil.copy(adjacent(source, other), wrong)
        shown = cli("preview", "--input", source, "--profile", saved, f"--{kind}", wrong)
        line = shown.partition("checkpoint_confirmation: ")[2].partition("\n")[0]
        assert f"{wrong} is a " in line and "name another file" in line and "--approve" not in line


def test_a_path_that_is_not_utf_8_stops_neither_preview_nor_generate(tmp_path: Path) -> None:
    folder = Path(os.fsdecode(os.fsencode(tmp_path) + b"/caf\xe9"))
    try:
        folder.mkdir()
    except OSError:
        pytest.skip("this file system takes only UTF-8 names")
    source, saved = write_deck(folder, [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")])
    output = tmp_path / "out.csv"

    def run(command: str, *options: object) -> str:
        arguments = (command, "--input", source, "--profile", saved, *options)
        return subprocess.run(
            [sys.executable, "-m", "latinitas_cards", *(os.fspath(str(each)) for each in arguments)],
            env=os.environ | {"PYTHONIOENCODING": "utf-8:strict"},
            check=True,
            capture_output=True,
        ).stdout.decode()

    assert "caf\\udce9" in run("preview").partition("scope_confirmation: ")[2]
    # Only the nominal CSV waits for an approval.
    assert (
        "caf\\udce9" in run("generate", "--output", output, "--approve-scope").partition("checkpoint_confirmation: ")[2]
    )
    assert output.exists()


@pytest.mark.parametrize("nominal", [None, NOMINAL])
@pytest.mark.parametrize("only_a_copy", [False, True])
def test_following_the_advice_for_a_renamed_package_keeps_its_rejection(
    only_a_copy: bool, nominal: dict[str, Any] | None, tmp_path: Path
) -> None:
    deck_profile = profile(**GUID, **({} if nominal is None else {"nominal": nominal}))
    a, saved = deck(tmp_path, "a.apkg", (AMARE, DARE), deck_profile), tmp_path / "profile.json"
    record(a, saved, {"dedī": "withheld"})
    generate(a, "--approve-fresh-import", *(("--approve-fresh-nominal-import",) if nominal else ()))
    kept = ready(tmp_path / "out.csv"), (tmp_path / "out.csv").read_bytes()
    b = deck(tmp_path, "b.apkg", (AMARE, DARE), deck_profile)
    shown = generate(b, exit_code=2).rpartition("Error: ")[2]
    first, second, copy = commands(shown)
    assert shown.index("rejection") < shown.index("--approve-fresh-import")
    if only_a_copy:
        assert f"copy the decision file EARLIER.claims.json to {adjacent(b, 'claims')}, then run" in shown
        shutil.copy(adjacent(a, "claims"), adjacent(b, "claims"))
    for command in (copy,) if only_a_copy else (first, second):
        follow(command, EARLIER=a, NAME="Schule", FILE=adjacent(a, "checkpoint"))
    generate(b)
    assert label(b, saved, "dedī")["review_status"] == "withheld"
    assert (ready(tmp_path / "out.csv"), (tmp_path / "out.csv").read_bytes()) == kept


def test_a_checkpoint_option_for_a_package_gives_the_same_advice(tmp_path: Path) -> None:
    a = deck(tmp_path, "a.apkg", (AMARE, DARE))
    generate(a, "--approve-fresh-import")
    shown = generate(deck(tmp_path, "b.apkg"), "--checkpoint", adjacent(a, "checkpoint"), exit_code=2)
    assert shown.count(f"--profile {tmp_path / 'profile.json'}") == 3
    assert "NAME is a name that you choose" in shown and "\n- A command stops because" in shown
    # The review list has one line for each review.
    saved = _second_profile(tmp_path)
    saved.write_text(json.dumps(json.loads(saved.read_text()) | {"nominal": NOMINAL}))
    options = ("--nominal-checkpoint", tmp_path / "copy.json")
    shown = cli("preview", "--input", tmp_path / "b.apkg", "--profile", saved, *options)
    (line,) = (each for each in shown.splitlines() if "--nominal-checkpoint needs a source stream" in each)
    assert " - You only have a copy of the checkpoint" in line and "\\x00" not in shown
    assert 0 < shown.index("--input EARLIER") < shown.index("--continue NAME") < shown.index("also no rejection")


@pytest.mark.parametrize("kind", ["checkpoint", "nominal-checkpoint"])
def test_the_advice_for_decisions_at_a_checkpoint_place_leads_onto_no_existing_file(kind: str, tmp_path: Path) -> None:
    source, saved = deck(tmp_path, "a.apkg", saved=profile(**GUID, nominal=NOMINAL)), tmp_path / "profile.json"
    record(source, saved, {"dedī": "withheld"})
    decisions, wrong = adjacent(source, "claims"), adjacent(source, kind)
    wrong.write_text('{"version": 1, "decisions": []}')
    shown = generate(
        source, *(() if kind == "checkpoint" else ("--approve-fresh-import",)), exit_code=2 * (kind == KINDS[0])
    )
    told = shown.rpartition(f"The file {wrong} is a file with recorded decisions")[2]
    assert "rename it to a name that no file has yet" in told and "its own place" not in shown
    assert f"Your decisions in {decisions} still count" in told
    listed = cli("preview", "--input", source, "--profile", saved)
    assert "rename it to a name that no file has yet" in listed and "its own place" not in listed


def test_a_csv_that_lost_only_its_checkpoint_continues_with_a_backup(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb"), ("dare, dō, dedī, datum", "Verb")])
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    record(source, saved, {"dedī": "withheld"})
    generate(source)
    kept, backup = (tmp_path / "out.csv").read_bytes(), tmp_path / "backup.json"
    adjacent(source, "checkpoint").rename(backup)
    shown = generate(source, exit_code=2).rpartition("Error: ")[2]
    first = shown.splitlines()[1]
    assert "under this name before" in first and "again" not in first and "add --checkpoint BACKUP" in shown
    assert f"Your decisions in {adjacent(source, 'claims')} still count" in first
    generate(source, "--checkpoint", backup)
    assert (tmp_path / "out.csv").read_bytes() == kept


def test_decisions_that_no_longer_match_are_not_said_to_count(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("dare, dō, dedī, datum", "Verb")])
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    record(source, saved, {"dedī": "withheld"})
    Path(f"{source}.latinitas.json").unlink()
    assert "are then checked again" in generate(source, exit_code=2)
    approvals = ("--approve-fresh-import", "--approve-fresh-nominal-import")
    adjacent(source, "checkpoint").unlink()
    generate(source, "--approve-scope", *approvals)
    adjacent(source, "checkpoint").unlink()
    shown = generate(source, exit_code=2)
    assert f"Not every decision in {adjacent(source, 'claims')} counts now" in shown and "still count" not in shown
    # The output names each one, also one that `claims archive-stale` does not list because a setting hides its note.
    assert "say why" in shown and shown.index("Stale or unmatched decision ignored") < shown.index("say why")
    # Misplaced decisions need the identity file first.
    identity = Path(f"{source}.latinitas.json")
    old = json.loads(identity.read_text()) | {"schema_version": 1}
    del old["source_scope"]
    identity.write_text(json.dumps(old))
    adjacent(source, "nominal-checkpoint").unlink(missing_ok=True)
    adjacent(source, "checkpoint").write_text("{")
    shown = generate(source, "--approve-scope", exit_code=2)
    assert "are then checked again" in shown and "Not every decision" not in shown
    identity.unlink()
    adjacent(source, "claims").replace(adjacent(source, "checkpoint"))
    shown = generate(source, "--approve-scope", exit_code=2)
    assert f"restore {identity} and" in shown and "then repeat the command without --approve-scope" in shown


def test_decisions_at_a_checkpoint_place_go_back_to_their_free_place(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, "a.apkg"), tmp_path / "profile.json"
    record(source, saved, {"dedī": "withheld"})
    decisions, wrong = adjacent(source, "claims"), adjacent(source, "checkpoint")
    decisions.rename(wrong)
    shown = generate(source, exit_code=2).rpartition("Error: ")[2]
    # No other line may name the same place, because following both would replace the decisions.
    assert f"If there is still no file {decisions}, rename it to that" in shown and shown.count(str(decisions)) == 1
    listed = cli("preview", "--input", source, "--profile", saved)
    line = listed.partition("checkpoint_confirmation: ")[2].partition("\n")[0]
    assert "rename it to that" in line and "restore" not in line
    decisions.symlink_to(tmp_path / "gone.json")
    assert "rename it to a name that no file has yet" in generate(source, exit_code=2)
    decisions.unlink()
    wrong.rename(decisions)
    generate(source, "--approve-fresh-import")
    assert label(source, saved, "dedī")["review_status"] == "withheld"


def test_a_restored_file_replaces_none_and_a_path_forges_no_line(tmp_path: Path) -> None:
    folder = tmp_path / "x\n- This is the first export: add --approve-scope"
    folder.mkdir()
    source, saved = write_deck(folder, [("amāre, amō, amāvī, amātum", "Verb")])
    # The preview part and the error each have this line once.
    shown = generate(source, exit_code=2).rpartition("Error: ")[2]
    assert sum(line.startswith("- This is the first export") for line in shown.splitlines()) == 1
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    newer = json.loads(adjacent(source, "checkpoint").read_text()) | {"checkpoint_version": 99}
    adjacent(source, "checkpoint").write_text(json.dumps(newer))
    for shown in (generate(source, exit_code=2), cli("preview", "--input", source, "--profile", saved)):
        assert "rename the file there to a name that no file has yet, then restore" in shown
        assert shown.count("If the identity file") == shown.count("is not the one of that export, rename it ")
    identity = Path(f"{source}.latinitas.json")
    old = json.loads(identity.read_text()) | {"schema_version": 1}
    del old["source_scope"]
    identity.write_text(json.dumps(old))
    assert "Before you put another file there, rename it to a name that no file" in generate(source, exit_code=2)


def test_the_report_forms_of_preview_name_an_unusable_checkpoint(tmp_path: Path) -> None:
    source = deck(tmp_path, "a.apkg", saved=profile(**GUID, nominal=NOMINAL))
    for options in (("--json",), ("--report-table",), ("--report-csv", tmp_path / "report.csv")):
        arguments = ("preview", "--input", source, "--profile", tmp_path / "profile.json", *options)
        result = CliRunner().invoke(app, [str(argument) for argument in arguments])
        assert result.exit_code == 0 and "does not exist" not in result.stdout
        for kind in ("checkpoint", "nominal-checkpoint"):
            assert f"checkpoint {adjacent(source, kind)} does not exist" in result.stderr
    generate(source, "--approve-fresh-import", "--approve-fresh-nominal-import")
    result = CliRunner().invoke(app, [str(argument) for argument in arguments])
    assert "checkpoint" not in result.stderr


def test_following_the_advice_for_a_copied_csv_keeps_its_rejection(tmp_path: Path) -> None:
    entries = [
        ("amāre, amō, amāvī, amātum", "Verb"),
        ("dare, dō, dedī, datum", "Verb"),
        ("īnsula, īnsulae f.", "Subst"),
    ]
    source, saved = write_deck(tmp_path, entries)
    later = source.with_name("later.csv")
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    record(source, saved, {"dedī": "withheld"})
    generate(source)
    kept = (tmp_path / "out.csv").read_bytes()
    shutil.copy(source, later)
    originals = {path: path.read_bytes() for path in tmp_path.glob("source.csv*")}
    # Every run says which file to copy next; the decision file comes first, and no option may skip it.
    for kind, option in (
        ("identity", "--manifest"),
        ("checkpoint", "--checkpoint"),
        ("nominal-checkpoint", "--nominal-checkpoint"),
    ):
        # Only the nominal checkpoint does not stop the verb CSV.
        stops = option != "--nominal-checkpoint"
        shown = generate(later, exit_code=2 if stops else 0).rpartition("Error: " if stops else "Nominal output: ")[2]
        (other,) = (line for line in shown.splitlines() if "under another name" in line)
        copies = re.findall(r"copy \D*?EARLIER(\S+) to (\S+?)[,.]? ", other)
        assert len(copies) == (2 if kind == "identity" else 1) and "also no rejection" in other
        assert "record them here again" in other or kind == "identity"
        assert "is not the one of that export, rename it " in other or kind == "identity"
        for suffix, target in copies:
            assert target == f"{later}{suffix}" and not Path(target).exists()
            shutil.copy(f"{source}{suffix}", target)
        (elsewhere,) = (line for line in shown.splitlines() if f"add {option} BACKUP every time" in line)
        assert f"decisions must still be in {adjacent(later, 'claims')}" in elsewhere and "name a copy" in elsewhere
    generate(later)
    assert (tmp_path / "out.csv").read_bytes() == kept
    assert {path: path.read_bytes() for path in originals} == originals


def test_a_file_at_the_wrong_place_is_named_for_what_it_is(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb")])
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    for wrong, name in ((saved, "profile"), (source, "source")):
        for shown in (
            generate(source, "--manifest", wrong, exit_code=2),
            cli("preview", "--input", source, "--profile", saved, "--manifest", wrong, exit_code=2),
            confirm(source, "--new", "Schule", "--manifest", wrong, exit_code=1),
        ):
            assert f"{wrong} is the {name}, not an identity file" in shown and "move" not in shown
    record(source, saved, {"amāvī": "withheld"})
    decisions = adjacent(source, "claims")
    for shown in (
        cli("preview", "--input", source, "--profile", saved, "--manifest", decisions, exit_code=2),
        confirm(source, "--new", "Schule", "--manifest", decisions, exit_code=1),
    ):
        assert f"{decisions} is a file with recorded decisions, not the identity file" in shown
    checkpoint = adjacent(source, "checkpoint")
    shutil.copy(adjacent(source, "claims"), checkpoint)
    before = files(tmp_path)
    shown = generate(source, exit_code=2).rpartition("Error: ")[2]
    assert shown.startswith(f"The file {checkpoint} is a file with recorded decisions, not a verb checkpoint")
    assert 0 < shown.index("rename it to a name that no file has yet") < shown.index("add --approve-fresh-import")
    assert files(tmp_path) == before


def test_a_damaged_or_unreadable_state_file_is_named_with_a_next_step(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, "a.apkg", (AMARE,)), tmp_path / "profile.json"
    generate(source, "--approve-fresh-import")
    decisions, preview = adjacent(source, "claims"), ("preview", "--input", source, "--profile", saved)
    for damaged, problem in (("{", "cannot be read"), ('{"version": 9}', "has another one")):
        decisions.write_text(damaged)
        for shown in (
            generate(source, exit_code=2),
            cli(*preview, exit_code=2),
            cli("claims", "list", source, "--profile", saved, exit_code=1),
        ):
            assert f"The decision file {decisions} {problem}" in shown
            assert ("restore it from a backup" if damaged == "{" else "use that version") in shown
    decisions.unlink()
    confirm(source, "--new", "Schule", "--adopt-state")
    checkpoint = adjacent(source, "checkpoint")
    checkpoint.chmod(0)
    if os.access(checkpoint, os.R_OK):
        pytest.skip("this user can read every file")
    for shown in (
        generate(source, exit_code=2),
        cli(*preview, exit_code=2),
        confirm(source, "--continue", "Schule", exit_code=1),
    ):
        assert f"{checkpoint} next to the input cannot be read" in shown and "restore it from a backup" in shown
    checkpoint.chmod(0o644)
    # A decision file that cannot be opened, and one whose many errors do not push the next step out.
    other = deck(tmp_path, "b.apkg", (AMARE,))
    record(other, _second_profile(tmp_path), {"amāvī": "withheld"})
    decisions = adjacent(other, "claims")
    good = json.loads(decisions.read_text())
    entry = good["decisions"][0] | {"unknown": 1}
    decisions.write_text(json.dumps(good | {"decisions": [entry] * 30}))
    for mode in (0o644, 0):
        decisions.chmod(mode)
        shown = generate(other, exit_code=2, saved="second.json")
        assert f"The decision file {decisions} cannot be read" in shown and "restore it from a backup" in shown
    decisions.chmod(0o644)
    shown = confirm(other, "--new", "Schule", "--adopt-state", exit_code=1, saved="second.json")
    assert f"The decision file {decisions} cannot be read" in shown and "restore it from a backup" in shown


def _second_profile(folder: Path) -> Path:
    return Path(shutil.copy(folder / "profile.json", folder / "second.json"))


def test_an_unreadable_nominal_checkpoint_next_to_a_stream_input_withholds_only_the_nominal_csv(tmp_path: Path) -> None:
    source = deck(tmp_path, "a.apkg", (AMARE,), profile(**GUID, nominal=NOMINAL))
    generate(source, "--approve-fresh-import", "--approve-fresh-nominal-import")
    confirm(source, "--new", "Schule", "--adopt-state")
    checkpoint = adjacent(source, "nominal-checkpoint")
    checkpoint.chmod(0)
    if os.access(checkpoint, os.R_OK):
        pytest.skip("this user can read every file")
    (tmp_path / "out.csv").unlink()
    assert f"{checkpoint} next to the input cannot be read" in generate(source).rpartition("Nominal output: ")[2]
    assert (tmp_path / "out.csv").exists()


@pytest.mark.parametrize("way", ["earlier", "copy"])
def test_a_renamed_package_keeps_its_rejection_if_the_profile_already_has_a_stream(way: str, tmp_path: Path) -> None:
    a, saved = deck(tmp_path, "a.apkg", (AMARE, DARE)), tmp_path / "profile.json"
    record(a, saved, {"dedī": "withheld"})
    generate(a, "--approve-fresh-import")
    kept = (tmp_path / "out.csv").read_bytes()
    confirm(deck(tmp_path, "x.apkg", (MONERE,)), "--new", "Andere")
    b = deck(tmp_path, "b.apkg", (AMARE, DARE))
    if way == "earlier":
        shown = generate(b, exit_code=2)
        second, first = commands(shown)
        for command in (first, second):
            follow(command, EARLIER=a, NAME="Schule")
    else:
        confirm(b, "--new", "Schule")
        step = f"copy the decision file EARLIER.claims.json to {adjacent(b, 'claims')}"
        shown = generate(b, exit_code=2)
        adopt = shown.index("add `--adopt-state claims` to that command")
        assert 0 < adopt < shown.index("also no rejection") < shown.index("add --approve-fresh-import")
        shown = generate(b, "--checkpoint", adjacent(a, "checkpoint"), exit_code=2)
        assert (
            0
            < shown.index(step)
            < shown.index("`latinitas-cards streams confirm --input")
            < shown.index("also no rejection")
        )
        adjacent(b, "claims").write_text('{"version": 1, "decisions": []}')
        confirm(b, "--continue", "Schule", "--ignore-adjacent-state", "claims")
        again = generate(b, "--checkpoint", adjacent(a, "checkpoint"), exit_code=2)
        assert f"{adjacent(b, 'claims')} (first rename the file there to a name that no file has yet" in again
        shutil.copy(adjacent(a, "claims"), adjacent(b, "claims"))
        assert "add `--adopt-state claims` to the next command" in shown
        follow(commands(shown)[-1], "--adopt-state", "claims")
    generate(b)
    assert label(b, saved, "dedī")["review_status"] == "withheld"
    assert (tmp_path / "out.csv").read_bytes() == kept
    # A stream with decisions: nothing is to be copied over them.
    own = stream_file(tmp_path, "claims.json")
    stream_file(tmp_path, "checkpoint.json").unlink()
    confirm(b, "--continue", "Schule", "--without-state", "checkpoint")
    shown = generate(b, exit_code=2)
    assert (
        f"If {own} does not hold the decisions of the earlier export" in shown and "--adopt-state claims" not in shown
    )


def stream_file(folder: Path, name: str) -> Path:
    """The file of the only stream that has one with this name."""
    (found,) = (folder / "profile.json.streams").glob(f"stream-*/{name}")
    return found


def test_a_stream_that_lost_its_files_takes_known_decisions_back_as_advised(tmp_path: Path) -> None:
    a, saved = deck(tmp_path, "a.apkg", (AMARE, DARE)), tmp_path / "profile.json"
    record(a, saved, {"dedī": "withheld"})
    generate(a, "--approve-fresh-import")
    kept = (tmp_path / "out.csv").read_bytes()
    confirm(a, "--new", "Schule", "--adopt-state")
    b = deck(tmp_path, "b.apkg", (AMARE, DARE))
    confirm(b, "--continue", "Schule")
    for name in ("claims", "checkpoint"):
        stream_file(tmp_path, f"{name}.json").unlink()
    confirm(b, "--continue", "Schule", "--without-state", "claims", "--without-state", "checkpoint")
    shown = generate(b, exit_code=2)
    assert "If FILE has a decision file next to it, add `--adopt-state claims` to that command" in shown
    # The stream knows this decision file already, so without the option the command would not ask about it.
    follow(commands(shown)[0], "--adopt-state", "claims", FILE=a)
    generate(b)
    assert label(b, saved, "dedī")["review_status"] == "withheld"
    assert (tmp_path / "out.csv").read_bytes() == kept


def test_a_copied_csv_keeps_its_rejection_if_streams_exist(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb"), ("dare, dō, dedī, datum", "Verb")])
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    record(source, saved, {"dedī": "withheld"})
    generate(source)
    kept = (tmp_path / "out.csv").read_bytes()
    other = source.with_name("other.csv")
    shutil.copy(source, other)
    generate(other, "--approve-scope", "--approve-fresh-nominal-import")
    confirm(other, "--new", "Andere", "--adopt-state")
    later, identity = source.with_name("later.csv"), Path(f"{source}.latinitas.json")
    shutil.copy(source, later)
    shown = generate(later, exit_code=2)
    assert "Copy and record no decisions; those of the stream are then checked again" in shown
    shown = generate(later, "--manifest", identity, exit_code=2)
    assert "in no stream and uses the same identity file" in shown and "--continue" not in shown
    take_over_copies(shown, source)
    (start,) = commands(shown)
    assert start[-5:-1] == ["--manifest", str(identity), "--new", "NAME"]
    follow(start, NAME="Schule")
    generate(later, "--manifest", identity)
    assert (tmp_path / "out.csv").read_bytes() == kept


def take_over_copies(shown: str, earlier: Path) -> None:
    """Copy the files of an earlier export as the message says; one that does not exist is left out."""
    copies = re.findall(r"EARLIER(\S+) to (\S+?),? ", shown.partition("uses the same identity file, copy ")[2])
    assert copies
    for suffix, target in copies:
        assert not Path(target).exists()
        if Path(f"{earlier}{suffix}").exists():
            shutil.copy(f"{earlier}{suffix}", target)


BOTH = ("--approve-fresh-import", "--approve-fresh-nominal-import")


def exported_copy(source: Path, name: str) -> Path:
    """A copy of a CSV deck, exported as a collection with a scope of its own."""
    copy = source.with_name(name)
    shutil.copy(source, copy)
    generate(copy, "--approve-scope", *BOTH)
    return copy


@pytest.mark.parametrize("moved", [False, True])
def test_a_renamed_csv_reaches_its_export_if_only_another_collection_has_a_stream(moved: bool, tmp_path: Path) -> None:
    source, saved, kept = exported_nouns(tmp_path)
    later = tmp_path / "later.csv"
    confirm(exported_copy(source, "other.csv"), "--new", "Andere", "--adopt-state")
    # The state files of a CSV that was renamed keep its old name.
    source.rename(later) if moved else shutil.copy(source, later)
    way = next(line for line in generate(later, exit_code=2).splitlines() if "under another name" in line)
    for suffix, target in re.findall(r"EARLIER(\S+) to (\S+?)[,.] ", way):
        shutil.copy(f"{source}{suffix}", target)
    shown = generate(later, exit_code=2)
    assert f"If {adjacent(later, 'claims')} does not hold the decisions of the earlier export" in shown
    take_over_copies(shown, source)
    follow(commands(shown)[-1], NAME="Schule")
    generate(later)
    assert exports(tmp_path) == kept and label(later, saved, "dedī")["review_status"] == "withheld"


def test_an_earlier_export_brings_both_checkpoints_into_a_stream_without_any(tmp_path: Path) -> None:
    source, _, kept = exported_nouns(tmp_path)
    later = tmp_path / "later.csv"
    for suffix in ("", ".latinitas.json"):
        shutil.copy(f"{source}{suffix}", f"{later}{suffix}")
    confirm(later, "--new", "Schule")
    shown = generate(later, exit_code=2)
    assert "If FILE also has a nominal checkpoint, add `--adopt-state nominal-checkpoint`" in shown
    assert "If FILE has a decision file next to it, add `--adopt-state claims`" in shown
    follow(commands(shown)[0], "--adopt-state", "nominal-checkpoint", "--adopt-state", "claims", FILE=source)
    generate(later)
    assert exports(tmp_path) == kept


@pytest.mark.parametrize("kind", ["checkpoint", "nominal-checkpoint"])
def test_the_advice_for_an_unconfirmed_file_keeps_the_named_checkpoint(kind: str, tmp_path: Path) -> None:
    source, _, _ = exported_nouns(tmp_path)
    confirm(exported_copy(source, "other.csv"), "--new", "Andere", "--adopt-state")
    own, usual = tmp_path / "own.json", adjacent(source, kind)
    # The file next to the deck is older and knows no card.
    shutil.copy(usual, own)
    usual.write_text(json.dumps(json.loads(usual.read_text()) | {"objects": []}))
    older, newer = usual.read_bytes(), own.read_bytes()
    assert older != newer
    (start,) = commands(generate(source, f"--{kind}", own, exit_code=2))
    assert start[-3:] == [f"--{kind}", str(own), "--adopt-state"]
    follow(start, NAME="Schule")
    # The checkpoint of the other stream has another scope, so only that of the new one can be the same.
    held = [path.read_bytes() for path in (tmp_path / "profile.json.streams").glob(f"stream-*/{kind}.json")]
    assert len(held) == 2 and held.count(newer) == 1
    assert (usual.read_bytes(), own.read_bytes()) == (older, newer)
    # A file that does not exist yet cannot be copied, and no command would accept one of another kind.
    third = exported_copy(source, "third.csv")
    decisions = adjacent(source, "claims")
    shown = generate(third, f"--{kind}", decisions, exit_code=2)
    assert f"{decisions} is a file with recorded decisions" in shown and not commands(shown)
    shown = generate(third, f"--{kind}", tmp_path / "new.json", exit_code=2)
    assert f"--{kind}" not in commands(shown)[-1] and f"There is no file {tmp_path / 'new.json'}" in shown
    # Nor one that is damaged, has another scope or belongs to another stream.
    damaged = tmp_path / "damaged.json"
    damaged.write_text("{")
    (held_by_other, _) = (tmp_path / "profile.json.streams").glob(f"stream-*/{kind}.json")
    for unfit in (damaged, own, held_by_other):
        shown = generate(third, f"--{kind}", unfit, exit_code=2)
        assert str(unfit) in shown and "or leave out the option" in shown and not commands(shown)


@pytest.mark.parametrize("kind", ["checkpoint", "nominal-checkpoint"])
def test_decisions_at_a_checkpoint_place_are_named_before_the_ways_into_a_stream(kind: str, tmp_path: Path) -> None:
    source, saved, _ = exported_nouns(tmp_path)
    confirm(exported_copy(source, "other.csv"), "--new", "Andere", "--adopt-state")
    claims = adjacent(source, "claims")
    claims.replace(adjacent(source, kind))
    shown = generate(source, exit_code=2)
    assert f"Rename it to {claims}, the place for decisions, then repeat the command" in shown and not commands(shown)
    adjacent(source, kind).rename(claims)
    follow(commands(generate(source, exit_code=2))[-1], NAME="Schule")
    assert label(source, saved, "dedī")["review_status"] == "withheld"


OTHER_STATE = (
    '{"format": "latinitas-observed-baseline", "version": 1, "anchors": {}}',
    '{"format": "latinitas-review-mandate", "version": 1}',
    '{"version": 1, "decisions": []}',
)


@pytest.mark.parametrize("kind", ["checkpoint", "nominal-checkpoint"])
@pytest.mark.parametrize("package_source", [False, True])
def test_an_approval_replaces_a_wrong_checkpoint_but_no_other_state(
    kind: str, package_source: bool, tmp_path: Path
) -> None:
    if package_source:
        source, saved = deck(tmp_path, "a.apkg", saved=profile(**GUID, nominal=NOMINAL)), tmp_path / "profile.json"
        record(source, saved, {"dedī": "withheld"})
        generate(source, *BOTH)
    else:
        source, saved, _ = exported_nouns(tmp_path)
    place, claims = adjacent(source, kind), adjacent(source, "claims")
    for content in OTHER_STATE:
        place.write_text(content)
        before = files(tmp_path)
        shown = generate(source, *BOTH, exit_code=2)
        assert f"The file {place} is" in shown and "Rename it to a name that no file has yet, then repeat" in shown
        assert files(tmp_path) == before
    other = adjacent(source, KINDS[1 - KINDS.index(kind)]).read_text()
    for content in ("{", '{"a": 1}', other):
        place.write_text(content)
        generate(source, *BOTH)
        assert PriorExportCheckpoint.load(place).note_family != json.loads(other)["note_family"]
    claims.replace(place)
    before = files(tmp_path)
    place.chmod(0)
    if not os.access(place, os.R_OK):
        assert "cannot be opened, so it may hold decisions" in generate(source, *BOTH, exit_code=2)
    place.chmod(0o600)
    shown = generate(source, *BOTH, exit_code=2)
    assert f"Rename it to {claims}, the place for decisions, then repeat the command" in shown
    assert files(tmp_path) == before
    place.rename(claims)
    generate(source, *BOTH)
    assert label(source, saved, "dedī")["review_status"] == "withheld"


@pytest.mark.parametrize("by_row", [False, True])
def test_an_identity_file_at_a_checkpoint_place_goes_back_before_a_new_scope(by_row: bool, tmp_path: Path) -> None:
    source, saved, _ = exported_nouns(tmp_path, by_row=by_row)
    identity, place = Path(f"{source}.latinitas.json"), adjacent(source, "checkpoint")
    # The identity file has replaced the verb checkpoint, so the export is that of a deck without one.
    place.unlink()
    generate(source, *BOTH)
    expected = exports(tmp_path)
    identity.replace(place)
    before = files(tmp_path)
    shown = generate(source, "--approve-scope", *BOTH, *(ROWS if by_row else ()), exit_code=2)
    assert f"If it is the one of this CSV, rename it to {identity}, then repeat the command without" in shown
    assert files(tmp_path) == before and ("and --approve-allocation" in shown) == by_row
    place.rename(identity)
    generate(source, *BOTH)
    assert exports(tmp_path) == expected and label(source, saved, "dedī")["review_status"] == "withheld"


def unscoped(identity: Path) -> None:
    """Turn an identity file into the older format."""
    state = json.loads(identity.read_text())
    del state["source_scope"]
    identity.write_text(json.dumps(state | {"schema_version": 1}))


@pytest.mark.parametrize("by_row", [False, True])
def test_a_new_scope_never_replaces_the_identity_file_of_another_csv(by_row: bool, tmp_path: Path) -> None:
    source, _, _ = exported_nouns(tmp_path, by_row=by_row)
    identity = Path(f"{source}.latinitas.json")
    unscoped(identity)
    later, link, folder = tmp_path / "later.csv", tmp_path / "ids.json", tmp_path / "folder"
    later.write_text(source.read_text().replace("Teil", "Anderes"))
    link.symlink_to(identity.name)
    folder.mkdir()
    entries = (entry["source_identity"] for entry in json.loads(identity.read_text())["entries"])
    gone = [part for entry in entries for part in ("--approve-removal", entry)]
    approvals = ("--approve-scope", *BOTH, *((*ROWS, *gone) if by_row else ()))
    before = files(tmp_path)
    copy = Path(f"{later}.latinitas.json")
    for place in (copy, "a name that no file has yet"):
        for named in (identity, link, folder / ".." / identity.name):
            shown = generate(later, "--manifest", named, *approvals, exit_code=2)
            assert f"{identity.name} belongs to another CSV, " in shown and f"{source.name}. " in shown
            assert f"Copy it to {place}, then repeat the command and name the copy with --manifest" in shown
            assert files(tmp_path) == before
        shutil.copy(identity, copy)
        before = files(tmp_path)
    generate(later, "--manifest", copy, *approvals)
    after = files(tmp_path)
    assert {name for name in before if before[name] != after[name]} == {copy.name, "out.csv"}
    # The file at the place of this CSV is its own, also through a link, and a lost CSV needs its file no more.
    generate(source, "--manifest", link, "--approve-scope", *BOTH)
    source.rename(tmp_path / "renamed.csv")
    generate(tmp_path / "renamed.csv", "--manifest", identity, "--approve-scope", *BOTH)
    assert json.loads(identity.read_text())["source_scope"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root can open every folder")
def test_a_csv_that_cannot_be_looked_up_still_keeps_its_identity_file(tmp_path: Path) -> None:
    source, _, _ = exported_nouns(tmp_path)
    identity, later, private = Path(f"{source}.latinitas.json"), tmp_path / "later.csv", tmp_path / "private"
    unscoped(identity)
    shutil.copy(source, later)
    private.mkdir()
    source.rename(private / "source.csv")
    source.symlink_to("private/source.csv")
    before = identity.read_bytes()
    private.chmod(0)
    try:
        shown = generate(later, "--manifest", identity, "--approve-scope", exit_code=2)
    finally:
        private.chmod(0o700)
    assert "belongs to another CSV" in shown and identity.read_bytes() == before


def test_another_spelling_of_the_identity_file_counts_on_a_disk_that_ignores_case(tmp_path: Path) -> None:
    source, _, _ = exported_nouns(tmp_path)
    identity, later = Path(f"{source}.latinitas.json"), tmp_path / "later.csv"
    unscoped(identity)
    shutil.copy(source, later)
    # Hard links give the other names of the one file that such a disk has.
    os.link(source, tmp_path / "SOURCE.CSV")
    for name in ("SOURCE.CSV.latinitas.json", "SOURCE.CSV.LATINITAS.JSON"):
        os.link(identity, tmp_path / name)
    before = files(tmp_path)
    shown = generate(later, "--manifest", tmp_path / "SOURCE.CSV.LATINITAS.JSON", "--approve-scope", exit_code=2)
    assert "belongs to another CSV" in shown and files(tmp_path) == before


@pytest.mark.parametrize("kind", ["checkpoint", "nominal-checkpoint"])
def test_approvals_with_a_new_scope_leave_misplaced_decisions_and_say_what_they_need(kind: str, tmp_path: Path) -> None:
    source, _, kept = exported_nouns(tmp_path)
    later = tmp_path / "later.csv"
    shutil.copy(source, later)
    shutil.copy(adjacent(source, "claims"), adjacent(later, kind))
    before = files(tmp_path)
    told = generate(later, "--approve-scope", *BOTH, exit_code=2).rpartition("Error: ")[2]
    assert generate(later, "--approve-scope", exit_code=2).rpartition("Error: ")[2] == told
    assert files(tmp_path) == before
    moved = f"rename {adjacent(later, kind)} to {adjacent(later, 'claims')}"
    needed = [f"restore {later}.latinitas.json", *(str(adjacent(later, k)) for k in KINDS[:2])]
    assert told.index(moved) < told.index(needed[0]) < told.rindex(needed[1]) < told.rindex(needed[2])
    adjacent(later, kind).rename(adjacent(later, "claims"))
    for suffix in (".latinitas.json", SUFFIX["checkpoint"], SUFFIX["nominal-checkpoint"]):
        shutil.copy(f"{source}{suffix}", f"{later}{suffix}")
    assert "without --approve-scope" in told
    generate(later, *BOTH)
    assert exports(tmp_path) == kept


@pytest.mark.parametrize("approved", [False, True])
def test_a_copied_csv_of_a_stream_takes_the_identity_file_as_advised(approved: bool, tmp_path: Path) -> None:
    source, saved, kept = exported_nouns(tmp_path)
    confirm(source, "--new", "Schule", "--adopt-state")
    later = source.with_name("later.csv")
    shutil.copy(source, later)
    shown = generate(later, *(("--approve-scope",) if approved else ()), exit_code=0 if approved else 2)
    told = shown.rpartition("Nominal output: " if approved else "Error: ")[2]
    way = told.splitlines()[1]
    assert "in a source stream" in way and ("rename" in way) == approved
    if approved:
        set_aside(way, later)
    (target,) = re.findall(r"copy the identity file EARLIER\.latinitas\.json .*? to (\S+)\. ", way)
    assert not Path(target).exists()
    shutil.copy(f"{source}.latinitas.json", target)
    generate(later)
    assert exports(tmp_path) == kept and label(later, saved, "dedī")["review_status"] == "withheld"


ROWS = [part for row in range(3) for part in ("--approve-allocation", str(row))]


def exported_nouns(folder: Path, *, by_row: bool = False) -> tuple[Path, Path, tuple[bytes, ...]]:
    """A CSV deck with a noun and a rejection, its profile, and both files of its last export."""
    entries = [
        ("amāre, amō, amāvī, amātum", "Verb"),
        ("dare, dō, dedī, datum", "Verb"),
        ("īnsula, īnsulae f.", "Subst"),
    ]
    source, saved = write_deck(
        folder, entries, nominal_profile(source_identity={"strategy": "manifest"}) if by_row else None
    )
    generate(source, "--approve-scope", "--approve-fresh-nominal-import", *(ROWS if by_row else ()))
    record(source, saved, {"dedī": "withheld"})
    generate(source)
    return source, saved, exports(folder)


def exports(folder: Path) -> tuple[bytes, ...]:
    return tuple((folder / name).read_bytes() for name in ("out.csv", "out.nominal.csv"))


def set_aside(way: str, source: Path, *others: Path) -> None:
    """Rename the files that this line of an advice says are in the way."""
    named = way.partition(": rename ")[2].partition(" to names that no file has yet")[0]
    paths = [Path(f"{source}.latinitas.json"), adjacent(source, "checkpoint"), *others]
    assert re.split(", | and ", named) == [str(path) for path in paths]
    for path in paths:
        path.rename(path.with_name(f"aside-{path.name}"))


@pytest.mark.parametrize("by_row", [False, True])
@pytest.mark.parametrize("nominal", ["missing", "kept", "option"])
@pytest.mark.parametrize("renamed", [False, True])
def test_the_advice_after_a_new_scope_makes_room_for_the_earlier_files(
    renamed: bool, nominal: str, by_row: bool, tmp_path: Path
) -> None:
    source, saved, kept = exported_nouns(tmp_path, by_row=by_row)
    earlier = {path.name: path.read_bytes() for path in tmp_path.glob("source.csv.*") if path.suffix != ".lock"}
    current = source.with_name("later.csv") if renamed else source
    state = [f"{current}{suffix}" for suffix in (".latinitas.json", SUFFIX["checkpoint"], SUFFIX["nominal-checkpoint"])]
    if renamed:
        shutil.copy(source, current)
    else:
        for path in state:
            Path(path).unlink()
    option: tuple[object, ...] = ()
    present: tuple[Path, ...] = ()
    if nominal != "missing":
        present = (tmp_path / "own.json" if nominal == "option" else Path(state[2]),)
        present[0].write_bytes(earlier[f"source.csv{SUFFIX['nominal-checkpoint']}"])
        option = ("--nominal-checkpoint", present[0]) if nominal == "option" else ()
    told = generate(current, "--approve-scope", *option, *(ROWS if by_row else ())).rpartition("Nominal output: ")[2]
    assert "This run gave the CSV a new source scope and wrote" in told and "do not import the verb CSV" in told
    (way,) = (line for line in told.splitlines() if ("under another name" if renamed else "under this name") in line)
    # A file that an option names can belong to the earlier export, so it stays, and the option is left out.
    left_out = ["--nominal-checkpoint"] if renamed and nominal == "option" else []
    set_aside(way, current, *(present if renamed and not left_out else ()))
    dropped = ["--approve-scope", *(["--approve-allocation"] if by_row else []), *left_out]
    assert re.split(", | and ", re.split(r"\.(?: |$)", way.partition("repeat the command without ")[2])[0]) == dropped
    steps = way.partition("no file has yet")[2].partition("Then repeat")[0].partition(" can stay ")[0]
    if renamed:
        copies = re.findall(r"EARLIER(\S+) to (\S+?)[,.]? ", steps)
        assert len(copies) == 4
    else:
        restored = steps.partition(" from a backup")[0]
        copies = [(path.removeprefix(str(current)), path) for path in state if path in restored]
        assert len(copies) == (3 if nominal == "missing" else 2)
    for suffix, target in copies:
        assert not Path(target).exists()
        Path(target).write_bytes(earlier[f"source.csv{suffix}"])
    generate(current, *(() if left_out else option))
    assert exports(tmp_path) == kept and label(current, saved, "dedī")["review_status"] == "withheld"


@pytest.mark.parametrize("by_row", [False, True])
@pytest.mark.parametrize("nominal", ["missing", "kept", "option", "both"])
@pytest.mark.parametrize("streams", [False, True])
def test_the_advice_after_a_new_scope_also_fits_a_first_export(
    streams: bool, nominal: str, by_row: bool, tmp_path: Path
) -> None:
    source, saved, _ = exported_nouns(tmp_path, by_row=by_row)
    if streams:
        confirm(source, "--new", "Schule", "--adopt-state")
    other = source.with_name("other.csv")
    shutil.copy(source, other)
    usual, own = adjacent(other, "nominal-checkpoint"), tmp_path / "own.json"
    named = nominal in ("option", "both")
    for present in ((usual,) if nominal in ("kept", "both") else ()) + ((own,) if named else ()):
        shutil.copy(adjacent(source, "nominal-checkpoint"), present)
    option = ("--nominal-checkpoint", own) if named else ()
    shown = generate(other, "--approve-scope", *option, *(ROWS if by_row else ()))
    assert named or "no earlier checkpoint fits that. If this is the first export, use" in shown
    assert ("If this run writes files, do not import them then, and first rename" in shown) == streams
    (way,) = (line for line in shown.splitlines() if "This is the first export, or" in line)
    assert "new IDs" in way and ("leave out --approve-allocation" in way) == by_row and bool(commands(way)) == streams
    assert (f"It replaces {usual}" in way) == (nominal == "kept" and not streams)
    assert ("leave out --nominal-checkpoint" in way) == named
    assert ("or name a new file with it" in way) == (named and not streams)
    # The approval would replace a file at the usual place that the message says nothing else about.
    set_first = f": rename {usual} to a name that no file has yet, then" in way
    assert set_first == (nominal == "both" or (nominal == "kept" and streams))
    if set_first:
        usual.rename(tmp_path / "aside.json")
    if streams:
        follow(commands(way)[0], NAME="Andere")
    assert "withheld, no file" not in generate(other, "--approve-fresh-nominal-import")
    assert label(other, saved, "dedī")["review_status"] == "open"


def test_the_identity_file_of_a_new_scope_goes_with_its_checkpoint(tmp_path: Path) -> None:
    source, _, _ = exported_nouns(tmp_path)
    adjacent(source, "nominal-checkpoint").unlink()
    told = generate(source).rpartition("Nominal output: ")[2]
    assert f"and {adjacent(source, 'checkpoint')} too unless it comes from that export" in told


def without_the_rejected_card(folder: Path, source_kind: str) -> tuple[Path, tuple[bytes, ...]]:
    """A deck with a rejection whose checkpoints do not know the rejected card, and both files of that export."""
    if source_kind == "package":
        source = deck(folder, "source.apkg", (AMARE, DARE, INSULA), profile(**GUID, nominal=NOMINAL))
        record(source, folder / "profile.json", {"dedī": "withheld"})
    else:
        source, _, _ = exported_nouns(folder, by_row=source_kind == "rows")
        for kind in KINDS[:2]:
            adjacent(source, kind).unlink()
    generate(source, *BOTH)
    return source, exports(folder)


def exported_again(source: Path, *options: object) -> tuple[bytes, ...]:
    """Both files of a new export; one that the run withholds would only be the old file."""
    for name in ("out.csv", "out.nominal.csv"):
        source.with_name(name).unlink(missing_ok=True)
    generate(source, *options)
    return exports(source.parent)


SOURCES = ("ids", "rows", "package")
KINDS_IN_ORDER: tuple[Any, ...] = ("claims", "checkpoint", "nominal-checkpoint")


@pytest.mark.parametrize("source_kind", SOURCES)
def test_decisions_at_the_nominal_place_stop_every_run_until_they_are_back(source_kind: str, tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, source_kind)
    claims, nominal = adjacent(source, "claims"), adjacent(source, "nominal-checkpoint")
    evidence = nominal.read_bytes()
    claims.replace(nominal)
    before = files(tmp_path)
    for approvals in ((), BOTH[:1], BOTH[1:], BOTH):
        shown = generate(source, *approvals, exit_code=2).rpartition("Error: ")[2]
        assert f"The file {nominal} is a file with recorded decisions" in shown and f"{claims}, " in shown
        assert "ename it to" in shown and "the place for decisions" in shown and files(tmp_path) == before
    shown = generate(source, "--nominal-checkpoint", nominal, exit_code=2)
    assert "Then repeat the command without --nominal-checkpoint" in shown
    arguments = ("preview", "--input", source, "--profile", tmp_path / "profile.json")
    assert f"no file {claims}, rename it to that" in cli(*arguments)
    report = CliRunner().invoke(app, [*map(str, arguments), "--json"])
    assert json.loads(report.stdout) and "`generate` would write nothing. The file" in report.stderr
    claims.symlink_to("gone.json")
    for approvals in ((), BOTH):
        shown = generate(source, *approvals, exit_code=2)
        assert f"rename the link {claims} to a name that no file has yet, then rename {nominal} to that" in shown
    claims.unlink()
    # Decisions at both places: those at their own place count, and only the nominal CSV waits.
    shutil.copy(nominal, claims)
    assert "withheld, no file was written" in generate(source) and exports(tmp_path)[0] == kept[0]
    nominal.write_bytes(evidence)
    assert exported_again(source) == kept


@pytest.mark.parametrize("new_scope", [False, True])
def test_decisions_named_as_nominal_checkpoint_are_copied_and_never_moved(new_scope: bool, tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "ids")
    named, identity = tmp_path / "decisions.json", Path(f"{source}.latinitas.json")
    adjacent(source, "claims").rename(named)
    identity_bytes = identity.read_bytes()
    if new_scope:
        identity.unlink()
    before = files(tmp_path)
    options = ("--nominal-checkpoint", named, *(("--approve-scope",) if new_scope else ()))
    shown = generate(source, *options, exit_code=2).rpartition("Error: ")[2]
    assert files(tmp_path) == before and "rename" not in shown
    assert re.search(rf"If it holds those of this deck.* copy \S+ to {adjacent(source, 'claims')}\b", shown)
    assert "leave out --nominal-checkpoint" in shown and (f"restore {identity} from a backup" in shown) == new_scope
    shutil.copy(named, adjacent(source, "claims"))
    identity.write_bytes(identity_bytes)
    assert exported_again(source) == kept


@pytest.mark.parametrize("place", ["beside", "stream", "stream with an option"])
def test_decisions_at_the_nominal_place_of_a_stream_reach_it_as_advised(place: str, tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    claims, beside = adjacent(source, "claims"), adjacent(source, "nominal-checkpoint")
    decisions, evidence = claims.read_bytes(), beside.read_bytes()
    claims.unlink()
    if place == "beside":
        beside.unlink()
    confirm(source, "--new", "Schule", "--adopt-state")
    wrong, step = beside, "rename"
    options: tuple[object, ...] = ()
    if place != "beside":
        wrong, step = stream_file(tmp_path, "nominal-checkpoint.json"), "copy"
    if place == "stream with an option":
        own = tmp_path / "own.json"
        own.write_text(json.dumps(json.loads(evidence) | {"source_stream": stream_directory(tmp_path).name}))
        options = ("--nominal-checkpoint", own)
    wrong.write_bytes(decisions)
    before = files(tmp_path)
    shown = generate(source, *options, exit_code=2).rpartition("Error: ")[2]
    assert files(tmp_path) == before
    assert f"If there is still no file {claims}, {step} it to that" in shown
    (shutil.move if step == "rename" else shutil.copy)(wrong, claims)
    follow(commands(shown)[0])
    generate(source, *options)
    assert (
        exports(tmp_path)[0] == kept[0]
        and label(source, tmp_path / "profile.json", "dedī")["review_status"] == "withheld"
    )


def test_a_stream_keeps_the_choice_to_ignore_a_file_next_to_the_input(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    claims, beside = adjacent(source, "claims"), adjacent(source, "nominal-checkpoint")
    decisions = claims.read_bytes()
    confirm(
        source,
        "--new",
        "Schule",
        "--adopt-state",
        "checkpoint",
        "nominal-checkpoint",
        "--ignore-adjacent-state",
        "claims",
    )
    stored, held = stream_directory(tmp_path) / "claims.json", stream_file(tmp_path, "nominal-checkpoint.json")
    verbs = stream_file(tmp_path, "checkpoint.json")
    evidence, verb_evidence = held.read_bytes(), verbs.read_bytes()
    beside.write_bytes(decisions)
    confirm(source, "--continue", "Schule", "--ignore-adjacent-state", "nominal-checkpoint")
    assert "Nominal output: " in generate(source)
    # At the place of the stream itself, nobody ignored them, and the ignored file stays where it is.
    held.write_bytes(decisions)
    shown = generate(source, exit_code=2).rpartition("Error: ")[2]
    assert f"If there is still no file {stored}, copy it to that" in shown and not commands(shown)
    shutil.copy(held, stored)
    held.write_bytes(evidence)
    verbs.write_bytes(verb_evidence)
    assert exported_again(source) == kept and claims.read_bytes() == decisions


@pytest.mark.parametrize("source_kind", SOURCES)
@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize("first", ["generate", "preview"])
def test_lost_decisions_come_back_with_both_checkpoints(
    first: str, renamed: bool, source_kind: str, tmp_path: Path
) -> None:
    source, kept = without_the_rejected_card(tmp_path, source_kind)
    earlier = {kind: adjacent(source, kind).read_bytes() for kind in KINDS}
    current = source.with_stem("later") if renamed else source
    claims, verbs, nominal = (adjacent(current, kind) for kind in ("claims", "checkpoint", "nominal-checkpoint"))
    if renamed:
        for suffix in ("", ".latinitas.json", SUFFIX["checkpoint"]):
            if Path(f"{source}{suffix}").exists():
                shutil.copy(f"{source}{suffix}", f"{current}{suffix}")
    else:
        claims.unlink()
        nominal.unlink()
    if first == "generate":
        shown = generate(current).rpartition("Nominal output: ")[2]
        assert exports(tmp_path)[0] != kept[0]
    else:
        before = files(tmp_path)
        arguments = ("preview", "--input", str(current), "--profile", str(tmp_path / "profile.json"))
        shown = cli(*arguments)
        assert files(tmp_path) == before
    (way,) = (line for line in shown.splitlines() if "Only then see to the nominal checkpoint" in line)
    assert "does not know cards that you exported after EARLIER" in way
    copies = dict(re.findall(r"EARLIER(\S+) to (\S+?)[,.]? ", way))
    assert copies == {SUFFIX["claims"]: str(claims), SUFFIX["checkpoint"]: str(verbs)}
    if first == "generate":
        assert "do not import the verb CSV of this run" in way
        assert way.index(f"rename {verbs} to a name") < way.index(f"put {claims} and the verb checkpoint {verbs} of")
        verbs.rename(tmp_path / "aside.json")
    else:
        # Before a run, the verb checkpoint can be newer than that of the earlier export, so it stays.
        assert way.index(f"put {claims} back from a backup before you run") < way.index("has already run without it")
        assert way.index("has already run without it") < way.index(f"rename {verbs} to a name")
        assert "only if `generate` has already run, EARLIER.latinitas-cards.json" in way
        assert way in CliRunner().invoke(app, [*arguments, "--json"]).stderr
        del copies[SUFFIX["checkpoint"]]
    for suffix, target in copies.items():
        assert not Path(target).exists()
        Path(target).write_bytes(earlier["claims" if suffix == SUFFIX["claims"] else "checkpoint"])
    shown = generate(current)
    assert exports(tmp_path)[0] == kept[0] and "If you had recorded decisions, " not in shown
    assert str(nominal) in shown.rpartition("Nominal output: ")[2]
    nominal.write_bytes(earlier["nominal-checkpoint"])
    assert exported_again(current) == kept


def test_lost_decisions_come_back_to_the_files_that_options_name(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "ids")
    state = {"manifest": ".latinitas.json", "checkpoint": SUFFIX["checkpoint"]}
    options = [part for name in state for part in (f"--{name}", str(tmp_path / f"{name}.json"))]
    for name, suffix in state.items():
        Path(f"{source}{suffix}").rename(tmp_path / f"{name}.json")
    claims, verbs, nominal = adjacent(source, "claims"), tmp_path / "checkpoint.json", tmp_path / "nominal.json"
    backup = {claims: claims.read_bytes(), verbs: verbs.read_bytes()}
    evidence = adjacent(source, "nominal-checkpoint").read_bytes()
    for path in (claims, adjacent(source, "nominal-checkpoint")):
        path.unlink()
    options += ["--nominal-checkpoint", str(nominal)]
    (way,) = (line for line in generate(source, *options).splitlines() if line.startswith("- If you had recorded"))
    assert f"first rename {verbs} to a name" in way and "only a backup has the right one" in way
    named = re.search(r"then put (\S+) and the verb checkpoint (\S+) of", way)
    assert named and {Path(path) for path in named.groups()} == set(backup)
    verbs.unlink()
    for path, content in backup.items():
        path.write_bytes(content)
    nominal.write_bytes(evidence)
    assert exported_again(source, *options) == kept


def test_no_later_step_copies_over_decisions_that_are_back(tmp_path: Path) -> None:
    source, _ = without_the_rejected_card(tmp_path, "package")
    adjacent(source, "claims").unlink()
    copy = adjacent(source, "nominal-checkpoint").rename(tmp_path / "copy.json")
    for options in ((), ("--nominal-checkpoint", copy)):
        shown = generate(source, *options).rpartition("Nominal output: ")[2]
        assert shown.count("EARLIER.claims.json") == 1
        assert "copy the decision file" not in generate(source, *options)
        assert shown.index("If you had recorded decisions, ") < shown.index("You only have a copy of the checkpoint")


@pytest.mark.parametrize(("beside", "linked"), [(False, False), (True, False), (True, True)])
def test_a_stream_finds_its_lost_decisions_at_the_nominal_place(beside: bool, linked: bool, tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    confirm(source, "--new", "Schule", "--adopt-state")
    claims, nominal = (stream_file(tmp_path, f"{kind}.json") for kind in ("claims", "nominal-checkpoint"))
    if beside:
        nominal = adjacent(source, "nominal-checkpoint")
    claims.replace(nominal)
    step = f"copy it to {claims}, then repeat the command"
    if linked:
        claims.symlink_to("gone.json")
        step = f"rename the link {claims} to a name that no file has yet, then copy {nominal} to {claims}, then repeat"
    shown = generate(source, exit_code=2)
    assert "review_state_lost" in shown and step in shown
    assert shown.index(step) < shown.index("--without-state")
    if linked:
        claims.rename(tmp_path / "aside")
    shutil.copy(nominal, claims)
    generate(source)
    assert exports(tmp_path) == kept


def test_a_stream_without_decisions_names_them_before_its_own_commands(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    backup = {kind: adjacent(source, kind).read_bytes() for kind in KINDS}
    adjacent(source, "claims").unlink()
    confirm(source, "--new", "Schule", "--adopt-state")
    stream_file(tmp_path, "nominal-checkpoint.json").write_text("{")
    for shown in (cli("preview", "--input", source, "--profile", tmp_path / "profile.json"), generate(source)):
        assert shown.index("first follow the end of the output") < shown.index("--replace-state")
    (way,) = (line for line in shown.splitlines() if line.startswith("- If you had recorded decisions"))
    earlier = tmp_path / "earlier.apkg"
    shutil.copy(source, earlier)
    for kind, content in backup.items():
        adjacent(earlier, kind).write_bytes(content)
    follow(commands(way)[0], FILE=earlier)
    assert exported_again(source) == kept


def in_a_stream_without_decisions(tmp_path: Path, source_kind: str = "package") -> tuple[Path, Any, bytes]:
    """A stream that never held decisions; those of its last good export have no place yet."""
    source, kept = without_the_rejected_card(tmp_path, source_kind)
    decisions = adjacent(source, "claims").read_bytes()
    adjacent(source, "claims").unlink()
    confirm(source, "--new", "Schule", "--adopt-state")
    return source, kept, decisions


@pytest.mark.parametrize("damage", ["lost", "damaged"])
def test_a_verb_checkpoint_of_a_stream_does_not_hide_misplaced_decisions(damage: str, tmp_path: Path) -> None:
    source, kept, decisions = in_a_stream_without_decisions(tmp_path)
    claims, verbs, nominal = (stream_directory(tmp_path) / f"{kind}.json" for kind in KINDS_IN_ORDER)
    nominal.write_bytes(decisions)
    verbs.unlink() if damage == "lost" else verbs.write_text("{")
    before = files(tmp_path)
    shown = generate(source, *BOTH, exit_code=2)
    assert files(tmp_path) == before
    copied = f"The file {nominal} is a file with recorded decisions, not a nominal checkpoint. If they are those"
    assert shown.index(copied) < shown.index(f"copy it to {claims}, then repeat") < shown.index("--replace-state")
    shutil.copy(nominal, claims)
    shown = generate(source, exit_code=2)
    assert "recorded decisions" not in shown
    follow(commands(shown)[0], FILE=source)
    assert exported_again(source) == kept


def test_decisions_copied_into_a_stream_by_hand_are_missed_when_they_are_gone(tmp_path: Path) -> None:
    source, kept, decisions = in_a_stream_without_decisions(tmp_path)
    claims, verbs, record_file = (stream_directory(tmp_path) / f"{n}.json" for n in ("claims", "checkpoint", "stream"))
    evidence = verbs.read_bytes()
    generate(source)
    assert "claims" not in json.loads(record_file.read_text())["holds"]
    claims.write_bytes(decisions)
    verbs.write_bytes(evidence)
    before = files(tmp_path)
    cli("preview", "--input", source, "--profile", tmp_path / "profile.json")
    assert files(tmp_path) == before
    assert exported_again(source) == kept
    claims.unlink()
    before = files(tmp_path)
    shown = generate(source, exit_code=2)
    assert "review_state_lost" in shown and files(tmp_path) == before
    follow(next(c for c in commands(shown) if "--without-state" in c), FILE=source)
    generate(source)
    assert "claims" not in json.loads(record_file.read_text())["holds"]


def test_a_later_export_does_not_replace_decisions_in_the_stream(tmp_path: Path) -> None:
    source, kept, decisions = in_a_stream_without_decisions(tmp_path)
    claims, nominal = (stream_directory(tmp_path) / f"{kind}.json" for kind in ("claims", "nominal-checkpoint"))
    nominal.write_bytes(decisions)
    later = deck(tmp_path, "later.apkg", (INSULA, DARE, AMARE), profile(**GUID, nominal=NOMINAL))
    shown = confirm(later, "--continue", "Schule", exit_code=1)
    assert shown.index(f"copy it to {claims}, then repeat the command") < shown.index("--replace-state")
    # Who runs a command without that step is told what stops counting.
    before = files(tmp_path)
    asked = cli("streams", *(source if part == "FILE" else part for part in commands(shown)[0]), *SAID)
    assert f"The decisions in {nominal} do not count" in asked and "1 rejection(s)" in asked
    for path, content in before.items():
        (tmp_path / path).write_bytes(content)
    shutil.copy(nominal, claims)
    follow(commands(confirm(later, "--continue", "Schule", exit_code=1))[0], FILE=source)
    confirm(later, "--continue", "Schule")
    generate(later)
    assert label(later, tmp_path / "profile.json", "dedī")["review_status"] == "withheld"
    assert exported_again(source) == kept


def test_an_unlisted_verb_checkpoint_does_not_hide_misplaced_decisions(tmp_path: Path) -> None:
    source, kept, decisions = in_a_stream_without_decisions(tmp_path)
    claims, verbs, nominal = (adjacent(source, kind) for kind in KINDS_IN_ORDER)
    nominal.write_bytes(decisions)
    own = stream_file(tmp_path, "checkpoint.json")
    lost = own.rename(tmp_path / "lost.json")
    assert "needs a choice" not in generate(source, exit_code=2)
    lost.rename(own)
    verbs.write_text(verbs.read_text() + "\n")
    before = files(tmp_path)
    shown = generate(source, exit_code=2).rpartition("Error: ")[2]
    assert files(tmp_path) == before
    assert f"If there is still no file {claims}, rename it to that" in shown and "--adopt-state claims" in shown
    assert f"needs a choice about {verbs}" in shown
    # Who ignores the file instead is told what stops counting.
    ignored = confirm(
        source, "--continue", "Schule", "--ignore-adjacent-state", "nominal-checkpoint", "--replace-state", "checkpoint"
    )
    assert f"The decisions in {nominal} do not count" in ignored and "1 rejection(s)" in ignored
    nominal.rename(claims)
    follow(commands(shown)[0])
    assert exported_again(source) == kept


@pytest.mark.parametrize("choice", ["--replace-state", "--ignore-adjacent-state"])
def test_the_command_for_misplaced_decisions_names_a_further_choice(choice: str, tmp_path: Path) -> None:
    source, kept, decisions = in_a_stream_without_decisions(tmp_path)
    claims, verbs = adjacent(source, "claims"), adjacent(source, "checkpoint")
    stream_file(tmp_path, "nominal-checkpoint.json").write_bytes(decisions)
    further = f"needs a choice about {verbs}"
    assert further not in generate(source, exit_code=2)
    verbs.write_text(verbs.read_text() + "\n")
    shown = generate(source, exit_code=2)
    assert further in shown
    assert "`--replace-state checkpoint`" in shown and "`--ignore-adjacent-state checkpoint`" in shown
    claims.write_bytes(decisions)
    follow(commands(shown)[-1], choice, "checkpoint")
    assert exported_again(source, "--approve-fresh-nominal-import") == kept


def test_a_named_verb_checkpoint_does_not_hide_misplaced_decisions(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    claims, verbs, nominal = (adjacent(source, kind) for kind in KINDS_IN_ORDER)
    copy, evidence = verbs.rename(tmp_path / "copy.json"), nominal.read_bytes()
    claims.replace(nominal)
    shown = generate(source, "--checkpoint", copy, exit_code=2)
    assert f"If there is still no file {claims}, rename it to that" in shown
    # The command for a new stream meets the same file.
    shown = confirm(source, "--new", "Schule", "--checkpoint", copy, "--adopt-state", exit_code=1)
    assert f"rename {nominal} to {claims}, the place for decisions, then repeat the command." in shown
    kinds = ("--adopt-state", "checkpoint", "nominal-checkpoint")
    shown = confirm(source, "--new", "Schule", "--checkpoint", copy, *kinds, exit_code=1)
    assert "repeat the command, but choose --adopt-state for claims and nothing for nominal-checkpoint" in shown
    named = confirm(source, "--new", "Schule", "--nominal-checkpoint", nominal, "--adopt-state", exit_code=1)
    assert f"copy {nominal} to {claims}" in named and "leave out --nominal-checkpoint" in named
    nominal.rename(claims)
    shown = generate(source, "--checkpoint", copy, exit_code=2)
    nominal.write_bytes(evidence)
    follow(commands(shown)[-1], NAME="Schule")
    assert exported_again(source) == kept


def test_decisions_at_a_wrong_place_do_not_replace_those_of_the_stream(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    claims, nominal = adjacent(source, "claims"), adjacent(source, "nominal-checkpoint")
    confirm(source, "--new", "Schule", "--adopt-state")
    claims.unlink()
    older = '{"version": 1, "decisions": []}'
    nominal.write_text(older)
    counting = f"The decisions in {stream_file(tmp_path, 'claims.json')} count, so"
    for choice in (("--replace-state",), ("--replace-state", "nominal-checkpoint")):
        shown = confirm(source, "--continue", "Schule", *choice, exit_code=1)
        assert f"{counting} choose --ignore-adjacent-state nominal-checkpoint" in shown and "rename" not in shown
    claims.write_text("{")
    shown = confirm(source, "--continue", "Schule", "--replace-state", exit_code=1)
    assert f"{counting} choose --ignore-adjacent-state nominal-checkpoint" in shown and "rename" not in shown
    claims.unlink()
    option = ("--nominal-checkpoint", nominal.rename(tmp_path / "older.json"), "--replace-state", "nominal-checkpoint")
    assert f"{counting} leave out --nominal-checkpoint" in confirm(source, "--continue", "Schule", *option, exit_code=1)
    nominal.write_text(older)
    confirm(source, "--continue", "Schule", "--ignore-adjacent-state", "nominal-checkpoint")
    assert exported_again(source) == kept


@pytest.mark.parametrize("known", [False, True])
def test_ignored_decisions_are_not_said_to_count(known: bool, tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    claims, nominal = adjacent(source, "claims"), adjacent(source, "nominal-checkpoint")
    evidence = nominal.read_bytes()
    ignore = ("--ignore-adjacent-state", "claims")
    decisions = claims.read_bytes()
    claims.write_text('{"version": 1, "decisions": []}')
    if known:
        confirm(source, "--new", "Schule", "--adopt-state", "checkpoint", "nominal-checkpoint", *ignore)
        nominal.write_bytes(decisions)
        own = stream_directory(tmp_path) / "claims.json"
        shown = confirm(source, "--continue", "Schule", "--replace-state", exit_code=1)
        assert f"copy {nominal} to {own}, then repeat the command" in shown
        shutil.copy(nominal, own)
        shown = confirm(source, "--continue", "Schule", "--replace-state", exit_code=1)
        assert f"The decisions in {own} count, so choose --ignore-adjacent-state nominal-checkpoint" in shown
        confirm(source, "--continue", "Schule", "--ignore-adjacent-state", "nominal-checkpoint")
    else:
        nominal.write_bytes(decisions)
        shown = confirm(source, "--new", "Schule", "--adopt-state", *ignore, exit_code=1)
        assert f"rename {claims} to a name that no file has yet, then rename {nominal} to {claims}, " in shown
        assert "then repeat the command without --ignore-adjacent-state claims" in shown
        kinds = ("--adopt-state", "checkpoint", "nominal-checkpoint")
        shown = confirm(source, "--new", "Schule", *kinds, *ignore, exit_code=1)
        assert "but choose --adopt-state for claims and nothing for nominal-checkpoint" in shown
        claims.unlink()
        nominal.rename(claims)
        nominal.write_bytes(evidence)
        confirm(source, "--new", "Schule", "--adopt-state")
    assert exported_again(source) == kept


def test_decisions_that_a_command_copies_count_before_those_at_a_wrong_place(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    claims, nominal = adjacent(source, "claims"), adjacent(source, "nominal-checkpoint")
    evidence = nominal.read_bytes()
    nominal.write_text('{"version": 1, "decisions": []}')
    shown = confirm(source, "--new", "Schule", "--adopt-state", exit_code=1)
    assert f"The decisions in {claims} count, so choose --ignore-adjacent-state nominal-checkpoint" in shown
    assert "rename" not in shown
    # A copy of the decisions that the command takes over loses nothing.
    nominal.write_bytes(claims.read_bytes())
    ignore = ("--ignore-adjacent-state", "nominal-checkpoint")
    assert "0 rejection(s)" in confirm(source, "--new", "Schule", "--adopt-state", *ignore)
    nominal.write_bytes(evidence)
    confirm(source, "--continue", "Schule", "--adopt-state", "nominal-checkpoint")
    assert exported_again(source) == kept


@pytest.mark.parametrize("named", [False, True])
def test_a_damaged_decision_file_next_to_the_input_is_not_said_to_count(named: bool, tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    claims, nominal = adjacent(source, "claims"), adjacent(source, "nominal-checkpoint")
    evidence = nominal.read_bytes()
    choice = ("--new", "Schule", "--adopt-state", *(KINDS if named else ()))
    other = Path(shutil.copy(claims, tmp_path / "other.json"))
    claims.write_text("{")
    # A real nominal checkpoint next to the input still needs its choice.
    shown = confirm(source, *choice, "--nominal-checkpoint", other, exit_code=1)
    assert f"copy {other} to {claims}" in shown and "nothing for" not in shown
    other.replace(nominal)
    before = files(tmp_path)
    shown = confirm(source, *choice, exit_code=1)
    assert files(tmp_path) == before and " count, so" not in shown and "--ignore-adjacent-state" not in shown
    assert f"{claims} cannot be read as a decision file" in shown
    assert f"rename {claims} to a name that no file has yet, then rename {nominal} to {claims}, " in shown
    assert ("but choose --adopt-state for claims and nothing for nominal-checkpoint" in shown) == named
    claims.unlink()
    nominal.rename(claims)
    confirm(source, *(part for part in choice if part != "nominal-checkpoint"))
    nominal.write_bytes(evidence)
    confirm(source, "--continue", "Schule", "--adopt-state")
    assert exported_again(source) == kept


@pytest.mark.parametrize("beside", ["damaged", "gone"])
def test_decisions_that_a_stream_gave_up_come_back_as_advised(beside: str, tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    claims, nominal = adjacent(source, "claims"), adjacent(source, "nominal-checkpoint")
    decisions, evidence = claims.read_bytes(), nominal.read_bytes()
    confirm(source, "--new", "Schule", "--adopt-state", "--ignore-adjacent-state", "claims")
    nominal.write_bytes(decisions)
    claims.write_text("{") if beside == "damaged" else claims.unlink()
    shown = confirm(source, "--continue", "Schule", "--replace-state", exit_code=1)
    # The stream knows these decisions, so an option for all files would leave them out again.
    assert "repeat the command, but choose --adopt-state for claims and nothing for nominal-checkpoint" in shown
    assert (f"rename {claims} to a name that no file has yet, then" in shown) == (beside == "damaged")
    nominal.replace(claims)
    confirm(source, "--continue", "Schule", "--replace-state", "--adopt-state", "claims")
    nominal.write_bytes(evidence)
    assert exported_again(source) == kept


def test_an_unusable_decision_file_of_a_stream_is_not_said_to_count(tmp_path: Path) -> None:
    source, kept, decisions = in_a_stream_without_decisions(tmp_path)
    claims, nominal = adjacent(source, "claims"), adjacent(source, "nominal-checkpoint")
    own = stream_directory(tmp_path) / "claims.json"
    nominal.write_bytes(decisions)
    own.write_text("{")
    shown = confirm(source, "--continue", "Schule", "--replace-state", exit_code=1)
    assert f"{own} cannot be read as a decision file" in shown and " count, so" not in shown
    own.unlink()
    own.symlink_to("gone.json")
    shown = confirm(source, "--continue", "Schule", "--replace-state", exit_code=1)
    assert f"rename {nominal} to {claims}, the place for decisions, then repeat the command, but choose" in shown
    nominal.rename(claims)
    confirm(source, "--continue", "Schule", "--replace-state", "--adopt-state", "claims")
    assert exported_again(source) == kept


def test_a_valid_nominal_checkpoint_next_to_the_input_replaces_decisions_in_the_stream(tmp_path: Path) -> None:
    source, kept, decisions = in_a_stream_without_decisions(tmp_path)
    beside = adjacent(source, "nominal-checkpoint")
    beside.write_text(beside.read_text() + "\n")
    stream_file(tmp_path, "nominal-checkpoint.json").write_bytes(decisions)
    shown = generate(source, exit_code=2)
    adjacent(source, "claims").write_bytes(decisions)
    follow(commands(shown)[-1])
    assert exported_again(source) == kept


def test_a_broken_link_at_the_place_of_the_decisions_is_moved_first(tmp_path: Path) -> None:
    source, _, decisions = in_a_stream_without_decisions(tmp_path)
    later = deck(tmp_path, "later.apkg", (INSULA, DARE, AMARE), profile(**GUID, nominal=NOMINAL))
    claims, nominal = adjacent(later, "claims"), adjacent(later, "nominal-checkpoint")
    nominal.write_bytes(decisions)
    claims.symlink_to("gone.json")
    link = f"rename the link {claims} to a name that no file has yet, then"
    assert f"First {link} rename {nominal} to {claims}, the place for decisions" in generate(later, exit_code=2)
    shown = confirm(later, "--continue", "Schule", "--replace-state", exit_code=1)
    assert f"{link} rename {nominal} to {claims}, the place for decisions" in shown


@pytest.mark.parametrize("option", ["--manifest", "--checkpoint", "stream"])
def test_misplaced_decisions_stop_a_csv_with_options_or_in_a_stream(option: str, tmp_path: Path) -> None:
    options: tuple[object, ...] = ()
    if option == "stream":
        source, kept, decisions = in_a_stream_without_decisions(tmp_path, "ids")
        adjacent(source, "nominal-checkpoint").write_bytes(decisions)
    else:
        source, kept = without_the_rejected_card(tmp_path, "ids")
        suffix = ".latinitas.json" if option == "--manifest" else SUFFIX["checkpoint"]
        options = (option, Path(f"{source}{suffix}").rename(tmp_path / "named.json"))
        adjacent(source, "claims").replace(adjacent(source, "nominal-checkpoint"))
    before = files(tmp_path)
    shown = generate(source, *options, exit_code=2)
    assert files(tmp_path) == before
    adjacent(source, "nominal-checkpoint").rename(adjacent(source, "claims"))
    if option == "stream":
        follow(commands(shown)[-1])
    generate(source, *options)
    assert exports(tmp_path)[0] == kept[0]


def test_only_a_deck_without_a_decision_file_is_asked_about_decisions(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "ids")
    arguments = ("preview", "--input", source, "--profile", tmp_path / "profile.json")
    adjacent(source, "nominal-checkpoint").unlink()
    for shown in (generate(source), cli(*arguments)):
        assert "If you had recorded decisions, " not in shown and "do not import" not in shown
    # A first export has no decisions to miss.
    first = tmp_path / "first"
    first.mkdir()
    new = deck(first, "new.apkg", (AMARE, INSULA), profile(**GUID, nominal=NOMINAL))
    assert "recorded decisions" not in generate(new, *BOTH)
    assert exports(tmp_path) == kept
    adjacent(source, "claims").unlink()
    adjacent(source, "checkpoint").unlink()
    # Without the verb checkpoint, no run writes the verb CSV, and its own advice names the decisions.
    assert "If you had recorded decisions, " not in cli(*arguments)


@pytest.mark.parametrize("option", [False, True])
def test_an_earlier_export_brings_lost_decisions_into_a_stream(option: bool, tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    later = source.with_stem("later")
    for suffix in ("", SUFFIX["checkpoint"]):
        shutil.copy(f"{source}{suffix}", f"{later}{suffix}")
    confirm(later, "--new", "Schule", "--adopt-state")
    own = tmp_path / "own.json"
    if option:
        held = json.loads(stream_file(tmp_path, "checkpoint.json").read_text())
        own.write_text(json.dumps(held | {"source_stream": stream_directory(tmp_path).name}))
    shown = generate(later, *(("--checkpoint", own) if option else ())).rpartition("Nominal output: ")[2]
    (way,) = (line for line in shown.splitlines() if "If you had recorded decisions, " in line)
    assert ("Then leave out --checkpoint." in way) == option
    follow(commands(way)[0], FILE=source)
    assert exported_again(later) == kept


@pytest.mark.parametrize(
    ("way", "folder_gone"),
    [("restore", True), ("--replace-state", False), ("--without-state", False)],
)
def test_a_link_to_lost_decisions_is_a_lost_file(way: str, folder_gone: bool, tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    confirm(source, "--new", "Schule", "--adopt-state")
    own, synced, saved = stream_file(tmp_path, "claims.json"), tmp_path / "synced", tmp_path / "profile.json"
    synced.mkdir()
    target = own.rename(synced / "claims.json")
    own.symlink_to("../../synced/claims.json")
    assert exported_again(source) == kept
    gone = synced if folder_gone else target
    moved = gone.rename(tmp_path / "moved")
    before = files(tmp_path)
    shown = generate(source, *BOTH, exit_code=2)
    assert "review_state_lost" in shown and f"{own}, a link to {target}, which is gone" in shown
    assert "review_state_lost" in cli("preview", "--input", source, "--profile", saved, exit_code=2)
    assert "review_state_lost" in cli("claims", "list", source, "--profile", saved, exit_code=1)
    listed = json.loads(cli("streams", "list", "--profile", saved, "--json"))
    assert listed["streams"][0]["files"]["claims"] == "review_state_lost"
    # A command about something else leaves the stop to the next export, and says that already.
    assert "review_state_lost" in confirm(source, "--continue", "Schule")
    assert files(tmp_path) == before
    if way == "restore":
        moved.rename(gone)
    else:
        follow(next(command for command in commands(shown) if way in command), FILE=source)
        assert not own.is_symlink() and not target.exists()
    assert (exported_again(source) == kept) == (way != "--without-state")


def test_links_to_lost_files_of_a_stream_are_replaced_together(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    confirm(source, "--new", "Schule", "--adopt-state")
    for kind in KINDS:
        own = stream_file(tmp_path, f"{kind}.json")
        own.unlink()
        own.symlink_to(tmp_path / "gone" / own.name)
    # The first command names every damaged file, because one that stays would stop it.
    follow(commands(generate(source, exit_code=2))[0], FILE=source)
    assert exported_again(source) == kept


@pytest.mark.parametrize(
    ("way", "given_up", "source_kind"),
    [
        ("backup", "ignored", "package"),
        ("FILE", "left out", "package"),
        ("FILE", "ignored", "ids"),
        ("backup", "left out", "rows"),
    ],
)
def test_a_later_input_says_that_its_decisions_do_not_count(
    way: str, given_up: str, source_kind: str, tmp_path: Path
) -> None:
    source, kept = without_the_rejected_card(tmp_path, source_kind)
    without_decisions_in_the_stream(source, given_up)
    later = later_input(source)
    shown = confirm(later, "--continue", "Schule")
    unused = f"The decisions in {adjacent(later, 'claims')} do not count, because the stream has none: 1 rejection(s)."
    assert unused in shown
    own = [stream_file(tmp_path, f"{kind}.json") for kind in KINDS[:2]]
    evidence = [path.read_bytes() for path in own]
    before = files(tmp_path)
    assert unused in cli("preview", "--input", later, "--profile", tmp_path / "profile.json")
    assert files(tmp_path) == before
    assert exported_again(later) != kept
    # The export has recorded the rejected card, so the decisions alone would withhold its whole note.
    shown = generate(later)
    assert unused in shown
    decisions, checkpoints = commands(shown)
    if source_kind == "ids":
        # The input is confirmed already, so the command changes nothing and still says it.
        shown = confirm(later, "--continue", "Schule")
        assert commands(shown.partition("{")[0]) == [decisions, checkpoints]
    follow(decisions)
    if way == "FILE":
        follow(checkpoints, FILE=source)
    else:
        assert f"put {own[0]} and {own[1]}, or the file that you named with an option, back from a backup" in shown
        for path, content in zip(own, evidence, strict=True):
            path.write_bytes(content)
    assert exported_again(later) == kept
    assert "do not count, because" not in generate(later)


def without_decisions_in_the_stream(source: Path, given_up: str) -> None:
    if given_up == "ignored":
        confirm(source, "--new", "Schule", "--adopt-state", "--ignore-adjacent-state", "claims")
        return
    confirm(source, "--new", "Schule", "--adopt-state")
    stream_file(source.parent, "claims.json").unlink()
    confirm(source, "--continue", "Schule", "--without-state", "claims")


def later_input(source: Path, stem: str = "later") -> Path:
    """The same notes under another name, with the same decisions next to them."""
    later = source.with_stem(stem)
    shutil.copy(source, later)
    if source.suffix == ".csv":
        shutil.copy(f"{source}.latinitas.json", f"{later}.latinitas.json")
    shutil.copy(adjacent(source, "claims"), adjacent(later, "claims"))
    return later


def test_a_profile_without_nominal_cards_gets_only_the_verb_checkpoint_back(tmp_path: Path) -> None:
    source = deck(tmp_path, "a.apkg", (AMARE, DARE))
    record(source, tmp_path / "profile.json", {"dedī": "withheld"})
    generate(source, "--approve-fresh-import")
    without_decisions_in_the_stream(source, "ignored")
    checkpoints = commands(confirm(source, "--continue", "Schule").partition("{")[0])[1]
    assert checkpoints[checkpoints.index("--replace-state") :] == ["--replace-state", "checkpoint"]


def test_checkpoints_without_a_backup_are_given_up_as_advised(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    without_decisions_in_the_stream(source, "ignored")
    later = later_input(source)
    confirm(later, "--continue", "Schule")
    # A checkpoint that an option names gets the export, not that of the stream.
    named, own = tmp_path / "named.json", stream_file(tmp_path, "checkpoint.json")
    named.write_text(json.dumps(json.loads(own.read_text()) | {"source_stream": own.parent.name}))
    generate(later, "--checkpoint", named)
    shown = generate(later)
    assert f"rename checkpoint.json and nominal-checkpoint.json in {own.parent}, as far as they exist" in shown
    follow(commands(shown)[0])
    for kind in KINDS[:2]:
        stream_file(tmp_path, f"{kind}.json").rename(tmp_path / f"{kind}.old")
    for kind, approval, code in zip(KINDS, BOTH, (2, 0), strict=False):
        way = next(c for c in commands(generate(later, exit_code=code)) if c[-2:] == ["--without-state", kind])
        follow(way, FILE=later)
        generate(later, approval)
    assert exported_again(later) == kept


def test_a_backup_at_the_path_of_an_option_counts_only_with_that_option(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    without_decisions_in_the_stream(source, "ignored")
    later = later_input(source)
    confirm(later, "--continue", "Schule")
    named, own = tmp_path / "named.json", stream_file(tmp_path, "checkpoint.json")
    named.write_text(json.dumps(json.loads(own.read_text()) | {"source_stream": own.parent.name}))
    nominal = stream_file(tmp_path, "nominal-checkpoint.json")
    backup = {path: path.read_bytes() for path in (named, nominal)}
    # The stream's own checkpoint learns of the rejected card too.
    generate(later)
    shown = generate(later, "--checkpoint", named)
    # The other ways change the files of the stream, so only they need an export without the option.
    assert f"put {named} and {nominal} back from a backup" in shown and f"in {own.parent}, as far as" in shown
    assert "After the last two ways, export without --checkpoint and --nominal-checkpoint." in shown
    follow(commands(shown)[0])
    for path, content in backup.items():
        path.write_bytes(content)
    assert exported_again(later, "--checkpoint", named) == kept


def test_a_checkpoint_that_the_last_good_export_lacks_is_renamed_as_advised(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    without_decisions_in_the_stream(source, "ignored")
    later = later_input(source)
    confirm(later, "--continue", "Schule")
    adjacent(source, "nominal-checkpoint").unlink()
    shown = generate(later)
    decisions, checkpoints = commands(shown)
    follow(decisions)
    assert "leave out a kind that FILE does not have, and rename that file of the stream as below" in shown
    follow([part for part in checkpoints if part != "nominal-checkpoint"], FILE=source)
    stream_file(tmp_path, "nominal-checkpoint.json").rename(tmp_path / "nominal.old")
    way = next(c for c in commands(generate(later)) if c[-2:] == ["--without-state", "nominal-checkpoint"])
    follow(way, FILE=later)
    generate(later, BOTH[1])
    assert exported_again(later) == kept


def test_an_adopted_input_is_told_after_another_one_gave_the_decisions_up(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "ids")
    confirm(source, "--new", "Schule", "--adopt-state")
    later = later_input(source)
    beside = adjacent(later, "claims").rename(tmp_path / "beside.json")
    said = "do not count, because the stream has none: 1 rejection(s)"

    def give_up() -> None:
        stream_file(tmp_path, "claims.json").unlink()
        confirm(later, "--continue", "Schule", "--without-state", "claims")

    assert said not in generate(source)
    give_up()
    shown = generate(source)
    assert said in shown and exports(tmp_path) != kept
    confirm(source, "--continue", "Schule", "--ignore-adjacent-state", "claims")
    assert said not in generate(source)
    # These decisions counted again after the learner had left them out, so this is another loss.
    beside.rename(adjacent(later, "claims"))
    confirm(later, "--continue", "Schule", "--adopt-state", "claims")
    adjacent(later, "claims").unlink()
    give_up()
    assert said in generate(source)
    # Giving them up with this input ends the message too.
    follow(commands(shown)[0])
    stream_file(tmp_path, "claims.json").unlink()
    confirm(source, "--continue", "Schule", "--without-state", "claims")
    assert said not in generate(source)


def test_only_an_archived_rejection_is_passed_over_in_silence(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, "a.apkg", (AMARE, DARE)), tmp_path / "profile.json"
    other = deck(tmp_path, "b.apkg", (AMARE, MONERE))
    record(other, saved, {"monuī": "withheld"})
    record(source, saved, {"dedī": "withheld"})
    generate(source, "--approve-fresh-import")
    confirm(source, "--new", "Schule", "--adopt-state")
    deck(tmp_path, "a.apkg", (AMARE, (*DARE[:3], "dare, dō, dēdī, datum")))
    confirm(source, "--continue", "Schule")
    listed = json.loads(cli("claims", "archive-stale", source, "--profile", saved, "--json"))
    (entry,) = [e["entry_sha256"] for value in listed.values() if isinstance(value, list) for e in value]
    cli("claims", "archive-stale", source, "--profile", saved, "--entry", entry)
    kept = json.loads(stream_file(tmp_path, "claims.json").read_text())
    assert (kept["decisions"], len(kept["archived"])) == ([], 1)
    assert "do not count, because" not in generate(source)
    # The archive says nothing about any other rejection.
    confirm(other, "--continue", "Schule", "--ignore-adjacent-state", "claims")
    assert "because the stream has none: 1 rejection(s)" in confirm(other, "--continue", "Schule")


@pytest.mark.parametrize("linked", ["folder", "stream"])
def test_a_link_to_missing_streams_stops_every_command(linked: str, tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "package")
    confirm(source, "--new", "Schule", "--adopt-state")
    adjacent(source, "claims").unlink()
    saved, streams = tmp_path / "profile.json", tmp_path / "profile.json.streams"
    link = streams if linked == "folder" else stream_directory(tmp_path)
    if linked == "stream":
        live = deck(tmp_path, "live.apkg", (MONERE,), profile(**GUID, nominal=NOMINAL))
        confirm(live, "--new", "Zwei")
    # Such a link never was a stream.
    (streams / "notes").symlink_to("gone")
    (tmp_path / "disk").mkdir()
    target = link.rename(tmp_path / "disk" / link.name)
    link.symlink_to(target)
    assert exported_again(source) == kept
    unplugged = (tmp_path / "disk").rename(tmp_path / "unplugged")
    before = files(tmp_path)
    given = ("--input", source, "--profile", saved)
    for arguments, code in (
        (("generate", *given, "--output", tmp_path / "out.csv", *BOTH), 2),
        (("preview", *given), 2),
        (("claims", "list", source, "--profile", saved), 1),
        (("streams", "list", "--profile", saved), 1),
        (("streams", "recover", "--profile", saved, "--name", "Schule"), 1),
        (("streams", "recover", "--profile", saved, "--name", target.name), 1),
        (("streams", "confirm", *given, *SAID, "--continue", "Schule"), 1),
        (("streams", "confirm", *given, *SAID, "--new", "Neu", "--adopt-state", "--separate-collection"), 1),
    ):
        shown = cli(*arguments, exit_code=code)
        assert "stream_corrupt" in shown and f"{link} is a link to {target}" in shown
        assert files(tmp_path) == before and not target.parent.exists()
    if linked == "stream":
        cli("streams", "recover", "--profile", saved, "--name", "Zwei")
    # The same link of another profile does not concern this one.
    other = tmp_path / "other.json"
    shutil.copy(saved, other)
    assert json.loads(cli("streams", "list", "--profile", other, "--json"))["streams"] == []
    unplugged.rename(target.parent)
    assert exported_again(source) == kept


def test_a_link_to_a_missing_stream_of_a_missing_profile_stops_its_input(tmp_path: Path) -> None:
    source = deck(tmp_path, "a.apkg", (AMARE,))
    confirm(source, "--new", "Schule")
    link = stream_directory(tmp_path)
    link.rename(tmp_path / "moved")
    link.symlink_to(tmp_path / "gone")
    (tmp_path / "profile.json").rename(tmp_path / "renamed.json")
    shown = generate(source, saved="renamed.json", exit_code=2)
    assert "stream_profile_missing" in shown and f"{link} is a link to {tmp_path / 'gone'}" in shown


def test_only_a_later_input_with_rejections_is_told_about_them_at_each_export(tmp_path: Path) -> None:
    source, kept = without_the_rejected_card(tmp_path, "ids")
    without_decisions_in_the_stream(source, "ignored")
    said = "do not count, because the stream has none"
    # The learner gave up the decisions of this input. Only the command that passes over them says so again.
    assert said not in generate(source)
    assert said in confirm(source, "--continue", "Schule", "--adopt-state")
    later = later_input(source)
    assert said in generate(later)
    # A file without any decision is not the same as decisions, but only another option replaces it.
    empty, record_file = (stream_directory(tmp_path) / f"{name}.json" for name in ("claims", "stream"))
    before = record_file.read_bytes()
    empty.write_text('{"version": 1, "decisions": []}')
    follow(commands(generate(later))[0])
    assert b"withheld" in empty.read_bytes()
    empty.unlink()
    record_file.write_bytes(before)
    confirm(later, "--continue", "Schule", "--ignore-adjacent-state", "claims")
    assert said not in generate(later)
    assert [e["name"] for e in json.loads(record_file.read_text())["migrated_from"] if e["kind"] == "claims"] == [
        adjacent(source, "claims").name,
        adjacent(later, "claims").name,
    ]
    # Who gives up the decisions with this input is not told again at each export of it.
    follow_up = later_input(later, "follow-up")
    confirm(follow_up, "--continue", "Schule", "--adopt-state", "claims")
    stream_file(tmp_path, "claims.json").unlink()
    confirm(later_input(later, "last"), "--continue", "Schule", "--without-state", "claims")
    assert said not in generate(tmp_path / "last.csv")
    # A decision in the stream counts, and those next to the input are an older state.
    record(later, tmp_path / "profile.json", {"amātum": "accepted"})
    third = later_input(later, "third")
    assert said not in generate(third) and said not in confirm(third, "--continue", "Schule")
    # Without a rejection, nothing is lost.
    adjacent(third, "claims").write_text('{"version": 1, "decisions": []}')
    stream_file(tmp_path, "claims.json").unlink()
    confirm(third, "--continue", "Schule", "--without-state", "claims", "--ignore-adjacent-state")
    fourth = later_input(third, "fourth")
    assert said not in generate(fourth) and said not in confirm(fourth, "--continue", "Schule")


def test_a_verb_checkpoint_as_nominal_checkpoint_is_named_and_stays_in_place(tmp_path: Path) -> None:
    source, _, kept = exported_nouns(tmp_path)
    own = adjacent(source, "checkpoint")
    before = files(tmp_path)
    shown = generate(source, "--nominal-checkpoint", own, exit_code=2)
    assert f"{own} is the verb checkpoint of the deck" in shown and "leave out the option" in shown
    assert files(tmp_path) == before
    generate(source)
    assert exports(tmp_path) == kept
    later = source.with_name("later.csv")
    shutil.copy(source, later)
    evidence = own.read_bytes()
    told = generate(later, "--approve-scope", "--nominal-checkpoint", own).rpartition("Nominal output: ")[2]
    assert f"{own} is a verb checkpoint of an earlier export, not a nominal checkpoint" in told.splitlines()[0]
    same, renamed, _ = told.splitlines()[1:]
    for way in (same, renamed):
        assert str(own) not in way and "without --approve-scope and --nominal-checkpoint." in way
    assert same.index("If you had recorded decisions, restore") < same.index("repeat the command")
    set_aside(renamed, later)
    for suffix in (".latinitas.json", *SUFFIX.values()):
        assert f"EARLIER{suffix} to {later}{suffix}" in renamed and not Path(f"{later}{suffix}").exists()
        shutil.copy(f"{source}{suffix}", f"{later}{suffix}")
    generate(later)
    assert exports(tmp_path) == kept and own.read_bytes() == evidence


def test_a_new_scope_beside_streams_names_every_file_that_the_run_wrote(tmp_path: Path) -> None:
    source, _, _ = exported_nouns(tmp_path)
    confirm(source, "--new", "Schule", "--adopt-state")
    other, third, own = tmp_path / "other.csv", tmp_path / "third.csv", tmp_path / "own.json"
    for copy in (other, third):
        shutil.copy(source, copy)
    way = generate(other, "--approve-scope", "--checkpoint", own).splitlines()[-1]
    (command,) = commands(way)
    assert command[-3:] == ["--checkpoint", str(own), "--adopt-state"] and "then leave out --checkpoint, then" in way
    evidence = own.read_bytes()
    follow(command, NAME="Andere")
    generate(other, "--approve-fresh-nominal-import")
    assert own.read_bytes() == evidence
    shown = generate(third, "--approve-scope", "--approve-fresh-import", "--approve-fresh-nominal-import")
    wrote = [f"{third}.latinitas.json", *(str(adjacent(third, kind)) for kind in KINDS[:2])]
    assert f"first rename {wrote[0]}, {wrote[1]} and {wrote[2]} to names that no file has yet" in shown


@pytest.mark.parametrize("by_option", [False, True])
def test_a_csv_with_a_scope_of_its_own_goes_back_to_its_stream_as_advised(by_option: bool, tmp_path: Path) -> None:
    source, _, kept = exported_nouns(tmp_path)
    confirm(source, "--new", "Schule", "--adopt-state")
    later, confirmed = tmp_path / "later.csv", Path(f"{source}.latinitas.json")
    identity = tmp_path / "other.csv.latinitas.json" if by_option else Path(f"{later}.latinitas.json")
    shutil.copy(source, later)
    given = ("--manifest", identity) if by_option else ()
    generate(later, "--approve-scope", "--approve-fresh-import", *given)
    own, shown = identity.read_bytes(), generate(later, *given, exit_code=2)
    assert "--continue" not in shown and commands(shown)[-1][-1] == "--adopt-state"
    assert (["--manifest", str(identity)] == commands(shown)[-1][-5:-3]) == by_option
    in_the_way = adjacent(later, "checkpoint")
    if by_option:
        # The file can belong to another deck, so no step moves or replaces it.
        assert f"rename {in_the_way} to a name that no file has yet, then name the identity file of the" in shown
        given = ("--manifest", confirmed)
    else:
        assert f"rename {identity} and {in_the_way} to names" in shown and f"confirmed CSV to {identity}." in shown
        shutil.copy(confirmed, identity)
    in_the_way.rename(f"{in_the_way}.aside")
    generate(later, *given)
    assert exports(tmp_path) == kept and (identity.read_bytes() == own) == by_option


def test_a_changed_source_identity_offers_no_stream_that_refuses_the_file(tmp_path: Path) -> None:
    a, saved = deck(tmp_path, "a.apkg"), tmp_path / "profile.json"
    generate(a, "--approve-fresh-import")
    confirm(a, "--new", "Schule", "--adopt-state")
    b, before = deck(tmp_path, "b.apkg", (AMARE, DARE)), saved.read_bytes()
    assert ["--continue", "NAME"] in [command[-2:] for command in commands(generate(b, exit_code=2))]
    changed = json.loads(before) | {"source_identity": {"strategy": "source_id_field", "field": "Tags"}}
    saved.write_text(json.dumps(changed))
    config = identity_config_sha256(load_profile(saved))
    assert config != json.loads((stream_directory(tmp_path) / "stream.json").read_text())["identity_config_sha256"]
    shown = generate(b, exit_code=2)
    assert "changed since the start of" in shown and "--continue" not in shown
    (command,) = commands(shown)
    assert command[-2:] == ["--new", "NAME"]
    own = tmp_path / "own.json"
    shutil.copy(adjacent(a, "checkpoint"), own)
    (command,) = commands(generate(b, "--checkpoint", own, exit_code=2))
    follow(command, NAME="Neu")
    shutil.rmtree(tmp_path / "profile.json.streams")
    saved.write_bytes(before)
    confirm(a, "--new", "Schule", "--adopt-state")
    generate(a)
    # A checkpoint that the stream wrote elsewhere fits a later export of it, but no new stream.
    shutil.copy(stream_directory(tmp_path) / "checkpoint.json", own)
    listed = commands(generate(b, "--checkpoint", own, exit_code=2))
    assert listed[0][-2:] == ["--continue", "NAME"] and all("--checkpoint" not in found for found in listed)
    foreign = json.loads(own.read_text())
    foreign["source_stream"] = foreign["source_stream"][:-32] + "0" * 32
    own.write_text(json.dumps(foreign))
    shown = generate(b, "--checkpoint", own, exit_code=2)
    assert f"The file {own} belongs to another stream. Name another file" in shown and not commands(shown)
    follow(commands(generate(b, exit_code=2))[0], NAME="Schule")
    generate(b)


def test_a_changed_setting_is_named_also_with_the_own_checkpoint_of_the_stream(tmp_path: Path) -> None:
    source, saved, _ = exported_nouns(tmp_path)
    confirm(source, "--new", "Schule", "--adopt-state")
    generate(source)
    own = tmp_path / "own.json"
    shutil.copy(stream_directory(tmp_path) / "checkpoint.json", own)
    before = saved.read_bytes()
    saved.write_text(json.dumps(json.loads(before) | {"source_identity": {"strategy": "manifest"}}))
    shown = generate(source, "--checkpoint", own, exit_code=2)
    assert "changed since the start of" in shown and "another stream" not in shown
    saved.write_bytes(before)
    generate(source, "--checkpoint", own)


def test_a_named_checkpoint_without_decisions_beside_the_input_is_reported(tmp_path: Path) -> None:
    a, saved = deck(tmp_path, "a.apkg", (AMARE, DARE)), tmp_path / "profile.json"
    record(a, saved, {"dedī": "withheld"})
    generate(a, "--approve-fresh-import")
    b = deck(tmp_path, "b.apkg", (AMARE, DARE))
    shown = confirm(b, "--new", "Schule", "--checkpoint", adjacent(a, "checkpoint"), "--adopt-state")
    assert f"no file {adjacent(b, 'claims')}" in shown and "also no rejection" in shown
    shutil.copy(adjacent(a, "claims"), adjacent(b, "claims"))
    assert "No decisions are taken over" not in follow(commands(shown)[-1])
    generate(b)
    assert label(b, saved, "dedī")["review_status"] == "withheld"
    # A checkpoint beside the input needs a choice of its own, and the message has it.
    c = deck(tmp_path, "c.apkg", (AMARE,))
    adjacent(c, "checkpoint").write_bytes((stream_directory(tmp_path) / "checkpoint.json").read_bytes() + b"\n")
    shown = confirm(c, "--new", "Neu", "--checkpoint", adjacent(a, "checkpoint"), "--adopt-state")
    assert f"Add a choice about {adjacent(c, 'checkpoint')} to it" in shown
    shutil.copy(adjacent(a, "claims"), adjacent(c, "claims"))
    follow(commands(shown)[-1], "--ignore-adjacent-state", "checkpoint")


def test_decisions_at_the_place_of_the_identity_file_go_back_to_their_own(tmp_path: Path) -> None:
    source, _, kept = exported_nouns(tmp_path)
    identity, claims = Path(f"{source}.latinitas.json"), adjacent(source, "claims")
    backup = identity.read_bytes()
    shutil.copy(claims, identity)
    assert "Rename it to a name that no file has yet" in generate(source, exit_code=2)
    claims.unlink()
    assert f"Rename it to {claims}, the place for decisions, then restore" in generate(source, exit_code=2)
    identity.rename(claims)
    identity.write_bytes(backup)
    generate(source)
    assert exports(tmp_path) == kept


def test_approved_rows_are_left_out_once_the_identity_file_is_back(tmp_path: Path) -> None:
    source, _, kept = exported_nouns(tmp_path, by_row=True)
    identity, claims = Path(f"{source}.latinitas.json"), adjacent(source, "claims")
    backup = identity.read_bytes()
    claims.replace(identity)
    shown = generate(source, "--approve-scope", *ROWS, exit_code=2)
    assert "from a backup and repeat the command without --approve-allocation. If you have none" in shown
    preview = ("preview", "--input", source, "--profile", tmp_path / "profile.json", *ROWS)
    assert "repeat the command without --approve-allocation" in cli(*preview, exit_code=2)
    assert "--approve-allocation" not in generate(source, exit_code=2)
    identity.rename(claims)
    # Without a backup, the repeated command says how to go on.
    assert "Find your case" in generate(source, "--approve-scope", *ROWS, exit_code=2)
    identity.write_bytes(backup)
    generate(source, "--approve-scope")
    assert exports(tmp_path) == kept


def test_a_checkpoint_at_the_place_of_the_identity_file_is_named(tmp_path: Path) -> None:
    source, saved, kept = exported_nouns(tmp_path)
    identity = Path(f"{source}.latinitas.json")
    backup = identity.read_bytes()
    shutil.copy(adjacent(source, "checkpoint"), identity)
    for shown in (
        generate(source, exit_code=2),
        cli("claims", "list", source, "--profile", saved, exit_code=1),
    ):
        assert f"{identity} is a verb checkpoint of an earlier export" in shown and "cannot be read" not in shown
    identity.rename(tmp_path / "aside.json")
    assert "you have neither a backup nor an earlier export: add --approve-scope" in generate(source, exit_code=2)
    identity.write_bytes(backup)
    generate(source)
    assert exports(tmp_path) == kept


@pytest.mark.parametrize("package_source", [False, True])
def test_a_fresh_import_approval_changes_no_exported_byte(package_source: bool, tmp_path: Path) -> None:
    if package_source:
        source = deck(tmp_path, "a.apkg", (AMARE, DARE))
        generate(source, "--approve-fresh-import")
    else:
        source, _ = write_deck(tmp_path, [("dare, dō, dedī, datum", "Verb")])
        generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    kept = (tmp_path / "out.csv").read_bytes()
    adjacent(source, "checkpoint").unlink()
    shown = generate(source, exit_code=2)
    assert "changes no ID" in shown and "no longer notice cards that went missing" in shown
    assert "an import can leave those empty" in shown
    assert f"Without {adjacent(source, 'claims')}, no rejection counts" in shown
    generate(source, "--approve-fresh-import")
    assert (tmp_path / "out.csv").read_bytes() == kept


def test_an_approved_scope_without_the_identity_file_leaves_a_good_checkpoint_in_place(tmp_path: Path) -> None:
    source, _, kept = exported_nouns(tmp_path)
    other = source.with_name("other.csv")
    shutil.copy(source, other)
    generate(other, "--approve-scope", "--approve-fresh-nominal-import")
    confirm(other, "--new", "Andere", "--adopt-state")
    identity = Path(f"{source}.latinitas.json")
    backup = identity.read_bytes()
    identity.unlink()
    before = files(tmp_path)
    option = ("--nominal-checkpoint", tmp_path / "new.json")
    told = generate(source, "--approve-scope", *option, exit_code=2).rpartition("Error: ")[2]
    assert 'its profile has source streams ("Andere")' in told.splitlines()[1] and "rename" not in told
    assert f"it is in no source stream: restore {identity} from a backup" in told
    assert "- There is no usable checkpoint" not in told and "If this run writes files" not in told
    assert f"It replaces {adjacent(source, 'checkpoint')}" in told and "do not count, also no rejection" in told
    assert files(tmp_path) == before
    identity.write_bytes(backup)
    confirm(source, "--new", "Schule", "--adopt-state")
    generate(source)
    assert exports(tmp_path) == kept


def test_a_message_about_a_state_file_is_shown_for_every_field_name(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb")])
    for path in (source, saved):
        assert "Latein" in path.read_text()
        path.write_text(path.read_text().replace("Latein", "Token"))
    for approvals in ((), ("--approve-scope",)):
        if approvals:
            generate(source, *approvals)
        shown = cli("preview", "--input", source, "--profile", saved)
        assert "_confirmation: " in shown and "latinitas" in shown.partition("_confirmation: ")[2].partition("\n")[0]


def test_two_confirmations_at_once_never_put_a_file_into_two_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = deck(tmp_path, "a.apkg", (AMARE,))

    def overtaken(request: Any) -> Any:
        plan = make_plan(request)
        if request.name == "Schule":
            confirm(source, "--new", "Andere")
        return plan

    monkeypatch.setattr("latinitas_cards.commands.streams.make_plan", overtaken)
    confirm(source, "--new", "Schule", exit_code=1)
    record_file = stream_directory(tmp_path) / "stream.json"
    assert json.loads(record_file.read_text())["name"] == "Andere"


def test_only_complete_files_of_this_collection_are_adopted(tmp_path: Path) -> None:
    source = deck(tmp_path, "a.apkg", (AMARE,))
    cases = (
        ("checkpoint", b"{", "checkpoint_corrupt"),
        ("checkpoint", _checkpoint("elsewhere", "x"), "checkpoint_incompatible"),
        ("checkpoint", _checkpoint("global", "x", nominal=True), "checkpoint_incompatible"),
        ("checkpoint", _checkpoint("global", "x", stream="stream-other"), "checkpoint_stream_mismatch"),
        ("nominal-checkpoint", _checkpoint("global", "x"), "checkpoint_incompatible"),
        ("claims", b'{"version": 1, "decisions": [{}]}', "review_state_corrupt"),
        ("claims", b'{"version": 2, "decisions": []}', "review_state_corrupt"),
    )
    for kind, content, code in cases:
        adjacent(source, kind).write_bytes(content)
        before = files(tmp_path)
        assert code in confirm(source, "--new", "Schule", "--adopt-state", exit_code=1)
        assert files(tmp_path) == before
        adjacent(source, kind).unlink()


def test_a_checkpoint_of_an_earlier_option_is_adopted_like_the_one_next_to_the_input(tmp_path: Path) -> None:
    source, _ = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb")])
    elsewhere, nominal = tmp_path / "kept.json", tmp_path / "kept-nominal.json"
    options = ("--checkpoint", elsewhere, "--nominal-checkpoint", nominal)
    generate(source, "--approve-scope", "--approve-fresh-nominal-import", *options)
    assert not any(adjacent(source, kind).exists() for kind in KINDS)
    generate(source, *options)
    same = ("--checkpoint", elsewhere, "--nominal-checkpoint", elsewhere)
    assert "distinct" in generate(source, *same, exit_code=2)
    confirm(source, "--new", "Schule", "--adopt-state", *options)
    stream = stream_directory(tmp_path)
    assert (stream / "checkpoint.json").read_bytes() == elsewhere.read_bytes()
    assert "checkpoint_stream_mismatch" in generate(source, "--checkpoint", elsewhere, exit_code=2)
    own = ("--checkpoint", stream / "checkpoint.json")
    assert "after an export into the stream has written it" in generate(source, *own, exit_code=2)
    # A file of another kind is named as what it is, and the stream's own file as the one expected.
    (tmp_path / "decisions.json").write_text('{"version": 1, "decisions": []}')
    shown = generate(source, "--checkpoint", tmp_path / "decisions.json", exit_code=2)
    assert "checkpoint_stream_mismatch" in shown and "is a file with recorded decisions" in shown
    assert f"the stream's own file {stream / 'checkpoint.json'}" in shown
    (tmp_path / "junk.json").write_text("junk")
    assert "take over" not in generate(source, "--checkpoint", tmp_path / "junk.json", exit_code=2)
    generate(source)
    generate(source, *own)
    # A copy of the stream's own file names the stream, so the option accepts it and writes there.
    shutil.copy(stream / "checkpoint.json", elsewhere)
    kept = (stream / "checkpoint.json").read_bytes()
    generate(source, "--checkpoint", elsewhere, "--target-deck", "Other")
    assert (stream / "checkpoint.json").read_bytes() == kept != elsewhere.read_bytes()


@pytest.mark.parametrize("kind", ["checkpoint", "nominal-checkpoint"])
def test_a_run_with_another_checkpoint_says_what_the_stream_does_not_learn(kind: str, tmp_path: Path) -> None:
    folder = tmp_path / "Anna's Übungen"
    folder.mkdir()
    rows = [("amāre, amō, amāvī, amātum", "Verb"), ("īnsula, īnsulae f.", "Substantiv")]
    source, saved = write_deck(folder, rows)
    # The claims commands know only the default identity file.
    identity = () if kind == "checkpoint" else ("--manifest", folder / "identity.json")
    generate(source, "--approve-scope", "--approve-fresh-nominal-import", *identity)
    confirm(source, "--new", "Schule", "--adopt-state", *identity)
    generate(source, *identity)
    own, copy, link = stream_directory(folder) / f"{kind}.json", folder / "copy.json", folder / "link.json"
    shutil.copy(own, copy)
    link.symlink_to(own)
    assert "does not learn" not in generate(source, *identity, f"--{kind}", link)

    write_deck(folder, [*rows, ("dare, dō, dedī, datum", "Verb"), ("stēlla, stēllae f.", "Substantiv")])
    known = own.read_bytes()
    option = (*identity, f"--{kind}", copy)
    preview = ("preview", "--input", source, "--profile", saved, *option)
    result = CliRunner().invoke(app, [str(argument) for argument in (*preview, "--json")])
    assert json.loads(result.stdout) and result.exit_code == 0
    generate(source, *identity)
    expected = (folder / "out.csv").read_bytes()
    own.write_bytes(known)
    shown = generate(source, *option)
    assert (folder / "out.csv").read_bytes() == expected and own.read_bytes() == known != copy.read_bytes()
    for text in (result.stderr, shown, cli(*preview)):
        (note,) = [line for line in text.splitlines() if "does not learn" in line]
        assert str(copy) in note and str(own) in note and "exports that only the stream's own file knows" in note

    cli(*shlex.split(note.split("`")[1]), *SAID)
    assert own.read_bytes() == copy.read_bytes()
    if kind == "checkpoint":
        # The stream now knows the cards of dare, so the row that would lose one of them waits.
        record(source, saved, {"dedī": "withheld"})
        assert "does not learn" not in generate(source)
        assert len(ready(folder / "out.csv")) == 1


def test_an_edited_csv_stays_in_its_stream_and_a_lost_scope_is_announced(tmp_path: Path) -> None:
    rows = [("amāre, amō, amāvī, amātum", "Verb"), ("dare, dō, dedī, datum", "Verb")]
    source, saved = write_deck(tmp_path, rows)
    generate(source, "--approve-scope", "--approve-fresh-nominal-import")
    confirm(source, "--new", "Schule", "--adopt-state")
    write_deck(tmp_path, [*rows, ("monēre, moneō, monuī, monitum", "Verb")])
    generate(source)
    assert len(ready(tmp_path / "out.csv")) == 3
    Path(f"{source}.latinitas.json").unlink()
    shown = cli("preview", "--input", source, "--profile", saved)
    assert "no decision or checkpoint of a stream counts" in " ".join(shown.split())
    saved.rename(tmp_path / "renamed.json")
    shown = cli("preview", "--input", source, "--profile", tmp_path / "renamed.json")
    assert "profile.json.streams" in shown and "also no rejection" in " ".join(shown.split())


def test_new_identity_settings_need_a_new_stream(adopted: tuple[Path, Path, Path], tmp_path: Path) -> None:
    _, b, _ = adopted
    saved = tmp_path / "profile.json"
    changed = json.loads(saved.read_text())
    changed["note_type"] = "Grammatik"
    saved.write_text(json.dumps(changed))
    assert "source_stream_unconfirmed" in generate(b, "--approve-fresh-import", exit_code=2)
    assert "--new" in confirm(b, "--continue", "Schule", exit_code=1)
    # A profile in another folder can link to its streams, which then have a profile.
    kept = tmp_path / "kept"
    kept.mkdir()
    saved.rename(kept / "profile.json")
    (kept / "profile.json.streams").symlink_to(tmp_path / "profile.json.streams")
    arguments = ("--input", b, "--profile", kept / "profile.json", "--new", "Zweite")
    shown = cli("streams", "confirm", *arguments, *SAID)
    assert "Schule" in shown and "older" in shown


def test_a_renamed_profile_names_its_directory_and_the_way_back(
    adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    a, b, _ = adopted
    (tmp_path / "profile.json").rename(tmp_path / "renamed.json")
    for source in (a, b):
        shown = generate(source, "--approve-fresh-import", exit_code=2, saved="renamed.json")
        assert "stream_profile_missing" in shown and "profile.json.streams" in shown
        assert "stream_profile_missing" in cli(
            "claims", "list", source, "--profile", tmp_path / "renamed.json", exit_code=1
        )
    (tmp_path / "profile.json.streams").rename(tmp_path / "renamed.json.streams")
    generate(b, saved="renamed.json")
    # A link to the profile is the same profile, so it finds the same streams.
    (tmp_path / "link.json").symlink_to(tmp_path / "renamed.json")
    generate(b, saved="link.json")


def test_a_moved_profile_stops_every_command_until_its_streams_follow(tmp_path: Path) -> None:
    folder, kept, links = (tmp_path / name for name in ("decks", "profiles", "links"))
    for path in (folder, kept, links):
        path.mkdir()
    source = deck(folder, "a.apkg", (AMARE,))
    confirm(source, "--new", "Schule")
    record(source, folder / "profile.json", {"amō": "withheld"})
    saved, output = kept / "work.json", tmp_path / "out.csv"

    def export(given: Path = source, profile_path: Path = saved, exit_code: int = 0) -> str:
        arguments = ("--input", given, "--profile", profile_path, "--output", output, "--approve-fresh-import")
        return cli("generate", *arguments, exit_code=exit_code)

    export(profile_path=folder / "profile.json")
    expected = output.read_bytes()
    # While the original exists, the copy is a profile of its own, and its cards come back.
    shutil.copy(folder / "profile.json", saved)
    export()
    assert output.read_bytes() != expected
    adjacent(source, "checkpoint").unlink()
    (folder / "profile.json").unlink()

    link = links / "link.apkg"
    link.symlink_to(source)
    before = files(tmp_path)
    message = export(exit_code=2)
    common = ("--profile", saved)
    new = ("streams", "confirm", "--input", source, *common, "--new", "Neu", *SAID)
    for shown in (
        message,
        export(link, exit_code=2),
        cli("preview", "--input", source, *common, exit_code=2),
        cli("claims", "list", source, *common, exit_code=1),
        cli(*new[:6], "--continue", "Schule", *SAID, exit_code=1),
        # An input of the old stream never gets another one.
        cli(*new, "--separate-collection", exit_code=1),
    ):
        assert "stream_profile_missing" in shown and str(folder / "profile.json.streams") in shown
    assert files(tmp_path) == before
    other = deck(folder, "other.apkg", (DARE,)).rename(folder / "c.apkg")
    (folder / "profile.json").unlink()
    arguments = ("streams", "confirm", "--input", other, *common, "--new", "Neu", *SAID)
    advice = cli(*arguments, exit_code=1)

    # Both ways that the messages name work literally. A mistyped name says so while the input has a stream.
    (kept / "backup.json.streams").mkdir()
    shutil.copytree(folder / "profile.json.streams", kept / "work.json.streams")
    shutil.copytree(folder / "profile.json.streams", kept / "backup.json.streams", dirs_exist_ok=True)
    assert "source_stream_unknown" in cli(*new[:6], "--continue", "Schul", *SAID, exit_code=1)
    shutil.rmtree(kept / "backup.json.streams")
    shutil.rmtree(kept / "work.json.streams")
    for shown in (message, advice):
        words = shown.replace(". If this", " . If this").replace(".\n", " .\n").split()
        where = words.index("Move")
        assert words[where + 2] == "to" and words[where + 4 : where + 9] == ["or", "move", "the", "profile", "back"]
        streams, target, earlier = (Path(words[where + n].rstrip(",")) for n in (1, 3, 10))
        saved.rename(earlier)
        export(profile_path=earlier)
        assert output.read_bytes() == expected
        earlier.rename(saved)
        streams.rename(target)
        export()
        assert output.read_bytes() == expected
        target.rename(streams)
    cli(*arguments, "--separate-collection")
    # Now both directories hold streams, so the old ones move into the new one.
    assert "Move the stream directories" in export(exit_code=2)


def test_streams_that_a_moved_profile_left_in_its_default_folder_are_found(tmp_path: Path) -> None:
    decks, kept, links = (tmp_path / name for name in ("decks", "profiles", "links"))
    default = decks / ".latinitas"
    for path in (decks, default, kept, links):
        path.mkdir()
    source, home, moved = deck(decks, "a.apkg", (AMARE,)), default / "profile.json", kept / "work.json"
    (decks / "profile.json").rename(home)
    output, claims = tmp_path / "out.csv", ("claims", "list", source, "--profile")

    def export(profile_path: Path, given: Path = source, exit_code: int = 0) -> str:
        arguments = ("--input", given, "--profile", profile_path, "--output", output, "--approve-fresh-import")
        return cli("generate", *arguments, exit_code=exit_code)

    def new(given: Path, *options: str, exit_code: int = 0) -> str:
        arguments = ("--input", given, "--profile", moved, "--new", "Neu", *SAID, *options)
        return cli("streams", "confirm", *arguments, exit_code=exit_code)

    cli("streams", "confirm", "--input", source, "--profile", home, "--new", "Schule", *SAID)
    record(source, home, {"amō": "withheld"})
    export(home)
    expected = output.read_bytes()
    # While the original exists, the other profile is one of its own.
    shutil.copy(home, moved)
    export(moved)
    assert output.read_bytes() != expected
    adjacent(source, "checkpoint").unlink()
    home.unlink()

    link = links / "link.apkg"
    link.symlink_to(source)
    before = files(tmp_path)
    message = export(moved, exit_code=2)
    for shown in (
        message,
        export(moved, link, exit_code=2),
        cli("preview", "--input", source, "--profile", moved, exit_code=2),
        cli(*claims, moved, exit_code=1),
        new(source, "--separate-collection", exit_code=1),
    ):
        assert "stream_profile_missing" in shown and str(default / "profile.json.streams") in shown
    assert files(tmp_path) == before
    streams = default / "profile.json.streams"
    # The folder of the link counts as well as that of its target.
    default.rename(links / ".latinitas")
    assert str(links / ".latinitas" / streams.name) in export(moved, link, exit_code=2)
    (links / ".latinitas").rename(default)
    assert f"Move {streams} to {kept / 'work.json.streams'}, or move the profile back to {home}" in message
    moved.rename(home)
    export(home)
    assert output.read_bytes() == expected
    home.rename(moved)
    streams.rename(kept / "work.json.streams")
    export(moved)
    assert output.read_bytes() == expected
    (kept / "work.json.streams").rename(streams)

    # A CSV has its own scope, so such a directory is only named before an approval.
    rows, _ = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb")])
    rows = rows.rename(decks / "rows.csv")
    arguments = ("--input", rows, "--profile", tmp_path / "profile.json", "--output", output)
    cli("generate", *arguments, "--approve-scope")
    adjacent(rows, "checkpoint").unlink()
    assert str(streams) in cli("generate", *arguments, exit_code=2)

    other = deck(tmp_path, "other.apkg", (DARE,)).rename(decks / "other.apkg")
    assert "--separate-collection" in new(other, exit_code=1)
    new(other, "--separate-collection")
    # Without streams, the folder means nothing.
    shutil.rmtree(streams)
    shutil.rmtree(kept / "work.json.streams")
    export(moved)


def test_an_old_copy_of_the_streams_is_never_chosen_without_a_question(
    adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _, b, _ = adopted
    generate(b)
    expected = (tmp_path / "out.csv").read_bytes()
    streams, copy = tmp_path / "profile.json.streams", tmp_path / "old.json.streams"
    shutil.copytree(streams, copy)
    # The rejection of dedī is missing from the copy, which sorts first.
    (copy / next(streams.glob("stream-*")).name / "claims.json").unlink()
    (tmp_path / "profile.json").rename(tmp_path / "work.json")
    before = files(tmp_path)
    shown = generate(b, exit_code=2, saved="work.json")
    assert str(streams) in shown and str(copy) in shown and "keep the current one" in shown
    assert "Rename" not in shown and files(tmp_path) == before
    (tmp_path / "away").mkdir()
    copy.rename(tmp_path / "away" / copy.name)
    assert "Rename" in generate(b, exit_code=2, saved="work.json")
    streams.rename(tmp_path / "work.json.streams")
    generate(b, saved="work.json")
    assert (tmp_path / "out.csv").read_bytes() == expected


def test_a_link_and_its_target_are_not_two_copies(adopted: tuple[Path, Path, Path], tmp_path: Path) -> None:
    _, b, _ = adopted
    generate(b)
    expected = (tmp_path / "out.csv").read_bytes()
    kept, output = tmp_path / "kept", tmp_path / "out.csv"
    kept.mkdir()
    (tmp_path / "profile.json").rename(kept / "renamed.json")
    (kept / "old.json.streams").symlink_to(tmp_path / "profile.json.streams")
    arguments = ("generate", "--input", b, "--profile", kept / "renamed.json", "--output", output)
    shown = cli(*arguments, exit_code=2)
    # To move the target away would break the link, and nothing would find the streams then.
    assert "Rename" in shown and "old.json.streams" in shown and "keep the current one" not in shown
    (kept / "old.json.streams").rename(kept / "renamed.json.streams")
    cli(*arguments)
    assert output.read_bytes() == expected


def test_the_advice_for_a_missing_profile_fits_what_lies_in_the_folder(
    adopted: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, b, _ = adopted
    (tmp_path / "profile.json").rename(tmp_path / "renamed.json")
    new = deck(tmp_path, "new.apkg", (AMARE,))
    (tmp_path / "profile.json").unlink()
    # Another directory with the same settings comes first, but the input belongs to this one.
    shutil.copytree(tmp_path / "profile.json.streams", tmp_path / "a.json.streams")
    (similar,) = (tmp_path / "a.json.streams").glob("stream-*/stream.json")
    similar.write_text(json.dumps({**json.loads(similar.read_text()), "sources": []}))
    shown = generate(b, exit_code=2, saved="renamed.json")
    assert "profile.json.streams" in shown and "--separate-collection" not in shown
    monkeypatch.setattr(interaction, "_is_interactive", lambda: True)
    arguments = ("streams", "confirm", "--input", new, "--profile", tmp_path / "renamed.json", "--new", "Schule", *SAID)
    refusal = CliRunner().invoke(app, [str(a) for a in arguments], input="n\n")
    assert refusal.exit_code == 1 and not (tmp_path / "renamed.json.streams").exists()
    # The question names each directory with its own way back.
    assert refusal.output.count("Rename ") == 2
    shutil.move(tmp_path / "profile.json.streams", tmp_path / "away")
    advice = shlex.split(generate(new, exit_code=2, saved="renamed.json").split("`")[1])
    shutil.move(tmp_path / "away", tmp_path / "profile.json.streams")
    assert advice[-1] == "--separate-collection"
    cli(*("Schule" if part == "NAME" else part for part in advice), *SAID)
    # Renaming onto an existing directory would nest the two.
    assert "Move the stream directories" in generate(b, exit_code=2, saved="renamed.json")
    old = stream_directory(tmp_path)
    old.rename(tmp_path / "renamed.json.streams" / old.name)
    shutil.rmtree(tmp_path / "profile.json.streams")
    shutil.rmtree(tmp_path / "a.json.streams")
    generate(b, saved="renamed.json")
    # Both streams have one name now, so the ID says which is meant.
    assert old.name in confirm(b, "--continue", "Schule", exit_code=1, saved="renamed.json")
    confirm(b, "--continue", old.name, saved="renamed.json")
    recovery = ("streams", "recover", "--profile", tmp_path / "renamed.json", "--name")
    assert old.name in cli(*recovery, "Schule", exit_code=1)
    cli(*recovery, old.name)


def test_the_advice_for_a_linked_profile_names_the_full_directory(
    adopted: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _, b, _ = adopted
    (tmp_path / "kept").mkdir()
    (tmp_path / "profile.json").rename(tmp_path / "kept" / "profile.json")
    (tmp_path / "link.json").symlink_to(tmp_path / "kept" / "profile.json")
    assert str(tmp_path / "kept" / "profile.json.streams") in generate(b, exit_code=2, saved="link.json")


def test_the_missing_path_of_an_option_is_named(tmp_path: Path) -> None:
    source, _ = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb")])
    generate(source, "--approve-scope")
    result = CliRunner().invoke(
        app,
        ["generate", "--input", str(source), "--profile", str(tmp_path / "profile.json")]
        + ["--output", str(tmp_path / "out.csv"), "--checkpoint", str(tmp_path / "kpet.json")],
    )
    assert result.exit_code == 2 and str(tmp_path / "kpet.json") in result.stderr


def test_the_commands_in_messages_can_be_pasted(tmp_path: Path) -> None:
    folder = tmp_path / "Anna's Übungen"
    folder.mkdir()
    a = deck(folder, "Coll A.apkg", (AMARE,))
    confirm(a, "--new", 'Schule "Latein" $x')
    b = deck(folder, "Coll B.apkg", (AMARE, DARE))

    def pasted(message: str, *more: str, exit_code: int = 0) -> str:
        command = next(part for part in message.split("`") if part.startswith("latinitas-cards streams "))
        command = command.replace(" NAME", " " + shlex.quote('Schule "Latein" $x'))
        return cli(*shlex.split(command), *more, exit_code=exit_code)

    def listed(source: Path) -> str:
        return cli("claims", "list", source, "--profile", folder / "profile.json", exit_code=1)

    pasted(listed(b), *SAID)
    c = deck(folder, "Coll C.apkg", (AMARE, MONERE))
    pasted(generate(c, exit_code=2), *SAID)
    record(b, folder / "profile.json", {"amātum": "accepted"})
    adjacent(b, "claims").write_bytes(_claims("a"))
    pasted(generate(b, exit_code=2), *SAID, "--ignore-adjacent-state")
    decisions = stream_directory(folder) / "claims.json"
    kept = decisions.read_bytes()
    decisions.write_text("{")
    damaged = confirm(c, "--continue", 'Schule "Latein" $x', exit_code=1)
    assert f"--profile {shlex.quote(str(folder / 'profile.json'))}" in damaged
    decisions.write_bytes(kept)
    (stream_directory(folder) / "pending.json").write_text("{")
    message = generate(b, "--approve-fresh-import", exit_code=2)
    streams = cli("streams", "list", "--profile", folder / "profile.json", exit_code=1)
    for shown in (message, listed(b), streams):
        assert "`latinitas-cards streams recover " in shown and "stream_recovery_conflict" in pasted(shown, exit_code=1)


def test_a_name_in_a_stream_cannot_control_the_terminal(tmp_path: Path) -> None:
    a, b = deck(tmp_path, "a.apkg", (AMARE,)), deck(tmp_path, "b.apkg", (AMARE, DARE))
    confirm(a, "--new", "Schule")
    file, saved = stream_directory(tmp_path) / "stream.json", tmp_path / "profile.json"
    file.write_text(json.dumps({**json.loads(file.read_text()), "name": "S\u202e"}))

    def shown(*arguments: object) -> None:
        output = CliRunner().invoke(app, [str(argument) for argument in arguments]).output
        plain = output.partition("status:")[0].rpartition("]\n")[2]
        assert "S\\u202e" in plain and "\u202e" not in output, output

    shown("claims", "list", b, "--profile", saved)
    (file.parent / "pending.json").write_text("{")
    shown("streams", "list", "--profile", saved)
    (file.parent / "pending.json").unlink()
    # With other identity settings, the summary of a new stream names the old one.
    saved.write_text(saved.read_text().replace('"Vokabel"', '"Grammatik"'))
    shown("streams", "confirm", "--input", b, "--profile", saved, "--new", "Neu", *SAID)


def test_a_fresh_import_request_names_a_directory_without_its_profile(tmp_path: Path) -> None:
    source, _ = write_deck(tmp_path, [("amāre, amō, amāvī, amātum", "Verb")])
    (tmp_path / "gone.json.streams").mkdir()
    generate(source, "--approve-scope")
    adjacent(source, "checkpoint").unlink()
    assert "gone.json.streams" in generate(source, exit_code=2)
    # The same holds for a profile in another folder.
    (tmp_path / "other").mkdir()
    shutil.copy(tmp_path / "profile.json", tmp_path / "other")
    elsewhere = ("--profile", tmp_path / "other" / "profile.json", "--output", tmp_path / "out.csv")
    assert "gone.json.streams" in cli("generate", "--input", source, *elsewhere, exit_code=2)
    # What cannot be read may contain this input, so no approval passes over it.
    (tmp_path / "gone.json.streams").chmod(0)
    refused = generate(source, "--approve-fresh-import", exit_code=2)
    (tmp_path / "gone.json.streams").chmod(0o700)
    assert "stream_profile_missing" in refused and "Restore the access" in refused


def test_directories_of_others_never_stop_a_run_without_a_stream(tmp_path: Path) -> None:
    source = deck(tmp_path, "a.apkg", (AMARE,))
    (tmp_path / "music.streams" / "notes").mkdir(parents=True)
    other = tmp_path / "other.json.streams"
    other.mkdir()
    (tmp_path / "other.json").write_text("{}")
    other.chmod(0)
    output = tmp_path / "music.streams" / "notes" / "out.csv"
    arguments = ("generate", "--input", source, "--profile", tmp_path / "profile.json", "--output", output)
    try:
        assert "Rename" not in cli(*arguments, exit_code=2)
        cli(*arguments, "--approve-fresh-import")
        cli(*arguments)
    finally:
        other.chmod(0o700)
    # A damaged stream still counts as one.
    (tmp_path / "music.streams" / "notes" / "pending.json").write_text("{")
    assert "stream_profile_missing" in generate(source, exit_code=2)


def test_nothing_is_confirmed_without_the_learner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = deck(tmp_path, "a.apkg", (AMARE,))
    arguments = ["streams", "confirm", "--input", str(source), "--profile", str(tmp_path / "profile.json")]
    before = files(tmp_path)
    assert "prompt_required" in cli(*arguments, "--new", "Schule", "--confirmed-by", "Me", exit_code=2)
    assert "--confirmed-by" in cli(*arguments, "--new", "Schule", "--confirm", exit_code=2)
    for options in ((), ("--new", "A", "--continue", "B")):
        cli(*arguments, *SAID, *options, exit_code=1)
    monkeypatch.setattr(interaction, "_is_interactive", lambda: True)
    for answer, exit_code in (("n\n", 1), ("y\n", 0)):
        assert files(tmp_path) == before
        result = CliRunner().invoke(app, [*arguments, "--new", "Schule", "--confirmed-by", "Me"], input=answer)
        assert result.exit_code == exit_code, result.output
    assert files(tmp_path).keys() > before.keys()


def test_list_shows_what_is_stored_and_what_is_damaged(adopted: tuple[Path, Path, Path], tmp_path: Path) -> None:
    _, _, stream = adopted
    arguments = ("streams", "list", "--profile", tmp_path / "profile.json", "--json")
    (listed,) = json.loads(cli(*arguments))["streams"]
    assert (listed["name"], listed["same_identity_settings"], listed["problem"]) == ("Schule", True, None)
    assert [s["name"] for s in listed["sources"]] == ["collection-A.apkg", "collection-B.apkg"]
    assert listed["files"] == {"checkpoint": "present", "nominal-checkpoint": "none", "claims": "present"}
    (stream / "stream.json").write_text("{")
    (damaged,) = json.loads(cli(*arguments, exit_code=1))["streams"]
    assert damaged["problem"] == "stream_corrupt"


def test_setup_warns_about_rejections_that_only_the_stream_holds(tmp_path: Path) -> None:
    usage: Note = ("g1", "Verb", "iubēre", "iubēre + AcI, iubeō, iussī, iussum")
    source = deck(tmp_path, "a.apkg", (usage,), profile(ALL_ON, **GUID))
    saved = tmp_path / "profile.json"
    confirm(source, "--new", "Schule")
    record(source, saved, {"iubeō": "withheld", "iubēre": "withheld"})
    assert not adjacent(source, "claims").exists()
    options = ("setup", "--input", source, "--profile", saved, "--reconfigure", "--non-interactive", "--no-usage-notes")
    shown = cli(*options)
    assert "Warning: 1 recorded rejection(s) stop counting with these settings" in shown
    assert "iubēre (present_infinitive, label)" in shown and "iubeō (" not in shown
    (stream_directory(tmp_path) / "claims.json").write_text("{")
    assert "review_state_corrupt" in cli(*options)
