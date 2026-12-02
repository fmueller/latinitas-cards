"""Closed, pre-dispatch-only platform refusal qualification for isolation /3."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import os
import platform
import signal
import sys
from pathlib import Path
from types import CodeType, FrameType
from typing import Literal, Self, cast

from pydantic import model_validator

from .acceptance_records import Hash, Record, Text, canonical, digest

PROFILES = {
    "3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]": (
        "889c603f0d17cb54060951bcf4c4f9b8c9ebd9e52b392c70209bbb9755d797d9",
        (
            "ca4f6e60e0d6cf7680eb6f35c6f762aa40eaea3f723624edf4807bac8992ac33",
            "21ecc4c8f4fcf641974fc0d9cc28e97b07670ed1cef7e9d96769b31bb8345586",
            "7aa8725afbe9b9fc47a825b4e7c0330fa374432f481d7be8202b96f56eeac9a0",
        ),
    ),
    "3.14.7 (main, Sep  1 2026, 14:18:09) [Clang 22.1.3 ]": (
        "241bf774a81580bb760adf960b48df7e6b23b1de026c9c912d4ca6be1a08241e",
        (
            "240eba74565cd0dc4f99f182f7afc32bbea0593016ddb34165b529b5bcb6be0a",
            "6628ffdd65c093a6c08cae01ffe82877d3ced515aac9e7be0cff16512c30a7d9",
            "9db56d38172c4c9e689b21cc58c8538008b09d86b682faf4dd193b529cdd79d5",
        ),
    ),
}
CLTK_SOURCES = (
    "a58fea4f09bfb93d44594cf787189f7bba64f3a12d48bb83432ba414b577c47a",
    "e9f12065ffb52b4abe4f20e65d3ea087f13f9ad2bf8f8f7f81fefd086ab9d4c3",
)
CHAIN = (
    ("subprocess", "Popen._execute_child"),
    ("subprocess", "Popen.__init__"),
    ("subprocess", "run"),
    ("subprocess", "check_output"),
    ("platform", "_Processor.from_subprocess"),
    ("platform", "_Processor.get"),
    ("platform", "uname_result.processor"),
    ("functools", "cached_property.__get__"),
    ("platform", "uname_result.__iter__"),
    ("platform", "platform"),
    ("cltk.core.provenance", "build_provenance_record"),
    ("cltk.nlp", "NLP.analyze"),
)
POpen_REQUEST: dict[str, object] = {
    "args": ["uname", "-p"],
    "bufsize": -1,
    "executable": None,
    "stdin": None,
    "stdout": -1,
    "stderr": -3,
    "preexec_fn": None,
    "close_fds": True,
    "shell": False,
    "cwd": None,
    "env": None,
    "universal_newlines": None,
    "startupinfo": None,
    "creationflags": 0,
    "restore_signals": True,
    "start_new_session": False,
    "pass_fds": (),
    "user": None,
    "group": None,
    "extra_groups": None,
    "encoding": "utf8",
    "errors": None,
    "text": True,
    "umask": -1,
    "pipesize": -1,
    "process_group": -1,
}


def typed(value: object, depth: int = 0) -> object:
    """Encode only exact primitive types, never invoking caller repr/conversions."""
    if depth > 32:
        raise ValueError("audit value nesting limit")
    # Identity checks come first: ==/in can run a metaclass __eq__, and isinstance can run a __class__ property.
    kind = type(value)
    if value is None:
        name, encoded = "null", None
    elif kind is bool or kind is int or kind is str:
        name, encoded = kind.__name__, value
    elif kind is bytes and isinstance(value, bytes):
        name, encoded = "bytes", value.hex()
    elif (kind is tuple or kind is list) and isinstance(value, tuple | list):
        name = kind.__name__
        encoded = [typed(item, depth + 1) for item in value]
    elif kind is dict and isinstance(value, dict) and all(type(key) is str for key in value):
        name = "dict"
        encoded = {key: typed(item, depth + 1) for key, item in value.items()}
    else:
        raise ValueError("unsupported audit value")
    return {"type": name, "value": encoded}


AUDIT_REQUEST = canonical(typed(("uname", ["uname", "-p"], None, None))).decode()
POPEN_REQUEST = canonical(typed(POpen_REQUEST)).decode()
AUDIT_SHA256 = hashlib.sha256(AUDIT_REQUEST.encode()).hexdigest()


def environment_digest(entries: list[bytes]) -> str:
    return digest(sorted(entry.hex() for entry in entries))


class InspectionQualification(Record):
    policy: Literal["cltk-platform-pre-dispatch/1"] = "cltk-platform-pre-dispatch/1"
    python: Text
    interpreter_sha256: Hash
    cltk: Literal["2.5.1"] = "2.5.1"
    source_sha256: tuple[Hash, Hash, Hash, Hash, Hash]
    audit_request: Text
    popen_request: Text
    effective_cwd: Text
    effective_environment_sha256: Hash

    @model_validator(mode="after")
    def qualified_profile(self) -> Self:
        profile = PROFILES.get(self.python)
        if (
            profile is None
            or self.interpreter_sha256 != profile[0]
            or self.source_sha256 != (*profile[1], *CLTK_SOURCES)
            or self.audit_request != AUDIT_REQUEST
            or self.popen_request != POPEN_REQUEST
            or not Path(self.effective_cwd).is_absolute()
        ):
            raise ValueError("unsupported platform-inspection qualification")
        return self


class ProcessRefusal(Record):
    event: Text
    audit_sha256: Hash
    classification: Literal["cltk-platform-information", "unclassified"]
    qualification_sha256: Hash | None

    @model_validator(mode="after")
    def qualified_request(self) -> Self:
        qualified = self.classification == "cltk-platform-information"
        if qualified != (self.qualification_sha256 is not None):
            raise ValueError("refusal qualification binding missing or unexpected")
        if qualified and (self.event != "subprocess.Popen" or self.audit_sha256 != AUDIT_SHA256):
            raise ValueError("qualified refusal has unexpected audit request")
        return self


class InspectionVerifier:
    """Trusted bootstrap state; no optional imports or subprocess is performed here."""

    def __init__(self) -> None:
        self.qualification: InspectionQualification | None = None
        self.used = False
        self.active = False
        self.ready = False
        self.paths: list[Path] = []
        self.codes: dict[tuple[str, str], list[CodeType]] = {}
        try:
            profile = PROFILES[sys.version]
            if platform.machine() != "x86_64" or sys.flags.optimize != 0:
                return
            executable = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
            if executable != profile[0]:
                return
            import functools
            import subprocess

            distribution = importlib.metadata.distribution("cltk")
            if distribution.version != "2.5.1":
                return
            self.paths = [Path(cast(str, module.__file__)) for module in (platform, subprocess, functools)] + [
                Path(str(distribution.locate_file(relative))) for relative in ("cltk/nlp.py", "cltk/core/provenance.py")
            ]
            modules = ("platform", "subprocess", "functools", "cltk.nlp", "cltk.core.provenance")
            self.hashes = (*profile[1], *CLTK_SOURCES)
            for module, path, expected in zip(modules, self.paths, self.hashes, strict=True):
                source = path.read_bytes()
                if hashlib.sha256(source).hexdigest() != expected:
                    return
                pending = [compile(source, str(path), "exec", flags=0, dont_inherit=True, optimize=0)]
                while pending:
                    code = pending.pop()
                    self.codes.setdefault((module, code.co_qualname), []).append(code)
                    pending.extend(item for item in code.co_consts if isinstance(item, CodeType))
            libc = ctypes.CDLL(None)
            self.environ = ctypes.c_void_p.in_dll(libc, "environ")
            self.strnlen = libc.strnlen
            self.strnlen.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            self.strnlen.restype = ctypes.c_size_t
            self.cwd = os.environ["HOME"]
            self.environment = environment_digest(
                [os.fsencode(k) + b"=" + os.fsencode(v) for k, v in os.environ.items()]
            )
            if os.getcwd() != self.cwd or environment_digest(self.native_entries()) != self.environment:
                return
            self.ready = True
        except (OSError, ValueError, KeyError, AttributeError, importlib.metadata.PackageNotFoundError):
            return

    def native_entries(self) -> list[bytes]:
        if not self.environ.value:
            raise ValueError("unreadable native environment")
        array = ctypes.cast(self.environ, ctypes.POINTER(ctypes.c_void_p))
        entries: list[bytes] = []
        keys: set[bytes] = set()
        total = 0
        for index in range(256):
            pointer = array[index]
            if not pointer:
                return entries
            length = self.strnlen(pointer, 65537)
            total += length
            if length > 65536 or total > 65536:
                raise ValueError("unsafe native environment size")
            entry = ctypes.string_at(pointer, length)
            key, separator, _ = entry.partition(b"=")
            if not separator or not key or key in keys:
                raise ValueError("unsafe native environment key")
            keys.add(key)
            entries.append(entry)
        raise ValueError("unsafe native environment count")

    def refusal(self, event: str, args: tuple[object, ...], frame: FrameType) -> ProcessRefusal:
        try:
            request = canonical(typed(args))
            audit_hash = hashlib.sha256(request).hexdigest()
        except (ValueError, TypeError):
            request = b""
            audit_hash = digest({"event": event, "unsupported-value": True})
        qualified = False
        if (
            self.ready
            and not self.used
            and not self.active
            and event == "subprocess.Popen"
            and request.decode() == AUDIT_REQUEST
        ):
            self.active = True
            mask = None
            try:
                mask = signal.pthread_sigmask(
                    signal.SIG_BLOCK, signal.valid_signals() - {signal.SIGKILL, signal.SIGSTOP}
                )
                if len(os.listdir("/proc/self/task")) != 1 or os.getcwd() != self.cwd:
                    raise ValueError("qualification requires quiescent private cwd")
                before = environment_digest(self.native_entries())
                if before != self.environment:
                    raise ValueError("native environment changed")
                current: FrameType | None = frame
                popen: FrameType | None = None
                for role in CHAIN:
                    if current is None or not any(current.f_code == code for code in self.codes.get(role, ())):
                        raise ValueError("unexpected executable call chain")
                    if current.f_globals.get("__name__") != role[0]:
                        raise ValueError("unexpected caller module")
                    if role == ("subprocess", "Popen.__init__"):
                        popen = current
                    current = current.f_back
                assert popen is not None
                count = popen.f_code.co_argcount + popen.f_code.co_kwonlyargcount
                actual = {name: popen.f_locals[name] for name in popen.f_code.co_varnames[:count] if name != "self"}
                if canonical(typed(actual)).decode() != POPEN_REQUEST:
                    raise ValueError("unexpected Popen parameters")
                if any(
                    hashlib.sha256(path.read_bytes()).hexdigest() != expected
                    for path, expected in zip(self.paths, self.hashes, strict=True)
                ):
                    raise ValueError("pinned source changed")
                if (
                    len(os.listdir("/proc/self/task")) != 1
                    or os.getcwd() != self.cwd
                    or environment_digest(self.native_entries()) != before
                ):
                    raise ValueError("qualification observation changed")
                self.qualification = InspectionQualification(
                    python=sys.version,
                    interpreter_sha256=PROFILES[sys.version][0],
                    source_sha256=self.hashes,
                    audit_request=AUDIT_REQUEST,
                    popen_request=POPEN_REQUEST,
                    effective_cwd=self.cwd,
                    effective_environment_sha256=before,
                )
                self.used = True
                qualified = True
            except (OSError, ValueError, KeyError, TypeError):
                pass
            finally:
                self.active = False
                if mask is not None:
                    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        return ProcessRefusal(
            event=event,
            audit_sha256=audit_hash,
            classification="cltk-platform-information" if qualified else "unclassified",
            qualification_sha256=digest(self.qualification) if qualified else None,
        )
