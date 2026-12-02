"""Linux execution-v2 boundary; execution-v1 never enters this launcher."""

from __future__ import annotations

import _hashlib
import _signal  # type: ignore[import-not-found]
import ctypes
import errno
import functools
import gc
import hashlib
import hmac
import itertools
import mmap
import os
import platform
import runpy
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType
from typing import Annotated, Literal, NoReturn, Self, cast

from pydantic import Field, model_validator

from . import cltk_inspection
from .acceptance_records import Hash, Record, Text, canonical, decode_json, digest
from .cltk_inspection import InspectionQualification, InspectionVerifier, ProcessRefusal, environment_digest

SETUP = (
    "Use Linux x86-64 with unprivileged user/network namespaces, seccomp and executable memory enabled "
    "on ordinary GIL-enabled CPython 3.13/3.14"
)
MECHANISM = "linux-netns-seccomp/3"
MAX_FRAME = 4096
MAX_EVENTS_BYTES = 1024 * 1024
type UInt = Annotated[int, Field(ge=0)]
type Emit = Callable[[str, object], None]
type Finish = Callable[[int, int, bool], bool]
type Complete = Callable[[], NoReturn]
# x86-64 runtime audit hook: lock incq (%rdx); xor %eax,%eax; ret. It counts every event and never vetoes.
_COUNTER_HOOK = bytes.fromhex("f048ff0231c0c3")
_MONITORING_EVENTS = tuple(
    value for value in vars(sys.monitoring.events).values() if type(value) is int and value and not value & (value - 1)
)


class Capability(Record):
    operation: Literal["socket-create", "loopback-bind"]
    family: UInt
    address: str | None
    succeeded: bool
    error: Text | None


class Attempt(Record):
    event: Text
    detail: Text


class _IsolationFields(Record):
    platform: Text
    architecture: Literal["x86_64", "aarch64"]
    python: Text
    interpreter_sha256: Hash
    boundary_sha256: Hash
    established: bool
    capabilities: tuple[Capability, ...]
    communication_attempts: tuple[Attempt, ...]
    termination: Text | None

    @model_validator(mode="after")
    def unique_arrays(self) -> Self:
        # The frozen proof retains ordered event multiplicity, unlike other records.
        return self


class IsolationProofV2(_IsolationFields):
    mechanism: Literal["linux-netns-seccomp/2"] = "linux-netns-seccomp/2"


class IsolationProof(_IsolationFields):
    mechanism: Literal["linux-netns-seccomp/3"] = "linux-netns-seccomp/3"
    process_refusals: tuple[ProcessRefusal, ...]
    inspection_qualification: InspectionQualification | None

    @model_validator(mode="after")
    def bound_qualification(self) -> Self:
        qualified = [r for r in self.process_refusals if r.classification == "cltk-platform-information"]
        qualification = self.inspection_qualification
        if len(qualified) > 1 or bool(qualified) != (qualification is not None):
            raise ValueError("at most one bound inspection qualification is permitted")
        if qualification is not None and (
            self.architecture != "x86_64"
            or qualification.python != self.python
            or qualification.interpreter_sha256 != self.interpreter_sha256
            or qualified[0].qualification_sha256 != digest(qualification)
        ):
            raise ValueError("inspection qualification identity mismatch")
        return self


def read_isolation_proof(data: bytes | str) -> IsolationProofV2 | IsolationProof:
    raw = decode_json(data)
    if isinstance(raw, dict) and raw.get("mechanism") == "linux-netns-seccomp/2":
        return IsolationProofV2.read_json(data)
    return IsolationProof.read_json(data)


@dataclass(frozen=True)
class IsolatedRun:
    stdout: bytes
    stderr: bytes
    proof: IsolationProof
    error: str | None


def _event_writer(fd: int, key: bytes) -> tuple[Emit, Finish]:
    lock = threading.Lock()
    sequence = 0
    total = 0
    # Bound before worker code runs: replacing module or builtin attributes cannot reach these.
    write, sign, size, stop = os.write, _hashlib.hmac_digest, len, os._exit

    def emit(kind: str, value: object) -> None:
        nonlocal sequence, total
        with lock:
            # Any interruption, including a signal handler's exception, loses a record and so ends the invocation.
            try:
                payload = sequence.to_bytes(8) + canonical({"kind": kind, "value": value})
                signed = sign(key, payload, "sha256") + payload
                frame = size(signed).to_bytes(4) + signed
                total += size(frame)
                if size(frame) > MAX_FRAME or total > MAX_EVENTS_BYTES or write(fd, frame) != size(frame):
                    stop(125)
                sequence += 1
            except BaseException:
                stop(125)

    def finish(native: int, hooks: int, poisoned: bool) -> bool:
        # Raises no audit events and calls only callables bound at bootstrap.
        try:
            value = b'{"hooks":%d,"native":%d,"poisoned":%s}' % (hooks, native, b"true" if poisoned else b"false")
            payload = sequence.to_bytes(8) + b'{"kind":"complete","value":' + value + b"}"
            signed = sign(key, payload, "sha256") + payload
            frame = size(signed).to_bytes(4) + signed
            return total + size(frame) <= MAX_EVENTS_BYTES and write(fd, frame) == size(frame)
        except BaseException:
            return False

    return emit, finish


class _EventReader:
    def __init__(self, fd: int, key: bytes) -> None:
        self.fd = fd
        self.key = key
        self.established = False
        self.complete = False
        self.capabilities: list[Capability] = []
        self.attempts: list[Attempt] = []
        self.refusals: list[ProcessRefusal] = []
        self.qualification: InspectionQualification | None = None
        self.error: str | None = None
        self.unrecorded = False

    def read(self) -> None:
        pending = b""
        sequence = 0
        total = 0
        failed = False
        try:
            while chunk := os.read(self.fd, MAX_FRAME):
                total += len(chunk)
                if total > MAX_EVENTS_BYTES:
                    self.error = "security event channel overflow"
                    failed = True
                if failed:
                    continue
                pending += chunk
                while len(pending) >= 4:
                    length = int.from_bytes(pending[:4])
                    if not 40 < length <= MAX_FRAME - 4:
                        raise ValueError("invalid frame size")
                    if len(pending) < length + 4:
                        break
                    signed, pending = pending[4 : length + 4], pending[length + 4 :]
                    tag, payload = signed[:32], signed[32:]
                    if not hmac.compare_digest(tag, hmac.digest(self.key, payload, "sha256")):
                        raise ValueError("unauthenticated security event")
                    if int.from_bytes(payload[:8]) != sequence:
                        raise ValueError("security event sequence mismatch")
                    sequence += 1
                    record = decode_json(payload[8:])
                    if not isinstance(record, dict) or set(record) != {"kind", "value"}:
                        raise ValueError("malformed security event")
                    kind, value = record["kind"], record["value"]
                    if self.complete:
                        self.error = "security event after completion"
                    if kind == "established" and value is True and not self.established and sequence == 1:
                        self.established = True
                    elif kind == "capability" and self.established:
                        self.capabilities.append(Capability.read_json(canonical(value)))
                    elif kind == "attempt" and self.established:
                        self.attempts.append(Attempt.read_json(canonical(value)))
                    elif kind == "refusal" and self.established:
                        if not isinstance(value, dict) or set(value) != {"refusal", "qualification"}:
                            raise ValueError("malformed refusal frame")
                        refusal = ProcessRefusal.read_json(canonical(value["refusal"]))
                        qualification = (
                            InspectionQualification.read_json(canonical(value["qualification"]))
                            if value["qualification"] is not None
                            else None
                        )
                        if refusal.classification == "cltk-platform-information":
                            if (
                                qualification is None
                                or self.qualification is not None
                                or refusal.qualification_sha256 != digest(qualification)
                                or qualification.python != sys.version
                                or qualification.interpreter_sha256
                                != hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
                            ):
                                raise ValueError("invalid refusal qualification binding")
                        elif qualification is not None:
                            raise ValueError("unclassified refusal cannot carry qualification")
                        self.qualification = qualification or self.qualification
                        self.refusals.append(refusal)
                    elif kind == "error" and isinstance(value, str) and value.strip():
                        self.error = self.error or value
                    elif kind == "complete" and self.established and not self.complete:
                        if (
                            not isinstance(value, dict)
                            or set(value) != {"hooks", "native", "poisoned"}
                            or type(value["hooks"]) is not int
                            or type(value["native"]) is not int
                            or type(value["poisoned"]) is not bool
                        ):
                            raise ValueError("malformed security event completion")
                        self.complete = True
                        # Every runtime audit event must have entered the recording Python hook.
                        self.unrecorded = value["poisoned"] or value["hooks"] != value["native"]
                    else:
                        raise ValueError("unexpected security event")
            if pending:
                self.error = "truncated security event channel"
        except (OSError, ValueError, TypeError) as exc:
            self.error = f"invalid security event channel: {exc}"
            # Keep draining so a rejected channel cannot block worker teardown.
            try:
                while os.read(self.fd, MAX_FRAME):
                    pass
            except OSError:
                pass
        finally:
            os.close(self.fd)


def _native_counter() -> memoryview:
    """Register a runtime audit hook that counts each event without entering any Python frame."""
    if platform.machine() != "x86_64":
        raise OSError("the native audit counter supports only x86-64")
    if not sys._is_gil_enabled():
        raise OSError("free-threaded builds are unsupported")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    page = mmap.PAGESIZE
    # Process-lifetime pages, never unmapped: code becomes read+execute; the counter page stays read+write.
    base = libc.mmap(None, 2 * page, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
    if base is None or base == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), "native audit counter mapping failed")
    ctypes.memmove(base, _COUNTER_HOOK, len(_COUNTER_HOOK))
    if libc.mprotect(base, page, mmap.PROT_READ | mmap.PROT_EXEC):
        raise OSError(ctypes.get_errno(), "executable memory denied")
    register = ctypes.pythonapi.PySys_AddAuditHook
    register.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    register.restype = ctypes.c_int
    if register(base, base + page):
        raise OSError("native audit counter registration failed")
    return memoryview((ctypes.c_ubyte * 8).from_address(base + page)).cast("B").cast("Q")


def _audit(emit: Emit, finish: Finish, counter: memoryview) -> Complete:
    used: set[int] = set()
    inspection = InspectionVerifier()
    entries = itertools.count()
    poisoned = sealed = False
    # After sealing, only the clearing calls' own events may enter the hook, once each and in this order.
    clearing: list[str] = []
    # Everything the hook and the sealed completion call is bound now, before worker code runs.
    advance, text, number, span, stop, is_callable = next, repr, int, range, os._exit, callable
    gettrace, getprofile, gc_enabled = sys.gettrace, sys.getprofile, gc.isenabled
    settrace, setprofile = sys.settrace, sys.setprofile
    get_events, get_local_events = sys.monitoring.get_events, sys.monitoring.get_local_events
    getsignal, sigmask, block = _signal.getsignal, _signal.pthread_sigmask, signal.SIG_BLOCK
    catchable = frozenset(signal.valid_signals() - {signal.SIGKILL, signal.SIGSTOP})
    read_at, describe = os.pread, os.fstat
    task_stat = os.open("/proc/self/stat", os.O_RDONLY | os.O_CLOEXEC)
    opened = describe(task_stat)
    identity = (opened.st_dev, opened.st_ino)

    def denied(event: str) -> str:
        emit("attempt", Attempt(event=event, detail="destination redacted"))
        return "offline CLTK worker denies communication"

    def check(event: str, args: tuple[object, ...]) -> str | None:
        if event == "socket.__new__" and args[1] not in (socket.AF_INET, socket.AF_INET6):
            return denied(event)
        if event == "socket.bind":
            sock, address = args[:2]
            family = sock.family  # type: ignore[attr-defined]
            if (family, address) not in ((2, ("127.0.0.1", 0)), (10, ("::1", 0))):
                return denied(event)
            if family in used:
                return denied("socket.bind.repeated-capability")
            used.add(family)
        if event.startswith(("socket.get", "socket.connect")) or event in (
            "socket.send",
            "socket.sendto",
            "socket.sendmsg",
            "urllib.Request",
            "http.client.connect",
            "http.client.send",
        ):
            return denied(event)
        if event.startswith(("subprocess.", "os.exec", "os.posix_spawn")) or event in (
            "os.fork",
            "os.forkpty",
            "os.system",
        ):
            # Defer signal delivery until the refusal is recorded, so a handler cannot discard it.
            mask = None
            try:
                try:
                    mask = signal.pthread_sigmask(
                        signal.SIG_BLOCK, signal.valid_signals() - {signal.SIGKILL, signal.SIGSTOP}
                    )
                    # Frame 1 is the audit wrapper; frame 2 is the audited caller.
                    refusal = inspection.refusal(event, args, sys._getframe(2))
                except BaseException:
                    refusal = ProcessRefusal(
                        event=event,
                        audit_sha256=digest({"event": event, "unsupported-value": True}),
                        classification="unclassified",
                        qualification_sha256=None,
                    )
                emit(
                    "refusal",
                    {
                        "refusal": refusal,
                        "qualification": inspection.qualification
                        if refusal.classification == "cltk-platform-information"
                        else None,
                    },
                )
                if refusal.classification == "unclassified":
                    emit(
                        "error",
                        f"Python process launch refused: {event}; "
                        "qualification requires exact reviewed runtime/context",
                    )
            finally:
                if mask is not None:
                    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            return "offline CLTK worker prohibits child processes"
        return None

    def audit(event: str, args: tuple[object, ...]) -> None:
        nonlocal poisoned
        # Entry is counted first. Any later exception, such as stack exhaustion or a signal
        # handler's, may have lost a record; entry failures show as a native/hook imbalance.
        try:
            advance(entries)
            if sealed:
                if not clearing or clearing.pop() != event:
                    raise OSError("audit event after the completion seal")
                message = None
            else:
                message = check(event, args)
        except BaseException:
            poisoned = True
            stop(125)
        if message is not None:
            raise PermissionError(message)

    def observe() -> tuple[int, int]:
        # Reads raise no audit events and run no worker-replaceable code.
        return counter[0], number(text(entries)[6:-1])

    sys.addaudithook(audit)
    native, hooks = observe()
    sys.audit("latinitas.isolation.counter-self-test")
    native_start, hooks_start = observe()
    if native_start - native != 1 or hooks_start - hooks != 1:
        raise OSError("native audit counter self-test failed")

    def quiet() -> bool:
        # Raises no audit events and calls only callables bound at bootstrap.
        if gettrace() is not None or getprofile() is not None or gc_enabled():
            return False
        for tool in span(6):
            if get_events(tool):
                return False
            for code in codes:
                if get_local_events(tool, code):
                    return False
        for signum in catchable:
            if is_callable(getsignal(signum)):
                return False
        sigmask(block, catchable)
        data, described = read_at(task_stat, 4096, 0), describe(task_stat)
        threads = number(data[data.rindex(b")") + 2 :].split()[17])
        return (described.st_dev, described.st_ino) == identity and threads == 1

    def complete() -> NoReturn:
        nonlocal sealed
        try:
            # These steps raise audit events, so worker callbacks can still run; the sealed check catches any left.
            while len(os.listdir("/proc/self/task")) != 1:
                time.sleep(0.01)
            gc.collect()
            gc.disable()
            sys.stdout.flush()
            sys.stderr.flush()
            # Twice: callbacks or finalizers run by the first pass can install new ones.
            _quiesce()
            _quiesce()
            # From here any other audit event poisons, so no worker callback can raise an unrecorded one.
            clearing[:] = ["sys.setprofile", "sys.settrace"]
            sealed = True
            # Clears C-level callbacks too, which the getters cannot see. Installing one raises
            # sys.settrace or sys.setprofile first, so a callback set during these events poisons.
            settrace(None)
            setprofile(None)
            if clearing or not quiet():
                raise OSError("worker callbacks or threads remained active at completion")
            native, hooks = observe()
            sent = finish(native - native_start, hooks - hooks_start, poisoned)
        except BaseException:
            stop(125)
        # A hook-entry failure after the read, such as from a pending call, moves the native counter.
        stop(0 if sent and counter[0] == native else 125)

    codes = (quiet.__code__, complete.__code__, observe.__code__, cast(FunctionType, finish).__code__)

    original_init = socket.socket.__init__
    original_bind = socket.socket.bind

    def initialize(self: socket.socket, *args: object, **kwargs: object) -> None:
        try:
            original_init(self, *args, **kwargs)  # type: ignore[arg-type]
        except OSError as exc:
            family = args[0] if args else kwargs.get("family", 2)
            emit(
                "capability",
                Capability(
                    operation="socket-create",
                    family=int(family),  # type: ignore[call-overload]
                    address=None,
                    succeeded=False,
                    error=type(exc).__name__,
                ),
            )
            raise
        emit(
            "capability",
            Capability(operation="socket-create", family=int(self.family), address=None, succeeded=True, error=None),
        )

    def bind(self: socket.socket, address: object) -> None:
        failure = None
        try:
            original_bind(self, address)  # type: ignore[arg-type]
        except OSError as exc:
            failure = type(exc).__name__
            raise
        finally:
            emit(
                "capability",
                Capability(
                    operation="loopback-bind",
                    family=int(self.family),
                    address=str(address),
                    succeeded=failure is None,
                    error=failure,
                ),
            )

    socket.socket.__init__ = initialize  # type: ignore[method-assign]
    socket.socket.bind = bind  # type: ignore[method-assign,assignment]
    # A builtin raises the send event directly, so no Python wrapper frame precedes the counted hooks.
    refuse_send = staticmethod(functools.partial(sys.audit, "socket.send"))
    socket.socket.send = refuse_send  # type: ignore[method-assign,assignment]
    socket.socket.sendall = refuse_send  # type: ignore[method-assign]
    socket.socket.sendfile = refuse_send  # type: ignore[method-assign,assignment]
    return complete


class _Instruction(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]


class _Program(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_Instruction))]


def _filter(event_fd: int) -> None:
    import fcntl

    architecture = platform.machine()
    if architecture == "x86_64":
        arch, sock, clone = 0xC000003E, 41, 56
        close, dup2, dup3, fcntl_call = 3, 33, 292, 72
        forbidden = [42, 43, 44, 46, 47, 50, 53, 57, 58, 59, 101, 155, 165, 166, 272, 288, 307, 308, 311, 321, 322]
    elif architecture == "aarch64":
        arch, sock, clone = 0xC00000B7, 198, 220
        close, dup2, dup3, fcntl_call = 57, None, 24, 25
        forbidden = [39, 40, 41, 97, 117, 199, 201, 202, 203, 206, 211, 212, 221, 242, 268, 269, 271, 280, 281]
    else:
        raise OSError("unsupported syscall architecture")
    forbidden += [425, 426, 427, 436, 438]
    instructions: list[tuple[int, int, int, int]] = []

    def load(offset: int) -> None:
        instructions.append((0x20, 0, 0, offset))

    def equal(value: int, yes: int = 0, no: int = 0) -> None:
        instructions.append((0x15, yes, no, value))

    def ret(value: int) -> None:
        instructions.append((0x06, 0, 0, value))

    kill, allow = 0x80000000, 0x7FFF0000
    load(4)
    equal(arch, yes=1)
    ret(kill)
    load(0)
    # Reject the x32 syscall bit as well as negative/foreign syscall numbers.
    instructions.append((0x35, 0, 1, 0x40000000))
    ret(kill)
    for number in forbidden:
        equal(number, no=1)
        ret(kill)
    replacements = [(close, 16), (dup3, 24)]
    if dup2 is not None:
        replacements.append((dup2, 24))
    for number, offset in replacements:
        equal(number, no=11)
        load(offset)
        for fd in (0, 1, 2, event_fd):
            equal(fd, no=1)
            ret(kill)
        ret(allow)
        load(0)
    equal(fcntl_call, no=13)
    load(16)
    equal(event_fd, no=10)
    load(24)
    for command in (fcntl.F_DUPFD, fcntl.F_DUPFD_CLOEXEC, fcntl.F_SETFD, fcntl.F_SETFL):
        equal(command, no=1)
        ret(kill)
    ret(allow)
    load(0)
    equal(435, no=1)
    ret(0x50000 | errno.ENOSYS)
    equal(clone, no=11)
    load(20)
    equal(0, yes=1)
    ret(kill)
    load(16)
    instructions.append((0x54, 0, 0, 0x7E020000))
    equal(0, yes=1)
    ret(kill)
    load(16)
    instructions.append((0x54, 0, 0, 0x10900))
    equal(0x10900, yes=1)
    ret(kill)
    # All other syscalls, except socket, retain ordinary Python behavior.
    load(0)
    equal(sock, yes=1)
    ret(allow)
    for offset in (20, 28, 36):
        load(offset)
        equal(0, yes=1)
        ret(kill)
    load(16)
    equal(2, yes=2)
    equal(10, yes=1)
    ret(kill)
    load(24)
    instructions.append((0x54, 0, 0, 0xFFFFFFFF ^ (socket.SOCK_CLOEXEC | socket.SOCK_NONBLOCK)))
    equal(1, yes=2)
    equal(2, yes=5)
    ret(kill)
    load(32)
    equal(0, yes=7)
    equal(6, yes=6)
    ret(kill)
    load(32)
    equal(0, yes=3)
    equal(17, yes=2)
    ret(kill)
    ret(kill)
    ret(allow)
    array = (_Instruction * len(instructions))(*(_Instruction(*row) for row in instructions))
    program = _Program(len(instructions), array)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(program), 0, 0):
        raise OSError(ctypes.get_errno(), "no_new_privs/seccomp setup failed")


def _establish(event_fd: int, emit: Emit, finish: Finish) -> Complete:
    import fcntl

    if sys.platform != "linux" or sys.version_info[:2] not in ((3, 13), (3, 14)):
        raise OSError("unsupported platform/Python")
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        raise OSError("unsupported interpreter ABI")
    for name in ("user", "net"):
        if os.readlink(f"/proc/self/ns/{name}") == os.environ.pop(f"LATINITAS_PARENT_{name.upper()}"):
            raise OSError("fresh user and network namespaces required")
    for fd, mode in ((0, os.O_RDONLY), (1, os.O_WRONLY), (2, os.O_WRONLY)):
        if not stat.S_ISFIFO(os.fstat(fd).st_mode):
            raise OSError("worker standard descriptors must be pipes")
        if fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != mode:
            raise OSError("worker standard descriptor access mode is unsafe")
    if event_fd <= 2 or not stat.S_ISFIFO(os.fstat(event_fd).st_mode):
        raise OSError("security descriptor must be a separate pipe")
    if fcntl.fcntl(event_fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_WRONLY:
        raise OSError("security descriptor must be write-only")
    for raw in os.listdir("/proc/self/fd"):
        fd = int(raw)
        if fd > 2 and fd != event_fd:
            try:
                os.close(fd)
            except OSError as exc:
                if exc.errno != errno.EBADF:
                    raise
    libc = ctypes.CDLL(None, use_errno=True)
    for capability in range(int(Path("/proc/sys/kernel/cap_last_cap").read_text()) + 1):
        if libc.prctl(24, capability, 0, 0, 0):
            raise OSError(ctypes.get_errno(), "capability bounding set drop failed")
    header = (ctypes.c_uint32 * 2)(0x20080522, 0)
    data = (ctypes.c_uint32 * 6)()
    if libc.capset(ctypes.byref(header), ctypes.byref(data)):
        raise OSError(ctypes.get_errno(), "capability drop failed")
    if len(os.listdir("/proc/self/task")) != 1:
        raise OSError("isolation bootstrap must be single-threaded")
    counter = _native_counter()
    _filter(event_fd)
    complete = _audit(emit, finish, counter)
    emit("established", True)
    return complete


def run_isolated(
    command: Sequence[str], *, input: bytes = b"", timeout: float = 120, resources: Path | None = None
) -> IsolatedRun:
    """Run trusted Python worker code, retaining events until invocation-wide exit."""
    if sys.platform != "linux" or sys.version_info[:2] not in ((3, 13), (3, 14)):
        raise OSError(SETUP + "; unsupported platform/Python")
    architecture = platform.machine()
    if architecture != "x86_64":
        raise OSError(SETUP + "; unsupported architecture")
    proof = IsolationProof(
        platform=platform.platform(),
        architecture=cast(Literal["x86_64", "aarch64"], architecture),
        python=sys.version,
        interpreter_sha256=hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
        boundary_sha256=digest(
            {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (Path(__file__), Path(cltk_inspection.__file__))
            }
        ),
        established=False,
        capabilities=(),
        communication_attempts=(),
        process_refusals=(),
        inspection_qualification=None,
        termination=None,
    )
    stdout, stderr, error, termination = b"", b"", None, None
    reader: _EventReader | None = None
    try:
        with TemporaryDirectory(prefix="latinitas-cltk-v2-") as home:
            cache = Path(home) / "torchinductor"
            cache.mkdir(mode=0o700)
            env = {
                "PATH": os.defpath,
                "HOME": home,
                "TORCHINDUCTOR_CACHE_DIR": str(cache),
                "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "LC_ALL": "C.UTF-8",
            }
            if resources is not None:
                env["STANZA_RESOURCES_DIR"] = str(resources.resolve())
            expected_environment = environment_digest([os.fsencode(k) + b"=" + os.fsencode(v) for k, v in env.items()])
            for name in ("user", "net"):
                env[f"LATINITAS_PARENT_{name.upper()}"] = os.readlink(f"/proc/self/ns/{name}")
            read_fd, write_fd = os.pipe()
            key = os.urandom(32)
            reader = _EventReader(read_fd, key)
            collector = threading.Thread(target=reader.read)
            collector.start()
            env["LATINITAS_EVENT_FD"] = str(write_fd)
            try:
                with subprocess.Popen(
                    [
                        "unshare",
                        "--user",
                        "--map-root-user",
                        "--net",
                        sys.executable,
                        "-m",
                        "latinitas_cards.cltk_isolation",
                        *command,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    cwd=home,
                    close_fds=True,
                    pass_fds=(write_fd,),
                    start_new_session=True,
                ) as process:
                    try:
                        stdout, stderr = process.communicate(key + input, timeout=timeout)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        stdout, stderr = process.communicate()
                        termination = "timeout; invocation killed and reaped"
                    if process.returncode != 0:
                        termination = termination or f"worker exit {process.returncode}"
            finally:
                os.close(write_fd)
                collector.join()
            if reader.unrecorded:
                termination = termination or "unrecorded security event"
    except OSError as exc:
        error = f"isolation setup unavailable: {type(exc).__name__}"
    established = reader.established if reader else False
    capabilities = tuple(reader.capabilities) if reader else ()
    attempts = tuple(reader.attempts) if reader else ()
    refusals = tuple(reader.refusals) if reader else ()
    qualification = reader.qualification if reader else None
    error = error or (reader.error if reader else None)
    if qualification is not None and (
        qualification.effective_cwd != home or qualification.effective_environment_sha256 != expected_environment
    ):
        error = error or "inspection context does not match launcher expectations"
    if any(r.classification == "unclassified" for r in refusals):
        error = error or "unclassified Python process launch refused"
    if reader is None or not reader.complete:
        error = error or "missing security event completion"
    proof = IsolationProof.model_validate(
        {
            **proof.model_dump(),
            "established": established,
            "capabilities": capabilities,
            "communication_attempts": attempts,
            "process_refusals": refusals,
            "inspection_qualification": qualification,
            "termination": termination,
        }
    )
    if termination or not established or attempts:
        error = error or termination or ("denied communication attempt" if attempts else "isolation not established")
    if error:
        error += "; " + SETUP
    return IsolatedRun(stdout, stderr, proof, error)


def _quiesce() -> None:
    """Clear and block worker callbacks; the sealed completion check confirms none came back."""
    for clear in (sys.settrace, sys.setprofile, threading.settrace, threading.setprofile):
        clear(None)
    for tool in range(6):
        if sys.monitoring.get_tool(tool) is not None:
            sys.monitoring.set_events(tool, 0)
        for event in _MONITORING_EVENTS:
            sys.monitoring.register_callback(tool, event, None)
    catchable = signal.valid_signals() - {signal.SIGKILL, signal.SIGSTOP}
    for signum in catchable:
        if callable(signal.getsignal(signum)):
            signal.signal(signum, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_BLOCK, catchable)


def main() -> None:
    fd = int(os.environ.pop("LATINITAS_EVENT_FD"))
    key = b""
    while len(key) < 32:
        chunk = os.read(0, 32 - len(key))
        if not chunk:
            sys.exit(1)
        key += chunk
    emit, finish = _event_writer(fd, key)
    try:
        complete = _establish(fd, emit, finish)
    except Exception as exc:
        emit("error", f"isolation setup unavailable: {type(exc).__name__}: {exc}")
        sys.exit(1)
    command = sys.argv[1:]
    if len(command) == 2 and command[0] == "-c":
        exec(compile(command[1], "<isolated-control>", "exec"), {"__name__": "__main__"})
    elif len(command) == 2 and command[0] == "-m":
        sys.argv = [command[1]]
        runpy.run_module(command[1], run_name="__main__", alter_sys=True)
    else:
        raise ValueError("trusted worker command must be -c CODE or -m MODULE")
    complete()


if __name__ == "__main__":
    main()
