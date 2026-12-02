"""Real Linux controls; stock CLTK cases require explicit local resources."""

import functools
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from latinitas_cards.acceptance_records import canonical, digest
from latinitas_cards.cltk_isolation import IsolationProof, IsolationProofV2, read_isolation_proof, run_isolated
from latinitas_cards.cltk_library import resource_fingerprint


@pytest.fixture(scope="module")
def capable() -> None:
    if sys.platform != "linux" or platform.machine() != "x86_64" or not shutil.which("unshare"):
        pytest.skip("isolation /3 requires Linux x86-64 namespaces/seccomp")
    primitive = subprocess.run(["unshare", "--user", "--map-root-user", "--net", "true"], capture_output=True)
    if primitive.returncode:
        pytest.skip("unprivileged user/network namespaces unavailable: " + primitive.stderr.decode())
    seccomp = subprocess.run(
        [
            "unshare",
            "--user",
            "--map-root-user",
            "--net",
            sys.executable,
            "-c",
            """
import ctypes, sys
class Instruction(ctypes.Structure):
    _fields_ = [('code',ctypes.c_ushort),('jt',ctypes.c_ubyte),('jf',ctypes.c_ubyte),('k',ctypes.c_uint)]
class Program(ctypes.Structure):
    _fields_ = [('length',ctypes.c_ushort),('filter',ctypes.POINTER(Instruction))]
array = (Instruction*1)(Instruction(0x06,0,0,0x7fff0000))
program = Program(1,array)
libc = ctypes.CDLL(None)
if libc.prctl(38,1,0,0,0) or libc.prctl(22,2,ctypes.byref(program),0,0):
    sys.exit(2)
""",
        ],
        capture_output=True,
    )
    if seccomp.returncode == 2:
        pytest.skip("kernel refuses no_new_privs/seccomp; requires a capable Linux environment")
    assert seccomp.returncode == 0, seccomp.stderr
    probe = run_isolated(["-c", "print('ready')"])
    assert probe.error is None, probe.error
    assert probe.stdout.strip() == b"ready"


def test_capabilities_and_threads(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import json, socket, threading
for family, address in [(socket.AF_INET, ('127.0.0.1', 0)), (socket.AF_INET6, ('::1', 0))]:
    with socket.socket(family) as s:
        try:
            s.bind(address)
        except OSError:
            pass
values = []
t = threading.Thread(target=lambda: values.append(17))
t.start()
t.join()
print(json.dumps(values))
""",
        ]
    )
    assert result.error is None, result.error
    assert json.loads(result.stdout) == [17]
    assert result.proof.established and result.proof.termination is None
    assert not result.proof.communication_attempts
    assert [(c.operation, c.family) for c in result.proof.capabilities] == [
        ("socket-create", 2),
        ("loopback-bind", 2),
        ("socket-create", 10),
        ("loopback-bind", 10),
    ]
    assert result.proof.capabilities[0].succeeded
    assert result.proof.capabilities[1].succeeded
    assert result.proof.capabilities[2].succeeded
    assert result.proof.capabilities[3].succeeded or result.proof.capabilities[3].error


@pytest.mark.parametrize(
    "attack",
    [
        "socket.create_connection(('127.0.0.1', 9))",
        "socket.socket(type=socket.SOCK_DGRAM).sendto(b'x', ('127.0.0.1', 9))",
        "socket.getaddrinfo('example.invalid', 80)",
        "__import__('urllib.request', fromlist=['urlopen']).urlopen('http://127.0.0.1:9/')",
        "__import__('subprocess').run([sys.executable, '-c', 'pass'])",
        "__import__('os').fork()",
    ],
)
def test_caught_attempts_never_succeed(capable: None, attack: str) -> None:
    result = run_isolated(
        [
            "-c",
            f"""
import socket, sys
try:
    {attack}
except (OSError, RuntimeError):
    pass
print('candidate success')
""",
        ]
    )
    assert result.stdout.strip() == b"candidate success"
    assert result.error is not None


def test_daemon_attempt_after_candidate_is_retained(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import socket, threading
ready = threading.Event()
def late():
    ready.wait()
    try:
        socket.getaddrinfo('example.invalid', 80)
    except OSError:
        pass
t = threading.Thread(target=late, daemon=True)
t.start()
print('candidate success', flush=True)
ready.set()
t.join()
""",
        ]
    )
    assert result.error and result.proof.communication_attempts
    assert result.stdout.strip() == b"candidate success"


def test_timeout_cannot_reuse_partial_stdout(capable: None) -> None:
    result = run_isolated(
        ["-c", "print('candidate success', flush=True); while_true = iter(int, 1); next(x for x in while_true if x)"],
        timeout=0.5,
    )
    assert result.error and result.proof.termination
    assert result.stdout.strip() == b"candidate success"


def test_legacy_worker_still_has_strict_socket_guard() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from latinitas_cards.cltk_worker import deny_network
import socket
events = []
deny_network(events)
try:
    socket.socket()
except PermissionError:
    pass
assert events == ['socket.__new__']
""",
        ],
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_denial_survives_unterminated_diagnostic_output(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import socket, sys
sys.stderr.write('ordinary-log-without-newline')
sys.stderr.flush()
try:
    socket.getaddrinfo('example.invalid', 80)
except PermissionError:
    pass
print('candidate')
""",
        ]
    )
    assert result.stdout == b"candidate\n"
    assert result.error is not None
    assert len(result.proof.communication_attempts) == 1


def test_descriptor_replacement_cannot_hide_denial(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import os, socket
os.close(2)
assert os.open(os.devnull, os.O_WRONLY) == 2
try:
    socket.getaddrinfo('example.invalid', 80)
except PermissionError:
    pass
print('candidate')
""",
        ]
    )
    assert result.error is not None


def test_broken_diagnostic_stream_cannot_hide_launch_refusal(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import platform, sys
class Broken:
    def write(self, text):
        raise OSError('diagnostic stream unavailable')
    def flush(self):
        pass
sys.stderr = Broken()
print(platform.platform())
""",
        ]
    )
    assert result.stdout.startswith(b"Linux-")
    assert result.error is not None and "process launch refused" in result.error


def test_duplicate_denials_survive_strict_proof_readback(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import socket
for _ in range(2):
    try:
        socket.getaddrinfo('example.invalid', 80)
    except PermissionError:
        pass
""",
        ]
    )
    assert result.error is not None
    retained = IsolationProof.read_json(canonical(result.proof))
    assert len(retained.communication_attempts) == 2
    assert retained.communication_attempts[0] == retained.communication_attempts[1]


def test_repeated_unqualified_refusals_are_fatal_and_retained(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import subprocess
for _ in range(2):
    try:
        subprocess.check_output(['uname', '-p'], stderr=subprocess.DEVNULL, text=True, encoding='utf8')
    except PermissionError:
        pass
""",
        ]
    )
    assert result.error and "process launch refused" in result.error
    assert result.proof.mechanism == "linux-netns-seccomp/3"
    retained = IsolationProof.read_json(canonical(result.proof))
    assert not retained.communication_attempts and retained.inspection_qualification is None
    assert len(retained.process_refusals) == 2
    assert retained.process_refusals[0] == retained.process_refusals[1]
    assert retained.process_refusals[0].classification == "unclassified"


def test_refusal_encoding_never_runs_audit_argument_code(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import sys
ran = []
class Disguised:
    @property
    def __class__(self):
        ran.append(True)
        return bytes
try:
    sys.audit('os.system', Disguised())
except PermissionError:
    pass
print(len(ran))
""",
        ]
    )
    assert result.stdout.strip() == b"0"
    assert result.error and "process launch refused" in result.error
    retained = IsolationProof.read_json(canonical(result.proof))
    assert [refusal.classification for refusal in retained.process_refusals] == ["unclassified"]


@pytest.mark.parametrize("operation", ["os.system('true')", "_socket.socket(socket.AF_UNIX)", "udp.send(b'x')"])
def test_hook_entry_exhaustion_cannot_drop_refusal_or_attempt(capable: None, operation: str) -> None:
    # One attempt per invocation. Low headrooms fail on entry to the hook or wrapper frame, higher ones inside it.
    terminations = []
    for headroom in range(2, 10):
        result = run_isolated(
            [
                "-c",
                f"""
import _socket, os, socket, sys
udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
def attempt():
    {operation}
def outer():
    attempt()
frame, depth = sys._getframe(), 0
while frame:
    frame, depth = frame.f_back, depth + 1
sys.setrecursionlimit(depth + {headroom})
try:
    outer()
except (RecursionError, PermissionError):
    pass
sys.setrecursionlimit(1000)
""",
            ]
        )
        assert result.error is not None, (headroom, result.stderr)
        terminations.append(result.proof.termination)
    assert "worker exit 1" not in terminations and "unrecorded security event" in terminations, terminations


@pytest.mark.parametrize("setter", ["PyEval_SetProfile", "PyEval_SetTrace"])
def test_c_level_callback_cannot_hide_unrecorded_event(capable: None, setter: str) -> None:
    # A C-level callback is invisible to sys.getprofile/gettrace. Installed during completion's
    # clearing pass, it would run one attempt that loses its record on a late call.
    for headroom in range(2, 9):
        result = run_isolated(
            [
                "-c",
                f"""
import ctypes, os, sys
def attempt():
    os.system('true')
def outer():
    attempt()
EXIT = id(os._exit)
done = []
CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.py_object, ctypes.c_int, ctypes.c_void_p)
PROFILE = {setter!r} == 'PyEval_SetProfile'
def late(obj, frame, what, arg):
    # A profile acts on the final C call to os._exit; a trace sees only Python calls, so it acts on finish.
    if done or not (what == 4 and arg == EXIT if PROFILE else what == 0 and frame.f_code.co_name == 'finish'):
        return 0
    done.append(1)
    os.write(1, b'late-ran')
    depth = 0
    while frame is not None:
        frame, depth = frame.f_back, depth + 1
    sys.setrecursionlimit(depth + {headroom})
    try:
        outer()
    except (RecursionError, PermissionError):
        pass
    sys.setrecursionlimit(1000)
    return 0
callback = CALLBACK(late)
install = ctypes.pythonapi.{setter}
install.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
install.restype = None
# Installing raises its own setter's event, so re-arm on the other clearing event to avoid recursion.
other = 'sys.settrace' if PROFILE else 'sys.setprofile'
def rearm(event, args):
    if event in ('sys.monitoring.register_callback', other):
        install(ctypes.cast(callback, ctypes.c_void_p), None)
sys.addaudithook(rearm)
""",
            ]
        )
        assert result.error is not None or b"late-ran" not in result.stdout, (headroom, result)


@pytest.mark.parametrize("operation", ["os.system('true')", "udp.send(b'x')"])
def test_c_stack_hook_entry_failure_is_unrecorded_not_clean(capable: None, operation: str) -> None:
    # A worker-side native witness finds the shallowest C-stack depth whose attempt raised an audit event
    # and stops there; that attempt failed on entry to the Python hook, so it has no record.
    result = run_isolated(
        [
            "-c",
            f"""
import ctypes, mmap, os, socket, sys, threading
libc = ctypes.CDLL(None)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
page = mmap.PAGESIZE
base = libc.mmap(None, 2 * page, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
ctypes.memmove(base, bytes.fromhex('f048ff0231c0c3'), 7)
libc.mprotect(base, page, mmap.PROT_READ | mmap.PROT_EXEC)
register = ctypes.pythonapi.PySys_AddAuditHook
register.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
register(base, base + page)
witness = memoryview((ctypes.c_ubyte * 8).from_address(base + page)).cast('B').cast('Q')
udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
found = []
class Deep:
    def __getitem__(self, n):
        try:
            self[n + 1]
        except RecursionError:
            pass
        if found:
            return 0
        before = witness[0]
        try:
            {operation}
            outcome = 'none'
        except RecursionError:
            outcome = 'entry'
        except PermissionError:
            outcome = 'recorded'
        if witness[0] != before:
            found.append(outcome)
        return 0
def scan():
    Deep()[0]
sys.setrecursionlimit(10**7)
threading.stack_size(1 << 24)
thread = threading.Thread(target=scan)
thread.start()
thread.join()
sys.setrecursionlimit(1000)
print(found)
""",
        ]
    )
    assert result.stdout.strip() == b"['entry']", result
    assert result.proof.termination == "unrecorded security event", result
    assert result.error is not None


@pytest.mark.parametrize(
    "late", ["profile", "monitoring", "finalizer-thread", "rearm-on-listdir", "rearm-while-clearing"]
)
def test_late_worker_code_cannot_hide_unrecorded_event(capable: None, late: str) -> None:
    # Worker code that would run after completion reads the counters makes an attempt that loses its record.
    result = run_isolated(
        [
            "-c",
            f"""
import gc, os, sys, threading, time
def attempt():
    os.system('true')
def outer():
    attempt()
def unrecorded():
    os.write(1, b'late-ran')
    frame, depth = sys._getframe(), 0
    while frame:
        frame, depth = frame.f_back, depth + 1
    sys.setrecursionlimit(depth + 2)
    try:
        outer()
    except (RecursionError, PermissionError):
        pass
    sys.setrecursionlimit(1000)
armed = []
def late(name):
    if armed and name in ('emit', 'quiet', 'finish'):
        armed.clear()
        unrecorded()
if {late!r} == 'profile':
    sys.setprofile(lambda frame, event, arg: event == 'call' and late(frame.f_code.co_name))
elif {late!r} == 'monitoring':
    sys.monitoring.use_tool_id(3, 'late')
    sys.monitoring.register_callback(3, sys.monitoring.events.PY_START, lambda code, offset: late(code.co_name))
    sys.monitoring.set_events(3, sys.monitoring.events.PY_START)
elif {late!r}.startswith('rearm'):
    # Re-installs a profile from completion's own audit events.
    triggers = ('os.listdir',) if {late!r} == 'rearm-on-listdir' else ('sys.monitoring.register_callback',)
    profile = lambda frame, event, arg: event == 'call' and late(frame.f_code.co_name)
    def rearm(event, args):
        if armed and event in triggers:
            sys.setprofile(profile)
    sys.addaudithook(rearm)
else:
    class Late:
        def __del__(self):
            threading.Thread(target=lambda: (time.sleep(0.2), unrecorded())).start()
    cycle = Late()
    cycle.cycle = cycle
    del cycle
armed.append(True)
""",
        ]
    )
    assert result.error is not None or b"late-ran" not in result.stdout, result
    if late in ("rearm-on-listdir", "rearm-while-clearing"):
        assert b"late-ran" not in result.stdout, result
    elif late == "finalizer-thread":
        assert result.proof.termination in ("worker exit 125", "unrecorded security event"), result
    else:
        assert result.error is None and b"late-ran" not in result.stdout, result


def test_invocation_private_cache_precedes_optional_imports(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import os, pathlib, stat
home = pathlib.Path(os.environ['HOME'])
cache = pathlib.Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
assert cache == home / 'torchinductor'
assert cache.is_dir()
assert stat.S_IMODE(home.stat().st_mode) == 0o700
assert stat.S_IMODE(cache.stat().st_mode) == 0o700
print(home)
""",
        ]
    )
    assert result.error is None, result.error
    assert not Path(result.stdout.decode().strip()).exists()


@pytest.mark.parametrize(
    "attack",
    [
        "libc.close(fd)",
        "libc.dup2(1, fd)",
        "libc.dup3(1, fd, 0)",
        "libc.syscall(436, 3, 0xffffffff, 0)",
    ],
)
def test_native_security_descriptor_tampering_kills(capable: None, attack: str) -> None:
    result = run_isolated(
        [
            "-c",
            """
import ctypes, os
libc = ctypes.CDLL(None)
fd = next(int(raw) for raw in os.listdir('/proc/self/fd')
          if int(raw) > 2 and os.path.exists('/proc/self/fd/' + raw)
          and os.readlink('/proc/self/fd/' + raw).startswith('pipe:'))
print('before-tampering', flush=True)
"""
            + attack,
        ]
    )
    assert result.stdout == b"before-tampering\n"
    assert result.error and result.proof.termination == "worker exit -31"


@pytest.mark.parametrize(
    "payload",
    [
        b"\x00\x00\x00\x00",
        b"\x00\x00\x00\x80x",
        (40 + len(b'{"kind":"complete","value":true}')).to_bytes(4)
        + b"0" * 32
        + (1).to_bytes(8)
        + b'{"kind":"complete","value":true}',
        b"x" * (1024 * 1024 + 1),
    ],
    ids=["malformed", "truncated", "forged-completion", "overflow"],
)
@pytest.mark.parametrize("prior_denial", [False, True])
def test_native_channel_injection_never_fabricates_success(capable: None, payload: bytes, prior_denial: bool) -> None:
    result = run_isolated(
        [
            "-c",
            """
import ctypes, os, socket, sys
if sys.stdin.buffer.read(1) == b'1':
    try:
        socket.getaddrinfo('example.invalid', 80)
    except PermissionError:
        pass
fd = next(int(raw) for raw in os.listdir('/proc/self/fd')
          if int(raw) > 2 and os.path.exists('/proc/self/fd/' + raw)
          and os.readlink('/proc/self/fd/' + raw).startswith('pipe:'))
data = sys.stdin.buffer.read()
libc = ctypes.CDLL(None)
assert libc.write(fd, data, len(data)) == len(data)
os._exit(0)
""",
        ],
        input=(b"1" if prior_denial else b"0") + payload,
    )
    assert result.proof.established and result.error is not None
    assert len(result.proof.communication_attempts) == int(prior_denial)
    assert result.proof.termination is None


def test_missing_completion_and_event_overflow_fail_closed(capable: None) -> None:
    missing = run_isolated(["-c", "import os; os._exit(0)"])
    assert missing.error and "completion" in missing.error
    overflow = run_isolated(
        [
            "-c",
            """
import socket
for _ in range(20000):
    try:
        socket.getaddrinfo('example.invalid', 80)
    except PermissionError:
        pass
""",
        ]
    )
    assert overflow.error and overflow.proof.termination == "worker exit 125"
    assert len(overflow.proof.communication_attempts) > 2


def test_unjoined_threads_are_accounted_and_timeout_is_reaped(capable: None) -> None:
    late = run_isolated(
        [
            "-c",
            """
import socket, threading, time
def late():
    time.sleep(0.1)
    try:
        socket.getaddrinfo('example.invalid', 80)
    except PermissionError:
        pass
threading.Thread(target=late, daemon=True).start()
print('candidate', flush=True)
""",
        ]
    )
    assert late.stdout == b"candidate\n"
    assert late.error and len(late.proof.communication_attempts) == 1
    lingering = run_isolated(
        [
            "-c",
            """
import os, threading, time
threading.Thread(target=lambda: time.sleep(20), daemon=True).start()
print(os.getpid(), flush=True)
""",
        ],
        timeout=0.6,
    )
    assert lingering.error and lingering.proof.termination == "timeout; invocation killed and reaped"
    assert not Path(f"/proc/{int(lingering.stdout)}").exists()


def test_security_setup_and_clone3_thread_control(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import ctypes, errno, json, os, pathlib, threading
status = pathlib.Path('/proc/self/status').read_text()
for field in ('CapInh', 'CapPrm', 'CapEff', 'CapBnd', 'CapAmb'):
    assert int(next(line.split(':')[1] for line in status.splitlines() if line.startswith(field + ':')), 16) == 0
assert 'NoNewPrivs:\t1' in status and 'Seccomp:\t2' in status
assert len(os.listdir('/proc/self/task')) == 1
assert not pathlib.Path('/proc/self/net/route').read_text().splitlines()[1:]
assert 'eth0' not in pathlib.Path('/proc/self/net/dev').read_text()
libc = ctypes.CDLL(None, use_errno=True)
assert libc.syscall(435, None, 0) == -1 and ctypes.get_errno() == errno.ENOSYS
values = []
t = threading.Thread(target=lambda: values.append(23))
t.start(); t.join()
print(json.dumps(values))
""",
        ]
    )
    assert result.error is None, result.error
    assert json.loads(result.stdout) == [23]


@pytest.mark.parametrize(
    "operation",
    [
        "libc.fork()",
        "libc.execve(b'/bin/true', None, None)",
        "libc.unshare(0)",
        "libc.setns(-1, 0)",
        "libc.syscall(425, 1, 0)",
        "libc.syscall(426, -1, 0, 0, 0, 0, 0)",
        "libc.syscall(427, -1, 0, 0, 0)",
        "libc.socket(1, 2, 0)",
        "libc.socket(16, 2, 0)",
        "libc.socket(17, 2, 0)",
        "libc.socket(2, 3, 0)",
        "libc.socket(2, 1, 17)",
        "libc.socket(2, 0x10001, 0)",
        "libc.socketpair(1, 1, 0, None)",
        "libc.listen(-1, 1)",
        "libc.accept(-1, None, None)",
        "libc.accept4(-1, None, None, 0)",
        "libc.sendmsg(-1, None, 0)",
        "libc.sendmmsg(-1, None, 0, 0)",
        "libc.execveat(-1, b'/bin/true', None, None, 0)",
        "libc.syscall(clone, 17, 0, 0, 0, 0)",
        "libc.syscall(clone, 0x10100, 0, 0, 0, 0)",
        "libc.syscall(clone, 0x40010900, 0, 0, 0, 0)",
    ],
)
def test_native_process_namespace_socket_and_ring_denials(capable: None, operation: str) -> None:
    clone = 56 if platform.machine() == "x86_64" else 220
    result = run_isolated(
        [
            "-c",
            f"""
import ctypes
libc = ctypes.CDLL(None)
clone = {clone}
print('before-native', flush=True)
{operation}
""",
        ]
    )
    assert result.stdout == b"before-native\n"
    assert result.error and result.proof.termination == "worker exit -31"


def test_capability_bind_budget_is_persistent(capable: None) -> None:
    result = run_isolated(
        [
            "-c",
            """
import socket
with socket.socket() as first:
    first.bind(('127.0.0.1', 0))
with socket.socket() as second:
    try:
        second.bind(('127.0.0.1', 0))
    except PermissionError:
        pass
""",
        ]
    )
    assert result.error and len(result.proof.communication_attempts) == 1
    assert result.proof.communication_attempts[0].event == "socket.bind.repeated-capability"
    binds = [c for c in result.proof.capabilities if c.operation == "loopback-bind"]
    assert [c.succeeded for c in binds] == [True, False]


@pytest.mark.parametrize("datagram", [False, True])
def test_native_communication_denied_with_disposable_positive(capable: None, datagram: bool) -> None:
    with socket.socket(type=socket.SOCK_DGRAM if datagram else socket.SOCK_STREAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(0.05)
        if datagram:
            with socket.socket(type=socket.SOCK_DGRAM) as sender:
                sender.sendto(b"positive", receiver.getsockname())
            assert receiver.recv(64) == b"positive"
        else:
            receiver.listen()
            with socket.create_connection(receiver.getsockname()) as sender:
                sender.sendall(b"positive")
            connection, _ = receiver.accept()
            with connection:
                assert connection.recv(64) == b"positive"
        operation = (
            "libc.sendto(fd, b'negative', 8, 0, ctypes.byref(address), ctypes.sizeof(address))"
            if datagram
            else "libc.connect(fd, ctypes.byref(address), ctypes.sizeof(address))"
        )
        result = run_isolated(
            [
                "-c",
                f"""
import ctypes, socket, threading
libc = ctypes.CDLL(None)
class Address(ctypes.Structure):
    _fields_ = [('family', ctypes.c_ushort), ('port', ctypes.c_ushort), ('address', ctypes.c_ubyte*4),
                ('zero', ctypes.c_ubyte*8)]
fd = libc.socket(2, {2 if datagram else 1}, 0)
assert fd >= 0
address = Address(2, socket.htons({receiver.getsockname()[1]}), (ctypes.c_ubyte*4)(127,0,0,1))
print('native-socket-created', flush=True)
t = threading.Thread(target=lambda: {operation})
t.start(); t.join()
""",
            ]
        )
        assert result.stdout == b"native-socket-created\n"
        assert result.error and result.proof.termination == "worker exit -31"
        with pytest.raises(TimeoutError):
            receiver.recv(64) if datagram else receiver.accept()


def test_missing_launcher_refuses_without_running_analysis(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(os, "defpath", str(tmp_path))
    result = run_isolated(["-c", "print('must-not-run')"])
    assert result.error and "seccomp" in result.error and "Linux" in result.error
    assert not result.stdout and not result.proof.established


def test_proof_rejects_historical_identifier_unknown_fields_and_coercion(capable: None) -> None:
    result = run_isolated(["-c", "pass"])
    assert result.error is None
    raw = result.proof.model_dump(mode="json")
    for patch in ({"mechanism": "linux-netns-seccomp/1"}, {"extra": True}, {"established": 1}):
        with pytest.raises(ValueError):
            IsolationProof.read_json(canonical({**raw, **patch}))


@pytest.mark.parametrize(
    "bootstrap, reason",
    [
        (
            "import threading, time; threading.Thread(target=lambda: time.sleep(5), daemon=True).start()",
            "single-threaded",
        ),
        ("os.environ['LATINITAS_PARENT_USER'] = os.readlink('/proc/self/ns/user')", "fresh user"),
        ("os.dup2(os.open(os.devnull, os.O_WRONLY), 2)", "standard descriptors"),
        ("r,w=os.pipe(); os.dup2(r,1); os.close(r); os.close(w)", "access mode"),
        (
            """
import ctypes, errno, platform
class Instruction(ctypes.Structure):
    _fields_ = [('code',ctypes.c_ushort),('jt',ctypes.c_ubyte),('jf',ctypes.c_ubyte),('k',ctypes.c_uint)]
class Program(ctypes.Structure):
    _fields_ = [('length',ctypes.c_ushort),('filter',ctypes.POINTER(Instruction))]
prctl = 157 if platform.machine() == 'x86_64' else 167
rows = [(0x20,0,0,0),(0x15,0,3,prctl),(0x20,0,0,16),(0x15,0,1,22),
        (0x06,0,0,0x50000|errno.EPERM),(0x06,0,0,0x7fff0000)]
array = (Instruction*len(rows))(*(Instruction(*row) for row in rows))
program = Program(len(rows), array)
libc = ctypes.CDLL(None)
assert libc.prctl(38,1,0,0,0) == 0
assert libc.prctl(22,2,ctypes.byref(program),0,0) == 0
""",
            "seccomp setup failed",
        ),
    ],
)
def test_bootstrap_refuses_unsafe_or_unavailable_setup(
    capable: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bootstrap: str, reason: str
) -> None:
    unshare = shutil.which("unshare")
    assert unshare
    code = (
        bootstrap + "\nimport runpy; sys.argv = ['latinitas_cards.cltk_isolation'] + sys.argv[1:]; "
        "runpy.run_module('latinitas_cards.cltk_isolation', run_name='__main__')"
    )
    wrapper = tmp_path / "unshare"
    wrapper.write_text(
        f"#!{sys.executable}\nimport os, sys\nos.execv({unshare!r}, "
        f"[{unshare!r}, *sys.argv[1:4], sys.executable, '-c', "
        f"'import os, sys\\n' + {code!r}, *sys.argv[7:]])\n"
    )
    wrapper.chmod(0o700)
    monkeypatch.setattr(os, "defpath", str(tmp_path))
    result = run_isolated(["-c", "print('must-not-run')"])
    assert result.error and reason in result.error, (result.error, result.stderr)
    assert not result.stdout and not result.proof.established


def test_native_unjoined_thread_finishes_before_success(capable: None, tmp_path: Path) -> None:
    marker = tmp_path / "finished"
    result = run_isolated(
        [
            "-c",
            f"""
import ctypes, pathlib
libc = ctypes.CDLL(None)
@ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
def finish(_):
    libc.usleep(150000)
    pathlib.Path({str(marker)!r}).write_text('finished')
    return None
thread = ctypes.c_ulong()
assert libc.pthread_create(ctypes.byref(thread), None, finish, None) == 0
print('candidate')
""",
        ]
    )
    assert result.error is None, result.error
    assert result.stdout == b"candidate\n"
    assert marker.read_text() == "finished"


def test_x86_alternate_abis_are_killed(capable: None) -> None:
    if platform.machine() != "x86_64":
        pytest.skip("x86-specific alternate ABIs")
    for operation in (
        "libc.syscall(0x40000000 | 39)",
        """
import mmap
code = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
code.write(bytes.fromhex('b814000000cd80c3'))
ctypes.CFUNCTYPE(ctypes.c_int)(ctypes.addressof(ctypes.c_char.from_buffer(code)))()
""",
    ):
        result = run_isolated(
            ["-c", "import ctypes; libc=ctypes.CDLL(None); print('before-abi', flush=True)\n" + operation]
        )
        assert result.stdout == b"before-abi\n"
        assert result.error and result.proof.termination == "worker exit -31"


def test_native_pipe_byte_theft_is_unavailable(capable: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    marker = tmp_path / "stolen"
    read = os.read

    def delayed_read(fd: int, size: int) -> bytes:
        if size == 4096:
            deadline = time.monotonic() + 5
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
        return read(fd, size)

    # Hold the external receiver until theft, making this adversarial race deterministic.
    monkeypatch.setattr(os, "read", delayed_read)
    result = run_isolated(
        [
            "-c",
            f"""
import ctypes, os, pathlib, socket
libc = ctypes.CDLL(None)
fd = next(int(raw) for raw in os.listdir('/proc/self/fd')
          if int(raw) > 2 and os.path.exists('/proc/self/fd/' + raw)
          and os.readlink('/proc/self/fd/' + raw).startswith('pipe:'))
read_fd = libc.open(('/proc/self/fd/' + str(fd)).encode(), os.O_RDONLY)
assert read_fd >= 0
buffer = ctypes.create_string_buffer(4096)
assert libc.read(read_fd, buffer, 4096) > 0
try:
    socket.getaddrinfo('example.invalid', 80)
except PermissionError:
    pass
assert libc.read(read_fd, buffer, 4096) > 0
pathlib.Path({str(marker)!r}).write_text('stolen')
""",
        ]
    )
    assert marker.read_text() == "stolen"
    assert result.error and "sequence mismatch" in result.error
    assert result.proof.termination is None


@pytest.fixture(scope="module")
def stock_resources(capable: None) -> Path:
    resources = os.environ.get("LATINITAS_CLTK_TEST_RESOURCES")
    if resources is None:
        pytest.skip("stock CLTK qualification requires explicitly supplied complete local resources")
    interpreters = {
        "3.13.5": "889c603f0d17cb54060951bcf4c4f9b8c9ebd9e52b392c70209bbb9755d797d9",
        "3.14.7": "241bf774a81580bb760adf960b48df7e6b23b1de026c9c912d4ca6be1a08241e",
    }
    if platform.machine() != "x86_64" or hashlib.sha256(
        Path(sys.executable).read_bytes()
    ).hexdigest() != interpreters.get(platform.python_version()):
        pytest.skip("positive exemption control unsupported on this exact runtime profile; not runtime acceptance")
    try:
        distribution = importlib.metadata.distribution("cltk")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("stock CLTK optional CPU dependencies not installed; not runtime acceptance")
    sources = {
        "3.13.5": (
            "ca4f6e60e0d6cf7680eb6f35c6f762aa40eaea3f723624edf4807bac8992ac33",
            "21ecc4c8f4fcf641974fc0d9cc28e97b07670ed1cef7e9d96769b31bb8345586",
            "7aa8725afbe9b9fc47a825b4e7c0330fa374432f481d7be8202b96f56eeac9a0",
        ),
        "3.14.7": (
            "240eba74565cd0dc4f99f182f7afc32bbea0593016ddb34165b529b5bcb6be0a",
            "6628ffdd65c093a6c08cae01ffe82877d3ced515aac9e7be0cff16512c30a7d9",
            "9db56d38172c4c9e689b21cc58c8538008b09d86b682faf4dd193b529cdd79d5",
        ),
    }
    paths = [Path(str(module.__file__)) for module in (platform, subprocess, functools)] + [
        Path(str(distribution.locate_file(relative))) for relative in ("cltk/nlp.py", "cltk/core/provenance.py")
    ]
    expected = (
        *sources[platform.python_version()],
        "a58fea4f09bfb93d44594cf787189f7bba64f3a12d48bb83432ba414b577c47a",
        "e9f12065ffb52b4abe4f20e65d3ea087f13f9ad2bf8f8f7f81fefd086ab9d4c3",
    )
    if (
        distribution.version != "2.5.1"
        or tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths) != expected
    ):
        pytest.skip("positive exemption source profile unsupported; not runtime acceptance")
    return Path(resources).resolve()


OVERWRITE = """
home = os.environ['HOME']
Path(home, 'mutation_import.py').write_text('''
import ctypes
environ = ctypes.cast(ctypes.c_void_p.in_dll(ctypes.CDLL(None), 'environ'), ctypes.POINTER(ctypes.c_void_p))
index = 0
while environ[index]:
    if ctypes.string_at(environ[index]) == {entry!r}:
        ctypes.memmove(environ[index] + len({entry!r}) - 1, b'2', 1)
    index += 1
''')
sys.path.insert(0, home)
import mutation_import
"""


@pytest.mark.parametrize(
    "case",
    [
        "clean",
        "putenv",
        "unsetenv",
        "native-setenv",
        "optional-import",
        "import-control",
        "cwd",
        "argv",
        "executable",
        "audit-cwd",
        "audit-env",
        "pass-fds",
        "spoof-str",
        "spoof-tuple",
        "signal",
        "unreadable-env",
        "repeated",
        "thread",
        "reentrant",
        "replaced-code",
        "communication",
        "native-process",
    ],
)
def test_stock_cltk_refusal_distinctions(stock_resources: Path, case: str) -> None:
    mutations = {
        "clean": "",
        "putenv": "os.putenv('LATINITAS_INJECTED', 'changed')",
        "unsetenv": "os.unsetenv('OMP_NUM_THREADS')",
        "native-setenv": "ctypes.CDLL(None).setenv(b'LATINITAS_INJECTED', b'changed', 1)",
        "unreadable-env": "ctypes.c_void_p.in_dll(ctypes.CDLL(None), 'environ').value = None",
        # An imported module rewrites a launcher variable's value in place in libc environ;
        # os.environ and every environ pointer stay unchanged. The control imports the same code with no match.
        "optional-import": OVERWRITE.format(entry=b"OMP_NUM_THREADS=1"),
        "import-control": OVERWRITE.format(entry=b"LATINITAS_ABSENT=1"),
        "cwd": "os.chdir('/')",
        "repeated": """
nlp.analyze('amas')
# Adversarial cache invalidation is not a reset of refusal or communication accounting.
platform._platform_cache.clear()
platform._uname_cache = None
""",
        "thread": """
wait = threading.Event()
thread = threading.Thread(target=wait.wait)
thread.start()
""",
        # The nested analysis runs a genuine stock request during the outer qualification.
        "reentrant": """
entered = False
def nested(event, args):
    global entered
    # sys._getframe raises its own audit event, so look at frames only for the trigger event.
    if event != 'ctypes.string_at' or entered:
        return
    frame = sys._getframe()
    while frame and frame.f_code.co_qualname != 'InspectionVerifier.native_entries':
        frame = frame.f_back
    if frame:
        entered = True
        platform._platform_cache.clear()
        platform._uname_cache = None
        nlp.analyze('amas')
sys.addaudithook(nested)
""",
        "replaced-code": """
fake_source = '''def fake_processor():
    import subprocess
    try:
        return subprocess.check_output(['uname', '-p'], stderr=subprocess.DEVNULL, text=True, encoding='utf8').strip()
    except OSError:
        return ''
'''
exec(fake_source, platform.__dict__)
fake = platform.fake_processor
fake.__code__ = fake.__code__.replace(co_qualname='_Processor.from_subprocess', co_filename=platform.__file__)
platform._Processor.from_subprocess = staticmethod(fake)
""",
        "communication": """
try:
    socket.getaddrinfo('example.invalid', 80)
except PermissionError:
    pass
""",
        "native-process": "",
        "signal": """
import signal
os.chdir('/')
def interrupt(signum, frame):
    raise KeyboardInterrupt
signal.signal(signal.SIGUSR1, interrupt)
queued = False
def queue_signal(event, args):
    global queued
    # Queue exactly one signal while qualification observation has delivery deferred.
    if event == 'os.listdir' and args == ('/proc/self/task',) and not queued:
        queued = True
        signal.raise_signal(signal.SIGUSR1)
sys.addaudithook(queue_signal)
""",
    }
    if case in ("argv", "executable", "audit-cwd", "audit-env", "pass-fds", "spoof-str", "spoof-tuple"):
        change = {
            "argv": "frame.f_locals['args'][1] = '--version'",
            "executable": "frame.f_locals['executable'] = '/usr/bin/uname'",
            "audit-cwd": "frame.f_locals['cwd'] = os.getcwd()",
            "audit-env": "frame.f_locals['env'] = dict(os.environ)",
            "pass-fds": "frame.f_back.f_locals['pass_fds'] = []",
            "spoof-str": "frame.f_locals['args'][:] = [str('uname'), str('-p')]",
            "spoof-tuple": "frame.f_back.f_locals['pass_fds'] = tuple()",
        }[case]
        spoof = """
import builtins
class Meta(type):
    def __eq__(cls, other):
        return other is getattr(builtins, cls.__name__)
class str(builtins.str, metaclass=Meta):
    pass
class tuple(builtins.tuple, metaclass=Meta):
    pass
"""
        mutation = f"""
{spoof if case.startswith("spoof") else ""}
def alter_request(frame, event, arg):
    if event == 'call' and frame.f_code.co_qualname == 'Popen._execute_child':
        sys.setprofile(None)
        {change}
sys.setprofile(alter_request)
"""
    else:
        mutation = mutations[case]
    before = resource_fingerprint(stock_resources)
    result = run_isolated(
        [
            "-c",
            f"""
import ctypes, importlib.util, json, os, platform, socket, subprocess, sys, threading
from pathlib import Path
from cltk import NLP
from cltk.core.data_types import CLTKConfig, StanzaBackendConfig
import torch
assert not torch.cuda.is_available()
nlp = NLP(cltk_config=CLTKConfig(language_code='lati1261', backend='stanza',
    suppress_banner=True, stanza=StanzaBackendConfig(model='default')))
{mutation}
doc = nlp.analyze('amas')
words = [word.string for word in doc.words]
if {case!r} == 'thread':
    wait.set(); thread.join()
if {case!r} == 'native-process':
    ctypes.CDLL(None).fork()
print(json.dumps({{'words':words, 'cwd':os.getcwd()}}))
""",
        ],
        resources=stock_resources,
    )
    assert before == resource_fingerprint(stock_resources)
    proof = IsolationProof.read_json(canonical(result.proof))
    qualified = [refusal for refusal in proof.process_refusals if refusal.classification == "cltk-platform-information"]
    positive = ("clean", "import-control", "repeated", "reentrant", "communication", "native-process")
    assert len(qualified) == (1 if case in positive else 0)
    if case == "clean":
        assert result.error is None, (result.error, result.stderr)
        assert json.loads(result.stdout)["words"] == ["amas"]
        qualification = proof.inspection_qualification
        assert qualification is not None and qualification.effective_cwd == json.loads(result.stdout)["cwd"]
        assert qualified[0].qualification_sha256 == digest(qualification)
        raw = proof.model_dump(mode="json")
        with pytest.raises(ValueError):
            IsolationProof.read_json(canonical({**raw, "process_refusals": [raw["process_refusals"][0]] * 2}))

        def rebound(field: str | None, value: object) -> bytes:
            # Keep proof-level identity and refusal binding coherent so only the qualification validator can reject.
            changed = dict(raw["inspection_qualification"])
            if field is not None:
                changed[field] = value
            proof_fields = {key: changed[key] for key in ("python", "interpreter_sha256")}
            refusal = {**raw["process_refusals"][0], "qualification_sha256": digest(changed)}
            return canonical(
                {**raw, **proof_fields, "inspection_qualification": changed, "process_refusals": [refusal]}
            )

        assert IsolationProof.read_json(rebound(None, None)) == proof
        for field, value in (
            ("python", "3.14.8 (main, Sep  1 2026, 14:18:09) [Clang 22.1.3 ]"),
            ("interpreter_sha256", "f" * 64),
            ("audit_request", "{}"),
            ("popen_request", "{}"),
            ("source_sha256", raw["inspection_qualification"]["source_sha256"][::-1]),
            ("effective_cwd", "relative-home"),
        ):
            with pytest.raises(ValueError, match="unsupported platform-inspection qualification"):
                IsolationProof.read_json(rebound(field, value))
    elif case == "import-control":
        assert result.error is None, (result.error, result.stderr)
    else:
        assert result.error is not None
    if case == "reentrant":
        # The guard leaves the nested request unclassified; only the outer one qualifies.
        assert [refusal.classification for refusal in proof.process_refusals] == [
            "unclassified",
            "cltk-platform-information",
        ]
    if case in ("repeated", "reentrant"):
        assert len(proof.process_refusals) == 2
        assert sum(refusal.classification == "unclassified" for refusal in proof.process_refusals) == 1
    else:
        assert len(proof.process_refusals) == 1
    if case == "communication":
        assert len(proof.communication_attempts) == 1
    else:
        assert not proof.communication_attempts
    if case == "native-process":
        assert proof.termination == "worker exit -31"
    elif case == "signal":
        # The handler's exception ends the invocation only after the refusal was retained.
        assert proof.termination == "worker exit 125" and not result.stdout
    else:
        assert proof.termination is None
        assert json.loads(result.stdout)["words"] == ["amas"]


def test_isolation_refuses_unsupported_architecture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    with pytest.raises(OSError, match="unsupported architecture"):
        run_isolated(["-c", "pass"])


def test_versioned_isolation_dispatch_preserves_two_schema_meanings(capable: None) -> None:
    result = run_isolated(["-c", "pass"])
    current = canonical(result.proof)
    assert isinstance(read_isolation_proof(current), IsolationProof)
    raw = result.proof.model_dump(mode="json")
    del raw["process_refusals"], raw["inspection_qualification"]
    raw["mechanism"] = "linux-netns-seccomp/2"
    historical = canonical(raw)
    assert isinstance(read_isolation_proof(historical), IsolationProofV2)
    with pytest.raises(ValueError):
        IsolationProof.read_json(historical)
    with pytest.raises(ValueError):
        IsolationProofV2.read_json(current)
