"""Run generated functions with only the inputs for one test suite."""

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


TIMEOUT_SECONDS = 3
OUTPUT_LIMIT = 48 * 1024
READY = b"ready\n"


class SandboxError(RuntimeError):
    """The sandbox could not run a candidate."""


@dataclass(frozen=True)
class Execution:
    value: object = None
    error: str | None = None


def _command() -> list[str]:
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise SandboxError("Bubblewrap (bwrap) is required to execute candidates")
    python = Path("/usr/bin/python3")
    if not python.is_file():
        raise SandboxError("The worker requires the system Python at /usr/bin/python3")
    worker = Path(__file__).resolve().with_name("worker.py")
    return [
        bwrap,
        "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
        "--hostname", "benchmark-worker", "--die-with-parent", "--new-session",
        "--cap-drop", "ALL", "--clearenv",
        "--ro-bind", "/usr/lib", "/usr/lib",
        "--ro-bind", "/usr/lib64", "/usr/lib64",
        "--ro-bind", str(python.resolve()), "/usr/bin/python3",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--dev-bind", "/dev/null", "/dev/null",
        "--ro-bind", str(worker), "/work/worker.py",
        "--chdir", "/work", "--remount-ro", "/",
        "/usr/bin/python3", "-I", "-S", "-B", "/work/worker.py",
    ]


def run_candidate(source: str, function: str, inputs: Sequence[tuple]) -> tuple[Execution, ...]:
    """Execute a batch without staging repository files or expected outputs."""
    if not inputs:
        return ()
    request = json.dumps({"source": source, "function": function, "inputs": inputs})
    timed_out = False
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.run(
                _command(), input=request.encode(), stdout=stdout, stderr=stderr,
                timeout=TIMEOUT_SECONDS, check=False,
            )
        except subprocess.TimeoutExpired:
            timed_out = True
        except OSError as exc:
            raise SandboxError(f"Could not launch the isolated worker ({exc})") from exc
        stdout.seek(0)
        if stdout.readline(len(READY)) != READY:
            stderr.seek(0)
            detail = stderr.read(2048).decode(errors="replace").strip()
            raise SandboxError(f"Isolated worker could not start ({detail or 'no startup signal'})")
        if timed_out:
            return _failure(inputs, "Execution exceeded the 3-second wall-time limit")
        if process.returncode != 0:
            return _failure(inputs, "Execution exceeded a resource limit or terminated unexpectedly")
        output = stdout.read(OUTPUT_LIMIT + 1)

    try:
        if len(output) > OUTPUT_LIMIT:
            raise ValueError
        results = json.loads(output)
        if not isinstance(results, list) or len(results) != len(inputs):
            raise ValueError
        if any(not isinstance(item, dict) or set(item) not in ({"value"}, {"error"})
               or ("error" in item and not isinstance(item["error"], str)) for item in results):
            raise ValueError
    except (ValueError, RecursionError):
        return _failure(inputs, "Candidate did not produce a valid worker response")
    return tuple(Execution(**item) for item in results)


def _failure(inputs: Sequence[tuple], error: str) -> tuple[Execution, ...]:
    return tuple(Execution(error=error) for _ in inputs)


def preflight() -> None:
    """Check the worker can evaluate a function with host files and syscalls denied."""
    source = """
def probe(path, x):
    import ctypes
    import os
    import socket

    denied = []
    for operation in (lambda: open(path), socket.socket, os.fork,
                      lambda: os.execv('/usr/bin/python3', ['python3', '-V'])):
        try:
            operation()
        except OSError:
            denied.append(True)
        else:
            denied.append(False)
    seccomp_mode = ctypes.CDLL(None).prctl(21, 0, 0, 0, 0)
    return [x * 2, denied, seccomp_mode, os.environ.get('HOME')]
"""
    with tempfile.NamedTemporaryFile() as host_file:
        result, = run_candidate(source, "probe", [(host_file.name, 7)])
    if result.error or result.value != [14, [True] * 4, 2, None]:
        raise SandboxError(f"Isolated worker failed its preflight ({result.error or result.value})")
