"""Bootstrap the isolated process before evaluating any candidate source."""

import ctypes
import errno
import json
import os
import resource
import sys


def _apply_limits() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (1, 2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))


def _apply_seccomp() -> None:
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = (ctypes.c_uint32,)
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    seccomp.seccomp_rule_add.argtypes = (
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
    )
    seccomp.seccomp_load.argtypes = (ctypes.c_void_p,)
    seccomp.seccomp_release.argtypes = (ctypes.c_void_p,)
    seccomp.seccomp_release.restype = None

    allow = 0x7FFF0000
    deny_with_eperm = 0x00050000 | errno.EPERM
    context = seccomp.seccomp_init(allow)
    if not context:
        raise RuntimeError("Could not initialize seccomp")
    try:
        # Namespace isolation covers files and processes. This filter also blocks
        # acquiring sockets or starting child processes inside the namespace.
        for name in (
            b"socket", b"socketpair", b"connect", b"bind", b"listen", b"accept", b"accept4",
            b"fork", b"vfork", b"clone", b"clone3", b"execve", b"execveat",
            b"unshare", b"setns", b"ptrace", b"io_uring_setup",
        ):
            syscall = seccomp.seccomp_syscall_resolve_name(name)
            if syscall < 0 or seccomp.seccomp_rule_add(context, deny_with_eperm, syscall, 0) != 0:
                raise RuntimeError(f"Could not block syscall {name.decode()}")
        if seccomp.seccomp_load(context) != 0:
            raise RuntimeError("Could not install the seccomp filter")
    finally:
        seccomp.seccomp_release(context)


def _error_message(exc: Exception) -> str:
    message = str(exc).replace("\n", " ")[:240]
    return f"{type(exc).__name__}: {message}"


def _evaluate(request: dict) -> list[dict]:
    inputs = request["inputs"]
    try:
        code = compile(request["source"], "<candidate>", "exec")
    except (SyntaxError, ValueError) as exc:
        return [{"error": _error_message(exc)} for _ in inputs]

    results = []
    for arguments in inputs:
        namespace = {"__name__": "candidate"}
        try:
            exec(code, namespace)
        except Exception as exc:
            results.append({"error": f"While loading source: {_error_message(exc)}"})
            continue
        try:
            function = namespace.get(request["function"])
            if not callable(function):
                raise TypeError(f"Define a callable named {request['function']}")
            value = function(*arguments)
            encoded = json.dumps(value, allow_nan=False)
            if len(encoded) > 4096:
                raise ValueError("Result exceeded 4096 bytes")
            results.append({"value": json.loads(encoded)})
        except Exception as exc:
            results.append({"error": _error_message(exc)})
    return results


def main() -> None:
    _apply_limits()
    _apply_seccomp()
    request = json.load(sys.stdin)
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as protocol:
        protocol.write("ready\n")
        protocol.flush()
        with open("/dev/null", "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
            os.dup2(sink.fileno(), sys.stderr.fileno())
        json.dump(_evaluate(request), protocol, allow_nan=False)


if __name__ == "__main__":
    main()
