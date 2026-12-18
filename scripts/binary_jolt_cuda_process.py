"""Collect kernel process events without stopping at syscall entry or exit."""

import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys


PTRACE_CONT = 7
PTRACE_GETEVENTMSG = 0x4201
PTRACE_SEIZE = 0x4206
PTRACE_LISTEN = 0x4208
PTRACE_EVENT_FORK = 1
PTRACE_EVENT_VFORK = 2
PTRACE_EVENT_CLONE = 3
PTRACE_EVENT_EXEC = 4
PTRACE_EVENT_STOP = 128
PTRACE_O_TRACEFORK = 1 << PTRACE_EVENT_FORK
PTRACE_O_TRACEVFORK = 1 << PTRACE_EVENT_VFORK
PTRACE_O_TRACECLONE = 1 << PTRACE_EVENT_CLONE
PTRACE_O_TRACEEXEC = 1 << PTRACE_EVENT_EXEC
PTRACE_O_EXITKILL = 1 << 20
WAIT_ALL = 0x40000000
FORK_EVENTS = (PTRACE_EVENT_FORK, PTRACE_EVENT_VFORK, PTRACE_EVENT_CLONE)


def inherited_tracing_filter(machine):
    # Classic seccomp BPF can inspect clone flags passed by value. Make libc
    # use that form when it probes clone3, whose flags are behind a pointer.
    load_word, jump_equal, jump_set, result = 0x20, 0x15, 0x45, 0x06
    kill, allow, return_errno = 0x80000000, 0x7fff0000, 0x00050000
    clone3, clone_untraced = 435, 0x00800000
    if machine == "x86_64":
        audit_arch, clone = 0xc000003e, 56
        nr_guard = ((jump_set, 0, 1, 0x40000000), (result, 0, 0, kill))
    elif machine == "aarch64":
        audit_arch, clone = 0xc00000b7, 220
        nr_guard = ()
    else:
        raise ValueError("sanitizer process census requires x86_64 or aarch64 Linux")
    return (
        (load_word, 0, 0, 4),  # seccomp_data.arch
        (jump_equal, 1, 0, audit_arch),
        (result, 0, 0, kill),
        (load_word, 0, 0, 0),  # seccomp_data.nr
        *nr_guard,
        (jump_equal, 0, 1, clone3),
        (result, 0, 0, return_errno | errno.ENOSYS),
        (jump_equal, 0, 3, clone),
        (load_word, 0, 0, 16),  # low half of seccomp_data.args[0]
        (jump_set, 0, 1, clone_untraced),
        (result, 0, 0, kill),
        (result, 0, 0, allow),
    )


def require_inherited_tracing():
    instructions = inherited_tracing_filter(os.uname().machine)

    class Filter(ctypes.Structure):
        _fields_ = (("code", ctypes.c_ushort), ("yes", ctypes.c_ubyte),
                    ("no", ctypes.c_ubyte), ("value", ctypes.c_uint))

    class Program(ctypes.Structure):
        _fields_ = (("length", ctypes.c_ushort), ("filters", ctypes.POINTER(Filter)))

    filters = (Filter * len(instructions))(*(Filter(*row) for row in instructions))
    program = Program(len(filters), filters)
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    prctl.argtypes = (ctypes.c_int,) + (ctypes.c_ulong,) * 4
    prctl.restype = ctypes.c_int
    pr_set_no_new_privs, pr_set_seccomp, seccomp_mode_filter = 38, 22, 2
    if (prctl(pr_set_no_new_privs, 1, 0, 0, 0) == -1 or
            prctl(pr_set_seccomp, seccomp_mode_filter, ctypes.addressof(program), 0, 0) == -1):
        error = ctypes.get_errno()
        raise OSError(error, f"cannot enforce inherited ptrace: {os.strerror(error)}")


def trace_command(command, path, lock_fd):
    if sys.platform != "linux":
        raise ValueError("sanitizer process census requires Linux ptrace events")
    ptrace = ctypes.CDLL(None, use_errno=True).ptrace
    ptrace.argtypes = (ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    ptrace.restype = ctypes.c_long

    def request(operation, pid, data=0):
        if ptrace(operation, pid, None, data) == -1:
            error = ctypes.get_errno()
            raise OSError(error, f"ptrace({operation}, {pid}): {os.strerror(error)}")

    def event_msg(pid):
        data = ctypes.c_ulong()
        request(PTRACE_GETEVENTMSG, pid, ctypes.byref(data))
        return data.value

    with Path(path).open("x", encoding="utf-8", buffering=1) as trace:
        def emit(event, **values):
            trace.write(json.dumps(dict(event=event, **values)) + "\n")

        reader, writer = os.pipe()
        try:
            launcher = os.fork()
        except BaseException:
            os.close(reader)
            os.close(writer)
            raise
        if launcher == 0:
            try:
                os.close(writer)
                go = os.read(reader, 1)
                os.close(reader)
                if go != b"1":
                    os._exit(126)
                os.set_inheritable(lock_fd, True)
                require_inherited_tracing()
                os.execvp(command[0], command)
            except BaseException as error:
                os.write(2, f"cannot launch sanitizer: {error}\n".encode())
                os._exit(127)

        os.close(reader)
        try:
            # Start the executable only after installing inheritance and EXITKILL.
            request(PTRACE_SEIZE, launcher, PTRACE_O_TRACEFORK | PTRACE_O_TRACEVFORK |
                    PTRACE_O_TRACECLONE | PTRACE_O_TRACEEXEC | PTRACE_O_EXITKILL)
            emit("start", tid=launcher)
            os.write(writer, b"1")
        finally:
            os.close(writer)

        live, seen = {launcher}, {launcher}
        early_stops, initial_stops = set(), set()
        status = None
        while live:
            tid, stop = os.waitpid(-1, WAIT_ALL)
            if os.WIFEXITED(stop) or os.WIFSIGNALED(stop):
                if tid not in live or tid in initial_stops:
                    raise ValueError(f"unexpected final wait for task {tid}")
                code = os.waitstatus_to_exitcode(stop)
                emit("exit", tid=tid, status=code)
                live.remove(tid)
                if tid == launcher:
                    status = code
                continue
            if not os.WIFSTOPPED(stop):
                raise ValueError(f"unexpected wait status {stop} for task {tid}")
            event, sig = stop >> 16, os.WSTOPSIG(stop)
            if tid not in live:
                if event != PTRACE_EVENT_STOP or sig != signal.SIGTRAP or tid in seen or tid in early_stops:
                    raise ValueError(f"unannounced ptrace stop for task {tid}")
                # A child's initial stop can arrive before its parent's fork event.
                early_stops.add(tid)
                continue
            if tid in initial_stops:
                if event != PTRACE_EVENT_STOP or sig != signal.SIGTRAP:
                    raise ValueError(f"unexpected initial ptrace stop for task {tid}")
                initial_stops.remove(tid)
            elif event in FORK_EVENTS:
                child = event_msg(tid)
                if child in seen:
                    raise ValueError(f"reused task ID {child} in sanitizer run")
                status_lines = Path(f"/proc/{child}/status").read_text().splitlines()
                tgid = next(int(line.split()[1]) for line in status_lines if line.startswith("Tgid:"))
                emit("fork", tid=tid, child=child, tgid=tgid)
                live.add(child)
                seen.add(child)
                if child in early_stops:
                    early_stops.remove(child)
                    request(PTRACE_CONT, child)
                else:
                    initial_stops.add(child)
            elif event == PTRACE_EVENT_EXEC:
                if event_msg(tid) != tid:
                    raise ValueError(f"non-leader exec is unsupported for task {tid}")
                proc = Path(f"/proc/{tid}")
                argv = (proc / "cmdline").read_bytes()
                if not argv.endswith(b"\0"):
                    raise ValueError(f"missing command line for task {tid}")
                # Nextest can remove its extracted archive before receipt validation.
                with (proc / "exe").open("rb") as binary:
                    digest = hashlib.file_digest(binary, "sha256").hexdigest()
                emit("exec", tid=tid, executable=os.readlink(proc / "exe"), executable_sha256=digest,
                     command=[os.fsdecode(arg) for arg in argv[:-1].split(b"\0")])
            elif event == PTRACE_EVENT_STOP:
                if sig != signal.SIGTRAP:
                    request(PTRACE_LISTEN, tid)
                    continue
            elif event:
                raise ValueError(f"unknown ptrace event {event} for task {tid}")
            # A plain signal-delivery stop includes genuine SIGTRAP from the target.
            request(PTRACE_CONT, tid, 0 if event else sig)

        if early_stops or initial_stops or status is None:
            raise ValueError("incomplete kernel process census")
        emit("complete", status=status)
        return status


def read_events(path, expected, arguments, expected_sha256):
    """Replay task lifetimes and return the requested process and its descendants."""
    text = Path(path).read_text(encoding="utf-8")
    if not text.endswith("\n"):
        raise ValueError("missing or truncated kernel process census")
    events = [json.loads(line) for line in text.splitlines()]
    if len(events) < 3 or events[0]["event"] != "start" or events[-1]["event"] != "complete":
        raise ValueError("missing kernel process census boundaries")
    launcher = events[0]["tid"]
    tasks, live = {launcher: launcher}, {launcher}
    processes = {launcher: dict(pid=launcher, parent_pid=None, exit=None, images=[])}
    for record in events[1:-1]:
        event, tid = record["event"], record["tid"]
        if tid not in live:
            raise ValueError(f"process event outside task lifetime: {tid}")
        pid = tasks[tid]
        process = processes[pid]
        if event == "fork":
            child, tgid = record["child"], record["tgid"]
            if child in tasks or (tgid != child and tgid != pid):
                raise ValueError(f"invalid child task {child} in kernel census")
            tasks[child] = tgid
            live.add(child)
            if child == tgid:
                processes[child] = dict(pid=child, parent_pid=pid, exit=None, images=[],
                                        inherited=process["images"][-1] if process["images"]
                                        else process.get("inherited"))
        elif event == "exec" and pid == tid:
            checksum = record["executable_sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", checksum):
                raise ValueError(f"missing executable checksum for task {tid}")
            process["images"].append((record["executable"], record["command"], checksum))
        elif event == "exit":
            code = record["status"]
            if type(code) is not int or not -64 <= code <= 255:
                raise ValueError(f"invalid kernel exit status for task {tid}")
            live.remove(tid)
            if pid == tid:
                process["exit"] = code
        else:
            raise ValueError(f"unknown or invalid kernel process event: {event}")

    status = processes[launcher]["exit"]
    if live or status is None or status != events[-1]["status"]:
        raise ValueError("incomplete kernel process census")
    selected = {}
    roots = 0
    for pid, process in processes.items():
        images = process.pop("images")
        inherited = process.pop("inherited", None)
        parent = process["parent_pid"]
        if parent not in selected:
            if not any(executable == str(expected) and command == arguments for executable, command, _ in images):
                continue
            roots += 1
            if images != [(str(expected), arguments, expected_sha256)]:
                raise ValueError(f"executable identity changed for target root PID {pid}")
        if len(images) > 1 or (not images and inherited is None):
            raise ValueError(f"ambiguous executable identity for target PID {pid}")
        executable, command, checksum = images[0] if images else inherited
        code = process["exit"]
        selected[pid] = dict(process, executable=executable, command=command,
                             executable_sha256=checksum, exit_source="ptrace-wait",
                             completion="signaled" if code < 0 else "exited")
    if roots != 1:
        raise ValueError("kernel census does not identify exactly one target root")
    return status, [selected[pid] for pid in sorted(selected)]


if __name__ == "__main__":
    status = trace_command(sys.argv[3:], sys.argv[1], int(sys.argv[2]))
    if status < 0:
        signum = -status
        if signum != signal.SIGKILL:
            signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
    sys.exit(status)
