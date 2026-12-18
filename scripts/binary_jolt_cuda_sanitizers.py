"""Fail-closed per-process evidence for the native sanitizer gate.

Kernel process events supply the census and OS exit status. Compute Sanitizer
session headers link those processes to raw diagnostics.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import uuid


try:
    from scripts.binary_jolt_cuda_process import read_events
except ModuleNotFoundError:
    from binary_jolt_cuda_process import read_events


TOOLS = ("memcheck", "racecheck", "initcheck", "synccheck")
MANIFEST_SCHEMA = 3
COMPILER_DRIVERS = ("cc", "clang")
COMPILER_TOOLS = {"cc1", "cc1plus", "as", "collect2", "ld", "ld.bfd", "ld.gold", "ld.lld", "lld"}
# Documented Clang -o* flags; every other -o<path> token is a joined output operand.
CLANG_O_FLAGS = frozenset({
    "-objcmt-atomic-property", "-objcmt-migrate-all", "-objcmt-migrate-annotation",
    "-objcmt-migrate-designated-init", "-objcmt-migrate-instancetype", "-objcmt-migrate-literals",
    "-objcmt-migrate-ns-macros", "-objcmt-migrate-property", "-objcmt-migrate-property-dot-syntax",
    "-objcmt-migrate-protocol-conformance", "-objcmt-migrate-readonly-property",
    "-objcmt-migrate-readwrite-property", "-objcmt-migrate-subscripting",
    "-objcmt-ns-nonatomic-iosonly", "-objcmt-returns-innerpointer-property",
})
CLANG_O_PREFIXES = ("-object-file-name=", "-objcmt-allowlist-dir-path=", "-objcmt-whitelist-dir-path=")


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def executable_path(command, cwd, search_path=False):
    path = Path(command)
    if not path.is_absolute():
        path = Path(shutil.which(command) or "") if search_path and "/" not in command else Path(cwd) / path
    if not path.is_file():
        raise ValueError(f"cannot identify executed binary: {command}")
    return path.resolve()


def transpile_paths(args, parent):
    # The replay can run after TranspiledProgram::compile_inner's temporary directory is gone.
    directory_name = re.compile(rf"jolt-transpile-{parent}-(?:0|[1-9][0-9]*)")
    directory = None
    has_mode = has_output = operands_only = False
    remaining = iter(args)
    for arg in remaining:
        if not operands_only:
            if arg == "--":
                operands_only = True
                continue
            if arg in ("-c", "-shared"):
                has_mode = True
                continue
            if arg in CLANG_O_FLAGS or arg.startswith(CLANG_O_PREFIXES):
                continue
            if arg.startswith("-o"):
                has_output = True
                arg = next(remaining, "") if arg == "-o" else arg[2:]
            elif arg.startswith("-") and arg != "-":
                continue

        path = Path(arg)
        if not path.is_relative_to("/tmp") or ".." in path.parts:
            return False
        if directory is None:
            directory = next((ancestor for ancestor in reversed(path.parents)
                              if ancestor.is_relative_to("/tmp") and directory_name.fullmatch(ancestor.name)), None)
        if directory is None or path == directory or not path.is_relative_to(directory):
            return False
    return has_mode and has_output


def compiler_identities(environment):
    """Record the compiler identities from the test's launch environment."""
    compilers = {}
    for driver in COMPILER_DRIVERS:
        if located := shutil.which(driver, path=environment["PATH"]):
            path = Path(located).resolve(strict=True)
            compilers[driver] = {"driver": [str(path), file_digest(path)]}
    return compilers


def host_compiler_pids(processes, compilers):
    """Recognize successful guest compilation subtrees by their executables and paths."""
    pids = {process["pid"] for process in processes}
    children = {}
    for process in processes:
        children.setdefault(process["parent_pid"], []).append(process)

    host = set()
    for root in processes:
        if root["parent_pid"] not in pids or not root["command"] or root["exit"] != 0:
            continue
        program, *args = root["command"]
        driver = Path(program).name
        identity = [root["executable"], root["executable_sha256"]]
        if (driver not in COMPILER_DRIVERS or identity != compilers.get(driver, {}).get("driver")
                or not transpile_paths(args, root["parent_pid"])):
            continue

        host.add(root["pid"])
        pending = list(children.get(root["pid"], ()))
        while pending:
            process = pending.pop()
            pid = process["pid"]
            pending.extend(children.get(pid, ()))
            if process["exit"] != 0:
                continue
            executable = process["executable"]
            # Ubuntu binutils uses GNU target-prefixed executable names behind as and ld.
            name = Path(executable).name
            tool = next((name.removeprefix(p) for p in ("x86_64-linux-gnu-", "aarch64-linux-gnu-")
                         if name.startswith(p)), name)
            if tool in COMPILER_TOOLS or [executable, process["executable_sha256"]] == identity:
                host.add(pid)
    return host


def process_census(path, record):
    status, processes = read_events(path, record["executable"], record["command"], record["executable_sha256"])
    host = host_compiler_pids(processes, record["host_compilers"])
    for process in processes:
        process["role"] = "host-compiler" if process["pid"] in host else "cuda-target"
    return status, processes


def cuda_target_pids(processes):
    return {process["pid"] for process in processes if process["role"] == "cuda-target"}


def sanitizer_sessions(text, path):
    """Parse PID blocks and retain the complete session's shared summary.

    Returns each session's PIDs, its raw text and the first line of each
    diagnostic record. Once the last process's metadata is complete, any
    unindented line other than a summary opens a record, such as `Error: ...`
    or `Uninitialized __global__ memory read of size 8 bytes`. Indented lines
    (`at`, `by thread`, `Host Frame:`) continue the open record until the next
    blank line. A process or summary label is never indented and always has a
    value. Like a summary, a record ends the session's process headers.
    Validation rejects every session with a record.
    """
    banners = list(re.finditer(r"(?m)^=+[ \t]*COMPUTE-SANITIZER[ \t]*\r?$", text))
    if not banners or text[:banners[0].start()].strip():
        raise ValueError(f"missing or unrecognized sanitizer header: {path}")
    metadata = {"Created", "System OS", "OS build", "System CPU", "CPU architecture",
                "Computer Name", "Target application", "CUDA version", "Display Driver version"}
    summaries = ("LEAK SUMMARY", "ERROR SUMMARY", "RACECHECK SUMMARY")
    reserved = {"Process ID", "PID", *metadata, *summaries}
    sessions = []
    for index, banner in enumerate(banners):
        start = 0 if index == 0 else banner.start()
        end = banners[index + 1].start() if index + 1 < len(banners) else len(text)
        section = text[start:end]
        pids, fields, records, finished, open_record = [], [], [], False, False
        for line in section.splitlines()[1:]:
            content = re.fullmatch(r"=+([ \t]*)(.*)", line)
            if content is None:
                raise ValueError(f"unrecognized sanitizer output: {path}")
            indent, content = content[1], content[2].strip()
            if not content:
                open_record = False
                continue
            item = re.fullmatch(r"([^:]+):[ \t]*(.*)", content)
            label = item[1] if item else None
            if label in reserved and not item[2]:
                raise ValueError(f"empty sanitizer label {label!r}: {path}")
            if len(indent) > 1:
                if label in reserved:
                    raise ValueError(f"indented sanitizer process label {label!r}: {path}")
                if not open_record:
                    raise ValueError(f"sanitizer detail outside a diagnostic record: {path}")
                continue
            if label in ("Process ID", "PID"):
                if finished or not re.fullmatch(r"[1-9]\d*", item[2]):
                    raise ValueError(f"invalid sanitizer process header: {path}")
                pids.append(int(item[2]))
                fields.append(set())
            elif label in metadata:
                if not fields or finished or label in fields[-1]:
                    raise ValueError(f"invalid sanitizer process metadata: {path}")
                fields[-1].add(label)
            elif label in summaries:
                finished, open_record = True, False
            elif fields and fields[-1] in ({"Target application"}, metadata):
                records.append(content)
                finished = open_record = True
            elif item is None or label in ("Error", "Warning", "Fatal"):
                raise ValueError(f"sanitizer record before complete process metadata: {path}")
            else:
                raise ValueError(f"unrecognized sanitizer label {label!r}: {path}")
        if not pids:
            raise ValueError(f"sanitizer session must name a target process: {path}")
        for labels in fields:
            if labels - {"Target application"} and labels != metadata:
                raise ValueError(f"incomplete sanitizer process metadata: {path}")
        sessions.append((pids, section, records))
    return sessions


def process_outputs(directory):
    """Keep raw session bytes and the summary shared across named PIDs."""
    outputs = {}
    for path in sorted(Path(directory).glob("raw-*.log")):
        text = path.read_bytes().decode("utf-8", errors="strict")
        for pids, section, _records in sanitizer_sessions(text, path):
            if len(set(pids)) != len(pids) or outputs.keys() & set(pids):
                raise ValueError(f"duplicate sanitizer session for PID in {pids}")
            output = Path(directory) / f"process-{pids[0]}.log"
            encoded = section.encode()
            if output.exists() and output.read_bytes() != encoded:
                raise ValueError(f"changed retained process output: {output}")
            output.write_bytes(encoded)
            for pid in pids:
                outputs[pid] = dict(raw_output=str(output), source_output=str(path),
                                    raw_sha256=file_digest(output))
    return outputs


def validate_summary(path, tool):
    text = Path(path).read_text()
    if not text.endswith("\n"):
        raise ValueError(f"truncated sanitizer output: {path}")
    sessions = sanitizer_sessions(text, path)
    if len(sessions) != 1:
        raise ValueError(f"expected one retained sanitizer session: {path}")
    if records := sessions[0][2]:
        raise ValueError(f"sanitizer reported {len(records)} diagnostic record(s), "
                         f"first {records[0]!r}: {path}")
    lines = [line for line in text.splitlines() if line.strip("= \t")]
    if not lines:
        raise ValueError(f"missing sanitizer header: {path}")
    summary = ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
               if tool == "racecheck" else "ERROR SUMMARY: 0 errors")
    summaries = [line.lstrip("= ") for line in lines
                 if re.match(r"=+\s*(?:ERROR|LEAK|RACECHECK) SUMMARY:", line)]
    allowed = [[summary]]
    if tool == "memcheck":
        allowed.append(["LEAK SUMMARY: 0 bytes leaked in 0 allocations", summary])
    if summaries not in allowed or lines[-1].lstrip("= ") != summary:
        raise ValueError(f"missing, nonzero, or truncated sanitizer summary: {path}")
    if re.search(r"(?im)^=+\s*(?:Error:|Warning:|Fatal:)", text):
        raise ValueError(f"sanitizer reported a diagnostic: {path}")
    return "complete"


def write_manifest(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)


def sanitized_test(arguments, exclusive_pattern):
    import fcntl
    tool = os.environ["NATIVE_SANITIZER"]
    if tool not in TOOLS:
        raise ValueError("invalid sanitizer tool")
    identity = [os.environ["NEXTEST_BINARY_ID"], os.environ["NEXTEST_TEST_NAME"]]
    base = Path(os.environ["NATIVE_SANITIZER_LOG"]).resolve()
    attempt = uuid.uuid4().hex
    slug = re.sub(r"[^A-Za-z0-9_.-]", "_", identity[1])[:100]
    directory = base.with_suffix(".d") / f"{tool}-{slug}-{os.getpid()}-{attempt}"
    directory.mkdir(parents=True)
    manifest = directory / "manifest.json"
    trace = directory / "process-events.jsonl"
    executable = executable_path(arguments[0], os.getcwd(), search_path=True)
    environment = dict(os.environ, PATH=os.pathsep.join(os.get_exec_path()))
    record = dict(schema=MANIFEST_SCHEMA, tool=tool, identity=identity, attempt=attempt,
                  wrapper_pid=os.getpid(), attempt_index=os.environ.get("NEXTEST_ATTEMPT", "1"),
                  command=arguments, cwd=os.getcwd(), executable=str(executable),
                  executable_sha256=file_digest(executable), host_compilers=compiler_identities(environment),
                  exit=None, completion="running", processes=[],
                  raw_output_pattern=str(directory / "raw-%p.log"), census=str(trace))
    write_manifest(manifest, record)
    with base.open("ab", buffering=0) as log:
        log.write((str(manifest.resolve()) + "\n").encode())
    extra = ["--leak-check", "full"] if tool == "memcheck" else []
    command = ["compute-sanitizer", "--tool", tool,
               "--target-processes", "all", "--error-exitcode", "86", "--print-session-details",
               "--log-file", str(directory).replace("%", "%%") + "/raw-%p.log", *extra, *arguments]
    record["sanitizer_command"] = command
    status = 1
    def interrupted(signum, _frame):
        record.update(exit=-signum, completion="interrupted")
        write_manifest(manifest, record)
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        with open(os.environ["NATIVE_SANITIZER_LOCK"], "a") as lock:
            exclusive = any("/" not in arg and re.search(exclusive_pattern, arg) for arg in arguments)
            fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            collector = Path(__file__).with_name("binary_jolt_cuda_process.py")
            descriptor = lock.fileno()
            process = subprocess.Popen([sys.executable, str(collector), str(trace), str(descriptor), *command],
                                       env=environment, pass_fds=(descriptor,))
            status = process.wait()
        record.update(exit=status, completion="exited")
        replay_status, record["processes"] = process_census(trace, record)
        if replay_status != status:
            raise ValueError("sanitizer exit differs from kernel census")
        record["census_sha256"] = file_digest(trace)
        outputs = process_outputs(directory)
        for process in record["processes"]:
            process.update(outputs.get(process["pid"], dict(raw_output=None)))
            process["sanitizer_completion"] = "incomplete" if process["role"] == "cuda-target" else None
        errors = []
        if outputs.keys() != cuda_target_pids(record["processes"]):
            errors.append("sanitizer process outputs differ from kernel census")
        for process in record["processes"]:
            if process["raw_output"] is not None:
                try:
                    process["sanitizer_completion"] = validate_summary(process["raw_output"], tool)
                except ValueError as error:
                    errors.append(str(error))
            if process["completion"] != "exited" or process["exit"] != 0:
                errors.append(f"process PID {process['pid']} did not exit successfully")
        if errors:
            raise ValueError("; ".join(errors))
    except BaseException as error:
        record.update(completion="incomplete", error=str(error))
        if isinstance(error, SystemExit):
            status = error.code
        elif status == 0:
            status = 1
        print(f"sanitizer evidence failed: {error}", file=sys.stderr)
    finally:
        record["raw_outputs"] = [str(path) for path in sorted(directory.glob("raw-*.log"))]
        if not record["processes"]:
            try:
                _, record["processes"] = process_census(trace, record)
            except (ValueError, OSError, SyntaxError):
                pass
        write_manifest(manifest, record)
    return status


def wrapped(inventory, log):
    expected = {tuple(identity) for identity in inventory["identities"]}
    observed = []
    try:
        paths = Path(log).read_text().splitlines()
    except FileNotFoundError as error:
        raise ValueError("wrapper did not execute expected tests: missing invocation log") from error
    for path in paths:
        record = json.loads(Path(path).read_text())
        if record.get("schema") != MANIFEST_SCHEMA or not isinstance(record.get("host_compilers"), dict):
            raise ValueError("invalid sanitizer manifest schema")
        identity = tuple(record["identity"])
        if record["tool"] not in TOOLS or record["tool"] != os.environ.get("NATIVE_SANITIZER", record["tool"]):
            raise ValueError("invalid sanitizer tool in manifest")
        observed.append(identity)
        if record["completion"] != "exited" or record["exit"] != 0 or not record["processes"]:
            raise ValueError(f"incomplete sanitizer invocation: {identity}")
        directory = Path(path).resolve().parent
        trace = directory / "process-events.jsonl"
        if record["census"] != str(trace) or record["census_sha256"] != file_digest(trace):
            raise ValueError("changed kernel process census")
        status, census = process_census(trace, record)
        outputs = process_outputs(directory)
        by_pid = {process["pid"]: process for process in census}
        manifest_pids = [process["pid"] for process in record["processes"]]
        if (status != record["exit"] or outputs.keys() != cuda_target_pids(census)
                or sorted(manifest_pids) != sorted(by_pid)):
            raise ValueError("manifest process census differs from retained kernel events")
        for process in record["processes"]:
            if any(process[key] != by_pid[process["pid"]][key]
                   for key in ("command", "exit", "completion", "executable", "executable_sha256", "parent_pid",
                               "exit_source", "role")):
                raise ValueError("manifest process identity or exit differs from kernel census")
            if process["completion"] != "exited" or process["exit"] != 0:
                raise ValueError(f"process did not exit successfully: {identity} PID {process['pid']}")
            if process["role"] == "host-compiler":
                if process["raw_output"] is not None:
                    raise ValueError(f"unexpected sanitizer output for host compiler: {identity}")
                continue
            if (any(process[key] != outputs[process["pid"]][key]
                    for key in ("raw_output", "source_output", "raw_sha256"))
                    or process["raw_sha256"] != file_digest(process["raw_output"])):
                raise ValueError(f"incomplete or changed process output: {identity}")
            validate_summary(process["raw_output"], record["tool"])
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError(f"wrapper did not execute exact discovery: missing={expected - set(observed)}, "
                         f"unexpected={set(observed) - expected}")
    return {"wrapped": len(observed)}
