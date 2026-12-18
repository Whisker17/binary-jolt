"""Kernel process events and sanitizer output fixtures."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from scripts import binary_jolt_cuda_sanitizers as EVIDENCE


def captured_sanitizer_log(tool, capture="parent-child"):
    fixture = Path(__file__).with_name("fixtures") / f"cuda-{tool}-{capture}-13.4.json"
    return "".join(json.loads(fixture.read_text()))


def raw_session(pid, tool="memcheck"):
    summary = ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
               if tool == "racecheck" else "ERROR SUMMARY: 0 errors")
    # Header labels/spacing come from NVIDIA's 13.4.92 frontend in
    # cuda-sanitizer-13-4_13.4.92-1_amd64.deb, SHA256
    # 2c7026861edb4cd6bd7aaaed374ce688045582f1463e53477e38f4d16b5738c3.
    return (f"========= COMPUTE-SANITIZER\n========= Process ID:             {pid}\n"
            "========= Target application:     /fixture/target test\n"
            f"========= {summary}\n")


def executable_receipt(command):
    executable = Path(command[0]).resolve()
    return dict(command=command, executable=str(executable),
                executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest())


def fixture_invocation(base, identity, tool="memcheck", pid=101):
    directory = (Path(str(base) + ".d") / f"{pid}-{identity[1].replace(':', '_')}").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    executable = (directory / "target").resolve()
    executable.write_text("fixture executable\n")
    command = [str(executable), identity[1]]
    target = executable_receipt(command)
    trace = (directory / "process-events.jsonl").resolve()
    write_events(trace, [
        dict(event="start", tid=pid),
        dict(event="exec", tid=pid, **target),
        dict(event="exit", tid=pid, status=0),
        dict(event="complete", status=0),
    ])
    raw = directory / "raw-10.log"
    raw.write_text(raw_session(pid, tool))
    process = dict(pid=pid, parent_pid=None, **target,
                   completion="exited", exit=0, exit_source="ptrace-wait", role="cuda-target",
                   raw_output=str(directory / f"process-{pid}.log"), source_output=str(raw),
                   raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps(dict(schema=EVIDENCE.MANIFEST_SCHEMA, tool=tool, identity=identity, **target,
                                       host_compilers={},
                                       cwd=str(directory), exit=0, completion="exited", processes=[process],
                                       census=str(trace), census_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())))
    with Path(base).open("a") as log:
        log.write(str(manifest) + "\n")
    return manifest


def write_events(path, events):
    path.write_text("".join(json.dumps(event) + "\n" for event in events))


class SanitizerEvidence:
    def test_captured_parent_child_sessions_share_the_complete_summary(self):
        for tool, pids, digest in (
            ("memcheck", {4977, 4984}, "58ca90af9b5570ff5d6962e4027d9a6788b828c1c92d60ddd154796e8bb03be7"),
            ("initcheck", {5133, 5140}, "e165de888e62e7ac2c89ddb2d6c3ef0ecc035ebcf96c598246bf1a9f430c8a90"),
        ):
            with self.subTest(tool=tool):
                raw = captured_sanitizer_log(tool).encode()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
                directory = self.root / tool
                directory.mkdir()
                path = directory / "raw-capture.log"
                path.write_bytes(raw)
                outputs = EVIDENCE.process_outputs(directory)
                self.assertEqual(set(outputs), pids)
                self.assertEqual(len({entry["raw_output"] for entry in outputs.values()}), 1)
                for entry in outputs.values():
                    self.assertEqual(Path(entry["raw_output"]).read_bytes(), raw)
                    self.assertEqual(entry["raw_sha256"], digest)
                    self.assertEqual(EVIDENCE.validate_summary(entry["raw_output"], tool), "complete")

    def test_captured_process_metadata_rejects_unknown_duplicate_and_missing_labels(self):
        raw = captured_sanitizer_log("memcheck")
        path = self.root / "raw-capture.log"
        for bad in (
            raw.replace("Computer Name:", "Unknown Host:"),
            raw.replace("Process ID:             4984", "Process ID:             4977"),
            raw.replace("========= Process ID:             4984\n", ""),
            raw.replace("========= Display Driver version: 615.78.08\n", "", 1),
            raw.replace("Process ID:             4977", "Process ID:             0"),
            raw + "========= Process ID:             9999\n",
        ):
            with self.subTest(bad=bad):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    EVIDENCE.process_outputs(self.root)
        for bad in (raw.rstrip(), raw.replace("ERROR SUMMARY: 0 errors", "ERROR SUMMARY: 1 errors"),
                    raw.replace("ERROR SUMMARY: 0 errors", "ERROR SUMMARY: 0 errors\n========= Unknown Label: value"),
                    raw.replace("========= ERROR SUMMARY: 0 errors\n", "")):
            with self.subTest(summary=bad):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    EVIDENCE.validate_summary(path, "memcheck")

    # keep: (b) RTX 5090 initcheck records failed as unknown labels; (e) process lines never parse as record detail
    def test_diagnostic_records_fail_validation_and_misplaced_process_lines_fail_framing(self):
        # The header, first two records and summaries of raw-56036.log (SHA256 1cde0bb4dee530c687cbc25d065f9840427af6cef08dcd48378bcbacb4297572),
        # initcheck of native_xgf128_device_proofs_match_cpu_and_reject_tampering on CUDA 13.4.
        raw = captured_sanitizer_log("initcheck", "uninitialized-read")
        path, record = self.root / "raw-56036.log", "Uninitialized __global__ memory read of size 8 bytes"
        path.write_bytes(raw.encode())
        outputs = EVIDENCE.process_outputs(self.root)
        self.assertEqual({pid: Path(entry["raw_output"]).read_bytes() for pid, entry in outputs.items()}, {56045: raw.encode()})
        self.assertEqual(EVIDENCE.sanitizer_sessions(raw, path)[0][2], [record, record])
        summary = raw[raw.index("========= ERROR SUMMARY"):]
        records = [("initcheck", raw), ("initcheck", raw.replace(summary, "========= ERROR SUMMARY: 0 errors\n"))]
        for tool, line in (("memcheck", "Malloc/Free Error encountered : Invalid pointer to free"),
                           ("racecheck", "Error: Race reported between Write access at kernel(int*)+0x90"),
                           ("synccheck", "Barrier error detected. Divergent thread(s) in warp")):
            head, _, tail = raw_session(10, tool).rpartition("========= ")
            records.append((tool, f"{head}========= {line}\n=========     by thread (0,0,0) in block (0,0,0)\n========= \n========= {tail}"))
        for tool, text in records:
            with self.subTest(tool=tool, text=text[-200:]), self.assertRaisesRegex(ValueError, "diagnostic record"):
                (self.root / "summary.log").write_text(text)
                EVIDENCE.validate_summary(self.root / "summary.log", tool)
        header, end = f"========= {record}\n", "========= Display Driver version: 610.57.04\n"
        detail = "=========     at <unnamed>::family_reads_advance(FamilyReadsArgs)+0x6cd0\n"
        for reason, base, old, new in (
            ("detail outside a diagnostic record", raw, header, ""),
            ("detail outside a diagnostic record", raw, end, end + detail),
            ("record before complete process metadata", raw, "========= Created:", header + "========= Created:"),
            ("record before complete process metadata", raw_session(123), "Target application:     /fixture/target test", "Error: broken"),
            ("invalid sanitizer process header", raw, summary, "========= Process ID:             56046\n" + summary),
            ("invalid sanitizer process metadata", raw, summary, "========= CUDA version:           13.4\n" + summary),
            ("indented sanitizer process label 'Process ID'", raw, detail, detail + "=========     Process ID:             456\n"),
            ("indented sanitizer process label 'CUDA version'", raw, detail, detail + "=========     CUDA version:           13.4\n"),
            ("empty sanitizer label 'Process ID'", raw, detail, detail + "=========     Process ID:\n"),
            ("empty sanitizer label 'CUDA version'", raw, detail, detail + "=========     CUDA version:\n"),
            ("empty sanitizer label 'ERROR SUMMARY'", raw, detail, detail + "=========     ERROR SUMMARY:\n"),
        ):
            with self.subTest(reason=reason, new=new), self.assertRaisesRegex(ValueError, reason):
                path.write_text(base.replace(old, new, 1))
                EVIDENCE.process_outputs(self.root)

    def test_kernel_census_rejects_partial_or_ambiguous_lifetimes(self):
        path = self.root / "process-events.jsonl"
        target = (self.root / "target").resolve()
        target.write_text("target executable")
        command = [str(target), "test"]
        expected = dict(executable_receipt(command), host_compilers={})
        events = [
            dict(event="start", tid=99),
            dict(event="fork", tid=99, child=100, tgid=100),
            dict(event="exec", tid=100, **expected),
            dict(event="fork", tid=100, child=101, tgid=100),
            dict(event="fork", tid=101, child=102, tgid=102),
            dict(event="exit", tid=101, status=0),
            dict(event="exit", tid=102, status=-signal.SIGTERM),
            dict(event="exit", tid=100, status=0),
            dict(event="exit", tid=99, status=0),
            dict(event="complete", status=0),
        ]
        write_events(path, events)
        status, records = EVIDENCE.process_census(path, expected)
        self.assertEqual(status, 0)
        self.assertEqual([(r["pid"], r["parent_pid"], r["exit"]) for r in records],
                         [(100, 99, 0), (102, 100, -signal.SIGTERM)])
        self.assertEqual(records[1]["command"], command)
        self.assertEqual(records[1]["executable_sha256"], hashlib.sha256(target.read_bytes()).hexdigest())
        replaced = dict(events[2], executable_sha256="0" * 64)
        for malformed in (events[:-1], events[:6] + events[7:], events[:4] + [events[2]] + events[4:],
                          events[:5] + [events[4]] + events[5:],
                          events[:2] + [replaced] + events[3:],
                          events[:-1] + [dict(event="complete", status=1)]):
            with self.subTest(malformed=malformed):
                write_events(path, malformed)
                with self.assertRaises(ValueError):
                    EVIDENCE.process_census(path, expected)

    @unittest.skipUnless(sys.platform == "linux", "requires Linux ptrace events")
    def test_kernel_census_collects_exits_from_thread_spawn_and_fork(self):
        code = """
import os
import signal
import sys
import threading

calls = []
signal.signal(signal.SIGTRAP, lambda *_: calls.append("trap"))
os.kill(os.getpid(), signal.SIGTRAP)
assert calls == ["trap"]

def worker():
    argv = [sys.executable, "-c", "raise SystemExit(23)"]
    child = os.posix_spawn(argv[0], argv, os.environ)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 23
    child = os.fork()
    if child == 0:
        os.kill(os.getpid(), signal.SIGTERM)
        os._exit(1)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == -signal.SIGTERM

thread = threading.Thread(target=worker)
thread.start()
thread.join()
"""
        path = self.root / "events.jsonl"
        collector = Path(EVIDENCE.__file__).with_name("binary_jolt_cuda_process.py")
        target = [sys.executable, "-c", code]
        with (self.root / "lock").open("w") as lock:
            subprocess.run([sys.executable, str(collector), str(path), str(lock.fileno()), *target],
                           pass_fds=(lock.fileno(),), check=True, timeout=10)
        status, processes = EVIDENCE.process_census(path, dict(executable_receipt(target), host_compilers={}))
        self.assertEqual(status, 0)
        self.assertEqual(len(processes), 3)
        root = next(record for record in processes if record["command"] == target and record["exit"] == 0)
        self.assertEqual(sorted(record["exit"] for record in processes), [-signal.SIGTERM, 0, 23])
        self.assertTrue(all(record["parent_pid"] == root["pid"] for record in processes if record is not root))
        self.assertEqual(sum(json.loads(line)["event"] == "fork" for line in path.read_text().splitlines()), 3)

    @unittest.skipUnless(sys.platform == "linux", "requires Linux seccomp and ptrace events")
    def test_kernel_census_rejects_clone_without_inherited_tracing(self):
        path = self.root / "events.jsonl"
        collector = Path(EVIDENCE.__file__).with_name("binary_jolt_cuda_process.py")
        code = "import ctypes; ctypes.CDLL(None).syscall(56, 0x00800000 | 17, 0, 0, 0, 0)"
        target = [sys.executable, "-c", code]
        with (self.root / "lock").open("w") as lock:
            result = subprocess.run([sys.executable, str(collector), str(path), str(lock.fileno()), *target],
                                    pass_fds=(lock.fileno(),), timeout=10)
        self.assertEqual(result.returncode, -signal.SIGSYS)
        status, processes = EVIDENCE.process_census(path, dict(executable_receipt(target), host_compilers={}))
        self.assertEqual(status, -signal.SIGSYS)
        self.assertEqual([record["exit"] for record in processes], [-signal.SIGSYS])

    @unittest.skipUnless(sys.platform == "linux", "requires Linux ptrace and the system compiler")
    def test_transpilation_compiler_exits_without_cuda_sessions(self):
        path = self.root / "process-events.jsonl"
        collector = Path(EVIDENCE.__file__).with_name("binary_jolt_cuda_process.py")
        code = '''
import os, subprocess, sys
from pathlib import Path

directory = Path(sys.argv[1]) / f"jolt-transpile-{os.getpid()}-0"
directory.mkdir()
source = directory / "guest.c"
source.write_text("int f(void) {return 1;}\\n")
subprocess.run(["cc", "-fPIC", "-shared", str(source), "-o", str(directory / "guest.so")], check=True)
'''
        with TemporaryDirectory(dir="/tmp") as tmp, (self.root / "lock").open("w") as lock:
            target = [sys.executable, "-c", code, tmp]
            subprocess.run([sys.executable, str(collector), str(path), str(lock.fileno()), *target],
                           pass_fds=(lock.fileno(),), check=True, timeout=10)
        environment = dict(os.environ, PATH=os.pathsep.join(os.get_exec_path()))
        compilers = EVIDENCE.compiler_identities(environment)
        expected = dict(executable_receipt(target), host_compilers=compilers)
        status, processes = EVIDENCE.process_census(path, expected)
        self.assertEqual(status, 0)
        root, *helpers = processes
        self.assertEqual(root["role"], "cuda-target")
        self.assertGreaterEqual(len(helpers), 2)
        self.assertTrue(all(process["role"] == "host-compiler" and process["exit"] == 0 for process in helpers))
        raw = self.root / "raw-10.log"
        raw.write_text(raw_session(root["pid"]))
        outputs = EVIDENCE.process_outputs(self.root)
        root.update(outputs[root["pid"]])
        for process in helpers:
            process["raw_output"] = None
        identity = ["package::binary", "test"]
        record = dict(schema=EVIDENCE.MANIFEST_SCHEMA, tool="memcheck", identity=identity, **expected,
                      exit=0, completion="exited", processes=processes, census=str(path),
                      census_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest = self.root / "manifest.json"
        index = self.root / "index.log"
        index.write_text(str(manifest) + "\n")
        manifest.write_text(json.dumps(record))
        self.assertEqual(EVIDENCE.wrapped(dict(identities=[identity]), index), {"wrapped": 1})

        events = [json.loads(line) for line in path.read_text().splitlines()]
        compiler = next(process for process in helpers if process["parent_pid"] == root["pid"])
        for event in events:
            if event.get("tid") == compiler["pid"] and event["event"] == "exit":
                event["status"] = 23
        write_events(path, events)
        record["census_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        _, record["processes"] = EVIDENCE.process_census(path, expected)
        manifest.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "manifest process census differs from retained kernel events"):
            EVIDENCE.wrapped(dict(identities=[identity]), index)

        targets = EVIDENCE.cuda_target_pids(record["processes"])
        self.assertIn(compiler["pid"], targets)
        raw.write_text("".join(raw_session(pid) for pid in sorted(targets)))
        outputs = EVIDENCE.process_outputs(self.root)
        for process in record["processes"]:
            process.update(outputs.get(process["pid"], dict(raw_output=None)))
        manifest.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "process did not exit successfully"):
            EVIDENCE.wrapped(dict(identities=[identity]), index)

    # keep: (b) only successful transpile compilers and recognized tools can omit sanitizer sessions.
    def test_transpilation_census_exempts_only_matching_compiler_processes(self):
        for name in ("target", "gcc", "cc1", "collect2", "x86_64-linux-gnu-as", "x86_64-linux-gnu-ld.bfd",
                     "aarch64-linux-gnu-as", "aarch64-linux-gnu-ld.bfd", "clang", "ld", "python3"):
            path = self.root / name
            path.write_text(name)
            path.chmod(0o755)
        cc = self.root / "cc"
        cc.symlink_to("gcc")
        environment = {"PATH": str(self.root)}
        compilers = EVIDENCE.compiler_identities(environment)
        foreign = self.root / "foreign-clang"
        foreign.write_bytes((self.root / "clang").read_bytes())

        def process(pid, parent, executable, *args, argv0=None, status=0):
            receipt = executable_receipt([str(self.root / executable), *args])
            receipt["command"][0] = argv0 or executable
            return dict(pid=pid, parent_pid=parent, completion="exited", exit=status, **receipt)

        directory = "/tmp/work/jolt-transpile-100-0"
        dispatch = directory + "/dispatch"
        regions = directory + "/regions-12"
        guest = directory + "/guest"
        unit = ["-c", dispatch + ".c", "-o", dispatch + ".o"]
        shared = ["-shared", guest + ".c", "-o", guest + ".so"]
        processes = [
            process(100, None, "target"),
            process(101, 100, "clang", "-g", *unit, argv0=str(self.root / "clang")),
            process(102, 100, "clang", "-c", regions + ".c", "-o", regions + ".o"),
            process(103, 100, "clang", "-shared", dispatch + ".o", regions + ".o", "-o", guest + ".so"),
            process(104, 103, "ld"),
            process(105, 101, "clang", "-cc1"),
            process(106, 100, "cc", *shared),
            process(107, 106, "cc1"),
            process(108, 106, "x86_64-linux-gnu-as"),
            process(109, 106, "collect2"),
            process(110, 109, "x86_64-linux-gnu-ld.bfd"),
            process(117, 106, "aarch64-linux-gnu-as"),
            process(118, 109, "aarch64-linux-gnu-ld.bfd"),
            process(111, 101, "python3"),
            process(112, 103, "ld", status=23),
            process(113, 111, "ld"),
            process(114, 100, "clang", "-c", "-o" + dispatch + ".o", "--", directory + "/-dispatch.c"),
            process(115, 100, "clang", *unit, "-object-file-name=dispatch.o"),
            process(116, 100, "clang", *unit, "-objcmt-migrate-all", "-objcmt-allowlist-dir-path=/tmp/allow"),
        ]
        host = {101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 113, 114, 115, 116, 117, 118}
        self.assertEqual(EVIDENCE.host_compiler_pids(processes, compilers), host)

        root = process(120, 100, "clang", *unit)
        rejected = (
            dict(root, executable=str(foreign.resolve())),
            dict(root, executable_sha256="0" * 64),
            dict(root, exit=23),
            process(120, 100, "clang", *unit, argv0="unrelated"),
            process(120, 100, "clang", *unit[1:]),
            process(120, 100, "clang", *unit[:2]),
            process(120, 100, "clang", *unit, "-o", "-other.o"),
            process(120, 100, "clang", *unit, "-o/tmp/outside.o"),
            process(120, 100, "clang", *unit, "-obj.o"),
            process(120, 100, "clang", *unit, "-objcmt-other.o"),
            process(120, 100, "clang", "-c", "-o", dispatch + ".o", "--", "-source.c"),
            process(120, 100, "clang", *unit, "-"),
            process(120, 100, "clang", *unit, "/tmp/other.c"),
            process(120, 100, "clang", "-c", directory + "/../other.c", *unit[2:]),
            process(120, 100, "clang", *(arg.replace("-100-", "-99-") for arg in unit)),
            process(120, 100, "clang", *(arg.replace("/tmp/", "/var/") for arg in unit)),
            process(120, 99, "clang", *(arg.replace("-100-", "-99-") for arg in unit)),
        )
        for candidate in rejected:
            with self.subTest(candidate=candidate):
                self.assertEqual(EVIDENCE.host_compiler_pids([*processes, candidate], compilers), host)

        cc.unlink()
        cc.symlink_to("clang")
        clang_as_cc = [processes[0], process(120, 100, "cc", *shared), process(121, 120, "x86_64-linux-gnu-ld.bfd")]
        self.assertEqual(EVIDENCE.host_compiler_pids(clang_as_cc, EVIDENCE.compiler_identities(environment)), {120, 121})

    def test_raw_sessions_preserve_every_byte_and_reject_truncation(self):
        raw = raw_session(10) + raw_session(11)
        (self.root / "raw-5.log").write_text(raw)
        outputs = EVIDENCE.process_outputs(self.root)
        self.assertEqual(set(outputs), {10, 11})
        self.assertEqual("".join(Path(o["raw_output"]).read_text() for o in outputs.values()), raw)
        for output in outputs.values():
            self.assertEqual(EVIDENCE.validate_summary(output["raw_output"], "memcheck"), "complete")
        for tool in EVIDENCE.TOOLS:
            path = self.root / "summary.log"
            path.write_text(raw_session(10, tool))
            self.assertEqual(EVIDENCE.validate_summary(path, tool), "complete")
            for bad in (raw_session(10, tool).rstrip(), raw_session(10, tool).replace("0 errors", "1 errors"),
                        raw_session(10, tool).splitlines()[0] + "\n"):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    EVIDENCE.validate_summary(path, tool)
        racecheck = raw_session(10, "racecheck")
        for diagnostic in ("ERROR SUMMARY: 12 errors", "ERROR SUMMARY: 0 errors",
                           "LEAK SUMMARY: 7 bytes leaked in 1 allocations"):
            path.write_text(racecheck.replace("========= RACECHECK", f"========= {diagnostic}\n========= RACECHECK"))
            with self.assertRaises(ValueError):
                EVIDENCE.validate_summary(path, "racecheck")

    def test_combined_sessions_validate_each_tool_and_reject_a_failing_child(self):
        path = self.root / "raw-5.log"
        for tool in EVIDENCE.TOOLS:
            with self.subTest(tool=tool):
                for output in self.root.glob("process-*.log"):
                    output.unlink()
                sessions = [raw_session(pid, tool) for pid in (100, 101, 102)]
                path.write_text("".join(sessions))
                outputs = EVIDENCE.process_outputs(self.root)
                for pid, session in zip((100, 101, 102), sessions):
                    self.assertEqual(Path(outputs[pid]["raw_output"]).read_text(), session)
                    self.assertEqual(EVIDENCE.validate_summary(outputs[pid]["raw_output"], tool), "complete")
                for output in self.root.glob("process-*.log"):
                    output.unlink()
                sessions[1] = sessions[1].replace("0 errors", "1 errors")
                path.write_text("".join(sessions))
                outputs = EVIDENCE.process_outputs(self.root)
                self.assertEqual(EVIDENCE.validate_summary(outputs[100]["raw_output"], tool), "complete")
                with self.assertRaises(ValueError):
                    EVIDENCE.validate_summary(outputs[101]["raw_output"], tool)
                self.assertEqual(EVIDENCE.validate_summary(outputs[102]["raw_output"], tool), "complete")

    def test_invocation_manifest_requires_exact_census_and_retained_output(self):
        log = self.root / "wrapper.log"
        identity = ["package::binary", "test"]
        manifest = fixture_invocation(log, identity)
        inventory = dict(identities=[identity])
        record = json.loads(manifest.read_text())
        Path(record["executable"]).unlink()
        self.assertEqual(EVIDENCE.wrapped(inventory, log), {"wrapped": 1})
        trace = Path(record["census"])
        original_census = trace.read_bytes()
        trace.write_bytes(original_census + b"\n")
        with self.assertRaisesRegex(ValueError, "changed kernel process census"):
            EVIDENCE.wrapped(inventory, log)
        trace.write_bytes(original_census)
        Path(record["processes"][0]["raw_output"]).write_text("truncated\n")
        with self.assertRaises(ValueError):
            EVIDENCE.wrapped(inventory, log)
        fixture_invocation(log, identity, pid=102)
        with self.assertRaises(ValueError):
            EVIDENCE.wrapped(inventory, log)

    def test_combined_raw_sessions_require_both_kernel_processes_and_their_clean_exits(self):
        log = self.root / "wrapper.log"
        identity = ["package::binary", "test"]
        manifest = fixture_invocation(log, identity, pid=4977)
        record = json.loads(manifest.read_text())
        parent = record["processes"][0]
        trace = Path(record["census"])
        raw = Path(parent["source_output"])
        capture = captured_sanitizer_log("memcheck").encode()
        raw.write_bytes(capture)
        outputs = EVIDENCE.process_outputs(raw.parent)
        parent.update(outputs[4977])
        child = dict(parent, pid=4984, parent_pid=4977)
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        fork = dict(event="fork", tid=4977, child=4984, tgid=4984)
        for child_exit, raw_has_child in ((0, True), (0, False), (23, True), (None, True)):
            with self.subTest(child_exit=child_exit, raw_has_child=raw_has_child):
                Path(parent["raw_output"]).unlink(missing_ok=True)
                raw.write_bytes(capture if raw_has_child else raw_session(4977).encode())
                write_events(trace, events if child_exit is None else
                             events[:2] + [fork, dict(event="exit", tid=4984, status=child_exit)] + events[2:])
                record["census_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
                record["processes"] = [parent, child]
                manifest.write_text(json.dumps(record))
                if child_exit == 0 and raw_has_child:
                    self.assertEqual(EVIDENCE.wrapped(dict(identities=[identity]), log), {"wrapped": 1})
                else:
                    with self.assertRaises(ValueError):
                        EVIDENCE.wrapped(dict(identities=[identity]), log)
