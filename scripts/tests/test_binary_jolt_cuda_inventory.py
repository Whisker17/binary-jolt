"""External-format fixtures for native CUDA discovery and execution admission."""

import json
import os
from pathlib import Path
import re
from runpy import run_path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from scripts.rust_tokens import rust_tokens

if __package__:
    from .cuda_inventory_sanitizers import SanitizerEvidence
    from .cuda_inventory_coverage import HostedCoverage
    from .cuda_inventory_receipts import PipelineReceipts
    from .cuda_inventory_support import (
        SCRIPT, RUNNER, WORKFLOW, SPEC, INVENTORY, BINARY, tomllib,
        NAMES, REQUIRED,
    )
else:
    from cuda_inventory_sanitizers import SanitizerEvidence
    from cuda_inventory_coverage import HostedCoverage
    from cuda_inventory_receipts import PipelineReceipts
    from cuda_inventory_support import (
        SCRIPT, RUNNER, WORKFLOW, SPEC, INVENTORY, BINARY, tomllib,
        NAMES, REQUIRED,
    )


class NativeInventory(SanitizerEvidence, HostedCoverage, PipelineReceipts, unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    # keep: (b) reject retired modes before loading a listing or constructing a native filter.
    def test_unknown_selection_modes(self):
        for args in [("selection", "retired"), ("sanitizer-selection", "retired", "all()"),
                     ("discover", "unused.json", "retired")]:
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, "-B", str(SCRIPT), *args],
                                        text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr.startswith("unknown CUDA selection 'retired'. Available modes:"))
                self.assertIn("bounded-cuda-memcheck", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def listing(self, names=NAMES, ignored=True, binary=BINARY):
        path = self.root / "list.json"
        path.write_text(json.dumps({"rust-suites": {binary: {"testcases": {
            name: {"ignored": ignored, "filter-match": {"status": "matches"}}
            for name in names
        }}}}))
        return path

    def report(self, cases):
        path = self.root / "junit.xml"
        path.write_text('<testsuites><testsuite name="' + BINARY + '">' + cases
                        + '</testsuite></testsuites>')
        return path

    def case(self, name, result=""):
        return f'<testcase classname="{BINARY}" name="{name}">{result}</testcase>'

    def sanitizer_filter(self, tool, inventory=SCRIPT):
        script = RUNNER.read_text()
        start = script.index("\ncuda_cases=(")
        end = script.index("\nif [[ ${#failed_suites[@]}", start)
        child = script.split("<<'SANITIZER'\n", 1)[1].split("\nSANITIZER\n", 1)[0]
        harness = ('inventory=$2\nscratch=.\nresults=.\ncommit=fixture\n'
                   'run_checked() { [[ $4 != "bounded-cuda-$sanitizer" ]] || printf "%s\\n" "$6"; }\n')
        result = subprocess.run(
            ["bash", "-eu", "-c", f"{harness}{script[start:end]}\n{child}", "_", tool, str(inventory)],
            env=dict(os.environ, PYTHONPATH=str(SCRIPT.parents[1])), capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.splitlines()[-1]

    # keep: (a) a JSON file controls discovery and the native sanitizer filters
    def test_new_drop_in_registers_with_inventory_cli_and_native_runner(self):
        script = shutil.copyfile(SCRIPT, self.root / SCRIPT.name)
        directory = self.root / "cuda_inventory"
        directory.mkdir()
        plain = ("binary-jolt-cuda::sample", "device::full")
        bounded = ("binary-jolt-cuda::sample", "device::bounded")
        tool_only = ("binary-jolt-cuda", "sample::tool_only")
        tool_pair = ("binary-jolt-cuda::sample", "device::sanitizer_pair")
        (directory / "sample.json").write_text(json.dumps({
            "cuda": [plain], "bounded-cuda": [bounded],
            "bounded-cuda-memcheck": [tool_only, tool_pair], "bounded-cuda-initcheck": [tool_pair],
        }))
        inventory = run_path(str(script))
        cases = {plain, bounded, tool_only, tool_pair}
        expected = {"cuda": {plain, bounded, tool_only, tool_pair}, "bounded-cuda": {bounded},
                    "bounded-cuda-memcheck": {bounded, tool_only, tool_pair},
                    "bounded-cuda-initcheck": {bounded, tool_pair}}
        for mode in inventory["DROP_IN_REQUIRED"]:
            required = expected.get(mode, {bounded})
            with self.subTest(mode=mode):
                self.assertEqual(inventory["REQUIRED"][mode] & cases, required)
                if mode in INVENTORY.BOUNDED_TOOL_MODES:
                    expression = self.sanitizer_filter(mode.removeprefix("bounded-cuda-"), script)
                    self.assertEqual({case for case in cases if INVENTORY.filter_matches(expression, *case)},
                                     required)
        required = inventory["HOSTED_REQUIRED"]["pipeline-pcs"]
        names = [name for _, name in required]
        with self.assertRaisesRegex(SystemExit, "selected unexpected identities"):
            inventory["discover"](self.listing(names + ["sample::extra"], ignored=False, binary="binary-jolt-pcs"),
                                  required, ignored=False)

    # keep: (b) every sanitizer uses compact proof parity and retains both auxiliary checks
    def test_folded_bitz_sanitizer_selection(self):
        multilevel = {
            ("binary-jolt-cuda", f"backend::bitz::tests::device_m_bitz_session_matches_cpu_{mode}")
            for mode in ("public", "committed")
        }
        compact = {(binary, f"{name}_sanitizer") for binary, name in multilevel}
        sync = {("binary-jolt-cuda", "backend::bitz::tests::device_m_bitz_session_synccheck")}
        auxiliary = {
            ("binary-jolt-cuda", "bitz::aux_reduce::folded::tests::folded_auxiliary_reduction_matches_cpu"),
            ("binary-jolt-cuda", "device::whir::tests::auxiliary::device_concurrent_folded_auxiliary_and_trace_match_cpu"),
        }
        cases = multilevel | compact | sync | auxiliary
        self.assertEqual(INVENTORY.REQUIRED["cuda"] & cases, cases)
        self.assertEqual(INVENTORY.REQUIRED["bounded-cuda"] & cases, auxiliary)
        for tool in INVENTORY.SANITIZERS:
            with self.subTest(tool=tool):
                expected = auxiliary | (sync if tool == "synccheck" else compact)
                self.assertEqual(INVENTORY.REQUIRED[f"bounded-cuda-{tool}"] & cases, expected)
                expression = self.sanitizer_filter(tool)
                self.assertEqual({case for case in cases if INVENTORY.filter_matches(expression, *case)},
                                 expected)

    # keep: (a) each identity belongs to one file and can use distinct per-tool buckets
    def test_drop_ins_reject_duplicate_identities_with_both_locations(self):
        case = ("binary-jolt-cuda", "sample::duplicate")
        first, second = (self.root / name for name in ("a.json", "z.json"))
        second.write_text("{}")
        first.write_text(json.dumps({"bounded-cuda": [case]}))
        (self.root / "README.md").write_text("CUDA lanes")
        self.assertEqual(list(INVENTORY.load_cuda_drop_ins(self.root, set())), ["a.json", "z.json"])
        second.write_text(json.dumps({"cuda": [case]}))
        with self.assertRaisesRegex(ValueError, r"z\.json:.*duplicate CUDA test identity.*a\.json:"):
            INVENTORY.load_cuda_drop_ins(self.root, set())
        second.unlink()
        for document in ({"cuda": [case, case]}, {"cuda": [case], "bounded-cuda": [case]},
                         {"bounded-cuda-memcheck": [case, case]},
                         {"bounded-cuda": [case], "bounded-cuda-memcheck": [case]}):
            with self.subTest(document=document), self.assertRaisesRegex(ValueError, r"duplicate CUDA test identity"):
                first.write_text(json.dumps(document))
                INVENTORY.load_cuda_drop_ins(self.root, set())

    # keep: (b) the loader rejects duplicate identities across native suites
    def test_drop_ins_reject_identities_already_registered_in_hardcoded_sets(self):
        for cases in (INVENTORY.REGISTER_ENGINES_CUDA, INVENTORY.KECCAK_RESIDENT_BOUNDED,
                      INVENTORY.RESIDENT_WHIR):
            case = min(cases)
            (self.root / "conflict.json").write_text(json.dumps({"bounded-cuda": [case]}))
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, r"already in the hardcoded inventory"):
                INVENTORY.load_cuda_drop_ins(self.root, cases)

    # keep: (a) malformed registry files and misspelled buckets fail closed
    def test_drop_ins_reject_malformed_json_and_schema(self):
        for content, error in (
            ('{"cuda": [', "Expecting value"),
            ('{"cuda": [], "cuda": []}', "duplicate JSON key"),
            ('[]', "expected a JSON object"),
            ('{"bounded": []}', "unknown CUDA bucket"),
            ('{"cuda": {}}', "must contain an array"),
            ('{"cuda": [["binary-jolt-cuda"]]}', "expected .* strings"),
            ('{"cuda": [["binary-jolt-cuda", true]]}', "expected .* strings"),
            ('{"cuda": [["binary-jolt-cuda", ""]]}', "invalid CUDA test identity"),
            ('{"cuda": [["other-crate", "test"]]}', "invalid CUDA test identity"),
            ('{"cuda": [["binary-jolt-cuda", "test) | all()"]]}', "invalid CUDA test identity"),
        ):
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, rf"invalid\.json:.*{error}"):
                (self.root / "invalid.json").write_text(content)
                INVENTORY.load_cuda_drop_ins(self.root, set())

    def test_sanitizer_tool_list_is_explicit_and_unique(self):
        self.assertEqual(INVENTORY.sanitizer_tools("racecheck,memcheck"), ["racecheck", "memcheck"])
        for value in ("", "racecheck racecheck", "memcheck unknown"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                INVENTORY.sanitizer_tools(value)

    # keep: (a) changed scope uses the commit merge base and falls back for shared or unmapped sources
    def test_changed_sanitizer_scope_uses_git_merge_base(self):
        def git(*arguments):
            return subprocess.check_output([
                "git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *arguments,
            ], cwd=self.root, text=True).strip()

        def plan(scope, base=""):
            return subprocess.run([sys.executable, str(SCRIPT), "sanitizer-scope", scope, base],
                                  cwd=self.root, text=True, capture_output=True, timeout=10)

        def commit(*paths):
            for relative in paths:
                path = self.root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture\n")
            git("add", "--", *paths)
            git("commit", "-qm", "Change fixture")

        git("init", "-q")
        git("commit", "--allow-empty", "-qm", "Fixture base")
        base = git("rev-parse", "HEAD")
        other = git("commit-tree", base + "^{tree}", "-p", base, "-m", "Divergent base branch")
        self.assertEqual(json.loads(plan("full").stdout), {"scope": "full"})
        self.assertEqual(json.loads(plan("changed", base).stdout)["scope"], "full")
        for scope, ref, reason in (("other", base, "full or changed"), ("changed", "", "is required"),
                                   ("changed", "absent-branch", "cannot determine changed sanitizer scope")):
            refusal = plan(scope, ref)
            self.assertNotEqual(refusal.returncode, 0)
            self.assertIn(reason, refusal.stderr)

        root = INVENTORY.CUDA_SCOPE_ROOT
        kernel = root + "cuda/whir/open.cu"
        fixture = root + "src/device/schedule/bytecode/tests/records.rs"
        notes = "docs/qualification notes.md"
        commit(kernel, fixture, notes)
        selected = json.loads(plan("changed", other).stdout)
        self.assertEqual(selected["scope"], "changed")
        self.assertEqual(selected["merge_base"], base)
        self.assertEqual(selected["paths"], sorted((kernel, fixture, notes)))
        for case, matches in (
                (("binary-jolt-cuda", "device::schedule::bytecode::tests::records::test"), True),
                (("binary-jolt-cuda", "device::schedule::registers::test"), False),
                (("binary-jolt-cuda", "device::whir::grind::tests::test"), True),
                (("binary-jolt-cuda", "not_whir::test"), False)):
            self.assertEqual(INVENTORY.filter_matches(selected["selection"], *case), matches)

        for header in ("cuda/f128.cuh", "cuda/whir/grind.cuh", "cuda/device/schedule.cuh",
                       "cuda/device/router_slots/selector.cuh"):
            with self.subTest(header=header):
                previous = git("rev-parse", "HEAD")
                shared = root + header
                commit(shared)
                selected = json.loads(plan("changed", previous).stdout)
                self.assertEqual(selected["unmapped"], [shared])
                self.assertEqual(selected["scope"], "full")

    # keep: (a) the same scope filters nextest and validates discovered identities
    def test_changed_sanitizer_selection_and_discovery_use_the_same_scope(self):
        mode = "bounded-cuda-memcheck"
        scope = INVENTORY.surface_selection(INVENTORY.CUDA_SCOPE_ROOT + "cuda/whir/open.cu")
        plan = self.root / "scope.json"
        plan.write_text(json.dumps({"scope": "changed", "selection": scope}))
        scoped = dict(os.environ, NATIVE_SANITIZER_SCOPE_FILE=str(plan))
        full = dict(os.environ)
        full.pop("NATIVE_SANITIZER_SCOPE_FILE", None)

        def inventory(*arguments, environment=scoped):
            return subprocess.run([sys.executable, str(SCRIPT), *arguments], env=environment,
                                  text=True, capture_output=True, timeout=10)

        matched = {case for case in INVENTORY.REQUIRED[mode] if INVENTORY.filter_matches(scope, *case)}
        excluded = INVENTORY.REQUIRED[mode] - matched
        self.assertTrue(matched and excluded)
        legacy = INVENTORY.case_selection(INVENTORY.REQUIRED[mode])
        result = inventory("sanitizer-selection", mode, legacy)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(all(INVENTORY.filter_matches(result.stdout, *case) for case in matched))
        self.assertFalse(any(INVENTORY.filter_matches(result.stdout, *case) for case in excluded))

        def discover(cases, environment=scoped, discover_mode=mode):
            suites = {}
            for binary, name in sorted(cases):
                cases_by_name = suites.setdefault(binary, {"testcases": {}})["testcases"]
                cases_by_name[name] = {"ignored": True, "filter-match": {"status": "matches"}}
            listing = self.root / "scoped-list.json"
            listing.write_text(json.dumps({"rust-suites": suites}))
            return inventory("discover", str(listing), discover_mode, environment=environment)

        result = discover(matched)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["identities"], [list(case) for case in sorted(matched)])
        self.assertIn("missing required identities", discover(matched - {min(matched)}).stderr)
        self.assertIn("missing required identities", discover(matched, full).stderr)
        self.assertIn("selected an out-of-scope test", discover(matched | {min(excluded)}).stderr)
        self.assertIn("missing required identities", discover(matched, discover_mode="cuda").stderr)
        plan.write_text(json.dumps({"scope": "changed", "selection": "binary(=not_registered)"}))
        self.assertEqual(inventory("sanitizer-selection", mode, legacy).stdout,
                         inventory("sanitizer-selection", mode, legacy, environment=full).stdout)

    def run_sanitizer_fixture(self, script, tools=INVENTORY.SANITIZERS, **settings):
        environment = os.environ.copy()
        for name in ("NATIVE_SANITIZER_MAX_PARALLEL_TOOLS", "NATIVE_SANITIZER_THREADS"):
            environment.pop(name, None)
        return subprocess.run([sys.executable, str(SCRIPT), "run-sanitizers", str(script), str(self.root), *tools],
                              env=dict(environment, **settings), text=True, capture_output=True, timeout=8)

    # keep: (a) qualification honors the tool limit and explicit nextest thread overrides
    def test_sanitizer_tools_respect_parallel_limit_and_thread_defaults(self):
        script = self.root / "tool.sh"
        script.write_text(r'''set -eu
dir=$(dirname "$0")
printf 'start %s %s\n' "$1" "$NATIVE_SANITIZER_THREADS" >> "$dir/events"
touch "$dir/$1-started"
while [ "$(find "$dir" -name '*-started' | wc -l)" -lt "$FIRST_WAVE" ]; do sleep 0.02; done
printf 'end %s %s\n' "$1" "$NATIVE_SANITIZER_THREADS" >> "$dir/events"
''')
        for limit, threads, settings in (
                (1, "4", {}),
                (2, "2", {"NATIVE_SANITIZER_MAX_PARALLEL_TOOLS": "2"}),
                (3, "7", {"NATIVE_SANITIZER_MAX_PARALLEL_TOOLS": "3", "NATIVE_SANITIZER_THREADS": "7"})):
            with self.subTest(limit=limit):
                events = self.root / "events"
                events.unlink(missing_ok=True)
                for marker in self.root.glob("*-started"):
                    marker.unlink()
                result = self.run_sanitizer_fixture(script, FIRST_WAVE=str(limit), **settings)
                self.assertEqual(result.returncode, 0, result.stderr)
                running, started, peak = set(), [], 0
                for event in events.read_text().splitlines():
                    phase, tool, observed_threads = event.split()
                    self.assertEqual(observed_threads, threads)
                    if phase == "start":
                        running.add(tool)
                        started.append(tool)
                        peak = max(peak, len(running))
                    else:
                        running.remove(tool)
                self.assertCountEqual(started, INVENTORY.SANITIZERS)
                self.assertEqual((running, peak), (set(), limit))
                if limit == 1:
                    self.assertEqual(started, list(INVENTORY.SANITIZERS))

    # keep: (b) invalid limits fail before spawning tools, and failures leave queued tools unstarted
    def test_sanitizer_queue_stops_after_failure(self):
        script = self.root / "tool.sh"
        script.write_text('''set -eu
dir=$(dirname "$0")
touch "$dir/$1-started"
if [ "$1" = memcheck ]; then
    while [ ! -e "$dir/racecheck-started" ]; do sleep 0.02; done
    exit 19
fi
sleep 20
''')
        for value in ("0", "-1", "two", "1.5"):
            with self.subTest(value=value):
                result = self.run_sanitizer_fixture(script, NATIVE_SANITIZER_MAX_PARALLEL_TOOLS=value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("NATIVE_SANITIZER_MAX_PARALLEL_TOOLS must be a positive integer", result.stderr)
        self.assertEqual(list(self.root.glob("*-started")), [])
        result = self.run_sanitizer_fixture(script, NATIVE_SANITIZER_MAX_PARALLEL_TOOLS="2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sanitizer memcheck failed (19)", result.stderr)
        self.assertEqual({p.name for p in self.root.glob("*-started")}, {"memcheck-started", "racecheck-started"})
        self.assertEqual({p.name for p in self.root.glob("*-tool.log")}, {"memcheck-tool.log", "racecheck-tool.log"})

    def test_parallel_tools_cancel_on_failure_and_keep_separate_logs(self):
        script = self.root / "tool.sh"
        script.write_text('#!/usr/bin/env bash\nset -eu\ndir=$(dirname "$0")\ntouch "$dir/$1-started"\nwhile [ "$(find "$dir" -name \'*-started\' | wc -l)" -ne 4 ]; do sleep 0.02; done\nif [ "$1" = racecheck ]; then exit 19; fi\nsleep 20\ntouch "$dir/$1-continued"\n')
        started = time.monotonic()
        result = self.run_sanitizer_fixture(script, NATIVE_SANITIZER_MAX_PARALLEL_TOOLS="4")
        self.assertNotEqual(result.returncode, 0)
        self.assertLess(time.monotonic() - started, 8)
        self.assertEqual(len(list(self.root.glob("*-started"))), 4)
        self.assertEqual(list(self.root.glob("*-continued")), [])
        self.assertIn("sanitizer racecheck failed", result.stderr)
        for tool in INVENTORY.SANITIZERS:
            self.assertEqual("tool=" + tool, (self.root / (tool + "-tool.log")).read_text().splitlines()[0])

    def test_cancel_includes_test_process_groups_and_sigterm_survivors(self):
        (self.root / "tool.py").write_text('import os, signal, subprocess, sys, time\nfrom pathlib import Path\nroot = Path(__file__).parent\ntool = sys.argv[1]\nchild = subprocess.Popen([sys.executable, \'-c\',\n    "import os,signal,time; from pathlib import Path; os.setpgrp(); signal.signal(signal.SIGTERM,signal.SIG_IGN); Path(" + repr(str(root / (tool + \'-ready\'))) + ").touch(); time.sleep(20)"])\n(root / (tool + \'-pid\')).write_text(str(child.pid))\nwhile len(list(root.glob(\'*-ready\'))) != 4:\n    time.sleep(0.01)\nif tool == \'racecheck\':\n    sys.exit(19)\nchild.wait()\n')
        script = self.root / "tool.sh"
        script.write_text('#!/usr/bin/env bash\nexec ' + shlex.quote(sys.executable) + ' "$(dirname "$0")/tool.py" "$1"\n')
        try:
            result = self.run_sanitizer_fixture(script, NATIVE_SANITIZER_MAX_PARALLEL_TOOLS="4")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("sanitizer racecheck failed", result.stderr)
            self.assertEqual(len(list(self.root.glob("*-pid"))), 4)
            for path in self.root.glob("*-pid"):
                deadline = time.monotonic() + 2
                while True:
                    state = subprocess.run(["ps", "-p", path.read_text(), "-o", "stat="], text=True,
                                           capture_output=True, check=False).stdout.strip()
                    if not state or state.startswith("Z") or time.monotonic() >= deadline:
                        break
                    time.sleep(0.01)
                self.assertTrue(not state or state.startswith("Z"), state)
        finally:
            for path in self.root.glob("*-pid"):
                try:
                    os.kill(int(path.read_text()), 9)
                except ProcessLookupError:
                    pass

    def sanitizer_environment(self):
        executable = self.root / "compute-sanitizer"
        events = self.root / "events.jsonl"
        executable.write_text("#!" + sys.executable + "\n" +
            "import json, os, subprocess, sys, time\n" +
            "name = sys.argv[-1]\n" +
            "def note(kind):\n" +
            "    with open(os.environ['EVENTS'], 'a') as out: out.write(json.dumps([kind, name, time.monotonic()]) + '\\n')\n" +
            "note('start')\n" +
            "if os.environ.get('SHARED_BARRIER') and not name.endswith('fixed20'):\n" +
            "    open(os.environ['SHARED_BARRIER'] + name, 'w').close()\n" +
            "    deadline = time.monotonic() + 5\n" +
            "    while not all(os.path.exists(os.environ['SHARED_BARRIER'] + n) for n in ('device_alpha', 'device_beta')):\n" +
            "        if time.monotonic() > deadline: sys.exit(9)\n" +
            "        time.sleep(0.01)\n" +
            "time.sleep(0.3)\nnote('end')\n" +
            "raw = sys.argv[sys.argv.index('--log-file') + 1].replace('%p', str(os.getpid()))\n" +
            "target = subprocess.Popen(sys.argv[-4:])\n" +
            "pid = str(target.pid)\n" +
            "assert target.wait() == 0\n" +
            "open(raw, 'w').write('========= COMPUTE-SANITIZER\\n========= Process ID: ' + pid + '\\n========= ERROR SUMMARY: 0 errors\\n')\n")
        executable.chmod(0o755)
        environment = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                           EVENTS=str(events), NATIVE_SANITIZER="memcheck",
                           NATIVE_SANITIZER_LOG=str(self.root / "wrapper.log"),
                           NATIVE_SANITIZER_LOCK=str(self.root / "device.lock"),
                           NEXTEST_BINARY_ID="binary", NEXTEST_TEST_NAME="device_alpha")
        return environment, events

    # keep: (b) a compiler selected outside the system PATH is recognized during launch and replay.
    @unittest.skipUnless(sys.platform == "linux", "requires Linux ptrace events")
    def test_wrapper_replays_the_compiler_selected_by_launch_path(self):
        environment, _ = self.sanitizer_environment()
        compiler = self.root / "clang"
        shutil.copy2("/bin/true", compiler)
        code = """
import os, subprocess, sys
directory = f'{sys.argv[1]}/jolt-transpile-{os.getpid()}-0'
subprocess.run(['clang', '-O1', '-std=c11', '-fPIC', '-fno-strict-aliasing', '-fwrapv',
                '-c', directory + '/dispatch.c', '-o', directory + '/dispatch.o'], check=True)
"""
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            command = [sys.executable, str(SCRIPT), "sanitized-test", sys.executable, "-c", code, directory]
            subprocess.run(command, env=environment, check=True, timeout=10)
        log = Path(environment["NATIVE_SANITIZER_LOG"])
        record = json.loads(Path(log.read_text().strip()).read_text())
        hosts = [item["executable"] for item in record["processes"] if item["role"] == "host-compiler"]
        self.assertEqual(hosts, [str(compiler.resolve())])
        compiler.unlink()
        discovery = self.root / "discovery.json"
        discovery.write_text(json.dumps({"identities": [["binary", "device_alpha"]]}))
        result = subprocess.check_output([sys.executable, str(SCRIPT), "wrapped", str(discovery), str(log)],
                                         env=dict(environment, PATH=os.defpath), text=True, timeout=10)
        self.assertEqual(json.loads(result), {"wrapped": 1})

    @unittest.skipUnless(sys.platform == "linux", "requires Linux ptrace events")
    def test_wrapper_lock_survives_wrapper_termination(self):
        environment, events = self.sanitizer_environment()
        wrapper = subprocess.Popen([sys.executable, str(SCRIPT), "sanitized-test", sys.executable, "-c", "pass", "device_alpha"], env=environment)
        try:
            deadline = time.monotonic() + 5
            while not events.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(events.exists())
            wrapper.terminate()
            wrapper.wait(timeout=5)
            subprocess.run([sys.executable, str(SCRIPT), "sanitized-test", sys.executable, "-c", "pass", "device_capacity_fixed20"],
                           env=dict(environment, NEXTEST_TEST_NAME="device_capacity_fixed20"), check=True, timeout=5)
        finally:
            if wrapper.poll() is None:
                wrapper.kill()
                wrapper.wait()
        records = [json.loads(line) for line in events.read_text().splitlines()]
        self.assertEqual([(kind, name) for kind, name, _ in records],
                         [("start", "device_alpha"), ("end", "device_alpha"),
                          ("start", "device_capacity_fixed20"), ("end", "device_capacity_fixed20")])

    @unittest.skipUnless(sys.platform == "linux", "requires Linux ptrace events")
    def test_wrapper_shared_work_overlaps_and_whole_device_work_excludes_it(self):
        environment, events = self.sanitizer_environment()
        environment["SHARED_BARRIER"] = str(self.root / "shared-")
        processes = [subprocess.Popen([sys.executable, str(SCRIPT), "sanitized-test", sys.executable, "-c", "pass", name], env=dict(environment, NEXTEST_TEST_NAME=name))
                     for name in ("device_alpha", "device_beta")]
        try:
            deadline = time.monotonic() + 5
            while len(list(self.root.glob("shared-*"))) != 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(list(self.root.glob("shared-*"))), 2)
            processes.append(subprocess.Popen([sys.executable, str(SCRIPT), "sanitized-test", sys.executable, "-c", "pass", "device_capacity_fixed20"], env=dict(environment, NEXTEST_TEST_NAME="device_capacity_fixed20")))
            for process in processes:
                self.assertEqual(process.wait(timeout=5), 0)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        intervals = {}
        for line in events.read_text().splitlines():
            kind, name, timestamp = json.loads(line)
            intervals.setdefault(name, {})[kind] = timestamp
        exclusive = intervals["device_capacity_fixed20"]
        for name in ("device_alpha", "device_beta"):
            interval = intervals[name]
            self.assertTrue(interval["end"] <= exclusive["start"] or exclusive["end"] <= interval["start"])
        first, second = intervals["device_alpha"], intervals["device_beta"]
        self.assertLess(max(first["start"], second["start"]), min(first["end"], second["end"]))
        inventory = {"identities": [["binary", name] for name in intervals]}
        self.assertEqual(INVENTORY.wrapped(inventory, self.root / "wrapper.log"), {"wrapped": 3})
        with self.assertRaises(ValueError):
            INVENTORY.wrapped({"identities": [["binary", "missing"]]}, self.root / "wrapper.log")

    def test_digest_contract_requires_sha3(self):
        sha3 = INVENTORY.digest_contract("sha3")
        self.assertEqual(sha3["features"], {
            "cuda": "cuda,test-utils", "recursion": "cuda,test-utils",
            "prover": "test-utils", "pcs": "test-utils", "kernels": "test-utils", "trace": "test-utils",
        })
        self.assertEqual(sha3["transcript_version"], 2)
        self.assertEqual(sha3["commitment_digest"], "sha3-256")
        self.assertEqual(sha3["protocol_identity"]["digest_id"], 0)
        for digest in ("keccak", "other"):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                INVENTORY.digest_contract(digest)

    def test_package_artifacts_require_the_test_archive_profile(self):
        artifacts = INVENTORY.package_artifacts({"test_archives": "ci"})
        self.assertEqual(artifacts, list(INVENTORY.PACKAGE_ARTIFACTS))
        self.assertEqual(len(set(artifacts)), len(artifacts))
        # The build refuses to overwrite exactly the manifest and the artifacts it hashes.
        outputs = re.search(r"^    for file in (.+); do$", RUNNER.read_text(), re.M)[1].split()
        self.assertEqual(sorted(outputs), sorted(["manifest.json", *artifacts]))
        for profiles in ({"test_archives": "release"}, {"test_archives": "ci", "cuda_outer": "release"},
                         {"test_archives": "ci", "cuda_outer": None}, {}, None, [("test_archives", "ci")]):
            with self.subTest(profiles=profiles), self.assertRaises(ValueError):
                INVENTORY.package_artifacts(profiles)

    def test_generated_configs_serialize_only_whole_device_cases(self):
        script = RUNNER.read_text()
        config = script.split("<<'PYCONFIG'\n", 1)[1].split("\nPYCONFIG", 1)[0]
        subprocess.run([sys.executable, "-", str(self.root), str(SCRIPT.parents[1])],
                       input=config, text=True, check=True)
        native = tomllib.loads((self.root / "native.toml").read_text())
        sanitizer = tomllib.loads((self.root / "nextest.toml").read_text())
        self.assertEqual(sanitizer["test-groups"]["native-exclusive"]["max-threads"], 1)
        large = native["profile"]["default"]["overrides"][-1]
        for binary, name in INVENTORY.REQUIRED["cuda"]:
            if any(marker in name for marker in ("fixed20", "production_sizes", "_t22", "_t25")):
                self.assertTrue(INVENTORY.filter_matches(large["filter"], binary, name), name)
        override = sanitizer["profile"]["default"]["overrides"][-1]
        self.assertEqual(override["test-group"], "native-exclusive")
        self.assertEqual(override["threads-required"], "num-test-threads")
        native_exclusive = native["profile"]["default"]["overrides"][-1]
        self.assertEqual(native_exclusive["threads-required"], "num-test-threads")
        self.assertEqual(native_exclusive["filter"], override["filter"])
        self.assertTrue(INVENTORY.filter_matches(override["filter"], "binary-jolt-cuda", "backend::memory::image::tests::warm_memory_image_large"))

    def test_native_inventory_and_successful_execution_have_exact_identities(self):
        discovered = INVENTORY.discover(self.listing(), REQUIRED)
        self.assertEqual(discovered["discovered"], 3)
        self.assertEqual(discovered["identities"], [[BINARY, name] for name in sorted(NAMES)])
        report = self.report("".join(self.case(name) for name in NAMES))
        result = INVENTORY.executed(discovered, report)
        self.assertEqual((result["executed"], result["status"]), (3, "passed"))

    def test_missing_composed_members_and_nonignored_selection_refuse(self):
        with self.assertRaises(SystemExit):
            INVENTORY.discover(self.listing(NAMES[:2]), REQUIRED)
        with self.assertRaises(SystemExit):
            INVENTORY.discover(self.listing(ignored=False), REQUIRED)
        with self.assertRaises(SystemExit):
            INVENTORY.discover(self.listing(()), set())

    def test_actual_sanitizer_filters_cover_required_inventories(self):
        cuda_filter = self.sanitizer_filter("racecheck")
        # The fault fixtures below remove individual positive terms. Check the live filter separately.
        cuda_filter = re.sub(r"^\((.*)\) & !\(.*?\)\)\)(?= \| |$)", r"\1", cuda_filter)
        pattern = r"(=?[A-Za-z0-9_:.-]+)"
        cuda_terms = []
        for term in cuda_filter.split(" | "):
            parsed = re.fullmatch(r"\((binary|kind)\(" + pattern + r"\) & test\(" + pattern + r"\)\)", term)
            self.assertIsNotNone(parsed, f"unsupported sanitizer filter: {term}")
            cuda_terms.append(parsed.groups())

        def matches(selector, value):
            return value == selector[1:] if selector.startswith("=") else selector in value

        # Nextest's libtest binary-name differs from its package-based binary-id.
        binary_names = {"binary-jolt-cuda": "binary_jolt_cuda"}

        def selected(terms, binary, name):
            binary_name = binary_names.get(binary, binary.split("::", 1)[-1])
            return any(
                (matches(b, "lib" if "::" not in binary else "test") if kind == "kind"
                 else matches(b, binary_name))
                and matches(t, name) for kind, b, t in terms
            )

        def discover(mode, terms, outside):
            required = (INVENTORY.REQUIRED | INVENTORY.HOSTED_REQUIRED)[mode]
            suites = {}
            for binary, name in required | {outside}:
                status = "matches" if selected(terms, binary, name) else "mismatch"
                suites.setdefault(binary, {"testcases": {}})["testcases"][name] = {
                    "ignored": True, "filter-match": {"status": status},
                }
            path = self.root / f"sanitizer-{mode}.json"
            path.write_text(json.dumps({"rust-suites": suites}))
            return INVENTORY.discover(path, required)

        cases = (
            ("bounded-cuda", cuda_terms, ("binary-jolt-cuda::sample", "device::grid_wrap")),
        )
        for mode, terms, outside in cases:
            with self.subTest(mode=mode):
                discovered = discover(mode, terms, outside)
                self.assertEqual({tuple(case) for case in discovered["identities"]},
                                 INVENTORY.REQUIRED[mode])
        for tool in INVENTORY.SANITIZERS:
            expression = self.sanitizer_filter(tool)
            for case in INVENTORY.REQUIRED[f"bounded-cuda-{tool}"]:
                self.assertTrue(INVENTORY.filter_matches(expression, *case), (tool, case))
        wrong_lib_name = [
            (kind, "=binary-jolt-cuda" if binary == "=binary_jolt_cuda" else binary, name)
            for kind, binary, name in cuda_terms
        ]
        with self.assertRaises(SystemExit):
            discover("cuda", wrong_lib_name, cases[0][2])
        for wide in INVENTORY.REGISTER_ENGINES_CUDA | INVENTORY.FAMILY_RECIPES_CUDA:
            self.assertTrue(selected(cuda_terms, *wide), wide)
            self.assertIn(wide, INVENTORY.REQUIRED["cuda"])
            without_wide = [term for term in cuda_terms if not selected([term], *wide)]
            with self.subTest(missing_wide=wide), self.assertRaises(SystemExit):
                discover("bounded-cuda", without_wide, cases[0][2])
        sanitized_modes = ("bounded-cuda", *("bounded-cuda-" + tool for tool in INVENTORY.SANITIZERS))
        compact = {
            tuple(case) for case in json.loads(
                (SCRIPT.parent / "cuda_inventory/gpu-sanitizer-fast-gate.json").read_text()
            )["bounded-cuda"]
        }
        self.assertTrue(compact)
        for case in compact:
            self.assertTrue(selected(cuda_terms, *case), case)
            for mode in ("cuda", *sanitized_modes):
                self.assertIn(case, INVENTORY.REQUIRED[mode])
            without_case = [term for term in cuda_terms if not selected([term], *case)]
            with self.subTest(missing_compact=case), self.assertRaisesRegex(SystemExit, re.escape(case[1])):
                discover("bounded-cuda", without_case, cases[0][2])
        tool_filters = {tool: self.sanitizer_filter(tool) for tool in INVENTORY.SANITIZERS}
        ram_scope = INVENTORY.surface_selection(INVENTORY.CUDA_SCOPE_ROOT + "src/device/schedule/ram/ports.rs")
        case = ("binary-jolt-cuda", "backend::memory::read::tests::native_straddle_occurrence_prefix")
        self.assertTrue(INVENTORY.filter_matches(ram_scope, *case), case)
        for mode in ("cuda", *sanitized_modes):
            self.assertIn(case, INVENTORY.REQUIRED[mode])
        for tool, expression in tool_filters.items():
            self.assertTrue(INVENTORY.filter_matches(expression, *case), (tool, case))
        for binary, name in INVENTORY.SANITIZER_PLAIN_ONLY | INVENTORY.KECCAK_GKR_CUDA:
            case = binary, name
            self.assertIn(case, INVENTORY.REQUIRED["cuda"])
            for tool, expression in tool_filters.items():
                mode = f"bounded-cuda-{tool}"
                self.assertNotIn(case, INVENTORY.REQUIRED[mode])
                self.assertFalse(INVENTORY.filter_matches(expression, *case), case)
            self.assertFalse(selected(cuda_terms, binary, name + "_at_large_cycle_count"))
        # Trace expansion: the bounded parity case runs under every tool; the session proof stays plain-only.
        self.assertEqual(len(INVENTORY.TRACE_EXPANSION_BOUNDED_CUDA), 2)
        for expansion in INVENTORY.TRACE_EXPANSION_BOUNDED_CUDA:
            for mode in ("cuda", "bounded-cuda", *("bounded-cuda-" + tool for tool in INVENTORY.SANITIZERS)):
                self.assertIn(expansion, INVENTORY.REQUIRED[mode])
            self.assertTrue(selected(cuda_terms, *expansion), expansion)
            without_expansion = [term for term in cuda_terms if not selected([term], *expansion)]
            with self.subTest(missing_expansion=expansion), \
                    self.assertRaisesRegex(SystemExit, re.escape(expansion[1])):
                discover("bounded-cuda", without_expansion, cases[0][2])
        session = ("binary-jolt-cuda", "device::expand::tests::session_with_expansion_proves_the_cpu_bytes")
        self.assertIn(session, INVENTORY.REQUIRED["cuda"])
        self.assertNotIn(session, INVENTORY.REQUIRED["bounded-cuda"])
        self.assertFalse(selected(cuda_terms, *session))

    # keep: (b) a stale exclusion would hide a test once the Xgf128 port lands
    def test_no_e3e_test_remains_deferred(self):
        source = SCRIPT.parents[1] / "crates/binary-jolt-cuda/src"
        deferred = set()
        for path in source.rglob("*.rs"):
            text = path.read_text()
            if "E3e:" not in text:
                continue
            module = path.relative_to(source).with_suffix("").parts
            tokens = rust_tokens(text)
            values = [token.value for token in tokens]
            scopes = []
            for i, token in enumerate(tokens):
                if token.kind == "punctuation" and token.value == "{":
                    scopes.append(values[i - 1] if values[i - 2] == "mod" else None)
                elif token.kind == "punctuation" and token.value == "}":
                    scopes.pop()
                elif token.kind == "string" and token.value.startswith("E3e:") and (
                        values[i - 4:i] == ["#", "[", "ignore", "="]):
                    self.assertEqual(values[i + 1:i + 3], ["]", "fn"], path)
                    name = "::".join((*module, *filter(None, scopes), values[i + 3]))
                    deferred.add(("binary-jolt-cuda", name))
        self.assertFalse(deferred)

    # keep: (b) a stale selection must fail before building the native archives
    def test_runner_selection_modes_resolve(self):
        script = RUNNER.read_text()
        modes = set(re.findall(r'"\$inventory" selection "?([^"\s)]+)', script))
        archives = re.search(r'for archive in ([^;]+); do\s+selection=', script)
        self.assertIsNotNone(archives)
        modes.remove("pipeline-$archive")
        modes.update("pipeline-" + archive for archive in archives[1].split())
        self.assertEqual(modes, {"native-cuda", "recursion", *INVENTORY.HOSTED_REQUIRED})
        for mode in modes:
            with self.subTest(mode=mode):
                self.assertTrue(INVENTORY.selection(mode))

    # keep: (b) all native cases run in the plain archive, including those with bounded sanitizer twins
    def test_native_cuda_selects_all_ignored_cases(self):
        script = RUNNER.read_text()
        selection = '-E "$(python3 "$inventory" selection native-cuda)"'
        self.assertIn('list_archive cuda "$scratch/cuda-list.json" only ' + selection, script)
        self.assertIn('run_checked cuda native-cuda "$scratch/native.toml" cuda ' + selection, script)
        self.assertEqual(INVENTORY.selection("native-cuda"), "all()")
        cases = INVENTORY.KECCAK_RESIDENT_BOUNDED
        self.assertEqual(len(cases), 18)
        for mode in ("cuda", "bounded-cuda", *INVENTORY.BOUNDED_TOOL_MODES):
            self.assertLessEqual(cases, INVENTORY.REQUIRED[mode])
        names = sorted(name for _, name in cases)
        listing = self.listing(names, binary="binary-jolt-cuda")
        discovered = INVENTORY.discover(listing, cases)
        results = [f'<testcase classname="{binary}" name="{name}"/>' for binary, name in sorted(cases)]
        self.assertEqual(INVENTORY.executed(discovered, self.report("".join(results)))["executed"], len(cases))
        with self.assertRaises(SystemExit):
            INVENTORY.executed(discovered, self.report("".join(results[:-1])))
        with self.assertRaises(SystemExit):
            INVENTORY.discover(self.listing(names[:-1], binary="binary-jolt-cuda"), cases)

    def test_native_modes_require_all_lanes(self):
        modes = {}
        for mode in ("cuda", "bounded-cuda", *INVENTORY.BOUNDED_TOOL_MODES):
            suites = modes[mode] = {}
            for binary, name in sorted(INVENTORY.REQUIRED[mode]):
                suites.setdefault(binary, []).append(name)
        for mode, suites in modes.items():
            with self.subTest(mode=mode):
                path = self.root / "native-list.json"
                listing = {"rust-suites": {
                    binary: {"testcases": {
                        name: {"ignored": True, "filter-match": {"status": "matches"}}
                        for name in names
                    }} for binary, names in suites.items()
                }}
                path.write_text(json.dumps(listing))
                command = [sys.executable, str(SCRIPT), "discover", str(path), mode]
                accepted = subprocess.run(command, capture_output=True, text=True, check=False)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                count = sum(len(names) for names in suites.values())
                self.assertEqual(json.loads(accepted.stdout)["discovered"], count)
                for binary, names in suites.items():
                    for missing in names:
                        with self.subTest(binary=binary, missing=missing):
                            case = listing["rust-suites"][binary]["testcases"].pop(missing)
                            path.write_text(json.dumps(listing))
                            refused = subprocess.run(command, capture_output=True, text=True, check=False)
                            self.assertNotEqual(refused.returncode, 0)
                            listing["rust-suites"]["wrong-binary"] = {"testcases": {missing: case}}
                            path.write_text(json.dumps(listing))
                            wrong_binary = subprocess.run(command, capture_output=True, text=True, check=False)
                            self.assertNotEqual(wrong_binary.returncode, 0)
                            del listing["rust-suites"]["wrong-binary"]
                            listing["rust-suites"][binary]["testcases"][missing] = case

    def test_hosted_package_modes(self):
        self.assertEqual(set(INVENTORY.HOSTED_REQUIRED),
                         {"hosted-pipeline-prover", "pipeline-prover", "pipeline-pcs",
                          "pipeline-kernels", "pipeline-trace"})

    def test_default_benchmark_requires_automatic_program_proving(self):
        run = dict(kind="run", route="auto", log_t=25, geometry="fixed20", cpu_oracle_skipped=True)
        path = self.root / "default-runs.jsonl"
        path.write_text(json.dumps(run) + "\n")
        self.assertEqual(INVENTORY.benchmark_default(path)["cells"], 1)
        for field, value in (("route", "cpu"), ("log_t", 22), ("geometry", "unknown"),
                             ("cpu_oracle_skipped", False)):
            path.write_text(json.dumps(dict(run, **{field: value})) + "\n")
            with self.subTest(field=field), self.assertRaises(SystemExit):
                INVENTORY.benchmark_default(path)

    def test_default_proofs_require_verification_expected_output_and_digest(self):
        proofs = [dict(kind="device_trace_proof", route="device", log_t=25, geometry="fixed20",
                       session=0, proof=index, verified=True, expected_public_output_matches=True,
                       proof_bytes=42, proof_sha256="a" * 64) for index in range(2)]
        path = self.root / "proofs.jsonl"
        path.write_text("".join(json.dumps(proof) + "\n" for proof in proofs))
        self.assertEqual(INVENTORY.default_route_records(path), dict(proofs=2, status="passed"))
        for field, value in (("verified", False), ("expected_public_output_matches", False),
                             ("proof_bytes", 0), ("proof_sha256", "invalid"), ("route", "composed")):
            invalid = [dict(proofs[0], **{field: value}), proofs[1]]
            path.write_text("".join(json.dumps(proof) + "\n" for proof in invalid))
            with self.subTest(field=field), self.assertRaises(SystemExit):
                INVENTORY.default_route_records(path)

    def test_pipeline_inventory_selects_every_nonignored_receipt_accounting_and_host_work_case(self):
        binaries = {
            "binary-jolt-prover": (
                "plane::replay::tests::replay_emits_immutable_rows_with_successor_and_segment_boundary_pcs",
                "plane::replay::tests::replay_destination_failure_stops_before_later_semantic_fault",
                "plane::replay::tests::fact_sheet_tests::wide_replay_writes_one_sheet_and_refuses_extra_sheet_buffers",
            ),
            "binary-jolt-prover::pipeline_metrics": (
                "serialization_terminal_preserves_execution_and_rejects_empty_or_invalid_bytes",
                "serializer_error_disposes_host_result_and_keeps_its_typed_cause",
                "setup_before_trace_is_inside_pipeline_and_pretrace_refusal_has_no_proof",
                "failure_receipt_escapes_transport_strings",
                "common_intervals_preserve_historical_clock_and_observed_work",
            ),
            "binary-jolt-prover::host_cpu_time": (
                "rusage_raw_samples_preserve_user_system_and_negative_errors",
                "top_level_stage_cpu_never_adds_nested_span_cpu",
                "overlapping_process_intervals_are_unavailable",
                "process_rusage_includes_worker_cpu",
            ),
            "binary-jolt-prover::host_work": (
                "fixed20_inventory_preserves_trace_and_residual_payload_contracts",
                "proof_only_inventory_excludes_fixture_passes_from_measured_interval",
            ),
        }
        binaries['binary-jolt-prover'] = binaries.get('binary-jolt-prover', ()) + (
            'plane::replay::incremental::state_tests::incremental_replay_updates_register_and_ram_xor_state_from_literal_facts',
            'plane::replay::incremental::tests::incremental_replay_emits_literal_successors_digits_bits_and_final_state',
            'plane::replay::incremental::tests::incremental_replay_faults_and_callback_unwinds_close_the_builder',
            'plane::replay::incremental::tests::incremental_replay_refuses_early_finish_and_unsupported_geometry',
        )
        binaries['binary-jolt-prover::proof_golden'] = binaries.get('binary-jolt-prover::proof_golden', ()) + (
            'ingress::pipeline_trace_incremental_production_proofs_match_cpu_for_public_and_committed_programs',
            'ingress::pipeline_trace_production_workload_has_literal_public_outputs_and_reuses_input_7_8_7',
        )
        binaries["binary-jolt-prover::host_work"] += ("host_work::tests::pipeline_trace_pinned_inventory_keeps_residual_mirrors_and_zero_second_replay",)
        required = {(binary, name) for binary, names in binaries.items() for name in names}
        hosted = {case for case in required if case[0] in ("binary-jolt-prover", BINARY)}
        self.assertEqual(INVENTORY.HOSTED_REQUIRED["hosted-pipeline-prover"], hosted)
        required -= hosted
        self.assertEqual(INVENTORY.HOSTED_REQUIRED["pipeline-prover"], required)
        binaries = {binary: names for binary, names in binaries.items()
                    if binary not in ("binary-jolt-prover", BINARY)}
        listing = {"rust-suites": {
            binary: {"testcases": {
                name: dict(ignored=False, **{"filter-match": dict(status="matches")})
                for name in names
            }} for binary, names in binaries.items()
        }}
        path = self.root / "pipeline-tests.json"
        path.write_text(json.dumps(listing))
        command = [sys.executable, str(SCRIPT), "discover", str(path), "pipeline-prover"]
        accepted = subprocess.run(command, check=False, capture_output=True, text=True)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertEqual(json.loads(accepted.stdout)["discovered"], 12)
        for binary, name in required:
            case = listing["rust-suites"][binary]["testcases"].pop(name)
            path.write_text(json.dumps(listing))
            with self.subTest(binary=binary, name=name), self.assertRaises(SystemExit):
                INVENTORY.discover(path, required, ignored=False)
            listing["rust-suites"][binary]["testcases"][name] = dict(case, ignored=True)
            path.write_text(json.dumps(listing))
            with self.assertRaises(SystemExit):
                INVENTORY.discover(path, required, ignored=False)
            listing["rust-suites"][binary]["testcases"][name] = case

    def test_metadata_inventory_archives_pin_nonignored_canonical_oracles(self):
        for mode, expected in (("pipeline-pcs", 2), ("pipeline-kernels", 1), ("pipeline-trace", 7)):
            required = (INVENTORY.REQUIRED | INVENTORY.HOSTED_REQUIRED)[mode]
            self.assertEqual(len(required), expected)
            suites = {}
            for binary, name in required:
                suites.setdefault(binary, {"testcases": {}})["testcases"][name] = {"ignored": False, "filter-match": {"status": "matches"}}
            path = self.root / "metadata.json"
            path.write_text(json.dumps({"rust-suites": suites}))
            self.assertEqual(INVENTORY.discover(path, required, ignored=False)["discovered"], expected)
            binary, name = sorted(required)[0]
            del suites[binary]["testcases"][name]
            path.write_text(json.dumps({"rust-suites": suites}))
            with self.assertRaises(SystemExit):
                INVENTORY.discover(path, required, ignored=False)


    def test_grinding_host_modes_require_exact_nonignored_identities(self):
        modes = {
            "grinding-cuda": {
                "binary-jolt-cuda": (
                    "device::whir::nonce_search::tests::grind_plan_refuses_invalid_nonce_and_batch_geometry",
                    "device::whir::nonce_search::tests::grind_cursor_bound_includes_partial_batch_and_worker_exit_claims",
                ),
            },
            "grinding-pcs": {"binary-jolt-pcs": (
                "open::numeric::compatibility::terminal_opening_with_positions_search_matches_open_bytes_and_transcript",
                "open::tail_tests::closing_tail_uses_each_scheduled_grinding_site",
                "open::tests::opening_nonce_faults_have_exact_variants_and_wire_bounds",
            )},
        }
        for mode, binaries in modes.items():
            with self.subTest(mode=mode):
                path = self.root / "grinding-host.json"
                suites = {binary: {"testcases": {
                    name: {"ignored": False, "filter-match": {"status": "matches"}}
                    for name in names
                }} for binary, names in binaries.items()}
                path.write_text(json.dumps({"rust-suites": suites}))
                command = [sys.executable, str(SCRIPT), "discover", str(path), mode]
                accepted = subprocess.run(command, capture_output=True, text=True, check=False)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                self.assertEqual(json.loads(accepted.stdout)["discovered"],
                                 sum(len(names) for names in binaries.values()))
                for binary, names in binaries.items():
                    for name in names:
                        case = suites[binary]["testcases"].pop(name)
                        path.write_text(json.dumps({"rust-suites": suites}))
                        refused = subprocess.run(command, capture_output=True, text=True, check=False)
                        self.assertNotEqual(refused.returncode, 0)
                        suites[binary]["testcases"][name] = dict(case, ignored=True)
                        path.write_text(json.dumps({"rust-suites": suites}))
                        ignored = subprocess.run(command, capture_output=True, text=True, check=False)
                        self.assertNotEqual(ignored.returncode, 0)
                        suites[binary]["testcases"][name] = case

    def test_filtered_required_member_refuses_even_if_it_is_listed(self):
        path = self.listing()
        listing = json.loads(path.read_text())
        listing["rust-suites"][BINARY]["testcases"][NAMES[0]]["filter-match"] = {
            "status": "mismatch", "reason": "expression"
        }
        path.write_text(json.dumps(listing))
        with self.assertRaises(SystemExit):
            INVENTORY.discover(path, REQUIRED)

    def test_incomplete_duplicate_or_unexpected_execution_refuses(self):
        discovered = INVENTORY.discover(self.listing(), REQUIRED)
        for names in (NAMES[:2], NAMES + (NAMES[0],), NAMES + ("other_test",)):
            with self.subTest(names=names), self.assertRaises(SystemExit):
                INVENTORY.executed(discovered, self.report("".join(self.case(name) for name in names)))

    def test_skipped_failed_or_error_execution_refuses(self):
        discovered = INVENTORY.discover(self.listing(), REQUIRED)
        for result in ("<skipped/>", "<failure/>", "<error/>", "<flakyFailure/>"):
            with self.subTest(result=result), self.assertRaises(SystemExit):
                INVENTORY.executed(discovered, self.report(
                    self.case(NAMES[0], result) + "".join(self.case(name) for name in NAMES[1:])
                ))

    def test_failed_execution_records_its_count_and_status(self):
        discovered = self.root / "discovery.json"
        discovered.write_text(json.dumps(INVENTORY.discover(self.listing(), REQUIRED)))
        report = self.report(self.case(NAMES[0], "<skipped/>"))
        result = subprocess.run([sys.executable, str(SCRIPT), "executed", str(discovered), str(report)],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1)
        status = json.loads(result.stdout)
        self.assertEqual((status["discovered"], status["executed"], status["status"]), (3, 1, "failed"))

    def test_timed_out_execution_names_its_tests_and_ordinary_failure_stays_failed(self):
        discovered = self.root / "discovery.json"
        discovered.write_text(json.dumps(INVENTORY.discover(self.listing(), REQUIRED)))
        # Nextest 0.9.143 and 0.9.146 write a terminated test as an empty failure of this type.
        timeout = '<failure type="test timeout"/>'
        panic = '<failure message="panicked" type="test failure with exit code 101">panicked</failure>'
        for results, expected, hung in (
            ((timeout, ""), "timeout", [[BINARY, NAMES[0]]]),
            ((timeout, timeout), "timeout", [[BINARY, NAMES[0]], [BINARY, NAMES[1]]]),
            ((panic, ""), "failed", []),
            (("<error/>", ""), "failed", []),
        ):
            with self.subTest(results=results):
                report = self.report(self.case(NAMES[0], results[0]) + self.case(NAMES[1], results[1]))
                result = subprocess.run([sys.executable, str(SCRIPT), "executed", str(discovered), str(report)],
                                        capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 1)
                status = json.loads(result.stdout)
                self.assertEqual((status["executed"], status["status"], status["timed_out"]), (2, expected, hung))


if __name__ == "__main__":
    unittest.main()
