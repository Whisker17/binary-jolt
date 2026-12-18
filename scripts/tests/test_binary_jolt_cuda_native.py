"""Native package CLI failure reporting with stubbed tool and device processes."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import time
import xml.etree.ElementTree as ET

if __package__:
    from .cuda_inventory_support import tomllib
else:
    from cuda_inventory_support import tomllib


SCRIPTS = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("native_inventory", SCRIPTS / "binary-jolt-cuda-inventory.py")
INVENTORY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INVENTORY)
OPENING_SPEC = importlib.util.spec_from_file_location("opening_inventory", SCRIPTS / "binary-jolt-opening-inventory.py")
OPENING_INVENTORY = importlib.util.module_from_spec(OPENING_SPEC)
OPENING_SPEC.loader.exec_module(OPENING_INVENTORY)
TIMINGS_SPEC = importlib.util.spec_from_file_location("sanitizer_timings", SCRIPTS / "cuda_inventory/sanitizer_timings.py")
TIMINGS = importlib.util.module_from_spec(TIMINGS_SPEC)
TIMINGS_SPEC.loader.exec_module(TIMINGS)

STUB = r'''#!/usr/bin/env python3
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

root = Path(os.environ["NATIVE_FIXTURE_ROOT"])
args = sys.argv[1:]
command = Path(sys.argv[0]).name
if command == "git":
    if args == ["rev-parse", "HEAD"]:
        print("1" * 40)
    elif args[0] in {"rev-parse", "merge-base"}:
        print("0" * 40)
    elif args[0] == "diff":
        sys.stdout.buffer.write((root / "changed-paths").read_bytes())
    sys.exit(0)
if command == "uname":
    print("Linux" if args == ["-s"] else "x86_64")
    sys.exit(0)
if command == "nvcc":
    print("Cuda compilation tools, release 13.4, V13.4.0")
    sys.exit(0)
if command == "nvidia-smi":
    print(os.environ.get("NATIVE_FIXTURE_COMPUTE_CAP", "12.0") if "--query-gpu=compute_cap" in args else "GPU-fixture")
    sys.exit(0)
if command == "compute-sanitizer":
    print("fixture sanitizer")
    sys.exit(0)
if args == ["metadata", "--format-version=1", "--no-deps", "--offline", "--locked"]:
    print((root / "metadata.json").read_text(), end="")
    sys.exit(0)
if args == ["nextest", "--version"]:
    print("cargo-nextest fixture")
    sys.exit(0)

spec = importlib.util.spec_from_file_location("inventory", root / "checkout/scripts/binary-jolt-cuda-inventory.py")
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)
if "--extract-to" in args:
    metadata = Path(args[args.index("--extract-to") + 1]) / "target/nextest"
    (metadata / "libdirs/host").mkdir(parents=True)
    (metadata / "libdirs/target/0").mkdir(parents=True)
    # A transferred archive: the metadata names a builder toolchain this host does not have.
    builder = {"libdir": {"status": "available", "path": "/absent-builder-toolchain/lib"}}
    (metadata / "binaries-metadata.json").write_text(json.dumps(
        {"rust-build-meta": {"platforms": {"host": builder, "targets": [builder]}}}))
    with (root / "extracted.jsonl").open("a") as output:
        output.write(json.dumps(args) + "\n")
    sys.exit(0)
source = (args[args.index("--archive-file") + 1] if "--archive-file" in args
          else Path(args[args.index("--binaries-metadata") + 1]).parents[2])
archive = Path(source).name.removeprefix("extracted-").split(".", 1)[0]
if "--binaries-metadata" in args:
    platforms = json.loads(Path(args[args.index("--binaries-metadata") + 1]).read_text())["rust-build-meta"]["platforms"]
    if not all(Path(platform["libdir"]["path"]).is_dir() for platform in (platforms["host"], *platforms["targets"])):
        sys.exit(104)  # nextest cannot load libstd to list or run the test binaries
ignored_mode = args[args.index("--run-ignored") + 1]
ignored = ignored_mode == "only"
expression = args[args.index("-E") + 1] if "-E" in args else ""
mode = archive if ignored_mode in ("only", "all") else "pipeline-" + archive
if archive in {"pcs", "kernels", "trace"}:
    mode = "pipeline-" + archive
if archive == "cuda" and ignored and os.environ.get("NATIVE_SANITIZER"):
    mode = "bounded-cuda-" + os.environ["NATIVE_SANITIZER"]
cases = set((inventory.REQUIRED | inventory.HOSTED_REQUIRED)[mode])
if mode.startswith("bounded-cuda-"):
    candidates = inventory.REQUIRED["cuda"]
    cases = {case for case in candidates if inventory.filter_matches(expression, *case)}

if args[1] == "list" and ignored_mode == "all":
    spec = importlib.util.spec_from_file_location("opening_inventory", root / "checkout/scripts/binary-jolt-opening-inventory.py")
    opening = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(opening)
    package = "binary-jolt-" + archive
    assert package == opening.PACKAGE, package
    binary, expected = opening.expected_inventory()
    suite_id = package + "::" + binary
    suite = {"package-name": package, "binary-name": binary,
             "binary-id": suite_id, "status": "listed", "testcases": {
                 name: {"ignored": ignored, "filter-match": {"status": "matches"}}
                 for name, ignored in expected.items()}}
    print(json.dumps({"rust-suites": {suite_id: suite}}))
    sys.exit(0)

if args[1] == "list":
    if os.environ.get("NATIVE_FIXTURE_FAILURES") == "discovery":
        cases.add(("unexpected", "changed_since_build"))
    suites = {}
    for binary, name in sorted(cases):
        suites.setdefault(binary, {"testcases": {}})["testcases"][name] = {
            "ignored": ignored, "filter-match": {"status": "matches"}}
    print(json.dumps({"rust-suites": suites}))
    sys.exit(0)

config = Path(args[args.index("--config-file") + 1]).read_text()
report = Path(json.loads(re.search(r'\[profile.default.junit\]\npath = (.+)', config)[1]))
label = report.stem
with (root / "runs.jsonl").open("a") as output:
    output.write(json.dumps({"label": label, "args": args, "config": config}) + "\n")
failure_mode = os.environ.get("NATIVE_FIXTURE_FAILURES")
if failure_mode == "sanitizer" and label == "racecheck-cuda":
    sys.exit(86)
failures = failure_mode == "execution"
if "NATIVE_SANITIZER_LOG" in os.environ and not (failure_mode == "wrapper" and label == "initcheck-cuda"):
    from scripts.tests.cuda_inventory_sanitizers import fixture_invocation
    for index, (binary, name) in enumerate(sorted(cases)):
        fixture_invocation(os.environ["NATIVE_SANITIZER_LOG"], [binary, name], os.environ["NATIVE_SANITIZER"], pid=100 + index)
if failure_mode == "missing-report" and label == "native-cuda":
    sys.exit(0)
wall_s = {"memcheck-cuda": "48.75", "racecheck-cuda": "100.25", "initcheck-cuda": "54", "synccheck-cuda": "55"}
xml = ET.Element("testsuites", time=wall_s.get(label, "1"))
suite = ET.SubElement(xml, "testsuite")
hung = failure_mode == "timeout" and label == "synccheck-cuda"
for index, (binary, name) in enumerate(sorted(cases)):
    if hung and index > 0:
        break
    case = ET.SubElement(suite, "testcase", classname=binary, name=name, time="0.125")
    if hung:
        ET.SubElement(case, "failure", type="test timeout")
    if failures and label == "native-cuda" and index in (0, len(cases) - 1):
        ET.SubElement(case, "failure", message="fixture failure")
ET.ElementTree(xml).write(report)
sys.exit(100 if (failures and label == "native-cuda") or hung else 0)
'''


class SanitizerTimings(unittest.TestCase):
    # keep: (b) absent and invalid times cannot qualify as zero-second runs.
    def test_rejects_missing_and_invalid_durations(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "racecheck-cuda.xml"
            for target in ("testsuites", "testcase"):
                for invalid in (None, "NaN", "inf", "-1", "bad"):
                    with self.subTest(target=target, invalid=invalid):
                        root = ET.Element("testsuites", time="120")
                        suite = ET.SubElement(root, "testsuite")
                        case = ET.SubElement(suite, "testcase", classname="fixture", name="test", time="2")
                        element = root if target == "testsuites" else case
                        if invalid is None:
                            del element.attrib["time"]
                        else:
                            element.set("time", invalid)
                        ET.ElementTree(root).write(report)
                        with self.assertRaisesRegex(ValueError, "duration"):
                            TIMINGS.tool_timings(report)

    # keep: (a) the four-tool budget applies only to a full serialized run.
    def test_budget_thresholds_and_qualification(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            scopes = dict.fromkeys(INVENTORY.SANITIZERS, "full")
            for racecheck, memcheck, expected in (
                (120, 60, []),
                (121, 59, ["racecheck 121.0 s > 120 s"]),
                (120, 61, ["serialized 301.0 s > 300 s"]),
                (121, 60, ["racecheck 121.0 s > 120 s", "serialized 301.0 s > 300 s"]),
            ):
                with self.subTest(racecheck=racecheck, memcheck=memcheck):
                    for tool, wall in zip(INVENTORY.SANITIZERS, (memcheck, racecheck, 60, 60)):
                        (results / f"{tool}-cuda.xml").write_text(f'<testsuites time="{wall}"/>')
                    summary = TIMINGS.summarize(results, scopes, 1)
                    self.assertTrue(summary["budget_evaluated"])
                    self.assertEqual(summary["over_budget"], expected)
            for selection, limit in ((scopes, 2), (dict(scopes, racecheck="changed"), 1), ({"racecheck": "full"}, 1)):
                with self.subTest(selection=selection, limit=limit):
                    summary = TIMINGS.summarize(results, selection, limit)
                    self.assertFalse(summary["budget_evaluated"])
                    self.assertEqual(summary["over_budget"], [])


class NativeFailureReporting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata = subprocess.check_output(
            ["cargo", "metadata", "--format-version=1", "--no-deps", "--offline", "--locked"],
            cwd=SCRIPTS.parent,
        )

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "metadata.json").write_bytes(self.metadata)
        checkout = self.root / "checkout"
        (checkout / "scripts").mkdir(parents=True)
        (checkout / ".config").mkdir()
        (checkout / ".github/workflows").mkdir(parents=True)
        shutil.copy2(SCRIPTS.parent / ".github/workflows/binary-jolt-cuda.yml",
                     checkout / ".github/workflows/binary-jolt-cuda.yml")
        for name in ("binary-jolt-cuda-native.sh", "binary-jolt-cuda-inventory.py",
                     "binary_jolt_cuda_coverage.py", "binary_jolt_cuda_sanitizers.py",
                     "binary_jolt_cuda_process.py", "binary-jolt-opening-inventory.py",
                     "binary_jolt_format.py", "rust_tokens.py"):
            shutil.copy2(SCRIPTS / name, checkout / "scripts" / name)
        shutil.copytree(SCRIPTS / "cuda_inventory", checkout / "scripts/cuda_inventory")
        epoch = Path("crates/binary-jolt-verifier/src/format.rs")
        (checkout / epoch).parent.mkdir(parents=True)
        shutil.copy2(SCRIPTS.parent / epoch, checkout / epoch)
        shutil.copy2(SCRIPTS.parent / ".config/nextest.toml", checkout / ".config/nextest.toml")
        self.script = checkout / "scripts/binary-jolt-cuda-native.sh"
        tools = self.root / "tools"
        tools.mkdir()
        for name in ("git", "uname", "cargo", "nvidia-smi", "compute-sanitizer", "nvcc"):
            path = tools / name
            path.write_text(STUB.replace("#!/usr/bin/env python3", "#!" + sys.executable, 1))
            path.chmod(0o755)
        self.environment = dict(os.environ, NATIVE_FIXTURE_ROOT=str(self.root),
                                CUDA_HOME=str(self.root), PATH=str(tools) + os.pathsep + os.environ["PATH"],
                                PYTHONPATH=str(SCRIPTS.parent))
        (self.root / "bin").mkdir()
        (self.root / "bin/nvcc").symlink_to(tools / "nvcc")
        for name in ("NATIVE_SANITIZER", "NATIVE_SANITIZER_LOG", "NATIVE_FIXTURE_FAILURES",
                     "NATIVE_FIXTURE_COMPUTE_CAP", "NATIVE_TEST_THREADS",
                     "NATIVE_SANITIZER_THREADS", "NATIVE_SANITIZERS",
                     "NATIVE_SANITIZER_MAX_PARALLEL_TOOLS", "NATIVE_SANITIZER_SCOPE",
                     "NATIVE_SANITIZER_SCOPE_BASE", "NATIVE_SANITIZER_SCOPE_FILE"):
            self.environment.pop(name, None)
        self.out = self.root / "package"
        self.out.mkdir()
        for name in ("cuda.tar.zst", "recursion.tar.zst", "prover.tar.zst", "pcs.tar.zst", "kernels.tar.zst", "trace.tar.zst",
                     "inventory-tests.log", "binary-jolt-cuda-smoke.sh"):
            (self.out / name).write_text("fixture\n")
        for mode in ("cuda", "recursion", "pipeline-prover", "pipeline-pcs", "pipeline-kernels", "pipeline-trace",
                     "hosted-pipeline-prover"):
            cases = sorted((INVENTORY.REQUIRED | INVENTORY.HOSTED_REQUIRED)[mode])
            (self.out / f"{mode}-discovery.json").write_text(
                json.dumps(dict(discovered=len(cases), identities=cases), indent=2) + "\n")
        opening = self.root / "opening"
        opening.mkdir()
        listing = opening / "cuda-discovery.json"
        result = subprocess.run(
            [str(tools / "cargo"), "nextest", "list", "--archive-file", str(self.out / "cuda.tar.zst"),
             "--run-ignored", "all"], env=self.environment,
            text=True, capture_output=True, check=True)
        listing.write_text(result.stdout)
        archives = {"cuda.tar.zst": OPENING_INVENTORY.discover(listing)}
        (self.out / "opening-discovery.json").write_text(json.dumps({
            "schema": 1, "inventory": "cuda-opening", "archives": archives,
        }, indent=2) + "\n")
        artifacts = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in self.out.iterdir()}
        self.assertEqual(sorted(artifacts), sorted(INVENTORY.PACKAGE_ARTIFACTS))
        manifest = dict(INVENTORY.digest_contract("sha3"), schema=7, commit="1" * 40,
                        toolkit="release 13.4,", rustc="fixture",
                        nextest="fixture", target="x86_64-unknown-linux-gnu", profiles=dict(test_archives="ci"), locked=True,
                        artifacts=artifacts,
                        rustflags_environment={name: None for name in (
                            "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS",
                            "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS")})
        (self.out / "manifest.json").write_text(json.dumps(manifest))

    def test_digest_identity_mismatch_refuses_before_execution(self):
        path = self.out / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["digest"] = "keccak"
        path.write_text(json.dumps(manifest))
        result = self.run_native()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("manifest digest or protocol identity mismatch", result.stderr)
        self.assertFalse((self.root / "runs.jsonl").exists())

    # keep: (d) native qualification requires the current package epoch before execution
    def test_cross_epoch_package_refuses_before_execution(self):
        path = self.out / "manifest.json"
        manifest = json.loads(path.read_text())
        current = manifest.pop("format_epoch")
        for epoch in (None, current ^ 0x01000000):
            with self.subTest(epoch=epoch):
                if epoch is not None:
                    manifest["format_epoch"] = epoch
                path.write_text(json.dumps(manifest))
                result = self.run_native()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("manifest digest or protocol identity mismatch", result.stderr)
                self.assertFalse((self.root / "runs.jsonl").exists())

    def test_unsupported_digest_refuses_before_tools(self):
        for digest in ("keccak", "other"):
            with self.subTest(digest=digest):
                self.environment["BINARY_JOLT_DIGEST"] = digest
                result = self.run_native()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("CUDA qualification fixtures require BINARY_JOLT_DIGEST=sha3", result.stderr)
                self.assertFalse((self.root / "runs.jsonl").exists())

    def test_wrong_schema_profile_or_artifact_set_refuses_before_execution(self):
        path = self.out / "manifest.json"
        manifest = json.loads(path.read_text())
        artifacts = manifest["artifacts"]
        cases = [(dict(manifest, schema=6), "manifest schema or checkout commit mismatch")]
        # A schema 6 package with its cuda_outer benchmark is no longer a valid package.
        for profiles in (dict(test_archives="release"), dict(test_archives="ci", cuda_outer="release"),
                         dict(test_archives="ci", cuda_outer=None)):
            cases.append((dict(manifest, profiles=profiles), "invalid package build profile contract"))
        missing = {name: digest for name, digest in artifacts.items() if name != "prover.tar.zst"}
        extra = dict(artifacts, cuda_outer=artifacts["cuda.tar.zst"])
        for changed in (missing, extra):
            cases.append((dict(manifest, artifacts=changed), "manifest must contain exactly"))
        for changed, message in cases:
            with self.subTest(message=message, manifest={key: changed[key] for key in ("schema", "profiles")}):
                path.write_text(json.dumps(changed))
                result = self.run_native()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse((self.root / "extracted.jsonl").exists() or self.runs() or list(self.out.glob("results-*")))

    def test_serial_override_and_invalid_thread_count(self):
        self.environment["NATIVE_TEST_THREADS"] = "1"
        self.environment["NATIVE_SANITIZER_THREADS"] = "1"
        result = self.run_native()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(all(run["args"][run["args"].index("--test-threads") + 1] == "1"
                            for run in self.runs()))
        for invalid in ("0", "-1", "four"):
            self.environment["NATIVE_TEST_THREADS"] = invalid
            result = self.run_native()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("NATIVE_TEST_THREADS must be a positive integer", result.stderr)

    def run_native(self, failures="", *, options=()):
        environment = dict(self.environment, NATIVE_FIXTURE_FAILURES=failures)
        return subprocess.run(["bash", str(self.script), "run", str(self.out), *options], env=environment,
                              text=True, capture_output=True, check=False)

    def runs(self):
        path = self.root / "runs.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_plain_failure_keeps_evidence_and_stops_before_sanitizers(self):
        result = self.run_native("execution")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([run["label"] for run in self.runs()], ["native-cuda"])
        self.assertIn("--no-fail-fast", self.runs()[0]["args"])
        evidence = next(self.out.glob("results-*"))
        status = json.loads((evidence / "native-cuda-status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["nextest_exit"], 100)
        self.assertEqual(status["executed"], status["discovered"])
        self.assertEqual(status["timed_out"], [])
        self.assertFalse(list(evidence.glob("*-wrapper.log")))
        self.assertIn("plain suite native-cuda failed", result.stderr)
        self.assertNotIn("Native CUDA gate passed:", result.stdout)

    def test_plain_missing_junit_stops_before_sanitizers(self):
        result = self.run_native("missing-report")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([run["label"] for run in self.runs()], ["native-cuda"])
        evidence = next(self.out.glob("results-*"))
        status = json.loads((evidence / "native-cuda-status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["nextest_exit"], 0)
        self.assertFalse(list(evidence.glob("*-wrapper.log")))
        self.assertIn("plain suite native-cuda failed", result.stderr)
        self.assertNotIn("Native CUDA gate passed:", result.stdout)

    def test_success_requires_complete_junit_and_all_wrapper_evidence(self):
        result = self.run_native()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Native CUDA gate passed:", result.stdout)
        self.assertEqual([run["label"] for run in self.runs()][:2], ["native-cuda", "native-recursion"])
        self.assertEqual(sorted(run["label"] for run in self.runs()[2:]),
                         sorted(tool + suite for tool in INVENTORY.SANITIZERS for suite in ("-cuda", "-recursion")))
        args = self.runs()[0]["args"]
        archive = args[args.index("--binaries-metadata") + 1]
        self.assertEqual(Path(archive).parents[2].name, "extracted-cuda")
        extractions = [json.loads(line) for line in (self.root / "extracted.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(Path(args[args.index("--archive-file") + 1]).name for args in extractions),
                         ["cuda.tar.zst", "recursion.tar.zst"])
        self.assertIn("sanitizers: memcheck racecheck initcheck synccheck; skipped: none", result.stdout)
        for run in self.runs():
            self.assertIn("--no-fail-fast", run["args"])
            for flag in ("--no-capture", "--fail-fast", "--archive-file"):
                self.assertNotIn(flag, run["args"])
            threads = run["args"][run["args"].index("--test-threads") + 1]
            self.assertEqual(threads, "4")
        plain_cuda = next(run["args"] for run in self.runs() if run["label"] == "native-cuda")
        self.assertEqual(plain_cuda[plain_cuda.index("--run-ignored") + 1], "only")
        plain_filters = [value for flag, value in zip(plain_cuda, plain_cuda[1:])
                         if flag in ("-E", "--filterset") and value != "all()"]
        for expression in plain_filters:
            for case in INVENTORY.REQUIRED["cuda"]:
                self.assertTrue(INVENTORY.filter_matches(expression, *case), case)
        evidence = next(self.out.glob("results-*"))
        device_manifest = json.loads((evidence / "manifest.json").read_text())
        self.assertEqual((device_manifest["compute_cap"], device_manifest["sass_arch"]), ("12.0", "sm_120"))
        statuses = [json.loads(path.read_text())["status"] for path in evidence.glob("*-status.json")]
        self.assertEqual(statuses, ["passed"] * 10)
        self.assertEqual(json.loads((evidence / "sanitizer-scope.json").read_text()), {"scope": "full"})
        timings = json.loads((evidence / "sanitizer-timings.json").read_text())
        self.assertEqual((timings["scope"], timings["scheduling"], timings["max_parallel_tools"]),
                         ("full", "serialized", 1))
        self.assertEqual({tool: timing["wall_s"] for tool, timing in timings["tools"].items()},
                         dict(memcheck=48.75, racecheck=100.25, initcheck=54.0, synccheck=55.0))
        self.assertEqual(timings["tool_wall_sum_s"], 258.0)
        self.assertTrue(timings["budget_evaluated"])
        self.assertEqual(timings["over_budget"], [])
        for tool, timing in timings["tools"].items():
            status = json.loads((evidence / f"{tool}-cuda-status.json").read_text())
            self.assertEqual(timing["cases"], status["executed"])
            self.assertEqual(timing["case_sum_s"], timing["cases"] * 0.125)

    def test_selectable_sanitizers_and_invalid_options(self):
        self.environment["NATIVE_SANITIZERS"] = "racecheck,memcheck"
        self.environment["NATIVE_SANITIZER_MAX_PARALLEL_TOOLS"] = "2"
        self.environment["NATIVE_SANITIZER_THREADS"] = "3"
        result = self.run_native()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        labels = {run["label"] for run in self.runs()}
        self.assertEqual(labels, {"native-cuda", "native-recursion", "racecheck-cuda", "racecheck-recursion",
                                  "memcheck-cuda", "memcheck-recursion"})
        self.assertIn("Native CUDA gate passed:", result.stdout)
        self.assertIn("skipped: initcheck synccheck", result.stdout)
        evidence = next(self.out.glob("results-*"))
        timings = json.loads((evidence / "sanitizer-timings.json").read_text())
        self.assertEqual((timings["scope"], timings["scheduling"], timings["max_parallel_tools"]),
                         ("full", "parallel", 2))
        self.assertEqual(timings["tool_wall_sum_s"], 149.0)
        self.assertFalse(timings["budget_evaluated"])
        for run in self.runs():
            if not run["label"].startswith("native-"):
                self.assertEqual(run["args"][run["args"].index("--test-threads") + 1], "3")
        for name, values in (("NATIVE_SANITIZER_THREADS", ("0", "-1", "two")),
                             ("NATIVE_SANITIZER_MAX_PARALLEL_TOOLS", ("", "0", "-1", "two")),
                             ("NATIVE_SANITIZERS", ("", "racecheck racecheck", "absent"))):
            original = self.environment[name]
            for value in values:
                self.environment[name] = value
                result = self.run_native()
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(name, result.stderr)
            self.environment[name] = original

    # keep: (a) changed scope narrows each selected sanitizer and leaves plain discovery exhaustive.
    def test_changed_scope_is_applied_only_to_sanitizers(self):
        changed = "crates/binary-jolt-cuda/cuda/keccak_gkr/device.cu"
        (self.root / "changed-paths").write_bytes(changed.encode() + b"\0")
        self.environment.update(NATIVE_SANITIZER_SCOPE="changed", NATIVE_SANITIZER_SCOPE_BASE="fixture-base",
                                NATIVE_SANITIZERS="memcheck,racecheck")
        result = self.run_native()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        evidence = next(self.out.glob("results-*"))
        plan = json.loads((evidence / "sanitizer-scope.json").read_text())
        self.assertEqual((plan["scope"], plan["paths"]), ("changed", [changed]))
        timings = json.loads((evidence / "sanitizer-timings.json").read_text())
        self.assertEqual((timings["scope"], timings["scheduling"]), ("changed", "serialized"))
        self.assertFalse(timings["budget_evaluated"])
        plain = json.loads((evidence / "native-cuda-discovery.json").read_text())
        self.assertEqual({tuple(case) for case in plain["identities"]}, INVENTORY.REQUIRED["cuda"])
        for tool in ("memcheck", "racecheck"):
            record = json.loads((evidence / f"{tool}-cuda-status.json").read_text())
            self.assertEqual(record["status"], "passed")
            self.assertEqual({name for _, name in record["identities"]}, {
                "keccak_gkr::tests::cuda_gkr_matches_cpu_bounded_sanitizer",
                "keccak_gkr::tests::cuda_witness_openings_sanitizer",
                *(name for _, name in INVENTORY.KECCAK_RESIDENT_BOUNDED),
            })

    # keep: (b) grinding header changes exercise the device scheduler under all four tools.
    def test_cli_changed_scope_keeps_scheduler_consumers_of_grind(self):
        changed = "crates/binary-jolt-cuda/cuda/whir/grind.cuh"
        (self.root / "changed-paths").write_bytes(changed.encode() + b"\0")
        self.environment.update(NATIVE_SANITIZER_SCOPE="full", NATIVE_SANITIZER_SCOPE_BASE="env-base")
        result = self.run_native(options=("--sanitizer-scope", "changed", "--scope-base", "cli-base"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        evidence = next(self.out.glob("results-*"))
        plan = json.loads((evidence / "sanitizer-scope.json").read_text())
        self.assertEqual((plan["scope"], plan["base"], plan["unmapped"]), ("full", "cli-base", [changed]))
        timings = json.loads((evidence / "sanitizer-timings.json").read_text())
        self.assertEqual(timings["scope"], "full")
        self.assertTrue(timings["budget_evaluated"])
        slots = ["binary-jolt-cuda", "device::schedule::router_slots::tests::device::device_job_matches_the_cpu_prover"]
        for tool in INVENTORY.SANITIZERS:
            with self.subTest(tool=tool):
                record = json.loads((evidence / f"{tool}-cuda-status.json").read_text())
                self.assertEqual(record["status"], "passed")
                self.assertIn(slots, record["identities"])

    # keep: (a) malformed scope options fail before test execution.
    def test_malformed_scope_options_fail(self):
        for options, error in (
            (("--sanitizer-scope",), "--sanitizer-scope requires a value"),
            (("--scope-base", "--sanitizer-scope", "changed"), "--scope-base requires a value"),
            (("--sanitizer-scope", "other"), "must be full or changed"),
            (("--sanitizer-scope", "changed"), "--scope-base (NATIVE_SANITIZER_SCOPE_BASE) is required"),
            (("--scope-bas", "cli-base"), "unknown option: --scope-bas"),
        ):
            with self.subTest(options=options):
                result = self.run_native(options=options)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(error, result.stderr)
        self.assertEqual(self.runs(), [])

    def test_sanitizer_failure_names_tool_and_keeps_its_evidence(self):
        result = self.run_native("sanitizer")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("sanitizer racecheck failed", result.stderr)
        self.assertIn("racecheck-cuda", {run["label"] for run in self.runs()})
        evidence = next(self.out.glob("results-*"))
        status = json.loads((evidence / "racecheck-cuda-status.json").read_text())
        self.assertEqual((status["status"], status["nextest_exit"]), ("failed", 86))
        self.assertNotIn("Native CUDA gate passed:", result.stdout)

    def test_only_sanitizer_runs_get_the_hang_timeout(self):
        result = self.run_native()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # The repository profile carries its own per-test slow-timeout overrides. Every run
        # config embeds that profile, so only the runner's additions are counted here.
        base = (SCRIPTS.parent / ".config/nextest.toml").read_text()
        base_overrides = tomllib.loads(base)["profile"]["default"].get("overrides", [])
        labels = set()
        for run in self.runs():
            plain = run["label"].startswith("native-")
            labels.add(plain)
            with self.subTest(label=run["label"]):
                self.assertIn(base, run["config"])
                profile = tomllib.loads(run["config"])["profile"]["default"]
                self.assertEqual(run["config"].count("slow-timeout") - base.count("slow-timeout"),
                                 0 if plain else 1)
                bound = {"period": "120s", "terminate-after": 6} if run["label"].startswith("synccheck-") else None
                self.assertEqual(profile.get("slow-timeout"), None if plain else bound or {"period": "120s", "terminate-after": 10})
                overrides = [o for o in profile.get("overrides", [])
                             if "slow-timeout" in o and o not in base_overrides]
                self.assertEqual(overrides, [])
        self.assertEqual(labels, {True, False})

    def test_sanitizer_timeout_is_recorded_apart_from_failure(self):
        result = self.run_native("timeout")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("sanitizer synccheck failed", result.stderr)
        self.assertNotIn("Native CUDA gate passed:", result.stdout)
        evidence = next(self.out.glob("results-*"))
        status = json.loads((evidence / "synccheck-cuda-status.json").read_text())
        self.assertEqual(status["status"], "timeout")
        self.assertEqual(status["nextest_exit"], 100)
        self.assertEqual(status["timed_out"], [sorted(map(list, status["identities"]))[0]])
        self.assertEqual(status["executed"], 1)
        self.assertEqual(json.loads((evidence / "native-cuda-status.json").read_text())["status"], "passed")

    def test_wrapper_evidence_is_required_for_each_tool(self):
        result = self.run_native("wrapper")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("sanitizer initcheck failed", result.stderr)
        self.assertIn("wrapper did not execute", result.stderr)
        self.assertNotIn("Native CUDA gate passed:", result.stdout)

    def test_changed_discovery_stops_before_execution(self):
        result = self.run_native("discovery")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.runs(), [])
        self.assertIn("archive discovery differs from build inventory", result.stderr)

    # keep: (a) seccomp inherited-tracing BPF supports x86_64 and aarch64 and rejects other arches.
    def test_inherited_tracing_filter_arches(self):
        import errno
        from scripts import binary_jolt_cuda_process as process
        enosys = 0x00050000 | errno.ENOSYS
        x86, arm = process.inherited_tracing_filter("x86_64"), process.inherited_tracing_filter("aarch64")
        self.assertEqual((len(x86), x86[1], x86[4], x86[6:11]), (13, (0x15, 1, 0, 0xc000003e), (0x45, 0, 1, 0x40000000),
            ((0x15, 0, 1, 435), (0x06, 0, 0, enosys), (0x15, 0, 3, 56), (0x20, 0, 0, 16), (0x45, 0, 1, 0x00800000))))
        self.assertEqual((len(arm), arm[1], arm[4:9]), (11, (0x15, 1, 0, 0xc00000b7),
            ((0x15, 0, 1, 435), (0x06, 0, 0, enosys), (0x15, 0, 3, 220), (0x20, 0, 0, 16), (0x45, 0, 1, 0x00800000))))
        for bad in ("arm64", "riscv64", "i686"):
            with self.subTest(arch=bad), self.assertRaises(ValueError):
                process.inherited_tracing_filter(bad)

    # keep: (a) native qualification accepts qualified Blackwell caps and rejects others before execution.
    def test_compute_capability_allowlist_and_device_manifest(self):
        for cap, arch in (("10.0", "sm_100"), ("12.1", "sm_120")):
            before = set(self.out.glob("results-*"))
            self.environment["NATIVE_FIXTURE_COMPUTE_CAP"] = cap
            result = self.run_native()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            record = json.loads(((set(self.out.glob("results-*")) - before).pop() / "manifest.json").read_text())
            self.assertEqual((record["compute_cap"], record["sass_arch"]), (cap, arch))
        for cap in ("8.9", "9.0"):
            self.environment["NATIVE_FIXTURE_COMPUTE_CAP"] = cap
            result = self.run_native()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("sm_100, sm_120, or sm_121", result.stderr)


SMOKE_STUB = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

root = Path(os.environ["SMOKE_FIXTURE_ROOT"])
args = sys.argv[1:]
name = Path(sys.argv[0]).name
identity = ["binary-jolt-cuda", "bitz::tree::folded::tests::folded_leaf_stripes_match_cpu_with_separate_second_bank"]
if name == "git":
    if args == ["rev-parse", "HEAD"]:
        print("1" * 40)
    sys.exit(0)
if name == "uname":
    print("Linux")
    sys.exit(0)
if name == "nvidia-smi":
    print(os.environ.get("SMOKE_FIXTURE_COMPUTE_CAP", "12.0") if "--query-gpu=compute_cap" in args else "GPU-fixture")
    sys.exit(0)
if name == "cargo":
    if args[1] == "list":
        extracted = Path(args[args.index("--extract-to") + 1])
        binary = extracted / "target/binary_jolt_cuda-fixture"
        binary.parent.mkdir()
        binary.write_text("#!/bin/sh\nexit 0\n")
        binary.chmod(0o755)
        (extracted / "target/nextest").mkdir()
        for file in ("cargo-metadata.json", "binaries-metadata.json"):
            (extracted / "target/nextest" / file).write_text("{}")
        print(json.dumps({"rust-suites": {identity[0]: {"testcases": {
            identity[1]: {"ignored": True, "filter-match": {"status": "matches"}}}}}}))
        sys.exit(0)
    from scripts.tests.cuda_inventory_support import tomllib
    config = tomllib.loads(Path(args[args.index("--config-file") + 1]).read_text())
    report = Path(config["profile"]["default"]["junit"]["path"])
    report.write_text('<testsuites><testsuite><testcase classname="' + identity[0] +
                      '" name="' + identity[1] + '"/></testsuite></testsuites>')
    Path(os.environ["NATIVE_SANITIZER_LOG"]).write_text("nextest fixture\n")
    sys.exit(0)
mode = args[0]
if mode == "digest-contract":
    from binary_jolt_format import format_epoch
    contract = json.loads((root / "contract.json").read_text())
    contract["format_epoch"] = format_epoch(root / "checkout")
    print(json.dumps(contract))
    sys.exit(0)
with (root / "calls.jsonl").open("a") as output:
    output.write(json.dumps({"mode": mode, "tool": os.environ.get("NATIVE_SANITIZER"), "args": args}) + "\n")
if mode == "sanitized-test":
    if os.environ.get("SMOKE_FIXTURE_HANG") == os.environ["NATIVE_SANITIZER"]:
        child = subprocess.Popen([sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"], process_group=0)
        (root / "hung-child.pid").write_text(str(child.pid))
        time.sleep(30)
    index = Path(os.environ["NATIVE_SANITIZER_LOG"])
    manifest = index.with_suffix(".json")
    manifest.write_text(json.dumps({"processes": [{"executable": args[1]}, {"executable": args[4]}]}))
    index.write_text(str(manifest) + "\n")
    print("parent cuInit status: 0")
elif mode == "wrapped":
    if os.environ.get("SMOKE_FIXTURE_FAILURE") == os.environ["NATIVE_SANITIZER"]:
        sys.exit("fixture wrapper validation failed")
    assert Path(args[2]).is_file()
    print('{"wrapped": 1}')
elif mode == "executed":
    cases = ET.parse(args[2]).getroot().iter("testcase")
    assert [[case.attrib["classname"], case.attrib["name"]] for case in cases] == [identity]
    print('{"status": "passed", "executed": 1}')
else:
    sys.exit("unknown fixture mode")
'''


class NativeSmokeCheck(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.checkout = self.root / "checkout"
        scripts = self.checkout / "scripts"
        scripts.mkdir(parents=True)
        epoch = Path("crates/binary-jolt-verifier/src/format.rs")
        (self.checkout / epoch).parent.mkdir(parents=True)
        shutil.copy2(SCRIPTS.parent / epoch, self.checkout / epoch)
        for name in ("binary_jolt_format.py", "rust_tokens.py"):
            shutil.copy2(SCRIPTS / name, scripts / name)
        tools = self.root / "tools"
        tools.mkdir()
        stub = SMOKE_STUB.replace("#!/usr/bin/env python3", "#!" + sys.executable, 1)
        for name in ("git", "uname", "nvidia-smi", "cargo"):
            path = tools / name
            path.write_text(stub)
            path.chmod(0o755)
        (scripts / "binary-jolt-cuda-inventory.py").write_text(stub)
        self.kit = self.root / "kit"
        self.kit.mkdir()
        self.script = self.kit / "binary-jolt-cuda-smoke.sh"
        self.script.write_text((SCRIPTS / self.script.name).read_text())
        (self.kit / "cuda.tar.zst").write_text("fixture archive")
        contract = INVENTORY.digest_contract("sha3")
        (self.root / "contract.json").write_text(json.dumps(contract))
        self.manifest = dict(contract, commit="1" * 40, artifacts={})
        self.write_manifest()
        self.environment = dict(os.environ, SMOKE_FIXTURE_ROOT=str(self.root),
                                PATH=str(tools) + os.pathsep + os.environ["PATH"], CUDA_HOME=str(self.root),
                                PYTHONPATH=str(SCRIPTS.parent))
        for name in ("SMOKE_FIXTURE_HANG", "SMOKE_FIXTURE_FAILURE", "SMOKE_FIXTURE_COMPUTE_CAP"):
            self.environment.pop(name, None)

    def write_manifest(self):
        self.manifest["artifacts"] = {name: hashlib.sha256((self.kit / name).read_bytes()).hexdigest()
                                      for name in ("cuda.tar.zst", self.script.name)}
        (self.kit / "manifest.json").write_text(json.dumps(self.manifest))

    def run_smoke(self):
        return subprocess.run(["bash", str(self.script), str(self.kit)], cwd=self.checkout,
                              env=self.environment, text=True, capture_output=True, timeout=15)

    # keep: (d) smoke qualification rejects a missing or foreign epoch before invoking tools
    def test_smoke_rejects_missing_or_foreign_format_epoch(self):
        current = self.manifest.pop("format_epoch")
        for epoch in (None, current ^ 0x01000000):
            with self.subTest(epoch=epoch):
                if epoch is not None:
                    self.manifest["format_epoch"] = epoch
                self.write_manifest()
                result = self.run_smoke()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("manifest digest contract mismatch", result.stderr)
                self.assertFalse((self.root / "calls.jsonl").exists())

    def test_smoke_checks_parent_and_nextest_for_all_four_tools(self):
        result = self.run_smoke()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual([line.split()[:2] for line in lines],
                         [["PASS", tool] for tool in ("memcheck", "initcheck", "racecheck", "synccheck")])
        calls = [json.loads(line) for line in (self.root / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(sum(call["mode"] == "wrapped" for call in calls), 8)
        self.assertEqual(sum(call["mode"] == "executed" for call in calls), 4)
        self.assertEqual(len(list(self.kit.glob("smoke-*/extracted"))), 1)
        for status in self.kit.glob("smoke-*/*/status.json"):
            self.assertTrue(json.loads(status.read_text())["passed"])

    def test_smoke_validation_failure_is_retained_and_does_not_skip_other_tools(self):
        self.environment["SMOKE_FIXTURE_FAILURE"] = "initcheck"
        result = self.run_smoke()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual([line.split()[:2] for line in result.stdout.splitlines()],
                         [["PASS", "memcheck"], ["FAIL", "initcheck"], ["PASS", "racecheck"], ["PASS", "synccheck"]])
        evidence = next(self.kit.glob("smoke-*")) / "initcheck"
        self.assertIn("exited 1", (evidence / "failure.txt").read_text())
        self.assertFalse(json.loads((evidence / "status.json").read_text())["timed_out"])

    @unittest.skipUnless(sys.platform == "linux", "requires Linux /proc session cleanup")
    def test_smoke_timeout_kills_tool_and_continues_with_later_tools(self):
        self.script.write_text(self.script.read_text().replace("TOOL_TIMEOUT = 120", "TOOL_TIMEOUT = 1"))
        self.write_manifest()
        self.environment["SMOKE_FIXTURE_HANG"] = "racecheck"
        result = self.run_smoke()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual([line.split()[:2] for line in result.stdout.splitlines()],
                         [["PASS", "memcheck"], ["PASS", "initcheck"], ["FAIL", "racecheck"], ["PASS", "synccheck"]])
        evidence = next(self.kit.glob("smoke-*")) / "racecheck"
        status = json.loads((evidence / "status.json").read_text())
        self.assertTrue(status["timed_out"])
        self.assertEqual(status["exit"], -9)
        self.assertLess(status["wall_seconds"], 2)
        child = int((self.root / "hung-child.pid").read_text())
        child_stat = Path(f"/proc/{child}/stat")
        deadline = time.monotonic() + 2
        while child_stat.exists() and time.monotonic() < deadline:
            if child_stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                break
            time.sleep(0.01)
        self.assertTrue(not child_stat.exists() or
                        child_stat.read_text().rsplit(")", 1)[1].split()[0] == "Z")

    # keep: (a) smoke qualification accepts qualified Blackwell caps and records the device manifest.
    def test_smoke_compute_capability_allowlist_and_manifest(self):
        for cap, arch in (("10.0", "sm_100"), ("12.1", "sm_120")):
            before = set(self.kit.glob("smoke-*"))
            self.environment["SMOKE_FIXTURE_COMPUTE_CAP"] = cap
            result = self.run_smoke()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            record = json.loads(((set(self.kit.glob("smoke-*")) - before).pop() / "manifest.json").read_text())
            self.assertEqual((record["compute_cap"], record["sass_arch"]), (cap, arch))
        for cap in ("8.9", "9.0"):
            self.environment["SMOKE_FIXTURE_COMPUTE_CAP"] = cap
            result = self.run_smoke()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("sm_100, sm_120, or sm_121", result.stderr)


if __name__ == "__main__":
    unittest.main()
