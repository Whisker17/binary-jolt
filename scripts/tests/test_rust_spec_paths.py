import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts/ci"))
import arch_test_inventory as inventory  # noqa: E402
import binary_jolt_changes as changes  # noqa: E402

RUST = (REPOSITORY / ".github/workflows/rust.yml").read_text()
CUDA = (REPOSITORY / ".github/workflows/binary-jolt-cuda.yml").read_text()
LITERAL = re.compile(r'"((?:[^"\\\n]|\\.)*)"')
# A path into specs/, which holds documentation only, or a literal naming the directory.
SPEC_PATH = re.compile(r"(?<![\w.-])(?:\.\./)*specs/[\w.-]*")
SPEC_DIRECTORY = re.compile(r"(?:\.\./)*specs/?")


def job_block(name: str, workflow: str = RUST) -> str:
    """The text of one top-level job of rust.yml."""
    return re.search(rf"^  {name}:\n(?:(?:    .*)?\n)+", workflow, re.M).group(0)


def gate_script(results: dict[str, str]) -> str:
    """The shell of the test-crates gate, with each `needs.<job>.result` expression
    replaced by `results[job]` (default `skipped`)."""
    block = job_block("test-crates")
    lines = block.split("        run: |\n", 1)[1].splitlines()
    body = "\n".join(line[10:] for line in lines if line.startswith("          ") or not line.strip())
    return re.sub(
        r"\$\{\{ needs\.([\w-]+)\.result \}\}", lambda match: results.get(match.group(1), "skipped"), body
    )


def run_changes(event: str, paths: list[str], workflow: str = RUST, *, ref: str = "refs/heads/main") -> dict[str, str]:
    script = job_block("changes", workflow).split("        run: |\n", 1)[1]
    script = "\n".join(line[10:] for line in script.splitlines())
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        git = root / "git"
        git.write_text('#!/bin/sh\ncat "$TEST_CHANGED_PATHS"\n')
        git.chmod(0o755)
        changed = root / "changed"
        changed.write_bytes(b"".join(os.fsencode(path) + b"\0" for path in paths))
        output = root / "output"
        subprocess.run(["bash", "-e", "-c", script], cwd=REPOSITORY, check=True, env={
            **os.environ, "PATH": f"{root}:{os.environ['PATH']}", "EVENT": event, "GITHUB_REF": ref,
            "RUNNER_TEMP": directory, "GITHUB_OUTPUT": str(output), "TEST_CHANGED_PATHS": str(changed),
        })
        return dict(line.split("=", 1) for line in output.read_text().splitlines())


def run_gate(environment: dict[str, str], results: dict[str, str] | None = None) -> int:
    env = {"ARCH_ROWS": "[]", "ARCH_RESULT": (results or {}).get("binary-jolt-arch", "skipped"),
           **environment}
    return subprocess.run(
        ["bash", "-c", gate_script(results or {})], env=env, capture_output=True, check=False
    ).returncode


class RustReadSpecTests(unittest.TestCase):
    # keep: (c) specs/ holds documentation only, so Rust and the workflows never read it.
    def test_rust_and_workflows_read_no_spec_files(self) -> None:
        found: dict[str, str] = {}
        tracked = subprocess.run(
            ["git", "ls-files", "*.rs"], cwd=REPOSITORY, check=True, capture_output=True, text=True
        ).stdout.split()
        for source in tracked:
            for line in (REPOSITORY / source).read_text(errors="replace").splitlines():
                if line.lstrip().startswith("//"):
                    continue
                for literal in LITERAL.findall(line):
                    for path in SPEC_PATH.findall(literal):
                        found[path] = source
                    if SPEC_DIRECTORY.fullmatch(literal):
                        found[literal] = source
        for workflow in sorted((REPOSITORY / ".github/workflows").glob("*.yml")):
            for line in workflow.read_text().splitlines():
                if line.lstrip().startswith("#"):
                    continue
                for path in SPEC_PATH.findall(line):
                    found[path] = workflow.name
        self.assertEqual({}, found, "move these inputs out of specs/ into scripts/ or a crate")

    def test_extended_workflows_use_the_same_classifier(self) -> None:
        self.assertIn("scripts/ci/binary_jolt_changes.py paths", job_block("changes", CUDA))
        self.assertIn("scripts/ci/binary_jolt_changes.py filter", job_block("changes"))

    # keep: (a) only non-code changes can skip the heavy PR jobs.
    def test_binary_jolt_paths(self) -> None:
        prose = ("BinaryJoltQed/Proof.lean", "BinaryJoltQed/BinaryJoltQed/Tests/Piop/SpartanOuter.lean",
                 "BinaryJoltQed/Notes.md", "docs/book/src/index.md", "README.md", "book/src/chapter.md",
                 ".claude/settings.json", "specs/binary-jolt-format-epochs.md")
        for path in prose:
            with self.subTest(path=path):
                self.assertFalse(changes.is_code(path))
        self.assertEqual(run_changes("pull_request", list(prose))["rust"], "false")
        for path in ("crates/x/src/lib.rs", "crates/x/README.md", ".github/workflows/test.yml",
                     "scripts/check_file_sizes.py", "scripts/ci/test.sh", "Cargo.lock", "typos.toml",
                     "docs/book/book.toml", "docs/new.unknown", "specs/unknown.new", "other/File.lean",
                     "scripts/binary_jolt_planner_prefix.py", "scripts/binary-jolt-epoch-artifacts.json",
                     "scripts/binary_jolt_prime_cap.py"):
            with self.subTest(path=path):
                self.assertTrue(changes.is_code(path))

    # keep: (b) these fixtures and generator sources used to skip the jobs that read them.
    def test_fixture_and_generator_changes_select_rust(self) -> None:
        for path in ("crates/binary-jolt-planner/data/family-level-inputs.json",
                     "scripts/binary_jolt_bitz_aux_schedules.json",
                     "BinaryJoltQed/scripts/fixtures/generator/src/main.rs",
                     "BinaryJoltQed/scripts/fixtures/generator/Cargo.toml",
                     "BinaryJoltQed/scripts/fixtures/generator/Cargo.lock",
                     "BinaryJoltQed/scripts/gen_index.py", "BinaryJoltQed/scripts/fixtures/fixtures.sh"):
            with self.subTest(path=path):
                self.assertTrue(changes.is_code(path))
                self.assertEqual(run_changes("pull_request", ["README.md", path])["rust"], "true")

    # keep: (c) lean-gen compares its output and checks handwritten paths in the catalogue.
    def test_lean_generator_inputs(self) -> None:
        paths = {"BinaryJoltQed/CATALOGUE.md", "BinaryJoltQed/ExportRoutes.lean"}
        for source in (REPOSITORY / "crates/binary-jolt-lean-gen/src").rglob("*.rs"):
            for name in re.findall(r'"([\w/]+\.lean)"', source.read_text()):
                if "/" in name:
                    prefix = "BinaryJoltQed/" if name.startswith("BinaryJoltQed/") else "BinaryJoltQed/BinaryJoltQed/"
                    paths.add(prefix + name)
        self.assertIn("BinaryJoltQed/BinaryJoltQed/Protocol/Catalogue/RegisteredOpenings.lean", paths)
        self.assertEqual([], sorted(path for path in paths if not changes.is_code(path)))

    def test_every_input_pattern_matches_a_file(self) -> None:
        for pattern in (*changes.MARKDOWN_INPUTS, *changes.LEAN_ONLY, *changes.CUDA_INPUTS, *("BinaryJoltQed/" + p for p in changes.LEAN_INPUTS)):
            self.assertTrue(any(REPOSITORY.glob(pattern)), pattern)

    # keep: (b) Lean, Sail and non-CUDA Rust PRs used to run the nvcc build and the mock-cuda suite.
    def test_gates_for_each_kind_of_change(self) -> None:
        sail = "third-party/sail-riscv-lean/"
        lean = ["BinaryJoltQed/BinaryJoltQed/Hart/Agreement.lean", sail + "LeanRV64D/Vmem.lean",
                sail + "sail-import/rv64d_jolt.json", sail + "scripts/regen-sail-model.sh"]
        skipped = (lean, ["BinaryJoltQed/lakefile.toml", "BinaryJoltQed/fixtures/whir/tree.json"],
                   [".claude/settings.json", "docs/book/src/index.md"], [])
        rust = (["crates/binary-jolt-kernels/src/memory/ports.rs"], ["crates/binary-jolt-recursion/src/tree.rs"],
                ["crates/binary-jolt-verifier/src/bitz/bridge/weights.rs"], ["scripts/ci/skip_scope.py"],
                ["crates/binary-jolt-prover/src/bitz/bridge/certificate.rs"],
                ["crates/binary-jolt-kernels/src/product_tree/batch.rs"],
                ["crates/binary-jolt-keccak/rv-census/guest/maintained-traps.json"],
                ["crates/binary-jolt-prover/src/lib.rs", *lean], ["BinaryJoltQed/BinaryJoltQed/Lane/Table.lean"],
                [".github/workflows/rust.yml"], ["crates/binary-jolt-bench-prod/Cargo.toml"])
        cuda = (["crates/binary-jolt-cuda/cuda/whir/ntt.cu"], ["Cargo.lock"], ["rust-toolchain.toml"],
                ["scripts/binary-jolt-cuda-native.sh"], ["scripts/binary_jolt_cuda_coverage.py"],
                ["ci/proof-selections.json"], ["scripts/ci/epoch_stale.py"],
                ["scripts/ci/binary_jolt_changes.py"], ["scripts/ci/run_binary_proof_tests.py"],
                [".github/workflows/binary-jolt-cuda-pr.yml"], [".github/workflows/rust-binary-jolt-pr.yml"],
                ["crates/binary-jolt-integer/src/field/recipe.rs"],
                ["README.md", "crates/binary-jolt-kernels/src/round/recipe.rs"])
        cases = [("pull_request", paths, gates) for group, gates in (
            (skipped, (False, False)), (rust, (True, False)), (cuda, (True, True))) for paths in group]
        for event, paths, (code, cuda) in (*cases, ("push", lean, (True, True))):
            env = {"GITHUB_EVENT_NAME": event, "BASE_SHA": "base", "HEAD_SHA": "head"}
            diff = b"".join(os.fsencode(path) + b"\0" for path in paths)
            with (self.subTest(event=event, paths=paths), mock.patch.dict(os.environ, env),
                  mock.patch.object(subprocess, "check_output", return_value=diff)):
                self.assertEqual(changes.selected_gates(), {"code": code, "cuda": cuda})

    # keep: (c) the CUDA gate covers every file outside the crate that its build script names.
    def test_cuda_build_script_inputs_select_cuda(self) -> None:
        crate = REPOSITORY / "crates/binary-jolt-cuda"
        named = {path for source in ("build.rs", "build/round_codegen.rs")
                 for path in re.findall(r'(?:\.\./)+(binary-jolt-[^"]+\.rs)"', (crate / source).read_text())}
        self.assertLessEqual({"binary-jolt-verifier/src/bitz/prime/meter.rs",
                              "binary-jolt-verifier/src/bitz/bridge/weight_recipe.rs"}, named)
        self.assertEqual([], sorted(path for path in named if not changes.is_cuda(f"crates/{path}")))

    # keep: (b) a change to the generated M-extension header source used to skip the nvcc build.
    def test_only_the_cuda_header_source_in_arith_selects_cuda(self) -> None:
        source = REPOSITORY / "crates/binary-jolt-arith/src"
        selected = [path for path in source.rglob("*.rs") if changes.is_cuda(path.relative_to(REPOSITORY).as_posix())]
        self.assertEqual(selected, [source / "integer/encoding.rs"])
        self.assertIn("pub fn m_cuda_source()", selected[0].read_text())


class FastGateTests(unittest.TestCase):
    # keep: (a) each fast gate must reject unexpected skips and failed dependencies.
    def test_fast_gates(self) -> None:
        for filename, gate, always, cuda_jobs in (
                ("binary-jolt-cuda-pr.yml", "cuda-gate", set(), {"toolkit"}),
                ("rust-binary-jolt-pr.yml", "epoch-gate", {"quick-lints"}, {"binary-mock-cuda-tests"})):
            workflow = (REPOSITORY / ".github/workflows" / filename).read_text()
            self.assertIn("scripts/ci/binary_jolt_changes.py paths", job_block("changes", workflow))
            block = job_block(gate, workflow)
            self.assertIn("    if: always()", block)
            jobs = set(re.findall(r"^  ([\w-]+):$", workflow.split("\njobs:\n")[1], re.M)) - {gate}
            self.assertEqual(set(re.search(r"needs: \[(.+)\]", block)[1].split(", ")), jobs)
            command = re.search(r"run: (python3 -B scripts/ci/binary_jolt_changes.py check.*)", block)[1]

            def run(results):
                return subprocess.run(command.split(), cwd=REPOSITORY, capture_output=True,
                                      env={**os.environ, "RESULTS": json.dumps(results)}).returncode

            for job in jobs - always - {"changes"}:
                output = "cuda" if job in cuda_jobs else "code"
                self.assertIn(f"    if: needs.changes.outputs.{output} == 'true'\n", job_block(job, workflow))
            for code, cuda in (("true", "true"), ("true", "false"), ("false", "false")):
                enabled = always | (cuda_jobs if cuda == "true" else set())
                enabled |= jobs - cuda_jobs if code == "true" else set()
                passing = {job: {"result": "success" if job in enabled else "skipped"} for job in jobs}
                passing["changes"] = {"result": "success", "outputs": {"code": code, "cuda": cuda}}
                self.assertEqual(run(passing), 0)
                for outputs in ({"code": code}, {"cuda": cuda}, {"code": code, "cuda": ""}):
                    self.assertNotEqual(run(passing | {"changes": {"result": "success", "outputs": outputs}}), 0)
                for job, value in passing.items():
                    with self.subTest(gate=gate, code=code, cuda=cuda, job=job):
                        bad = "skipped" if value["result"] == "success" else "failure"
                        self.assertNotEqual(run(passing | {job: {**value, "result": bad}}), 0)


class BitzSpecTests(unittest.TestCase):
    def test_bitz_reference_inputs_trigger_cargo_and_bitz(self) -> None:
        for name in ("binary_jolt_bitz_check.py", "binary_jolt_bitz_planner.py",
                     "binary_jolt_bitz_table_pins.json", "binary_jolt_bitz_aux_schedules.json"):
            path = f"scripts/{name}"
            self.assertTrue(changes.is_code(path), name)
            outputs = run_changes("pull_request", [path])
            self.assertEqual((outputs["rust"], outputs["bitz"]), ("true", "true"))
        outputs = run_changes("pull_request", ["docs/book/src/a-bitz-tables.md"])
        self.assertEqual((outputs["rust"], outputs["bitz"]), ("false", "false"))

    def test_bitz_spec_job_is_gated_on_bitz_and_joined_by_the_gate(self) -> None:
        job = job_block("bitz-spec")
        self.assertIn("needs.changes.outputs.bitz == 'true'", job)
        self.assertIn("python3 -I scripts/binary_jolt_bitz_check.py", job)
        gate = job_block("test-crates")
        self.assertRegex(gate, r"needs: \[[^\]]*\bbitz-spec\b")

    def test_gate_fails_when_the_bitz_check_failed(self) -> None:
        change = {
            "PATHS_RESULT": "success",
            "RUST_CHANGED": "false",
            "MODULAR_CHANGED": "false",
            "SHARD_RESULT": "skipped",
            "BITZ_CHANGED": "true",
        }
        self.assertNotEqual(0, run_gate({**change, "BITZ_RESULT": "failure"}))
        self.assertEqual(0, run_gate({**change, "BITZ_RESULT": "success"}))


class GateTests(unittest.TestCase):
    rust_change = {
        "PATHS_RESULT": "success",
        "RUST_CHANGED": "true",
        "ARCH_ROWS": '[{"lane":"x86_64-avx2","task":"pcs"}]',
        "MODULAR_CHANGED": "true",
        "SHARD_RESULT": "success",
        "BITZ_CHANGED": "false",
        "BITZ_RESULT": "skipped",
    }
    joined = (
        "test-binary-jolt",
        "test-binary-jolt-prover",
        "test-keccak",
        "quick-lints",
        "test-gf128-guest",
        "test-recursion-corpus",
        "binary-jolt-arch-lint",
        "binary-jolt-arch",
    )

    def test_gate_runs_unless_the_run_was_cancelled(self) -> None:
        # always() would also run it in a run that a newer push cancelled, where
        # it reports a failure beside the newer run.
        self.assertIn("    if: ${{ !cancelled() }}\n", job_block("test-crates"))

    def test_gate_fails_on_a_failed_or_skipped_job(self) -> None:
        passing = dict.fromkeys(self.joined, "success")
        self.assertEqual(0, run_gate(self.rust_change, passing))
        for job in self.joined:
            for result in ("failure", "skipped", "cancelled"):
                with self.subTest(job=job, result=result):
                    self.assertNotEqual(0, run_gate(self.rust_change, {**passing, job: result}))
        for result in ("failure", "skipped", "cancelled"):
            with self.subTest(job="test-crates-shard", result=result):
                self.assertNotEqual(0, run_gate({**self.rust_change, "SHARD_RESULT": result}, passing))


    def test_gate_accepts_only_an_expected_arch_skip_and_rejects_a_missing_output(self) -> None:
        passing = dict.fromkeys(self.joined, "success")
        self.assertEqual(0, run_gate({**self.rust_change, "ARCH_ROWS": "[]"},
                                     {**passing, "binary-jolt-arch": "skipped"}))
        self.assertNotEqual(0, run_gate({**self.rust_change, "ARCH_ROWS": ""}, passing))
        for result in ("failure", "cancelled"):
            with self.subTest(result=result):
                self.assertNotEqual(0, run_gate({**self.rust_change, "ARCH_ROWS": "[]"},
                                                {**passing, "binary-jolt-arch": result}))


class ArchitecturePathTests(unittest.TestCase):
    def test_changes_job_publishes_arch_rows_for_the_registered_paths(self) -> None:
        for path in (
            "crates/binary-jolt-pcs/src/arch/mod.rs", "Cargo.toml", "Cargo.lock",
            "crates/binary-jolt-keccak-f", "crates/binary-jolt-keccak-f/src/lib.rs",
            "crates/binary-jolt-trace/tests/gf128/guest/Cargo.lock",
            "crates/binary-jolt-keccak/rv-census/guest/Cargo.toml",
            "crates/binary-jolt-transcript/src/lane.rs",
            "crates/binary-jolt-keccak-gkr/src/kernels.rs",
            ".cargo/config.toml", ".github/workflows/rust.yml", "rust-toolchain.toml",
            "scripts/ci/arch_test_inventory.py",
        ):
            with self.subTest(path=path):
                rows = json.loads(run_changes("pull_request", ["README.md", path])["arch_rows"])
                self.assertEqual(len(rows), 4)
        self.assertEqual(run_changes("pull_request", [
            "crates/binary-jolt-prover/src/lib.rs", "crates/binary-jolt-pcs-extra/src/lib.rs",
            "crates/binary-jolt-cuda/src/lib.rs", "README.md",
        ])["arch_rows"], "[]")

    # keep: (b) an Arm PR runner without SHA3 can still test plain NEON.
    def test_plain_neon_admission_without_sha3(self) -> None:
        rows = inventory.matrix_rows("pull_request", ["crates/binary-jolt-keccak-f"])
        arm, = (row for row in rows if row["lane"] == "aarch64-aes-sha3")
        probe = inventory.step_block(job_block("binary-jolt-arch"), "Check runner CPU features")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cpuinfo").write_text("Features : asimd aes pmull\n")
            script = inventory.run_script(probe).replace("/proc/cpuinfo", "cpuinfo")
            subprocess.run(["bash", "-e", "-c", script], cwd=root, check=True, capture_output=True, env={
                **os.environ, "GITHUB_EVENT_NAME": "pull_request", "LANE": arm["lane"],
                "REQUIRED_FLAGS": arm["required-flags"], "EMULATE": arm["emulate"],
                "GITHUB_OUTPUT": "output", "GITHUB_STEP_SUMMARY": "summary",
            })
            self.assertCountEqual((root / "output").read_text().splitlines(), ["plain_neon=true", "mode=skip"])

    # keep: (b) a lane-only change must select the PR architecture matrix.
    def test_changes_job_publishes_arch_rows_for_a_lane_only_change(self) -> None:
        rows = run_changes("pull_request", ["crates/binary-jolt-transcript/src/lane.rs"])["arch_rows"]
        self.assertEqual(len(json.loads(rows)), 4)

    def test_changes_job_publishes_the_push_and_nightly_matrices(self) -> None:
        self.assertEqual(len(json.loads(run_changes("push", [])["arch_rows"])), 9)
        self.assertEqual(len(json.loads(run_changes("schedule", [])["arch_rows"])), 27)


if __name__ == "__main__":
    unittest.main()
