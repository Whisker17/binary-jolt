"""External workflow fixtures for complete internal case-shard coverage."""

import re
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
from unittest import mock

if __package__:
    from .cuda_inventory_support import BINARY, INVENTORY, WORKFLOW, tomllib
else:
    from cuda_inventory_support import BINARY, INVENTORY, WORKFLOW, tomllib


def target_sources(root):
    """A test root and the files its `mod` declarations resolve to without `#[path]`."""
    directory = root.parent if root.name == "main.rs" else root.with_suffix("")
    return [root] + sorted(path for path in directory.rglob("*.rs") if path != root)


class HostedCoverage:
    def test_aggregate_rejects_failed_skipped_or_missing_dependency_results(self):
        coverage = import_module(INVENTORY.hosted_ci_coverage.__module__)
        required, script = coverage.aggregate_contract(WORKFLOW.read_text())
        success = {job: {"result": "success"} for job in required}
        success["changes"]["outputs"] = {"code": "true"}

        def run(results):
            return subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", script],
                cwd=WORKFLOW.parents[2],
                env=dict(os.environ, CUDA_RESULTS=json.dumps(results)),
                capture_output=True, text=True,
            )

        result = run(success)
        self.assertEqual(result.returncode, 0, result.stderr)
        skipped = {job: {"result": "skipped"} for job in required}
        skipped["changes"] = {"result": "success", "outputs": {"code": "false"}}
        self.assertEqual(run(skipped).returncode, 0)
        self.assertNotEqual(run(skipped | {"toolkit": {"result": "failure"}}).returncode, 0)
        self.assertNotEqual(run(success | {"changes": {"result": "success"}}).returncode, 0)
        self.assertNotEqual(run(success | {"unexpected": {"result": "success"}}).returncode, 0)
        for job in required:
            for status in ("failure", "skipped", "cancelled", ""):
                with self.subTest(job=job, status=status):
                    changed = success | {job: {**success[job], "result": status}}
                    self.assertNotEqual(run(changed).returncode, 0)
            with self.subTest(missing=job):
                self.assertNotEqual(run({key: value for key, value in success.items()
                                         if key != job}).returncode, 0)
            with self.subTest(missing_result=job):
                self.assertNotEqual(run(success | {job: {}}).returncode, 0)

    def test_aggregate_cannot_omit_dependencies_or_become_conditional(self):
        coverage = import_module(INVENTORY.hosted_ci_coverage.__module__)
        original = WORKFLOW.read_text()
        required, _ = coverage.aggregate_contract(original)
        gate = original.split("\n  cuda-tests:\n", 1)[1]
        needs = re.search(r"^    needs: \[([^\n]+)\]$", gate, re.M)[0]
        mutations = [original.split("\n  cuda-tests:\n", 1)[0],
                     original.replace("    if: always()", "    if: success()"),
                     original.replace("    name: Test CUDA", "    name: Other CUDA check"),
                     original.replace("      - name: Check CUDA results\n",
                                      "      - name: Check CUDA results\n        if: false\n"),
                     original.replace("CUDA_RESULTS: ${{ toJSON(needs) }}", "CUDA_RESULTS: '{}'"),
                     original.replace(needs, needs[:-1] + ", prover]")]
        for job in required:
            missing = [name.strip() for name in needs.split("[", 1)[1][:-1].split(",")
                       if name.strip() != job]
            mutations.append(original.replace(needs, "    needs: [" + ", ".join(missing) + "]"))
        path = self.root / "aggregate-workflow.yml"
        for index, changed in enumerate(mutations):
            with self.subTest(mutation=index):
                self.assertNotEqual(changed, original)
                path.write_text(changed)
                with self.assertRaises(ValueError):
                    INVENTORY.ci_coverage(path)

    def test_archived_source_test_names_keep_a_hosted_filter(self):
        workflow = WORKFLOW.read_text()
        archives = re.findall(r"run: cargo nextest archive -p binary-jolt-prover ([^\n]+)", workflow)
        binaries = re.findall(r"--test ([\w-]+)", " ".join(archives))
        self.assertEqual(set(binaries), {"proof_golden", "host_work", "pipeline_metrics", "host_cpu_time",
                                       "device_trace_measurements", "configured"})
        self.assertEqual(len(binaries), 6)
        self.assertEqual(sum("--lib" in archive for archive in archives), 1)
        source = WORKFLOW.parents[2] / "crates/binary-jolt-prover"
        jobs = dict(re.findall(r"^  ([\w-]+):\n(.*?)(?=^  [\w-]+:|\Z)",
                               workflow.split("\njobs:\n", 1)[1], re.M | re.S))
        rows = []
        for body in jobs.values():
            consumer = re.search(r"run: cargo nextest run --archive-file ([\w.-]+)", body)
            if not consumer:
                continue
            producer = re.search(r"^    needs: ([\w-]+)$", body, re.M)[1]
            command = re.search(r"run: cargo nextest archive ([^\n]+)", jobs[producer])[1]
            self.assertIn("--archive-file " + consumer[1], command)
            targets = {"binary-jolt-prover::" + name for name in re.findall(r"--test ([\w-]+)", command)}
            if "--lib" in command:
                targets.add("binary-jolt-prover")
            rows += [(targets, expression) for expression in re.findall(r"^            filter: ([^\n]+)$", body, re.M)]
        sources = {"binary-jolt-prover": list((source / "src").rglob("*.rs"))}
        roots = {target["name"]: source / target["path"]
                 for target in tomllib.loads((source / "Cargo.toml").read_text()).get("test", [])
                 if "path" in target}
        for binary in binaries:
            root = roots.get(binary, source / "tests" / (binary + ".rs"))
            sources["binary-jolt-prover::" + binary] = target_sources(root)
        discovered = set()
        for binary, paths in sources.items():
            for path in paths:
                for name in re.findall(r"#\[test\]\s*(?:#\[[^\n]*\]\s*)*fn (\w+)\(", path.read_text()):
                    discovered.add((binary, name))
                    with self.subTest(binary=binary, test=name):
                        self.assertTrue(any(binary in targets and INVENTORY.filter_matches(expression, binary, name)
                                            for targets, expression in rows), f"{binary}::{name}")
        self.assertTrue(set(INVENTORY.HOSTED_CASE_SHARDS) <= discovered)

    # keep: (b) a main.rs root scanned main/ and missed its sibling modules
    def test_target_sources_follow_main_and_named_roots(self):
        tests = WORKFLOW.parents[2] / "crates/binary-jolt-prover/tests"
        configured = target_sources(tests / "configured/main.rs")
        self.assertIn(tests / "configured/wiring.rs", configured)
        self.assertEqual(configured.count(tests / "configured/main.rs"), 1)
        golden = target_sources(tests / "proof_golden.rs")
        self.assertIn(tests / "proof_golden/ingress.rs", golden)
        self.assertNotIn(tests / "host_work.rs", golden)

    def case_shard_fixture(self):
        cases = {
            (BINARY, "large_loop_whir"): 6,
            (BINARY, "input_loop_whir"): 2,
        }
        self.assertEqual(len(cases), 2)
        original = WORKFLOW.read_text()
        start = original.index("  prover:\n")
        end = original.index("  prover-contracts:\n", start)
        job = original[start:end]
        job = job.replace("    strategy:\n", "    env:\n      BINARY_JOLT_CASE_SHARD: ${{ matrix.case-shard }}\n    strategy:\n")
        job = re.sub(r"(            partition: [^\n]+\n)", r"\1            case-shard: 1/1\n", job)
        shards = []
        for ((_, name), count), prefix in zip(cases.items(), ("oracle", "pipeline")):
            job = re.sub(r"^(            filter: [^\n]+)$", rf"\1 & !test(={name})", job, flags=re.M)
            for i in range(1, count + 1):
                shards.append(
                    f"          - shard: {prefix}-{i}\n"
                    f"            partition: count:1/1\n"
                    f"            case-shard: {i}/{count}\n"
                    f"            filter: binary(proof_golden) & test(={name})\n"
                )
        index = job.index("    steps:\n")
        changed = original[:start] + job[:index] + "".join(shards) + job[index:] + original[end:]
        path = self.root / "case-shard-workflow.yml"
        path.write_text(changed)
        return path, changed, cases

    def test_hosted_case_shards_cover_logical_identities(self):
        path, _, cases = self.case_shard_fixture()
        with mock.patch.dict(INVENTORY.HOSTED_CASE_SHARDS, cases):
            result = INVENTORY.ci_coverage(path)
        self.assertEqual(result["case_sharded_tests"], 2)
        self.assertEqual(result["case_shards"], 8)
        coverage = {(case["binary"], case["test"]): case for case in result["coverage"]}
        for (identity, count), prefix in zip(cases.items(), ("oracle", "pipeline")):
            with self.subTest(test=identity):
                case = coverage[identity]
                self.assertEqual(case["case_shard_count"], count)
                self.assertEqual(case["case_shards"], [f"{i}/{count}" for i in range(1, count + 1)])
                self.assertEqual(case["jobs"], [f"prover ({prefix}-{i})" for i in range(1, count + 1)])
        self.assertEqual(result["logical_identities"], len(coverage))

    def test_missing_duplicate_or_malformed_case_shards_refuse(self):
        path, original, cases = self.case_shard_fixture()
        first = re.search(r"          - shard: oracle-1\n(?:            .*\n)+", original)[0]
        last = re.search(r"          - shard: oracle-6\n(?:            .*\n)+", original)[0]
        continuation = re.search(r"          - shard: pipeline-2\n(?:            .*\n)+", original)[0]
        mutations = [
            original.replace(last, ""),
            original.replace(continuation, ""),
            original.replace(first, first + first.replace("oracle-1", "oracle-copy")),
            original.replace(first, first + first),
            original.replace("            case-shard: 6/6\n", "            case-shard: 5/6\n"),
            original.replace("      BINARY_JOLT_CASE_SHARD: ${{ matrix.case-shard }}\n", ""),
            original.replace("BINARY_JOLT_CASE_SHARD: ${{ matrix.case-shard }}", "BINARY_JOLT_CASE_SHARD: 1/1"),
            original.replace("            case-shard: 1/6\n", ""),
            original.replace("            case-shard: 1/6\n", "            case-shard: 1/1\n"),
            original.replace("            case-shard: 1/6\n", "            case-shard: 1/6\n            unexpected: true\n"),
            original.replace(last, "").replace("/6\n", "/5\n"),
            original.replace("            case-shard: 1/1\n", "            case-shard: 1/2\n", 1),
        ]
        for value in ("0/6", "7/6", "1/0", "-1/6", "1", "1/6/2", "01/6", "${{ inputs.shard }}"):
            mutations.append(original.replace("            case-shard: 1/6\n", f"            case-shard: {value}\n"))
        for index, changed in enumerate(mutations):
            with self.subTest(mutation=index):
                self.assertNotEqual(original, changed)
                path.write_text(changed)
                with mock.patch.dict(INVENTORY.HOSTED_CASE_SHARDS, cases):
                    with self.assertRaises(ValueError):
                        INVENTORY.ci_coverage(path)

    def test_case_shards_cannot_overlap_unsharded_goldens(self):
        path, original, cases = self.case_shard_fixture()
        for _, name in cases:
            with self.subTest(test=name):
                path.write_text(original.replace(f" & !test(={name})", ""))
                with mock.patch.dict(INVENTORY.HOSTED_CASE_SHARDS, cases):
                    with self.assertRaises(ValueError):
                        INVENTORY.ci_coverage(path)

    def test_removed_native_tests_have_named_hosted_jobs(self):
        result = INVENTORY.ci_coverage(WORKFLOW)
        coverage = {(case["binary"], case["test"]): case["jobs"] for case in result["coverage"]}
        removed = set().union(*INVENTORY.HOSTED_REQUIRED.values())
        self.assertEqual(set(coverage), removed | INVENTORY.HOSTED_CASE_SHARDS.keys())
        self.assertTrue(removed.isdisjoint(set().union(*INVENTORY.REQUIRED.values())))
        goldens = [f"prover (goldens-{index})" for index in (1, 2, 3)]
        ingress = "ingress::pipeline_trace_production_workload_has_literal_public_outputs_and_reuses_input_7_8_7"
        self.assertEqual(coverage[(BINARY, ingress)], goldens)
        self.assertEqual(coverage[("binary-jolt-prover",
                                   "plane::replay::tests::replay_destination_failure_stops_before_later_semantic_fault")],
                         ["prover-contracts (goldens)"])
        for mode in ("pipeline-prover", "pipeline-pcs", "pipeline-kernels", "pipeline-trace"):
            self.assertNotIn(mode, INVENTORY.REQUIRED)
            for identity in INVENTORY.HOSTED_REQUIRED[mode]:
                job = {
                    "pipeline-pcs": "rust.yml test-binary-jolt (others-pcs)",
                    "pipeline-kernels": "rust.yml test-binary-jolt (kernels)",
                    "pipeline-trace": "rust.yml test-binary-jolt (others-rest)",
                }.get(mode)
                expected = (goldens if identity[0] == BINARY else
                            ["prover-contracts (goldens)"])
                self.assertEqual(coverage[identity], expected if mode == "pipeline-prover" else [job])

    def test_rust_lane_must_select_the_required_package_features_and_tests(self):
        script = WORKFLOW.parents[2] / "scripts/ci/test_binary_jolt.sh"
        original = script.read_bytes()
        read_bytes = Path.read_bytes
        for change in (
            'if [ "$pkg" = binary-jolt-trace ]; then continue; fi',
            'if [ "$pkg" = binary-jolt-trace ]; then features=; fi',
            'if [ "$pkg" = binary-jolt-trace ]; then args+=(-E "test(=absent)"); fi',
            'if [ "$pkg" = binary-jolt-trace ]; then args+=(-E "kind(lib) | binary(program)"); fi',
        ):
            changed = original.replace(b'      if [ -n "$features" ]; then',
                                       f'      {change}\n      if [ -n "$features" ]; then'.encode(), 1)
            self.assertNotEqual(changed, original)

            def read_source(path, *args, **kwargs):
                return changed if path == script else read_bytes(path, *args, **kwargs)

            with self.subTest(change=change), mock.patch.object(Path, "read_bytes", read_source):
                with self.assertRaisesRegex(ValueError, "Rust lane others-rest does not select binary-jolt-trace"):
                    INVENTORY.ci_coverage(WORKFLOW)

    def test_filter_matchers_use_nextest_defaults(self):
        binary = "binary-jolt-trace::programs"
        name = "incremental::trace_preserves_order"
        for expression, expected in (
            ("kind(lib) | binary(program)", False),
            ("binary(program*) & kind(test)", True),
            ("binary(#program?) & !kind(te)", True),
            ("kind(te)", False),
            ("test(preserves) & !test(=preserves)", True),
        ):
            with self.subTest(expression=expression):
                self.assertEqual(INVENTORY.filter_matches(expression, binary, name), expected)

    def test_unsupported_filter_forms_fail_even_when_another_term_matches(self):
        for expression in (
            "kind(test) | package(*)",
            "kind(test) | binary({programs,configured})",
            "kind(test) | test(/(?i)trace/)",
            "kind(test) | test(/unterminated)",
            "kind(test) | binary(=)",
        ):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                INVENTORY.filter_matches(expression, "binary-jolt-trace::programs", "trace")

    def test_lost_or_narrowed_hosted_coverage_refuses(self):
        original = WORKFLOW.read_text()
        changes = (
            ("run: cargo nextest run -p binary-jolt-cuda", "run: echo cargo nextest run -p binary-jolt-cuda"),
            ("binary(proof_golden)", "binary(absent)"),
            ("(kind(lib) | binary(proof_golden)", "(binary(proof_golden)"),
            ("--features cuda,test-utils --lib", "--features cuda --lib"),
            ("--features test-utils --no-tests=fail", "--features cuda,test-utils --no-tests=fail"),
            ("test(/^device::whir::/) | binary(=preload)", "binary(=preload)"),
            ("--lib --test preload", "--lib"),
            ("github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'", "github.event_name == 'workflow_dispatch'"),
            ("  schedule:\n", "  disabled-schedule:\n"),
            ("--no-tests=fail", "--no-tests=fail --run-ignored only"),
            ("toolkit:\n", "toolkit:\n    if: false\n"),
            ("toolkit-linked:\n", "toolkit-linked:\n    needs: toolkit\n"),
            ("toolkit-linked:\n", "toolkit-linked:\n    continue-on-error: true\n"),
            ("        include:\n", "        exclude: []\n        include:\n"),
            # The archived lanes: the archive must hold the binary, the lanes must
            # need its producer, and a partitioned filter must keep every part.
            ("--features test-utils --lib", "--lib"),
            ("--features test-utils --test proof_golden", "--test proof_golden"),
            (" --test proof_golden ", " --test absent "),
            (" --lib --test", " --test"),
            ("    needs: prover-build\n", ""),
            ("            partition: count:2/3\n", "            partition: count:1/3\n"),
            ("            partition: count:3/3\n", "            partition: count:3/4\n"),
            ("--workspace-remap .", "--workspace-remap elsewhere"),
            ("--archive-file prover-tests.tar.zst --workspace", "--archive-file other.tar.zst --workspace"),
            ("--archive-file prover-tests.tar.zst --workspace", "-p binary-jolt-prover --archive-file prover-tests.tar.zst --workspace"),
            ("prover-build:\n", "prover-build:\n    if: false\n"),
        )
        path = self.root / "workflow.yml"
        for before, after in changes:
            with self.subTest(change=after):
                self.assertIn(before, original)
                path.write_text(original.replace(before, after))
                with self.assertRaises(ValueError):
                    INVENTORY.ci_coverage(path)
