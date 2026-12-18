"""Coverage contracts for CI scheduling, independent of Rust build availability."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts/ci"))
import arch_test_inventory as inventory  # noqa: E402
import modular_test_inventory as modular  # noqa: E402
import prover_test_inventory as prover  # noqa: E402

WORKFLOW = (REPOSITORY / ".github/workflows/rust.yml").read_text()
# Frozen pre-split policy, including suffix matching rather than full identities.
LEGACY_ALWAYS = {
    "transcript_calls_and_states_match_literal_protocol_grammar",
    "fused_global_passes_match_sampled_polynomial_values",
    "every_small_multiproof_matches_paths_and_rejects_tampering",
    "joined_authentication_roots_nonces_coefficients_and_prefix_order_are_bound",
}
PARITY = "backend_oracle_committed_openings_match_host_bytes_at_production_join_geometry"
CASES = ("nonterminal_join", "terminal_join", "nonterminal_two_recursions", "terminal_two_recursions")
AVX512_TASKS = [
    ("x86_64-avx512", case) for case in (*CASES, "faults", "fingerprints", "schedules", "terminal")
]
LEGACY_ORDINARY = {
    "every_committed_opening_fault_returns_its_error_once_in_both_formats",
    PARITY, *(f"{PARITY}::{case}" for case in CASES),
}
GEOMETRY = "open::tests::parameters::committed_trace_large_cpu_geometry_round_trips"
POOL = "pow::search::tests::prepared_duplex_scalar_arch_pool_vectors"
EXHAUSTION = "pow::search::tests::prepared_duplex_exhaustion_and_full_rate_prefix"
SPLIT_LANES = ("x86_64-avx512", "x86_64-gfni-vpclmul")


def selected(expression: str, name: str, binary: str = "rest") -> bool:
    """Evaluate only the nextest grammar that the generator is allowed to emit."""
    tokens = re.findall(r"binary\(=[^()]+\)|test\(=[^()]+\)|test\(/[^()]+/\)|all\(\)|not|[()&|]", expression)
    if re.sub(r"\s+", "", "".join(tokens)) != re.sub(r"\s+", "", expression):
        raise ValueError(f"unsupported filter: {expression}")
    offset = 0

    def atom() -> bool:
        nonlocal offset
        token = tokens[offset]
        offset += 1
        if token == "not":
            return not atom()
        if token == "(":
            value = union()
            if tokens[offset] != ")":
                raise ValueError("unbalanced filter")
            offset += 1
            return value
        if token == "all()":
            return True
        if token.startswith("binary(="):
            return binary == token[8:-1]
        if token.startswith("test(="):
            return name == token[6:-1]
        if token.startswith("test(/"):
            return re.search(token[6:-2], name) is not None
        raise ValueError(f"unexpected filter token: {token}")

    def intersection() -> bool:
        nonlocal offset
        value = atom()
        while offset < len(tokens) and tokens[offset] == "&":
            offset += 1
            other = atom()
            value = value and other
        return value

    def union() -> bool:
        nonlocal offset
        value = intersection()
        while offset < len(tokens) and tokens[offset] == "|":
            offset += 1
            other = intersection()
            value = value or other
        return value

    value = union()
    if offset != len(tokens):
        raise ValueError("trailing filter tokens")
    return value


class ArchitectureCoverageTests(unittest.TestCase):
    def test_checked_in_workflow_preserves_required_coverage(self) -> None:
        inventory.check(WORKFLOW)
        self.assertEqual(inventory.SPLIT_LANES, SPLIT_LANES)

    def test_split_is_disjoint_and_equals_original_policy_in_every_configuration(self) -> None:
        # Exact identities, excluded suffixes and the unmatched class exhaust
        # the predicates, including tests added after the measured run.
        groups = (inventory.HEAVY, inventory.AVX512_SHARDS)
        heavy = {name for group in groups for names in group.values() for name in names}
        names = heavy | {"future::new_test", "committed_trace_large_cpu_geometry_round_trips"}
        for name in heavy | LEGACY_ALWAYS | LEGACY_ORDINARY:
            names.update((name, "different::" + name, "different::" + name + "_suffix"))
        for lane in inventory.ARCHES:
            for mode in ("native", "emulated"):
                for event in ("pull_request", "push", "schedule", "workflow_dispatch"):
                    excluded = LEGACY_ALWAYS | (LEGACY_ORDINARY if event in ("pull_request", "push") else set())
                    kernels_only = mode == "emulated" and event == "pull_request"
                    tasks = ("pcs", *inventory.HEAVY) if lane in SPLIT_LANES and not kernels_only else ("pcs",)
                    if lane == "x86_64-avx512" and event in ("schedule", "workflow_dispatch"):
                        tasks += tuple(task for _, task in AVX512_TASKS)
                    filters = [inventory.pcs_filter(lane, task, mode, event) for task in tasks]
                    for name in names:
                        expected = not (mode == "emulated" and any(name.endswith("::" + suffix) for suffix in excluded))
                        if kernels_only:
                            expected = name.startswith("arch::")
                        with self.subTest(lane=lane, mode=mode, event=event, name=name):
                            self.assertEqual(sum(selected(f, name) for f in filters), int(expected))

    def test_singleton_filters_select_only_the_named_test(self) -> None:
        for lane in SPLIT_LANES:
            for task, identity in (("geometry", GEOMETRY), ("pool", POOL)):
                for mode in ("native", "emulated"):
                    expression = inventory.pcs_filter(lane, task, mode, "schedule")
                    self.assertIn("test(=" + identity + ")", expression)
                    self.assertTrue(selected(expression, identity))
                    self.assertFalse(selected(expression, "prefix::" + identity))
                    self.assertFalse(selected(expression, identity + "_extra"))

    def test_pr_emulation_runs_simd_kernels_and_defers_protocols_to_nightly(self) -> None:
        for lane in SPLIT_LANES:
            expression = inventory.pcs_filter(lane, "pcs", "emulated", "pull_request")
            for name in ("arch::tests::batched_hashes_match_definition_every_count_and_ragged_tail",
                         "arch::tests::future_simd_kernel"):
                self.assertTrue(selected(expression, name))
            for name, task in ((GEOMETRY, "geometry"),
                               ("open::future_protocol_test", "pcs")):
                self.assertFalse(selected(expression, name))
                self.assertTrue(selected(inventory.pcs_filter(lane, task, "emulated", "schedule"), name))
            with self.assertRaises(ValueError):
                inventory.pcs_filter(lane, "geometry", "emulated", "pull_request")

    def test_shared_search_retains_both_test_identities_and_architecture_groups(self) -> None:
        rows = inventory.matrix_rows("schedule", [])
        expected = (
            ("x86_64-avx2", "pcs", "pcs"),
            ("x86_64-vpclmul", "pcs", "pcs"),
            ("x86_64-gfni", "pcs", "pcs"),
            ("x86_64-gfni-vpclmul", "pool", "pcs"),
            ("x86_64-avx512", "pool", "pcs"),
            ("aarch64-aes", "pcs", "pcs"),
            ("aarch64-aes-sha3", "pcs", "pcs"),
        )
        self.assertEqual(inventory.POOL_TEST, POOL)
        self.assertEqual(inventory.EXHAUSTION_TEST, EXHAUSTION)
        for lane, pool_task, exhaustion_task in expected:
            tasks = [row["task"] for row in rows if row["lane"] == lane and row["task"] in ("pcs", "pool")]
            for identity, task in ((POOL, pool_task), (EXHAUSTION, exhaustion_task)):
                with self.subTest(lane=lane, identity=identity):
                    self.assertEqual(
                        [actual for actual in tasks if selected(inventory.shared_filter(lane, actual), identity)],
                        [task],
                    )
                    for actual in tasks:
                        expression = inventory.shared_filter(lane, actual)
                        self.assertFalse(selected(expression, "prefix::" + identity))
                        self.assertFalse(selected(expression, identity + "_extra"))

    def test_unknown_or_incompatible_tasks_fail_closed(self) -> None:
        for lane, task, mode in (("unknown", "pcs", "native"), ("x86_64-avx2", "geometry", "native"), ("x86_64-avx512", "golden", "native"), ("x86_64-avx512", "pcs", "skip")):
            with self.subTest(lane=lane, task=task, mode=mode), self.assertRaises(ValueError):
                inventory.pcs_filter(lane, task, mode, "pull_request")
        for lane, task in (("unknown", "pcs"), ("x86_64-avx2", "pool"), ("x86_64-avx512", "golden")):
            with self.subTest(lane=lane, task=task), self.assertRaises(ValueError):
                inventory.shared_filter(lane, task)

    def test_matrix_rows_and_configurations_by_event(self) -> None:
        # The registered runner and flags for each PCS row. Nightly splits and
        # push goldens use the same configuration as their PCS row.
        configs = {
            "x86_64-avx2": ("avx2 pclmulqdq", "false"),
            "x86_64-vpclmul": ("avx2 pclmulqdq vpclmulqdq", "true"),
            "x86_64-gfni": ("avx2 pclmulqdq gfni", "true"),
            "x86_64-gfni-vpclmul": ("avx2 pclmulqdq gfni vpclmulqdq", "true"),
            "x86_64-avx512": ("avx512f avx512bw pclmulqdq gfni vpclmulqdq", "true"),
            "aarch64-aes": ("aes pmull", "false"),
            "aarch64-aes-sha3": ("aes pmull sha3", "false"),
        }
        pr = [(lane, "pcs") for lane in (
            "x86_64-avx2", "x86_64-gfni-vpclmul", "x86_64-avx512", "aarch64-aes-sha3",
        )]
        push = [(lane, "pcs") for lane in configs] + [
            ("x86_64-vpclmul", "golden"), ("x86_64-gfni", "golden"),
        ]
        nightly = push + [(lane, task) for lane in SPLIT_LANES
                          for task in ("geometry", "pool", "fused", "joined", "hashes")]
        for event, expected in (("pull_request", pr), ("push", push), ("schedule", nightly + AVX512_TASKS),
                                ("workflow_dispatch", push + AVX512_TASKS)):
            rows = inventory.matrix_rows(event, ["crates/binary-jolt-pcs/src/lib.rs"])
            with self.subTest(event=event):
                self.assertCountEqual([(row["lane"], row["task"]) for row in rows], expected)
                for row in rows:
                    flags, emulate = configs[row["lane"]]
                    arch = "aarch64" if row["lane"].startswith("aarch64") else "x86_64"
                    features = ",".join("+" + flag for flag in flags.split() if flag != "pmull")
                    self.assertEqual(row, {
                        "lane": row["lane"], "task": row["task"], "required-flags": flags,
                        "emulate": emulate, "target": f"{arch}-unknown-linux-gnu",
                        "runner": "ubuntu-24.04-arm" if arch == "aarch64" else "ubuntu-24.04",
                        "rustflags": "-D warnings -C target-feature=" + features,
                    })

    # keep: (b) a matrix exclusion cannot silently skip the shared package lane
    def test_package_matrix_cannot_exclude_others_rest(self) -> None:
        job = inventory.job_block(WORKFLOW, "test-binary-jolt")
        for before, after in (
            ("      matrix:\n", "      matrix:\n        exclude: [{lane: others-rest}]\n"),
            ("          - others-rest\n", ""),
        ):
            with self.subTest(change=before), self.assertRaisesRegex(
                ValueError, "test-binary-jolt matrix must retain others-rest"
            ):
                inventory.check(WORKFLOW.replace(job, job.replace(before, after, 1), 1))

    # keep: (b) an earlier arm cannot skip current or future packages in others-rest
    def test_package_dispatch_covers_current_and_future_packages(self) -> None:
        lanes = {
            "others-arith": ["binary-jolt-arith"],
            "others-pcs": ["binary-jolt-pcs"],
            "others-rest": ["binary-jolt-keccak-f", "binary-jolt-future"],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            names = [name for packages in lanes.values() for name in packages]
            names += ["binary-jolt-prover", "binary-jolt-kernels", "binary-jolt-cuda"]
            (root / "metadata.json").write_text(json.dumps({
                "workspace_members": names,
                "packages": [
                    {"id": name, "name": name, "features": {}}
                    for name in [*names, "binary-jolt-external"]
                ],
            }))
            cargo = root / "cargo"
            cargo.write_text("#!/bin/sh\ncase $1 in\n"
                             "  metadata) cat metadata.json ;;\n"
                             "  nextest) printf '%s\\n' \"$4\" ;;\n"
                             "  test) : ;;\n"
                             "  *) exit 2 ;;\n"
                             "esac\n")
            cargo.chmod(0o755)
            for lane, packages in lanes.items():
                with self.subTest(lane=lane):
                    result = subprocess.run(
                        ["bash", str(REPOSITORY / "scripts/ci/test_binary_jolt.sh")],
                        cwd=root, check=True, capture_output=True, text=True,
                        env={**os.environ, "LANE": lane, "CENSUS_CHANGED": "true",
                             "PATH": f"{root}:{os.environ['PATH']}"},
                    )
                    self.assertCountEqual(result.stdout.splitlines()[1:], packages)

    # keep: (b) coverage jobs and steps must propagate failures
    def test_coverage_jobs_and_steps_reject_continue_on_error(self) -> None:
        for job, check in (("binary-jolt-arch", inventory.check), ("test-crates", inventory.check),
                           ("test-binary-jolt", inventory.check), ("test-crates-shard", modular.check)):
            block = inventory.job_block(WORKFLOW, job)
            if job == "binary-jolt-arch":
                changed = block.replace("    steps:\n", "    steps:\n      - run: exit 1\n        continue-on-error: true\n", 1)
            else:
                changed = "    continue-on-error: true\n" + block
            message = "modular coverage cannot ignore failures" if check is modular.check else f"{job} job.*continue-on-error"
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, message):
                check(WORKFLOW.replace(block, changed, 1))


class MergedJobsTests(unittest.TestCase):
    # keep: (b) a missing matrix row would skip its prover tests
    def test_prover_matrix_requires_every_lane(self) -> None:
        job = inventory.job_block(WORKFLOW, "test-binary-jolt-prover")
        matrix = inventory.matrix_block(job)
        for changed in (matrix.replace("          - prover-bitz\n", "", 1),
                        "        exclude: [{lane: prover-bitz}]\n" + matrix):
            with self.subTest(matrix=changed), self.assertRaisesRegex(
                ValueError, "prover matrix must retain every measured partition"
            ):
                inventory.check(WORKFLOW.replace(job, job.replace(matrix, changed, 1), 1))

    # keep: (b) a failure in one prover lane must leave the other lanes running
    def test_prover_matrix_disables_fail_fast(self) -> None:
        job = inventory.job_block(WORKFLOW, "test-binary-jolt-prover")
        changed = job.replace("      fail-fast: false", "      fail-fast: true", 1)
        with self.assertRaisesRegex(ValueError, "test-binary-jolt-prover must set fail-fast to false"):
            inventory.check(WORKFLOW.replace(job, changed, 1))

    # keep: (b) a failed prover test must fail the job
    def test_prover_job_rejects_continue_on_error(self) -> None:
        step = "      - name: Test the regular prover from the archive\n"
        changed = WORKFLOW.replace(step, step + "        continue-on-error: true\n", 1)
        with self.assertRaisesRegex(ValueError, "test-binary-jolt-prover job.*continue-on-error"):
            inventory.check(changed)

    # keep: (b) an extra nextest partition would omit tests from the selected lane
    def test_prover_archive_rejects_an_extra_partition(self) -> None:
        changed = WORKFLOW.replace('-E "$filter" --no-tests=pass', '-E "$filter" --partition hash:1/2 --no-tests=pass', 1)
        with self.assertRaisesRegex(ValueError, "prover archive step must not use --partition"):
            inventory.check(changed)

    # keep: (b) a step condition could skip the prover test run
    def test_prover_archive_rejects_a_step_condition(self) -> None:
        step = "      - name: Test the regular prover from the archive\n"
        changed = WORKFLOW.replace(step, step + "        if: ${{ false }}\n", 1)
        with self.assertRaisesRegex(ValueError, "prover archive step must not set a step-level if"):
            inventory.check(changed)

    def test_prover_partitions_cover_current_and_future_identities_once(self) -> None:
        names = ("bitz::staged::future", "continuations::future", "future::proof",
                 "bitz::staged_extra::future", "prefix::continuations::future",
                 "standard_programs::observed_hash_chain_matches_reference_proof_public")
        for archive in range(3):
            filters = [prover.test_filter(lane, f"binary-jolt-prover-tests-{archive}.tar.zst")
                       for lane in prover.LANES]
            for binary in ("rest", "configured", "binary-jolt-prover", "future-binary"):
                for name in names:
                    expected = not (archive == 0 and binary == "rest"
                                    and name.startswith("standard_programs::observed_hash_chain_matches_reference_proof_"))
                    with self.subTest(archive=archive, binary=binary, name=name):
                        self.assertEqual(sum(selected(f, name, binary) for f in filters if f), int(expected))
        for lane, archive in (("unknown", "binary-jolt-prover-tests-0.tar.zst"),
                              ("prover-rest", "binary-jolt-prover-tests-3.tar.zst")):
            with self.assertRaises(ValueError):
                prover.test_filter(lane, archive)

    def test_hash_chain_runs_all_four_cases_and_propagates_a_failure(self) -> None:
        job = inventory.job_block(WORKFLOW, "test-binary-jolt-prover")
        step = inventory.step_block(job, "Test the regular prover from the archive")
        with tempfile.TemporaryDirectory() as directory:
            cargo = Path(directory) / "cargo"
            cargo.write_text("""#!/bin/bash
[[ "$*" = *--no-tests=fail* ]] || exit 2
printf '%s\n' "${@: -1}"
[[ "${@: -1}" != *proof_committed* ]]
""")
            cargo.chmod(0o755)
            result = subprocess.run(
                ["bash", "-c", inventory.run_script(step)], capture_output=True, text=True,
                env={**os.environ, "LANE": "hash-chain", "PATH": directory + ":" + os.environ["PATH"]},
                check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.splitlines(), [
            "binary(rest) & test(=standard_programs::observed_hash_chain_matches_reference_proof_" + suffix + ")"
            for suffix in ("public", "committed", "with_whir_public", "with_whir_committed")
        ])

    def test_quick_lint_script_propagates_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "python3"
            python.write_text("#!/bin/bash\nexit 42\n")
            python.chmod(0o755)
            result = subprocess.run(
                ["/bin/bash", "scripts/ci/quick-lints.sh"], cwd=REPOSITORY,
                env={"PATH": directory},
                capture_output=True, text=True, check=False,
            )
        self.assertEqual(result.returncode, 42)
        self.assertEqual(result.stdout.count("==> "), 1)
        self.assertIn("FAILED: Style invariants (exit 42)", result.stderr)


class ModularCoverageTests(unittest.TestCase):
    def test_checked_in_workflow_preserves_shards_and_required_aggregate(self) -> None:
        modular.check(WORKFLOW)

    def test_dynamic_package_union_is_disjoint_and_keeps_expected_light_assignments(self) -> None:
        # The remaining local packages from the discovery output in run 44023843101.
        packages = "continuation-guests jolt-algebra jolt-claim-expr jolt-claims jolt-claims-derive jolt-crypto jolt-dory jolt-field jolt-kernels jolt-kernels-derive jolt-openings jolt-poly jolt-program jolt-prover jolt-riscv jolt-sumcheck jolt-transcript jolt-utils jolt-verifier jolt-verifier-derive jolt-zk software-sha2-chain-guest software-sha3-chain-guest".split()
        expected = (
            "continuation-guests jolt-claims jolt-field jolt-kernels jolt-poly jolt-riscv jolt-utils software-sha2-chain-guest",
            "jolt-algebra jolt-claims-derive jolt-dory jolt-kernels-derive jolt-program jolt-sumcheck jolt-verifier-derive software-sha3-chain-guest",
            "jolt-claim-expr jolt-crypto jolt-openings jolt-prover jolt-transcript jolt-verifier jolt-zk",
        )
        for shard, names in enumerate(expected):
            self.assertEqual(modular.select(packages, shard), names.split())
        for extra in ([], ["future-crate"], ["future-crate", "another-crate"]):
            inventory = packages + extra
            selected = [p for shard in modular.SHARDS for p in modular.select(inventory, shard)]
            self.assertCountEqual(selected, inventory)
        for packages, shard in ((["duplicate", "duplicate"], 0), (["bad;command"], 0), (["valid"], 5), (["valid"], 8)):
            with self.assertRaises(ValueError):
                modular.select(packages, shard)

    def test_field_inline_filters_partition_every_package(self) -> None:
        self.assertEqual(modular.field_filter(4), "package(=jolt-kernels)")
        self.assertEqual(modular.field_filter(6), "not package(=jolt-kernels)")
        for shard in (0, 3, 5, 7, 8):
            with self.assertRaises(ValueError):
                modular.field_filter(shard)

    # keep: (b) missing resolved consumers must fail the production discovery command
    def test_missing_consumers_fail_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cargo = Path(directory) / "cargo"
            empty = json.dumps({"workspace_members": [], "packages": []})
            cargo.write_text(f"#!/bin/sh\ncat <<'EOF'\n{empty}\nEOF\n")
            cargo.chmod(0o755)
            for command in (["scripts/ci/binary-jolt-deps.sh", "local"], ["scripts/ci/test_binary_jolt.sh"]):
                with self.subTest(command=command):
                    result = subprocess.run(
                        ["bash", *command], cwd=REPOSITORY, capture_output=True, text=True,
                        env={**os.environ, "PATH": f"{directory}:{os.environ['PATH']}",
                             "LANE": "others-rest", "CENSUS_CHANGED": "true"},
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("no local Binary Jolt consumer packages", result.stderr)
        with self.assertRaisesRegex(ValueError, "empty package inventory"):
            modular.select([], 0)

    # keep: (b) deleting a modular matrix row loses the packages assigned to it
    def test_modular_matrix_retains_every_shard(self) -> None:
        job = inventory.job_block(WORKFLOW, "test-crates-shard")
        matrix = inventory.matrix_block(job)
        shards = inventory.field(matrix, "shard", 8)
        for changed in (matrix.replace(shards, shards.replace("0, ", "", 1), 1),
                        "        exclude: [{shard: 0}]\n" + matrix):
            with self.subTest(matrix=changed), self.assertRaisesRegex(
                ValueError, "modular matrix must retain every shard exactly once"
            ):
                modular.check(WORKFLOW.replace(job, job.replace(matrix, changed, 1), 1))

    # keep: (b) the aggregate must wait for each job whose result it reads
    def test_aggregate_needs_include_referenced_results(self) -> None:
        gate = inventory.job_block(WORKFLOW, "test-crates")
        changed = gate.replace("test-crates-shard, ", "", 1)
        with self.assertRaisesRegex(ValueError, "required aggregate omits test-crates-shard"):
            modular.check(WORKFLOW.replace(gate, changed, 1))


if __name__ == "__main__":
    unittest.main()
