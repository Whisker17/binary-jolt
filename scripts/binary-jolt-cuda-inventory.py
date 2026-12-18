#!/usr/bin/env python3
"""Validate the discovered and executed tests in a native CUDA package."""

import copy
import json
import math
import os
import re
import statistics
from collections import deque
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

try:
    from scripts.binary_jolt_format import format_epoch
    from scripts import binary_jolt_cuda_sanitizers as sanitizer_evidence
    from scripts.binary_jolt_cuda_coverage import ci_coverage as hosted_ci_coverage, filter_matches
except ModuleNotFoundError:
    from binary_jolt_format import format_epoch
    import binary_jolt_cuda_sanitizers as sanitizer_evidence
    from binary_jolt_cuda_coverage import ci_coverage as hosted_ci_coverage, filter_matches

SANITIZERS = ("memcheck", "racecheck", "initcheck", "synccheck")
# Capacity and sampled snapshot stream cases need the device to themselves.
EXCLUSIVE_TEST = (
    r"fixed20|production_sizes|_t22|_t25|_t26|_large|grid_wrap|final_tail_shapes|"
    r"^backend::continuation::tests::device_resident_snapshot_stream_"
    r"(advised|rv64i_sampled|rv64im_sampled)_matches_cpu$"
)

# Nextest hang bounds per sanitizer case, as (period seconds, number of periods).
# Some synccheck cases take slightly over 300 s on hosts with slow CPUs. Allow
# 720 s (6 × 120 s) for synccheck and 1,200 s (10 × 120 s) for the other tools.
SLOW_TIMEOUTS = {"memcheck": (120, 10), "racecheck": (120, 10), "initcheck": (120, 10), "synccheck": (120, 6)}
# The package artifacts in manifest order.
PACKAGE_ARTIFACTS = (
    *(name + ".tar.zst" for name in ("cuda", "recursion", "prover", "pcs", "kernels", "trace")),
    *(name + "-discovery.json" for name in (
        "opening", "cuda", "recursion", "pipeline-prover",
        "hosted-pipeline-prover", "pipeline-pcs", "pipeline-kernels", "pipeline-trace")),
    "inventory-tests.log", "binary-jolt-cuda-smoke.sh",
)


# `--archive-file` points nextest at the Rust libraries stored in the archive, but reused metadata keeps
# the builder's toolchain paths. Rewrite them to the extracted copies (libdirs/host, libdirs/target/N),
# so listings and runs, including the sanitizer children, work where that toolchain path is absent.
def remap_libdirs(metadata):
    path = Path(metadata)
    record = json.loads(path.read_text())
    platforms = record["rust-build-meta"]["platforms"]
    targets = ((f"target/{index}", target) for index, target in enumerate(platforms["targets"]))
    for name, platform in (("host", platforms["host"]), *targets):
        if platform["libdir"]["status"] == "available":
            platform["libdir"]["path"] = str(path.parent / "libdirs" / name)
    path.write_text(json.dumps(record))


def package_artifacts(profiles):
    """The artifacts a manifest with these build profiles must hash."""
    if profiles != {"test_archives": "ci"}:
        raise ValueError("invalid package build profile contract")
    return list(PACKAGE_ARTIFACTS)


def sanitizer_tools(value):
    tools = value.replace(",", " ").split()
    if not tools or len(set(tools)) != len(tools) or set(tools) - set(SANITIZERS):
        raise ValueError("NATIVE_SANITIZERS must be a nonempty, unique list of " + ", ".join(SANITIZERS))
    return tools

def sanitized_test(arguments):
    return sanitizer_evidence.sanitized_test(arguments, EXCLUSIVE_TEST)


wrapped = sanitizer_evidence.wrapped


def run_sanitizers(script, results, tools):
    import signal
    import time
    pending = deque(sanitizer_tools(" ".join(tools)))
    parallel = os.environ.get("NATIVE_SANITIZER_MAX_PARALLEL_TOOLS", "1")
    if not re.fullmatch(r"[1-9][0-9]*", parallel):
        raise ValueError("NATIVE_SANITIZER_MAX_PARALLEL_TOOLS must be a positive integer")
    limit = int(parallel)
    threads = os.environ.get("NATIVE_SANITIZER_THREADS") or ("4" if limit == 1 else "2")
    if not re.fullmatch(r"[1-9][0-9]*", threads):
        raise ValueError("NATIVE_SANITIZER_THREADS must be a positive integer")
    environment = dict(os.environ, NATIVE_SANITIZER_THREADS=threads)
    running = {}
    try:
        while pending or running:
            for tool, process in list(running.items()):
                status = process.poll()
                if status is None:
                    continue
                if status:
                    print(f"ERROR: sanitizer {tool} failed ({status}); stopping other tools", file=sys.stderr)
                    print((Path(results) / (tool + "-tool.log")).read_text(), file=sys.stderr)
                    return 1
                print(f"Sanitizer passed: {tool}", flush=True)
                del running[tool]
            while pending and len(running) < limit:
                tool = pending.popleft()
                with (Path(results) / (tool + "-tool.log")).open("w") as log:
                    log.write(f"tool={tool}\n")
                    log.flush()
                    running[tool] = subprocess.Popen(["bash", script, tool], stdout=log,
                                                      stderr=subprocess.STDOUT, start_new_session=True,
                                                      env=environment)
            if running:
                time.sleep(0.05)
        return 0
    finally:
        # Nextest may give tests their own process groups. Their session still
        # belongs to this tool, so cancellation must include all session members.
        sessions = {process.pid for process in running.values()}
        def signal_sessions(sig):
            rows = subprocess.check_output(["ps", "-e", "-o", "pid="], text=True)
            members = []
            for row in rows.splitlines():
                pid = int(row)
                try:
                    if os.getsid(pid) in sessions:
                        members.append(pid)
                except (ProcessLookupError, PermissionError):
                    pass
            for pid in members:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            return members

        if sessions:
            signal_sessions(signal.SIGTERM)
            deadline = time.monotonic() + 2
            while any(p.poll() is None for p in running.values()) and time.monotonic() < deadline:
                time.sleep(0.02)
            signal_sessions(signal.SIGKILL)
        for process in running.values():
            process.wait()


def digest_contract(name):
    if name != "sha3":
        raise ValueError("CUDA qualification fixtures require BINARY_JOLT_DIGEST=sha3")
    features = {"cuda": "cuda,test-utils", "recursion": "cuda,test-utils",
                "prover": "test-utils", "pcs": "test-utils", "kernels": "test-utils", "trace": "test-utils"}
    return {"digest": name, "transcript_version": 2,
            "format_epoch": format_epoch(Path(__file__).resolve().parents[1]),
            "commitment_digest": "sha3-256",
            "protocol_identity": {"transcript_domain": "binary-jolt/transcript/v2",
                                  "static_key_domain": "binary-jolt/static-key/v2",
                                  "digest_id": 0},
            "features": features}


PROVER_BINARY = "binary-jolt-prover::proof_golden"

HOSTED_BYTECODE_CUDA = {
    ("binary-jolt-cuda", "device::schedule::bytecode::tests::records::device::mixed_record_projections_match_cpu_bytes"),
}

FAMILY_RECIPES_CUDA = {
    ("binary-jolt-cuda", "device::schedule::reduce_family::tests::recipes::device_family_recipes_match_dense_rounds"),
}
# The register read-check and value-evaluation engines: each device receipt,
# with its final sponge, equals the host driver's for three (log T, bits) cases.
REGISTER_ENGINES_CUDA = {
    ("binary-jolt-cuda", "device::schedule::registers::tests::device::" + name)
    for name in ("device_read_check_matches_the_host", "device_value_evaluation_matches_the_host")
}
# Keccak GKR backend parity with the CPU prover. The instance point mixes binary equality
# coordinates with field values whose upper limb is nonzero, for the sm_120 CLMAD lowering.
KECCAK_RESIDENT_BOUNDED = {
    ("binary-jolt-cuda", "keccak_gkr::resident::tests::device::resident_" + name + "_bounded")
    for name in ("zero", "partial", "placement", "failure", "shared", "replay")
} | {
    ("binary-jolt-cuda", "keccak_gkr::records::tests::device::" + name + "_bounded")
    for name in ("single", "revision", "shorter", "sponge", "short", "empty_corner", "corrupt",
                 "admitted", "retry", "empty_scatter")
} | {
    ("binary-jolt-cuda", "keccak_gkr::early::tests::early_bounded"),
    ("binary-jolt-cuda", "keccak_gkr::split::tests::split_bounded"),
}
KECCAK_GKR_CUDA = {
    ("binary-jolt-cuda", "keccak_gkr::resident::tests::device::resident_" + name + "_large")
    for name in ("boundary", "sparse", "reference", "dense")
} | {
    ("binary-jolt-cuda", "keccak_gkr::tests::" + name) for name in (
        "cuda_wrapper_matches_cpu",
        "cuda_mixed_partitions_match_cpu_above_log18",
        "cuda_gkr_matches_cpu_across_depths",
    )
}

PIPELINE_PROVER = {
    *(("binary-jolt-prover", f"plane::replay::tests::{name}") for name in (
        "replay_emits_immutable_rows_with_successor_and_segment_boundary_pcs",
        "replay_destination_failure_stops_before_later_semantic_fault",
        "fact_sheet_tests::wide_replay_writes_one_sheet_and_refuses_extra_sheet_buffers",
    )),
    *(("binary-jolt-prover::pipeline_metrics", name) for name in (
        "serialization_terminal_preserves_execution_and_rejects_empty_or_invalid_bytes",
        "serializer_error_disposes_host_result_and_keeps_its_typed_cause",
        "setup_before_trace_is_inside_pipeline_and_pretrace_refusal_has_no_proof",
        "failure_receipt_escapes_transport_strings",
        "common_intervals_preserve_historical_clock_and_observed_work",
    )),
    *(("binary-jolt-prover::host_cpu_time", name) for name in (
        "rusage_raw_samples_preserve_user_system_and_negative_errors",
        "top_level_stage_cpu_never_adds_nested_span_cpu",
        "overlapping_process_intervals_are_unavailable",
        "process_rusage_includes_worker_cpu",
    )),
    *(("binary-jolt-prover::host_work", name) for name in (
        "fixed20_inventory_preserves_trace_and_residual_payload_contracts",
        "proof_only_inventory_excludes_fixture_passes_from_measured_interval",
    )),
}

PIPELINE_PROVER |= {("binary-jolt-prover::host_work", "host_work::tests::pipeline_trace_pinned_inventory_keeps_residual_mirrors_and_zero_second_replay")} | {
    ("binary-jolt-prover", "plane::replay::incremental::" + name) for name in (
        "tests::incremental_replay_emits_literal_successors_digits_bits_and_final_state",
        "tests::incremental_replay_faults_and_callback_unwinds_close_the_builder",
        "tests::incremental_replay_refuses_early_finish_and_unsupported_geometry",
        "state_tests::incremental_replay_updates_register_and_ram_xor_state_from_literal_facts",
    )
} | {
    (PROVER_BINARY, "ingress::" + name) for name in (
        "pipeline_trace_production_workload_has_literal_public_outputs_and_reuses_input_7_8_7",
        "pipeline_trace_incremental_production_proofs_match_cpu_for_public_and_committed_programs",
    )
}
PIPELINE_PCS = {("binary-jolt-pcs", "backend::tests::" + name) for name in (
    "rowless_commit_shapes_match_row_based_planning",
    "rowless_commit_shape_preserves_domain_failure",
)}
PIPELINE_KERNELS = {("binary-jolt-kernels", "source::trace::tests::rowless_trace_shape_uses_replay_structural_errors")}
PIPELINE_TRACE = {
    ("binary-jolt-trace", "adapt::tests::incremental::" + name) for name in (
        "incremental_facts_preserve_literal_rows_and_canonical_padding_across_chunks",
        "incremental_empty_one_and_failed_stall_do_not_emit_unchecked_padding",
        "incremental_first_semantic_error_suppresses_later_delivery_but_counts_rows",
        "incremental_resource_and_checked_size_failures_stop_immediately",
    )
} | {
    ("binary-jolt-trace::programs", "incremental::" + name) for name in (
        "production_incremental_tracer_replays_canonical_rows_on_one_and_four_threads",
        "production_incremental_trace_fault_wins_deferred_semantics_but_not_resource_failure",
        "incremental_adapter_rejects_a_missing_stall_before_emitting_padding",
    )
}

# Hosted CI runs these nonignored package cases through named contract and proof-golden jobs in binary-jolt-cuda.yml.
HOSTED_PIPELINE_PROVER = {
    case for case in PIPELINE_PROVER if case[0] in ("binary-jolt-prover", PROVER_BINARY)
}
PIPELINE_PROVER -= HOSTED_PIPELINE_PROVER
HOSTED_REQUIRED = {
    "hosted-pipeline-prover": HOSTED_PIPELINE_PROVER,
    "pipeline-prover": PIPELINE_PROVER,
    "pipeline-pcs": PIPELINE_PCS,
    "pipeline-kernels": PIPELINE_KERNELS,
    "pipeline-trace": PIPELINE_TRACE,
}
HOSTED_CASE_SHARDS = {}
# These fixtures run in plain CUDA. The sanitizer inventory registers compact versions.
SANITIZER_PLAIN_ONLY = {
    ("binary-jolt-cuda", "backend::memory::read::tests::native_straddle_read_value_transcript"),
    ("binary-jolt-cuda", "keccak_gkr::tests::cuda_wrapper_matches_cpu_bounded"),
    ("binary-jolt-cuda", "keccak_gkr::tests::cuda_gkr_matches_cpu_bounded"),
}

BOUNDED_CUDA = KECCAK_RESIDENT_BOUNDED | HOSTED_BYTECODE_CUDA | FAMILY_RECIPES_CUDA | REGISTER_ENGINES_CUDA
# The recursion node prover against the CPU node prover, plain and under every sanitizer tool.
RECURSION_CUDA = {("binary-jolt-recursion", "node::gpu::tests::gpu_node_matches_cpu")}

REQUIRED = {
    "cuda": BOUNDED_CUDA | KECCAK_GKR_CUDA | SANITIZER_PLAIN_ONLY,
    "bounded-cuda": BOUNDED_CUDA,
    "recursion": RECURSION_CUDA,
    "grinding-cuda": {("binary-jolt-cuda", name) for name in (
        "device::whir::nonce_search::tests::grind_plan_refuses_invalid_nonce_and_batch_geometry",
        "device::whir::nonce_search::tests::grind_cursor_bound_includes_partial_batch_and_worker_exit_claims",
    )},
    "grinding-pcs": {("binary-jolt-pcs", name) for name in (
        "open::numeric::compatibility::terminal_opening_with_positions_search_matches_open_bytes_and_transcript",
        "open::tail_tests::closing_tail_uses_each_scheduled_grinding_site",
        "open::tests::opening_nonce_faults_have_exact_variants_and_wire_bounds",
    )},
}
BOUNDED_TOOL_MODES = tuple(f"bounded-cuda-{tool}" for tool in SANITIZERS)
for mode in BOUNDED_TOOL_MODES:
    REQUIRED[mode] = BOUNDED_CUDA

DROP_IN_BUCKETS = {
    "cuda": ("cuda",),
    "bounded-cuda": ("cuda", "bounded-cuda", *BOUNDED_TOOL_MODES),
    "bounded-cuda-memcheck-racecheck-initcheck": (
        "cuda", "bounded-cuda-memcheck", "bounded-cuda-racecheck", "bounded-cuda-initcheck",
    ),
    **{mode: ("cuda", mode) for mode in BOUNDED_TOOL_MODES},
}
CUDA_BINARY_ID = re.compile(r"binary-jolt-cuda(?:::[A-Za-z0-9_-]+)?")
CUDA_TEST_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*")


def unique_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_cuda_drop_ins(directory, base_cases):
    """Read registrations by filename and bucket, checking identities against all existing suites."""
    try:
        paths = sorted(directory.iterdir())
    except FileNotFoundError:
        return {}
    except OSError as error:
        raise ValueError(f"cannot read CUDA registry directory {directory}: {error}") from error
    seen = {case: {(None, None): "the hardcoded inventory"} for case in base_cases}
    drop_ins = {}
    for path in paths:
        if not path.name.endswith(".json"):
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_json_keys)
        except (OSError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error
        if not isinstance(document, dict):
            raise ValueError(f"{path}: expected a JSON object of CUDA buckets")
        buckets = drop_ins[path.name] = {}
        for bucket, rows in document.items():
            if bucket not in DROP_IN_BUCKETS:
                raise ValueError(f"{path}: unknown CUDA bucket {bucket!r}")
            if not isinstance(rows, list):
                raise ValueError(f"{path}: bucket {bucket!r} must contain an array of test identities")
            cases = buckets[bucket] = set()
            for index, row in enumerate(rows):
                location = f"{path}: {bucket}[{index}]"
                if (not isinstance(row, list) or len(row) != 2
                        or not all(isinstance(field, str) for field in row)):
                    raise ValueError(f"{location}: expected [binary ID, test name] strings")
                binary, name = row
                if not CUDA_BINARY_ID.fullmatch(binary) or not CUDA_TEST_NAME.fullmatch(name):
                    raise ValueError(f"{location}: invalid CUDA test identity {row!r}")
                case = binary, name
                registrations = seen.setdefault(case, {})
                for (previous_path, previous_bucket), previous_location in registrations.items():
                    if (previous_path != path or previous_bucket == bucket
                            or previous_bucket not in BOUNDED_TOOL_MODES or bucket not in BOUNDED_TOOL_MODES):
                        raise ValueError(f"{location}: duplicate CUDA test identity {case!r} already in {previous_location}")
                registrations[path, bucket] = location
                cases.add(case)
    return drop_ins


RESIDENT_WHIR = {
    ("binary-jolt-cuda", "device::whir::tests::join::device_resident_static_prefixes"),
    ("binary-jolt-cuda", "device::whir::tests::levels::device_compact_bridge_tables_match_definitions"),
}

_drop_ins = load_cuda_drop_ins(
    Path(__file__).resolve().with_name("cuda_inventory"),
    RESIDENT_WHIR.union(*REQUIRED.values(), *HOSTED_REQUIRED.values()),
)
DROP_IN_REQUIRED = {mode: set() for modes in DROP_IN_BUCKETS.values() for mode in modes}
for _mode in DROP_IN_BUCKETS["bounded-cuda"]:
    DROP_IN_REQUIRED[_mode].update(RESIDENT_WHIR)
for _buckets in _drop_ins.values():
    for _bucket, _cases in _buckets.items():
        for _mode in DROP_IN_BUCKETS[_bucket]:
            DROP_IN_REQUIRED[_mode].update(_cases)
for _mode, _cases in DROP_IN_REQUIRED.items():
    REQUIRED[_mode] = REQUIRED[_mode] | _cases

_trace_expansion = _drop_ins.get("trace-expansion.json", {})
TRACE_EXPANSION_BOUNDED_CUDA = _trace_expansion.get("bounded-cuda", set())
TRACE_EXPANSION_CUDA = TRACE_EXPANSION_BOUNDED_CUDA | _trace_expansion.get("cuda", set())


def case_selection(cases):
    """Build a nextest filter from exact test identities in a package archive."""
    return " | ".join(
        f"({'binary(=' + binary.split('::', 1)[1] + ')' if '::' in binary else 'kind(lib)'}"
        f" & test(={name}))"
        for binary, name in sorted(cases)
    )


def mode_cases(mode, modes, *, native=False):
    if mode not in modes:
        available = (["native-cuda"] if native else []) + sorted(modes)
        raise ValueError(f"unknown CUDA selection {mode!r}. Available modes: {', '.join(available)}")
    return modes[mode]


def selection(mode):
    if mode == "native-cuda":
        return "all()"
    return case_selection(mode_cases(mode, REQUIRED | HOSTED_REQUIRED, native=True))


CUDA_SCOPE_ROOT = "crates/binary-jolt-cuda/"
CUDA_SCOPE_SURFACES = (
    (("cuda/keccak_gkr/", "src/keccak_gkr.rs", "src/keccak_gkr/"),
     "kind(lib) & test(/^keccak_gkr::/)"),
    (("cuda/whir/", "src/device/whir.rs", "src/device/whir/"),
     "kind(lib) & test(/^device::whir::/)"),
    (("cuda/device/router_cycles.cu", "cuda/device/router_cycles/",
      "cuda/device/router_slots.cu", "cuda/device/router_slots/",
      "src/device/schedule/router_cycles.rs", "src/device/schedule/router_cycles/",
      "src/device/schedule/router_slots.rs", "src/device/schedule/router_slots/"),
     "kind(lib) & test(/^device::schedule::(router_cycles|router_slots|ram|registers)::/)"),
    (("cuda/ram/", "cuda/device/ram.cu", "src/device/schedule/ram.rs", "src/device/schedule/ram/"),
     "kind(lib) & test(/^(device::schedule::ram|backend::memory::read)::/)"),
    (("cuda/device/bytecode.cu", "src/device/schedule/bytecode.rs", "src/device/schedule/bytecode/"),
     "kind(lib) & test(/^device::schedule::bytecode::/)"),
)


def surface_selection(path):
    if not path.startswith(CUDA_SCOPE_ROOT):
        return None
    relative = path.removeprefix(CUDA_SCOPE_ROOT)
    # The shared device scheduler also calls WHIR's grinding kernels.
    if relative == "cuda/whir/grind.cuh" or (relative.startswith("cuda/device/") and relative.endswith(".cuh")):
        return None
    for paths, expression in CUDA_SCOPE_SURFACES:
        if relative in paths or any(relative.startswith(prefix) for prefix in paths if prefix.endswith("/")):
            return expression
    return None


def scope_plan(scope, base=""):
    """Select known CUDA surfaces from the committed changes since the merge base."""
    if scope == "full":
        return {"scope": "full"}
    if scope != "changed":
        raise ValueError("--sanitizer-scope (NATIVE_SANITIZER_SCOPE) must be full or changed")
    if not base:
        raise ValueError("--scope-base (NATIVE_SANITIZER_SCOPE_BASE) is required for changed scope")

    def git(*arguments):
        result = subprocess.run(["git", *arguments], capture_output=True)
        if result.returncode:
            raise ValueError(f"cannot determine changed sanitizer scope for {base!r} ({arguments[0]} failed)")
        return os.fsdecode(result.stdout)

    revision = git("rev-parse", "--verify", "--end-of-options", base + "^{commit}").strip()
    merge_base = git("merge-base", revision, "HEAD").strip()
    paths = git("diff", "--name-only", "-z", "--no-renames", "--no-relative", merge_base, "HEAD", "--")
    changed = sorted(filter(None, paths.split("\0")))
    plan = {"scope": "changed", "base": base, "merge_base": merge_base, "paths": changed}
    selections = {path: surface_selection(path) for path in changed if not path.endswith(".md")}
    unmapped = [path for path, expression in selections.items() if expression is None]
    if unmapped:
        return dict(plan, scope="full", unmapped=unmapped)
    if not selections:
        return dict(plan, scope="full")
    return dict(plan, selection=" | ".join(f"({part})" for part in sorted(set(selections.values()))))


def scoped_sanitizer_filter(mode):
    path = os.environ.get("NATIVE_SANITIZER_SCOPE_FILE")
    if mode not in BOUNDED_TOOL_MODES or not path:
        return None
    plan = json.loads(Path(path).read_text())
    if plan["scope"] == "changed":
        expression = plan["selection"]
        if any(filter_matches(expression, *case) for case in REQUIRED[mode]):
            return expression
    return None


def sanitizer_selection(mode, runner_filter):
    """Extend the native runner's filter with the cases registered for this tool."""
    cases = (mode_cases(mode, DROP_IN_REQUIRED) | FAMILY_RECIPES_CUDA
             | HOSTED_BYTECODE_CUDA | KECCAK_RESIDENT_BOUNDED)
    expression = f"{runner_filter} | {case_selection(cases)}"
    if scope := scoped_sanitizer_filter(mode):
        return f"({expression}) & ({scope})"
    return expression


def ci_coverage(workflow):
    required_features = {"binary-jolt-" + package: set(features.split(","))
                         for package, features in digest_contract("sha3")["features"].items()}
    return hosted_ci_coverage(workflow, HOSTED_REQUIRED, required_features, HOSTED_CASE_SHARDS)


def benchmark_default(path):
    runs = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if (len(runs) != 1 or runs[0].get("kind") != "run"
            or runs[0].get("route") != "auto" or runs[0].get("log_t") != 25
            or runs[0].get("geometry") != "fixed20"
            or runs[0].get("cpu_oracle_skipped") is not True):
        sys.exit("default CUDA benchmark must select automatic program proving")
    return dict(cells=1, route="auto", geometry="fixed20")


def default_route_records(path):
    proofs = [record for line in Path(path).read_text().splitlines()
              if (record := json.loads(line)).get("kind") == "device_trace_proof"]
    if (len(proofs) != 2 or {(p.get("session"), p.get("proof")) for p in proofs} != {(0, 0), (0, 1)}
            or any(p.get("route") != "device" or p.get("log_t") != 25
                   or p.get("geometry") != "fixed20" or p.get("verified") is not True
                   or p.get("expected_public_output_matches") is not True
                   or type(p.get("proof_bytes")) is not int or p["proof_bytes"] <= 0
                   or not re.fullmatch(r"[0-9a-f]{64}", p.get("proof_sha256", ""))
                   for p in proofs)):
        sys.exit("default program proof qualification is incomplete or invalid")
    return dict(proofs=len(proofs), status="passed")


def check_production_ingress(record):
    ingress = record["ingress"]
    requested = ingress["requested"]
    if requested not in {"pinned", "production-materialized"}:
        raise ValueError("unknown production ingress")
    selected = "cpu" if record["route"] == "cpu" else requested
    if ingress["selected"] != selected or ingress["emitter"] != "SourceTracerBackend":
        raise ValueError("production ingress selection or emitter mismatch")
    if record["program_mode"] not in {"public", "committed"}:
        raise ValueError("production program semantics omitted")
    digest(record["workload_identity"], "production workload identity")
    digest(record["input_sha256"], "production input digest")
    receipt = record.get("pinned_ingress")
    if requested != "pinned" or record["route"] == "cpu":
        if receipt is not None:
            raise ValueError("CPU or materialized ingress invented pinned DMA")
        return
    if record["log_rows"] != record["log_t"] or not 7 <= record["log_rows"] <= 25:
        raise ValueError("production ingress changed its accepted padded geometry")
    cycles = 1 << record["log_rows"]
    for key in ("slots", "slab_bytes", "accepted_bytes", "completed_bytes", "pageable_copy_bytes", "submitted_tiles", "max_tile_rows"):
        count(receipt[key], key)
    for key in ("host_mirror_capacity_bytes", "host_mirror_write_bytes", "host_mirror_zero_init_bytes", "host_mirror_copy_bytes"):
        count(receipt[key], key)
    if (receipt["host_mirror_capacity_bytes"] < cycles * 88 or receipt["host_mirror_write_bytes"] != cycles * 88
            or receipt["host_mirror_zero_init_bytes"] != 0 or receipt["host_mirror_copy_bytes"] != 0):
        raise ValueError("pinned ingress mirror accounting mismatch")
    if (receipt["clock_origin"] != "transport_entry" or receipt["slots"] != 2
            or receipt["slab_bytes"] != 16 << 20
            or receipt["accepted_bytes"] != cycles * 88
            or receipt["completed_bytes"] != cycles * 88
            or receipt["pageable_copy_bytes"] != 0
            or receipt["submitted_tiles"] != (cycles + (1 << 17) - 1) // (1 << 17)
            or receipt["max_tile_rows"] != min(cycles, 1 << 17)):
        raise ValueError("pinned ingress payload, slot or tile contract mismatch")
    times = [count(receipt[key], key) for key in
             ("first_fill_ns", "first_submit_ns", "last_fence_ns", "trace_seal_ns")]
    if (times[0] > times[1] or times[1] > times[2] or times[0] > times[3]
            or count(receipt["unhidden_tail_ns"], "unhidden tail") != max(times[2] - times[3], 0)):
        raise ValueError("pinned ingress timestamps do not establish bounded completion")
    for key in ("acquisition_ns", "blocked_acquisition_ns", "slab_fence_wait_ns", "worker_join_ns", "blocked_submission_ns", "slab_fence_waits", "blocked_acquisitions"):
        count(receipt[key], key)
    if receipt["submitted_tiles"] > receipt["slots"]:
        first = count(receipt["first_reuse_fence_ns"], "first reuse fence")
        last = count(receipt["last_reuse_fence_ns"], "last reuse fence")
        if not times[1] <= first <= last <= times[2] or first >= times[3]:
            raise ValueError("production ingress did not complete DMA during emission")
    fill_status = receipt["fill_time_status"]
    if fill_status == "observed":
        count(receipt["fill_ns"], "canonical fill time")
    elif fill_status == "requires-device-timing":
        if receipt["fill_ns"] is not None:
            raise ValueError("ingress invented disabled fill timing")
    else:
        raise ValueError("unknown ingress fill timing status")


def check_production_host_work(record):
    passes = copy.deepcopy(record["host_trace_work"])
    by_name = {entry["name"]: entry for entry in passes}
    cycles = 1 << record["log_rows"]
    pinned = record["ingress"]["requested"] == "pinned"
    source = by_name["source_trace_emission"]["observed_elements"]
    if type(source) is not int or not 0 < source <= cycles:
        raise ValueError("invalid production source count")
    for name in ("source_trace_emission", "source_adaptation_facts"):
        entry = by_name[name]
        if entry["measurement"]["status"] != "verified_source_summary" or entry["observed_elements"] != source:
            raise ValueError("production source observation missing")
        entry.update(observed_elements=entry["extent_elements"], pass_executions=1,
                     measurement=dict(status="known_successful_path"))
    if pinned:
        if by_name["source_adaptation_facts"]["category"] != "canonical_emission_transient_fact":
            raise ValueError("production transient adaptation was reclassified")
        by_name["source_adaptation_facts"]["category"] = "witness_dependent"
        for name, old in (("canonical_emission_words_and_digits", "witness_replay_words_and_digits"),
                          ("canonical_emission_bits", "witness_replay_bits")):
            entry = by_name[name]
            if (entry["category"] != "canonical_emission" or entry["measurement"]["status"] != "verified_source_summary"
                    or entry["observed_elements"] != cycles):
                raise ValueError("canonical emission observation missing")
            entry.update(name=old, category="witness_dependent", pass_executions=1,
                         measurement=dict(status="known_successful_path"))
        cpu = record["route"] == "cpu"
        for name, elements, written in (
            ("residual_host_mirror_row_stores", cycles, cycles * 88),
            ("residual_host_mirror_zero_initialization", cycles if cpu else 0, cycles * 88 if cpu else 0),
            ("residual_host_bits_arc_conversion", cycles if cpu else 0, cycles * 32 if cpu else 0),
            ("second_fact_replay", 0, 0), ("materialized_cycle_facts_storage", 0, 0)):
            entry = by_name[name]
            if (entry["category"] != "residual_host_witness" or entry["observed_elements"] != elements
                    or entry["written_bytes"] != written or entry["pass_executions"] != int(elements != 0)
                    or entry["measurement"]["status"] != "verified_emission_path"):
                raise ValueError("pinned ingress hid residual host work")
        entry = by_name["pageable_upload_encoding_and_copy"]
        if entry["measurement"]["status"] != "direct_pinned_destination" or entry["observed_elements"] != 0 or entry["pass_executions"] != 0:
            raise ValueError("pinned ingress retained pageable staging")
    check_host_work(passes)


def number(value, name, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f"invalid {name}")
    return value


def same(left, right, name):
    if not math.isclose(left, right, rel_tol=1e-8, abs_tol=2e-9):
        raise ValueError(f"inconsistent {name}")


def count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {name}")
    return value


def check_device(accounting):
    if type(accounting["version"]) is not int or accounting["version"] != 1:
        raise ValueError("unsupported device accounting version")
    for direction in ("h2d", "d2h"):
        accepted = count(accounting[f"{direction}_accepted_bytes"], "accepted DMA bytes")
        completed = count(accounting[f"{direction}_completed_bytes"], "completed DMA bytes")
        if completed != accepted:
            raise ValueError("successful pipeline has unsettled DMA")
    attempted = count(accounting["launch_attempts"], "launch attempts")
    accepted = count(accounting["launches_accepted"], "accepted launches")
    completed = count(accounting["launches_completed"], "completed launches")
    if not 0 < completed == accepted <= attempted:
        raise ValueError("native pipeline has invalid launch completion evidence")
    for key in ("device_dependencies", "query_attempts", "queries_failed"):
        count(accounting[key], key)
    if accounting["queries_failed"] > accounting["query_attempts"]:
        raise ValueError("query failures exceed attempted queries")
    for key in ("d2d_bytes", "control_argument_bytes", "implicit_runtime_waits",
                "thread_joins", "publication_waits", "stage_attribution"):
        if accounting[key] is not None:
            raise ValueError("unobserved device effects were fabricated")
    if accounting.get("payload_roles") is not None:
        raise ValueError("unobserved payload roles were fabricated")
    waits = accounting["waits"]
    if not waits:
        raise ValueError("native pipeline omitted physical wait evidence")
    ids = set()
    for wait in waits:
        identity = count(wait["call_id"], "physical wait identity")
        if identity in ids:
            raise ValueError("duplicate physical wait identity")
        ids.add(identity)
        if wait["event_id"] is not None:
            count(wait["event_id"], "physical wait event")
        if wait["kind"] not in {"event_fence", "slab_fence", "stream", "slab_acquisition", "diagnostic"}:
            raise ValueError("unknown physical wait kind")
        if type(wait["completed"]) is not bool:
            raise ValueError("physical wait is not final at pipeline return")
        number(wait["wall_s"], "physical wait wall")
    expected = dict(
        physical_waits_attempted=len(waits),
        physical_waits_completed=sum(wait["completed"] for wait in waits),
        physical_waits_failed=sum(not wait["completed"] for wait in waits),
    )
    for key, value in expected.items():
        if count(accounting[key], key) != value:
            raise ValueError("physical wait totals differ from actual calls")
    same(number(accounting["physical_wait_wall_s"], "physical wait total wall"),
         sum(wait["wall_s"] for wait in waits), "physical wait total wall")


def cpu_usage(usage):
    if usage.get("status") != "available":
        raise ValueError("CPU clock unavailable")
    user, system, total = (number(usage[name], name)
                           for name in ("user_s", "system_s", "total_s"))
    same(total, user + system, "CPU sum")
    return user, system


def cpu_sample(sample):
    values = []
    for kind in ("user", "system"):
        seconds = sample[f"{kind}_sec"]
        micros = sample[f"{kind}_usec"]
        if (type(seconds) is not int or type(micros) is not int
                or seconds < 0 or not 0 <= micros < 1_000_000):
            raise ValueError("invalid raw rusage sample")
        values.append(seconds + micros / 1_000_000)
    return values


def check_cpu(record):
    host = record["host_cpu"]
    raw = [cpu_sample(host[key]) for key in
           ("raw_start", "raw_proof_entry", "raw_proof_return", "raw_terminal")]
    if any(end < start for before, after in zip(raw, raw[1:])
           for start, end in zip(before, after)):
        raise ValueError("nonmonotonic raw rusage")
    pipeline = cpu_usage(host["pipeline"])
    if sum(pipeline) <= 0:
        raise ValueError("pipeline CPU is falsely zero")
    proof = cpu_usage(host["proof"])
    for actual, start, end in ((pipeline, raw[0], raw[-1]), (proof, raw[1], raw[2])):
        for reported, before, after in zip(actual, start, end):
            same(reported, after - before, "raw CPU delta")
    stages = record.get("stage_cpu") or {}
    attributed = [0.0, 0.0]
    intervals = []
    for stage in stages.values():
        usage = cpu_usage(stage["host_cpu"])
        same(number(stage["host_cpu_s"], "stage CPU"), sum(usage), "stage CPU")
        if stage["attribution"] != "disjoint_top_level_process_rusage":
            raise ValueError("unsupported CPU attribution")
        interval_sum = [0.0, 0.0]
        if not stage["raw_intervals"]:
            raise ValueError("stage CPU omitted raw intervals")
        for interval in stage["raw_intervals"]:
            start, end = cpu_sample(interval["start"]), cpu_sample(interval["end"])
            if any(after < before for before, after in zip(start, end)):
                raise ValueError("nonmonotonic stage CPU samples")
            actual = cpu_usage(interval["cpu"])
            for index, (value, before, after) in enumerate(zip(actual, start, end)):
                same(value, after - before, "stage raw CPU delta")
                interval_sum[index] += value
            intervals.append((sum(start), sum(end)))
        for total, sampled in zip(usage, interval_sum):
            same(total, sampled, "stage interval sum")
        for index, value in enumerate(usage):
            attributed[index] += value
    intervals.sort()
    if (any(end > next_start for (_, end), (next_start, _) in zip(intervals, intervals[1:]))
            or any(start < sum(raw[0]) or end > sum(raw[-1]) for start, end in intervals)):
        raise ValueError("stage process intervals overlap or escape the pipeline")
    remainder = cpu_usage(host["unattributed"])
    for total, owned, unowned in zip(pipeline, attributed, remainder):
        same(total, owned + unowned, "exclusive CPU attribution")


def check_verification_cpu_interval(previous, qualification):
    for name in ("verification", "proof_digest"):
        interval = qualification[name]
        start, end = (cpu_sample(interval[key]) for key in ("raw_start", "raw_end"))
        if any(value < before or after < value
               for before, value, after in zip(previous, start, end)):
            raise ValueError("qualification CPU overlaps the pipeline or is nonmonotonic")
        for value, before, after in zip(cpu_usage(interval["host_cpu"]), start, end):
            same(value, after - before, "qualification CPU delta")
        previous = end


def check_host_work(passes):
    required = {
        "source_trace_emission": "trace_emission_exemption",
        "source_adaptation_facts": "witness_dependent",
        "witness_replay_words_and_digits": "witness_dependent",
        "witness_replay_bits": "witness_dependent",
        "source_cycle_validation_and_common_group_stores": "witness_dependent",
        "original_inc_bridge": "witness_bulk_bridge",
        "original_ram_address_weights_bridge": "witness_bulk_bridge",
        "router_row_weights_bridge": "witness_bulk_bridge",
        "register_read_weights_bridge": "witness_bulk_bridge",
        "ram_output_final_image_fold": "witness_dependent",
        "memory_bytecode_tables_and_reductions": "witness_dependent",
    }
    by_name = {entry["name"]: entry for entry in passes}
    if len(by_name) != len(passes) or not required.keys() <= by_name.keys():
        raise ValueError("residual host-work inventory is incomplete or duplicated")
    for name, category in required.items():
        entry = by_name[name]
        if entry["category"] != category:
            raise ValueError("residual host work was reclassified as exempt")
        number(entry["extent_elements"], "host work extent", positive=True)
        if entry["payload_extent_bytes"] is not None:
            number(entry["payload_extent_bytes"], "host payload extent")
        measured = entry["measurement"]
        if measured["status"] == "known_successful_path":
            number(entry["observed_elements"], "observed host elements")
            number(entry["pass_executions"], "host pass count")
        elif measured["status"] == "unavailable":
            if (not measured["reason"] or entry["observed_elements"] is not None
                    or entry["pass_executions"] is not None):
                raise ValueError("unavailable host work was silently zeroed")
        else:
            raise ValueError("unknown host-work measurement status")
    for name in ("source_trace_emission", "source_adaptation_facts",
                 "witness_replay_words_and_digits", "witness_replay_bits",
                 "source_cycle_validation_and_common_group_stores"):
        entry = by_name[name]
        if (entry["measurement"]["status"] != "known_successful_path"
                or entry["observed_elements"] != entry["extent_elements"]
                or entry["pass_executions"] != 1):
            raise ValueError("fresh materialized pipeline omitted a host witness pass")


def digest(value, name):
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in value)):
        raise ValueError(f"invalid {name}")
    return value.lower()


READ_REPLY_EXEMPTION = dict(
    name="constant-size-transcript-read-replies",
    register_correlation_bytes=1024,
    ram_packed_bytes=128,
    final_pairs_bytes=64,
)


def check_common_intervals(record, pipeline):
    common = pipeline["common_intervals"]
    if type(common["version"]) is not int or common["version"] != 1:
        raise ValueError("unsupported common interval version")
    if record["trace_timing"] is not True or record["guest"] != "production-loop":
        raise ValueError("new source measurements lack instrumentation identity")
    digest(record["elf_sha256"], "source ELF digest")
    topology = ("local_pool_worker" if record["ingress"]["requested"] == "pinned" and record["route"] != "cpu"
                else "main_thread_with_global_pool")
    if record["source_caller_topology"] != topology:
        raise ValueError("source caller topology disagrees with the production route")
    if record["timing"] not in {"normal", "stage", "device", "stage,device", "cpu", "stage,cpu", "device,cpu", "stage,device,cpu"}:
        raise ValueError("invalid pipeline instrumentation selection")
    names = ("t_trace_log_start", "t_trace_done", "t_adapter_replay_done", "t_ready")
    stamps = [number(common[name], name) for name in names]
    times = pipeline["timestamps"]
    if (stamps[0] < times["t_trace_start"]
            or any(end < start for start, end in zip(stamps, stamps[1:]))
            or stamps[-1] > times["t_proof_return"]):
        raise ValueError("invalid common interval order")
    kind = "first_consumer" if record["route"] == "cpu" else "device"
    if common["ready_kind"] != kind or common["ready_status"] != "observed":
        raise ValueError("common ready endpoint disagrees with route")
    for name, expected in (
        ("source_trace_wall_s", stamps[1] - stamps[0]),
        ("trace_adapter_replay_wall_s", stamps[2] - stamps[0]),
        ("residual_after_source_s", stamps[3] - stamps[1]),
        ("trace_to_ready_s", stamps[3] - stamps[0]),
        ("proof_body_s", times["t_proof_return"] - stamps[3]),
        ("total_s", times["t_pipeline_terminal"]),
    ):
        same(number(common[name], name), expected, name)
    source = number(common["caller_exclusive_source_s"], "exclusive source wall")
    sink = number(common["sink_callbacks_s"], "sink callback wall")
    if source > common["source_trace_wall_s"] + 2e-9 or sink > stamps[2] - stamps[0] + 2e-9:
        raise ValueError("source or sink wall escapes its interval")
    if (common["overlap"] != "source_workers_can_overlap_synchronous_sink_callbacks"
            or common["caller_exclusive_source_definition"] != "source_started_to_source_done_minus_synchronous_sink_push_wall"
            or common["sink_callbacks_definition"] != "synchronous_sink_push_and_finish_wall_including_replay_and_emission"):
        raise ValueError("source timing omitted its overlapping-span definitions")
    counters = pipeline["trace_counters"]
    for name in ("source_rows", "rows_emitted", "source_bytes_produced", "source_instruction_visits",
                 "adaptation_rows", "fact_bytes_produced", "replay_rows", "canonical_bytes_produced",
                 "trace_h2d_accepted_bytes", "trace_h2d_completed_bytes"):
        count(counters[name], name)
    rows = 1 << record["log_t"]
    if not 0 < counters["source_rows"] <= counters["rows_emitted"] == rows:
        raise ValueError("invalid emitted source or canonical row counts")
    if counters["source_bytes_produced"] != 80 * counters["source_rows"]:
        raise ValueError("source bytes do not match observed source rows")
    if counters["adaptation_rows"] != rows or counters["replay_rows"] != rows:
        raise ValueError("source adaptation or canonical replay omitted rows")
    by_name = {entry["name"]: entry for entry in record["host_trace_work"]}
    facts = by_name["source_adaptation_facts"]
    fact_rows = count(facts["extent_elements"], "fact inventory extent")
    fact_bytes = count(facts["payload_extent_bytes"], "fact inventory payload")
    # The Rust inventory owns CycleFacts' ABI; adaptation also emits padded facts.
    if (fact_rows != counters["source_rows"] or fact_bytes == 0
            or fact_bytes % fact_rows != 0
            or counters["fact_bytes_produced"] != rows * (fact_bytes // fact_rows)):
        raise ValueError("fact produced bytes disagree with the source inventory ABI and padded rows")
    prefix = "canonical_emission" if record["ingress"]["requested"] == "pinned" else "witness_replay"
    canonical_bytes = 0
    # These payload extents come from TraceLayout and BitsRow in the Rust inventory.
    for suffix, extent in (("words_and_digits", rows), ("bits", 1 << record["log_rows"])):
        entry = by_name[f"{prefix}_{suffix}"]
        payload = count(entry["payload_extent_bytes"], f"canonical {suffix} inventory payload")
        if (count(entry["extent_elements"], f"canonical {suffix} inventory extent") != extent
                or payload == 0 or payload % extent != 0):
            raise ValueError("canonical inventory payload disagrees with admitted trace layout")
        canonical_bytes += payload
    if counters["canonical_bytes_produced"] != canonical_bytes:
        raise ValueError("canonical produced bytes disagree with the admitted layout inventory")
    if record["ingress"]["requested"] == "pinned" and record["route"] != "cpu":
        if counters["canonical_bytes_produced"] != record["pinned_ingress"]["completed_bytes"]:
            raise ValueError("canonical produced bytes disagree with the independent transfer ledger")
    if counters["source_instruction_visits"] < counters["source_rows"]:
        raise ValueError("source passes omitted observed source work")
    source_passes = counters["source_instruction_visits"] / counters["source_rows"]
    same(number(counters["source_passes"], "observed source passes", positive=True), source_passes, "source passes")
    passes = counters["trace_passes"]
    for domain, expected in (("source", source_passes), ("adaptation", counters["adaptation_rows"] / rows),
                             ("replay", counters["replay_rows"] / rows)):
        same(number(passes[domain], f"observed {domain} passes"), expected, f"{domain} passes")
    if passes["validation"] is not None:
        raise ValueError("unobserved validation passes were silently zeroed")
    if (counters["trace_passes_scope"] != "source_instruction_visits_adaptation_rows_and_replay_rows"
            or counters["validation_rows"] is not None
            or counters["validation_rows_status"] != "not_observed_separately"
            or counters["h2d_scope"] != "pipeline_start_to_ready"):
        raise ValueError("trace counters hid their observation scope")
    accepted, completed = (counters[f"trace_h2d_{part}_bytes"] for part in ("accepted", "completed"))
    if completed > accepted:
        raise ValueError("trace H2D completions exceed accepted bytes")
    if record["route"] == "cpu":
        if accepted != 0 or completed != 0:
            raise ValueError("CPU route reported device transfers")
    else:
        accounting = record["device_accounting"]
        if (accepted > accounting["h2d_accepted_bytes"]
                or completed > accounting["h2d_completed_bytes"]):
            raise ValueError("trace H2D bytes escape the pipeline accounting window")


def check_pipeline(record):
    if record["kind"] != "pipeline_terminal":
        raise ValueError("pipeline evidence is not an authoritative terminal")
    for key in ("log_t", "log_rows", "threads", "session", "proof"):
        count(record[key], key)
    if record["threads"] == 0 or record["geometry"] not in {"terminating", "fixed20"}:
        raise ValueError("invalid pipeline geometry or workers")
    pipeline = record["pipeline_metrics"]
    if (type(pipeline["version"]) is not int or pipeline["version"] not in {1, 2}
            or pipeline["pipeline_outcome"] != "succeeded"):
        raise ValueError("pipeline has no successful versioned terminal")
    if pipeline["cause"] is not None:
        raise ValueError("successful pipeline has failure cause")
    identity = pipeline["attempt_identity"]
    if type(identity) is not int or identity <= 0:
        raise ValueError("invalid pipeline attempt identity")
    times = pipeline["timestamps"]
    keys = ("t_pipeline_start", "t_trace_start", "t_trace_sealed", "t_prove_entry",
            "t_proof_return", "t_pipeline_terminal")
    stamps = [number(times[key], key) for key in keys]
    if stamps[0] != 0 or any(end < start for start, end in zip(stamps, stamps[1:])):
        raise ValueError("invalid pipeline timestamp order")
    for name, value in (
        ("pre_trace_setup_s", stamps[1] - stamps[0]),
        ("trace_s", stamps[2] - stamps[1]),
        ("prove_body_s", stamps[4] - stamps[3]),
        ("pipeline_total_s", stamps[5] - stamps[0]),
    ):
        same(number(pipeline[name], name, positive=True), value, name)
    pinned = record["ingress"]["requested"] == "pinned"
    if pinned:
        if pipeline["proof_clock"] != "split_entry" or pipeline["prove_total_s"] is not None:
            raise ValueError("pinned pipeline misstated its split proof clock")
    else:
        if pipeline["proof_clock"] != "historical_entry":
            raise ValueError("materialized pipeline changed historical proof clock")
        same(number(pipeline["prove_total_s"], "proof wall", positive=True),
             stamps[4] - stamps[3], "proof wall")
    serialization = number(pipeline["serialization_s"], "checked serialization", positive=True)
    if serialization > stamps[5] - stamps[4] + 2e-9:
        raise ValueError("serialization outside terminal interval")
    ingress = record["ingress"]
    production = ingress["requested"] in {"pinned", "production-materialized"}
    if production:
        check_production_ingress(record)
    elif (ingress["requested"] != "materialized" or ingress["selected"] != "materialized"
            or ingress["emitter"] != "fixture_interpreter"):
        raise ValueError("unsupported or mislabeled pipeline ingress")
    if pipeline["version"] == 2:
        if not production:
            raise ValueError("common source measurements require production ingress")
        check_common_intervals(record, pipeline)
    elif ("common_intervals" in pipeline or "trace_counters" in pipeline
          or (production and record.get("trace_timing") is True)):
        raise ValueError("new common source measurements require receipt version two")
    if type(ingress["source_identity"]) is not int or ingress["source_identity"] != identity:
        raise ValueError("fresh benchmark source is not linked to its pipeline attempt")
    digest(record["program_key"], "pipeline program key")
    execution = pipeline["execution"]
    if record["route"] == "cpu":
        if execution != {"kind": "cpu"}:
            raise ValueError("CPU pipeline invented a CUDA execution")
    elif record["route"] == "composed":
        if execution["kind"] != "cuda" or execution["outcome"] != "Succeeded":
            raise ValueError("pipeline has no successful CUDA execution")
        count(execution["identity"], "CUDA execution identity")
        for key in ("commit_epoch", "outer_epoch"):
            if execution[key] is not None and count(execution[key], key) == 0:
                raise ValueError("invalid CUDA execution epoch")
        if execution["outer_epoch"] is None:
            raise ValueError("composed pipeline omitted its outer epoch")
    else:
        raise ValueError("unsupported qualification pipeline route")
    number(record["pipeline_rss_peak"], "pipeline RSS peak", positive=True)
    if record["route"] != "cpu":
        peaks = record["pipeline_device_peak"]
        for key in ("reserved", "charged", "retiring", "pinned", "pool_used", "pool_reserved"):
            count(peaks[key], f"pipeline {key} peak")
        if peaks["pool_used"] > peaks["pool_reserved"]:
            raise ValueError("pool used peak exceeds reserved peak")
    if record["full_device"] != "pending" or not record["host_trace_work"]:
        raise ValueError("materialized pipeline hid residual host work")
    if record["read_reply_exemption"] != READ_REPLY_EXEMPTION:
        raise ValueError("read-check reply exemption changed its exact shapes")
    if production:
        check_production_host_work(record)
    else:
        check_host_work(record["host_trace_work"])
    if type(record["cpu_time"]) is not bool:
        raise ValueError("missing CPU instrumentation selection")
    if record["cpu_time"]:
        check_cpu(record)
        if record["route"] != "cpu":
            check_device(record["device_accounting"])
    return identity


PIPELINE_SHARED = ("route", "pcs", "log_t", "log_rows", "geometry", "threads",
                   "session", "proof", "program_key")
PIPELINE_OPTIONAL_SHARED = ("timing", "inner", "router_slots", "opening", "composed_cell", "cpu_stages")
PIPELINE_TERMINAL_FIELDS = {"pinned_ingress", "workload_identity", "input_sha256", "program_mode", "pipeline_metrics", "cpu_time", "ingress", "full_device",
                            "read_reply_exemption",
                            "host_trace_work", "host_cpu", "stage_cpu", "device_accounting",
                            "pipeline_rss_peak", "pipeline_device_peak", "memory_unavailable"}
PIPELINE_VERIFICATION = ("verified", "expected_output_checked", "proof_bytes", "proof_sha256", "pipeline_verify_s",
                          "qualification_cpu", "outcome")


def check_verified_pipeline(terminal, proof):
    shared = (*PIPELINE_SHARED, *(key for key in PIPELINE_OPTIONAL_SHARED if key in terminal))
    linked_members = set()
    for member in ("memory_bytecode", "memory_image"):
        if member not in terminal:
            continue
        selection = terminal[member]
        if (type(selection) is not dict or type(proof[member]) is not str
                or type(selection["requested"]) is not str
                or selection["requested"] not in {"cpu", "prefer", "require"}
                or proof[member] != selection["requested"]):
            raise ValueError("proof memory preference differs from terminal selection")
        requested, execution, decision = (selection[key] for key in ("requested", "execution", "decision"))
        if terminal["route"] == "cpu":
            if requested != "cpu" or execution != "cpu" or decision is not None:
                raise ValueError("CPU terminal invented a device memory selection")
        else:
            if type(decision) is not str or decision != proof["outcome"]["decisions"][member]:
                raise ValueError("terminal memory decision differs from linked proof outcome")
            if decision == "Device":
                expected_execution = "device"
            elif decision.startswith("Cpu(") and decision.endswith(")") and len(decision) > 5:
                expected_execution = "cpu"
            else:
                raise ValueError("invalid linked memory execution decision")
            if (execution != expected_execution or (requested == "cpu" and execution != "cpu")
                    or (requested == "require" and execution != "device")):
                raise ValueError("terminal memory execution differs from its decision or preference")
        linked_members.add(member)
    protected = (PIPELINE_TERMINAL_FIELDS | (terminal.keys() - set(shared) - {"kind"})) - linked_members
    if protected & proof.keys():
        raise ValueError("verified proof supplied terminal-owned evidence")
    for key in shared:
        if type(proof[key]) is not type(terminal[key]) or proof[key] != terminal[key]:
            raise ValueError("pipeline terminal and verified proof have different inputs")
    ingress = terminal.get("pinned_ingress")
    if ingress is not None and ((ingress["fill_time_status"] == "observed")
                                != (proof.get("device_timing") == "per_proof")):
        raise ValueError("pinned ingress fill timing differs from proof device timing")
    if "proof_clock" in proof and proof["proof_clock"] != terminal["pipeline_metrics"]["proof_clock"]:
        raise ValueError("cold/warm proof sample changed its proof clock")
    qualification = {key: proof[key] for key in PIPELINE_VERIFICATION if key in proof}
    if (qualification["verified"] is not True
            or qualification["expected_output_checked"] is not True
            or count(qualification["proof_bytes"], "proof bytes") == 0):
        raise ValueError("pipeline proof was not serialized and verified against its expected output")
    digest(qualification["proof_sha256"], "proof SHA-256")
    if (number(qualification["pipeline_verify_s"], "verification wall", positive=True)
            < terminal["pipeline_metrics"]["timestamps"]["t_pipeline_terminal"]):
        raise ValueError("verification excluded part of pipeline")
    if terminal["cpu_time"]:
        check_verification_cpu_interval(cpu_sample(terminal["host_cpu"]["raw_terminal"]),
                                qualification["qualification_cpu"])
    if terminal["route"] == "composed":
        execution = terminal["pipeline_metrics"]["execution"]
        outcome = qualification["outcome"]
        if (any(type(execution[key]) is not type(outcome[key]) or execution[key] != outcome[key] for key in
                ("identity", "commit_epoch", "outer_epoch", "outcome"))
                or outcome["decisions"]["outer"] != "Device"):
            raise ValueError("pipeline is not linked to its successful native proof outcome")
    return qualification


def check_pipeline_sessions(records, terminals, proofs):
    sessions = [record for record in records if record.get("kind") == "session"]
    summaries = [record for record in records if record.get("kind") == "summary"]
    if not sessions and not summaries:
        return
    fields = ("route", "pcs", "log_t", "geometry")
    run_fields = ("composed_cell", "inner", "router_slots", "opening")
    def key(record):
        return (*(record[field] for field in fields), *(record.get(field) for field in run_fields))
    by_id = {terminal["pipeline_metrics"]["attempt_identity"]: terminal for terminal in terminals}
    samples, clocks = {}, {}
    for proof in proofs:
        scope = (*key(proof), proof["session"])
        clock = by_id[proof["pipeline_attempt_identity"]]["pipeline_metrics"]["proof_clock"]
        if scope in clocks and clocks[scope] != clock:
            raise ValueError("session mixes proof clocks")
        clocks[scope] = clock
        if proof["proof_clock"] != clock:
            raise ValueError("session sample changed its proof clock")
        values = samples.setdefault(scope, {})
        if proof["proof"] in values:
            raise ValueError("session repeated a proof sample index")
        values[proof["proof"]] = number(proof["prove_s"], "session proof sample", positive=True)
    seen, medians = set(), {}
    for session in sessions:
        scope = (*key(session), count(session["session"], "session"))
        if scope in seen or scope not in samples:
            raise ValueError("duplicate or unlinked session receipt")
        seen.add(scope)
        clock = clocks[scope]
        if session["proof_clock"] != clock:
            raise ValueError("session changed its proof clock")
        values = samples[scope]
        if sorted(values) != list(range(len(values))) or len(values) < 2:
            raise ValueError("session omitted cold or warm proof samples")
        warm = [values[index] for index in range(1, len(values))]
        same(number(session["cold_s"], "cold sample", positive=True), values[0], "cold sample")
        raw = session["warm_samples_s"]
        if type(raw) is not list or len(raw) != len(warm):
            raise ValueError("session omitted raw warm samples")
        for actual, expected in zip(raw, warm):
            same(number(actual, "warm sample", positive=True), expected, "warm sample")
        median = statistics.median(warm)
        same(number(session["warm_s"], "warm median", positive=True), median, "warm median")
        if clock == "split_entry":
            if (session["prove_total_s"] is not None
                    or session["prove_total_unavailable"] != "split_entry_body_clock"):
                raise ValueError("pinned session relabeled proof body as historical total")
            total_name = "prove_body_s"
        else:
            total_name = "prove_total_s"
        same(number(session[total_name], total_name, positive=True), sum(values.values()), total_name)
        medians.setdefault(key(session), []).append(median)
    if seen != samples.keys():
        raise ValueError("proof samples have no session receipt")
    seen_summaries = set()
    for summary in summaries:
        scope = key(summary)
        if scope in seen_summaries or scope not in medians:
            raise ValueError("duplicate or unlinked summary receipt")
        seen_summaries.add(scope)
        expected_clocks = {clock for session, clock in clocks.items() if session[:-1] == scope}
        if expected_clocks != {summary["proof_clock"]}:
            raise ValueError("summary changed its proof clock")
        values = medians[scope]
        if count(summary["sessions"], "summary sessions") != len(values):
            raise ValueError("summary omitted sessions")
        for name, expected in (("warm_median_of_sessions_s", statistics.median(values)),
                               ("warm_min_s", min(values)), ("warm_max_s", max(values))):
            same(number(summary[name], name, positive=True), expected, name)
    if seen_summaries != medians.keys():
        raise ValueError("sessions have no summary receipt")


def pipeline_records(path, production=None):
    records = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if any(record.get("kind") in {"pipeline_failure", "pipeline_diagnostic_failure"}
           for record in records):
        sys.exit("failed pipeline or diagnostics cannot qualify")
    terminals = [record for record in records if record.get("kind") == "pipeline_terminal"]
    proofs = [record for record in records if record.get("kind") == "proof"]
    if not terminals or not proofs:
        sys.exit("pipeline qualification requires terminal and verified proof receipts")
    try:
        by_id, executions, epochs = {}, set(), set()
        for terminal in terminals:
            identity = check_pipeline(terminal)
            if identity in by_id:
                raise ValueError("duplicate pipeline terminal identity")
            by_id[identity] = terminal
            if terminal["route"] == "composed":
                execution = terminal["pipeline_metrics"]["execution"]
                scope = (terminal["route"], terminal["pcs"], digest(terminal["program_key"], "program key"),
                         *(terminal[key] for key in ("log_t", "log_rows", "geometry", "session")))
                link = (*scope, execution["identity"])
                if link in executions:
                    raise ValueError("CUDA execution reused by another pipeline attempt")
                executions.add(link)
                for name in ("commit_epoch", "outer_epoch"):
                    if execution[name] is not None:
                        link = (*scope, execution[name])
                        if link in epochs:
                            raise ValueError("CUDA epoch reused by another pipeline member")
                        epochs.add(link)
        seen = set()
        for proof in proofs:
            identity = count(proof["pipeline_attempt_identity"], "verified proof pipeline identity")
            if identity in seen:
                raise ValueError("duplicate verified proof for pipeline attempt")
            seen.add(identity)
            terminal = by_id[identity]
            check_verified_pipeline(terminal, proof)
        if seen != by_id.keys():
            raise ValueError("pipeline terminal has no verified proof receipt")
        check_pipeline_sessions(records, terminals, proofs)
        if production is not None:
            measurement, ingress, program = production
            if len({t["workload_identity"] for t in terminals}) != 1 or len({t["input_sha256"] for t in terminals}) != 1:
                raise ValueError("production routes did not use identical production input")
            expected = {("composed", 8, "terminating", 0, proof) for proof in (0, 1)}
            if (len(proofs) != 2 or {(p["route"], p["log_t"], p["geometry"], p["session"], p["proof"]) for p in proofs} != expected
                    or any((p["timing"] == "normal") != (measurement == "normal") for p in proofs)):
                raise ValueError("archived production smoke differs from requested proofs or measurement")
            if any(t["ingress"]["requested"] != ingress or t["program_mode"] != program for t in terminals):
                raise ValueError("production smoke differs from requested ingress or program mode")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        sys.exit(f"invalid pipeline receipt: {error}")
    return dict(proofs=len(proofs), status="passed")


def discover(path, required, ignored=True, scope_filter=None):
    listing = json.loads(Path(path).read_text())
    selected = []
    for binary_id, suite in listing["rust-suites"].items():
        for name, case in suite["testcases"].items():
            if case["filter-match"]["status"] == "matches":
                if case["ignored"] != ignored:
                    sys.exit(f"inventory selected a test with wrong ignored status: {binary_id}::{name}")
                if scope_filter and not filter_matches(scope_filter, binary_id, name):
                    sys.exit(f"native inventory selected an out-of-scope test: {binary_id}::{name}")
                selected.append([binary_id, name])
    selected.sort()
    if not selected or len({tuple(case) for case in selected}) != len(selected):
        sys.exit("native inventory must select nonempty, unique test identities")
    identities = {tuple(case) for case in selected}
    if missing := required - identities:
        sys.exit(f"native inventory is missing required identities: {sorted(missing)}")
    if required in (PIPELINE_PROVER, PIPELINE_PCS,
                    PIPELINE_KERNELS, PIPELINE_TRACE,
                    *HOSTED_REQUIRED.values()) and identities != required:
        sys.exit("native inventory selected unexpected identities")
    return dict(discovered=len(selected), identities=selected)


def executed(inventory, report):
    expected = {tuple(case) for case in inventory["identities"]}
    root = ET.parse(report).getroot()
    actual = []
    for case in root.iter("testcase"):
        if any(child.tag not in {"system-out", "system-err", "properties"} for child in case):
            sys.exit(f"non-success JUnit result: {case.attrib}")
        actual.append((case.attrib["classname"], case.attrib["name"]))
    if len(actual) != len(set(actual)) or set(actual) != expected:
        sys.exit(f"executed identities differ from discovery: missing={expected - set(actual)}, "
                 f"unexpected={set(actual) - expected}")
    for suite in root.iter("testsuite"):
        for field in ("failures", "errors", "skipped", "disabled"):
            if int(suite.attrib.get(field, "0")) != 0:
                sys.exit(f"non-success JUnit suite: {suite.attrib}")
    return dict(**inventory, executed=len(actual), status="passed")


def timed_out(report):
    """Identities nextest terminated at their slow-timeout, from its `<failure type="test timeout">`."""
    return sorted([case.attrib["classname"], case.attrib["name"]]
                  for case in ET.parse(report).getroot().iter("testcase")
                  if any(child.tag == "failure" and child.get("type") == "test timeout" for child in case))


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    # Modes that print text, print nothing or exit with their own status; refusals are one line.
    commands = {
        "sanitizer-tools": lambda: "\n".join(sanitizer_tools(args[0])),
        "sanitizer-scope": lambda: json.dumps(scope_plan(*args)),
        "wrapped": lambda: json.dumps(wrapped(json.loads(Path(args[0]).read_text()), args[1])),
        "slow-timeout": lambda: '{{ period = "{}s", terminate-after = {} }}'.format(*SLOW_TIMEOUTS[args[0]]),
        "remap-libdirs": lambda: remap_libdirs(args[0]),
        "digest-contract": lambda: json.dumps(digest_contract(args[0])),
        "selection": lambda: selection(args[0]),
        "sanitizer-selection": lambda: sanitizer_selection(args[0], args[1]),
        "sanitized-test": lambda: sys.exit(sanitized_test(args)),
        "run-sanitizers": lambda: sys.exit(run_sanitizers(args[0], args[1], args[2:])),
    }
    if mode in commands:
        try:
            if output := commands[mode]():
                print(output)
        except (ValueError, OSError) as error:
            sys.exit(str(error))
        return
    if mode == "--check":
        for binary, name in REQUIRED["cuda"]:
            if not CUDA_BINARY_ID.fullmatch(binary) or not CUDA_TEST_NAME.fullmatch(name):
                sys.exit(f"invalid CUDA test identity: {binary}::{name}")
        if missing := REQUIRED["bounded-cuda"] - REQUIRED["cuda"]:
            sys.exit(f"bounded tests missing from CUDA inventory: {sorted(missing)}")
        return
    if mode == "discover":
        mode = sys.argv[3]
        try:
            required = mode_cases(mode, REQUIRED | HOSTED_REQUIRED)
        except ValueError as error:
            sys.exit(str(error))
        if scope := scoped_sanitizer_filter(mode):
            required = {case for case in required if filter_matches(scope, *case)}
        result = discover(sys.argv[2], required,
                          ignored=not mode.startswith(("pipeline-", "hosted-", "grinding-")),
                          scope_filter=scope)
    elif mode == "ci-coverage":
        result = ci_coverage(sys.argv[2])
    elif mode == "bench-default":
        result = benchmark_default(sys.argv[2])
    elif mode == "pipeline-production-smoke":
        result = pipeline_records(sys.argv[2], production=tuple(sys.argv[3:6]))
    elif mode == "default-receipt":
        result = default_route_records(sys.argv[2])
    elif mode == "pipeline-receipt":
        result = pipeline_records(sys.argv[2])
    elif mode == "executed":
        inventory = json.loads(Path(sys.argv[2]).read_text())
        try:
            result = executed(inventory, sys.argv[3])
        except (SystemExit, KeyError, ValueError, OSError, ET.ParseError) as error:
            try:
                count = len(list(ET.parse(sys.argv[3]).getroot().iter("testcase")))
            except (OSError, ET.ParseError):
                count = None
            try:
                hung = timed_out(sys.argv[3])
            except (OSError, ET.ParseError, KeyError):
                hung = []
            print(json.dumps(dict(**inventory, executed=count, status="timeout" if hung else "failed",
                                  timed_out=hung, error=str(error)), indent=2))
            sys.exit(1)
    else:
        sys.exit(f"unknown inventory operation: {mode}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
