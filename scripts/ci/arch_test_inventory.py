#!/usr/bin/env python3
"""Generate architecture filters and fail closed if CI loses a coverage lane.

The weighted PCS groups and their complement retain PCS coverage. Shared PoW
search tests retain their architecture groups in binary-jolt-transcript.
PR emulation runs direct SIMD hash tests; nightly retains the PCS partitions.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable
import json
from pathlib import Path
import re
import sys

# PASS durations from one Rust CI run (seconds, Intel SDE).
# Longest-processing-time allocation of tests taking at least 60 seconds;
# the residual includes every other test, including future additions.
WEIGHTED = {
    "fused": {
        "ntt::tests::every_fused_layer_split_matches_definition": 418.407,
        "open::join_tests::adversarial::every_source_prefix_round_and_nonce_is_bound": 120.513,
        "open::static_tests::two_face_claims_and_reset": 90.047,
        "open::join_tests::johnson::static_body_with_johnson_level_one_round_trips": 66.715,
    },
    "joined": {
        "open::join_tests::production_selected_join_roundtrips_with_a_nonterminal_trace_prefix": 297.792,
        "open::tests::parameters::auxiliary_sets_open_a_johnson_level_zero": 165.487,
        "open::join_tests::commit_samples_follow_the_opening_schedule": 96.266,
        "merkle::tests::roots_match_definition_all_depths_and_leaf_widths": 73.488,
        "merkle::tests::grouped_serialization_reuse_matches_independent_hash_definition": 62.205,
    },
    "hashes": {
        "arch::tests::batched_hashes_match_definition_every_count_and_ragged_tail": 241.883,
        "merkle::tests::encoded_windows_match_independent_leaf_and_tree_hashes": 205.287,
        "rounds::affine::tests::affine_level_matches_the_fold_definitions_in_every_block_layout": 115.850,
        "merkle::work_tests::tree_owners_count_all_workers_without_cross_scope_contamination": 72.160,
    },
}
POOL_TEST = "pow::search::tests::prepared_duplex_scalar_arch_pool_vectors"
EXHAUSTION_TEST = "pow::search::tests::prepared_duplex_exhaustion_and_full_rate_prefix"
HEAVY = {
    "geometry": ("open::tests::parameters::committed_trace_large_cpu_geometry_round_trips",),
    "pool": (POOL_TEST,),
    **{task: tuple(weights) for task, weights in WEIGHTED.items()},
}
# GFNI/VPCLMUL run 44034663339 uses the same names: per-group sums are
# geometry 395.401s, pool 56.277s, fused 477.891s, joined 172.045s,
# hashes 200.558s and the 131-test complement 670.591s (Intel SDE).
SPLIT_LANES = ("x86_64-avx512", "x86_64-gfni-vpclmul")
GOLDEN_LANES = ("x86_64-vpclmul", "x86_64-gfni")
PR_LANES = ("x86_64-avx2", "aarch64-aes-sha3", "x86_64-avx512", "x86_64-gfni-vpclmul")
ARCH_FILES = (
    ".github/workflows/rust.yml", "rust-toolchain.toml", "scripts/ci/arch_test_inventory.py",
    "scripts/ci/skippable-dirs.json", "scripts/ci/skip_scope.py", "scripts/ci/resolved_workspace.py",
    "scripts/ci/checkout-jolt.sh", "scripts/locked_jolt.py",
)
# These suffix filters are the pre-split emulation policy. Native runs omit none.
SDE_ALWAYS = (
    "transcript_calls_and_states_match_literal_protocol_grammar",
    "fused_global_passes_match_sampled_polynomial_values",
    "every_small_multiproof_matches_paths_and_rejects_tampering",
    "joined_authentication_roots_nonces_coefficients_and_prefix_order_are_bound",
)
JOIN_PARITY = "backend_oracle_committed_openings_match_host_bytes_at_production_join_geometry"
JOIN_CASES = ("nonterminal_join", "terminal_join", "nonterminal_two_recursions", "terminal_two_recursions")
FAULTS = "every_committed_opening_fault_returns_its_error_once_in_both_formats"
SDE_ORDINARY = (FAULTS, JOIN_PARITY, *(f"{JOIN_PARITY}::{case}" for case in JOIN_CASES))
# Run 49041668501 spent the full two hours on the AVX-512 complement under SDE.
# Partition by CPU time under forced SKX/ICL/ICX emulation. The four production
# openings alone took 1,002–2,506 CPU seconds each. Keep the complement lighter
# because its job also builds and runs the field and Keccak tests.
AVX512_SHARDS = {
    **{case: (f"backend::tests::{JOIN_PARITY}::{case}",) for case in JOIN_CASES},
    "faults": (
        f"backend::tests::faults::{FAULTS}",
        "snapshot::tests::sampled_and_multilevel_certificates_reject_mutations",
    ),
    "fingerprints": (
        "open::numeric::compatibility::cpu_opening_wire_and_transcript_match_base_schedules",
    ),
    "schedules": (
        "open::join_tests::a_proof_on_another_schedule_than_its_source_is_rejected",
        "open::johnson_tests::samples_and_affine_rounds_reject_with_typed_errors",
        "open::numeric::compatibility::two_row_johnson_commit_samples_now_open_and_verify",
    ),
    "terminal": (
        "open::static_tests::terminal_site",
        "open::numeric::compatibility::terminal_opening_with_positions_search_matches_open_bytes_and_transcript",
        "open::sink::tests::segmented_snapshot_schedule_preserves_opening_and_transcript",
    ),
}
ARCHES = {
    "x86_64-avx2": ("avx2 pclmulqdq", False),
    "x86_64-vpclmul": ("avx2 pclmulqdq vpclmulqdq", True),
    "x86_64-gfni": ("avx2 pclmulqdq gfni", True),
    "x86_64-gfni-vpclmul": ("avx2 pclmulqdq gfni vpclmulqdq", True),
    "x86_64-avx512": ("avx512f avx512bw pclmulqdq gfni vpclmulqdq", True),
    "aarch64-aes": ("aes pmull", False),
    "aarch64-aes-sha3": ("aes pmull sha3", False),
}


def extra_shards(lane: str, event: str) -> dict[str, tuple[str, ...]]:
    # A matrix row can land on either kind of host. Partition both modes identically.
    if lane == "x86_64-avx512" and event in ("schedule", "workflow_dispatch"):
        return AVX512_SHARDS
    return {}


def exact_tests(names: Iterable[str]) -> str:
    return "(" + " | ".join(f"test(={name})" for name in names) + ")"


def pcs_filter(lane: str, task: str, mode: str, event: str) -> str:
    if lane not in ARCHES or mode not in ("native", "emulated"):
        raise ValueError("unknown architecture lane or CPU mode")
    shards = {**HEAVY, **extra_shards(lane, event)} if lane in SPLIT_LANES else {}
    if task != "pcs" and task not in shards:
        raise ValueError("invalid PCS task for architecture")
    if mode == "emulated" and event == "pull_request":
        if task != "pcs":
            raise ValueError("pull requests emulate only the SIMD kernel task")
        return "test(/^arch::/)"
    base = "all()"
    if mode == "emulated":
        slow = SDE_ALWAYS + (() if event in ("schedule", "workflow_dispatch") else SDE_ORDINARY)
        base = "not (" + " | ".join(f"test(/::{name}$/)" for name in slow) + ")"
    if not shards:
        return base
    if task == "pcs":
        assigned = exact_tests(name for names in shards.values() for name in names)
        return f"({base}) & (not {assigned})"
    return f"({base}) & {exact_tests(shards[task])}"


def shared_filter(lane: str, task: str) -> str:
    if lane not in ARCHES or task not in ("pcs", "pool") or (task == "pool" and lane not in SPLIT_LANES):
        raise ValueError("invalid shared-search task for architecture")
    names = (POOL_TEST,) if task == "pool" else (EXHAUSTION_TEST,)
    if task == "pcs" and lane not in SPLIT_LANES:
        names = (POOL_TEST, EXHAUSTION_TEST)
    return exact_tests(names)


def job_block(workflow: str, job: str) -> str:
    match = re.search(rf"^  {re.escape(job)}:\n(.*?)(?=^  [\w-]+:\n|\Z)", workflow, re.M | re.S)
    if not match:
        raise ValueError(f"missing job: {job}")
    return match[1]


def field(block: str, name: str, indent: int) -> str:
    matches = re.findall(rf"^{' ' * indent}{re.escape(name)}: (.+)$", block, re.M)
    if len(matches) != 1:
        raise ValueError(f"expected one {name} at indentation {indent}")
    return matches[0]


def matrix_block(job: str) -> str:
    match = re.search(r"^      matrix:[ \t]*(?:#[^\n]*)?\n(.*?)(?=^ {0,7}[^\s#]|\Z)", job, re.M | re.S)
    if not match:
        raise ValueError("missing job matrix")
    return match[1]


def step_block(job: str, name: str) -> str:
    header = re.search(r"^    steps:\n", job, re.M)
    if not header:
        raise ValueError(f"missing steps sequence for step: {name}")
    sequence = re.split(r"^ {0,5}[^\s#]", job[header.end():], maxsplit=1, flags=re.M)[0]
    # The workflow's block scalars continue deeper than their parent keys, below the six-space item indent.
    items = re.split(r"(?=^      - )", sequence, flags=re.M)[1:]
    matches = [item for item in items if re.findall(r"^      - name: (.+)$", item, re.M) == [name]]
    if len(matches) != 1:
        raise ValueError(f"expected one step: {name}")
    return matches[0]


def run_script(step: str) -> str:
    match = re.search(r"^        run: \|\n((?:          .*\n|\n)*)", step, re.M)
    if not match:
        raise ValueError("expected literal run script")
    return "\n".join(line[10:] for line in match[1].rstrip().splitlines())


def architecture_change(changed_paths: list[str]) -> bool:
    if __package__:
        from .skip_scope import LIST, load
    else:
        from skip_scope import LIST, load

    _, consumers = load(LIST.read_text(), "arch")
    if not consumers:
        raise ValueError("empty architecture consumer inventory")
    prefixes = tuple(path + "/" for path in sorted(consumers)) + (".cargo/",)
    return any(
        path in ARCH_FILES
        or Path(path).name in ("Cargo.toml", "Cargo.lock")
        or path.startswith(prefixes)
        or path + "/" in prefixes
        for path in changed_paths
    )


def matrix_rows(event: str, changed_paths: list[str], *, full: bool = False) -> list[dict[str, str]]:
    if event == "pull_request":
        if not architecture_change(changed_paths):
            return []
        lanes = PR_LANES
    elif event in ("push", "schedule", "workflow_dispatch"):
        lanes = ARCHES
    else:
        raise ValueError(f"unsupported architecture matrix event: {event}")

    rows = []
    for lane in lanes:
        flags, emulate = ARCHES[lane]
        arm = lane.startswith("aarch64")
        features = flags.split()
        if arm:
            features.remove("pmull")
        config = {
            "lane": lane, "task": "pcs",
            "runner": "ubuntu-24.04-arm" if arm else "ubuntu-24.04",
            "target": "aarch64-unknown-linux-gnu" if arm else "x86_64-unknown-linux-gnu",
            "rustflags": "-D warnings -C target-feature=" + ",".join("+" + f for f in features),
            "required-flags": flags, "emulate": str(emulate).lower(),
        }
        if (event == "schedule" or full) and lane in SPLIT_LANES:
            rows.extend(dict(config, task=task) for task in HEAVY)
        rows.extend(dict(config, task=task) for task in extra_shards(lane, event))
        rows.append(config)
        if event != "pull_request" and lane in GOLDEN_LANES:
            rows.append(dict(config, task="golden"))
    return rows


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check(workflow: str) -> None:
    if __package__:
        from .prover_test_inventory import check as check_prover
    else:
        from prover_test_inventory import check as check_prover

    check_prover(workflow)
    for job in ("binary-jolt-arch", "test-crates", "test-binary-jolt"):
        require("continue-on-error" not in job_block(workflow, job),
                f"{job} job and its steps must not set continue-on-error")
    matrix = matrix_block(job_block(workflow, "test-binary-jolt"))
    require(re.search(r"^ +-[ \t]+others-rest(?:[ \t]|$)", matrix, re.M) is not None and "exclude" not in matrix,
            "test-binary-jolt matrix must retain others-rest without exclusions")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    filters = commands.add_parser("filter")
    filters.add_argument("--lane", required=True, choices=ARCHES)
    filters.add_argument("--task", required=True, choices=("pcs", *HEAVY, *AVX512_SHARDS))
    filters.add_argument("--mode", required=True, choices=("native", "emulated"))
    filters.add_argument("--event", required=True)
    shared = commands.add_parser("shared-filter")
    shared.add_argument("--lane", required=True, choices=ARCHES)
    shared.add_argument("--task", required=True, choices=("pcs", "pool"))
    rows = commands.add_parser("rows")
    rows.add_argument("--event", required=True)
    rows.add_argument("--full", action="store_true", help="include nightly architecture shards at epoch close")
    rows.add_argument("--changed", type=Path)
    inventory = commands.add_parser("check")
    inventory.add_argument("workflow", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "filter":
            print(pcs_filter(args.lane, args.task, args.mode, args.event))
        elif args.command == "shared-filter":
            print(shared_filter(args.lane, args.task))
        elif args.command == "rows":
            if args.event == "pull_request" and args.changed is None:
                raise ValueError("pull requests require a changed-path list")
            paths = [path for path in args.changed.read_bytes().decode(errors="surrogateescape").split("\0") if path] if args.changed else []
            print(json.dumps(matrix_rows(args.event, paths, full=args.full), separators=(",", ":")))
        else:
            check(args.workflow.read_text())
            print("Architecture coverage: "
                  f"{len(matrix_rows('pull_request', ['rust-toolchain.toml']))} PR rows on SIMD paths, "
                  f"{len(matrix_rows('push', []))} push rows, "
                  f"{len(matrix_rows('schedule', []))} nightly rows")
    except (ValueError, IndexError) as error:
        parser.exit(1, f"architecture inventory: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
