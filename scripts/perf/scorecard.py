#!/usr/bin/env python3
"""Benchmark scorecard harness for the Binary Jolt prover.

Runs benchmarks on matched hardware (1T and 12T).
  eth-light - Mainnet block 26557575 with the pinned Xbigint jeth ELF
  eth       - Full Ethereum block proving via `prove_block` (26477715, 25694235)
  magnetar  - Head-to-head comparison only, Magnetar (opt) §6.6 (2^22 cycles)
  nullstar  - Head-to-head comparison only, Nullstar Jolt corpus
  pq        - Post-quantum signature aggregation (leanXMSS, leanSPHINCS, SLH-DSA) vs leanVM
  quick     - Fast self-contained smoke slice across compute, RAM, hashing, and RV64M

The legacy transfers.bin lacks the JEF1 header required by this jeth ELF.
The light suite uses verified flat continuations because the block can exceed 2^26 rows.

Emits machine-readable JSON plus a compact terminal scorecard table and a
phase and intrinsic live-state RSS breakdown. The eth suite needs --eth-elf and
--eth-manifest. The eth-light suite needs --eth-elf and --eth-light-dir.
The nullstar reference columns need --nullstar-dir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET_MHZ = 15.0
DEFAULT_TRACE_DIR = REPO_ROOT / "target" / "scorecard" / "traces"
ETH_LIGHT_BLOCK = 26557575
JETH_XBIGINT_SHA256 = "87def99efe1337807207c6fb243d2b3f4ada2b5bcda3aa93fc4cfcd9b0f2a295"
ETH_LIGHT_INPUT_SHA256 = "fd8a6a4e8be4b6cc1d37ad9b24d62d2f994574a03a2b44f212368e88b8512095"
ETH_LIGHT_EXPECTED_SHA256 = "ccac4865baf2b0060321979c521536b0d6e3aad06c781e7f06a64941e13415a2"

# Magnetar (opt) Table 8 reference bars at 2^22 cycles (M4 Max 12 P-cores, 8-11 ms verify, 4.0 GiB RSS).
MAGNETAR_WORKLOADS: list[dict[str, Any]] = [
    {"id": "fibonacci", "driver_workload": "fibonacci", "iters": 800_000, "ref_mcyc_s": 12.78, "mapping": "direct"},
    {"id": "hot-cell-increment", "driver_workload": "hot-cell-increment", "iters": 800_000, "ref_mcyc_s": 10.08, "mapping": "direct"},
    {"id": "stream-copy", "driver_workload": "stream-copy", "iters": 360_000, "ref_mcyc_s": 10.15, "mapping": "direct"},
    {"id": "pointer-chase", "driver_workload": "pointer-chase", "iters": 660_000, "ref_mcyc_s": 10.01, "mapping": "direct"},
    {"id": "binary-search", "driver_workload": "binary-search", "iters": 24_500, "ref_mcyc_s": 10.40, "mapping": "direct"},
    {"id": "radix-sort-u64", "driver_workload": "radix-sort-u64", "iters": 235_000, "ref_mcyc_s": 9.98, "mapping": "direct"},
    {"id": "lz4-decode", "driver_workload": "lz4-decode", "iters": 330_000, "ref_mcyc_s": 9.89, "mapping": "direct"},
    {"id": "varint-decode", "driver_workload": "varint-decode", "iters": 250_000, "ref_mcyc_s": 10.06, "mapping": "direct"},
    {"id": "sha256", "driver_workload": "software-sha2-chain", "iters": 1_100, "ref_mcyc_s": 11.08, "mapping": "direct"},
    {"id": "keccak-f1600", "driver_workload": "software-sha3-chain", "iters": 260, "ref_mcyc_s": 10.94, "mapping": "direct"},
    {"id": "sha256-merkle-path", "driver_workload": "software-sha2-chain", "iters": 1_100, "ref_mcyc_s": 11.00, "mapping": "proxy"},
    {"id": "erc20-transfer", "driver_workload": "erc20-transfer", "iters": 200_000, "ref_mcyc_s": 9.63, "mapping": "direct"},
    {"id": "erc20-transfer-from", "driver_workload": "erc20-transfer", "iters": 200_000, "ref_mcyc_s": 9.76, "mapping": "proxy"},
    {"id": "erc20-mixed-block", "driver_workload": "btreemap", "iters": 2_500, "ref_mcyc_s": 9.53, "mapping": "proxy"},
    {"id": "evm-erc20-transfer", "driver_workload": "btreemap", "iters": 2_500, "ref_mcyc_s": 9.56, "mapping": "proxy"},
]

NULLSTAR_WORKLOADS: list[dict[str, Any]] = [
    {"id": "fibonacci-n17", "driver_workload": "fibonacci", "iters": 50, "pad_log_t": 17, "config": "rv64i", "mapping": "direct"},
    {"id": "sha2-chain", "driver_workload": "software-sha2-chain", "iters": 1_000, "config": "rv64i", "mapping": "direct"},
    {"id": "sha3-chain", "driver_workload": "software-sha3-chain", "iters": 100, "config": "rv64i", "mapping": "direct"},
    {"id": "btreemap", "driver_workload": "btreemap", "iters": 50, "config": "rv64i", "mapping": "direct"},
    {"id": "collatz", "driver_workload": "collatz", "iters": 512, "config": "rv64i", "mapping": "direct"},
    {"id": "alloc", "driver_workload": "alloc", "iters": 41, "config": "rv64i", "mapping": "direct"},
    {"id": "memory-ops", "driver_workload": "memory-ops", "iters": 1, "config": "rv64i", "mapping": "direct"},
    {"id": "trace-threshold-12288-mul", "driver_workload": "trace-threshold-mul", "iters": 12_288, "config": "rv64im", "mapping": "direct"},
    {"id": "binary-multiply-m", "driver_workload": "binary-multiply-m", "iters": 1, "config": "rv64im-zbc-xgf128", "mapping": "direct"},
]

QUICK_WORKLOADS: list[dict[str, Any]] = [
    {"id": "fibonacci", "suite_ref": "magnetar,nullstar", "driver_workload": "fibonacci", "iters": 2_000, "config": "rv64i", "ref_mcyc_s": 12.78},
    {"id": "hot-cell-increment", "suite_ref": "magnetar", "driver_workload": "hot-cell-increment", "iters": 2_000, "config": "rv64i", "ref_mcyc_s": 10.08},
    {"id": "stream-copy", "suite_ref": "magnetar", "driver_workload": "stream-copy", "iters": 1_500, "config": "rv64i", "ref_mcyc_s": 10.15},
    {"id": "software-sha2-chain", "suite_ref": "magnetar,nullstar", "driver_workload": "software-sha2-chain", "iters": 4, "config": "rv64i", "ref_mcyc_s": 11.08},
    {"id": "software-sha3-chain", "suite_ref": "magnetar,pq", "driver_workload": "software-sha3-chain", "iters": 2, "config": "rv64i", "ref_mcyc_s": 10.94},
    {"id": "trace-threshold-mul", "suite_ref": "nullstar", "driver_workload": "trace-threshold-mul", "iters": 1_024, "config": "rv64im"},
]

# leanVM M4 Max reference bars (README of leanVM 0d52495: 1,300 leanXMSS, 500 leanSPHINCS). The pq-sig guests must
# implement the same revision, which `build.sh` records in the artifact manifest.
LEANVM_REV = "0d5249571e9b7fccd02e2b7a3f610b036095c65b"
LEANVM_REF_SIGS_PER_S = {
    "leanXMSS": 1_754.4,
    "leanSPHINCS": 389.2,
}


@dataclass
class RunCapture:
    stdout: str
    stderr: str
    returncode: int
    wall_ms: float
    peak_rss_kib: int


def run_capture(
    cmd: list[str],
    *,
    cwd: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
) -> RunCapture:
    """Run a child command in an isolated process and capture wait4 peak RSS."""
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    # Drain pipes using communicate-equivalent without letting Popen call waitpid first.
    import selectors

    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ, out_chunks)
    sel.register(proc.stderr, selectors.EVENT_READ, err_chunks)
    while sel.get_map():
        for key, _ in sel.select():
            data = os.read(key.fd, 65536)
            if not data:
                sel.unregister(key.fileobj)
            else:
                key.data.append(data)
    sel.close()
    proc.stdout.close()
    proc.stderr.close()

    _, status, rusage = os.wait4(proc.pid, 0)
    wall_ms = (time.perf_counter() - start) * 1e3
    proc.returncode = os.waitstatus_to_exitcode(status)
    raw_rss = int(rusage.ru_maxrss)
    peak_rss_kib = raw_rss // 1024 if sys.platform == "darwin" else raw_rss
    return RunCapture(
        stdout=b"".join(out_chunks).decode(),
        stderr=b"".join(err_chunks).decode(),
        returncode=proc.returncode,
        wall_ms=wall_ms,
        peak_rss_kib=peak_rss_kib,
    )


def git_output(*args: str, cwd: Path = REPO_ROOT) -> str:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def cpu_brand() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass
    return platform.processor() or platform.machine()


def host_metadata() -> dict[str, Any]:
    return {
        "hostname": platform.node(),
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_brand": cpu_brand(),
        "cpu_count": os.cpu_count(),
        "git_sha": git_output("rev-parse", "HEAD"),
        "git_branch": git_output("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(git_output("status", "--porcelain")),
    }


def cargo_profile_dir(profile: str) -> str:
    return "debug" if profile == "dev" else profile


def ensure_example(
    package: str, example: str, features: str, profile: str, skip_build: bool
) -> Path:
    target = REPO_ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
    bin_path = target / cargo_profile_dir(profile) / "examples" / example
    if not skip_build:
        cmd = [
            "cargo", "build", "--locked", "-p", package, "--example", example,
            "--features", features, "--profile", profile,
        ]
        print(f"[build] {' '.join(cmd)}", file=sys.stderr, flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    if not bin_path.is_file():
        raise FileNotFoundError(f"built example not found at {bin_path}")
    return bin_path


def parse_last_json_line(stdout: str, context: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    raise RuntimeError(f"no JSON output from {context}:\n{stdout[-1000:]}")


def check_coverage(record: dict[str, Any], allow_overlap: bool = False) -> None:
    # --no-build can run a driver that predates the reporting check.
    elapsed = record["prove_ms"]
    residual = record["unaccounted_ms"]
    overlap = record.get("overlap_ms")
    if not (math.isfinite(elapsed) and elapsed > 0 and abs(residual) / elapsed <= 0.03):
        raise RuntimeError(f"invalid span coverage: {residual} ms unaccounted out of {elapsed} ms")
    if overlap is None or not math.isfinite(overlap) or overlap < 0:
        raise RuntimeError(f"missing or invalid overlap_ms: {overlap}")
    if not allow_overlap and overlap / elapsed > 0.02:
        raise RuntimeError(f"excessive span overlap: {overlap} ms out of {elapsed} ms")
    record["uninstrumented_gap_warning"] = [
        {"id": span.get("id"), "name": span["name"], "self_ms": span["self_ms"]}
        for span in record.get("summary", record).get("spans", [])
        if span["self_ms"] / elapsed > 0.10
    ]


def primary_threads(threads: Collection[int]) -> int:
    return 12 if 12 in threads else max(threads)


def trace_path(directory: Path, workload: str, threads: list[int], t: int) -> Path:
    suffix = "" if t == primary_threads(threads) else f"-{t}t"
    return directory / f"{workload}{suffix}.perfetto.json"


def run_driver_workload(
    driver_bin: Path,
    *,
    threads: int,
    perfetto: Path,
    workload: str | None = None,
    elf: Path | None = None,
    input_path: Path | None = None,
    advice_path: Path | None = None,
    expected_path: Path | None = None,
    iterations: int | None = None,
    pad_log_t: int | None = None,
    config: str | None = None,
    mode: str | None = None,
    pq_io: bool = False,
) -> dict[str, Any]:
    cmd = [str(driver_bin), "--threads", str(threads), "--perfetto", str(perfetto)]
    if workload:
        cmd.extend(["--workload", workload])
    if elf:
        cmd.extend(["--elf", str(elf)])
    if input_path:
        cmd.extend(["--input", str(input_path)])
    if advice_path:
        cmd.extend(["--advice", str(advice_path)])
    if expected_path:
        cmd.extend(["--expected", str(expected_path)])
    if iterations is not None:
        cmd.extend(["--iterations", str(iterations)])
    if pad_log_t is not None:
        cmd.extend(["--pad-log-t", str(pad_log_t)])
    if config:
        cmd.extend(["--config", config])
    if mode:
        cmd.extend(["--mode", mode])
    if pq_io:
        cmd.append("--pq-io")

    cap = run_capture(cmd)
    if cap.returncode != 0:
        raise RuntimeError(
            f"floor_scorecard failed (rc={cap.returncode}) for {' '.join(cmd)}:\n{cap.stderr}"
        )
    rec = parse_last_json_line(cap.stdout, "floor_scorecard")
    rec["wrapper_wall_ms"] = cap.wall_ms
    rec["wrapper_peak_rss_kib"] = cap.peak_rss_kib
    return rec


def assemble_entry(
    *,
    suite: str,
    entry_id: str,
    runs_by_thread: dict[int, dict[str, Any]],
    mapping: str = "direct",
    ref: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t1 = runs_by_thread.get(1)
    primary_t = primary_threads(runs_by_thread)
    tp = runs_by_thread[primary_t]
    mhz = tp["cycles"] / (tp["prove_ms"] * 1e3) if tp.get("cycles") and tp.get("prove_ms") else None
    entry: dict[str, Any] = {
        "suite": suite,
        "id": entry_id,
        "mapping": mapping,
        "configuration": tp.get("configuration"),
        "log_T": tp.get("log_T"),
        "cycles": tp.get("cycles"),
        "padded_cycles": tp.get("padded_cycles"),
        "proof_bytes": tp.get("proof_bytes"),
        "primary_threads": primary_t,
        "prove_1t_ms": t1.get("prove_ms") if t1 else None,
        "prove_mt_ms": tp.get("prove_ms"),
        "e2e_1t_ms": t1.get("e2e_ms") if t1 else None,
        "e2e_mt_ms": tp.get("e2e_ms"),
        "verify_ms": tp.get("verify_ms"),
        "mt_mcyc_s": mhz,
        "target_mhz": TARGET_MHZ,
        "gap_to_15mhz": TARGET_MHZ - mhz if mhz is not None else None,
        "mt_padded_mcyc_s": (
            tp["padded_cycles"] / (tp["prove_ms"] * 1e3)
            if tp.get("padded_cycles") and tp.get("prove_ms")
            else None
        ),
        "peak_rss_kib": max(r.get("peak_rss_kib", 0) for r in runs_by_thread.values()),
        "peak_phys_footprint_kib": max(
            (r.get("peak_phys_footprint_kib") or 0) for r in runs_by_thread.values()
        )
        or None,
        "ri_instructions_1t": t1.get("ri_instructions") if t1 else None,
        "ri_instructions_mt": tp.get("ri_instructions"),
        "prove_ri_instructions_mt": tp.get("prove_ri_instructions"),
        "rss_to_intrinsic_ratio": tp.get("rss_to_intrinsic_ratio"),
        "intrinsic_live_state": tp.get("intrinsic_live_state"),
        "phases_mt": tp.get("phases"),
        "runs": {str(k): v for k, v in runs_by_thread.items()},
    }
    if "seal_ms" in tp:
        entry["seal_1t_ms"] = t1["seal_ms"] if t1 else None
        entry["seal_mt_ms"] = tp["seal_ms"]
    if ref:
        entry["reference"] = ref
    if extra:
        entry.update(extra)
    if suite in {"magnetar", "nullstar"}:
        entry["comparison_only"] = True
    if tp.get("mapping") == "synthetic":
        entry["synthetic"] = True
    return entry


def probe_suite_readiness(args: argparse.Namespace) -> dict[str, Any]:
    eth_elf = find_eth_elf(args.eth_elf)
    manifest = Path(args.eth_manifest) if args.eth_manifest else None
    eth_blocks_ready: list[int] = []
    if manifest is not None and manifest.is_file():
        try:
            cases = json.loads(manifest.read_text()).get("cases", [])
            for c in cases:
                if Path(c["input"]["path"]).is_file() and Path(c["expected"]["path"]).is_file():
                    eth_blocks_ready.append(int(c["block"]))
        except (OSError, KeyError, ValueError):
            pass
    nullstar_dir = args.nullstar_dir
    pq_dir = REPO_ROOT / "crates" / "binary-jolt-prover" / "benches" / "guests" / "pq-sig"
    return {
        "eth-light": {
            "elf": str(eth_elf) if eth_elf else None,
            "block": ETH_LIGHT_BLOCK,
            "directory": str(args.eth_light_dir) if args.eth_light_dir else None,
            "inputs_available": args.eth_light_dir is not None and all(
                (args.eth_light_dir / name).is_file() for name in ("input.bin", "expected.bin")
            ),
        },
        "eth": {
            "elf": str(eth_elf) if eth_elf else None,
            "manifest": str(manifest) if manifest is not None and manifest.is_file() else None,
            "blocks_available": sorted(eth_blocks_ready),
        },
        "nullstar": {
            "repo": str(nullstar_dir) if nullstar_dir and nullstar_dir.is_dir() else None,
            "git_sha": git_output("rev-parse", "--short", "HEAD", cwd=nullstar_dir)
            if nullstar_dir and nullstar_dir.is_dir()
            else None,
            "jolt_guests_dir": str(nullstar_dir / "tests" / "fixtures" / "jolt-guests")
            if nullstar_dir and (nullstar_dir / "tests" / "fixtures" / "jolt-guests").is_dir()
            else None,
        },
        "pq": {
            "workspace": str(pq_dir) if pq_dir.is_dir() else None,
            "build_script": str(pq_dir / "build.sh") if (pq_dir / "build.sh").is_file() else None,
        },
    }


def find_eth_elf(override: str | None) -> Path | None:
    if override:
        p = Path(override)
        return p if p.is_file() else None
    return None


def run_suite_quick(
    driver_bin: Path, threads: list[int], trace_dir: Path
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for spec in QUICK_WORKLOADS:
        runs: dict[int, dict[str, Any]] = {}
        for t in threads:
            print(f"[quick] {spec['id']} ({t}T)...", file=sys.stderr, flush=True)
            runs[t] = run_driver_workload(
                driver_bin,
                threads=t,
                perfetto=trace_path(trace_dir, spec["id"], threads, t),
                workload=spec["driver_workload"],
                iterations=spec["iters"],
                config=spec["config"],
            )
        ref = {"magnetar_opt_mcyc_s": spec["ref_mcyc_s"]} if "ref_mcyc_s" in spec else None
        entries.append(
            assemble_entry(
                suite="quick",
                entry_id=spec["id"],
                runs_by_thread=runs,
                ref=ref,
                extra={"suite_ref": spec["suite_ref"]},
            )
        )
    return entries


def run_suite_magnetar(
    driver_bin: Path, threads: list[int], target_log_t: int, trace_dir: Path
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    # Scale iterations cleanly when user overrides --magnetar-log-t below 22.
    scale = 2.0 ** (target_log_t - 22)
    for spec in MAGNETAR_WORKLOADS:
        iters = max(1, int(round(spec["iters"] * scale)))
        runs: dict[int, dict[str, Any]] = {}
        for t in threads:
            print(
                f"[magnetar] {spec['id']} iters={iters} pad_log_t={target_log_t} ({t}T)...",
                file=sys.stderr,
                flush=True,
            )
            runs[t] = run_driver_workload(
                driver_bin,
                threads=t,
                perfetto=trace_path(trace_dir, spec["id"], threads, t),
                workload=spec["driver_workload"],
                iterations=iters,
                pad_log_t=target_log_t,
                config="rv64i",
            )
        entries.append(
            assemble_entry(
                suite="magnetar",
                entry_id=spec["id"],
                runs_by_thread=runs,
                mapping=spec["mapping"],
                ref={
                    "magnetar_opt_mcyc_s": spec["ref_mcyc_s"],
                    "magnetar_opt_verify_ms_max": 10.7,
                    "magnetar_opt_peak_rss_gib": 4.0,
                },
            )
        )
    return entries


def run_suite_nullstar(
    driver_bin: Path, threads: list[int], nullstar_dir: Path | None, run_competitor: bool,
    trace_dir: Path,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for spec in NULLSTAR_WORKLOADS:
        runs: dict[int, dict[str, Any]] = {}
        for t in threads:
            print(f"[nullstar] {spec['id']} ({t}T)...", file=sys.stderr, flush=True)
            runs[t] = run_driver_workload(
                driver_bin,
                threads=t,
                perfetto=trace_path(trace_dir, spec["id"], threads, t),
                workload=spec["driver_workload"],
                iterations=spec["iters"],
                pad_log_t=spec.get("pad_log_t"),
                config=spec["config"],
            )
        ref: dict[str, Any] = {"nullstar_repo": str(nullstar_dir) if nullstar_dir else None}
        if run_competitor and nullstar_dir and nullstar_dir.is_dir():
            guest_name = spec["driver_workload"].removeprefix("software-")
            guest_dir = nullstar_dir / "tests" / "fixtures" / "jolt-guests" / guest_name
            if guest_dir.is_dir():
                ref["competitor_guest_dir"] = str(guest_dir)
                ref["competitor_run"] = run_nullstar_competitor(nullstar_dir, guest_dir, max(threads))
        entries.append(
            assemble_entry(
                suite="nullstar",
                entry_id=spec["id"],
                runs_by_thread=runs,
                mapping=spec["mapping"],
                ref=ref,
            )
        )
    return entries


def run_nullstar_competitor(nullstar_dir: Path, guest_dir: Path, threads: int) -> dict[str, Any]:
    cmd = [
        "cargo", "run", "--release", "-p", "magnetar", "--bin", "e2e_bench",
        "--", "--pcs", "whir", "--guest", str(guest_dir),
    ]
    cap = run_capture(cmd, cwd=nullstar_dir, env={"RAYON_NUM_THREADS": str(threads)})
    return {
        "returncode": cap.returncode,
        "wall_ms": cap.wall_ms,
        "peak_rss_kib": cap.peak_rss_kib,
        "stdout_tail": cap.stdout.splitlines()[-5:],
    }


def run_suite_eth(
    prove_block_bin: Path, args: argparse.Namespace, threads: list[int], *, suite: str,
    trace_dir: Path = DEFAULT_TRACE_DIR,
) -> list[dict[str, Any]]:
    eth_elf = find_eth_elf(args.eth_elf)
    light = suite == "eth-light"
    if light:
        if not 1 <= args.eth_log_t <= 26:
            raise ValueError("eth-light requires --eth-log-t between 1 and 26")
        if not eth_elf or args.eth_light_dir is None:
            raise FileNotFoundError("eth-light requires --eth-elf and --eth-light-dir")
        inp = args.eth_light_dir / "input.bin"
        exp = args.eth_light_dir / "expected.bin"
        for path, digest in (
            (eth_elf, JETH_XBIGINT_SHA256),
            (inp, ETH_LIGHT_INPUT_SHA256),
            (exp, ETH_LIGHT_EXPECTED_SHA256),
        ):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{path} does not match pinned eth-light SHA256 {digest}")
        cases = {ETH_LIGHT_BLOCK: (inp, exp)}
        blocks = [ETH_LIGHT_BLOCK]
    else:
        manifest = Path(args.eth_manifest) if args.eth_manifest else None
        if not eth_elf or manifest is None or not manifest.is_file():
            raise FileNotFoundError(
                f"Eth suite requires jeth ELF ({eth_elf}) and block manifest ({manifest}); "
                "pass --eth-elf and --eth-manifest."
            )
        cases = {
            int(c["block"]): (Path(c["input"]["path"]), Path(c["expected"]["path"]))
            for c in json.loads(manifest.read_text())["cases"]
        }
        blocks = [int(b.strip()) for b in args.eth_blocks.split(",") if b.strip()]
    entries: list[dict[str, Any]] = []

    for block in blocks:
        if block not in cases:
            raise KeyError(f"block {block} not found in {suite} inputs")
        inp, exp = cases[block]
        runs: dict[int, dict[str, Any]] = {}
        for t in threads:
            print(
                f"[{suite}] block {block} mode={args.eth_mode} log_T={args.eth_log_t} ({t}T)...",
                file=sys.stderr,
                flush=True,
            )
            cmd = [
                str(prove_block_bin), "--flat", "--log-t", str(args.eth_log_t),
                "--perfetto", str(trace_path(trace_dir, f"block-{block}", threads, t)),
                *(["--release"] if light else []),
                str(eth_elf.resolve()),
                str(inp.resolve()),
                str(exp.resolve()),
            ]
            cap = run_capture(cmd, env={"RAYON_NUM_THREADS": str(t)})
            if cap.returncode != 0:
                raise RuntimeError(
                    f"prove_block failed on block {block} ({t}T, rc={cap.returncode}):\n{cap.stderr[-2000:]}"
                )
            chunks = []
            summary: dict[str, Any] = {}
            for line in cap.stdout.splitlines():
                s = line.strip()
                if not (s.startswith("{") and s.endswith("}")):
                    continue
                obj = json.loads(s)
                if obj.get("kind") == "chunk":
                    chunks.append(obj)
                elif obj.get("kind") == "block_flat":
                    summary = obj
            if (
                not summary.get("join_verified")
                or not chunks
                or summary["chunks"] != len(chunks)
                or not all(c.get("verified") for c in chunks)
            ):
                raise RuntimeError(f"incomplete or unverified flat proof for block {block}")
            seal_ms = sum(c["stage_ms"]["seal"] for c in chunks)
            verify_ms = sum(c["stage_ms"]["verify_receipt"] for c in chunks)
            runs[t] = {
                "configuration": "rv64im-all-xbigint" if light else "rv64im-zicclsm-xkeccak-xbigint",
                "log_T": args.eth_log_t,
                "chunks": len(chunks),
                "prove_ms": summary["prove_ms"],
                "unaccounted_ms": summary["unaccounted_ms"],
                "overlap_ms": summary.get("overlap_ms"),
                "perfetto_trace": summary.get("perfetto_trace"),
                "seal_ms": seal_ms,
                "e2e_ms": summary["elapsed_seconds"] * 1e3,
                "verify_ms": verify_ms,
                "peak_rss_kib": cap.peak_rss_kib,
                "chunk_records": chunks,
                "summary": summary,
            }
        entries.append(
            assemble_entry(
                suite=suite,
                entry_id=f"block-{block}",
                runs_by_thread=runs,
                extra={"block": block, "eth_mode": args.eth_mode},
            )
        )
    return entries


def ensure_pq_artifacts(cache_dir: Path, skip_build: bool) -> Path:
    out_dir = cache_dir / "out"
    target_dir = cache_dir / "target"
    artifacts = ["lean-agg.elf", "slh-dsa-shake-128s.elf", "slh-dsa-sha2-128s.elf", "pq-sig-inputs"]
    if skip_build and all((out_dir / name).is_file() for name in artifacts):
        check_pq_manifest(out_dir, artifacts, "rerun without --no-build to rebuild them")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    build_sh = REPO_ROOT / "crates" / "binary-jolt-prover" / "benches" / "guests" / "pq-sig" / "build.sh"
    print(f"[build] bash {build_sh} {out_dir}", file=sys.stderr, flush=True)
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir.resolve())
    subprocess.run(["bash", str(build_sh), str(out_dir.resolve())], cwd=str(REPO_ROOT), env=env, check=True)
    check_pq_manifest(out_dir, artifacts, "update LEANVM_REV and the reference bars with the guests")
    return out_dir


def check_pq_manifest(out_dir: Path, artifacts: list[str], hint: str) -> None:
    """Refuses artifacts unless `build.sh` recorded them, byte for byte, as a build for LEANVM_REV."""
    manifest = out_dir / "manifest"
    recorded = dict(line.split(" ", 1) for line in manifest.read_text().splitlines()) if manifest.is_file() else {}
    rev = recorded.get("leanvm-rev")
    if rev is None:
        raise SystemExit(f"{manifest} is missing or names no leanVM revision; {hint}")
    if rev != LEANVM_REV:
        raise SystemExit(f"{out_dir} holds a build for leanVM {rev}, not {LEANVM_REV}; {hint}")
    for name in artifacts:
        if hashlib.sha256((out_dir / name).read_bytes()).hexdigest() != recorded.get(name):
            raise SystemExit(f"{out_dir / name} is not the artifact that {manifest} records; {hint}")


# floor_scorecard's `--pq-io` layout, which `lean-agg.elf` reserves, less the guest's 16 bytes of read slack.
PQ_IO_INPUT_LIMIT = (512 << 10) - 16
PQ_IO_ADVICE_LIMIT = (4 << 20) - 16
# Bytes of public input and of advice that `pq-sig-inputs` writes: (fixed, per signature) for each.
PQ_INPUT_BYTES = {
    "leanXMSS": ((25, 80), (8, 2_720)),
    "leanSPHINCS": ((25, 80), (8, 8_136)),
    "slh-dsa-shake-128s": ((16, 64), (8, 7_856)),
    "slh-dsa-sha2-128s": ((16, 64), (8, 7_856)),
}


def pq_batch_bytes(name: str, sig_count: int) -> tuple[int, int]:
    (input_fixed, input_per_sig), (advice_fixed, advice_per_sig) = PQ_INPUT_BYTES[name]
    return input_fixed + input_per_sig * sig_count, advice_fixed + advice_per_sig * sig_count


def check_pq_io(name: str, sig_count: int, input_len: int, advice_len: int) -> None:
    if input_len <= PQ_IO_INPUT_LIMIT and advice_len <= PQ_IO_ADVICE_LIMIT:
        return
    (input_fixed, input_per_sig), (advice_fixed, advice_per_sig) = PQ_INPUT_BYTES[name]
    max_count = min(
        (PQ_IO_INPUT_LIMIT - input_fixed) // input_per_sig,
        (PQ_IO_ADVICE_LIMIT - advice_fixed) // advice_per_sig,
    )
    flag = {"leanXMSS": "--pq-xmss-count", "leanSPHINCS": "--pq-sphincs-count"}.get(name, "--pq-slh-count")
    remedy = f"lower {flag}"
    if name in LEANVM_REF_SIGS_PER_S:
        remedy += ", or prove larger batches with pq_sig_measure and lean-agg-large.elf"
    raise SystemExit(
        f"{sig_count} {name} signatures need {input_len} input and {advice_len} advice bytes, more than the "
        f"8 MiB I/O layout reserves (at most {max_count} signatures fit); {remedy}"
    )


def run_suite_pq(
    driver_bin: Path, args: argparse.Namespace, threads: list[int], trace_dir: Path
) -> list[dict[str, Any]]:
    cache_dir = Path(args.pq_cache).resolve()
    out_dir = ensure_pq_artifacts(cache_dir, args.no_build)
    inputs_root = cache_dir / "inputs"
    inputs_root.mkdir(parents=True, exist_ok=True)
    gen_bin = out_dir / "pq-sig-inputs"
    # Inputs from another build of the generator may follow other signature parameters.
    gen_digest = hashlib.sha256(gen_bin.read_bytes()).hexdigest()

    cases = [
        ("leanXMSS", out_dir / "lean-agg.elf", [str(args.pq_xmss_count), "0"], args.pq_xmss_count),
        ("leanSPHINCS", out_dir / "lean-agg.elf", ["0", str(args.pq_sphincs_count)], args.pq_sphincs_count),
        (
            "slh-dsa-shake-128s",
            out_dir / "slh-dsa-shake-128s.elf",
            ["slh-dsa-shake-128s", str(args.pq_slh_count)],
            args.pq_slh_count,
        ),
        (
            "slh-dsa-sha2-128s",
            out_dir / "slh-dsa-sha2-128s.elf",
            ["slh-dsa-sha2-128s", str(args.pq_slh_count)],
            args.pq_slh_count,
        ),
    ]
    # Batches are checked against the I/O layout before any signing, and inputs are generated before the first run.
    for name, _, _, sig_count in cases:
        check_pq_io(name, sig_count, *pq_batch_bytes(name, sig_count))
    case_dirs: list[Path] = []
    for name, elf, gen_args, sig_count in cases:
        case_dir = inputs_root / f"{name}-{sig_count}"
        stamp = case_dir / "generator.sha256"
        if (
            not (case_dir / "input.bin").is_file()
            or not (case_dir / "advice.bin").is_file()
            or not (case_dir / "expected.bin").is_file()
            or not stamp.is_file()
            or stamp.read_text().strip() != gen_digest
        ):
            case_dir.mkdir(parents=True, exist_ok=True)
            print(f"[pq] generating {name} ({sig_count} sigs)...", file=sys.stderr, flush=True)
            subprocess.run([str(gen_bin), *gen_args, str(case_dir)], check=True)
            stamp.write_text(gen_digest + "\n")
        check_pq_io(name, sig_count, (case_dir / "input.bin").stat().st_size, (case_dir / "advice.bin").stat().st_size)
        case_dirs.append(case_dir)
    entries: list[dict[str, Any]] = []
    for (name, elf, _, sig_count), case_dir in zip(cases, case_dirs):
        runs: dict[int, dict[str, Any]] = {}
        for t in threads:
            print(f"[pq] {name} ({sig_count} sigs, {t}T)...", file=sys.stderr, flush=True)
            rec = run_driver_workload(
                driver_bin,
                threads=t,
                perfetto=trace_path(trace_dir, name, threads, t),
                workload=name,
                elf=elf,
                input_path=case_dir / "input.bin",
                advice_path=case_dir / "advice.bin",
                expected_path=case_dir / "expected.bin",
                config="rv64im-zicclsm-xkeccak",
                pq_io=True,
            )
            rec["sig_count"] = sig_count
            rec["prove_sigs_per_s"] = sig_count / (rec["prove_ms"] / 1e3)
            rec["e2e_sigs_per_s"] = sig_count / (rec["e2e_ms"] / 1e3)
            runs[t] = rec
        sigs_s = runs[primary_threads(runs)]["prove_sigs_per_s"]
        ref: dict[str, Any] = {"sig_count": sig_count, "prove_sigs_per_s": sigs_s}
        extra: dict[str, Any] = {"sig_count": sig_count}
        if name in LEANVM_REF_SIGS_PER_S:
            extra["leanvm_rev"] = LEANVM_REV
            leanvm_bar = LEANVM_REF_SIGS_PER_S[name]
            ref["leanvm_m4max_sigs_per_s"] = leanvm_bar
            ref["slowdown_vs_leanvm"] = leanvm_bar / max(sigs_s, 1e-9)
            ref["target_max_slowdown"] = 3.0
        entries.append(
            assemble_entry(
                suite="pq",
                entry_id=name,
                runs_by_thread=runs,
                ref=ref,
                extra=extra,
            )
        )
    return entries


def fmt_ms(val: float | None) -> str:
    if val is None:
        return "-"
    if val >= 10_000.0:
        return f"{val / 1e3:.2f}s"
    return f"{val:.1f}ms"


def fmt_rss(kib: int | None) -> str:
    if not kib:
        return "-"
    if kib >= 1024 * 1024:
        return f"{kib / (1024 * 1024):.2f}GiB"
    return f"{kib / 1024:.1f}MiB"


def fmt_count(val: int | None) -> str:
    if val is None:
        return "-"
    if val >= 1_000_000_000:
        return f"{val / 1e9:.2f}B"
    if val >= 1_000_000:
        return f"{val / 1e6:.1f}M"
    if val >= 1_000:
        return f"{val / 1e3:.1f}K"
    return str(val)


def format_ref_cell(entry: dict[str, Any]) -> str:
    ref = entry.get("reference") or {}
    if "slowdown_vs_leanvm" in ref:
        return f"{ref['prove_sigs_per_s']:.1f} sig/s ({ref['slowdown_vs_leanvm']:.2f}x vs leanVM)"
    if "magnetar_opt_mcyc_s" in ref and entry.get("mt_mcyc_s"):
        bar = ref["magnetar_opt_mcyc_s"]
        ratio = entry["mt_mcyc_s"] / bar
        return f"{ratio:.2f}x vs {bar:.2f}M"
    if "prove_sigs_per_s" in ref:
        return f"{ref['prove_sigs_per_s']:.2f} sig/s"
    return "-"


def print_scorecard(report: dict[str, Any]) -> None:
    entries: list[dict[str, Any]] = report["entries"]
    host = report["host"]
    print(
        f"\nBinary Jolt Scorecard | suite={report['suite']} | "
        f"{host['cpu_brand']} ({host['cpu_count']} cores) | git={host['git_sha'][:10]}"
    )
    show_seal = any("seal_mt_ms" in entry for entry in entries)
    headers = [
        "Suite", "Workload", "logT", "1T prove", "12T prove",
        *(["12T seal"] if show_seal else []),
        "12T Mcyc/s", f"Gap to {TARGET_MHZ:g} MHz", "e2e(12T)", "verify", "peak RSS",
        "ri_instr(12T)", "RSS/intr", "Ref / Ratio",
    ]
    rows: list[list[str]] = []
    for e in entries:
        mcyc = f"{e['mt_mcyc_s']:.2f}" if e.get("mt_mcyc_s") is not None else "-"
        ratio = (
            f"{e['rss_to_intrinsic_ratio']:.2f}x"
            if e.get("rss_to_intrinsic_ratio") is not None
            else "-"
        )
        rows.append(
            [
                e["suite"] + (" (comparison only)" if e.get("comparison_only") else ""),
                e["id"] + (" (synthetic)" if e.get("synthetic") else ""),
                str(e.get("log_T") or "-"),
                fmt_ms(e.get("prove_1t_ms")),
                fmt_ms(e.get("prove_mt_ms")),
                *([fmt_ms(e.get("seal_mt_ms"))] if show_seal else []),
                mcyc,
                f"{e['gap_to_15mhz']:+.2f}" if e["gap_to_15mhz"] is not None else "-",
                fmt_ms(e.get("e2e_mt_ms")),
                fmt_ms(e.get("verify_ms")),
                fmt_rss(e.get("peak_rss_kib")),
                fmt_count(e.get("ri_instructions_mt")),
                ratio,
                format_ref_cell(e),
            ]
        )
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)] if rows else []
    if rows:
        sep = "-+-".join("-" * w for w in widths)
        print(" | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
        print(sep)
        for r in rows:
            print(" | ".join(r[i].ljust(widths[i]) for i, h in enumerate(headers)))

    # Compact phase and intrinsic live-state RSS breakdown.
    phase_entries = [e for e in entries if e.get("phases_mt") and e.get("intrinsic_live_state")]
    if phase_entries:
        print("\nPhase & Intrinsic Live-State RSS Breakdown (primary MT run):")
        for e in phase_entries:
            intr = e["intrinsic_live_state"]
            phases = sorted(
                e["phases_mt"], key=lambda p: p.get("wall_ms", 0.0), reverse=True
            )[:5]
            e2e = max(e.get("e2e_mt_ms") or 1.0, 1e-6)
            top_str = ", ".join(
                f"{p['phase']}={p['wall_ms']:.1f}ms({100.0 * p['wall_ms'] / e2e:.0f}%,"
                f"phys={fmt_rss(p.get('exit_phys_kib'))})"
                for p in phases
            )
            print(
                f"  {e['id']}: intrinsic_peak={fmt_rss(intr['peak_intrinsic_kib'])} "
                f"[bits={fmt_rss(intr['witness_bits_kib'])}, "
                f"codeword={fmt_rss(intr['whir_codeword_kib'])}, "
                f"merkle={fmt_rss(intr['merkle_tree_kib'])}, "
                f"sc4x={fmt_rss(intr['sumcheck_poly_unit_kib'] * 4)}] "
                f"| obs_peak_rss={fmt_rss(e.get('peak_rss_kib'))} "
                f"obs_max_phys={fmt_rss(e.get('peak_phys_footprint_kib'))}"
            )
            print(f"    top phases: {top_str}")

    # Magnetar aggregate geomean when Magnetar workloads ran.
    mag_rates = [
        e["mt_mcyc_s"]
        for e in entries
        if e["suite"] == "magnetar" and e.get("mt_mcyc_s")
    ]
    if mag_rates:
        geomean = math.exp(sum(math.log(x) for x in mag_rates) / len(mag_rates))
        print(
            f"\nMagnetar suite geomean (12T): {geomean:.2f} M cyc/s "
            "(Magnetar opt bar: 9.53-12.78 M cyc/s)"
        )


# Parameters that two entries with the same suite and ID must share for their timings to be compared.
COMPARED_PARAMETERS = ("sig_count", "leanvm_rev")


def print_comparison(current: dict[str, Any], baseline_path: Path) -> None:
    base = json.loads(baseline_path.read_text())
    base_by_key = {(e["suite"], e["id"]): e for e in base.get("entries", [])}
    print(f"\nDelta vs baseline ({baseline_path}):")
    for e in current["entries"]:
        prev = base_by_key.get((e["suite"], e["id"]))
        if not prev:
            continue
        differs = [k for k in COMPARED_PARAMETERS if e.get(k) != prev.get(k)]
        if differs:
            print(f"  {e['suite']}/{e['id']}: not comparable, changed {', '.join(differs)}")
            continue
        deltas = []
        for label, key in [
            ("1T", "prove_1t_ms"),
            ("12T", "prove_mt_ms"),
            ("e2e", "e2e_mt_ms"),
            ("ver", "verify_ms"),
            ("RSS", "peak_rss_kib"),
            ("ri", "ri_instructions_mt"),
        ]:
            cur_v, prev_v = e.get(key), prev.get(key)
            if cur_v and prev_v:
                pct = 100.0 * (cur_v - prev_v) / prev_v
                deltas.append(f"{label}:{pct:+.1f}%")
        print(f"  {e['suite']}/{e['id']}: {' '.join(deltas)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--suite",
        choices=["quick", "eth-light", "eth", "magnetar", "nullstar", "pq", "all"],
        default="quick",
        help="Benchmark suite to run (default: quick).",
    )
    p.add_argument(
        "--threads",
        default="1,12",
        help="Comma-separated Rayon thread counts (default: 1,12).",
    )
    p.add_argument(
        "--profile",
        default="release",
        help="Cargo build profile for Rust drivers (default: release).",
    )
    p.add_argument(
        "--no-build",
        action="store_true",
        help="Reuse existing compiled driver binaries without invoking cargo build.",
    )
    p.add_argument(
        "--allow-overlap",
        action="store_true",
        help="Allow stage overlap above 2%% for intentionally pipelined runs.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write the JSON scorecard here. Perfetto traces go in the adjacent traces/ "
        "directory (default without --out: target/scorecard/traces/).",
    )
    p.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Compare current run against a prior scorecard JSON.",
    )
    p.add_argument(
        "--magnetar-log-t",
        type=int,
        default=22,
        help="Trace exponent log_T for Magnetar suite (default: 22).",
    )
    p.add_argument(
        "--eth-blocks",
        default="26477715,25694235",
        help="Comma-separated Ethereum block numbers (default: 26477715,25694235).",
    )
    p.add_argument(
        "--eth-mode",
        choices=["flat"],
        default="flat",
        help="Eth proving mode (default: flat).",
    )
    p.add_argument(
        "--eth-log-t",
        type=int,
        default=26,
        help="Trace exponent log_T for Eth chunks (default: 26).",
    )
    p.add_argument("--eth-elf", default=None, help="Path to jeth guest ELF.")
    p.add_argument(
        "--eth-light-dir",
        type=Path,
        help=f"Directory containing input.bin and expected.bin for mainnet block {ETH_LIGHT_BLOCK}.",
    )
    p.add_argument("--eth-manifest", default=None, help="Path to block inputs.json manifest.")
    p.add_argument(
        "--nullstar-dir",
        type=Path,
        default=None,
        help="Path to a local nullstar checkout, for the nullstar reference columns.",
    )
    p.add_argument(
        "--run-competitor",
        action="store_true",
        help="Also invoke competitor binary (Nullstar e2e_bench) where available.",
    )
    p.add_argument(
        "--pq-cache",
        default=str(REPO_ROOT / "target" / "scorecard-cache" / "pq-sig"),
        help="Out-of-tree cache directory for pq-sig ELFs and generated inputs.",
    )
    p.add_argument("--pq-xmss-count", type=int, default=1300)
    p.add_argument("--pq-sphincs-count", type=int, default=500)
    p.add_argument("--pq-slh-count", type=int, default=2)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    threads = [int(t.strip()) for t in args.threads.split(",") if t.strip()]
    if not threads or any(t <= 0 for t in threads):
        raise ValueError("--threads must list positive integers")

    def traces(suite: str) -> Path:
        directory = args.out.resolve().parent / "traces" if args.out else DEFAULT_TRACE_DIR
        if args.suite == "all":
            directory /= suite
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    driver_bin = None
    if args.suite in {"quick", "magnetar", "nullstar", "pq", "all"}:
        driver_bin = ensure_example(
            "binary-jolt-prover", "floor_scorecard", "arch,test-utils,profiling",
            args.profile, args.no_build,
        )

    entries: list[dict[str, Any]] = []
    if args.suite == "quick":
        assert driver_bin is not None
        entries.extend(run_suite_quick(driver_bin, threads, traces("quick")))
    if args.suite in {"eth", "eth-light", "all"}:
        prove_block = ensure_example(
            "binary-jolt-recursion", "prove_block", "test-utils", args.profile, args.no_build
        )
        for suite in ("eth-light", "eth"):
            if args.suite in {suite, "all"}:
                entries.extend(run_suite_eth(prove_block, args, threads, suite=suite, trace_dir=traces(suite)))
    if args.suite in {"magnetar", "all"}:
        assert driver_bin is not None
        entries.extend(run_suite_magnetar(driver_bin, threads, args.magnetar_log_t, traces("magnetar")))
    if args.suite in {"nullstar", "all"}:
        assert driver_bin is not None
        entries.extend(
            run_suite_nullstar(driver_bin, threads, args.nullstar_dir, args.run_competitor, traces("nullstar"))
        )
    if args.suite in {"pq", "all"}:
        assert driver_bin is not None
        entries.extend(run_suite_pq(driver_bin, args, threads, traces("pq")))

    for entry in entries:
        for t, run in entry["runs"].items():
            label = f"{entry['suite']}/{entry['id']} ({t}T)"
            try:
                check_coverage(run, args.allow_overlap)
            except RuntimeError as exc:
                raise RuntimeError(f"{label}: {exc}") from exc
            for span in run["uninstrumented_gap_warning"]:
                print(
                    f"[uninstrumented_gap_warning] {label} {span['name']} "
                    f"self time {span['self_ms']:.1f} ms",
                    file=sys.stderr,
                )

    report = {
        "schema": "binary-jolt-floor-scorecard-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "suite": args.suite,
        "target_mhz": TARGET_MHZ,
        "threads": threads,
        "profile": args.profile,
        "host": host_metadata(),
        "suite_readiness": probe_suite_readiness(args),
        "entries": entries,
    }
    print_scorecard(report)
    if args.compare and args.compare.is_file():
        print_comparison(report, args.compare)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\n[scorecard] wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
