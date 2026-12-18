#!/usr/bin/env python3
"""Run interleaved measurements from prebuilt binaries under one lock per pair.

A manifest contains cells with name, expected_log_t, and arms a/b. Each arm has
label, command (an argv array), optional cwd/env, and optional required_metrics.
Set a cell's alternate_order to true to reverse the arms on odd-numbered pairs.
Set quiet_pairs to true to discard and retry pairs that overlap compilation.
The runner forces four Rayon threads. Binaries may print existing real_programs
phase lines or one `BENCHMARK_JSON={...}` object containing log_T and metrics.
The latter metrics object should contain prove_total_ms, verify_ms, permission
preparation/round time, and advice commit/reduction/open time in milliseconds.

Example invocation after compiling both revisions outside the lock:
  python3 crates/binary-jolt-prover/benches/advice-pairs.py \
    --parent-real-programs "$PARENT" --head-real-programs "$HEAD" \
    --head-advice "$REST" --output target/advice-pairs --pairs 5

Use --manifest to repeat a saved run or measure a subset of cells.
"""

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

BENCHES = Path(__file__).resolve().parent
ADVICE_METRICS = [
    "prove_total_ms", "verify_ms", "proof_bytes", "permission_prepare_ms",
    "permission_rounds_ms", "advice_commit_ms", "advice_reduce_ms", "advice_open_ms",
]
COMPILER_ACTIVE = 76


def round_two_manifest(parent, head, rest):
    def baseline(name, workload, iterations, extra=()):
        command = [workload, "--threads", "4", "--samples", "1", "--iterations", str(iterations), *extra]
        return {
            "name": name,
            "expected_log_t": 22,
            "need_gib": 16,
            "match_metrics": ["proof_bytes", "proof_sha3"],
            "a": {"label": "parent", "command": [str(parent), *command]},
            "b": {"label": "head", "command": [str(head), *command]},
        }

    def advice(name, log_t, a, b):
        def arm(length):
            return {
                "label": f"require-{length}B" if length else "forbid",
                "command": [str(rest), "--exact", "advice::benchmark::measure_advice", "--ignored", "--nocapture"],
                "env": {"BJ_ADVICE_BENCH_LOG_T": str(log_t), "BJ_ADVICE_BENCH_BYTES": str(length)},
                "required_metrics": ADVICE_METRICS,
            }

        return {
            "name": name, "expected_log_t": log_t,
            "need_gib": 30 if log_t == 24 else 16,
            "a": arm(a), "b": arm(b),
        }

    modmul = BENCHES / "guests/mext/modmul256/guest-m.elf"
    return {
        "schema": "binary-jolt-advice-pairs-v1",
        "metadata": {"build_profile": "ci", "debug_assertions": False, "rustflags": "-C target-cpu=native"},
        "cells": [
            baseline("rv64i-absent-T22", "real_programs/input-loop", 500_000),
            baseline("modmul-absent-T22", "real_programs/m-modmul256@rv64im", 15_000,
                     ("--elf", str(modmul), "--bitz")),
            advice("advice-presence-T22", 22, 0, 32),
            advice("advice-presence-T24", 24, 0, 32),
            advice("advice-length-T22", 22, 32, 4096),
        ],
    }



def compiling():
    result = subprocess.run(["ps", "-Ao", "comm"], check=True, capture_output=True, text=True)
    compilers = {"rustc", "clippy-driver", "clang", "clang++", "cc", "gcc", "cc1", "cc1plus"}
    return any(Path(line.strip()).name in compilers for line in result.stdout.splitlines())


def run_arm(arm, environment, quiet):
    if not quiet:
        result = subprocess.run(arm["command"], cwd=arm.get("cwd"), env=environment,
                                capture_output=True, text=True)
        return result, False
    with subprocess.Popen(arm["command"], cwd=arm.get("cwd"), env=environment,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
        compiler_seen = False
        while True:
            try:
                stdout, stderr = child.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                compiler_seen = compiler_seen or compiling()
        return (subprocess.CompletedProcess(arm["command"], child.returncode, stdout, stderr),
                compiler_seen or compiling())


def read_manifest(path):
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != "binary-jolt-advice-pairs-v1":
        raise ValueError("expected binary-jolt-advice-pairs-v1 manifest")
    cells = manifest.get("cells", [])
    if not cells or len({cell["name"] for cell in cells}) != len(cells):
        raise ValueError("cells need distinct names")
    for cell in cells:
        if not isinstance(cell.get("expected_log_t"), int):
            raise ValueError("each cell needs expected_log_t")
        for key in ("a", "b"):
            arm = cell[key]
            argv = arm.get("command")
            if not argv or not all(isinstance(arg, str) for arg in argv):
                raise ValueError("each arm needs an argv command")
            executable = Path(argv[0]).expanduser().resolve()
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise ValueError(f"missing prebuilt executable {executable}")
            if executable.name in ("cargo", "rustc", "rustup"):
                raise ValueError("compile outside the benchmark lock")
            arm["command"][0] = str(executable)
    return manifest


def parse_metrics(output):
    metrics = {}
    log_t = []
    for line in output.splitlines():
        if line.startswith("BENCHMARK_JSON="):
            sample = json.loads(line.removeprefix("BENCHMARK_JSON="))
            log_t.append(sample["log_T"])
            metrics.update(sample["metrics"])
        phase = re.search(r"\bphase=(\S+) ms=([0-9.]+)", line)
        if phase and line.startswith("sample "):
            metrics[phase[1] + "_ms"] = float(phase[2])
        if line.startswith("sample ") and "phase=" not in line:
            dimension = re.search(r"\blog_T=(\d+)", line)
            if dimension:
                log_t.append(int(dimension[1]))
            size = re.search(r"\bproof_bytes=Some\((\d+)\)", line)
            if size:
                metrics["proof_bytes"] = int(size[1])
            digest = re.search(r"\bproof_sha3=([a-f0-9]{64})", line)
            if digest:
                metrics["proof_sha3"] = digest[1]
            peak = re.search(r"\bpeak_requested_bytes=(\d+)", line)
            if peak:
                metrics["peak_requested_bytes"] = int(peak[1])
    return metrics, log_t


def run_pair(manifest_path, cell_index, pair, output):
    manifest = read_manifest(manifest_path)
    cell = manifest["cells"][cell_index]
    quiet = cell.get("quiet_pairs", False)
    records = []
    order = ("b", "a") if cell.get("alternate_order", False) and pair % 2 else ("a", "b")
    for key in order:
        arm = cell[key]
        stem = f"{cell_index:02d}-pair{pair:02d}-{key}"
        environment = dict(os.environ, **manifest.get("env", {}), **arm.get("env", {}))
        environment["RAYON_NUM_THREADS"] = "4"
        record = {
            "cell": cell["name"], "arm": arm["label"], "key": key, "pair": pair,
            "command": arm["command"], "cwd": arm.get("cwd"),
            "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "load_1m": os.getloadavg()[0], "compiling": compiling(),
            "stdout": stem + ".stdout.log", "stderr": stem + ".stderr.log",
        }
        if quiet and record["compiling"]:
            print(f"{cell['name']} pair {pair}: compiler active before {key}", file=sys.stderr)
            raise SystemExit(COMPILER_ACTIVE)
        start = time.monotonic()
        result, compiler_seen = run_arm(arm, environment, quiet)
        record["wall_s"] = time.monotonic() - start
        record["exit_code"] = result.returncode
        (output / record["stdout"]).write_text(result.stdout)
        (output / record["stderr"]).write_text(result.stderr)
        metrics, dimensions = parse_metrics(result.stdout)
        record["metrics"] = metrics
        record["observed_log_T"] = dimensions
        print(json.dumps(record, sort_keys=True), flush=True)
        if result.returncode:
            raise RuntimeError(f"{cell['name']} {arm['label']} exited {result.returncode}")
        if compiler_seen:
            print(f"{cell['name']} pair {pair}: compiler sampled during {key}", file=sys.stderr)
            raise SystemExit(COMPILER_ACTIVE)
        if not dimensions or any(value != cell["expected_log_t"] for value in dimensions):
            raise ValueError(f"{cell['name']} expected T{cell['expected_log_t']}, got {dimensions}")
        required = arm.get("required_metrics", ["prove_total_ms", "verify_ms"])
        missing = (set(required) | set(cell.get("match_metrics", []))) - metrics.keys()
        if missing:
            raise ValueError(f"{cell['name']} missing metrics {sorted(missing)}")
        records.append(record)
    for metric in cell.get("match_metrics", []):
        if records[0]["metrics"].get(metric) != records[1]["metrics"].get(metric):
            raise ValueError(f"{cell['name']} differs on required matching metric {metric}")
    with (output / "samples.jsonl").open("a") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def summarize(output):
    records = [json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()]
    groups = {}
    for record in records:
        for metric, value in record["metrics"].items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                groups.setdefault((record["cell"], record["arm"], metric), []).append(value)
    summaries = []
    for (cell, arm, metric), values in sorted(groups.items()):
        summaries.append({"cell": cell, "arm": arm, "metric": metric, "samples": len(values),
                          "median": statistics.median(values), "min": min(values), "max": max(values)})
    (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    lines = ["| Cell | Arm | Metric | Samples | Median | Min | Max |",
             "|---|---|---|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append("| {cell} | {arm} | {metric} | {samples} | {median:.6f} | {min:.6f} | {max:.6f} |".format(**row))
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--parent-real-programs", type=Path)
    parser.add_argument("--head-real-programs", type=Path)
    parser.add_argument("--head-advice", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--lock-command", type=Path,
                        default=Path(os.environ["BENCHLOCK"]) if os.environ.get("BENCHLOCK") else None,
                        help="benchmark lock command that accepts `--wait-quiet -- COMMAND` and reads "
                             "BENCHLOCK_NEED_GIB (default: $BENCHLOCK)")
    parser.add_argument("--one-pair", nargs=2, type=int, metavar=("CELL", "PAIR"))
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.manifest is None:
        binaries = (args.parent_real_programs, args.head_real_programs, args.head_advice)
        if not all(binaries):
            parser.error("supply --manifest or all three prebuilt executable paths")
        args.manifest = args.output / "configuration.json"
        preset = round_two_manifest(*(binary.expanduser().resolve() for binary in binaries))
        args.manifest.write_text(json.dumps(preset, indent=2) + "\n")
    args.manifest = args.manifest.resolve()
    manifest = read_manifest(args.manifest)
    if args.one_pair:
        run_pair(args.manifest, *args.one_pair, args.output)
        return
    if args.pairs <= 0:
        raise ValueError("pairs must be positive")
    if args.lock_command is None:
        parser.error("supply --lock-command or set $BENCHLOCK")
    if (args.output / "samples.jsonl").exists():
        raise ValueError("choose an empty output directory to avoid mixing measurements")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for cell_index, cell in enumerate(manifest["cells"]):
        for pair in range(args.pairs):
            command = [str(args.lock_command), "--wait-quiet", "--", sys.executable, str(Path(__file__).resolve()),
                       "--manifest", str(args.manifest), "--output", str(args.output),
                       "--one-pair", str(cell_index), str(pair)]
            environment = dict(os.environ, BENCHLOCK_NEED_GIB=str(cell.get("need_gib", 16)),
                               RAYON_NUM_THREADS="4")
            while True:
                deadline = time.monotonic() + 600
                while compiling() and time.monotonic() < deadline:
                    time.sleep(2)
                result = subprocess.run(command, env=environment, capture_output=True, text=True)
                with (args.output / f"{cell_index:02d}-pair{pair:02d}.lock.log").open("a") as log:
                    log.write(result.stderr)
                print(result.stdout, end="", flush=True)
                print(result.stderr, end="", file=sys.stderr, flush=True)
                if result.returncode != COMPILER_ACTIVE or not cell.get("quiet_pairs", False):
                    break
            if result.returncode:
                raise RuntimeError(f"pair command exited {result.returncode}")
    summarize(args.output)


if __name__ == "__main__":
    main()
