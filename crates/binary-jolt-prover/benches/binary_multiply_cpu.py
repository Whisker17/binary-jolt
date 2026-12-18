#!/usr/bin/env python3
"""Run and analyze the CPU binary multiply comparison, using only the stdlib.

Build the release executable and guests before invoking this script:

  python3 crates/binary-jolt-prover/benches/binary_multiply_cpu.py run \
    --binary target/release/examples/binary_multiply_profile \
    --guests target/rv64i-fixtures/riscv64imac-unknown-none-elf/release \
    --lock-command /path/to/lock --output benchmark-runs/binperf \
    --sizes 20,22,24 --rounds 7
  python3 crates/binary-jolt-prover/benches/binary_multiply_cpu.py analyze \
    --output benchmark-runs/binperf

A requested size is the SOFTWARE twin's padded trace exponent. All
arms receive the same calibrated iteration count, and all actual trace
exponents are retained. Controls reach the native padded trace size through
checked terminal stall padding, repeating their terminal JAL x0 self-loop fact
after tracing. Primary control/enabled-control retain the same non-family work,
including exactly the same mixed M record count. Bit 63 in the
guest input selects realistic density; the executable sets it via --realistic.
Each lock acquisition runs one interleaved round (four arms, or five for mixed).
The mixed-only cycle-control is a separate pure RV64I stream omitting M work,
with the same iteration count and checked terminal stall padding. Round zero is a
discarded warmup. High-load, malformed, wrong-size and failed rounds are saved
but never included in statistics. Compilation must occur before this runner.

The analyzer reports observed native/software crossovers. k_rec normalizes
native-minus-enabled-control overhead by the matched-cycle RV64I control's
seconds per padded cycle and the binary record count. This whole-program
increment includes bytecode geometry differences, not just the family relation.
Mixed control/enabled-control retain M records; its k_rec denominator uses the
separate pure RV64I cycle-control. Its bytecode geometry can differ from native.
No finite model-derived break-even is extrapolated. Crossovers are intervals in measured record counts;
one-sided bounds describe sampled points under a single-crossover assumption.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import signal
import subprocess
import sys
import time


ARMS = ("native", "software", "control", "enabled-control")
WORKLOADS = ("carryless", "horner", "inner", "mixed")
DENSITIES = ("dense", "realistic")
RECORDS_PER_ITERATION = {"carryless": 6, "horner": 1, "inner": 1, "mixed": 8}


def admitted_command(command, max_load):
    check = """import os, subprocess, sys
building = any(os.path.basename(line.strip()) == 'rustc' for line in subprocess.check_output(['ps', '-Ao', 'comm'], text=True).splitlines())
load = os.getloadavg()[0]
if building or load > float(sys.argv[1]):
    print(f'binperf: admission unavailable; load {load:.2f}; compiling={building}', file=sys.stderr)
    sys.exit(75)
os.execv(sys.argv[2], sys.argv[2:])
"""
    return [sys.executable, "-c", check, str(max_load), *command]


def workload_arms(workload):
    return ARMS + (("cycle-control",) if workload == "mixed" else ())


def csv_values(value, allowed=None):
    values = value.split(",")
    if not values or any(not item for item in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("expected unique comma-separated values")
    if allowed and any(item not in allowed for item in values):
        raise argparse.ArgumentTypeError("allowed values: " + ",".join(allowed))
    return values


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def append_json(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def load_average():
    return list(os.getloadavg())


def parse_samples(stdout, expected_arms, workload, density, iterations, measured):
    samples = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    if len(samples) != len(expected_arms):
        raise ValueError(f"expected {len(expected_arms)} JSON samples, got {len(samples)}")
    if any(not isinstance(sample, dict) for sample in samples):
        raise ValueError("every JSON sample must be an object")
    if sorted(sample.get("arm", "") for sample in samples) != sorted(expected_arms):
        raise ValueError("sample arms do not match requested arms")
    for sample in samples:
        for key, expected in (("workload", workload), ("density", density), ("iterations", iterations),
                              ("work_iterations", iterations)):
            if sample.get(key) != expected:
                raise ValueError(f"{key}: expected {expected!r}, got {sample.get(key)!r}")
        log_t = sample.get("log_T")
        if type(log_t) is not int or not 0 <= log_t <= 63:
            raise ValueError("log_T must be an integer between 0 and 63")
        if sample.get("padded_cycles") != 1 << log_t:
            raise ValueError("padded_cycles does not match log_T")
        if sample.get("threads") != 12:
            raise ValueError("sample must report exactly 12 threads")
        if sample["arm"] == "native" and sample.get("binary_records") != iterations * RECORDS_PER_ITERATION[workload]:
            raise ValueError("native binary_records does not match workload record count")
        if measured:
            elapsed = sample.get("prove_s")
            if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("prove_s must be finite and positive")
            phases = sample.get("phases_s")
            if not isinstance(phases, dict) or any(
                not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
                for value in phases.values()
            ):
                raise ValueError("phases_s must contain finite nonnegative durations")
            proof = sample.get("proof_sha256")
            if not isinstance(proof, str) or len(proof) != 64 or any(c not in "0123456789abcdef" for c in proof):
                raise ValueError("proof_sha256 must be a lowercase SHA256 digest")
    return samples


class Runner:
    def __init__(self, args):
        self.args = args
        self.output = args.output
        self.environment = dict(os.environ, RAYON_NUM_THREADS=str(args.threads), CARGO_INCREMENTAL="0")
        self.sequence = 0
        self.proof_digests = {}

    def invoke(self, workload, density, iterations, target, round_number=None, prepare=False,
               control_log_t=None, prepare_arm="software"):
        args = self.args
        payload = [str(args.binary), str(args.guests), workload, str(iterations), "--samples", "1"]
        if density == "realistic":
            payload.append("--realistic")
        if control_log_t is not None:
            payload.extend(("--control-log-t", str(control_log_t)))
        if prepare:
            payload.extend(("--prepare-only", "--arm", prepare_arm))
        else:
            if args.details:
                payload.append("--details")
            if round_number % 2:
                payload.append("--reverse")
        command = [str(args.lock_command), "--wait-quiet", "--", *admitted_command(payload, args.max_load)]
        expected = (prepare_arm,) if prepare else workload_arms(workload)
        for attempt in range(1, args.max_attempts + 1):
            while load_average()[0] > args.max_load:
                time.sleep(max(1, args.retry_delay))
            self.sequence += 1
            label = f"{self.sequence:05d}-{workload}-{density}-{target}-{round_number}-{attempt}"
            before = load_average()
            started = time.time()
            error = None
            process = subprocess.Popen(command, env=self.environment, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                stdout, stderr = process.communicate(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    stdout, stderr = process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    stdout, stderr = process.communicate()
                error = "subprocess timeout"
            returncode = process.returncode
            after = load_average()
            acquired = re.search(r"^\S+: acquired after ([0-9.]+)s; load ([0-9.]+); compiling=(True|False)", stderr, re.M)
            admission_load = float(acquired.group(2)) if acquired else before[0]
            compiling = acquired is not None and acquired.group(3) == "True"
            (self.output / "stderr" / f"{label}.txt").write_text(stderr, encoding="utf-8")
            (self.output / "stdout" / f"{label}.txt").write_text(stdout, encoding="utf-8")
            samples = []
            try:
                if returncode != 0:
                    raise ValueError(error or f"subprocess exit {returncode}")
                if compiling or any(token in stderr.lower() for token in ("compiling ", "checking ")):
                    raise ValueError("compilation detected in benchmark stderr")
                samples = parse_samples(stdout, expected, workload, density, iterations, not prepare)
                if not prepare and next(s for s in samples if s["arm"] == "software")["log_T"] != target:
                    raise ValueError("software trace size changed since calibration")
                if not prepare:
                    native_size = next(s for s in samples if s["arm"] == "native")["log_T"]
                    if native_size != control_log_t:
                        raise ValueError("native trace size changed since preparation")
                    if any(s["log_T"] != native_size for s in samples if s["arm"] in ("control", "enabled-control", "cycle-control")):
                        raise ValueError("controls no longer match native padded trace size")
                if admission_load > args.max_load:
                    raise ValueError("one-minute load at lock acquisition exceeds allowed maximum")
                if not prepare:
                    for sample in samples:
                        digest_key = (workload, density, iterations, control_log_t, sample["arm"])
                        if self.proof_digests.get(digest_key, sample["proof_sha256"]) != sample["proof_sha256"]:
                            raise ValueError("proof digest changed for identical arm and input")
            except (ValueError, TypeError, KeyError, StopIteration) as exc:
                error = str(exc)
            accepted = error is None
            append_json(self.output / "raw.jsonl", {
                "stage": "prepare" if prepare else "warmup" if round_number == 0 else "measure",
                "target_log_T": target, "workload": workload, "density": density,
                "iterations": iterations, "round": round_number, "attempt": attempt,
                "control_log_T": control_log_t,
                "load_before": before, "load_after": after, "elapsed_s": time.time() - started,
                "admission_load": admission_load, "acquired_load_available": acquired is not None,
                "compiling_at_acquisition": compiling,
                "accepted": accepted, "error": error, "returncode": returncode,
                "command": command, "stderr": f"stderr/{label}.txt", "stdout": f"stdout/{label}.txt",
                "samples": samples,
            })
            if accepted:
                if not prepare:
                    for sample in samples:
                        self.proof_digests[(workload, density, iterations, control_log_t, sample["arm"])] = sample["proof_sha256"]
                return samples
            print(f"retry {label}: {error}", file=sys.stderr, flush=True)
            if attempt < args.max_attempts:
                time.sleep(args.retry_delay)
        raise RuntimeError(f"{workload}/{density}/logT{target}: exhausted {args.max_attempts} attempts")

    def calibrate(self, workload, density, target):
        cache = {}

        def probe(iterations):
            if iterations not in cache:
                if len(cache) >= self.args.max_probes:
                    raise RuntimeError("calibration exhausted --max-probes")
                cache[iterations] = self.invoke(workload, density, iterations, target,
                                                prepare=True, prepare_arm="software")[0]["log_T"]
            return cache[iterations]

        first = probe(1)
        if first > target:
            raise RuntimeError(f"one calibration iteration already exceeds logT{target}")
        if first == target:
            return 1
        low = 1
        high = max(2, 1 << (target - first))
        while True:
            observed = probe(high)
            if observed == target:
                return high
            if observed > target:
                break
            low, high = high, high * 2
            if high >= 1 << 63:
                raise RuntimeError("iteration count exceeds guest input range")
        while high - low > 1:
            midpoint = (low + high) // 2
            observed = probe(midpoint)
            if observed == target:
                return midpoint
            if observed < target:
                low = midpoint
            else:
                high = midpoint
        raise RuntimeError(f"no integer iteration count produces calibration logT{target}")


def run(args):
    if args.rounds < 7:
        raise ValueError("--rounds must be at least 7")
    for name in ("binary", "lock_command"):
        path = getattr(args, name).resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"--{name.replace('_', '-')} must name an executable")
        setattr(args, name, path)
    args.guests = args.guests.resolve()
    if not args.guests.is_dir():
        raise ValueError("--guests must name a directory")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "raw.jsonl").exists() or (args.output / "metadata.json").exists():
        raise ValueError("output contains a previous run; choose a fresh directory")
    (args.output / "stderr").mkdir()
    (args.output / "stdout").mkdir()
    metadata = {
        "schema": 1, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(), "python": sys.version,
        "binary_sha256": sha256(args.binary), "runner_sha256": sha256(Path(__file__)),
        "guest_sha256": {path.name: sha256(path) for path in sorted(args.guests.glob("binperf-*")) if path.is_file()},
        "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "size_interpretation": "software padded log_T; all arms equal iterations; controls match native padded log_T through checked terminal stall padding",
        "threads": args.threads, "complete": False,
        "calibrated_workloads": [],
        "load_admission": "lock acquisition one-minute load <= max_load; pre/post loads retained separately",
    }
    metadata_path = args.output / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    runner = Runner(args)
    try:
        for workload in args.workloads:
            for density in args.densities:
                for size in args.sizes:
                    iterations = runner.calibrate(workload, density, size)
                    native_size = runner.invoke(workload, density, iterations, size, prepare=True, prepare_arm="native")[0]["log_T"]
                    metadata["calibrated_workloads"].append({"workload": workload, "density": density,
                                                           "target_software_log_T": size, "iterations": iterations,
                                                           "control_log_T": native_size})
                    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    print(f"{workload}/{density}: software logT{size}, iterations={iterations}, "
                          f"native/control logT{native_size} (checked terminal stall padding)", flush=True)
                    for round_number in range(args.rounds + 1):
                        runner.invoke(workload, density, iterations, size, round_number,
                                      control_log_t=native_size)
        metadata["complete"] = True
    finally:
        metadata["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    analyze(args)


def bootstrap_median(values, draws, rng):
    medians = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(draws))
    return {"median": statistics.median(values),
            "bootstrap_95": [medians[int(0.025 * (draws - 1))], medians[int(0.975 * (draws - 1))]]}


def analyze(args):
    metadata = json.loads((args.output / "metadata.json").read_text(encoding="utf-8"))
    if not metadata.get("complete"):
        raise ValueError("measurement matrix is incomplete; metadata.complete is false")
    groups = {}
    counts = {"lines": 0, "accepted_measurement_rounds": 0, "accepted_samples": 0, "rejected_attempts": 0}
    with (args.output / "raw.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            counts["lines"] += 1
            if not row["accepted"]:
                counts["rejected_attempts"] += 1
                continue
            if row["stage"] != "measure":
                continue
            samples = parse_samples("\n".join(json.dumps(s) for s in row["samples"]), workload_arms(row["workload"]),
                                    row["workload"], row["density"], row["iterations"], True)
            by_arm = {sample["arm"]: sample for sample in samples}
            if by_arm["software"]["log_T"] != row["target_log_T"]:
                raise ValueError("accepted round has incorrect software log_T")
            if row.get("control_log_T") != by_arm["native"]["log_T"] or any(
                sample["log_T"] != row["control_log_T"] for arm, sample in by_arm.items()
                if arm in ("control", "enabled-control", "cycle-control")
            ):
                raise ValueError("accepted controls do not match declared native padding size")
            if row.get("admission_load", row["load_before"][0]) > 8:
                raise ValueError("accepted round exceeded load 8")
            key = (row["workload"], row["density"], row["target_log_T"], row["iterations"])
            group = groups.setdefault(key, {})
            if row["round"] in group:
                raise ValueError("duplicate accepted measurement round")
            group[row["round"]] = by_arm
            counts["accepted_measurement_rounds"] += 1
            counts["accepted_samples"] += len(samples)
    rng = random.Random(args.seed)
    options = metadata["options"]
    expected_groups = {(workload, density, size) for workload in options["workloads"]
                       for density in options["densities"] for size in options["sizes"]}
    actual_groups = {(workload, density, size) for workload, density, size, _ in groups}
    if actual_groups != expected_groups:
        raise ValueError("accepted measurement groups do not match the requested matrix")
    result = {"schema": 1, "counts": counts, "bootstrap_seed": args.seed, "bootstrap_draws": args.bootstrap,
              "groups": [], "observed_crossover": [],
              "model_break_even": {"status": "unsupported", "reason": "no extrapolation; see measured crossover intervals and bounds"}}
    if not groups:
        raise ValueError("no accepted measured rounds")
    crossover_groups = {}
    for (workload, density, size, iterations), rounds in sorted(groups.items()):
        ordered = [rounds[index] for index in sorted(rounds)]
        if len(ordered) < max(7, options["rounds"]) or sorted(rounds) != list(range(1, options["rounds"] + 1)):
            raise ValueError(f"{workload}/{density}/logT{size}: incomplete accepted measurement rounds")
        group = {"workload": workload, "density": density, "target_software_log_T": size,
                 "iterations": iterations, "binary_records": iterations * RECORDS_PER_ITERATION[workload],
                 "rounds": len(ordered), "arms": {}, "paired_ratios": {}}
        for arm in workload_arms(workload):
            samples = [row[arm] for row in ordered]
            if len({sample["proof_sha256"] for sample in samples}) != 1:
                raise ValueError(f"{workload}/{density}/logT{size}/{arm}: proof digest changed")
            phases = sorted(set().union(*(sample["phases_s"].keys() for sample in samples)))
            group["arms"][arm] = {
                "prove_s": bootstrap_median([sample["prove_s"] for sample in samples], args.bootstrap, rng),
                "actual_log_T": sorted({sample["log_T"] for sample in samples}),
                "actual_padded_cycles": sorted({sample["padded_cycles"] for sample in samples}),
                "iterations": sorted({sample["iterations"] for sample in samples}),
                "log_K_bytecode": sorted({sample.get("log_K_bytecode") for sample in samples}, key=str),
                "log_K_ram": sorted({sample.get("log_K_ram") for sample in samples}, key=str),
                "proof_sha256": sorted({sample["proof_sha256"] for sample in samples}),
                "phases_s": dict(sorted(((phase, statistics.median([s["phases_s"].get(phase, 0) for s in samples]))
                                         for phase in phases), key=lambda item: -item[1])),
            }
        for numerator, denominator in (("native", "software"), ("native", "control"),
                                       ("enabled-control", "control"), ("native", "enabled-control")):
            ratios = [row[numerator]["prove_s"] / row[denominator]["prove_s"] for row in ordered]
            group["paired_ratios"][f"{numerator}/{denominator}"] = bootstrap_median(ratios, args.bootstrap, rng)
        reference_arm = "cycle-control" if workload == "mixed" else "control"
        matched = all(row["native"]["padded_cycles"] == row["control"]["padded_cycles"]
                      == row["enabled-control"]["padded_cycles"] == row[reference_arm]["padded_cycles"]
                      for row in ordered)
        if not matched:
            group["k_rec"] = {"status": "unsupported", "reason": "no same-padded-cycle RV64I control slope"}
        else:
            values = [(row["native"]["prove_s"] - row["enabled-control"]["prove_s"])
                      / (group["binary_records"] * row[reference_arm]["prove_s"] / row[reference_arm]["padded_cycles"])
                      for row in ordered]
            group["k_rec"] = {"status": "measured_normalization", **bootstrap_median(values, args.bootstrap, rng),
                              "unit": "RV64I padded cycles per binary record",
                              "reference_arm": reference_arm,
                              "interpretation": "whole-program native-minus-enabled-control overhead; RV64I reference bytecode/RAM geometry can differ"}
        group["empty_configuration_overhead"] = {
            "ratio": group["paired_ratios"]["enabled-control/control"],
            "interpretation": "whole-program configuration overhead; not a pure family-relation measurement",
        }
        result["groups"].append(group)
        crossover_groups.setdefault((workload, density), []).append(group)
    for (workload, density), points in sorted(crossover_groups.items()):
        points.sort(key=lambda point: point["binary_records"])
        observed = {"workload": workload, "density": density,
                    "points": [{"records": point["binary_records"], **point["paired_ratios"]["native/software"]}
                               for point in points]}
        brackets = [[left["records"], right["records"]] for left, right in zip(observed["points"], observed["points"][1:])
                    if (left["median"] - 1) * (right["median"] - 1) <= 0]
        if brackets:
            observed.update(status="observed_brackets", record_intervals=brackets)
        elif all(point["median"] > 1 for point in observed["points"]):
            observed.update(status="lower_bound", records=points[-1]["binary_records"])
        else:
            observed.update(status="upper_bound", records=points[0]["binary_records"])
        observed["interpretation"] = "sampled median crossing; one-sided bounds assume a single monotone crossover"
        result["observed_crossover"].append(observed)
    summary = args.output / "summary.json"
    summary.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(summary), **counts}, sort_keys=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    for option in ("binary", "guests", "lock-command", "output"):
        run_parser.add_argument("--" + option, type=Path, required=True)
    run_parser.add_argument("--sizes", type=lambda value: [int(item) for item in csv_values(value)], default=[20, 22, 24])
    run_parser.add_argument("--workloads", type=lambda value: csv_values(value, WORKLOADS), default=list(WORKLOADS))
    run_parser.add_argument("--densities", type=lambda value: csv_values(value, DENSITIES), default=list(DENSITIES))
    run_parser.add_argument("--rounds", type=int, default=7)
    run_parser.add_argument("--details", action="store_true", help="enable component profiling; use a separate output from latency runs")
    run_parser.add_argument("--threads", type=int, default=12)
    run_parser.add_argument("--max-attempts", type=int, default=12)
    run_parser.add_argument("--max-probes", type=int, default=64)
    run_parser.add_argument("--max-load", type=float, default=8)
    run_parser.add_argument("--retry-delay", type=float, default=30)
    run_parser.add_argument("--timeout", type=float, default=14400)
    analyze_parser = subparsers.add_parser("analyze")
    analyze_parser.add_argument("--output", type=Path, required=True)
    for command_parser in (run_parser, analyze_parser):
        command_parser.add_argument("--seed", type=int, default=20261105)
        command_parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")
    if args.command == "run":
        if (args.max_attempts < 1 or args.max_probes < 1 or args.threads != 12 or not 0 < args.max_load <= 8
                or args.retry_delay < 0 or args.timeout <= 0 or any(not 0 <= size <= 62 for size in args.sizes)):
            parser.error("invalid run bounds; --threads must be 12 and --max-load must be in (0,8]")
    try:
        run(args) if args.command == "run" else analyze(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
