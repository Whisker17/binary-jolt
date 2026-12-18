"""Paired measurements for the M guest harness, with one benchmark-lock hold per A/B pair.

`run_pair` also accepts two prebuilt commands for kernel measurements. It never
builds code. Each task has `command`, `cwd`, `log`, and an identifying `arm`.
The worker records load and rustc state immediately before and after each process.
"""

import copy
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import guests as harness
import report


def compiling():
    output = subprocess.check_output(["ps", "-Ao", "comm"], text=True)
    return any(Path(line.strip()).name == "rustc" for line in output.splitlines())


def wait_compile_free(timeout):
    deadline = time.monotonic() + timeout
    while compiling():
        if time.monotonic() >= deadline:
            return True
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
    return False


def run_worker(spec):
    """Run inside the benchmark lock; stop the pair immediately after a failed process."""
    results = []
    for task in spec["tasks"]:
        before = {"loadavg": list(os.getloadavg()), "compiling": compiling(), "unix_s": time.time()}
        before["load"] = before["loadavg"][0]
        with Path(task["log"]).open("w") as log:
            log.write("COMMAND " + json.dumps(task["command"]) + "\n")
            log.write(f"before: load={before['load']:.2f}; compiling={before['compiling']}\n")
            log.flush()
            code = subprocess.run(task["command"], cwd=task["cwd"], stdout=log,
                                  stderr=subprocess.STDOUT).returncode
            after = {"loadavg": list(os.getloadavg()), "compiling": compiling(), "unix_s": time.time()}
            after["load"] = after["loadavg"][0]
            log.write(f"after: load={after['load']:.2f}; compiling={after['compiling']}\n")
        results.append({**task, "before": before, "after": after, "exit_code": code,
                        "loaded": spec["loaded"] or before["compiling"] or after["compiling"],
                        "compile_wait_s": spec["compile_wait_s"], "compile_wait_timed_out": spec["loaded"]})
        harness.write(Path(spec["result"]), results)
        if code:
            return code
    return 0


def run_locked(command, need_gib, lock_command, log_path):
    if not math.isfinite(need_gib) or need_gib <= 0:
        raise ValueError("expected peak GiB must be finite and positive")
    env = dict(os.environ, BENCHLOCK_NEED_GIB=str(need_gib), RAYON_NUM_THREADS="4",
               CARGO_BUILD_JOBS="4", **harness.ALLOCATOR)
    with Path(log_path).open("w") as log:
        return subprocess.run([str(lock_command), "--wait-quiet", "--", *command], env=env,
                              stdout=log, stderr=subprocess.STDOUT).returncode


def run_census(args, program, size, census_dir, need_gib):
    census_dir = Path(census_dir).resolve()
    census_dir.mkdir(parents=True, exist_ok=False)
    spec = {"repo": str(args.repo), "out": str(args.out), "arm": args.arm,
            "program": program, "size": size, "result": str(census_dir / "result.json")}
    harness.write(census_dir / "spec.json", spec)
    command = [sys.executable, str(Path(__file__).resolve()), "--census", str(census_dir / "spec.json")]
    code = run_locked(command, need_gib, args.lock_command, census_dir / "lock.log")
    if code:
        raise RuntimeError(f"census exited {code}; see {census_dir / 'lock.log'}")
    return json.loads((census_dir / "result.json").read_text())


def run_pair(tasks, pair_dir, need_gib, lock_command, quiet_timeout=600):
    """Wait for compilation, then run exactly two tasks under one host-wide lock.

    Returns raw per-process metadata. A nonzero worker or lock exit raises, while
    the lock log, task logs, spec and any completed metadata remain on disk.
    """
    if len(tasks) != 2:
        raise ValueError("a pair requires exactly two tasks")
    if not math.isfinite(need_gib) or need_gib <= 0:
        raise ValueError("expected peak GiB must be finite and positive")
    if not 0 <= quiet_timeout <= 600:
        raise ValueError("compile wait must lie in 0..600 seconds")
    pair_dir = Path(pair_dir).resolve()
    pair_dir.mkdir(parents=True, exist_ok=False)
    tasks = [{**task, "log": str(Path(task["log"]).resolve()),
              "cwd": str(Path(task["cwd"]).resolve()),
              "command": [str(part) for part in task["command"]]} for task in tasks]
    started = time.monotonic()
    loaded = wait_compile_free(quiet_timeout)
    spec = {"tasks": tasks, "loaded": loaded, "compile_wait_s": time.monotonic() - started,
            "result": str(pair_dir / "samples.json")}
    harness.write(pair_dir / "spec.json", spec)
    command = [sys.executable, str(Path(__file__).resolve()), "--pair", str(pair_dir / "spec.json")]
    code = run_locked(command, need_gib, lock_command, pair_dir / "lock.log")
    if code:
        raise RuntimeError(f"pair exited {code}; see {pair_dir / 'lock.log'}")
    samples = json.loads((pair_dir / "samples.json").read_text())
    if len(samples) != 2 or any(sample["exit_code"] for sample in samples):
        raise RuntimeError(f"incomplete pair: {pair_dir}")
    return samples


def summary(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values),
            "samples": values}


def aggregate(samples, head):
    """Preserve each raw observation and reject changing proof/census results."""
    identity = ("iterations", "cycles", "log_T", "proof_bytes", "proof_sha3")
    reference = tuple(samples[0][key] for key in identity)
    if any(tuple(sample[key] for key in identity) != reference for sample in samples):
        raise RuntimeError("repeated samples changed proof or execution identity")
    requested = [sample["peak_requested_bytes"] for sample in samples]
    result = {**head, "status": "ok", **dict(zip(identity, reference)),
              "peak_requested_bytes": int(statistics.median(requested)),
              "peak_requested_bytes_max": max(requested),
              "peak_requested_bytes_samples": requested,
              "peak_rss_bytes": max(sample["peak_rss_bytes"] for sample in samples),
              "load_before": statistics.median(sample["before"]["load"] for sample in samples),
              "load_after": statistics.median(sample["after"]["load"] for sample in samples),
              "observations": samples, "note": "loaded pairs present" if any(s["loaded"] for s in samples) else ""}
    for phase in ("prove_ms", "verify_ms"):
        result[phase] = summary([sample[phase]["samples"][0] for sample in samples])
    return result



def validate_pair_identity(observations, same_wire):
    """Declared same-wire arms must agree for every measured guest, not only the control."""
    by_arm = {sample["arm"]: sample for sample in observations}
    fields = ("iterations", "cycles", "log_T", "proof_bytes", "proof_sha3")
    for group in same_wire:
        identities = [tuple(by_arm[arm][key] for key in fields) for arm in group]
        if any(identity != identities[0] for identity in identities[1:]):
            raise RuntimeError(f"same-wire pair differs in execution or proof: {','.join(group)}")


def run(args):
    harness.require_lock_command(args)
    builds = json.loads((args.out / "builds.json").read_text())
    harness.verify_revisions(args.repo, args.arm)
    if builds["threads"] != args.threads:
        raise RuntimeError("builds.json was recorded with a different thread count")
    harness.verify_artifacts(args, builds)
    destination = args.out / ("profiles" if args.profiles else "pairs")
    destination.mkdir(parents=True, exist_ok=True)
    single = copy.copy(args)
    single.samples = 1
    cells = []
    previous = {}
    for program in args.programs:
        for size in args.sizes:
            # Census streams trace chunks without building M-record witnesses.
            expected, _ = harness.expected_gib(size, 0, previous.get(program))
            census_need_gib = max(2, math.ceil(expected))
            if census_need_gib > args.mem_cap_gib:
                raise RuntimeError(f"{program} log T {size} census expected peak exceeds memory cap")
            work = run_census(args, program, size, destination / f"{program}-t{size}-census",
                              census_need_gib)
            expected, _ = harness.expected_gib(size, work["records"], previous.get(program))
            need_gib = max(2, math.ceil(expected))
            if need_gib > args.mem_cap_gib:
                raise RuntimeError(f"{program} log T {size} expected peak exceeds memory cap")
            collected = {arm: [] for arm, _ in args.arm}
            for sample in range(args.samples):
                harness.verify_artifacts(args, builds)
                pair_dir = destination / f"{program}-t{size}-pair{sample}"
                tasks = []
                for arm, sha in args.arm:
                    log = pair_dir / f"{arm}.log"
                    command = harness.cell_command(single, arm, program, work["iterations"])
                    task = {"arm": arm, "source_sha": sha, "command": command,
                            "cwd": str(harness.source_dir(args, arm)), "log": str(log)}
                    if args.profiles:
                        task["trace"] = str((pair_dir / f"{arm}.trace.json").resolve())
                        command += ["--chrome-trace", task["trace"]]
                    tasks.append(task)
                observations = run_pair(tasks, pair_dir, need_gib, args.lock_command, args.compile_wait_s)
                parsed_observations = []
                for raw in observations:
                    expect = {"context": f"real_programs/{program}",
                              "configuration": "rv64i" if program == harness.CONTROL else "rv64im",
                              "threads": args.threads, "iterations": work["iterations"]}
                    parsed = harness.parse_output(Path(raw["log"]).read_text(), 1, expect)
                    if parsed["log_T"] != size:
                        raise RuntimeError(f"proof log T {parsed['log_T']} != {size}")
                    value = {**raw, **parsed, "pair": sample}
                    collected[raw["arm"]].append(value)
                    parsed_observations.append(value)
                harness.write(pair_dir / "parsed.json", parsed_observations)
                validate_pair_identity(parsed_observations, args.same_wire)
                print(json.dumps({"program": program, "size": size, "pair": sample,
                                  "loaded": any(raw["loaded"] for raw in observations)}), flush=True)
            previous[program] = (size, max(sample["peak_rss_bytes"]
                                           for samples in collected.values() for sample in samples))
            for arm, _ in args.arm:
                cells.append(aggregate(collected[arm], {"arm": arm, "program": program, "size": size,
                                                        "records": work["records"]}))
    harness.check_consistency(cells)
    harness.check_same_wire(cells, args.same_wire)
    result = {"schema_version": report.SCHEMA_VERSION, "harness_head": builds["harness_head"],
              "host": builds["host"], "threads": args.threads, "samples": args.samples,
              "allocator": harness.ALLOCATOR, "arms": builds["arms"], "cells": cells,
              "measurement": "paired; one lock hold per A/B pair"}
    errors = report.validate_result(result)
    if errors:
        raise RuntimeError("result schema: " + "; ".join(errors))
    stem = "profiles-result" if args.profiles else "result"
    harness.write(args.out / f"{stem}.json", result)
    (args.out / f"{stem}.md").write_text(report.render_markdown(result))
    return 1 if any(cell["status"] == "failed" for cell in cells) else 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("--pair", "--census"):
        raise SystemExit("internal usage: pairs.py --pair|--census SPEC.json")
    spec = json.loads(Path(sys.argv[2]).read_text())
    if sys.argv[1] == "--census":
        args = SimpleNamespace(repo=Path(spec["repo"]), out=Path(spec["out"]), arm=spec["arm"])
        # The parent launched this worker inside the lock command, including resource admission.
        result = harness.census(args, nullcontext(), spec["program"], spec["size"])
        harness.write(Path(spec["result"]), result)
    else:
        raise SystemExit(run_worker(spec))
