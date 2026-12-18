#!/usr/bin/env python3
r"""Run Nullstar and Binary Jolt on the same programs, in alternating fresh processes.

    benchlock run paper 120 'paired workloads' -- python3 scripts/perf/eval_pairs.py \
      --spec scripts/perf/eval_workloads.json --bj-driver .../floor_scorecard \
      --nullstar-driver .../module_bench --threads 16 --output results/pairs.json

The spec is the JSON list that eval_workloads.py writes; its docstring defines the fields and
the three ways a workload's result is checked (`outputs`). `nullstar` runs
`module_bench GUEST ARG MODE` with scripts/perf/nullstar/module_bench.patch. `bj` lists the
floor_scorecard arguments; the runner adds the thread counts, release admission and, unless
--bj-profile is given, --no-profile. Either system may be left out of a workload. Setup, logs,
medians and memory records follow eth_blocks.py. Paths in the spec may use `~` and environment
variables, such as `$EVAL_GUESTS` for the directory that holds the guests.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eth_blocks import (  # noqa: E402
    MACOS, add_profile_flag, before_run, bj_profile_args, digest, driver_record, host,
    median_metrics, memory, sample_metrics, source_commit, validate_counts,
)

SYSTEMS = ("nullstar", "bj")
SELF_CHECKED_MODES = ("--shout", "--checked-stores")


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--only", nargs="+", help="workload names to run")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--bj-driver")
    parser.add_argument("--nullstar-driver")
    parser.add_argument("--bj-commit")
    parser.add_argument("--nullstar-commit")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    add_profile_flag(parser)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    validate_counts(parser, args)
    for system in args.systems:
        setattr(args, f"{system}_driver", expand(getattr(args, f"{system}_driver")))
    return args


def expand(part):
    text = os.path.expanduser(os.path.expandvars(str(part)))
    if "$" in text:
        raise ValueError(f"unresolved variable in {part}")
    return text


def check_spec(workloads, systems):
    """Reject a spec that would run nothing, merge samples, or leave a result unchecked."""
    names = [w["name"] for w in workloads]
    if not names:
        raise ValueError("the spec selects no workloads")
    if len(set(names)) != len(names):
        raise ValueError("duplicate workload names")
    for w in workloads:
        name, policy = w["name"], w.get("outputs")
        unknown = set(w) - {"name", "outputs", *SYSTEMS}
        if unknown:
            raise ValueError(f"{name}: unknown fields {sorted(unknown)}")
        selected = [s for s in systems if s in w]
        if not selected:
            raise ValueError(f"{name}: none of {list(systems)} runs this workload")
        if isinstance(policy, dict):
            if set(policy) != {"expected"} or not isinstance(policy["expected"], str):
                raise ValueError(f"{name}: outputs must be {{\"expected\": HEX}}")
            bytes.fromhex(policy["expected"])
        elif policy == "same":
            if len(selected) != 2:
                raise ValueError(f"{name}: comparing outputs needs both systems")
        elif policy == "self-checked":
            mode = w.get("nullstar", {}).get("mode")
            if "bj" in w or mode not in SELF_CHECKED_MODES:
                raise ValueError(f"{name}: only Nullstar's {'/'.join(SELF_CHECKED_MODES)} modes "
                                 "check their own outputs")
        else:
            raise ValueError(f"{name}: unknown outputs policy {policy!r}")


def invocation(args, system, workload):
    env = {"LC_ALL": "C", "RAYON_NUM_THREADS": str(args.threads)}
    if system == "nullstar":
        spec = workload["nullstar"]
        env.update(
            MAGNETAR_PCS="whir",
            MAGNETAR_BENCH_VERIFY_ONE="1",
            MAGNETAR_M_LANE_THREADS=str(max(1, args.threads // 2)),
        )
        cmd = [args.nullstar_driver, spec["guest"], spec["arg"], spec["mode"]]
    else:
        cmd = [
            args.bj_driver, *workload["bj"], "--threads", args.threads,
            "--verify-threads", 1, "--admission", "release", *bj_profile_args(args),
        ]
    return ["/usr/bin/time", "-l" if MACOS else "-v", *map(expand, cmd)], env


def run(args, system, workload, iteration, logs, samples):
    cmd, env = invocation(args, system, workload)
    prefix = f"{workload['name']}-{iteration}-{system}"
    out, err = logs / f"{prefix}.stdout", logs / f"{prefix}.stderr"
    sample = {
        "workload": workload["name"], "system": system, "iteration": iteration,
        "warmup": iteration < args.warmup, "command": cmd, "env": env,
        "stdout": str(out), "stderr": str(err),
    }
    samples.append(sample)
    with out.open("wb") as stdout, err.open("wb") as stderr:
        sample.update(before_run())
        result = subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr)
    sample["exit_code"] = result.returncode
    sample["memory_after"] = memory()
    if result.returncode:
        raise RuntimeError(f"{prefix} exited with {result.returncode}, see {err}")
    record = driver_record(system, out.read_text(), args.threads)
    sample["metrics"] = sample_metrics(record, err.read_text())
    sample["details"] = {**record["setup"], **record["details"]}
    sample["outputs"] = record["outputs"].hex()
    policy = workload["outputs"]
    if isinstance(policy, dict):
        printed = record["outputs"].rstrip(b"\0")
        if printed != bytes.fromhex(policy["expected"]).rstrip(b"\0"):
            raise ValueError(f"{prefix}: outputs {printed.hex()} differ from {policy['expected']}")
    print(prefix, f"available {sample['memory_before']['available_gib']:.1f} GiB",
          sample["metrics"], flush=True)
    return record["outputs"]


def main():
    args = arguments()
    workloads = json.loads(args.spec.read_text())
    if args.only:
        workloads = [w for w in workloads if w["name"] in args.only]
        if {w["name"] for w in workloads} != set(args.only):
            raise ValueError("unknown workload in --only")
    check_spec(workloads, args.systems)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logs = args.output.with_suffix(".logs")
    logs.mkdir(exist_ok=True)
    samples, medians = [], {}
    source = Path(__file__).resolve().parent
    report = {
        "settings": vars(args), "cwd": os.getcwd(), "host": host(),
        "commits": {"bj": source_commit(args.bj_commit, source, "--bj-commit"),
                    "nullstar": args.nullstar_commit},
        "drivers_sha256": {s: digest(Path(getattr(args, f"{s}_driver"))) for s in args.systems},
        "workloads": workloads, "samples": samples, "medians": medians,
    }

    def save():
        args.output.write_text(json.dumps(report, default=str, indent=2, allow_nan=False) + "\n")

    for workload in workloads:
        systems = [s for s in args.systems if s in workload]
        seen = {}
        for i in range(args.warmup + args.runs):
            for system in systems if i % 2 == 0 else reversed(systems):
                try:
                    outputs = run(args, system, workload, i, logs, samples)
                    if seen.setdefault(system, outputs) != outputs:
                        raise ValueError(f"{workload['name']}: {system} outputs changed between runs")
                except Exception as error:
                    report["error"] = str(error)
                    raise
                finally:
                    save()
        if workload["outputs"] == "same":
            n, b = (seen[s].rstrip(b"\0") for s in SYSTEMS)
            if n != b:
                report["error"] = f"{workload['name']}: outputs differ ({n.hex()} vs {b.hex()})"
                save()
                raise ValueError(report["error"])
        medians[workload["name"]] = {}
        for system in systems:
            rows = [s["metrics"] for s in samples
                    if s["workload"] == workload["name"] and s["system"] == system and not s["warmup"]]
            medians[workload["name"]][system] = median_metrics(
                rows, args.runs, f"{workload['name']}/{system}"
            )
        save()
    save()


if __name__ == "__main__":
    main()
