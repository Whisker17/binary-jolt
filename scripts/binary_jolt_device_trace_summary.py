#!/usr/bin/env python3
"""Produce the DeviceTrace source-share table from source_profile and cuda_outer JSONL.

Usage: python3 scripts/binary_jolt_device_trace_summary.py source.jsonl pipeline.jsonl
Keep input files from one host, build and affinity configuration together. Raw
samples remain separated by route, geometry, program, ingress, selected memory
members and instrumentation.
Source share is caller-exclusive wall attribution, not worker CPU time.
Standalone throughput differences are labelled scenarios, never pipeline savings.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


def number(value, name, *, positive=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def read_records(paths):
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if line.lstrip().startswith("{"):
                    try:
                        yield json.loads(line)
                    except ValueError as error:
                        raise ValueError(f"{path}:{line_number}: {error}") from error


def spread(values):
    return dict(median=median(values), minimum=min(values), maximum=max(values), samples=len(values))


MEMORY_SELECTION_FIELDS = ("requested", "execution", "decision")


def memory_selection(record, member):
    selection = record[member]
    if not isinstance(selection, dict):
        raise ValueError(f"{member} requires an execution selection object")
    requested, execution, decision = (selection[field] for field in MEMORY_SELECTION_FIELDS)
    if (not isinstance(requested, str) or requested not in {"cpu", "prefer", "require"}
            or not isinstance(execution, str) or execution not in {"cpu", "device"}):
        raise ValueError(f"invalid {member} execution selection")
    if decision is not None and not isinstance(decision, str):
        raise ValueError(f"invalid {member} decision")
    return requested, execution, decision


def summarize(records):
    sources = defaultdict(lambda: defaultdict(list))
    pipelines = defaultdict(list)
    source_configurations = {}
    for record in records:
        if record.get("kind") == "source_profile":
            if record["version"] != 1:
                raise ValueError("unsupported source_profile version")
            identity = (record["guest"], record["log_t"], record["geometry"],
                        record["elf_sha256"], record["input_sha256"], record["n"], record["T"])
            arm = record["arm"]
            configuration = (record["workers"], record["chunk_rows"], record["caller_topology"])
            previous = source_configurations.setdefault((identity, arm), configuration)
            if previous != configuration:
                raise ValueError(f"mixed source workers/chunk configuration for {identity}, {arm}")
            sources[identity][arm].append(number(record["wall_s"], "source wall", positive=True))
        elif record.get("kind") == "pipeline_terminal":
            receipt = record["pipeline_metrics"]
            if (receipt["pipeline_outcome"] != "succeeded"
                    or record["ingress"]["emitter"] != "SourceTracerBackend"):
                continue
            if receipt["version"] != 2:
                raise ValueError("production source-share summary requires version 2 measurements")
            common = receipt["common_intervals"]
            counters = receipt["trace_counters"]
            identity = ("production-loop", record["log_t"], record["geometry"],
                        record["elf_sha256"], record["input_sha256"],
                        counters["source_rows"], counters["rows_emitted"])
            timing = record["timing"]
            key = (*identity, record["route"], record["pcs"], record["ingress"]["requested"],
                   record["program_mode"], record["threads"], record.get("composed_cell"),
                   record.get("inner"), record.get("router_slots"), record.get("opening"),
                   record["source_caller_topology"], "cold" if record["proof"] == 0 else "warm", timing,
                   memory_selection(record, "memory_bytecode"), memory_selection(record, "memory_image"))
            pipelines[key].append((receipt, common))
    rows = []
    for key, samples in sorted(pipelines.items(), key=lambda pair: str(pair[0])):
        source = sources.get(key[:7])
        if source is None:
            raise ValueError(f"no exactly matching source_profile samples for {key[:7]}")
        source_seconds = {arm: spread(values) for arm, values in sorted(source.items())}
        source_configuration = {arm: dict(zip(("workers", "chunk_rows", "caller_topology"), source_configurations[(key[:7], arm)]))
                                for arm in sorted(source)}
        replay_config = source_configuration.get("adapt-replay")
        if replay_config is not None and replay_config["workers"] != key[11]:
            raise ValueError("source adapt-replay workers do not match production threads")
        measurements = {name: [number(common[name], name) for _, common in samples] for name in (
            "caller_exclusive_source_s", "source_trace_wall_s", "trace_adapter_replay_wall_s",
            "trace_to_ready_s", "proof_body_s", "total_s",
        )}
        pipeline = [number(receipt["pipeline_total_s"], "pipeline total", positive=True)
                    for receipt, _ in samples]
        ready_residual = [ready - source for ready, source in zip(
            measurements["trace_to_ready_s"], measurements["caller_exclusive_source_s"])]
        if any(value < -2e-9 for value in ready_residual):
            raise ValueError("exclusive source wall exceeds trace-to-ready wall")
        source_shares = [source_s / total for source_s, total in
                         zip(measurements["caller_exclusive_source_s"], pipeline)]
        residual = [number(common["t_ready"], "ready") - number(common["t_trace_done"], "trace done")
                    for _, common in samples]
        if any(value < -2e-9 for value in residual):
            raise ValueError("ready precedes source trace completion")
        row = dict(zip(("guest", "log_t", "geometry", "elf_sha256", "input_sha256", "n", "T",
                        "route", "pcs", "ingress", "program_mode", "threads", "composed_cell",
                        "inner", "router_slots", "opening", "source_caller_topology", "temperature", "timing",
                        "memory_bytecode", "memory_image"), key))
        for member in ("memory_bytecode", "memory_image"):
            row[member] = dict(zip(MEMORY_SELECTION_FIELDS, row[member]))
        row.update(pipeline_s=spread(pipeline), source_caller_exclusive_share=spread(source_shares),
                   residual_after_source_done_s=spread(residual),
                   residual_replay_validation_ingress_s=spread(ready_residual),
                   source_arms_s=source_seconds, source_configuration=source_configuration,
                   intervals_s={name: spread(values) for name, values in measurements.items()},
                   attribution="caller-exclusive source wall excludes synchronous sink callbacks; parallel work overlaps")
        if "execute-observed" in source and "trace-log" in source:
            row.update(execute_observed_s=median(source["execute-observed"]), trace_log_s=median(source["trace-log"]),
                       logging_delta_s=median(source["trace-log"]) - median(source["execute-observed"]),
                       logging_delta_ns_per_instruction=(median(source["trace-log"]) - median(source["execute-observed"])) * 1e9 / key[5])
        if "serial" in source:
            row["standalone_serial_share_scenario"] = median(source["serial"]) / median(pipeline)
        rows.append(row)
    if not rows:
        raise ValueError("no successful measured production pipelines")
    return rows


def markdown(rows):
    columns = ("route", "pcs", "threads", "composed_cell", "inner", "router_slots", "opening", "memory_bytecode", "memory_image", "source_caller_topology",
               "log_t", "ingress", "program_mode", "temperature", "timing", "n", "T")
    print("| " + " | ".join((*columns, "pipeline s", "source caller share", "execution pass s", "trace log s", "replay/validation/ingress s")) + " |")
    print("|" + "---|" * (len(columns) + 5))
    for row in rows:
        values = [(json.dumps(row[name], sort_keys=True) if isinstance(row[name], dict) else str(row[name]))
                  .replace("|", "\\|") for name in columns]
        values.extend((f"{row['pipeline_s']['median']:.6f}",
                       f"{100 * row['source_caller_exclusive_share']['median']:.2f}%",
                       f"{row['execute_observed_s']:.6f}" if "execute_observed_s" in row else "missing",
                       f"{row['trace_log_s']:.6f}" if "trace_log_s" in row else "missing",
                       f"{row['residual_replay_validation_ingress_s']['median']:.6f}"))
        print("| " + " | ".join(values) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", nargs="+")
    parser.add_argument("--format", choices=("jsonl", "markdown"), default="jsonl")
    args = parser.parse_args()
    rows = summarize(read_records(args.jsonl))
    if args.format == "markdown":
        markdown(rows)
    else:
        for row in rows:
            print(json.dumps(row, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
