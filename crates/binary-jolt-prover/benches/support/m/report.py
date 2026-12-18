"""Result schema check and Markdown table for the `guests.py` complete-proof comparison."""

import re
import statistics

SCHEMA_VERSION = 3
STATUSES = ("ok", "skipped", "failed")
SHA1 = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
ARM_KEYS = ("sha", "rustc", "channel", "profile", "features", "rustflags", "binary_sha256", "elfs")
CELL_KEYS = ("arm", "program", "size", "status")
OK_KEYS = ("iterations", "cycles", "log_T", "prove_ms", "verify_ms", "proof_bytes", "proof_sha3",
           "peak_requested_bytes", "peak_requested_bytes_max", "peak_rss_bytes", "load_before", "load_after")


def validate_result(result):
    """Return a list of schema errors; an empty list means the result file is well formed."""
    errors = []
    if result.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    for key in ("harness_head", "host", "threads", "samples", "arms", "cells"):
        if key not in result:
            errors.append(f"missing top-level key {key}")
    if errors:
        return errors
    if not SHA1.fullmatch(str(result["harness_head"])):
        errors.append("harness_head is not a full SHA")
    arms = result["arms"]
    for name, arm in arms.items():
        for key in ARM_KEYS:
            if key not in arm:
                errors.append(f"arm {name} lacks {key}")
        if not SHA1.fullmatch(str(arm.get("sha"))):
            errors.append(f"arm {name} sha is not a full SHA")
        if not SHA256.fullmatch(str(arm.get("binary_sha256"))):
            errors.append(f"arm {name} binary_sha256 is not a SHA-256")
        for elf, value in (arm.get("elfs") or {}).items():
            if not SHA256.fullmatch(str(value)):
                errors.append(f"arm {name} ELF {elf} digest is not a SHA-256")
    for index, cell in enumerate(result["cells"]):
        where = f"cell {index}"
        for key in CELL_KEYS:
            if key not in cell:
                errors.append(f"{where} lacks {key}")
        if cell.get("arm") not in arms:
            errors.append(f"{where} names unknown arm {cell.get('arm')}")
        status = cell.get("status")
        if status not in STATUSES:
            errors.append(f"{where} has unknown status {status}")
        elif status == "ok":
            errors.extend(f"{where} lacks {key}" for key in OK_KEYS if key not in cell)
        elif not cell.get("reason"):
            errors.append(f"{where} is {status} without a reason")
        if "components" in cell and not isinstance(cell["components"], dict):
            errors.append(f"{where} components must be an object")
    return errors


def number(value, places=1):
    return "-" if value is None else f"{value:,.{places}f}"


def stats(values):
    return {"samples": values, "min": min(values), "median": statistics.median(values), "max": max(values)}


def render_stress(result):
    """Report verified isolated block windows separately from complete M-free controls."""
    if result.get("schema") not in ("block-stress-v1", "block-stress-v2"):
        raise ValueError("expected block-stress-v1 or block-stress-v2 result")
    separate = result["schema"] == "block-stress-v2"
    if separate and any(cell["status"] == "ok" and (
            cell.get("verification_timing") != "separate-decode-v1" or "decode_s" not in cell)
            for cell in result["cells"]):
        raise ValueError("version 2 requires separate decode and verification timings")
    policy = result.get("thread_policy", "historical worker policy unrecorded")
    lines = ["# Block stress benchmark", "",
             f"{policy.capitalize()} ({result['threads']} workers), {result['samples']} runs per cell; "
             f"protocol {result['protocol']}; host {result['host'].get('cpu', '?')}.", "",
             "Block rows are isolated chunk proofs. No whole-block join was verified. "
             "Input-loop rows prove complete M-free executions at equal padded log T. "
             "Memory includes preprocessing and tracing; RAM geometry differs from the control.", "",
             "| block/control | log T | chunk | scope | prove s min / median / max | "
             "decode ms min / median / max | verify ms min / median / max | proof bytes | RSS GiB min / median / max | status |",
             "|---|---:|---:|---|---|---|---|---:|---|---|"]
    def spread(value, divisor=1, places=3):
        return " / ".join(number(value[key] / divisor, places) for key in ("min", "median", "max"))
    controls = {cell["size"]: cell for cell in result["cells"]
                if cell["program"] == "control" and cell["status"] == "ok"}
    for cell in result["cells"]:
        prefix = f"| {cell['program']} | {cell['size']} | {cell['index'] if cell['index'] is not None else '-'} |"
        if cell["status"] != "ok":
            lines.append(f"{prefix} - | - | - | - | - | - | {cell['status']}: {cell['reason']} |")
            continue
        decode = spread(cell["decode_s"], 0.001, 6) if separate else "unrecorded"
        verify = spread(cell["verify_s"], 0.001, 6) + ("" if separate else " (historical timer)")
        lines.append(f"{prefix} {cell['proof_scope']} | {spread(cell['prove_s'])} | {decode} | {verify} "
                     f"| {cell['proof_bytes']:,} | {spread(cell['peak_rss'], 2**30)} | verified |")
    lines += ["", "Differences below compare the block window with the equal-log-T input-loop control. "
              "They include workload, RAM and preprocessing differences and do not isolate M alone.", "",
              "| block | log T | M records | extra prove s | extra decode ms | extra verify ms | extra proof bytes | extra RSS GiB | µs / M record |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cell in result["cells"]:
        if cell["program"] == "control" or cell["status"] != "ok" or cell["size"] not in controls:
            continue
        control = controls[cell["size"]]
        extra = cell["prove_s"]["median"] - control["prove_s"]["median"]
        records = cell.get("records")
        per_m = None if not records else extra * 1e6 / records
        decode_delta = number((cell["decode_s"]["median"] - control["decode_s"]["median"]) * 1000, 6) if separate else "-"
        verify_delta = number((cell["verify_s"]["median"] - control["verify_s"]["median"]) * 1000, 6) if separate else "-"
        lines.append(f"| {cell['program']} | {cell['size']} | {records if records is not None else '-'} "
                     f"| {number(extra, 3)} | {decode_delta} | {verify_delta} "
                     f"| {cell['proof_bytes'] - control['proof_bytes']} "
                     f"| {(cell['peak_rss_bytes'] - control['peak_rss_bytes']) / 2**30:.3f} | {number(per_m, 3)} |")
    if not separate:
        lines += ["", "Historical version 1 receipts mix decode-plus-verification block timers with "
                  "verification-only control timers. Decode and verification deltas are unavailable."]
    lines += ["", "Raw result.json retains commands, SHA-256 provenance, load and compiling lines, "
              "sample values, phase timings, resource refusals and Perfetto paths. "
              "Phase spans can overlap and must not be summed as exclusive time."]
    lines += ["", "| block/control | log T | phase | seconds min / median / max |",
              "|---|---:|---|---|"]
    for cell in result["cells"]:
        if cell["status"] == "ok":
            for name, value in sorted(cell["phase_s"].items()):
                lines.append(f"| {cell['program']} | {cell['size']} | {name} | {spread(value)} |")
    return "\n".join(lines) + "\n"


def per_record(cell, control):
    """Marginal cost in units of one padded control cycle, at the same log T."""
    if cell["size"] != control["size"] or cell["records"] <= 0:
        raise ValueError("per-record cost requires matching sizes and positive record count")
    extra = cell["prove_ms"]["median"] - control["prove_ms"]["median"]
    record_ms = extra / cell["records"]
    return extra, record_ms, record_ms / (control["prove_ms"]["median"] / 2**cell["size"])


def render_markdown(result):
    """One row per (program, size, arm); ratios are against the first arm of the same cell.

    A cell may carry an optional `components` object (for example the BitZ byte reconciliation)."""
    errors = validate_result(result)
    if errors:
        raise ValueError("; ".join(errors))
    host = result["host"]
    lines = [
        "# Complete-proof comparison", "",
        f"Threads {result['threads']}, samples per cell {result['samples']} (medians), "
        f"host {host.get('cpu', '?')}, {host.get('os', '?')}.", "",
        "| arm | protocol | SHA | rustc | channel | binary SHA-256 |", "|---|---|---|---|---|---|",
    ]
    for name, arm in result["arms"].items():
        lines.append(f"| {name} | {arm.get('protocol', 'legacy')} | `{arm['sha']}` | {arm['rustc']} | {arm['channel']} "
                     f"| `{arm['binary_sha256']}` |")
    lines += ["", "| arm | guest ELF | SHA-256 |", "|---|---|---|"]
    for name, arm in result["arms"].items():
        lines += [f"| {name} | {path} | `{value}` |" for path, value in sorted(arm["elfs"].items())]
    first = next(iter(result["arms"]), None)
    baseline = {(c["program"], c["size"]): c for c in result["cells"]
                if c["arm"] == first and c["status"] == "ok"}
    lines += ["", "| program | log T | arm | prove ms | prove / first | verify ms | proof bytes "
              "| requested GiB (median / max) | peak RSS GiB | load before / after | note |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cell in result["cells"]:
        key = (cell["program"], cell["size"])
        head = f"| {cell['program']} | {cell['size']} | {cell['arm']} |"
        if cell["status"] != "ok":
            lines.append(f"{head} - | - | - | - | - | - | - | {cell['status']}: {cell['reason']} |")
            continue
        ratio = None
        if key in baseline:
            ratio = cell["prove_ms"]["median"] / baseline[key]["prove_ms"]["median"]
        lines.append(
            f"{head} {number(cell['prove_ms']['median'])} | {number(ratio, 3)} "
            f"| {number(cell['verify_ms']['median'])} | {cell['proof_bytes']:,} "
            f"| {cell['peak_requested_bytes'] / 2**30:.2f} / {cell['peak_requested_bytes_max'] / 2**30:.2f} "
            f"| {cell['peak_rss_bytes'] / 2**30:.2f} "
            f"| {cell['load_before']:.2f} / {cell['load_after']:.2f} | {cell.get('note', '')} |")
    controls = {(c["arm"], c["size"]): c for c in result["cells"]
                if c["program"] == "input-loop" and c["status"] == "ok"}
    lines += ["", "Marginal prove cost = (guest prove ms − input-loop prove ms) / M records. "
              "Base cycles = marginal ms / (input-loop prove ms / 2^log T). "
              "Each arm uses its own RV64I input-loop control; M guests use RV64IM. "
              "Times are sample medians; cycles here are padded trace cycles.", "",
              "| guest | log T | arm | M records | extra prove ms | µs / record | base cycles / record "
              "| extra verify ms | extra proof bytes | extra peak RSS GiB | gate |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cell in result["cells"]:
        key = (cell["arm"], cell["size"])
        if cell["status"] != "ok" or not cell.get("records") or key not in controls:
            continue
        control = controls[key]
        extra, ms, cycles = per_record(cell, control)
        gate = {"m-modmul256": 18, "m-base-convert": 27}.get(cell["program"])
        verdict = "-" if gate is None else f"{'PASS' if cycles <= gate else 'FAIL'} (≤{gate})"
        lines.append(f"| {cell['program']} | {cell['size']} | {cell['arm']} | {cell['records']:,} "
                     f"| {number(extra)} | {number(ms * 1000, 3)} | {number(cycles, 3)} "
                     f"| {number(cell['verify_ms']['median'] - control['verify_ms']['median'])} "
                     f"| {cell['proof_bytes'] - control['proof_bytes']} "
                     f"| {(cell['peak_rss_bytes'] - control['peak_rss_bytes']) / 2**30:.3f} | {verdict} |")
    lines += ["", "| guest | log T | arm | prove ms min / median / max | verify ms min / median / max |",
              "|---|---|---|---|---|"]
    for cell in result["cells"]:
        if cell["status"] == "ok":
            ranges = [" / ".join(number(f(cell[phase]["samples"]))
                                 for f in (min, statistics.median, max))
                      for phase in ("prove_ms", "verify_ms")]
            lines.append(f"| {cell['program']} | {cell['size']} | {cell['arm']} | {' | '.join(ranges)} |")
    if result.get("measurement"):
        lines += ["", "Each pair holds one benchmark lock. Raw observations record load and compiler activity "
                  "for both arms. Compare minima when load varies; sample ranges are descriptive, not confidence intervals."]
        names = list(result["arms"])
        if len(names) == 2:
            right = {(c["program"], c["size"]): c for c in result["cells"]
                     if c["arm"] == names[1] and c["status"] == "ok"}
            lines += ["", "| guest | log T | whole-proof range comparison |", "|---|---|---|"]
            for key, left in baseline.items():
                if key not in right:
                    continue
                a, b = left["prove_ms"]["samples"], right[key]["prove_ms"]["samples"]
                comparison = (f"{names[1]} faster" if max(b) < min(a) else
                              f"{names[1]} slower" if min(b) > max(a) else "ranges overlap")
                lines.append(f"| {key[0]} | {key[1]} | {comparison} |")
    return "\n".join(lines) + "\n"
