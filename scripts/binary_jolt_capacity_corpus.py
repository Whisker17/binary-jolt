#!/usr/bin/env python3
"""Validate independent, unpadded production censuses against a reference.

Input JSONL has one run per block, trace_bits and hash_suite (1 or 2). Every
cut reports counts in global ID order, or flags (GF, Keccak short, Keccak
sponge, Zbc, load, store), m and bigint in catalogue order. The old exponent
cannot determine a count. A complete capture must supply both partitions,
both straddles and the boundary inputs to admit_edge.

By default, use the reference cuts at 25 and 26. A second hash suite must
agree with the first. For recapture, give continuations_cpu --seed-cuts
one suite per block and trace size, e.g. filter the corpus with
jq -c 'select(.hash_suite == 1)'.

Use --fixed-window to match only block IDs and input digests against the
reference. Both suites must then agree on every newly measured cut.
Use --m1-block BLOCK for each extra block captured at both 23 and 24.
Without --output, write the validated JSONL to stdout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

REFERENCE = Path(__file__).resolve().parents[1] / (
    "crates/binary-jolt-verifier/src/admission/descriptor/continuation_corpus.jsonl"
)


def number(value, name, maximum=(1 << 64) - 1):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def vector(values, size, name):
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"expected {size} {name} counts")
    return [number(n, name, (1 << 32) - 1) for n in values]


def edge_counts(cut):
    if "counts" in cut:
        if {"flags", "m", "bigint"} & cut.keys():
            raise ValueError("ambiguous census")
        return vector(cut["counts"], 29, "record")
    return (vector(cut["flags"], 6, "flag") + vector(cut["m"], 13, "M")
            + vector(cut["bigint"], 10, "Bigint"))


def validate_edges(run, reference):
    cuts = run["cuts"]
    if not cuts or len(cuts) > number(run["horizon"], "horizon", (1 << 32) - 1):
        raise ValueError("invalid horizon")
    if reference and len(reference) != len(cuts):
        raise ValueError("reference cut count differs")
    totals = [0] * 30
    edges = []
    for i, cut in enumerate(cuts):
        last = i + 1 == len(cuts)
        role = ("Single" if last else "First") if i == 0 else ("Last" if last else "Middle")
        if number(cut["index"], "index") != i or cut["role"] != role:
            raise ValueError(f"wrong role or index at cut {i}")
        rows = number(cut["rows"], "rows", 1 << run["trace_bits"])
        if not rows or not 5 <= number(cut["ram"], "ram") <= 32:
            raise ValueError(f"invalid size at cut {i}")
        for field in ("entry_pc", "exit_pc", "image_extent"):
            number(cut[field], field)
        for field in ("highest_scalar_access", "highest_port_access"):
            if cut[field] is not None:
                number(cut[field], field)
        for field, absent in (("incoming_snapshot_bits", i == 0), ("outgoing_snapshot_bits", last)):
            bits = cut[field]
            if absent != (bits is None) or (bits is not None and not 5 <= number(bits, field) <= cut["ram"]):
                raise ValueError(f"invalid {field} at cut {i}")
        if i and (cuts[i - 1]["exit_pc"] != cut["entry_pc"] or
                  cuts[i - 1]["outgoing_snapshot_bits"] != cut["incoming_snapshot_bits"]):
            raise ValueError(f"broken seam at cut {i}")
        counts = edge_counts(cut)
        if sum(counts) > rows:
            raise ValueError(f"record census exceeds live rows at cut {i}")
        if reference:
            old = reference[i]
            if "counts" in old:
                matches = counts == edge_counts(old)
            else:
                matches = counts[6:19] == old["m"] and counts[19:] == old["bigint"]
            if rows != old["rows"] or cut["ram"] != old["ram"] or not matches:
                raise ValueError(f"fixed boundary, RAM or census differs at cut {i}")
        edge = {k: v for k, v in cut.items() if k not in ("families", "flags", "m", "bigint")}
        edge["counts"] = counts
        edges.append(edge)
        totals[0] += rows
        for j, count in enumerate(counts, 1):
            totals[j] += count
    return totals, edges


def reference_cuts(reference, fixed_window):
    fixed, digests = {}, {}
    seen = set()
    for run in reference:
        block = number(run["block"], "block")
        digest = run["input_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", digest) or digests.setdefault(block, digest) != digest:
            raise ValueError(f"invalid reference for block {block}")
        if fixed_window:
            continue
        bits = number(run["trace_bits"], "trace_bits")
        key = block, bits
        if "hash_suite" in run:
            if bits not in (25, 26):
                continue
            suite = number(run["hash_suite"], "hash_suite")
            if suite not in (1, 2) or (key, suite) in seen:
                raise ValueError(f"invalid or duplicate reference suite for {key}")
            seen.add((key, suite))
            if not run["cuts"] or any("counts" not in cut for cut in run["cuts"]):
                raise ValueError(f"missing reference counts for {key}")
            if fixed.setdefault(key, run["cuts"]) != run["cuts"]:
                raise ValueError(f"reference hash suite cuts differ for {key}")
            continue
        if (bits not in (25, 26) or key in fixed or not run["cuts"] or
                any("counts" in cut for cut in run["cuts"])):
            raise ValueError(f"invalid reference for {key}")
        fixed[key] = run["cuts"]
    if not digests:
        raise ValueError("empty reference")
    if not fixed_window and len(fixed) != 2 * len(digests):
        raise ValueError("expected fixed cuts at both 25 and 26")
    return fixed, digests


def convert(reference, captures, m1_blocks=(), *, fixed_window=False):
    """Validate all runs before publishing any cut. Never infer a missing count."""
    fixed, digests = reference_cuts(reference, fixed_window)
    sizes = {(block, bits) for block in digests for bits in (25, 26)}
    for block in m1_blocks:
        if block not in digests:
            raise ValueError(f"unknown M1 block {block}")
        sizes.update(((block, 23), (block, 24)))
    required = {(b, t, suite) for b, t in sizes for suite in (1, 2)}
    results, totals = {}, {}
    for run in captures:
        key = tuple(number(run[k], k) for k in ("block", "trace_bits", "hash_suite"))
        block, bits, _ = key
        if key not in required or key in results:
            raise ValueError(f"unexpected or duplicate capture {key}")
        if run["input_sha256"] != digests[block] or not isinstance(run["cut_source"], str) or not run["cut_source"].strip():
            raise ValueError(f"missing source or mismatched input for {key}")
        for field in ("public_words", "initial_image_extent"):
            number(run[field], field)
        if run["advice_bytes"] is not None:
            number(run["advice_bytes"], "advice_bytes")
        try:
            total, edges = validate_edges(run, fixed.get((block, bits)))
        except (KeyError, ValueError) as error:
            raise ValueError(f"capture {key}: {error}") from error
        if totals.setdefault(block, total) != total:
            raise ValueError(f"row or record totals differ at {key}")
        if fixed_window and any(edge["ram"] != 26 for edge in edges):
            raise ValueError(f"expected fixed-window RAM 26 at {key}")
        results[key] = dict(run, cuts=edges)
    missing = required - results.keys()
    if missing:
        raise ValueError(f"missing capture {min(missing)}")
    if fixed_window:
        for block, bits in sizes:
            if results[block, bits, 1]["cuts"] != results[block, bits, 2]["cuts"]:
                raise ValueError(f"hash suite cuts differ for block {block} at {bits}")
    return [results[key] for key in sorted(results)]


def read_runs(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--fixed-window", action="store_true")
    parser.add_argument("--m1-block", type=int, action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        captures = (run for path in args.captures for run in read_runs(path))
        runs = convert(read_runs(args.reference), captures, args.m1_block,
                       fixed_window=args.fixed_window)
        document = "".join(json.dumps(run, separators=(",", ":"), sort_keys=True) + "\n" for run in runs)
        if args.output:
            args.output.write_text(document)
        else:
            sys.stdout.write(document)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
