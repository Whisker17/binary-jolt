"""Measure one isolated gpu_stage_audit invocation on an idle GPU.

Build the isolated Linux executable with
BINARY_JOLT_VRAM_SHA=$(git rev-parse HEAD) cargo rustc -p binary-jolt-cuda \\
    --features cuda,test-utils --profile gpu-bench --example gpu_stage_audit -- \\
    -C link-arg=-Wl,--wrap=cudaLaunchKernel,--wrap=cudaLaunchCooperativeKernel \\
    -C link-arg=-Wl,--wrap=cudaMemcpyAsync,--wrap=cudaMemsetAsync,--wrap=bjg_ram_reset
Run python3 vram.py BINARY NEW_DIR mixed_rv64im/rv64im/T26 --device GPU-...
Use the full device UUID. Run ordinary timing controls without the build variable.
"""

import argparse
import json
import os
import re
import subprocess
import time
import uuid
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Thread

MIB = 1 << 20
LIMIT = 31 << 30
FIRST_RECORD = "cuda.whir.open.first_record"


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Sample:
    seq: int
    ns: int
    device: int
    total: int
    free: int
    live: int
    op: str
    stream: int
    handle: int
    value: int
    role: str
    scope: str
    path: tuple

    @property
    def used(self):
        return self.total - self.free


def main_span(sample, name):
    matches = [i for i, (stage, _) in enumerate(sample.path) if stage == name]
    require(sample.role == "main" and len(matches) == 1 and sample.path[0][0] == "audit.prove",
            f"unbound {name} marker")
    return sample.path[:matches[0] + 1]


def samples(lines, identity):
    header, *records = lines
    require(header == identity, "wrong build, run, GPU or case")
    result, arenas, streams, graphs = [], {}, [], set()
    pending = releasing = None
    ingress = opening = None
    pairs = {"sync": "complete", "wait": "ready", "launch": "launched",
             "kernel": "submitted", "copy_begin": "copy", "transfer_begin": "transfer",
             "fill": "filled", "depend": "ordered", "destroy": "destroyed", "graph_drop": "graph_dropped"}
    expected = {}
    captures = {}
    launched = set()
    reuse = set()
    for line in records:
        fields = line.split("\t")
        if fields[0] == "failed":
            require(fields == ["failed", "2", str(pending)], "unexpected allocation failure")
            pending = None
            continue
        require(len(fields) == 13, "invalid VRAM sample")
        path = tuple(frame.rsplit(":", 1) for frame in fields[12].split(",") if frame)
        s = Sample(*map(int, fields[:6]), fields[6], *map(int, fields[7:10]), *fields[10:12], path)
        require(s.seq == len(result) + 1 and s.ns >= 0 and s.device == 0 and
                (not result or (s.ns > result[-1].ns and s.total == result[0].total)),
                "stale, missing or duplicate sample")
        require(s.role in ("main", "worker") and 0 <= s.free <= s.total and
                0 <= s.live <= s.used and 0 < s.total < 2**64, "impossible device reading")
        require(pending is None or s.op == "alloc", "missing allocation result")
        require(releasing is None or s.op == "release", "missing release")
        require(all(len(frame) == 2 and frame[1].isdecimal() for frame in path), "bad stage ID")
        key = (s.stream, s.handle, s.path, s.scope)
        if s.role in expected:
            require(expected.pop(s.role) == (s.op, key), "unpaired operation")
        else:
            require(s.op not in pairs.values(), "orphan completion")
        if s.op == "ram_reset":
            expected[s.role] = ("fill", key)
        elif s.op in pairs:
            expected[s.role] = (pairs[s.op], key)
        if s.op in ("sync", "complete"):
            require(s.stream == 0 or s.stream in streams, "foreign sync stream")
        elif s.op in ("copy_begin", "copy", "depend", "ordered", "fill", "filled"):
            require(s.stream in streams, "foreign stream")
        elif s.op == "ingress":
            require(len(streams) == 2 and s.stream == streams[1], "foreign ingress stream")
        elif s.op in ("submit", "whir_submit", "whir_complete", "capture", "launch", "launched",
                      "reuse", "kernel", "submitted", "ram_reset"):
            require(streams and s.stream == streams[0], "foreign compute stream")
        elif s.op != "stream":
            require(s.stream == 0, "unexpected stream")
        if s.op == "ingress":
            ingress = main_span(s, "cuda.ingress")
        elif s.op in ("copy_begin", "transfer_begin") and any(n == "cuda.ingress" for n, _ in path):
            require(main_span(s, "cuda.ingress") == ingress and s.stream == streams[1],
                    "misattributed ingress upload")
        elif s.op in ("opening", "retire"):
            span = main_span(s, "rv64i.open")
            require(ingress and span[0] == ingress[0] and s.scope, "foreign proof opening")
            if s.op == "opening":
                require(opening is None, "duplicate opening")
                opening = (span, s.value, s.scope)
            else:
                require(opening == (span, s.value, s.scope), "foreign retirement")
                opening = None
        if s.op == "capture":
            require(s.role not in captures, "nested capture")
            captures[s.role] = s.path
        if s.op == "baseline":
            require(s.value > 0, "empty allocation")
            pending = s.value
        elif s.op == "alloc":
            require(s.handle > 0 and s.handle not in arenas and pending == s.value, "bad allocation")
            arenas[s.handle], pending = pending, None
        elif s.op == "free":
            require(s.handle in arenas, "foreign arena")
            releasing = s.handle
        elif s.op == "release":
            require(s.handle == releasing, "wrong release")
            del arenas[s.handle]
            releasing = None
        elif s.op == "stream":
            require(s.stream > 0 and s.stream not in streams, "duplicate stream")
            streams.append(s.stream)
        elif s.op == "instantiate":
            require(s.handle > 0 and s.handle not in graphs, "duplicate graph")
            require(captures.pop(s.role, None) == s.path, "missing or foreign capture")
            graphs.add(s.handle)
        elif s.op in ("launch", "launched", "reuse", "destroy", "destroyed"):
            require(s.handle in graphs, "unknown graph")
            if s.op == "reuse":
                require(s.handle in launched, "reuse before launch")
                expected[s.role] = ("launch", key)
                reuse.add(s.handle)
            elif s.op == "launch":
                require((s.handle in launched) == (s.handle in reuse), "wrong cache state")
                reuse.discard(s.handle)
                launched.add(s.handle)
            elif s.op == "destroyed":
                require(s.handle in launched, "unlaunched executable")
                launched.remove(s.handle)
                graphs.remove(s.handle)
        elif s.op == "ingress":
            require(s.handle in arenas, "foreign proof arena")
        else:
            require(s.op in pairs or s.op in pairs.values() or s.op in {
                "session", "select", "submit", "capture", "opening", "retire", "cancel", "ram_reset",
                "whir_submit", "whir_complete"}, "unknown operation")
        require(s.live == sum(arenas.values()), "wrong live bytes")
        result.append(s)
    require(result and result[0].op == "baseline" and result[-1].op == "release" and
            not arenas and not graphs and not pending and not releasing and not expected and
            not captures and opening is None, "incomplete teardown")
    return result


def peaks(points):
    used = max(points, key=lambda s: s.used)
    outside = max(points, key=lambda s: s.used - s.live)
    return dict(measured_vram_mib=used.used / MIB, out_of_arena_bytes=outside.used - outside.live,
                vram_samples=len(points), vram_peak_ns=used.ns, out_of_arena_peak_ns=outside.ns)


def intervals(points, generation, continuation):
    # Include samples on other streams between the first and last device operation
    # in each span. Repeated spans have distinct IDs even when their names agree.
    ranges = defaultdict(dict)
    ingress, = [s for s in points if s.op == "ingress"]
    require(ingress.path, "unbound ingress")
    main = ingress.path[0]
    genesis = set()
    windows = {}
    previous = {}
    for i, s in enumerate(points):
        require(s.path, "unattributed proof sample")
        root, token = s.path[0]
        worker = s.role == "worker"
        require(root == ("continuation.certificate.worker" if worker else "audit.prove")
                and (not worker or continuation and generation == 1), "unbound worker or proof")
        if s.op == "whir_submit":
            require(s.role not in windows, "nested WHIR submission")
            windows[s.role] = i
        elif s.op == "whir_complete":
            first = windows.pop(s.role, None)
            require(first is not None and s.path == points[first].path, "foreign WHIR completion")
            ranges[FIRST_RECORD][s.role, token, first] = [first, i]
        if not worker and s.path[0] != main:
            require(continuation and generation == 0 and s.seq < ingress.seq, "stale proof root")
            genesis.add(token)
            require(len(genesis) == 1, "duplicate genesis")
            ranges["continuation.genesis"].setdefault((s.role, token, token), [i, i])[1] = i
        for name, span in s.path[int(not worker):]:
            if name in ("continuation.certificate.worker", "continuation.certificate.open"):
                require(worker, "certificate executed on main thread")
            key = (s.role, token, span)
            if key in ranges[name]:
                require(ranges[name][key][1] == previous[s.role], f"disjoint span for {name}")
            ranges[name].setdefault(key, [i, i])[1] = i
        previous[s.role] = i
    require(not windows, "missing WHIR completion")
    return ranges


# These producers only record nodes. Their device interval is the enclosing
# graph submission. CUDA forbids memory queries inside capture.
CAPTURED = {
    "cuda.router_cycles.round": "cuda.router_cycles.run",
    "cuda.router_cycles.terminal": "cuda.router_cycles.run",
    "cuda.reduce_cycles.round": "cuda.reduce_cycles.composite",
    **{f"cuda.hosted_records.{part}": "cuda.reduce_cycles.composite"
       for part in ("round", "endpoint", "indicators")},
}


def captured(points, name, parents):
    # Only a fresh capture records nodes. A cached replay or another operation
    # in the parent span cannot identify the graph that recorded this round.
    matches = {}
    for key, (first, last) in parents.items():
        fresh = set()
        for i in range(first, last + 1):
            s = points[i]
            if s.role != key[0]:
                continue
            if s.op == "instantiate":
                fresh.add(s.handle)
            elif s.op == "launch" and s.handle in fresh:
                fresh.remove(s.handle)
                end = next(j for j in range(i + 1, len(points)) if points[j].role == s.role)
                require(end <= last, f"split graph submission for {name}")
                matches[s.role, key[1], i] = [i, end]
    require(len(matches) == 1, f"unsubmitted or ambiguous graph for {name}")
    return matches


class Monitor:
    def __init__(self, points, readings, device):
        require(all(gpu == device and mib >= 0 for _, gpu, mib in readings), "wrong SMI device")
        times = [s.ns for s in points]
        self.times, self.mib, self.residual = [], [], []
        for ns, _, mib in readings:
            if not times[0] <= ns <= times[-1]:
                continue
            # Compare only with the enclosing pair, including gaps between stages.
            # A larger peak elsewhere in the same pass cannot explain this reading.
            left, right = bisect_right(times, ns) - 1, bisect_left(times, ns)
            bound = max(points[left].used, points[right].used)
            self.times.append(ns)
            self.mib.append(mib)
            self.residual.append(max(0, mib * MIB - bound))
        self.covered = (bool(self.times) and readings[0][0] <= times[0] and
                        readings[-1][0] >= times[-1] and all(
                            0 < b[0] - a[0] <= 500_000_000 for a, b in zip(readings, readings[1:])
                            if b[0] >= times[0] and a[0] <= times[-1]))

    def measure(self, points, windows):
        indices, hits = set(), set()
        covered = self.covered
        for first, last in windows:
            indices.update(range(first, last + 1))
            local = range(bisect_left(self.times, points[first].ns),
                          bisect_right(self.times, points[last].ns))
            covered = covered and bool(local)
            hits.update(local)
        result = peaks([points[i] for i in sorted(indices)])
        residual = max((self.residual[i] for i in hits), default=None)
        result.update(smi_samples=len(hits), smi_peak_mib=max((self.mib[i] for i in hits), default=None),
                      smi_residual_bytes=residual, vram_coverage_complete=covered and residual == 0)
        return result


def proof(rows, points, generation, continuation, monitor):
    total = rows[-1]
    require(total["stage"] == "prove_total", "missing proof total")
    execution = total["execution"]
    scope = execution["scope"]
    require(total.get("gpu_ms") is not None and
            execution["proof"] == generation and execution["cut"] == (generation if continuation else None)
            and scope and total["proof_bytes_equal"] is True and
            total.get("certificate_bytes_equal") is not False, "unverified or stale proof")
    if continuation and generation == 1:
        require(total.get("certificate_bytes_equal") is True, "unverified certificate")
    markers = [s for s in points if s.op in ("ingress", "opening", "retire")]
    require([s.op for s in markers] == ["ingress", "opening", "retire"] and
            all(s.value == generation for s in markers) and markers[1].scope == scope and
            all(not s.scope or s.scope == scope for s in points), "wrong generation or scope")
    ranges = intervals(points, generation, continuation)
    require(any(s.op == "copy" and any(name == "cuda.ingress" for name, _ in s.path)
                for s in points), "missing ingress upload")
    if continuation and generation == 1:
        require("continuation.certificate.open" in ranges, "missing worker")
    # The timing recorder subtracts child waits from the parent. Each validated
    # pair belongs to exactly one leaf, even across repeated or overlapping spans.
    waits = Counter()
    for s in points:
        if s.op in ("sync", "wait", "depend"):
            name, span = s.path[-1]
            if name == "audit.prove":
                if s.path[0] == markers[0].path[0]:
                    continue  # The proof root has no exclusive timing row.
                name = "continuation.genesis"
            waits[name, s.role, s.path[0][1], span] += 1
    measured = defaultdict(list)
    for row in rows:
        if row.get("gpu_ms") is not None:
            measured[row["stage"]].append(row)
    require(ranges.keys() <= measured.keys(), f"missing timing rows: {ranges.keys() - measured.keys()}")
    seen = set()
    for row in rows:
        name = row["stage"]
        require((name, row["top_level"]) not in seen, "duplicate stage")
        seen.add((name, row["top_level"]))
        reported = row.get("waits", 0)
        require(type(reported) is int and reported >= 0 and
                (not reported or row.get("gpu_ms") is not None), f"invalid waits for {name}")
        if row is total:
            own, windows = points, [(0, len(points) - 1)]
        elif row.get("gpu_ms") is None or not (name == FIRST_RECORD or reported or
                any(row.get(k) for k in ("launches", "graph_nodes", "h2d_mib", "d2h_mib"))):
            continue
        else:
            spans = ranges.get(name)
            if name == FIRST_RECORD:
                row["vram_graph"] = "whir_submit"
            if not spans and name in CAPTURED and row["graph_nodes"] and not row["launches"]:
                require(row["count"] > 0, f"empty graph for {name}")
                spans = captured(points, name, ranges.get(CAPTURED[name], {}))
                row["vram_graph"] = CAPTURED[name]
            else:
                require(spans and row["count"] > 0, f"missing spans for {name}")
                if len(measured[name]) == 2:
                    # Only the outer instance of a nested same-name pair can be top level.
                    require(name in {"rv64i.router.cycles", "rv64i.router.slots", "continuation.seal"},
                            f"ambiguous stage {name}")
                    keys = list(spans)
                    spans = {k: spans[k] for k in (keys[:1] if row["top_level"] else keys[1:])}
                # Fold receipts and the inner seal can return without any device work.
                partial = name in {"cuda.whir.open.fold", "cuda.whir.open.fold_levels", "continuation.seal"}
                require(len(spans) == row["count"] or partial and len(spans) < row["count"],
                        f"wrong interval count for {name}")
            require(spans, f"missing device interval for {name}")
            observed = sum(waits.pop((name, *key), 0) for key in spans)
            require(observed == reported, f"wrong exclusive wait count for {name}")
            windows = spans.values()
            own = []
            for (role, _, _), (first, last) in spans.items():
                local = [s for s in points[first:last+1] if s.role == role]
                require(any(s.op != "select" for s in local), f"selection alone for {name}")
                own.extend(local)
        # One host launcher can enqueue several kernels. Captured nodes only
        # execute on graph launch, and concurrent workers have their own counters.
        launches = {(s.role, s.value) for s in own if s.op in ("kernel", "ram_reset", "launch") and s.value > 0}
        require(len(launches) >= row.get("launches", 0), f"unobserved launch for {name}")
        if row.get("h2d_mib") or row.get("d2h_mib"):
            require(any(s.op in ("copy", "transfer", "launch") for s in own),
                    f"unobserved transfer for {name}")
        row.update(monitor.measure(points, windows), vram_generation=generation, vram_scope=scope,
                   vram_roles=sorted({s.role for s in own}),
                   vram_streams=sorted({s.stream for s in own if s.stream or
                                        s.op in ("sync", "transfer")}))
    require(not waits, f"unreported waits: {list(waits)}")
    return scope


def fits(arena, outside, used):
    return used < LIMIT and arena + outside + 256 * MIB <= LIMIT


def validate_drain(points, tail):
    streams = {s.stream for s in points if s.op == "stream"}
    syncing = {s.stream for s in tail if s.op == "sync" and s.role == "main"}
    drained = {s.stream for s in tail if s.op == "complete" and s.role == "main"}
    require(len(streams) == 2 and syncing == drained == streams and
            all(s.op in {"select", "sync", "complete", "wait", "ready", "destroy", "destroyed",
                         "graph_drop", "graph_dropped", "free", "release"} for s in tail) and
            max(s.seq for s in tail if s.op == "complete") < min(s.seq for s in tail if s.op == "free"),
            "incomplete session drain")
    return sorted(drained)


def cancellation(points, session):
    markers = [s for s in points if s.op in ("ingress", "opening", "retire", "cancel")]
    cancel = markers[-1]
    require(cancel.op == "cancel" and cancel.value in (0, 1) and session.seq < markers[0].seq,
            "invalid cancellation")
    expected = [("ingress", 0), ("opening", 0), ("retire", 0)] if cancel.value else []
    expected.extend([("ingress", cancel.value), ("cancel", cancel.value)])
    require([(s.op, s.value) for s in markers] == expected and
            all(s.role == "main" for s in markers), "stale cancellation")
    ingress = markers[-2]
    require(ingress.path and ingress.path[0][0] == "audit.prove" and
            (not cancel.path or cancel.path[0] == ingress.path[0]) and
            ingress.handle == points[-1].handle and ingress.live == cancel.live == session.live,
            "foreign cancelled proof")
    tail = points[cancel.seq:]
    streams = validate_drain(points, tail)
    return dict(stage="vram.cancel", vram_session=session.seq, vram_generation=cancel.value,
                cancel_ns=cancel.ns, drained_streams=streams, release_ns=points[-1].ns,
                vram_coverage_complete=False, **peaks(points))


def enrich(directory, identity, readings, returncode=0, require_diagnostic=False):
    sha, run, device, case = identity.split("\t")
    workload, config, log = case.split("/")
    continuation = workload == "continuations"
    pts = samples((directory / "vram.tsv").read_text().splitlines(), identity)
    output = directory / "stage-timings.jsonl"
    arena = max(s.live for s in pts)
    session, = [s for s in pts if s.op == "session"]
    require(session.live == arena and arena > 0, "invalid accepted arena")
    if any(s.op == "cancel" for s in pts):
        diagnostic = cancellation(pts, session)
        diagnostic.update(vram_sha=sha, vram_run=run, vram_device=device, case=case, returncode=returncode)
        with (directory / "vram-cancellation.json").open("x") as sink:
            print(json.dumps(diagnostic), file=sink)
        raise ValueError("cancelled proof drained and released, withholding qualification")
    require(returncode == 0, "failed proof, withholding qualification")
    monitor = Monitor(pts, readings, device)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    # The continuation writer reports the preferred plan even on an OOM retry.
    plans = {arena}
    if continuation and pts[0].value > arena and pts[1].op == "baseline":
        plans.add(pts[0].value)
    groups = [[], []]
    native_rows = []
    summaries = []
    reserved = {"baseline_used_bytes", "peak_live_arena_bytes", "sha", "run", "device", "case",
                "session", "role", "roles", "stream", "streams", "generation", "scope", "pass"}
    native_receipts = {"exclusive_receipt", "exclusive_summary"}
    for row in rows:
        if row.get("kind") in native_receipts:
            require(row.get("sha") == sha and row.get("run") == run and
                    row.get("workload") == case and row.get("diagnostic") is True,
                    "foreign native receipt")
            native_rows.append(row)
            if row["kind"] == "exclusive_summary":
                summaries.append(row)
            continue
        require(not reserved.intersection(row) and
                not any(k.startswith(("vram_", "smi_", "out_of_arena_")) for k in row) and
                ("execution" not in row or row["stage"] == "prove_total") and
                (continuation or "chunk_index" not in row), "conflicting timing identity")
        require(row["config"] == config and row["log_t"] == int(log[1:]) and
                row.get("measured_vram_mib") is None, "foreign or previously enriched row")
        if row["stage"] in ("workload_geometry", "continuation.block.join"):
            require(row["workload"] == workload, "foreign geometry")
            continue
        g = row["chunk_index"] if continuation else int(row["warm"])
        require(g in (0, 1) and row["warm"] is (not continuation and g == 1) and
                row["workload"] == (f"{workload}/chunk-{g}" if continuation else workload)
                and row["planned_vram_mib"] * MIB in plans and (g or not groups[1]),
                "case, order or arena mismatch")
        groups[g].append(row)
    require(all(groups) and len({r["planned_vram_mib"] for group in groups for r in group}) == 1,
            "missing proof pass or inconsistent plan")
    ingresses = [i for i, s in enumerate(pts) if s.op == "ingress"]
    timed = [i for i, s in enumerate(pts) if s.path and s.path[0][0] == "audit.prove"]
    workers = [i for i, s in enumerate(pts) if s.role == "worker"]
    start, end = min(timed), max(timed + workers) + 1
    has_diagnostic = require_diagnostic or bool(native_rows)
    diagnostic_pass = has_diagnostic and not continuation
    require(len(ingresses) == (3 if diagnostic_pass else 2), "unexpected ingress count")
    first, second = ingresses[:2]
    require(not workers or continuation and min(workers) > first, "worker outside continuation")
    require(session.seq <= start <= first < second < end, "invalid session order")
    validate_drain(pts, pts[end:])
    if continuation:
        # Genesis is timed independently and merged into chunk zero by the runner.
        roots = [pts[i].path[0] for i in (first, second)]
        require(roots[0] != roots[1], "reused continuation proof root")
        second = next(i for i in timed if pts[i].path[0] == roots[1])
        pass_end = end
        if has_diagnostic:
            actual = [(s.get("cut"), s.get("role"), s.get("generation"), s.get("pass"))
                      for s in summaries]
            require(actual == [(0, "first", 0, 0), (1, "last", 1, 1)] and
                    all((s.get("chunk_wall_ns") or 0) > 0 for s in summaries),
                    "incomplete or duplicate continuation diagnostic summary")
    elif diagnostic_pass:
        third = ingresses[2]
        require(second < third < end, "invalid diagnostic session order")
        pass_end = third
    else:
        pass_end = end
    scopes = [proof(groups[g], part, g, continuation, monitor)
              for g, part in enumerate((pts[start:second], pts[second:pass_end]))]
    require(scopes[0] != scopes[1], "reused proof scope")
    if diagnostic_pass:
        diag_part = pts[pass_end:end]
        markers = [s for s in diag_part if s.op in ("ingress", "opening", "retire")]
        require([s.op for s in markers] == ["ingress", "opening", "retire"] and
                all(s.value == 2 for s in markers) and markers[1].scope and
                all(not s.scope or s.scope == markers[1].scope for s in diag_part) and
                markers[1].scope not in scopes, "invalid diagnostic pass")
        actual = [(s.get("cut"), s.get("role"), s.get("generation"), s.get("pass"))
                  for s in summaries]
        require(actual == [(0, "single", 2, 2)], "missing or duplicate diagnostic summary")
    for name, part in (("setup", pts[:start]), ("teardown", pts[end:]), ("session", pts)):
        rows.append(dict(workload=workload, config=config, log_t=int(log[1:]), warm=False,
                         stage=f"vram.{name}", kind="memory", top_level=False, cpu_ms=None,
                         gpu_ms=None, planned_vram_mib=arena / MIB,
                         **monitor.measure(part, [(0, len(part) - 1)])))
    whole = rows[-1]
    passes_covered = all(group[-1]["smi_samples"] for group in groups)
    whole["vram_coverage_complete"] &= passes_covered
    for row in rows:
        if row.get("kind") not in native_receipts and row.get("measured_vram_mib") is not None:
            row.update(vram_sha=sha, vram_run=run, vram_device=device, vram_session=session.seq,
                       baseline_used_bytes=pts[0].used, peak_live_arena_bytes=arena)
    temp = output.with_suffix(".tmp")
    with temp.open("x") as sink:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=sink)
    temp.replace(output)
    require(monitor.covered, "missing SMI coverage")
    require(not whole["smi_residual_bytes"], "SMI exceeded paired samples, withholding qualification")
    require(passes_covered, "missing proof SMI coverage")
    require(fits(arena, whole["out_of_arena_bytes"], whole["measured_vram_mib"] * MIB),
            "VRAM ceiling exceeded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("case")
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    require(re.fullmatch(r"[\w-]+/[\w-]+/T\d+", args.case), "use a full case label")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    run = f"{uuid.uuid4()}\t{args.device}\t{args.case}"
    out = args.directory
    out.mkdir(mode=0o700)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, CUDA_MODULE_LOADING="EAGER",
               BINARY_JOLT_VRAM_FILE=str(out / "vram.tsv"), BINARY_JOLT_VRAM_RUN=run)
    smi = ["nvidia-smi", "-i", args.device, "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"]
    readings = []
    with (out / "smi.csv").open("x") as log:
        def record(line):
            ns = time.monotonic_ns()
            print(ns, line.strip(), sep=",", file=log, flush=True)
            gpu, used = line.strip().split(", ")
            readings.append((ns, gpu, int(used)))

        with subprocess.Popen(smi + ["--loop-ms=50"], stdout=subprocess.PIPE, text=True) as monitor:
            reader = None
            try:
                record(monitor.stdout.readline())
                require(readings[0][1] == args.device, "wrong SMI device")

                def collect():
                    for line in monitor.stdout:
                        record(line)

                reader = Thread(target=collect)
                reader.start()
                result = subprocess.run([args.binary.resolve(), "--out", out, "--filter", args.case,
                                         "--max-log-t", args.case.rsplit("T", 1)[1],
                                         "--diagnostic"], env=env, check=False)
                active = reader.is_alive()
            finally:
                monitor.terminate()
                if reader is not None:
                    reader.join()
        if active and result.returncode == 0:
            record(subprocess.check_output(smi, text=True))
    try:
        enrich(out, f"{sha}\t{run}", readings if active else [], result.returncode,
               require_diagnostic=True)
    finally:
        result.check_returncode()


if __name__ == "__main__":
    main()
