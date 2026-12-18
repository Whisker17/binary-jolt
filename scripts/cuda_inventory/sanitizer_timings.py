#!/usr/bin/env python3
"""Summarize nextest JUnit timings for the native CUDA sanitizer tools."""

import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

BUDGET_S = {"racecheck": 120.0, "serialized": 300.0}
ALL_TOOLS = {"memcheck", "racecheck", "initcheck", "synccheck"}
SLOWEST = 10


def duration(report, node):
    raw = node.get("time")
    label = node.get("name", node.tag)
    if raw is None:
        raise ValueError(f"{report}: {label} is missing a duration")
    try:
        seconds = float(raw)
    except ValueError as error:
        raise ValueError(f"{report}: {label} has an invalid duration {raw!r}") from error
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{report}: {label} has an invalid duration {raw!r}")
    return seconds


def tool_timings(report):
    root = ET.parse(report).getroot()
    wall = duration(report, root)
    cases = sorted(((duration(report, case), case.attrib["classname"], case.attrib["name"])
                    for case in root.iter("testcase")), reverse=True)
    return {
        "wall_s": wall,
        "cases": len(cases),
        "case_sum_s": round(math.fsum(seconds for seconds, _, _ in cases), 3),
        "slowest": [[binary, name, seconds] for seconds, binary, name in cases[:SLOWEST]],
    }


def summarize(results, scopes, max_parallel_tools):
    timings = {tool: dict(tool_timings(results / f"{tool}-cuda.xml"), scope=scope)
               for tool, scope in scopes.items()}
    wall_sum = math.fsum(timing["wall_s"] for timing in timings.values())
    tool_scopes = set(scopes.values())
    scope = next(iter(tool_scopes)) if len(tool_scopes) == 1 else "mixed"
    scheduling = "parallel" if min(max_parallel_tools, len(scopes)) > 1 else "serialized"
    evaluate_budget = scope == "full" and scheduling == "serialized" and scopes.keys() == ALL_TOOLS
    over = []
    if evaluate_budget:
        actual = {"racecheck": timings["racecheck"]["wall_s"], "serialized": wall_sum}
        over = [f"{name} {actual[name]} s > {budget:.0f} s"
                for name, budget in BUDGET_S.items() if actual[name] > budget]
    return {
        "scope": scope,
        "scheduling": scheduling,
        "max_parallel_tools": max_parallel_tools,
        "tools": timings,
        "tool_wall_sum_s": wall_sum,
        "budget_evaluated": evaluate_budget,
        "budget_s": BUDGET_S,
        "over_budget": over,
    }


def effective_scopes(results, tools):
    # Use the same per-tool fallback as native selection and discovery.
    path = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("inventory", path / "binary-jolt-cuda-inventory.py")
    inventory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inventory)
    os.environ["NATIVE_SANITIZER_SCOPE_FILE"] = str(results / "sanitizer-scope.json")
    return {tool: "changed" if inventory.scoped_sanitizer_filter(f"bounded-cuda-{tool}") else "full"
            for tool in inventory.sanitizer_tools(" ".join(tools))}


def main(arguments):
    if len(arguments) < 2:
        print("usage: sanitizer_timings.py <results-dir> <tool>...", file=sys.stderr)
        return 2
    results = Path(arguments[0])
    try:
        tools = arguments[1:]
        scopes = effective_scopes(results, tools)
        limit = int(os.environ.get("NATIVE_SANITIZER_MAX_PARALLEL_TOOLS", "1"))
        summary = summarize(results, scopes, limit)
    except (OSError, ET.ParseError, KeyError, ValueError, OverflowError) as error:
        print(f"ERROR: sanitizer timings unavailable: {error}", file=sys.stderr)
        return 1
    (results / "sanitizer-timings.json").write_text(json.dumps(summary, indent=2) + "\n")
    for tool, timing in summary["tools"].items():
        print(f"Sanitizer {tool}: {timing['wall_s']:.1f} s wall, {timing['cases']} cases")
        for binary, name, seconds in timing["slowest"][:3]:
            print(f"  {seconds:8.1f} s  {binary} {name}")
    print(f"Sum of tool wall times: {summary['tool_wall_sum_s']:.1f} s"
          f" ({summary['scope']} scope, {summary['scheduling']} scheduling)")
    for line in summary["over_budget"]:
        print(f"WARNING: sanitizer fast-gate budget exceeded: {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
