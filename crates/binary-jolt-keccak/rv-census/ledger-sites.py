#!/usr/bin/env python3
"""Resolve stage sites in a verifier guest ELF built with line tables."""

import argparse
import bisect
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path


BASE_BOUNDARIES = {
    # Exclude calls into the extracted phases so their inline frames set the stage.
    "verifier.rs": (
        ("fn verify_admitted_with_execution<", "verification setup"),
        ("let (mut transcript, front) =", None),
        ("let inputs = BatchInputs", "family setup"),
        # Pre-stream builds with the rejection hook sync before unpacking the result.
        (("let (outer, auxiliary) = arithmetic.verify_outer(", "let result = arithmetic.verify_outer("), None),
    ),
    "verifier/commitments.rs": (
        ("pub(super) fn verify<", "verification setup"),
        ("let integer_front = integer", "family setup"),
        ("fn check_advice<", "verification setup"),
        ("pub(super) fn prepare_link_inputs<", "family setup"),
        ("let Some(proof) = proof else {", "spartan.outer"),
        ("let front = front.ok_or(FrontError::Shape)?;", "family setup"),
        ("let members = checks", "spartan.outer"),
        ("let sparse = prologue", "family setup"),
    ),
    "verifier/lanes.rs": (
        ("pub(super) fn verify_outer<", "spartan.outer"),
        ("pub(super) fn verify_slots<", "router.slots"),
        ("pub(super) fn verify_cycles<", "router.cycles"),
    ),
    "verifier/memory.rs": (
        ("let keccak_link = port_link.as_slice();", "router.cycles"),
        ("let VerifiedRead {", "memory.read"),
        ("let memory_image_output =", "memory.image"),
        ("let memory_value_output =", "memory.value"),
        ("let bytecode_rounds =", "memory.bytecode"),
    ),
    "verifier/reduce.rs": (
        ("pub(super) fn verify<", "reduce.cycles"),
    ),
    "verifier/openings.rs": (
        ("let shape = ||", "reduce.cycles"),
        ("let trace = match", "open.columns"),
        ("let request = OpeningRequest", "WHIR opening"),
        ("if let Some((pending, opening)) = auxiliary", "auxiliary opening and finish"),
    ),
}


STREAM_BOUNDARIES = {
    "verifier.rs": (
        ("pub(crate) fn verify_stream<", "verification setup"),
        ("let mut router = commitments::stream::read_body", None),
    ),
    "proof/execution_header/stream.rs": (
        ("let mut checked = native.admit_stream(", "integer proof binding"),
        ("if checked.families().registration_parameter_set()", None),
        ("fn admit_stream<", "integer proof binding"),
        ("fn budget<", None),
    ),
    "verifier/commitments.rs": (
        ("fn bind_trace<", "verification setup"),
    ),
    "verifier/commitments/stream.rs": (
        ("pub fn read_router<", "verification setup"),
        ("let families = checked.families();", "family setup"),
        ("let (outer, auxiliary, product) = verify_outer_with_products(", "spartan.outer"),
        ("let (coverage, arithmetic_claims) =", "family setup"),
        ("let (slots, prefix) = slots::verify_stream(", "router.slots"),
        ("fn register_integer<", "family setup"),
    ),
    "verifier/outer.rs": (
        ("pub fn verify_outer_stream<", "spartan.outer"),
    ),
    "bitz/bridge/slots/stream.rs": (
        ("pub fn verify_stream<", "router.slots"),
    ),
    "verifier/lanes.rs": (
        ("fn split<", "router.cycles"),
        ("pub(crate) fn port_prefix<", "memory.bytecode"),
        ("fn cycle_batch<", "router.cycles"),
    ),
    "verifier/memory/stream.rs": (
        ("pub(in crate::verifier) fn verify<", "memory.read"),
        ("let image = (checked.static_geometry()", "memory.image"),
        ("let value = memory_value::verify::verify_stream(", "memory.value"),
        ("let bytecode_error =", "memory.bytecode"),
    ),
    "verifier/reduce.rs": (
        ("pub(super) fn verify_stream<", "reduce.cycles"),
    ),
    "verifier/openings.rs": (
        ("pub(super) fn verify_stream<", "reduce.cycles"),
        ("let trace = match closure", "open.columns"),
        ("let request = request(", "WHIR opening"),
        ("if let Some(pending) = auxiliary", "auxiliary opening and finish"),
        ("fn request<", "WHIR opening"),
        ("fn finish<", "auxiliary opening and finish"),
    ),
}


EXPECTED_STAGES = {
    stage
    for anchors in STREAM_BOUNDARIES.values()
    for _, stage in anchors
    if stage is not None
} | {"BitZ schedule", "wire read", "hash and grind"}


def verifier_boundaries(source_root):
    sources = source_root / "crates/binary-jolt-verifier/src"
    by_file = {}
    inventory = STREAM_BOUNDARIES if (sources / "proof/stream.rs").exists() else BASE_BOUNDARIES
    for path, anchors in inventory.items():
        lines = (sources / path).read_text().splitlines()
        boundaries = []
        for anchor, stage in anchors:
            matches = [i for i, line in enumerate(lines, 1) if line.strip().startswith(anchor)]
            if len(matches) != 1:
                raise ValueError(f"{path}: expected one verifier line starting with {anchor!r}")
            if boundaries and matches[0] <= boundaries[-1][0]:
                raise ValueError(f"{path}: verifier stage order changed")
            boundaries.append((matches[0], stage))
        boundaries.append((len(lines) + 1, None))
        by_file[path] = boundaries
    return by_file


def stage_for_frames(frames, boundaries):
    verifier = "/binary-jolt-verifier/src/"
    # LLVM emits the innermost frame first. A cursor in a grind still reads
    # the wire, but a sponge call in Channel::grind is transcript work.
    compute = False
    for frame in frames:
        path = frame["FileName"]
        if path.endswith(verifier + "proof/stream.rs"):
            return "direct", "wire read"
        if any(source in path for source in (
            verifier + "sponge.rs", verifier + "hash_suite.rs", verifier + "grinding/",
            verifier + "transcript/", "/binary-jolt-transcript/src/", "/jolt-transcript/src/",
            "/binary-jolt-keccak-f/src/",
        )) or (path.endswith(verifier + "whir/merkle.rs")
               and "::hash_" in frame.get("FunctionName", "")):
            compute = True
            break
    stage_files = {
        "spartan/lane/": "spartan.outer",
        "router/slots/": "router.slots",
        "router/cycles/": "router.cycles",
        "memory/read/": "memory.read",
        "memory/image/": "memory.image",
        "memory/value/": "memory.value",
        "memory/bytecode/": "memory.bytecode",
        "reduce/cycles/": "reduce.cycles",
    }
    if any(frame["FileName"].endswith(verifier + "bitz/plan/schedule.rs") for frame in frames):
        return "direct", "BitZ schedule"
    for frame in reversed(frames):
        _, source_prefix, relative = frame["FileName"].rpartition(verifier)
        if not source_prefix:
            continue
        entries = boundaries.get(relative)
        if entries:
            index = bisect.bisect_right(entries, frame["Line"], key=lambda entry: entry[0]) - 1
            if index >= 0 and entries[index][1] is not None:
                return "direct", entries[index][1]
    for frame in reversed(frames):
        path = frame["FileName"]
        if path.endswith(verifier + "verifier/integer.rs"):
            return "fallback", "integer proof binding"
        if path.endswith(verifier + "stages/reduce/cycles/columns.rs"):
            return "fallback", "open.columns"
        for prefix, stage in stage_files.items():
            if verifier + "stages/" + prefix in path:
                return "fallback", stage
    return ("fallback", "hash and grind") if compute else None


PLANNING_STAGES = {
    "BitZ plan setup", "BitZ frontier construction", "BitZ scoring",
}
FRONTIER_ROUTINES = {"frontier", "frontier_bucket", "suffixes", "prune_bucket", "candidates_with_suffixes"}


def planning_regions(source_root):
    regions = {}
    declarations = dict.fromkeys(FRONTIER_ROUTINES | {"plan", "select"}, 0)
    owner = source_root / "crates/binary-jolt-verifier/src/bitz/plan"
    for relative in ("schedule.rs", "schedule/generate.rs"):
        source = owner / relative
        if not source.exists():
            continue
        lines = source.read_text().splitlines()
        entries = []
        for start, line in enumerate(lines, 1):
            match = re.match(r"^(\s*)(?:pub(?:\([^)]*\))?\s+)?fn (\w+)(?:<|\()", line)
            if match is None:
                continue
            indent, name = match.groups()
            if name not in declarations:
                continue
            declarations[name] += 1
            ends = [end for end in range(start + 1, len(lines) + 1)
                    if lines[end - 1] == indent + "}"]
            if not ends:
                raise ValueError(f"missing closing brace of {relative}::{name}")
            stage = "BitZ frontier construction" if name in FRONTIER_ROUTINES else "BitZ scoring"
            entries.append((start, ends[0], stage))
        regions[relative] = entries
    if declarations["frontier"] != 1 or declarations["plan"] != 1 or declarations["select"] > 1:
        raise ValueError(f"ambiguous planner declarations: {declarations}")
    return regions


def planning_for_frames(frames, regions=None):
    # LLVM puts the innermost inline frame first. Inspect the routine name before
    # its generic arguments, which can name a frontier candidate type inside select.
    for frame in frames:
        path = frame["FileName"]
        if "/binary-jolt-verifier/src/bitz/plan/" not in path:
            continue
        relative = path.split("/bitz/plan/", 1)[1]
        if path.endswith("/schedule.rs") or path.endswith("/schedule/generate.rs"):
            function = frame.get("FunctionName", "")
            name = function.split("<", 1)[0].rsplit("::", 1)[-1]
            if name in {"plan", "select"}:
                return "direct", "BitZ scoring"
            if name in FRONTIER_ROUTINES or "::generate::frontier::" in function:
                return "direct", "BitZ frontier construction"
            for start, end, stage in (regions or {}).get(relative, []):
                if start <= frame["Line"] <= end:
                    return "direct", stage
            continue
        if path.rsplit("/", 1)[-1] in {"mod.rs", "layout.rs", "frontend.rs"}:
            return "direct", "BitZ plan setup"
    if any(frame["FileName"].endswith("/bitz/plan/schedule.rs") for frame in frames):
        return "fallback", "BitZ scoring"
    return None


def make_sites(args):
    elf_bytes = args.elf.read_bytes()
    with tempfile.NamedTemporaryFile() as snapshot:
        snapshot.write(elf_bytes)
        snapshot.flush()
        disassembly = subprocess.run(
            [args.objdump, "--disassemble", "--no-show-raw-insn", snapshot.name],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        pcs = re.findall(r"^\s*([0-9a-fA-F]+):\s", disassembly, re.MULTILINE)
        if not pcs:
            raise ValueError("ELF disassembly contains no instruction addresses")
        symbols = subprocess.run(
            [args.symbolizer, "--output-style=JSON", "--inlines", "--obj", snapshot.name],
            input="".join(f"0x{pc}\n" for pc in pcs),
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    source_root = getattr(args, "source_root", None) or Path(__file__).resolve().parents[3]
    boundaries = verifier_boundaries(source_root)
    regions = planning_regions(source_root)
    sites = []
    found = set()
    for pc, line in zip(pcs, symbols.splitlines(), strict=True):
        frames = json.loads(line)["Symbol"]
        site = stage_for_frames(frames, boundaries)
        if site is not None:
            priority, stage = site
            found.add(stage)
            sites.append(f"0x{pc}\t{priority}\t{stage}\n")
        planning = planning_for_frames(frames, regions)
        if planning is not None:
            priority, stage = planning
            found.add(stage)
            sites.append(f"0x{pc}\t{priority}\t{stage}\n")
    sites.extend(f"# absent\t{stage}\n" for stage in sorted(PLANNING_STAGES - found))
    missing = EXPECTED_STAGES - found
    unexpected = missing - set(args.allow_missing_stage) - {"hash and grind"}
    if not (source_root / "crates/binary-jolt-verifier/src/proof/stream.rs").exists():
        # The same harness runs at the matched pre-stream revision.
        unexpected.discard("wire read")
    if unexpected:
        raise ValueError(f"missing stage anchor(s): {', '.join(sorted(unexpected))}")
    sites.extend(f"# absent\t{stage}\n" for stage in sorted(missing))
    body = "".join(sites).encode()
    elf_digest = hashlib.sha256(elf_bytes).hexdigest()
    body_digest = hashlib.sha256(body).hexdigest()
    args.output.write_bytes(f"# sha256\t{elf_digest}\t{body_digest}\n".encode() + body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--objdump", default="llvm-objdump")
    parser.add_argument("--symbolizer", default="llvm-symbolizer")
    parser.add_argument("--source-root", type=Path,
                        help="checkout matching the ELF's sources (defaults to this checkout)")
    parser.add_argument("--allow-missing-stage", action="append", default=[],
                        choices=sorted(EXPECTED_STAGES), metavar="STAGE")
    make_sites(parser.parse_args())


if __name__ == "__main__":
    main()
