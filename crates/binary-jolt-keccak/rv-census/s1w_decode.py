#!/usr/bin/env python3
"""Compare two matched S1w-decode run directories.

In each directory save benchmark.jsonl and release.jsonl from the two prepared
replays, ledger.json from ledger-recursion, node-{base,recursive}.json from
check-node with profiling, and the corresponding ledger.{elf,tsv} and
node.{elf,tsv}. Keep the .elf.build.json records from build-guest.sh with
their ELFs. Use stage site maps for the TSVs.
lengths.json maps each fixture to its bytes and framing inventory. When the
Node ELFs differ, use the head prover with the base ELF and inputs for the
recursive wire inventory. Keep these leaf frames, reports and recursive
advice under head/matched, alongside the measured per-ELF runs in base and head.
"""

import argparse
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

POLICIES = ("benchmark", "release")
CHILDREN = ("base", "recursive")
REMOVED = {
    "length_words": 8, "markers": 2, "hint_sets": 8, "joined_tails": 4,
    "two_recursions": 8, "duplicate_exits": 16, "genesis_directories": 12,
    "imported_directories": 4,
}
FRAMING = ("header_bytes", "list_bytes", "descriptor_bytes", "padding_bytes", "slack_bytes")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count(value, name, minimum=1):
    require(type(value) is int and value >= minimum, f"invalid {name}: {value!r}")
    return value


def digest(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "missing digest")
    return value


def accepted(report, name):
    require(report.get("accepts") is True and "refusal" not in report, f"{name} rejected")


def native(samples, policy):
    require(len(samples) == 31, f"expected 31 {policy} samples, got {len(samples)}")
    identities = set()
    sizes = set()
    for sample in samples:
        accepted(sample, policy)
        require(sample["policy"] == policy, "replay policy mismatch")
        identities.add(tuple(digest(sample[name]) for name in
                             ("descriptor_digest", "key_sha256", "fixture_sha256")))
        sizes.add(count(sample["proof_bytes"], "proof_bytes"))
    require(len(identities) == len(sizes) == 1, "replay changed fixture")
    times = {f"{policy}.{key}": statistics.median(count(s[key], key) for s in samples)
             for key in ("cold_ns", "decode_ns")}
    return times, identities.pop(), sizes.pop()


def checked_map(directory, name, head):
    elf = (directory / f"{name}.elf").read_bytes()
    header, body = (directory / f"{name}.tsv").read_bytes().split(b"\n", 1)
    elf_hash = hashlib.sha256(elf).hexdigest()
    require(elf and header.decode().split("\t") == [
        "# sha256", elf_hash, hashlib.sha256(body).hexdigest(),
    ], f"{name} map digest mismatch")
    sites = set()
    wire = set()
    for line in body.decode().splitlines():
        if line.startswith("# absent\t"):
            continue
        address, priority, stage = line.split("\t")
        pc = int(address, 16)
        sites.add(pc)
        if stage == "wire read":
            require(priority == "direct", "low-priority wire attribution")
            wire.add(pc)
    require(sites and (not head or wire), f"empty {name} site map or missing wire read")
    return elf_hash, elf, wire, hashlib.sha256(body).hexdigest()


def check_build(directory, name, elf_hash, report):
    record = json.loads((directory / f"{name}.elf.build.json").read_text())
    require(record["elf_sha256"] == elf_hash and record["profile"] == "release",
            f"wrong {name} build record")
    features = set(record["features"])
    inputs = record["inputs"]
    if name == "node":
        require(record["bin"] == "node-rv-verifier-guest"
                and features == {"node", "node-experimental"}, "wrong Node features")
        cap = inputs.get("BINARY_JOLT_NODE_CHUNK_CAP", {"value": str(1 << 20)})
        require(int(cap["value"]) == report["chunk_cap"], "guest and host chunk caps differ")
    else:
        require(record["bin"] == "keccak-rv-verifier-guest"
                and features == {"census-bin", "maintained", "ledger"}, "wrong ledger features")
        require(inputs["BINARY_JOLT_CENSUS_TRUSTED_CONTEXT"]["files"] == [report["context_sha256"]],
                "wrong trusted ledger context")


def inspect_reader(disassembly, wire, calls):
    """Check RV64 loads, backwards branches, shift merges and copy call sites."""
    insns = {}
    for line in disassembly.splitlines():
        match = re.match(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$", line)
        if match:
            address, op, args = match.groups()
            insns[int(address, 16)] = (op, args)
    require(wire and wire <= insns.keys(), "missing reader PCs in Node disassembly")
    for call in calls:
        if call["function"] == "memcpy":
            require(int(call["return_pc"], 16) - 4 not in wire, "reader calls memcpy")
    byte_loads = {pc for pc in wire if insns[pc][0] in {"lbu", "lb"}}
    shifts = {}
    previous = None
    for pc, (op, args) in insns.items():
        if op.startswith("b") or op == "j":
            target = re.search(r"0x([0-9a-f]+)", args)
            if target:
                start = int(target[1], 16)
                require(not any(start <= load <= pc for load in byte_loads),
                        f"reader byte-load loop ending at {pc:#x}")
        reader = pc in wire
        if reader:
            require("memcpy" not in args, f"reader calls memcpy at {pc:#x}")
        if previous != pc - 4:
            shifts.clear()
        previous = pc
        if op.startswith("b") or op in {"j", "jr", "jal", "jalr", "ret", "call", "tail",
                                        "ecall", "ebreak", "unimp"}:
            shifts.clear()
            continue
        # Scheduling can interleave other frames. Track their register writes,
        # but only start or report a shift merge at a reader instruction.
        if not reader and not shifts:
            continue
        regs = [arg.strip() for arg in args.split(",")]
        dest = regs[0]
        if dest == "zero":
            continue
        source = shifts.get(regs[1], frozenset()) if len(regs) > 1 else frozenset()
        if op == "or" and len(regs) == 3:
            right = shifts.get(regs[2], frozenset())
            merged = source | right
            require(not (reader and source and right and "left" in merged
                         and ("right" in merged or "byte" in merged)),
                    f"reader shift merge at {pc:#x}")
            shifts[dest] = merged
        elif (reader or source) and op in {"slli", "sll", "srli", "srl", "slliw", "srliw"}:
            shifts[dest] = source | {"left" if op.startswith("sll") else "right"}
        elif reader and op in {"lbu", "lb"}:
            shifts[dest] = {"byte"}
        elif source and (op == "mv" or (op == "addi" and regs[-1] == "0")):
            shifts[dest] = source
        elif op not in {"sd", "sw", "sh", "sb"}:
            shifts.pop(dest, None)


def read_node(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    require(len(records) in (1, 2), "expected one Node result")
    report = records[-1]
    require(report.get("kind") == "node_census", "missing Node census")
    accepted(report, "Node")
    if len(records) == 2:
        preflight = records[0]
        require(preflight.get("kind") == "recursion_node_preflight"
                and "refusal" not in preflight, "invalid Node preflight")
        require(preflight["elf_sha256"] == report["profile"]["elf_sha256"],
                "Node preflight ELF mismatch")
        for field in ("advice_bytes", "expanded_rows", "interval", "padded_rows"):
            require(preflight[field] == report[field], f"Node preflight {field} mismatch")
    return report


def read_run(directory, head, objdump):
    data = {"directory": directory}
    for policy in POLICIES:
        lines = (directory / f"{policy}.jsonl").read_text().splitlines()
        if lines and lines[0] == "ready":
            lines.pop(0)
        data[policy] = [json.loads(line) for line in lines]
    ledger_hash, _, _, ledger_map = checked_map(directory, "ledger", head)
    data["ledger"] = json.loads((directory / "ledger.json").read_text())
    require(data["ledger"]["elf_sha256"] == ledger_hash, "wrong ledger ELF")
    check_build(directory, "ledger", ledger_hash, data["ledger"])
    require(data["ledger"]["map_sha256"] == ledger_map, "wrong ledger site map")
    node_hash, elf, wire, node_map = checked_map(directory, "node", head)
    calls = []
    for child in CHILDREN:
        node = read_node(directory / f"node-{child}.json")
        require(node["profile"]["elf_sha256"] == node_hash, "wrong Node ELF")
        require(node["profile"]["map_sha256"] == node_map, "wrong Node site map")
        public = (directory / f"{child}.input").read_bytes()
        advice = (directory / f"{child}.advice").read_bytes()
        require(node["profile"]["input_sha256"] == [
            hashlib.sha256(data).hexdigest() for data in (public, advice)
        ] and len(advice) == node["advice_bytes"], "wrong Node input or advice")
        calls.extend(node["profile"]["memory_calls"])
        data[child] = node
    check_build(directory, "node", node_hash, data["base"])
    if head:
        # Use precisely the bytes whose digest matched both check-node runs.
        output = subprocess.run([objdump, "-d", "--no-show-raw-insn", "-"],
                                input=elf, capture_output=True, check=True)
        inspect_reader(output.stdout.decode(), wire, calls)
    data["lengths"] = json.loads((directory / "lengths.json").read_text())
    return data


def metrics(data, head):
    result, identity, sizes = {}, {}, {}
    for policy in POLICIES:
        times, identity[policy], sizes[policy] = native(data[policy], policy)
        result.update(times)
    require(identity["benchmark"] == identity["release"],
            "unmatched benchmark and release descriptors, keys or inputs")
    ledger = data["ledger"]
    accepted(ledger, "ledger")
    require(ledger["policy"] == "release", "ledger must use release admission")
    identity["ledger"] = (ledger["inner_configuration"], ledger["inner_log_T"],
                          digest(ledger["context_sha256"]))
    result["ledger.rows"] = count(ledger["trace"]["total"]["rows"], "ledger rows")
    decode = count(ledger["phases"]["decode"]["total"]["rows"], "decode rows", 0 if head else 1)
    stages = ledger["verifier_stages"]
    require(stages and any(stage["rows"] > 0 for stage in stages.values()), "missing ledger attribution")
    if head:
        require("wire read" in stages, "missing wire read attribution")
        decode += count(stages["wire read"]["rows"], "wire read")
    result["ledger.decode_rows"] = decode
    sizes["ledger"] = count(ledger["proof_bytes"], "proof_bytes")
    for child in CHILDREN:
        node = data[child]
        accepted(node, child)
        require(node["children"] == child, "wrong Node child kind")
        stages = node["profile"]["verifier_stages"]
        require(any(stage["rows"] > 0 for stage in stages.values()), "missing Node attribution")
        if head:
            count(stages.get("wire read", {}).get("rows"), "Node wire read")
        identity[child] = (node["interval"], count(node["child_count"], "children"),
                           count(node["chunk_cap"], "chunk_cap", 2))
        for key in ("cycles", "expanded_rows"):
            result[f"{child}.{key}"] = count(node[key], key)
        sizes[f"node-{child}"] = count(node["advice_bytes"], "advice bytes")
        require(node["advice_bytes"] <= 4194304, "Node advice exceeds aperture")
    require(digest(data["base"]["node_key"]) == digest(data["recursive"]["node_key"]),
            "Node key mismatch")
    require(data["base"]["chunk_cap"] == data["recursive"]["chunk_cap"], "chunk cap mismatch")
    return result, identity, sizes


def lengths(base, head):
    require(base.keys() == head.keys() and base, "missing fixture lengths")
    report = {}
    for name, old in base.items():
        new = head[name]
        before = count(old["bytes"], name)
        after = count(new["bytes"], name)
        widths = old["nonce_widths"]
        require(isinstance(widths, list) and all(type(n) is int and n in (1, 2, 3, 4, 5, 8)
                                                 for n in widths), f"{name}: invalid nonce widths")
        terms = {"nonces": sum(8 - width for width in widths)}
        for key, width in REMOVED.items():
            terms[key] = -width * count(old[key], key, 0)
        for key in FRAMING:
            terms[key] = count(new[key], key, 0) - count(old[key], key, 0)
        require(after - before == sum(terms.values()), f"{name}: unexplained length delta")
        report[name] = {"base": before, "head": after, "delta": after - before, "terms": terms}
    return report


class Packet:
    def __init__(self, data):
        self.data = data
        self.offset = 0

    def take(self, size):
        start = self.offset
        self.offset += size
        require(self.offset <= len(self.data), "short recursive advice")
        return self.data[start:self.offset]

    def word(self):
        return int.from_bytes(self.take(8), "little")

    def blob(self):
        data = self.take(self.word())
        require(not any(self.take(-len(data) % 8)), "nonzero recursive padding")
        return data

    def finish(self):
        require(self.offset == len(self.data), "trailing recursive advice")


def frame(data):
    body = Packet(data)
    require(body.word() == 2, "wrong recursive frame tag")
    fields = (body.blob(), body.take(56), body.blob(), body.blob(), body.blob())
    body.finish()
    return fields


def recursive_packet(directory, source, node, compact):
    advice = Packet((directory / "recursive.advice").read_bytes())
    count = advice.word()
    require(count == node["child_count"], "wrong recursive child count")
    sizes = [] if compact else [advice.word() for _ in range(count)]
    children = []
    for index in range(count):
        start = advice.offset
        require(advice.word() == 2, "wrong recursive advice tag")
        packed = advice.blob()
        if compact:
            require(advice.blob(), "missing detached opening")
        prime = advice.blob()
        require(prime and (compact or advice.offset - start == sizes[index]),
                "wrong recursive span")
        raw = (directory / f"l{index}.frame").read_bytes()
        key, layout, inputs, outputs, proof = frame(raw)
        require(frame(packed)[:4] == (key, layout, inputs, outputs)
                and (compact or packed == raw), "wrong packed child")
        pre, result = map(json.loads, (directory / f"leaf{index}.jsonl").read_text().splitlines())
        require(result["verified"] is True and pre["elf_sha256"] == node["profile"]["elf_sha256"]
                and bytes(result["key_digest"]).hex() == node["node_key"]
                and pre["interval"] == result["interval"]
                and key == (source / "node.key").read_bytes()
                and inputs == (source / f"l{index}.input").read_bytes()
                and outputs == (source / f"l{index}.receipt").read_bytes()
                and pre["advice_bytes"] == (source / f"l{index}.advice").stat().st_size
                and result["frame_bytes"] == len(raw) and result["proof_bytes"] == len(proof)
                and result["proof_sha256"] == hashlib.sha256(proof).hexdigest(),
                "unmatched recursive leaf")
        trace = [pre[k] for k in ("interval", "expanded_rows", "m_records", "log_T", "log_K_ram")]
        children.append((key, layout, inputs, outputs, trace, prime, len(proof)))
    advice.finish()
    return children, len(advice.data)


def recursive_sizes(base, head, transport):
    # Changing the Node ELF changes the trace being proved. Isolate the wire
    # change first, using head proofs of the original executions.
    old, new = base["directory"], head["directory"]
    original, before = recursive_packet(old, old, base["recursive"], True)
    matched, middle = recursive_packet(new / "matched", old, base["recursive"], False)
    measured, after = recursive_packet(new, new, head["recursive"], False)
    require(before == transport["base"] and middle == transport["head"],
            "wrong matched recursive lengths")
    terms = {"proofs": 0, "prime_certificates": 0, "framing": 0, "padding": 0}
    for a, b, c in zip(original, matched, measured, strict=True):
        require(a[:-1] == b[:-1], "same-trace recursive statement or prime changed")
        require(b[4][0] == c[4][0], "different recursive interval")
        for item in (2, 3):
            def normalized(child, node):
                key = bytes.fromhex(node["node_key"])
                data = child[item]
                require(data.count(key) == 1, "missing Node key")
                if item == 2:  # The second word commits to this revision's advice size.
                    data = data[:8] + data[16:]
                return data.replace(key, b"")
            require(normalized(b, base["recursive"]) == normalized(c, head["recursive"]),
                    "different logical recursive input or output")
        for child, sign in ((b, -1), (c, 1)):
            lengths = [len(child[i]) for i in (0, 2, 3, 5)] + [child[6]]
            terms["framing"] += sign * sum(lengths[:3])
            terms["prime_certificates"] += sign * lengths[3]
            terms["proofs"] += sign * lengths[4]
            terms["padding"] += sign * sum(-n % 8 for n in lengths)
    require(middle + sum(terms.values()) == after, "unexplained recursive trace delta")
    return {"base": before, "head": after, "delta": after - before,
            "same_trace": transport, "changed_trace": terms}


def compare(base, head):
    old, old_inputs, old_sizes = metrics(base, False)
    new, new_inputs, new_sizes = metrics(head, True)
    require(old_inputs == new_inputs, "unmatched runs")
    sizes = lengths(base["lengths"], head["lengths"])
    if base["recursive"]["node_key"] != head["recursive"]["node_key"]:
        sizes["node-recursive"] = recursive_sizes(base, head, sizes["node-recursive"])
    for name, size in old_sizes.items():
        require(sizes[name]["base"] == size and sizes[name]["head"] == new_sizes[name],
                f"{name}: length differs from measured run")
    regressions = [f"{key}: {old[key]} -> {new[key]}" for key in old if new[key] > old[key]]
    require(not regressions, "regression: " + ", ".join(regressions))
    return {"base": old, "head": new, "lengths": sizes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--objdump", default="llvm-objdump")
    args = parser.parse_args()
    try:
        result = compare(read_run(args.base, False, args.objdump),
                         read_run(args.head, True, args.objdump))
    except (ValueError, TypeError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"S1w-decode failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
