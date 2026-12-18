import copy
import hashlib
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


CENSUS = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, CENSUS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = load("s1w_decode")
sites = load("ledger-sites")


def run(head):
    data = {}
    for policy in gate.POLICIES:
        data[policy] = [
            dict(policy=policy, accepts=True, cold_ns=10, decode_ns=5,
                 descriptor_digest="a" * 64, key_sha256="b" * 64,
                 fixture_sha256="c" * 64, proof_bytes=100)
            for _ in range(31)
        ]
    stages = {"verification setup": {"rows": 1}}
    if head:
        stages["wire read"] = {"rows": 1}
    data["ledger"] = dict(accepts=True, proof_bytes=100, inner_configuration="RV64IM",
                          policy="release", context_sha256="0" * 64,
                          inner_log_T=22, trace={"total": {"rows": 100}},
                          phases={"decode": {"total": {"rows": 10 - int(head)}}},
                          verifier_stages=stages)
    for child in gate.CHILDREN:
        data[child] = dict(kind="node_census", children=child, accepts=True, interval=[0, 2], child_count=2,
                           node_key="d" * 64, chunk_cap=3, advice_bytes=100,
                           profile={"verifier_stages": stages}, cycles=50, expanded_rows=75)
    data["lengths"] = {
        name: dict(bytes=100, nonce_widths=[], **dict.fromkeys(gate.REMOVED, 0),
                   **dict.fromkeys(gate.FRAMING, 0))
        for name in ("benchmark", "release", "ledger", "node-base", "node-recursive")
    }
    return data


class DecodeTest(unittest.TestCase):
    # keep: (b) check-node prints a preflight before its final verdict
    def test_node_preflight_matches_measured_run(self):
        fields = dict(advice_bytes=56, expanded_rows=91, interval=[0, 2], padded_rows=128)
        preflight = dict(kind="recursion_node_preflight", elf_sha256="a" * 64, **fields)
        report = dict(kind="node_census", profile={"elf_sha256": "a" * 64}, accepts=True, **fields)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "node-base.json"
            path.write_text(json.dumps(preflight) + "\n" + json.dumps(report))
            self.assertEqual(gate.read_node(path), report)
            for bad in (report, dict(preflight, expanded_rows=92), dict(preflight, elf_sha256="b" * 64)):
                path.write_text(json.dumps(bad) + "\n" + json.dumps(report))
                with self.assertRaises(ValueError):
                    gate.read_node(path)

    # keep: (c) no measured regression can be hidden by another metric
    def test_independent_unit_regressions(self):
        base, head = run(False), run(True)
        result = gate.compare(base, head)
        self.assertEqual(result["base"], result["head"])
        for metric in result["head"]:
            candidate = copy.deepcopy(head)
            name, key = metric.split(".")
            if name in gate.POLICIES:
                for sample in candidate[name]:
                    sample[key] += 1
            elif name == "ledger":
                if key == "rows":
                    candidate[name]["trace"]["total"]["rows"] += 1
                else:
                    candidate[name]["phases"]["decode"]["total"]["rows"] += 1
            else:
                candidate[name][key] += 1
            with self.subTest(metric=metric), self.assertRaisesRegex(ValueError, metric):
                gate.compare(base, candidate)
        head["ledger"]["verifier_stages"]["wire read"]["rows"] += 1
        with self.assertRaisesRegex(ValueError, "ledger.decode_rows"):
            gate.compare(base, head)

    # keep: (e) both revisions must verify every sample and both kinds of Node
    def test_rejections_and_incomplete_runs(self):
        for index in range(2):
            for name in (*gate.POLICIES, *gate.CHILDREN, "ledger"):
                pair = [run(False), run(True)]
                report = pair[index][name]
                if name in gate.POLICIES:
                    report = report[15]
                report["accepts"] = False
                with self.subTest(index=index, name=name), self.assertRaisesRegex(ValueError, "rejected"):
                    gate.compare(*pair)
            for policy in gate.POLICIES:
                pair = [run(False), run(True)]
                pair[index][policy].pop()
                with self.assertRaisesRegex(ValueError, "31"):
                    gate.compare(*pair)
        for child in gate.CHILDREN:
            for index in range(2):
                pair = [run(False), run(True)]
                pair[index][child]["profile"]["verifier_stages"] = {"wire read": {"rows": 0}}
                with self.subTest(index=index, child=child), self.assertRaisesRegex(ValueError, "Node"):
                    gate.compare(*pair)
        for rows in (None, 0):
            head = run(True)
            stages = head["ledger"]["verifier_stages"]
            if rows is None:
                del stages["wire read"]
            else:
                stages["wire read"]["rows"] = rows
            with self.assertRaisesRegex(ValueError, "wire read"):
                gate.compare(run(False), head)

    # keep: (c) every framing change must reconcile with the measured byte delta
    def test_length_terms(self):
        base, head = run(False)["lengths"], run(True)["lengths"]
        old = base["benchmark"]
        old.update(nonce_widths=[1, 5], length_words=2, markers=1, hint_sets=3,
                   duplicate_exits=1, two_recursions=1, joined_tails=1)
        head["benchmark"].update(padding_bytes=5, bytes=45)
        result = gate.lengths(base, head)
        self.assertEqual(result["benchmark"]["terms"]["nonces"], 10)
        head["benchmark"]["bytes"] += 1
        with self.assertRaisesRegex(ValueError, "unexplained"):
            gate.lengths(base, head)

    # keep: (e) a map must identify the measured ELF and its exact site list
    def test_map_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            elf = root / "node.elf"
            output = root / "node.tsv"
            elf.write_bytes(b"elf")
            body = b"0x100\tdirect\twire read\n"
            header = f"# sha256\t{hashlib.sha256(b'elf').hexdigest()}\t{hashlib.sha256(body).hexdigest()}\n"
            output.write_bytes(header.encode() + body)
            self.assertEqual(gate.checked_map(root, "node", True)[2], {256})
            elf.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "digest"):
                gate.checked_map(root, "node", True)
            elf.write_bytes(b"elf")
            output.write_bytes(header.encode() + body + body)
            with self.assertRaisesRegex(ValueError, "digest"):
                gate.checked_map(root, "node", True)

    # keep: (e) measurements from a different guest or admission policy cannot qualify
    def test_matched_build_reports(self):
        def save(root, data, head):
            root.mkdir()
            for policy in gate.POLICIES:
                lines = ["ready", *map(json.dumps, data[policy])]
                (root / f"{policy}.jsonl").write_text("\n".join(lines))
            for name in ("node", "ledger"):
                elf = name.encode()
                elf_hash = hashlib.sha256(elf).hexdigest()
                stage = "wire read" if head else "verification setup"
                body = f"0x100\tdirect\t{stage}\n".encode()
                map_hash = hashlib.sha256(body).hexdigest()
                (root / f"{name}.elf").write_bytes(elf)
                (root / f"{name}.tsv").write_bytes(f"# sha256\t{elf_hash}\t{map_hash}\n".encode() + body)
                info = dict(elf_sha256=elf_hash, map_sha256=map_hash)
                if name == "node":
                    features = ["node", "node-experimental"]
                    inputs = {"BINARY_JOLT_NODE_CHUNK_CAP": {"value": "3"}}
                    for child in gate.CHILDREN:
                        blobs = (b"input", bytes(data[child]["advice_bytes"]))
                        for ext, blob in zip(("input", "advice"), blobs):
                            (root / f"{child}.{ext}").write_bytes(blob)
                        hashes = [hashlib.sha256(blob).hexdigest() for blob in blobs]
                        data[child]["profile"].update(info, memory_calls=[], input_sha256=hashes)
                        (root / f"node-{child}.json").write_text(json.dumps(data[child]))
                else:
                    features = ["census-bin", "maintained", "ledger"]
                    inputs = {"BINARY_JOLT_CENSUS_TRUSTED_CONTEXT": {"files": ["0" * 64]}}
                    data["ledger"].update(info)
                    (root / "ledger.json").write_text(json.dumps(data["ledger"]))
                guest = "node" if name == "node" else "keccak"
                build = dict(elf_sha256=elf_hash, profile="release", features=features,
                             inputs=inputs, bin=f"{guest}-rv-verifier-guest")
                (root / f"{name}.elf.build.json").write_text(json.dumps(build))
            (root / "lengths.json").write_text(json.dumps(data["lengths"]))

        with tempfile.TemporaryDirectory() as directory, patch.object(gate.subprocess, "run") as disassemble:
            disassemble.return_value.stdout = b"100: ld a0, 0(a1)"
            base, head = Path(directory) / "base", Path(directory) / "head"
            save(base, run(False), False)
            save(head, run(True), True)
            gate.compare(gate.read_run(base, False, "objdump"), gate.read_run(head, True, "objdump"))
            self.assertEqual(disassemble.call_args.kwargs["input"], b"node")
            advice = head / "recursive.advice"
            advice.write_bytes(bytes([1]) + bytes(99))
            with self.assertRaisesRegex(ValueError, "wrong Node input or advice"):
                gate.read_run(head, True, "objdump")
            advice.write_bytes(bytes(100))
            path = head / "node.elf.build.json"
            build = json.loads(path.read_text())
            build["inputs"]["BINARY_JOLT_NODE_CHUNK_CAP"]["value"] = "4"
            path.write_text(json.dumps(build))
            with self.assertRaisesRegex(ValueError, "chunk caps"):
                gate.read_run(head, True, "objdump")

    # keep: (d) changing the guest must not hide a wire delta or a different prime on the same trace
    def test_recursive_sizes(self):
        base, head = run(False), run(True)
        base["directory"], head["directory"] = Path("old"), Path("new")
        head["recursive"]["node_key"] = "e" * 64

        def leaf(node, certificate, length):
            key = bytes.fromhex(node["node_key"])
            return (key, b"layout", bytes(16) + key, b"out" + key, [[0, 1]], certificate, length)

        old = leaf(base["recursive"], b"abc", 10)
        matched = leaf(base["recursive"], b"abc", 18)
        new = leaf(head["recursive"], b"a", 25)
        wire = {"base": 300, "head": 280}

        def compare(middle, total):
            packets = [([old], 300), ([middle], 280), ([new], total)]
            with patch.object(gate, "recursive_packet", side_effect=packets):
                return gate.recursive_sizes(base, head, wire)

        self.assertEqual(compare(matched, 288)["delta"], -12)
        with self.assertRaisesRegex(ValueError, "trace delta"):
            compare(matched, 289)
        with self.assertRaisesRegex(ValueError, "prime changed"):
            compare(leaf(base["recursive"], b"def", 18), 288)

    # keep: (b) the retired auxiliary reduction label broke the Rust map parser
    def test_stage_inventory_and_inlining(self):
        source = CENSUS.parents[1] / "binary-jolt-prover/examples/keccak_native_verifier_census/ledger/stages.rs"
        text = source.read_text().split("const EXPECTED_STAGES:", 1)[1].split("];", 1)[0]
        self.assertEqual(set(re.findall(r'"([^"]+)"', text)), sites.EXPECTED_STAGES)
        frame = lambda name: {"FileName": "/crates/binary-jolt-verifier/src/" + name, "Line": 1}
        stream, grind = frame("proof/stream.rs"), frame("grinding/vector.rs")
        outer = frame("verifier/lanes.rs")
        labels = {"verifier/lanes.rs": [(1, "router.slots")]}
        for frames in ([stream], [frame("core.rs"), stream, outer], [stream, grind]):
            self.assertEqual(sites.stage_for_frames(frames, labels), ("direct", "wire read"))
        for inner in [grind, frame("sponge.rs")]:
            self.assertEqual(sites.stage_for_frames([inner, stream, outer], labels),
                             ("direct", "router.slots"))

    # keep: (c) restrict the instruction checks to the mapped reader
    def test_reader_disassembly(self):
        for body in ("100: lbu a0, 0(a1)\n104: bnez a1, 0x100",
                     "100: srli a0, a1, 8\n104: slli a1, a2, 56\n108: or a0, a0, a1",
                     "100: lbu a0, 0(a1)\n104: slli a0, a0, 8\n108: or a2, a2, a0\n"
                     "10c: lbu a0, 1(a1)\n110: mv a3, a0\n114: slli a3, a3, 16\n118: or a2, a2, a3",
                     "100: jal 0x200 <memcpy>"):
            pcs = {int(line.split(":")[0], 16) for line in body.splitlines()}
            with self.subTest(body=body), self.assertRaises(ValueError):
                gate.inspect_reader(body, pcs, [])
            gate.inspect_reader(body + "\n120: ld a0, 0(a1)", {0x120}, [])
        with self.assertRaisesRegex(ValueError, "memcpy"):
            gate.inspect_reader("100: jalr a0", {0x100},
                                [{"function": "memcpy", "return_pc": "0x104"}])

    # keep: (b) a scheduled instruction from another frame can separate the two shifts
    def test_interleaved_reader_shifts(self):
        body = ("100: ld t1, 0(a2)\n104: slli a1, t1, 8\n108: {}\n"
                "10c: srli a2, t2, 56\n110: or a0, a1, a2")
        reader = {0x100, 0x104, 0x10c, 0x110}
        interleaved = body.format("addi s3, s3, 1")
        with self.assertRaisesRegex(ValueError, "shift merge at 0x110"):
            gate.inspect_reader(interleaved, reader, [])
        gate.inspect_reader(interleaved, reader - {0x104}, [])
        gate.inspect_reader(interleaved, reader - {0x110}, [])
        for barrier in ("ld a1, 8(a3)", "mv a1, a3", "beqz a5, 0x200", "jal 0x140"):
            with self.subTest(barrier=barrier):
                gate.inspect_reader(body.format(barrier), reader, [])


if __name__ == "__main__":
    unittest.main()
