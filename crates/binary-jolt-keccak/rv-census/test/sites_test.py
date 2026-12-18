import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("ledger_sites", Path(__file__).resolve().parents[1] / "ledger-sites.py")
ledger_sites = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ledger_sites)


class MissingAnchorTest(unittest.TestCase):
    def test_missing_anchor_names_stage_and_does_not_write_map(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sites.tsv"
            elf = Path(directory) / "guest.elf"
            elf.write_bytes(b"ELF fixture")
            args = SimpleNamespace(objdump="objdump", symbolizer="symbolizer", elf=elf,
                                   output=output, allow_missing_stage=[])
            results = [SimpleNamespace(stdout="  100: instruction\n"),
                       SimpleNamespace(stdout='{"Symbol": []}\n')]
            with patch.object(ledger_sites.subprocess, "run", side_effect=results):
                with self.assertRaisesRegex(ValueError, "missing stage anchor.*BitZ schedule"):
                    ledger_sites.make_sites(args)
            self.assertFalse(output.exists())

    def test_header_binds_elf_and_site_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            elf = Path(directory) / "guest.elf"
            elf.write_bytes(b"ELF fixture")
            output = Path(directory) / "sites.tsv"
            args = SimpleNamespace(objdump="objdump", symbolizer="symbolizer", elf=elf,
                                   output=output, allow_missing_stage=[])
            pcs = [f"  {i:x}: instruction" for i in range(len(ledger_sites.EXPECTED_STAGES))]
            symbols = ['{"Symbol": []}'] * len(pcs)
            results = [SimpleNamespace(stdout="\n".join(pcs)),
                       SimpleNamespace(stdout="\n".join(symbols))]
            sites = [("direct", stage) for stage in sorted(ledger_sites.EXPECTED_STAGES)]
            with patch.object(ledger_sites.subprocess, "run", side_effect=results), \
                 patch.object(ledger_sites, "stage_for_frames", side_effect=sites):
                ledger_sites.make_sites(args)
            header, body = output.read_bytes().split(b"\n", 1)
            self.assertEqual(header.decode().split("\t"), ["# sha256", hashlib.sha256(elf.read_bytes()).hexdigest(),
                                                            hashlib.sha256(body).hexdigest()])

    def test_elf_replacement_does_not_change_snapshot_or_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            elf = Path(directory) / "guest.elf"
            original = b"original ELF"
            elf.write_bytes(original)
            output = Path(directory) / "sites.tsv"
            args = SimpleNamespace(objdump="objdump", symbolizer="symbolizer", elf=elf,
                                   output=output, allow_missing_stage=list(ledger_sites.EXPECTED_STAGES))
            snapshots = []

            def run(command, **kwargs):
                snapshot = Path(command[-1])
                snapshots.append(snapshot)
                self.assertNotEqual(snapshot, elf)
                self.assertEqual(snapshot.read_bytes(), original)
                if len(snapshots) == 1:
                    replacement = Path(directory) / "replacement.elf"
                    replacement.write_bytes(b"replacement ELF")
                    replacement.replace(elf)
                    return SimpleNamespace(stdout="  100: instruction\n")
                return SimpleNamespace(stdout='{"Symbol": []}\n')

            with patch.object(ledger_sites.subprocess, "run", side_effect=run):
                ledger_sites.make_sites(args)
            self.assertEqual(snapshots[0], snapshots[1])
            self.assertEqual(output.read_text().split("\t")[1], hashlib.sha256(original).hexdigest())
            self.assertEqual(elf.read_bytes(), b"replacement ELF")


class VerifierStageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[4]
        cls.sources = root / "crates/binary-jolt-verifier/src"
        cls.boundaries = ledger_sites.verifier_boundaries(root)

    def frame(self, path, source):
        file = self.sources / path
        line, = (i for i, text in enumerate(file.read_text().splitlines(), 1)
                 if text.strip() == source)
        return {"FileName": str(file), "Line": line}

    # keep: (b) a family setup caller previously masked the inlined outer
    def test_outer_inside_arithmetic_front(self):
        frames = [
            self.frame("verifier/outer.rs", "let rounds = hosted::reduce_stream("),
            self.frame("verifier/commitments/stream.rs",
                       "let (outer, auxiliary, product) = verify_outer_with_products("),
            self.frame("verifier.rs",
                       "let mut router = commitments::stream::read_body::<S, T>(checked, body, common, &geometry)?;"),
        ]
        self.assertEqual(ledger_sites.stage_for_frames(frames, self.boundaries), ("direct", "spartan.outer"))

    # keep: (b) the prefix previously counted toward the preceding outer stage
    def test_slots_prefix_inside_slots(self):
        frames = [
            self.frame("bitz/bridge/slots/stream.rs",
                       "let reduced = channel.reduce_prefix(STAGE, &schedule, claimed, providers)?;"),
            self.frame("verifier/commitments/stream.rs",
                       "let (slots, prefix) = slots::verify_stream(checked, &mut channel, &outer, &gathers, providers)"),
        ]
        self.assertEqual(ledger_sites.stage_for_frames(frames, self.boundaries), ("direct", "router.slots"))

    # keep: (b) bytecode round evidence previously counted toward memory.value
    def test_bytecode_rounds_inside_memory_bytecode(self):
        for source in ("let reduced = prepared.reduce_stream(checked, &challenges, &hosts, channel)?;",
                       "let prepared = memory_bytecode::verify::from_upstream("):
            frame = self.frame("verifier/memory/stream.rs", source)
            with self.subTest(source=source):
                self.assertEqual(ledger_sites.stage_for_frames([frame], self.boundaries),
                                 ("direct", "memory.bytecode"))


class PlanningScopeTest(unittest.TestCase):
    def frame(self, path, function):
        return {"FileName": "/source/crates/binary-jolt-verifier/src/bitz/plan/" + path,
                "FunctionName": function, "Line": 1}

    def test_generic_iterator_type_does_not_select_construction(self):
        frame = self.frame("schedule.rs", "select<binary_jolt_verifier::bitz::plan::schedule::generate::frontier::{closure_env#0}>")
        self.assertEqual(ledger_sites.planning_for_frames([frame]), ("direct", "BitZ scoring"))

    def test_frontier_and_its_sort_closure_select_construction(self):
        for function in ["frontier", "core::slice::sort::insertion_sort<binary_jolt_verifier::bitz::plan::schedule::generate::frontier::{closure#2}>"]:
            with self.subTest(function=function):
                self.assertEqual(ledger_sites.planning_for_frames([self.frame("schedule.rs", function)]),
                                 ("direct", "BitZ frontier construction"))

    def test_inner_frontier_construction_overrides_scoring_context(self):
        frames = [self.frame("schedule/generate.rs", "frontier_bucket"),
                  self.frame("schedule.rs", "select"),
                  self.frame("mod.rs", "plan")]
        self.assertEqual(ledger_sites.planning_for_frames(frames),
                         ("direct", "BitZ frontier construction"))

    def test_shared_helpers_require_planner_context(self):
        for path in ["prime.rs", "geometry.rs", "aux.rs"]:
            frame = self.frame(path, "shared")
            self.assertIsNone(ledger_sites.planning_for_frames([frame]))
            self.assertEqual(ledger_sites.planning_for_frames([frame, self.frame("schedule.rs", "select<frontier::{closure_env#0}>")]),
                             ("direct", "BitZ scoring"))

    def test_anonymous_routines_use_checked_source_regions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            owner = root / "crates/binary-jolt-verifier/src/bitz/plan"
            owner.mkdir(parents=True)
            owner.joinpath("schedule.rs").write_text(
                "fn frontier(\n) {\n    body();\n}\n\n"
                "impl ScheduleRequest {\n    pub(super) fn plan(\n    ) {\n        body();\n    }\n}\n")
            regions = ledger_sites.planning_regions(root)
            for line, expected in [(3, "BitZ frontier construction"), (9, "BitZ scoring")]:
                frame = self.frame("schedule.rs", ".Lpcrel_hi123")
                frame["Line"] = line
                self.assertEqual(ledger_sites.planning_for_frames([frame], regions), ("direct", expected))
            with owner.joinpath("schedule.rs").open("a") as output:
                output.write("fn frontier() {\n}\n")
            with self.assertRaisesRegex(ValueError, "ambiguous planner declarations"):
                ledger_sites.planning_regions(root)


if __name__ == "__main__":
    unittest.main()
