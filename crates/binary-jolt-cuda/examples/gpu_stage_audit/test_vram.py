"""CPU oracle for the isolated CUDA audit. Run with python3 -B test_vram.py."""

import json
import tempfile
import unittest
from pathlib import Path

from vram import FIRST_RECORD, LIMIT, MIB, enrich, fits, peaks, samples


class Vram(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.output = self.directory / "stage-timings.jsonl"
        self.monitor = [(0, "GPU-a", 3), (105, "GPU-a", 10), (325, "GPU-a", 10), (10000, "GPU-a", 4)]
        self.fixture()

    def add(self, op, stream=0, handle=0, value=0, used=11, path="", scope="", role="main"):
        if op in ("launch", "submitted"):
            value = self.seq
        if op in ("copy", "submitted"):
            self.add("copy_begin" if op == "copy" else "kernel", stream, handle, value, used,
                     path, scope, role)
        self.seq += 1
        self.lines.append("\t".join(map(str, (self.seq, self.seq * 10, 0, LIMIT, LIMIT - used * MIB,
                                            self.live, op, stream, handle, value, role, scope, path))))

    def fixture(self, chunks=False, adjacent=False, cancel=False, drain=False, diagnostic=False):
        work = "continuations" if chunks else "mixed_rv64im"
        self.identity = f"sha\trun\tGPU-a\t{work}/rv64im/T26"
        self.lines, self.rows = [self.identity], []
        self.live = self.seq = 0
        self.add("baseline", value=12*MIB, used=7)
        self.lines.append(f"failed\t2\t{12*MIB}")
        self.add("baseline", value=8*MIB, used=5)
        self.live = 8*MIB
        self.add("alloc", handle=4, value=self.live)
        self.add("stream", 1)
        self.add("stream", 2)
        self.add("session")
        passes = 3 if diagnostic and not chunks else 2
        for g in range(passes):
            base = dict(workload=work, config="rv64im", log_t=26, warm=bool(g and not chunks),
                        top_level=False, gpu_ms=10, count=1, launches=1, planned_vram_mib=8,
                        measured_vram_mib=None)
            if chunks:
                base.update(workload=f"{work}/chunk-{g}", chunk_index=g)
                if not g:
                    self.add("copy", 2, path="audit.prove:7,advice:8")
                    self.rows.extend(dict(base, stage=n, launches=0, h2d_mib=1)
                                     for n in ("continuation.genesis", "advice"))
            root = f"audit.prove:{g+1},"
            scope = f"ProofScope({g})"
            self.add("ingress", 2, 4, g, path=root+"cuda.ingress:3")
            self.add("copy", 2, path=root+"cuda.ingress:3")
            for op, stream, handle in ([("capture", 1, 0), ("instantiate", 0, 9)] if not g
                                       else [("reuse", 1, 9)]) + [("launch", 1, 9), ("launched", 1, 9)]:
                self.add(op, stream, handle, used=max(11, 13-g), path=root+"device:4")
            self.add("copy", 2, path=root+"device:5")
            if cancel and g:
                self.add("cancel", value=g, path=root[:-1])
                break
            if drain and not g:
                parent = root+"upload:20"
                child = "cuda.trace.expand.upload.drain"
                for start, end, stream in (("wait", "ready", 0), ("depend", "ordered", 2),
                                           ("sync", "complete", 1), ("sync", "complete", 2)):
                    path = parent+f",{child}:21" if start == "sync" else parent
                    self.add(start, stream, path=path)
                    self.add(end, stream, path=path)
                self.rows.extend(dict(base, stage=name, launches=0, waits=2) for name in ("upload", child))
            if adjacent and not g:
                self.add("submitted", 1, path=root+"submit:21")
                self.add("select", path=root+"submit:21")
                self.add("select", used=45, path=root+"status:22")
                self.add("copy", 2, used=45, path=root+"status:22")
                self.rows.extend([dict(base, stage="submit"),
                                  dict(base, stage="status", launches=0, d2h_mib=1)])
            self.add("opening", value=g, scope=scope, path=root+"rv64i.open:6")
            worker = "continuation.certificate.worker:10,continuation.certificate.open:11"
            if chunks and g:
                self.add("select", used=14, role="worker", path=worker)
                self.rows.extend(dict(base, stage=frame.split(":")[0], launches=0, h2d_mib=1)
                                 for frame in worker.split(","))
            self.add("whir_submit", 1, path=root+"rv64i.open:6")
            self.add("submitted", 1, path=root+"rv64i.open:6")
            self.add("whir_complete", 1, path=root+"rv64i.open:6")
            self.add("retire", value=g, scope=scope, path=root+"rv64i.open:6")
            if chunks and g:
                self.add("copy", 2, used=15, role="worker", path=worker)
            if g < 2:
                self.rows.append(dict(base, stage="cuda.ingress", launches=0, h2d_mib=1))
                self.rows.extend([dict(base, stage="device", count=2), dict(base, stage="rv64i.open")])
                self.rows.append(dict(base, stage="cpu", gpu_ms=None))
                self.rows.append(dict(base, stage=FIRST_RECORD, launches=0))
                self.rows.append(dict(base, stage="prove_total", proof_bytes_equal=True,
                                      certificate_bytes_equal=True if chunks and g else None,
                                      execution=dict(proof=g, scope=scope, cut=g if chunks else None)))
            if diagnostic and (chunks or g == 2):
                summary = dict(kind="exclusive_summary", sha="sha", run="run",
                               workload=f"{work}/rv64im/T26", cut=g if chunks else 0,
                               role=("first" if g == 0 else "last") if chunks else "single",
                               generation=g, diagnostic=True,
                               chunk_wall_ns=50_000_000 if chunks else None,
                               baseline_used_bytes=5*MIB, peak_live_arena_bytes=8*MIB,
                               measured_vram_mib=13.0, out_of_arena_bytes=5*MIB, vram_samples=12)
                summary["pass"] = g
                self.rows.append(summary)
        self.add("destroy", handle=9)
        self.add("destroyed", handle=9)
        for stream in (1, 2):
            self.add("sync", stream)
            self.add("complete", stream)
        self.add("free", handle=4)
        self.live = 0
        self.add("release", handle=4, used=4)

    def write(self):
        (self.directory / "vram.tsv").write_text("\n".join(self.lines)+"\n")
        self.output.write_text("".join(json.dumps(row)+"\n" for row in self.rows))

    def measure(self):
        self.write()
        enrich(self.directory, self.identity, self.monitor)
        return [json.loads(line) for line in self.output.read_text().splitlines()]

    # // keep: (c) paired overhead includes the baseline even when peak use occurs later.
    def test_retry_reuse_and_teardown(self):
        rows = self.measure()
        self.assertEqual([r["measured_vram_mib"] for r in rows if r["stage"] == "prove_total"], [13, 12])
        self.assertEqual(rows[1]["vram_streams"], [1, 2])
        self.assertEqual(rows[3], self.rows[3])
        self.assertEqual(rows[4]["vram_graph"], "whir_submit")
        self.assertEqual(rows[4]["vram_samples"], 4)
        self.assertEqual(rows[-1]["out_of_arena_bytes"], 7*MIB)
        self.assertEqual(rows[-1]["out_of_arena_peak_ns"], 10)
        self.assertEqual(rows[-2]["stage"], "vram.teardown")
        self.assertEqual(rows[-1]["peak_live_arena_bytes"], 8*MIB)

    # // keep: (c) concurrent worker use counts during the main interval and through drain.
    def test_worker(self):
        self.fixture(True)
        rows = self.measure()
        self.assertEqual(rows[0]["stage"], "continuation.genesis")
        self.assertEqual(rows[0]["measured_vram_mib"], 11)
        self.assertEqual(next(r for r in rows if r.get("chunk_index") == 1 and
                              r["stage"] == "rv64i.open")["measured_vram_mib"], 14)
        self.assertEqual(rows[-4]["measured_vram_mib"], 15)
        worker = next(r for r in rows if r["stage"] == "continuation.certificate.open")
        self.assertEqual((worker["vram_roles"], worker["vram_streams"]), (["worker"], [2]))
        self.lines = [s.replace("worker\t\tcontinuation", "main\t\taudit.prove:2,continuation")
                      for s in self.lines]
        with self.assertRaises(ValueError):
            self.measure()

    # // keep: (e) malformed and stale observations cannot partly enrich a timing file.
    def test_bad_join(self):
        for mutate in (
            lambda: self.lines.__setitem__(16, self.lines[16].replace("copy\t2", "copy\t0")),
            lambda: self.lines.pop(5), lambda: self.lines.insert(7, self.lines[7]),
            lambda: self.lines.__setitem__(1, self.lines[1].replace(str(LIMIT - 7*MIB), str(LIMIT+1))),
            lambda: self.lines.__setitem__(1, self.lines[1].replace("\t0\t", "\t1\t", 1)),
            lambda: self.lines.__setitem__(12, self.lines[12].replace("instantiate", "select")),
            lambda: self.lines.pop(), lambda: self.lines.__setitem__(0, "foreign"),
            lambda: self.rows.pop(1), lambda: self.rows.insert(1, self.rows[1]),
            lambda: self.rows[0].update(planned_vram_mib=9), lambda: self.rows[1].update(count=1),
            lambda: self.rows[-1]["execution"].update(scope="wrong"),
            lambda: self.rows[-1]["execution"].update(proof=0),
            lambda: self.lines.__setitem__(4, self.lines[4].replace("\talloc", "\tcancel")),
            lambda: self.lines.__setitem__(8, self.lines[8].replace("\tingress\t2", "\tingress\t1")),
        ):
            self.fixture()
            mutate()
            self.write()
            raw = self.output.read_bytes()
            with self.subTest(line=mutate.__code__.co_firstlineno), self.assertRaises(ValueError):
                enrich(self.directory, self.identity, self.monitor)
            self.assertEqual(self.output.read_bytes(), raw)

    # // keep: (c) a captured round uses the enclosing graph interval without querying in capture.
    def test_captured(self):
        self.lines = [s.replace("device:", "cuda.router_cycles.run:") for s in self.lines]
        for row in self.rows:
            if row["stage"] == "device":
                row["stage"] = "cuda.router_cycles.run"
        self.rows.insert(1, dict(self.rows[1], stage="cuda.router_cycles.round",
                                 launches=0, graph_nodes=42))
        self.lines = [s.replace(str(LIMIT-11*MIB), str(LIMIT-45*MIB)) if s.endswith("run:5") else s
                      for s in self.lines]
        self.monitor[1:2] = [(125, "GPU-a", 10), (145, "GPU-a", 44)]
        row = self.measure()[1]
        self.assertEqual(row["vram_graph"], "cuda.router_cycles.run")
        self.assertEqual((row["measured_vram_mib"], row["vram_streams"], row["smi_peak_mib"]),
                         (13, [1], 10))

    # // keep: (c) partial setup can overlap an existing allocation and free independently.
    def test_overlap(self):
        self.lines = [self.identity]
        self.seq = 0
        for ptr in (1, 2):
            self.add("baseline", value=4*MIB)
            self.live += 4*MIB
            self.add("alloc", handle=ptr, value=4*MIB, used=13)
        for ptr in (1, 2):
            self.add("free", handle=ptr)
            self.live -= 4*MIB
            self.add("release", handle=ptr)
        points = samples(self.lines, self.identity)
        self.assertEqual(max(s.live for s in points), 8*MIB)
        self.assertEqual(peaks(points)["out_of_arena_bytes"], 11*MIB)

    # // keep: (e) an uncovered external peak or missing monitor cannot qualify a run.
    def test_smi(self):
        for self.monitor in ([], self.monitor[:2]+self.monitor[-1:], [(0, "GPU-a", 1), (105, "GPU-a", 14), (10000, "GPU-a", 1)]):
            with self.assertRaises(ValueError):
                self.measure()
            self.assertFalse(json.loads(self.output.read_text().splitlines()[-1])["vram_coverage_complete"])

    # // keep: (b) wait-only stages need paired waits counted exclusively at the leaf.
    def test_exclusive_waits(self):
        self.fixture(drain=True)
        parent, child = self.measure()[:2]
        self.assertEqual((parent["vram_samples"], child["vram_samples"]), (8, 4))
        self.assertEqual(child["vram_streams"], [1, 2])
        for index, count in ((0, 4), (1, 1), (1, 0)):
            self.fixture(drain=True)
            self.rows[index]["waits"] = count
            with self.assertRaises(ValueError):
                self.measure()
        self.fixture()
        self.rows.insert(0, dict(self.rows[1], stage=child["stage"], count=1, waits=2, launches=0))
        with self.assertRaisesRegex(ValueError, "missing spans"):
            self.measure()
        self.assertEqual(json.loads(self.output.read_text().splitlines()[0]), self.rows[0])

    # // keep: (b) valid stream and proof IDs alone do not bind a copy or opening to its stage.
    def test_ingress_and_opening(self):
        for key, before, after in (("cuda.ingress", "\t2\t0\t0\tmain", "\t1\t0\t0\tmain"),
                                   ("\topening\t", ",rv64i.open:6", ""),
                                   ("\tretire\t", ",rv64i.open:6", ""),
                                   ("\tretire\t", "rv64i.open:6", "rv64i.open:7")):
            self.fixture()
            self.lines = [line.replace(before, after) if key in line else line for line in self.lines]
            with self.subTest(key=key, after=after), self.assertRaises(ValueError):
                self.measure()

    # // keep: (b) a selection neither borrows the next stage peak nor identifies a stream.
    def test_submit_to_status(self):
        self.fixture(adjacent=True)
        submit, status = self.measure()[:2]
        self.assertEqual((submit["measured_vram_mib"], status["measured_vram_mib"]), (11, 45))
        self.assertEqual((submit["vram_streams"], status["vram_streams"]), ([1], [2]))
        for change in (lambda line: line.replace("kernel\t1", "select\t0").replace("submitted\t1", "select\t0"),
                       lambda line: line.replace("kernel", "fill").replace("submitted", "filled"),
                       lambda line: line.replace("submitted\t1", "submitted\t2"),
                       lambda line: line.replace("submit:21", "status:22") if "submitted" in line else line):
            self.fixture(adjacent=True)
            self.lines = [change(line) if "submit:21" in line else line for line in self.lines]
            with self.assertRaises(ValueError):
                self.measure()

    # // keep: (b) a higher cold or earlier stage peak cannot cover an external transient.
    def test_local_smi(self):
        points = samples(self.lines, self.identity)
        warm = next(s.ns for s in points if s.op == "launch" and s.used == 12*MIB)
        copy = next(s.ns for s in points if s.op == "copy_begin" and s.path[-1][0] == "device")
        for ns, mib, g in ((warm+5, 13, 1), (copy+5, 12, 0)):
            self.monitor = [(0, "GPU-a", 3), (105, "GPU-a", 10), (ns, "GPU-a", mib), (10000, "GPU-a", 4)]
            with self.assertRaisesRegex(ValueError, "SMI exceeded"):
                self.measure()
            rows = [json.loads(line) for line in self.output.read_text().splitlines()]
            for row in (rows[6*g+1], rows[6*g+5], rows[-1]):
                self.assertEqual(row["smi_residual_bytes"], MIB)
                self.assertFalse(row["vram_coverage_complete"])
            self.assertIsNone(rows[2]["smi_peak_mib"])
            self.assertFalse(rows[2]["vram_coverage_complete"])
            if g:
                self.assertEqual(rows[5]["smi_peak_mib"], 10)
                self.assertTrue(rows[5]["vram_coverage_complete"])

    # // keep: (e) a cancelled subprocess must drain both streams and release before reporting.
    def test_cancel(self):
        self.fixture(cancel=True)
        raw = self.lines
        diagnostic = self.directory / "vram-cancellation.json"
        for before, after in (("cancel\t0\t0\t1", "cancel\t0\t0\t0"),
                              ("sync\t2", "sync\t1"), ("release", "select")):
            self.lines = [line.replace(before, after) for line in raw]
            self.write()
            with self.assertRaises(ValueError):
                enrich(self.directory, self.identity, [], 1)
            self.assertFalse(diagnostic.exists())
        self.lines = [line.replace("sync\t2", "sync\t1").replace("complete\t2", "complete\t1")
                      for line in raw]
        with self.assertRaisesRegex(ValueError, "incomplete session drain"):
            self.measure()
        self.assertFalse(diagnostic.exists())
        self.lines = raw
        self.write()
        self.output.unlink()
        with self.assertRaisesRegex(ValueError, "cancelled proof drained"):
            enrich(self.directory, self.identity, [], 1)
        record = json.loads(diagnostic.read_text())
        self.assertEqual((record["vram_generation"], record["drained_streams"]), (1, [1, 2]))
        self.assertFalse(record["vram_coverage_complete"])
        self.assertFalse(self.output.exists())

    # // keep: (e) only positive certificate parity and unambiguous identities may join.
    def test_certificate_and_identity(self):
        for key in ("certificate_bytes_equal", "vram_scope", "vram_run", "vram_device",
                    "vram_session", "vram_generation", "vram_streams", "vram_roles", "sha"):
            self.fixture(True)
            if key == "certificate_bytes_equal":
                del self.rows[-1][key]
            else:
                self.rows[0][key] = "foreign"
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.measure()
            self.assertEqual(json.loads(self.output.read_text().splitlines()[0]), self.rows[0])

    # // keep: (a) the packed allowance is inclusive and the device ceiling is strict.
    def test_ceiling(self):
        for arena in (30208*MIB, 30208*MIB + 256, 30720*MIB):
            self.assertTrue(fits(arena, 768*MIB, LIMIT - 1))
        self.assertFalse(fits(30720*MIB+1, 768*MIB, LIMIT - 1))
        self.assertFalse(fits(30720*MIB, 768*MIB, LIMIT))

    # // keep: (d) real 3-pass single-proof and 2-cut continuation diagnostic runs require exact unique summaries and reject missing, duplicate, or foreign entries.
    def test_native_exclusive_receipts(self):
        self.fixture(diagnostic=True)
        self.write()
        enrich(self.directory, self.identity, self.monitor, require_diagnostic=True)
        self.fixture(chunks=True, diagnostic=True)
        self.write()
        enrich(self.directory, self.identity, self.monitor, require_diagnostic=True)

        # Missing continuation summaries must fail when diagnostics are required.
        self.fixture(chunks=True)
        self.write()
        with self.assertRaisesRegex(ValueError, "incomplete or duplicate continuation"):
            enrich(self.directory, self.identity, self.monitor, require_diagnostic=True)

        # Duplicate continuation summary or mismatched generation/pass must fail.
        for label, mutate in (
            ("dup_cont", lambda rows: rows.append(dict(rows[-1]))),
            ("bad_gen", lambda rows: rows[-1].update(generation=0)),
            ("bad_pass", lambda rows: rows[-1].update({"pass": 0})),
            ("missing_cut1", lambda rows: rows.pop()),
        ):
            self.fixture(chunks=True, diagnostic=True)
            mutate(self.rows)
            self.write()
            with self.subTest(case=label), self.assertRaisesRegex(
                ValueError, "incomplete or duplicate continuation"
            ):
                enrich(self.directory, self.identity, self.monitor, require_diagnostic=True)

        # Duplicate single-proof summary must fail.
        self.fixture(diagnostic=True)
        self.rows.append(dict(self.rows[-1]))
        self.write()
        with self.assertRaisesRegex(ValueError, "missing or duplicate diagnostic summary"):
            enrich(self.directory, self.identity, self.monitor, require_diagnostic=True)

        for field, bad in (("sha", "other"), ("run", "other"), ("workload", "other/rv64im/T26")):
            self.fixture(diagnostic=True)
            self.rows[-1][field] = bad
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "foreign native receipt"):
                self.measure()
        # A single-proof diagnostic summary without the 3rd ingress pass must fail.
        self.fixture()
        self.rows.append(dict(kind="exclusive_summary", sha="sha", run="run",
                              workload="mixed_rv64im/rv64im/T26", role="single",
                              generation=2, diagnostic=True, **{"pass": 2}))
        with self.assertRaisesRegex(ValueError, "unexpected ingress count"):
            self.measure()


if __name__ == "__main__":
    unittest.main()
