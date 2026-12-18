"""DeviceTrace share-table input/output contract fixtures."""

import copy
import unittest

from scripts.binary_jolt_device_trace_summary import summarize


class DeviceTraceSummaryTests(unittest.TestCase):
    def pipeline(self, **changes):
        record = dict(
            kind="pipeline_terminal", log_t=7, geometry="terminating", route="cpu", pcs="whir-device",
            elf_sha256="ab" * 32, input_sha256="cd" * 32, program_mode="public", threads=4,
            proof=1, timing="normal", source_caller_topology="main_thread_with_global_pool", inner="cpu", router_slots="cpu", opening="cpu", composed_cell=None,
            memory_bytecode=dict(requested="cpu", execution="cpu", decision=None),
            memory_image=dict(requested="cpu", execution="cpu", decision=None),
            ingress=dict(emitter="SourceTracerBackend", requested="production-materialized"),
            pipeline_metrics=dict(version=2, pipeline_outcome="succeeded", pipeline_total_s=10,
                                  trace_counters=dict(source_rows=124, rows_emitted=128),
                                  common_intervals=dict(caller_exclusive_source_s=2, source_trace_wall_s=3,
                                                        t_trace_done=3, t_ready=4,
                                                        trace_to_ready_s=4, trace_adapter_replay_wall_s=3,
                                                        proof_body_s=5, total_s=10)),
        )
        record.update(changes)
        return record

    def source(self, arm="serial", seconds=2.5):
        return dict(kind="source_profile", version=1, guest="production-loop", log_t=7,
                    geometry="terminating", elf_sha256="ab" * 32, input_sha256="cd" * 32,
                    n=124, T=128, arm=arm, wall_s=seconds, workers=1, chunk_rows=1024, caller_topology="local_pool_worker")

    def test_share_table_preserves_cold_instrumentation_and_capability_cells(self):
        records = [self.pipeline(), self.pipeline(proof=0), self.pipeline(timing="stage"),
                   self.pipeline(timing="device"), self.pipeline(inner="device"),
                   self.source(), self.source("execute-observed", 0.5), self.source("trace-log", 0.75),
                   dict(self.source(seconds=100), log_t=25, T=1 << 25)]
        rows = summarize(records)
        self.assertEqual(len(rows), 5)
        warm = next(row for row in rows if row["temperature"] == "warm" and row["timing"] == "normal"
                    and row["inner"] == "cpu")
        self.assertEqual(warm["source_caller_exclusive_share"]["median"], 0.2)
        self.assertEqual(warm["logging_delta_s"], 0.25)
        self.assertEqual(warm["residual_after_source_done_s"]["median"], 1)
        self.assertEqual(warm["residual_replay_validation_ingress_s"]["median"], 2)
        self.assertEqual(warm["source_arms_s"]["serial"]["median"], 2.5)
        self.assertEqual(warm["standalone_serial_share_scenario"], 0.25)

    def test_share_is_median_of_per_run_ratios_and_preserves_spread(self):
        first = self.pipeline()
        second = copy.deepcopy(first)
        second["pipeline_metrics"]["pipeline_total_s"] = 20
        second["pipeline_metrics"]["common_intervals"]["caller_exclusive_source_s"] = 8
        second["pipeline_metrics"]["common_intervals"]["trace_to_ready_s"] = 9
        row, = summarize([first, second, self.source()])
        self.assertAlmostEqual(row["source_caller_exclusive_share"]["median"], 0.3)
        self.assertEqual(row["source_caller_exclusive_share"]["minimum"], 0.2)
        self.assertEqual(row["source_caller_exclusive_share"]["maximum"], 0.4)
        self.assertEqual(row["pipeline_s"]["samples"], 2)

    def test_memory_member_execution_cells_remain_separate(self):
        ordinary = self.pipeline(route="composed", program_mode="committed")
        available = copy.deepcopy(ordinary)
        available["pipeline_metrics"]["pipeline_total_s"] = 20
        for member in ("memory_bytecode", "memory_image"):
            ordinary[member]["decision"] = "Cpu(Selected)"
            available[member] = dict(requested="require", execution="device", decision="Device")
        rows = summarize([ordinary, available, self.source()])
        self.assertEqual(len(rows), 2)
        by_execution = {row["memory_bytecode"]["execution"]: row for row in rows}
        for execution, seconds in (("cpu", 10), ("device", 20)):
            row = by_execution[execution]
            self.assertEqual(row["pipeline_s"]["median"], seconds)
            self.assertEqual(row["pipeline_s"]["samples"], 1)
            self.assertEqual(row["memory_image"]["execution"], execution)
        for member in ("memory_bytecode", "memory_image"):
            self.assertEqual(by_execution["device"][member], available[member])
            mixed = copy.deepcopy(ordinary)
            mixed[member] = copy.deepcopy(available[member])
            with self.subTest(member=member):
                self.assertEqual(len(summarize([ordinary, mixed, self.source()])), 2)

    def test_preferred_memory_members_preserve_actual_fallback_and_decision(self):
        preferred_device = self.pipeline(route="composed", program_mode="committed")
        for member in ("memory_bytecode", "memory_image"):
            preferred_device[member] = dict(requested="prefer", execution="device", decision="Device")
        fallback = copy.deepcopy(preferred_device)
        fallback["memory_bytecode"] = dict(requested="prefer", execution="cpu", decision="Cpu(Budget)")
        other_fallback = copy.deepcopy(fallback)
        other_fallback["memory_bytecode"]["decision"] = "Cpu(Geometry)"
        required_device = copy.deepcopy(preferred_device)
        required_device["memory_bytecode"]["requested"] = "require"
        rows = summarize([preferred_device, fallback, other_fallback, required_device, self.source()])
        self.assertEqual(len(rows), 4)
        selections = [row["memory_bytecode"] for row in rows]
        for record in (preferred_device, fallback, other_fallback, required_device):
            self.assertIn(record["memory_bytecode"], selections)
        for member in ("memory_bytecode", "memory_image"):
            unknown = copy.deepcopy(preferred_device)
            unknown[member]["execution"] = "not_observed"
            with self.subTest(member=member), self.assertRaisesRegex(ValueError, "execution selection"):
                summarize([unknown, self.source()])

    def test_missing_invalid_and_unmatched_source_measurements_fail(self):
        for field in ("caller_exclusive_source_s", "source_trace_wall_s", "t_ready"):
            candidate = self.pipeline()
            del candidate["pipeline_metrics"]["common_intervals"][field]
            with self.subTest(field=field), self.assertRaises(KeyError):
                summarize([candidate, self.source()])
        for invalid in (None, True, -1, float("nan")):
            candidate = self.pipeline()
            candidate["pipeline_metrics"]["common_intervals"]["caller_exclusive_source_s"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                summarize([candidate, self.source()])
        for mismatch in (dict(elf_sha256="00" * 32), dict(input_sha256="00" * 32), dict(n=123), dict(T=256)):
            with self.subTest(mismatch=mismatch), self.assertRaisesRegex(ValueError, "exactly matching"):
                summarize([self.pipeline(), dict(self.source(), **mismatch)])
        old = self.pipeline()
        old["pipeline_metrics"]["version"] = 1
        with self.assertRaisesRegex(ValueError, "version 2"):
            summarize([old, self.source()])
        reversed_times = self.pipeline()
        reversed_times["pipeline_metrics"]["common_intervals"]["t_ready"] = 2
        with self.assertRaisesRegex(ValueError, "precedes"):
            summarize([reversed_times, self.source()])
        with self.assertRaisesRegex(ValueError, "no successful"):
            summarize([self.pipeline(ingress=dict(emitter="fixture_interpreter")), self.source()])

    def test_mixed_source_logging_geometry_or_replay_workers_fail(self):
        for mismatch in (dict(workers=4), dict(chunk_rows=16)):
            with self.subTest(mismatch=mismatch), self.assertRaisesRegex(ValueError, "mixed source"):
                summarize([self.pipeline(), self.source("trace-log"),
                           dict(self.source("trace-log"), **mismatch)])
        with self.assertRaisesRegex(ValueError, "workers do not match"):
            summarize([self.pipeline(), self.source("adapt-replay")])
