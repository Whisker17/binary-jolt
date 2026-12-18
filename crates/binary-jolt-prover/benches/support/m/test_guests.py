"""Tests for the complete-proof comparison harness: arguments, revisions, lock, parsing, schema."""

import copy
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile
import unittest
from unittest import mock

import guests as harness
import report
import pairs
import trace_check as trace_validator

SHA_A = "a" * 40
SHA_B = "b" * 40
HEAD = "sample real_programs/m-modmul256 configuration=rv64im threads=4 iterations=48"
SAMPLE_OUTPUT = (
    HEAD + " pad_words=0 sample={i} cycles=550000 log_T=20 log_K_bytecode=9 unaligned_accesses=0 "
    "padded=false scheme=WhirBits proof_bytes=Some(123456) proof_sha3={sha} "
    "peak_requested_bytes={req} trace_peak_bytes=1\n"
    + HEAD + " sample={i} phase=prove_total ms={p}\n"
    + HEAD + " sample={i} phase=verify ms={v}\n"
)
TIME_FOOTER = (
    "       12.50 real        40.00 user         3.00 sys\n"
    "          2147483648  maximum resident set size\n"
)
EXPECT = {"context": "real_programs/m-modmul256", "configuration": "rv64im", "threads": 4, "iterations": 48}
SHA3 = "c" * 64


def bench_text(samples=3, sha=SHA3, footer=TIME_FOOTER, requested=(100, 300, 200), ids=None):
    ids = list(range(samples)) if ids is None else ids
    body = "".join(SAMPLE_OUTPUT.format(i=i, sha=sha, p=100.0 + n * 10, v=5.0 + n, req=requested[n % 3])
                   for n, i in enumerate(ids))
    return body + footer


class ArgumentTests(unittest.TestCase):
    base = ["build", "--out", "/tmp/o", "--threads", "4"]

    def test_arms_keep_order_and_names(self):
        args = harness.parse_args(self.base + ["--arm", f"base={SHA_A}", "--arm", f"ud={SHA_B}"])
        self.assertEqual(args.arm, [("base", SHA_A), ("ud", SHA_B)])
        self.assertEqual((args.samples, args.sizes), (3, (18, 20, 22, 24)))

    def test_short_or_branch_revisions_are_rejected(self):
        for bad in ("base=0123abcdef", "base=main", f"base={'A' * 40}", "base", "=" + SHA_A):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                harness.parse_args(self.base + ["--arm", bad])

    def test_duplicates_and_missing_arms_are_rejected(self):
        for arms in ([], [f"x={SHA_A}", f"x={SHA_B}"], [f"x={SHA_A}", f"y={SHA_A}"]):
            with self.subTest(arms=arms), self.assertRaises(SystemExit):
                harness.parse_args(self.base + [a for arm in arms for a in ("--arm", arm)])

    def test_same_revision_can_compare_protocols(self):
        args = harness.parse_args(self.base + ["--arm", f"old={SHA_A}", "--arm", f"new={SHA_A}",
                                               "--bitz-arm", "new"])
        self.assertEqual(harness.protocol(args, "old"), "legacy")
        self.assertEqual(harness.protocol(args, "new"), "bitz")
        args.out, args.repo = Path("/out"), Path("/repo")
        self.assertIn("--bitz", harness.cell_command(args, "new", "input-loop", 8))
        self.assertNotIn("--bitz", harness.cell_command(args, "old", "input-loop", 8))
        self.assertIn("real_programs/input-loop@rv64i", harness.cell_command(args, "new", "input-loop", 8))

    def test_unknown_bitz_arm_is_rejected(self):
        with self.assertRaises(SystemExit):
            harness.parse_args(self.base + ["--arm", f"old={SHA_A}", "--bitz-arm", "unknown"])

    def test_threads_required_and_sizes_and_programs_checked(self):
        with self.assertRaises(SystemExit):
            harness.parse_args(["run", "--out", "/tmp/o", "--arm", f"x={SHA_A}"])
        with self.assertRaises(SystemExit):
            harness.parse_args(self.base + ["--arm", f"x={SHA_A}", "--sizes", "4"])
        with self.assertRaises(SystemExit):
            harness.parse_args(self.base + ["--arm", f"x={SHA_A}", "--programs", "matrix-mul"])
        args = harness.parse_args(self.base + ["--arm", f"x={SHA_A}", "--sizes", "22,18"])
        self.assertEqual(args.sizes, (18, 22))

    def test_help_exits_zero(self):
        with self.assertRaises(SystemExit) as raised:
            harness.parse_args(["--help"])
        self.assertEqual(raised.exception.code, 0)


def block_output(mutate=None, footer=TIME_FOOTER, catalogue=None):
    rows = [{"kind": "chunk_sample", "sample": i, "index": 4, "log_T": 20,
             "configuration": "rv64im_zicclsm_xkeccak", "proof_s": float(i + 1),
             "verify_s": 0.1, "decode_s": 0.02, "protocol": "staged", "threads": 16,
             "native_proof_bytes": 12000, "integer_proof_bytes": 345,
             "proof_bytes": 12345, "proof_sha3": SHA3,
             "peak_rss_bytes": 2**30, "receipt_verified": True, "join_verified": False,
             "m_counts": {"MUL": 2, "MULHU": 1, "MULH": 0, "MULHSU": 0, "DIV": 0,
                          "DIVU": 0, "REM": 0, "REMU": 0, "MULW": 0, "DIVW": 0,
                          "DIVUW": 0, "REMW": 0, "REMUW": 0}, "stages": {"commit": 0.2}}
            for i in range(3)]
    rows.append({"kind": "sample_total", "protocol": "staged", "samples": 3, "output_checked": False,
                 "isolated_chunk_proofs_verified": True, "join_verified": False,
                 "source_cycles": None})
    if mutate:
        mutate(rows)
    header = {"kind": "m_opcode_catalogue", "classes": catalogue if catalogue is not None else [
        "MUL", "MULH", "MULHSU", "MULHU", "DIV", "DIVU", "REM", "REMU", "MULW",
        "DIVW", "DIVUW", "REMW", "REMUW"]}
    return "\n".join(json.dumps(row) for row in [header, *rows]) + "\n" + footer


class StressTests(unittest.TestCase):
    def setUp(self):
        check_output = subprocess.check_output

        def host_output(command, *args, **kwargs):
            if command == ["ps", "-axo", "comm="]:
                return ""
            return check_output(command, *args, **kwargs)

        quiet_host = mock.patch.object(harness.subprocess, "check_output", side_effect=host_output)
        quiet_host.start()
        self.addCleanup(quiet_host.stop)

    def test_distant_block_window_index_is_bounded(self):
        command = ["stress", "--out", "/tmp/o", "--binary", "/bin/control",
                   "--block-binary", "/bin/block", "--elf", "/guest.elf", "--block", "/block.json",
                   "--chunk-index"]
        self.assertEqual(harness.parse_args(command + ["597"]).chunk_index, 597)
        with self.assertRaises(SystemExit):
            harness.parse_args(command + ["4096"])

    def test_stress_uses_all_cores_and_does_not_require_revision_arms(self):
        args = harness.parse_args(["stress", "--out", "/tmp/o", "--binary", "/bin/control",
                                   "--block-binary", "/bin/block", "--elf", "/guest.elf", "--block", "/block.json"])
        self.assertEqual((args.threads, args.mem_cap_gib, args.sizes), (os.cpu_count() or 1, 48.0, (20, 22, 24)))
        with self.assertRaises(SystemExit):
            harness.parse_args(["stress", "--out", "/tmp/o"])

    def test_explicit_workers_and_original_default_ladder_are_preserved(self):
        args = harness.parse_args(["stress", "--out", "/tmp/o", "--binary", "bin/control",
                                   "--block-binary", "bin/block", "--elf", "guest.elf", "--block", "block.json",
                                   "--threads", "4", "--sizes", "18,20,22,24", "--lock-command", "tools/lock"])
        self.assertEqual((args.threads, args.sizes), (4, (18, 20, 22, 24)))
        for key in ("binary", "block_binary", "elf", "lock_command"):
            self.assertEqual(getattr(args, key), (Path.cwd() / getattr(args, key)).resolve())
            self.assertTrue(getattr(args, key).is_absolute())
        self.assertEqual(args.block, [(Path.cwd() / "block.json").resolve()])
        with mock.patch.object(harness.os, "cpu_count", return_value=16):
            self.assertEqual(harness.stress_thread_policy(4), "fixed threads")
            self.assertEqual(harness.stress_thread_policy(16), "all cores")

    def test_verified_prefix_samples_keep_scope_and_resource_footer(self):
        parsed = harness.parse_block_samples(block_output(), 3, 20, 4, "staged", 16)
        self.assertEqual(parsed["prove_s"], {"min": 1.0, "median": 2.0, "max": 3.0, "samples": [1.0, 2.0, 3.0]})
        self.assertEqual((parsed["records"], parsed["proof_bytes"], parsed["peak_rss_bytes"]), (3, 12345, 2**31))
        self.assertEqual(parsed["proof_scope"], "isolated chunk")
        self.assertFalse(parsed["join_verified"])
        self.assertIsNone(parsed["sample_total"]["source_cycles"])

    def test_incomplete_or_duplicate_sample_set_is_refused(self):
        for mutate in (lambda r: r.pop(0), lambda r: r[1].update(sample=0), lambda r: r.pop()):
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                harness.parse_block_samples(block_output(mutate), 3, 20, 4, "staged", 16)
        with self.assertRaises(ValueError):
            harness.parse_block_samples(block_output(footer=""), 3, 20, 4, "staged", 16)

    def test_wrong_window_unverified_receipt_and_join_claim_are_refused(self):
        for update in ({"index": 5}, {"log_T": 22}, {"configuration": "rv64i"},
                       {"receipt_verified": False}, {"join_verified": True}, {"proof_sha3": "bad"}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                harness.parse_block_samples(block_output(lambda r: r[0].update(update)), 3, 20, 4, "staged", 16)
        with self.assertRaises(ValueError):
            harness.parse_block_samples(block_output(lambda r: r[-1].update(join_verified=True)), 3, 20, 4, "staged", 16)

    def test_changed_wire_or_invalid_timings_and_census_are_refused(self):
        for update in ({"proof_sha3": "d" * 64}, {"proof_bytes": 999}, {"proof_s": float("nan")},
                       {"verify_s": 0}, {"m_counts": {"MUL": -1}}, {"stages": []}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                harness.parse_block_samples(block_output(lambda r: r[0].update(update)), 3, 20, 4, "staged", 16)

    def test_staged_request_rejects_valid_legacy_receipts(self):
        def legacy(rows):
            for row in rows:
                row["protocol"] = "legacy"
                if row["kind"] == "chunk_sample":
                    row.update(integer_proof_bytes=0, native_proof_bytes=12345, m_counts=None)
        text = block_output(legacy)
        harness.parse_block_samples(text, 3, 20, 4, "legacy", 16)
        with self.assertRaisesRegex(ValueError, "protocol"):
            harness.parse_block_samples(text, 3, 20, 4, "staged", 16)

    def test_requested_workers_bind_every_receipt(self):
        with self.assertRaisesRegex(ValueError, "worker count"):
            harness.parse_block_samples(block_output(), 3, 20, 4, "staged", 4)
        with self.assertRaisesRegex(ValueError, "worker count"):
            harness.parse_block_samples(block_output(lambda rows: rows[1].update(threads=1)),
                                        3, 20, 4, "staged", 16)

    def test_staged_section_lengths_and_complete_census_are_required(self):
        mutations = ({"integer_proof_bytes": 0, "native_proof_bytes": 12345},
                     {"integer_proof_bytes": -1}, {"integer_proof_bytes": "345"},
                     {"native_proof_bytes": 1}, {"m_counts": None},
                     {"m_counts": {"MUL": 3}}, {"m_counts": {"MUL": True}})
        for update in mutations:
            with self.subTest(update=update), self.assertRaises(ValueError):
                harness.parse_block_samples(block_output(lambda rows: rows[0].update(update)),
                                            3, 20, 4, "staged", 16)
        for update in ({"decode_s": -1}, {"decode_s": float("nan")}, {"decode_s": None}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                harness.parse_block_samples(block_output(lambda rows: rows[0].update(update)),
                                            3, 20, 4, "staged", 16)

    def test_trace_requires_fresh_path_complete_json_and_execution_events(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            harness.fresh_trace(trace)
            for content in ("", "[]", '{"traceEvents": []}', '[{"name":"unfinished"}',
                            '[{"name":"thread_name","ph":"M"}]'):
                with self.subTest(content=content):
                    trace.write_text(content)
                    with self.assertRaises(ValueError):
                        harness.check_trace(trace)
            trace.write_text('[{"name":"prove","ph":"X","ts":0,"dur":1}]')
            harness.check_trace(trace)
            with self.assertRaisesRegex(ValueError, "already exists"):
                harness.fresh_trace(trace)

    def test_every_receipt_requires_integer_counts_and_exact_catalogue_keys(self):
        for protocol in ("staged", "legacy"):
            for sample in range(3):
                for change in ("float", "bool", "missing", "extra"):
                    def mutate(rows):
                        if protocol == "legacy":
                            for row in rows:
                                row["protocol"] = "legacy"
                                if row["kind"] == "chunk_sample":
                                    row.update(integer_proof_bytes=0, native_proof_bytes=12345)
                        counts = rows[sample]["m_counts"]
                        if change == "float": counts["MUL"] = 2.0
                        elif change == "bool": counts["DIV"] = False
                        elif change == "missing": counts.pop("DIV")
                        else: counts["unexpected"] = 0
                    with self.subTest(protocol=protocol, sample=sample, change=change), self.assertRaises(ValueError):
                        harness.parse_block_samples(block_output(mutate), 3, 20, 4, protocol, 16)

    def test_catalogue_is_runtime_derived_and_required_for_staged_counts(self):
        def rename(rows):
            for row in rows[:3]: row["m_counts"] = {"RENAMED_A": 2, "NEW_B": 1}
        parsed = harness.parse_block_samples(block_output(rename, catalogue=["RENAMED_A", "NEW_B"]),
                                             3, 20, 4, "staged", 16)
        self.assertEqual(parsed["m_catalogue"], ["RENAMED_A", "NEW_B"])
        self.assertEqual(parsed["records"], 3)
        for catalogue in ([], ["MUL", "MUL"], [False], [""], [1.0]):
            with self.subTest(catalogue=catalogue), self.assertRaises(ValueError):
                harness.parse_block_samples(block_output(catalogue=catalogue), 3, 20, 4, "staged", 16)
        text = block_output()
        for malformed in (text.split("\n", 1)[1], text.split("\n", 1)[0] + "\n" + text):
            with self.assertRaises(ValueError):
                harness.parse_block_samples(malformed, 3, 20, 4, "staged", 16)

    def test_trace_rejects_incomplete_spans_and_invalid_durations_or_timestamps(self):
        x = {"name": "prove", "ph": "X", "ts": 0, "dur": 1}
        begin = {"name": "prove", "ph": "B", "ts": 2, "pid": 1, "tid": 7}
        end = {"ph": "E", "ts": 3, "pid": 1, "tid": 7}
        bad = [[end], [begin], [{k: v for k, v in x.items() if k != "dur"}],
               [begin, dict(end, tid=8)], [begin, dict(end, ts=1)]]
        bad += [[dict(x, **{key: value})] for key in ("ts", "dur")
                for value in (-1, float("nan"), float("inf"), True, None, "1")]
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            for events in bad:
                with self.subTest(events=events), self.assertRaises(ValueError):
                    trace.write_text(json.dumps(events))
                    harness.check_trace(trace)
            for suffix in (" trailing", ' {"another":', "\n[]"):
                trace.write_text(json.dumps([x]) + suffix)
                with self.assertRaises(ValueError): harness.check_trace(trace)
            trace.write_text('{"traceEvents":' + json.dumps([x]) + ',"later":{"truncated":')
            with self.assertRaises(ValueError): harness.check_trace(trace)

    def test_trace_matches_nested_spans_on_their_process_and_thread(self):
        events = [{"name": "outer", "ph": "B", "ts": 0, "pid": 1, "tid": 2},
                  {"name": "inner", "ph": "B", "ts": 1, "pid": 1, "tid": 2},
                  {"name": "parallel", "ph": "B", "ts": 1, "pid": 2, "tid": 2},
                  {"ph": "E", "ts": 2, "pid": 1, "tid": 2},
                  {"ph": "E", "ts": 2, "pid": 2, "tid": 2},
                  {"ph": "E", "ts": 3, "pid": 1, "tid": 2}]
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            trace.write_text(json.dumps({"traceEvents": events, "other": [True, None, {"a": "\\\""}]}))
            harness.check_trace(trace)

    def test_large_trace_uses_bounded_reads_and_crosses_json_buffer_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            event = json.dumps({"name": "prove", "ph": "X", "ts": 12345.625, "dur": 0.25,
                                "args": {"ignored": "λ\\\"" * 150}})
            with trace.open("w") as output:
                output.write('{"before":"' + "x" * 3000 + '","traceEvents":[')
                for i in range(2000): output.write(("," if i else "") + event)
                output.write('],"after":{"validated":true}}')
            source = trace.open()
            bounded = mock.MagicMock(wraps=source)
            bounded.__enter__.return_value = bounded
            bounded.__exit__.side_effect = lambda *_: source.close()
            def read(size=-1):
                self.assertGreater(size, 0)
                self.assertLessEqual(size, 257)
                return source.read(size)
            bounded.read.side_effect = read
            loads = json.loads
            def scalar(text, **kwargs):
                self.assertNotIn(text[:1], ("[", "{"))
                return loads(text, **kwargs)
            with mock.patch.object(Path, "open", return_value=bounded), \
                    mock.patch.object(trace_validator, "BUFFER_SIZE", 257), \
                    mock.patch.object(trace_validator.json, "loads", side_effect=scalar):
                harness.check_trace(trace)
            self.assertGreater(bounded.read.call_count, 1000)

    def test_control_rejects_stale_trace_before_launching(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "runs").mkdir()
            (root / "runs/control-t20-s0.trace.json").write_text("[]")
            args = SimpleNamespace(out=root, samples=1, threads=4, binary=root / "binary")
            with mock.patch.object(harness, "stress_process") as process, self.assertRaises(ValueError):
                harness.stress_control(args, 20, 1)
            process.assert_not_called()

    def test_control_decodes_and_verifies_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "runs").mkdir()
            args = SimpleNamespace(out=root, samples=1, threads=4, binary=root / "binary")
            control_head = "sample real_programs/input-loop configuration=rv64i threads=4 iterations=131072"
            text = bench_text(samples=1).replace(HEAD, control_head)
            def process(_args, command, _label, _need):
                Path(command[-1]).write_text('{"traceEvents":[{"name":"prove","ph":"X","ts":0,"dur":1}]}')
                return text, {"status": "ok", "measurement": {}}
            with mock.patch.object(harness, "stress_process", side_effect=process):
                with self.assertRaisesRegex(ValueError, "decode phase"):
                    harness.stress_control(args, 20, 1)
                (root / "runs/control-t20-s0.trace.json").unlink()
                text += control_head + " sample=0 phase=decode ms=2.5\n"
                result = harness.stress_control(args, 20, 1)
            self.assertEqual(result["decode_s"]["median"], 0.0025)
            self.assertEqual(result["verify_s"]["median"], 0.005)

    def test_relative_artifacts_hash_and_execute_the_invoking_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkout = root / "checkout"
            checkout.mkdir()
            for name in ("control", "block", "guest", "lock", "input"):
                (root / name).write_bytes(b"invoking copy")
                (checkout / name).write_bytes(b"different checkout copy")
            (root / "expected").write_bytes(bytes(72))
            (root / "block.json").write_text(json.dumps({"number": 1, "gas": 21000, "txs": 1,
                                                       "input": "input", "expected": "expected"}))
            with mock.patch.object(harness.os, "getcwd", return_value=str(root)):
                args = harness.parse_args(["stress", "--repo", "checkout", "--out", "out",
                                               "--binary", "control", "--block-binary", "block",
                                               "--elf", "guest", "--lock-command", "lock",
                                               "--block", "block.json", "--threads", "16", "--sizes", "20"])
            control = {"status": "skipped", "reason": "fixture control"}
            def process(_args, command, _label, _need):
                self.assertEqual(command[0], root / "block")
                self.assertEqual(command[command.index("--elf") + 1], root / "guest")
                self.assertEqual(_args.lock_command, root / "lock")
                self.assertEqual(command[command.index("--chunks") + 1], 5)
                Path(command[-1]).write_text('[{"name":"prove","ph":"X","ts":0,"dur":1}]')
                return block_output(), {"status": "ok", "measurement": {}}
            with mock.patch.object(harness, "git", return_value=SHA_A), \
                    mock.patch.object(harness, "host_info", return_value={}), \
                    mock.patch.object(harness, "stress_control", return_value=control), \
                    mock.patch.object(harness, "stress_process", side_effect=process):
                self.assertEqual(harness.stress(args), 0)
                rendered = json.loads((root / "out/result.json").read_text())
            for name in ("control", "block", "guest", "lock", "block.json"):
                self.assertEqual(rendered["artifacts"][str(root / name)], harness.digest(root / name))

    def test_stress_report_separates_timers_and_labels_historical_receipts(self):
        block = {"status": "ok", "program": "1", "size": 20, "index": 4,
                 **harness.parse_block_samples(block_output(), 3, 20, 4, "staged", 16)}
        control = copy.deepcopy(block)
        control.update(program="control", index=None, proof_scope="complete input-loop", records=0,
                       decode_s=report.stats([0.01]), verify_s=report.stats([0.08]))
        result = {"schema": "block-stress-v2", "threads": 4, "thread_policy": "fixed threads",
                  "samples": 3, "protocol": "staged", "host": {}, "cells": [control, block]}
        text = report.render_stress(result)
        self.assertIn("Fixed threads (4 workers)", text)
        self.assertIn("extra decode ms | extra verify ms", text)
        self.assertIn("| 10.000000 | 20.000000 |", text)
        control["decode_s"] = report.stats([0.000053875, 0.000055875, 0.000109834])
        precise = report.render_stress(result)
        self.assertIn("0.053875 / 0.055875 / 0.109834", precise)
        self.assertIn("19.944125", precise)
        result["schema"] = "block-stress-v1"
        for cell in result["cells"]:
            cell.pop("decode_s")
            cell.pop("verification_timing")
        historical = report.render_stress(result)
        self.assertIn("verification-only control timers", historical)
        self.assertIn("(historical timer)", historical)
        self.assertNotIn("| 10.000000 | 20.000000 |", historical)
        result["schema"] = "block-stress-v2"
        with self.assertRaisesRegex(ValueError, "separate decode"):
            report.render_stress(result)

    def test_block_descriptor_pins_relative_files_and_checks_expected_output(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "input.bin").write_bytes(b"input")
            (path / "expected.bin").write_bytes(bytes(72))
            descriptor = {"number": 1, "gas": 21000, "txs": 1, "input": "input.bin", "expected": "expected.bin"}
            (path / "block.json").write_text(json.dumps(descriptor))
            block = harness.stress_blocks([path / "block.json"])[0]
            self.assertTrue(Path(block["input"]).samefile(path / "input.bin"))
            self.assertEqual(block["input_sha256"], harness.digest(path / "input.bin"))
            (path / "expected.bin").write_bytes(bytes(71))
            with self.assertRaises(ValueError):
                harness.stress_blocks([path / "block.json"])

    def test_rss_budget_stops_only_the_owned_process_group(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "runs").mkdir()
            lock = path / "lock"
            lock.write_text("#!/bin/sh\nsleep 30\n")
            lock.chmod(0o755)
            args = SimpleNamespace(out=path, repo=path, lock_command=lock,
                                   mem_cap_gib=0.000001, threads=os.cpu_count() or 1)
            _, result = harness.stress_process(args, ["unused"], "budget", 1)
            self.assertEqual(result["status"], "skipped")
            self.assertIsNotNone(result["measurement"]["resource_stop"])
            self.assertLess(result["measurement"]["elapsed_s"], 10)

    def test_failed_prover_retains_log_and_allocator_environment(self):
        error = "Error: failed to verify proof"
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "runs").mkdir()
            lock = path / "lock"
            lock.write_text(f"#!/bin/sh\nprintf '%s\\n' '{error}'\nexit 1\n")
            lock.chmod(0o755)
            args = SimpleNamespace(out=path, repo=path, lock_command=lock,
                                   mem_cap_gib=1, threads=os.cpu_count() or 1)
            with mock.patch.dict(os.environ, {"RAYON_NUM_THREADS": "1", "MallocNanoZone": "0"}):
                _, result = harness.stress_process(args, ["unused"], "budget", 1)
            self.assertEqual(result["status"], "failed")
            self.assertIn(error, (path / "runs/budget.log").read_text())
            metadata = json.loads((path / "runs/budget.command.json").read_text())
            self.assertEqual(metadata["exit_code"], 1)
            self.assertIsNone(metadata["RAYON_NUM_THREADS"])
            for key, value in {**harness.ALLOCATOR, "MallocNanoZone": "0"}.items():
                self.assertEqual(metadata["allocator_env"][key], value)

    def test_memory_and_failed_proofs_stop_larger_cells(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            for name in ("control", "block", "guest", "input", "lock"):
                (path / name).write_bytes(name.encode())
            (path / "expected").write_bytes(bytes(72))
            descriptor = path / "block.json"
            descriptor.write_text(json.dumps({"number": 1, "input": "input", "expected": "expected",
                                              "gas": 21000, "txs": 1}))
            control = {"status": "ok", **harness.parse_block_samples(block_output(), 3, 20, 4, "staged", 16)}
            control.update(proof_scope="complete input-loop", records=0)
            cases = ({"status": "skipped", "reason": "RSS budget exceeded"},
                     {"status": "failed", "reason": "unrelated prover error"})
            for case_index, refused in enumerate(cases):
                with self.subTest(refused=refused):
                    args = SimpleNamespace(out=path / f"out{case_index}", repo=harness.ROOT,
                                           block=[descriptor], binary=path / "control", block_binary=path / "block",
                                           elf=path / "guest", lock_command=path / "lock", mem_cap_gib=48, threads=16, samples=3,
                                           block_protocol="staged", sizes=(20, 22), chunk_index=4, initial_need_gib=8)
                    calls = []
                    def measure(_args, command, _label, need):
                        size = int(command[command.index("--log-t") + 1])
                        calls.append(size)
                        return "", {**refused, "measurement": {"raw": "retained"}}
                    with mock.patch.object(harness, "stress_control", return_value=control), \
                            mock.patch.object(harness, "stress_process", side_effect=measure):
                        harness.stress(args)
                    result = json.loads((args.out / "result.json").read_text())
                    cells = [cell for cell in result["cells"] if cell["program"] == "1"]
                    self.assertEqual(calls, [20])
                    self.assertEqual(cells[0]["measurement"], {"raw": "retained"})
                    self.assertEqual(cells[1]["status"], "skipped")


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name)
        for command in (["init", "-q"], ["config", "user.email", "t@example.com"], ["config", "user.name", "t"]):
            subprocess.run(["git", "-C", str(self.repo), *command], check=True)
        (self.repo / "f").write_text("one\n")
        subprocess.run(["git", "-C", str(self.repo), "add", "f"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-qm", "init"], check=True)
        self.sha = harness.git(self.repo, "rev-parse", "HEAD", text=True).strip()

    def test_known_clean_revision_passes(self):
        harness.verify_revisions(self.repo, [("x", self.sha)])

    def test_unknown_revision_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "unknown revision"):
            harness.verify_revisions(self.repo, [("x", "d" * 40)])

    def test_dirty_checkout_fails_closed(self):
        (self.repo / "f").write_text("two\n")
        with self.assertRaisesRegex(RuntimeError, "uncommitted"):
            harness.verify_revisions(self.repo, [("x", self.sha)])


class LockTests(unittest.TestCase):
    def test_lock_creates_owner_and_releases_only_own_directory(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "lock"
            with harness.DirectoryLock(path, "lane", 0.01):
                self.assertTrue((path / "owner").read_text().startswith("lane "))
            self.assertFalse(path.exists())
            with harness.DirectoryLock(path, "lane", 0.01):
                (path / "owner").write_text("other lane\n")
            self.assertTrue(path.exists())


class ParseTests(unittest.TestCase):
    def test_dotted_phase_names_retain_each_sample(self):
        phases = "".join(HEAD + f" sample={i} phase=memory.read_wall ms={i + 1}.5\n"
                         for i in range(3))
        parsed = harness.parse_output(bench_text() + phases, 3, EXPECT)
        self.assertEqual(parsed["phases_ms"]["memory.read_wall"]["samples"], [1.5, 2.5, 3.5])

    def test_complete_output_parses_medians(self):
        parsed = harness.parse_output(bench_text(), 3, EXPECT)
        self.assertEqual(parsed["prove_ms"]["median"], 110.0)
        self.assertEqual(parsed["verify_ms"]["median"], 6.0)
        self.assertEqual((parsed["proof_bytes"], parsed["peak_rss_bytes"]), (123456, 2**31))
        self.assertEqual((parsed["cycles"], parsed["log_T"], parsed["iterations"]), (550000, 20, 48))

    def test_requested_bytes_report_median_and_keep_maximum(self):
        parsed = harness.parse_output(bench_text(), 3, EXPECT)
        self.assertEqual(parsed["peak_requested_bytes"], 200)
        self.assertEqual(parsed["peak_requested_bytes_max"], 300)
        self.assertEqual(parsed["peak_requested_bytes_samples"], [100, 300, 200])

    def refused(self, text, expect=EXPECT, samples=3):
        with self.assertRaises(ValueError):
            harness.parse_output(text, samples, expect)

    def test_incomplete_output_is_refused(self):
        self.refused(bench_text(samples=2))
        self.refused(bench_text(footer=""))

    def test_duplicate_or_missing_sample_ids_are_refused(self):
        self.refused(bench_text(ids=[0, 0, 0]))
        self.refused(bench_text(ids=[0, 1, 3]))
        self.refused(bench_text(ids=[1, 2, 3]))

    def test_digest_syntax_and_consistency_are_checked(self):
        self.refused(bench_text(sha="-"))
        self.refused(bench_text(sha="C" * 64))
        self.refused(bench_text().replace(SHA3, "d" * 64, 1))

    def test_output_for_another_workload_is_refused(self):
        text = bench_text()
        self.refused(text.replace("m-modmul256", "m-base-convert"))
        self.refused(text.replace("iterations=48", "iterations=49", 1))
        self.refused(text.replace("threads=4", "threads=8", 1))
        self.refused(text.replace("configuration=rv64im", "configuration=rv64i", 1))
        self.refused(text, dict(EXPECT, iterations=47))

    def test_admission_uses_measurement_before_model(self):
        self.assertIsNone(harness.admit(18, 0, 20.0, None))
        self.assertIn("a priori", harness.admit(24, 10**6, 20.0, None))
        self.assertIsNone(harness.admit(24, 10**6, 20.0, (22, 2 * 2**30)))
        self.assertIn("extrapolated", harness.admit(24, 0, 20.0, (22, 6 * 2**30)))


class ProvenanceTests(unittest.TestCase):
    """Staging, target and run-time artifact checks (reviewer findings 1, 2, 4)."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.out, self.repo = self.root / "out", self.root / "repo"
        self.shas = {"new": SHA_A, "old": SHA_B}
        self.programs = ("m-modmul256", harness.CONTROL)
        self.args = SimpleNamespace(out=self.out, repo=self.repo, arm=list(self.shas.items()),
                                    programs=self.programs, same_wire=[("new", "old")])
        self.arms = {}
        for name, sha in self.shas.items():
            binary = self.out / "bin" / sha
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.write_bytes(name.encode())
            for path in (self.out / "src" / sha / harness.CONTROL_ELF,):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"control")
            self.arms[name] = {"sha": sha, "binary_sha256": harness.digest(binary), "elfs": {
                harness.elf_path("m-modmul256"): None, harness.CONTROL_ELF: harness.digest(path)}}
        guest = self.repo / harness.elf_path("m-modmul256")
        guest.parent.mkdir(parents=True)
        guest.write_bytes(b"guest")
        for arm in self.arms.values():
            arm["elfs"][harness.elf_path("m-modmul256")] = harness.digest(guest)
        self.builds = {"arms": self.arms}

    def test_matching_artifacts_pass(self):
        harness.verify_artifacts(self.args, self.builds)

    def test_directories_are_keyed_by_full_sha(self):
        self.assertEqual(harness.source_dir(self.args, "new"), self.out / "src" / SHA_A)
        self.assertEqual(harness.binary_path(self.args, "old"), self.out / "bin" / SHA_B)
        self.assertEqual(harness.target_dir(self.args, SHA_A), self.out / "target" / SHA_A)
        self.assertNotEqual(harness.target_dir(self.args, SHA_A), harness.target_dir(self.args, SHA_B))

    def test_rebuilt_candidate_stages_a_fresh_tree_per_revision(self):
        repo = self.root / "git"
        repo.mkdir()
        for command in (["init", "-q"], ["config", "user.email", "t@example.com"], ["config", "user.name", "t"]):
            subprocess.run(["git", "-C", str(repo), *command], check=True)
        shas = []
        for text in ("first\n", "second\n"):
            (repo / "lib.rs").write_text(text)
            subprocess.run(["git", "-C", str(repo), "add", "lib.rs"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", text.strip()], check=True)
            shas.append(harness.git(repo, "rev-parse", "HEAD", text=True).strip())
        args = SimpleNamespace(out=self.root / "stage", repo=repo)
        first, second = (harness.stage_arm(args, "candidate", sha) for sha in shas)
        self.assertNotEqual(first, second)
        self.assertEqual((first / "lib.rs").read_text(), "first\n")
        self.assertEqual((second / "lib.rs").read_text(), "second\n")

    def test_replaced_binary_is_refused(self):
        (self.out / "bin" / SHA_A).write_bytes(b"swapped")
        with self.assertRaisesRegex(RuntimeError, "binary differs"):
            harness.verify_artifacts(self.args, self.builds)

    def test_changed_guest_elf_is_refused(self):
        (self.repo / harness.elf_path("m-modmul256")).write_bytes(b"other guest")
        with self.assertRaisesRegex(RuntimeError, "differs from builds.json"):
            harness.verify_artifacts(self.args, self.builds)

    def test_program_without_recorded_digest_is_refused(self):
        self.args.programs = ("m-modmul256", "m-base-convert")
        with self.assertRaisesRegex(RuntimeError, "no recorded digest for m-base-convert"):
            harness.verify_artifacts(self.args, self.builds)

    def test_revision_mismatch_with_manifest_is_refused(self):
        self.args.arm = [("new", SHA_B), ("old", SHA_B)]
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            harness.verify_artifacts(self.args, self.builds)

    def test_protocol_mismatch_with_manifest_is_refused(self):
        self.args.bitz_arm = ["new"]
        with self.assertRaisesRegex(RuntimeError, "protocol differs"):
            harness.verify_artifacts(self.args, self.builds)

    def test_same_wire_arms_must_embed_the_same_control_elf(self):
        self.arms["old"]["elfs"][harness.CONTROL_ELF] = "9" * 64
        (self.out / "src" / SHA_B / harness.CONTROL_ELF).write_bytes(b"control")
        with self.assertRaisesRegex(RuntimeError, "differs from builds.json"):
            harness.verify_artifacts(self.args, self.builds)
        (self.out / "src" / SHA_B / harness.CONTROL_ELF).write_bytes(b"other control")
        self.arms["old"]["elfs"][harness.CONTROL_ELF] = harness.digest(
            self.out / "src" / SHA_B / harness.CONTROL_ELF)
        with self.assertRaisesRegex(RuntimeError, "different control ELFs"):
            harness.verify_artifacts(self.args, self.builds)
        self.args.same_wire = []
        harness.verify_artifacts(self.args, self.builds)


def control_cell(arm, sha, size=18, bytes_=10):
    return {"arm": arm, "program": harness.CONTROL, "size": size, "status": "ok",
            "proof_sha3": sha, "proof_bytes": bytes_}


class SameWireTests(unittest.TestCase):
    def test_diverging_control_proof_in_group_fails_the_later_arm(self):
        cells = [control_cell("new", "1" * 64), control_cell("old", "2" * 64), control_cell("ud", "3" * 64)]
        harness.check_same_wire(cells, [("new", "old")])
        self.assertEqual([c["status"] for c in cells], ["ok", "failed", "ok"])
        self.assertIn("same-wire", cells[1]["reason"])

    def test_length_difference_also_fails(self):
        cells = [control_cell("new", "1" * 64), control_cell("old", "1" * 64, bytes_=11)]
        harness.check_same_wire(cells, [("new", "old")])
        self.assertEqual(cells[1]["status"], "failed")

    def test_identical_group_and_undeclared_arm_pass(self):
        cells = [control_cell("new", "1" * 64), control_cell("old", "1" * 64), control_cell("ud", "3" * 64)]
        harness.check_same_wire(cells, [("new", "old")])
        self.assertEqual({c["status"] for c in cells}, {"ok"})

    def test_cli_rejects_unknown_same_wire_arm(self):
        with self.assertRaises(SystemExit):
            harness.parse_args(["run", "--out", "/tmp/o", "--threads", "4", "--arm", f"x={SHA_A}",
                                "--same-wire", "x,y"])


def sample_result():
    cell = {"arm": "base", "program": "m-modmul256", "size": 18, "status": "ok", "iterations": 4,
            "cycles": 1, "log_T": 18, "prove_ms": {"median": 100.0, "samples": [100.0]},
            "verify_ms": {"median": 5.0, "samples": [5.0]}, "proof_bytes": 10, "proof_sha3": "x",
            "peak_requested_bytes": 5, "peak_requested_bytes_max": 6, "peak_rss_bytes": 2**30, "load_before": 2.0, "load_after": 2.5}
    other = {**cell, "arm": "ud", "prove_ms": {"median": 150.0, "samples": [150.0]}}
    skipped = {"arm": "ud", "program": "input-loop", "size": 24, "status": "skipped", "reason": "too big"}
    arm = {"sha": SHA_A, "rustc": "rustc 1.99.1", "channel": "1.99.1", "profile": "bench",
           "features": ["test-utils"], "rustflags": "", "binary_sha256": "1" * 64,
           "elfs": {"p/guest-m.elf": "2" * 64}}
    return {"schema_version": report.SCHEMA_VERSION, "harness_head": SHA_B, "host": {"cpu": "M", "os": "1"},
            "threads": 4, "samples": 3, "arms": {"base": arm, "ud": {**arm, "sha": SHA_B}},
            "cells": [cell, other, skipped]}


class SchemaTests(unittest.TestCase):
    def test_marginal_cost_uses_padded_control_cycles_and_record_census(self):
        control = {"size": 10, "prove_ms": {"median": 100.0}}
        cell = {"size": 10, "records": 10, "prove_ms": {"median": 200.0}}
        self.assertEqual(report.per_record(cell, control), (100.0, 10.0, 102.4))
        with self.assertRaises(ValueError):
            report.per_record({**cell, "records": 0}, control)
        with self.assertRaises(ValueError):
            report.per_record({**cell, "size": 11}, control)

    def test_valid_result_and_table(self):
        result = sample_result()
        self.assertEqual(report.validate_result(result), [])
        table = report.render_markdown(result)
        self.assertIn("| m-modmul256 | 18 | ud | 150.0 | 1.500 |", table)
        self.assertIn("skipped: too big", table)

    def test_components_are_optional_but_must_be_an_object(self):
        result = sample_result()
        result["cells"][0]["components"] = {"nonce_bytes": 0}
        self.assertEqual(report.validate_result(result), [])
        result["cells"][0]["components"] = [1]
        self.assertTrue(report.validate_result(result))

    def test_schema_violations_are_reported(self):
        mutations = (lambda r: r.update(schema_version=1), lambda r: r["arms"]["base"].update(sha="abc"),
                     lambda r: r["cells"][0].pop("verify_ms"), lambda r: r["cells"][0].pop("peak_requested_bytes_max"), lambda r: r["cells"][2].pop("reason"),
                     lambda r: r["cells"][0].update(arm="nope"), lambda r: r["cells"][0].update(status="odd"))
        for mutate in mutations:
            result = copy.deepcopy(sample_result())
            mutate(result)
            self.assertTrue(report.validate_result(result))


class PairedTests(unittest.TestCase):
    def test_profile_report_selects_profile_results_with_or_without_ordinary_results(self):
        for ordinary_present in (False, True):
            with self.subTest(ordinary_present=ordinary_present), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                profile = sample_result()
                profile["host"]["cpu"] = "profile-host"
                (out / "profiles-result.json").write_text(json.dumps(profile))
                if ordinary_present:
                    ordinary = sample_result()
                    ordinary["host"]["cpu"] = "ordinary-host"
                    (out / "result.json").write_text(json.dumps(ordinary))
                    (out / "result.md").write_text("existing ordinary report")
                args = harness.parse_args(["report", "--out", directory, "--paired", "--profiles"])
                harness.report_action(args)
                rendered = (out / "profiles-result.md").read_text()
                self.assertIn("profile-host", rendered)
                self.assertNotIn("ordinary-host", rendered)
                if ordinary_present:
                    self.assertEqual((out / "result.md").read_text(), "existing ordinary report")
                else:
                    self.assertFalse((out / "result.md").exists())

    def test_paired_cli_requires_two_arms_four_threads_and_seven_samples(self):
        base = ["run", "--out", "/tmp/o", "--paired", "--threads", "4",
                "--arm", f"a={SHA_A}", "--arm", f"b={SHA_B}", "--samples", "7"]
        self.assertTrue(harness.parse_args(base).paired)
        for args in (base[:-2], base[:-4] + base[-2:],
                     [value if value != "4" else "8" for value in base]):
            with self.assertRaises(SystemExit):
                harness.parse_args(args)

    def test_compile_wait_timeout_is_loaded_and_quiet_window_is_not(self):
        with patch.object(pairs, "compiling", return_value=True):
            self.assertTrue(pairs.wait_compile_free(0))
        with patch.object(pairs, "compiling", side_effect=[True, False]), patch.object(pairs.time, "sleep"):
            self.assertFalse(pairs.wait_compile_free(1))

    def run_pair_fixture(self, fail=False):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        lock = root / "lock"
        events = root / "events"
        lock.write_text("#!" + sys.executable + "\n" +
                        "import os, pathlib, subprocess, sys\n" +
                        f"events = pathlib.Path({str(events)!r})\n" +
                        "assert sys.argv[1:3] == ['--wait-quiet', '--']\n" +
                        "assert float(os.environ['BENCHLOCK_NEED_GIB']) == 2\n" +
                        "events.write_text('enter\\n')\n" +
                        "code = subprocess.run(sys.argv[3:], env=dict(os.environ, PAIR_LOCKED='1')).returncode\n" +
                        "with events.open('a') as f: f.write('exit\\n')\n" +
                        "sys.exit(code)\n")
        lock.chmod(0o755)
        tasks = []
        for arm in ("a", "b"):
            body = ("import os, pathlib, sys; assert os.environ['PAIR_LOCKED'] == '1'; "
                    f"f = pathlib.Path({str(events)!r}).open('a'); f.write({arm!r} + '\\n'); f.close(); "
                    f"sys.exit({7 if fail and arm == 'a' else 0})")
            tasks.append({"arm": arm, "command": [sys.executable, "-c", body],
                          "cwd": str(root), "log": str(root / (arm + ".log"))})
        return root, events, tasks, lock

    def test_pair_has_one_lock_and_ab_order_with_per_sample_metadata(self):
        root, events, tasks, lock = self.run_pair_fixture()
        with patch.object(pairs, "wait_compile_free", return_value=True):
            samples = pairs.run_pair(tasks, root / "pair", 2, lock)
        self.assertEqual(events.read_text().splitlines(), ["enter", "a", "b", "exit"])
        self.assertEqual([sample["arm"] for sample in samples], ["a", "b"])
        for sample in samples:
            self.assertTrue(sample["loaded"])
            self.assertTrue(sample["compile_wait_timed_out"])
            self.assertEqual(sample["exit_code"], 0)
            for when in ("before", "after"):
                self.assertEqual(len(sample[when]["loadavg"]), 3)
                self.assertEqual(sample[when]["load"], sample[when]["loadavg"][0])
                self.assertIsInstance(sample[when]["compiling"], bool)
            self.assertIn("compiling=", Path(sample["log"]).read_text())

    def test_failed_first_arm_stops_pair_and_preserves_failure_metadata(self):
        root, events, tasks, lock = self.run_pair_fixture(fail=True)
        with patch.object(pairs, "wait_compile_free", return_value=False), self.assertRaisesRegex(RuntimeError, "pair exited 7"):
            pairs.run_pair(tasks, root / "pair", 2, lock)
        self.assertEqual(events.read_text().splitlines(), ["enter", "a", "exit"])
        raw = json.loads((root / "pair/samples.json").read_text())
        self.assertEqual([(sample["arm"], sample["exit_code"]) for sample in raw], [("a", 7)])

    def test_second_runner_census_waits_for_the_pair_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            held, release, blocked = (root / name for name in ("held", "release", "blocked"))
            started, events = root / "census-started", root / "events"
            lock = root / "lock"
            lock.write_text("#!" + sys.executable + "\n" + f"""
import fcntl, os, pathlib, subprocess, sys
assert sys.argv[1:3] == ['--wait-quiet', '--']
assert float(os.environ['BENCHLOCK_NEED_GIB']) == 2
with open({str(root / 'host.lock')!r}, 'a+') as handle:
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pathlib.Path({str(blocked)!r}).touch()
        fcntl.flock(handle, fcntl.LOCK_EX)
    sys.exit(subprocess.run(sys.argv[3:]).returncode)
""")
            lock.chmod(0o755)
            args = SimpleNamespace(repo=root, out=root / "out", arm=[("a", SHA_A), ("b", SHA_B)],
                                   lock_command=lock, threads=4, profiles=False, programs=("m-modmul256",),
                                   sizes=(18,), samples=7, mem_cap_gib=20, compile_wait_s=0)
            binary = harness.binary_path(args, "a")
            binary.parent.mkdir(parents=True)
            harness.write(args.out / "builds.json", {"threads": 4})
            binary.write_text("#!" + sys.executable + "\n" + f"""
import json, pathlib
pathlib.Path({str(started)!r}).touch()
with pathlib.Path({str(events)!r}).open('a') as log: log.write('census\\n')
print(json.dumps({{'cycles': 200000, 'log_T': 18, 'direct_live_records': 4, 'general_live_records': 6}}))
""")
            binary.chmod(0o755)
            pair_dir = root / "pair"
            wait = f"""
import pathlib, time
pathlib.Path({str(held)!r}).touch()
deadline = time.monotonic() + 10
while not pathlib.Path({str(release)!r}).exists():
    if time.monotonic() >= deadline: raise RuntimeError('pair was not released')
    time.sleep(0.005)
"""
            tasks = []
            for arm in ("a", "b"):
                body = (wait if arm == "a" else "import pathlib\n")
                body += f"with pathlib.Path({str(events)!r}).open('a') as log: log.write({arm!r} + '\\n')\n"
                tasks.append({"arm": arm, "command": [sys.executable, "-c", body],
                              "cwd": root, "log": pair_dir / f"{arm}.log"})

            def wait_for(path):
                deadline = time.monotonic() + 10
                while not path.exists() and time.monotonic() < deadline:
                    time.sleep(0.005)
                self.assertTrue(path.exists(), f"timed out waiting for {path.name}")

            run_pair = pairs.run_pair
            with patch.object(pairs, "wait_compile_free", return_value=False), \
                    patch.object(harness, "verify_revisions"), patch.object(harness, "verify_artifacts"), \
                    patch.object(pairs, "run_pair", side_effect=RuntimeError("census complete")), \
                    ThreadPoolExecutor(2) as runners:
                pair = runners.submit(run_pair, tasks, pair_dir, 2, lock)
                try:
                    wait_for(held)
                    census = runners.submit(pairs.run, args)
                    wait_for(blocked)
                    self.assertFalse(started.exists())
                finally:
                    release.touch()
                pair.result(timeout=15)
                with self.assertRaisesRegex(RuntimeError, "census complete"):
                    census.result(timeout=15)
            self.assertEqual(json.loads((args.out / "pairs/m-modmul256-t18-census/result.json").read_text())["records"], 10)
            self.assertEqual(events.read_text().splitlines(), ["a", "b", "census", "census"])

    def test_aggregate_preserves_ranges_and_refuses_changing_proof(self):
        samples = []
        for elapsed in (120.0, 100.0, 110.0):
            value = harness.parse_output(bench_text(samples=1), 1, EXPECT)
            value.update(before={"load": 2.0}, after={"load": 3.0}, loaded=False)
            value["prove_ms"]["samples"] = [elapsed]
            samples.append(value)
        cell = pairs.aggregate(samples, {"arm": "a"})
        self.assertEqual(cell["prove_ms"], {"min": 100.0, "median": 110.0, "max": 120.0,
                                          "samples": [120.0, 100.0, 110.0]})
        samples[-1]["proof_sha3"] = "d" * 64
        with self.assertRaisesRegex(RuntimeError, "changed proof"):
            pairs.aggregate(samples, {})

    def test_noncontrol_same_wire_pair_rejects_execution_or_proof_mismatch(self):
        base = harness.parse_output(bench_text(samples=1), 1, EXPECT)
        samples = [{**base, "arm": "a", "program": "m-modmul256"},
                   {**base, "arm": "b", "program": "m-modmul256"}]
        pairs.validate_pair_identity(samples, [("a", "b")])
        for key, value in (("cycles", 1), ("log_T", 18), ("proof_bytes", 1),
                           ("proof_sha3", "d" * 64), ("iterations", 49)):
            altered = [samples[0], {**samples[1], key: value}]
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "same-wire pair differs"):
                pairs.validate_pair_identity(altered, [("a", "b")])

    def test_paired_report_uses_observed_range_overlap(self):
        result = sample_result()
        result["measurement"] = "paired"
        self.assertIn("ud slower", report.render_markdown(result))
        result["cells"][1]["prove_ms"]["samples"] = [99, 101]
        self.assertIn("ranges overlap", report.render_markdown(result))


if __name__ == "__main__":
    unittest.main()
