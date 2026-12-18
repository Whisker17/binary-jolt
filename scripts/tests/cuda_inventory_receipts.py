"""Pipeline receipts, runtime accounting, and clock contracts."""

import copy
import json

if __package__:
    from .cuda_inventory_support import INVENTORY
else:
    from cuda_inventory_support import INVENTORY


class PipelineReceipts:
    def pipeline(self, route="cpu", identity=1):
        def sample(user, system):
            return dict(user_sec=int(user), user_usec=round((user % 1) * 1_000_000),
                        system_sec=int(system), system_usec=round((system % 1) * 1_000_000))

        def usage(user, system):
            return dict(status="available", user_s=user, system_s=system, total_s=user + system)

        execution = dict(kind="cpu")
        record = dict(
            kind="proof", route=route, pcs="cpu" if route == "cpu" else "whir-device",
            session=0, proof=identity, program_key="ab" * 32,
            log_t=8, log_rows=8, geometry="terminating", threads=4, proof_sha256="cd" * 32,
            ingress=dict(requested="materialized", selected="materialized", emitter="fixture_interpreter",
                         source_identity=identity),
            verified=True, expected_output_checked=True, proof_bytes=100, pipeline_verify_s=12.0,
            cpu_time=True, full_device="pending", pipeline_rss_peak=1000,
            read_reply_exemption=dict(name="constant-size-transcript-read-replies",
                                      register_correlation_bytes=1024, ram_packed_bytes=128,
                                      final_pairs_bytes=64),
            pipeline_device_peak=None if route == "cpu" else dict(
                reserved=100, charged=50, retiring=10, pinned=20, pool_used=40, pool_reserved=80),
            host_trace_work=[],
            host_cpu=dict(pipeline=usage(3.0, 1.5), proof=usage(1.0, 0.5),
                          raw_start=sample(1.0, 0.5), raw_proof_entry=sample(2.0, 1.0),
                          raw_proof_return=sample(3.0, 1.5), raw_terminal=sample(4.0, 2.0),
                          unattributed=usage(2.0, 1.0)),
            qualification_cpu=dict(
                verification=dict(raw_start=sample(4.0, 2.0), raw_end=sample(4.1, 2.2),
                                  host_cpu=usage(0.1, 0.2)),
                proof_digest=dict(
                    raw_start=sample(4.1, 2.2), raw_end=sample(4.11, 2.21),
                    host_cpu=usage(0.01, 0.01))),
            stage_cpu={"rv64i.spartan.outer": dict(
                attribution="disjoint_top_level_process_rusage", host_cpu_s=1.5,
                host_cpu=usage(1.0, 0.5), raw_intervals=[dict(
                    start=sample(2.0, 1.0), end=sample(3.0, 1.5), cpu=usage(1.0, 0.5))])},
        )
        for name, category, known in (
            ("source_trace_emission", "trace_emission_exemption", True),
            ("source_adaptation_facts", "witness_dependent", True),
            ("witness_replay_words_and_digits", "witness_dependent", True),
            ("witness_replay_bits", "witness_dependent", True),
            ("source_cycle_validation_and_common_group_stores", "witness_dependent", True),
            ("original_inc_bridge", "witness_bulk_bridge", False),
            ("original_ram_address_weights_bridge", "witness_bulk_bridge", False),
            ("router_row_weights_bridge", "witness_bulk_bridge", False),
            ("register_read_weights_bridge", "witness_bulk_bridge", False),
            ("ram_output_final_image_fold", "witness_dependent", False),
            ("memory_bytecode_tables_and_reductions", "witness_dependent", False),
        ):
            measurement = dict(status="known_successful_path") if known else dict(
                status="unavailable", reason="member execution counts not observed")
            record["host_trace_work"].append(dict(
                name=name, category=category, domain="trace_cycles", extent_elements=128,
                payload_extent_bytes=11264, observed_elements=128 if known else None,
                pass_executions=1 if known else None, measurement=measurement))
        if route != "cpu":
            execution = dict(kind="cuda", identity=4, commit_epoch=11, outer_epoch=12, outcome="Succeeded")
            record["outcome"] = {key: value for key, value in execution.items() if key != "kind"}
            record["outcome"]["decisions"] = dict(outer="Device")
            record["device_accounting"] = dict(
                version=1, h2d_accepted_bytes=88, h2d_completed_bytes=88,
                d2h_accepted_bytes=16, d2h_completed_bytes=16,
                launch_attempts=2, launches_accepted=2, launches_completed=2,
                device_dependencies=1, query_attempts=1, queries_failed=0,
                d2d_bytes=None, control_argument_bytes=None, implicit_runtime_waits=None,
                thread_joins=None, publication_waits=None, stage_attribution=None,
                physical_waits_attempted=1, physical_waits_completed=1, physical_waits_failed=0,
                physical_wait_wall_s=0.25,
                waits=[dict(call_id=7, event_id=3, kind="event_fence", completed=True, wall_s=0.25)],
            )
        record["pipeline_metrics"] = dict(
            version=1, attempt_identity=identity, pipeline_outcome="succeeded", cause=None,
            execution=execution, proof_clock="historical_entry", pre_trace_setup_s=2.0,
            trace_s=1.0, prove_total_s=4.0, prove_body_s=4.0, serialization_s=1.0,
            pipeline_total_s=10.0, timestamps=dict(
                t_pipeline_start=0.0, t_trace_start=2.0, t_trace_sealed=3.0,
                t_prove_entry=4.0, t_proof_return=8.0, t_pipeline_terminal=10.0),
        )
        return record

    def production_smoke(self, measurement="normal", ingress="pinned", program="public"):
        records = self.smoke(measurement)
        for record in records:
            record.update(program_mode=program, workload_identity="ef" * 32, input_sha256="12" * 32)
            record["ingress"].update(requested=ingress, selected="cpu" if record["route"] == "cpu" else ingress, emitter="SourceTracerBackend")
            passes = record["host_trace_work"]
            for entry in passes:
                name = entry["name"]
                entry["extent_elements"] = 256
                if entry["observed_elements"] is not None:
                    entry["observed_elements"] = 256
                if name in ("source_trace_emission", "source_adaptation_facts"):
                    entry["measurement"] = dict(status="verified_source_summary")
                    if ingress == "pinned" and name == "source_adaptation_facts":
                        entry["category"] = "canonical_emission_transient_fact"
                if ingress == "pinned" and name in ("witness_replay_words_and_digits", "witness_replay_bits"):
                    entry["name"] = "canonical_emission_bits" if name.endswith("bits") else "canonical_emission_words_and_digits"
                    entry["category"] = "canonical_emission"
                    entry["measurement"] = dict(status="verified_source_summary")
            if ingress == "pinned":
                record["pipeline_metrics"].update(proof_clock="split_entry", prove_total_s=None)
                for name, elements, written in (
                    ("residual_host_mirror_row_stores", 256, 256 * 88),
                    ("residual_host_mirror_zero_initialization", 256 if record["route"] == "cpu" else 0, 256 * 88 if record["route"] == "cpu" else 0),
                    ("residual_host_bits_arc_conversion", 256 if record["route"] == "cpu" else 0, 256 * 32 if record["route"] == "cpu" else 0),
                    ("second_fact_replay", 0, 0), ("materialized_cycle_facts_storage", 0, 0)):
                    passes.append(dict(name=name, category="residual_host_witness", observed_elements=elements,
                                       written_bytes=written, pass_executions=int(elements != 0), measurement=dict(status="verified_emission_path")))
                passes.append(dict(name="pageable_upload_encoding_and_copy", category="witness_dependent", observed_elements=0,
                                   pass_executions=0, measurement=dict(status="direct_pinned_destination")))
            record["pinned_ingress"] = None
            if ingress == "pinned" and record["route"] == "composed":
                record["pinned_ingress"] = dict(clock_origin="transport_entry", slots=2, slab_bytes=16 << 20,
                    host_mirror_capacity_bytes=256*88, host_mirror_write_bytes=256*88,
                    host_mirror_zero_init_bytes=0, host_mirror_copy_bytes=0,
                    first_fill_ns=1, first_submit_ns=2, last_fence_ns=5, trace_seal_ns=3,
                    fill_ns=1 if measurement == "accounting" else None,
                    fill_time_status="observed" if measurement == "accounting" else "requires-device-timing",
                    acquisition_ns=0, blocked_acquisition_ns=0,
                    slab_fence_wait_ns=0, worker_join_ns=0, slab_fence_waits=0, blocked_acquisitions=0,
                    first_reuse_fence_ns=None, last_reuse_fence_ns=None, blocked_submission_ns=0, unhidden_tail_ns=2, accepted_bytes=256*88, completed_bytes=256*88,
                    submitted_tiles=1, max_tile_rows=256, pageable_copy_bytes=0)
        return records

    def default_smoke(self):
        records = self.production_smoke("normal", "production-materialized", "public")
        for record in records:
            record.update(log_t=25, log_rows=25, geometry="fixed20")
            if record["route"] == "cpu":
                continue
            record["opening"] = "continuation"
            record["outcome"]["decisions"].update({stage: "Device" for stage in (
                "pcs", "whir_continuation", "bytecode_terminal", "bits_terminal")})
            for member in ("bytecode", "bits"):
                record[member + "_requests"] = [dict(step=step, epoch=record["outcome"]["outer_epoch"],
                    driver="Native", outcome="Completed", attempted="[kernel]", submitted="[kernel]", completed="[kernel]")
                    for step in ["Activate", "Construct", *(f"Round({r})" for r in range(25)), "Finish"]]
            record["pcs_requests"] = [dict(operation=op, epoch=record["outcome"]["commit_epoch"],
                driver="Native", outcome="Completed", attempted=["kernel"], submitted=["kernel"], completed=["kernel"])
                for op in ("DeviceCommit", "OpeningBridge", "ClosingBind { round: 0 }")]
        return records


    def receipts(self, records):
        path = self.root / "pipeline.jsonl"
        emitted = []
        for record in records:
            if record.get("kind") == "proof" and "pipeline_metrics" in record:
                terminal = dict(record, kind="pipeline_terminal")
                proof_fields = ("kind", "route", "pcs", "session", "proof", "log_t", "log_rows",
                                "geometry", "threads", "program_key", "proof_sha256", "verified", "expected_output_checked", "proof_bytes",
                                "pipeline_verify_s", "outcome", "qualification_cpu",
                                "timing", "stages", "device_timing", "proof_clock", "prove_s",
                                "composed_cell", "inner", "router_slots", "opening",
                                "bytecode_requests", "bits_requests", "pcs_requests")
                proof = {key: record[key] for key in proof_fields if key in record}
                proof["pipeline_attempt_identity"] = record["pipeline_metrics"]["attempt_identity"]
                for key in ("verified", "expected_output_checked", "proof_bytes", "proof_sha256", "pipeline_verify_s", "outcome", "qualification_cpu",
                            "timing", "stages", "device_timing", "proof_clock", "prove_s",
                            "composed_cell", "inner", "router_slots", "opening",
                                "bytecode_requests", "bits_requests", "pcs_requests"):
                    if key != "timing" or "trace_timing" not in record:
                        terminal.pop(key, None)
                emitted.extend([terminal, proof])
            else:
                emitted.append(record)
        path.write_text("".join(json.dumps(record) + "\n" for record in emitted))
        return path

    def smoke(self, measurement):
        records = []
        for identity, (route, proof) in enumerate(
                (("composed", 0), ("composed", 1)), start=1):
            record = self.pipeline(route, identity)
            record["proof"] = proof
            accounting = measurement == "accounting"
            record.update(cpu_time=accounting,
                          timing="stage,device,cpu" if accounting else "normal",
                          device_timing="per_proof" if accounting and route == "composed" else None)
            if accounting:
                record["stages"] = {"rv64i.spartan.outer": dict(
                    wall_s=4.0, self_s=4.0, busy_s=3.5, count=1)}
            else:
                record.update(host_cpu=None, stage_cpu=None, qualification_cpu=None,
                              device_accounting=None)
            if route == "composed":
                record["pipeline_metrics"]["execution"].update(
                    identity=identity, commit_epoch=2 * identity, outer_epoch=2 * identity + 1)
                record["outcome"].update(
                    identity=identity, commit_epoch=2 * identity, outer_epoch=2 * identity + 1)
            records.append(record)
        return records




    def test_pipeline_receipts_require_inclusive_clocks_raw_cpu_and_linked_native_execution(self):
        path = self.receipts([self.pipeline(), self.pipeline("composed", identity=2)])
        self.assertEqual(INVENTORY.pipeline_records(path), dict(proofs=2, status="passed"))
        fields = (
            ("pipeline_metrics", "version", 0),
            ("pipeline_metrics", "pipeline_outcome", "failed"),
            ("pipeline_metrics", "cause", "empty serializer"),
            ("pipeline_metrics", "pre_trace_setup_s", 0),
            ("pipeline_metrics", "trace_s", 0),
            ("pipeline_metrics", "prove_total_s", 0),
            ("pipeline_metrics", "serialization_s", 0),
            ("pipeline_metrics", "pipeline_total_s", 5),
            ("pipeline_metrics", "proof_clock", "split_entry"),
            ("pipeline_metrics", "attempt_identity", 0),
            ("ingress", "selected", "proof-only"),
            ("ingress", "emitter", "production_tracer"),
            ("ingress", "source_identity", 100),
            ("host_cpu", "pipeline", dict(status="unavailable", reason="clock failed")),
            ("host_cpu", "unattributed", dict(status="available", user_s=0, system_s=0, total_s=0)),
        )
        for parent, key, value in fields:
            record = self.pipeline()
            record[parent][key] = value
            with self.subTest(parent=parent, key=key), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))
        for key, value in (("verified", False), ("proof_bytes", 0), ("full_device", "qualified"),
                           ("full_device", True),
                           ("host_trace_work", []), ("pipeline_rss_peak", None),
                           ("pipeline_verify_s", 5), ("program_key", "wrong program")):
            record = self.pipeline()
            record[key] = value
            with self.subTest(key=key), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))

    def test_pipeline_receipts_reject_proof_only_duplicate_missing_and_mismatched_execution(self):
        proof_only = dict(kind="proof", route="cpu", prove_s=1.0)
        with self.assertRaises(SystemExit):
            INVENTORY.pipeline_records(self.receipts([proof_only]))
        for records in ([], [dict(kind="session")], [dict(kind="pipeline_failure")],
                        [self.pipeline(), dict(kind="pipeline_diagnostic_failure")],
                        [self.pipeline(), self.pipeline()]):
            with self.subTest(records=records), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts(records))
        for field, value in (("identity", 5), ("commit_epoch", 13), ("outer_epoch", None),
                             ("outcome", "Failed")):
            record = self.pipeline("composed")
            record["pipeline_metrics"]["execution"][field] = value
            with self.subTest(field=field), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))
    def test_pipeline_memory_member_preferences_link_to_terminal_execution(self):
        for route, requested, execution, decision in (
            ("cpu", "cpu", "cpu", None),
            ("composed", "cpu", "cpu", "Cpu(Selected)"),
            ("composed", "require", "device", "Device"),
            ("composed", "prefer", "cpu", "Cpu(CapabilityUnavailable)"),
            ("composed", "prefer", "device", "Device"),
        ):
            terminal, proof = [json.loads(line) for line in self.receipts([self.pipeline(route)]).read_text().splitlines()]
            for member in ("memory_bytecode", "memory_image"):
                terminal[member] = dict(requested=requested, execution=execution, decision=decision)
                proof[member] = requested
                if route == "composed":
                    proof["outcome"]["decisions"][member] = decision
            self.assertEqual(INVENTORY.pipeline_records(self.receipts([terminal, proof]))["proofs"], 1)
            for member in ("memory_bytecode", "memory_image"):
                for field, wrong in (
                    ("requested", "require" if requested == "cpu" else "cpu"),
                    ("execution", "device" if execution == "cpu" else "cpu"),
                    ("decision", "Cpu(OtherReason)" if decision is not None else "Device"),
                ):
                    candidate = copy.deepcopy(terminal)
                    candidate[member][field] = wrong
                    with self.subTest(route=route, requested=requested, member=member, field=field), self.assertRaises(SystemExit):
                        INVENTORY.pipeline_records(self.receipts([candidate, proof]))
                for wrong in (None, True, {}, terminal[member], "require" if requested == "cpu" else "cpu"):
                    candidate = copy.deepcopy(proof)
                    candidate[member] = wrong
                    with self.subTest(route=route, member=member, preference=wrong), self.assertRaises(SystemExit):
                        INVENTORY.pipeline_records(self.receipts([terminal, candidate]))
                candidate = copy.deepcopy(proof)
                del candidate[member]
                with self.subTest(route=route, missing=member), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([terminal, candidate]))
                if route == "composed":
                    candidate = copy.deepcopy(proof)
                    candidate["outcome"]["decisions"][member] = "Cpu(OtherReason)"
                    with self.subTest(member=member, forged_outcome=True), self.assertRaises(SystemExit):
                        INVENTORY.pipeline_records(self.receipts([terminal, candidate]))
            candidate = copy.deepcopy(proof)
            candidate["pipeline_metrics"] = copy.deepcopy(terminal["pipeline_metrics"])
            with self.subTest(route=route, protected="pipeline_metrics"), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([terminal, candidate]))
            terminal["trace_counters"] = dict(canonical_bytes_produced=1)
            candidate = copy.deepcopy(proof)
            candidate["trace_counters"] = copy.deepcopy(terminal["trace_counters"])
            with self.subTest(route=route, protected="trace_counters"), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([terminal, candidate]))

    def test_pipeline_accounting_rejects_nested_process_intervals_and_falsely_zero_raw_cpu(self):
        record = self.pipeline()
        record["stage_cpu"]["rv64i.spartan.outer/child"] = copy.deepcopy(record["stage_cpu"]["rv64i.spartan.outer"])
        with self.assertRaises(SystemExit):
            INVENTORY.pipeline_records(self.receipts([record]))
        for name in ("verification", "proof_digest"):
            for key, value in (
                ("raw_start", dict(user_sec=0, user_usec=0, system_sec=0, system_usec=0)),
                ("host_cpu", dict(status="available", user_s=0, system_s=0, total_s=0)),
                ("host_cpu", dict(status="unavailable", reason="clock failed")),
            ):
                record = self.pipeline()
                record["qualification_cpu"][name][key] = value
                with self.subTest(name=name, key=key), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([record]))
        for sample in (dict(status="unavailable", reason="clock failed"),
                       dict(user_sec=4, user_usec=1_000_000, system_sec=2, system_usec=0),
                       dict(user_sec=-1, user_usec=0, system_sec=2, system_usec=0)):
            record = self.pipeline()
            record["host_cpu"]["raw_terminal"] = sample
            with self.subTest(sample=sample), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))
        record = self.pipeline()
        for key in ("raw_proof_entry", "raw_proof_return", "raw_terminal"):
            record["host_cpu"][key] = record["host_cpu"]["raw_start"]
        for key in ("pipeline", "proof", "unattributed"):
            record["host_cpu"][key] = dict(status="available", user_s=0, system_s=0, total_s=0)
        record["stage_cpu"] = {}
        with self.assertRaises(SystemExit):
            INVENTORY.pipeline_records(self.receipts([record]))

    def test_pipeline_host_inventory_rejects_missing_reclassified_and_falsely_zero_passes(self):
        for index in range(len(self.pipeline()["host_trace_work"])):
            record = self.pipeline()
            del record["host_trace_work"][index]
            with self.subTest(index=index), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))
        for category in ("proof_size", "public_or_transcript", "trace_emission_exemption"):
            record = self.pipeline()
            record["host_trace_work"][5]["category"] = category
            with self.subTest(category=category), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))
        record = self.pipeline()
        record["host_trace_work"][1]["observed_elements"] = 0
        with self.assertRaises(SystemExit):
            INVENTORY.pipeline_records(self.receipts([record]))

    def test_pipeline_read_reply_exemption_rejects_changed_shapes_and_unlisted_readbacks(self):
        self.assertEqual(INVENTORY.pipeline_records(self.receipts([self.pipeline()]))["proofs"], 1)
        for key, value in (("name", "unbounded-read-replies"),
                           ("register_correlation_bytes", 1025), ("ram_packed_bytes", 129),
                           ("final_pairs_bytes", 65), ("unlisted_readback_bytes", 16)):
            record = self.pipeline()
            record["read_reply_exemption"][key] = value
            with self.subTest(key=key), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))
        for key in self.pipeline()["read_reply_exemption"]:
            record = self.pipeline()
            del record["read_reply_exemption"][key]
            with self.subTest(missing=key), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))

    def test_pipeline_requires_read_reply_exemption(self):
        record = self.pipeline()
        del record["read_reply_exemption"]
        with self.assertRaises(SystemExit):
            INVENTORY.pipeline_records(self.receipts([record]))

    def test_device_accounting_refuses_unfinished_duplicate_and_unobserved_success(self):
        fields = (
            ("version", 2), ("h2d_completed_bytes", 89), ("d2h_completed_bytes", 17),
            ("launches_completed", 0), ("launches_completed", 3), ("launches_accepted", 3),
            ("launch_attempts", 1), ("queries_failed", 2), ("physical_waits_attempted", 2),
            ("physical_waits_completed", 0), ("physical_waits_failed", 1),
            ("physical_wait_wall_s", 0), ("d2d_bytes", 0), ("control_argument_bytes", 0),
            ("stage_attribution", {}), ("payload_roles", {"witness": "scalar"}), ("waits", []),
        )
        for key, value in fields:
            record = self.pipeline("composed")
            record["device_accounting"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))
        for key, value in (("completed", None), ("wall_s", -1), ("call_id", -1)):
            record = self.pipeline("composed")
            record["device_accounting"]["waits"][0][key] = value
            with self.subTest(key=key), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))
        record = self.pipeline("composed")
        record["device_accounting"]["waits"] *= 2
        record["device_accounting"].update(physical_waits_attempted=2, physical_waits_completed=2,
                                           physical_wait_wall_s=0.5)
        with self.assertRaises(SystemExit):
            INVENTORY.pipeline_records(self.receipts([record]))

    def test_pipeline_terminal_is_emitted_once_and_requires_separate_verification_receipt(self):
        path = self.receipts([self.pipeline()])
        terminal, proof = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(terminal["kind"], "pipeline_terminal")
        for records in ([terminal], [proof], [terminal, terminal, proof],
                        [terminal, proof, proof], [terminal, dict(proof, pipeline_attempt_identity=2)],
                        [terminal, dict(proof, route="composed")]):
            with self.subTest(records=records), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts(records))

    def test_terminal_evidence_cannot_be_replaced_by_a_verified_proof(self):
        for instrumented in (False, True):
            original = self.pipeline()
            original["cpu_time"] = instrumented
            records = [json.loads(line) for line in self.receipts([original]).read_text().splitlines()]
            terminal, proof = records
            failed = copy.deepcopy(terminal)
            failed["pipeline_metrics"].update(pipeline_outcome="failed", cause="injected")
            restored = dict(proof, pipeline_metrics=terminal["pipeline_metrics"])
            with self.subTest(instrumented=instrumented), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([failed, restored]))
            for key in ("pipeline_metrics", "host_cpu", "stage_cpu", "pipeline_rss_peak",
                        "pipeline_device_peak", "ingress", "full_device", "read_reply_exemption",
                        "host_trace_work", "cpu_time"):
                override = dict(proof, **{key: terminal[key]})
                with self.subTest(instrumented=instrumented, key=key), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([terminal, override]))
            for key, value in (("route", "composed"), ("pcs", "whir-device"), ("log_t", 25),
                               ("log_rows", 25), ("geometry", "fixed20"), ("threads", 8),
                               ("session", 2), ("proof", 9), ("program_key", "ef" * 32)):
                with self.subTest(instrumented=instrumented, key=key), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([terminal, dict(proof, **{key: value})]))

    def test_fresh_attempts_cannot_reuse_execution_or_member_epochs(self):
        first, second = self.pipeline("composed"), self.pipeline("composed", identity=2)
        for field in ("identity", "commit_epoch", "outer_epoch"):
            candidate = copy.deepcopy(second)
            link = candidate["pipeline_metrics"]["execution"]
            link.update(identity=5, commit_epoch=21, outer_epoch=22)
            link[field] = first["pipeline_metrics"]["execution"][field]
            candidate["outcome"].update({key: value for key, value in link.items() if key != "kind"})
            with self.subTest(field=field), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([first, candidate]))
        second["pipeline_metrics"]["execution"].update(identity=5, commit_epoch=21, outer_epoch=22)
        second["outcome"].update(identity=5, commit_epoch=21, outer_epoch=22)
        self.assertEqual(INVENTORY.pipeline_records(self.receipts([first, second]))["proofs"], 2)
        restarted = self.pipeline("composed", identity=3)
        restarted["session"] = 1
        self.assertEqual(INVENTORY.pipeline_records(self.receipts([first, restarted]))["proofs"], 2)

    def test_each_proof_requires_verification_expected_output_and_valid_digest(self):
        for value in (None, True, "not a digest", "gg" * 32, "ab" * 31):
            record = self.pipeline()
            record["proof_sha256"] = value
            with self.subTest(value=value), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))
        for route in ("cpu", "composed"):
            second = self.pipeline(route, identity=2)
            second.update(proof_sha256="ef" * 32, proof_bytes=101)
            self.assertEqual(INVENTORY.pipeline_records(self.receipts([self.pipeline(), second]))["proofs"], 2)
            for key in ("verified", "expected_output_checked"):
                invalid = dict(second, **{key: False})
                with self.subTest(route=route, key=key), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([invalid]))
        other = self.pipeline(identity=2)
        other.update(program_key="ef" * 32, proof_sha256="aa" * 32)
        self.assertEqual(INVENTORY.pipeline_records(self.receipts([self.pipeline(), other]))["proofs"], 2)

    def test_successful_native_receipts_require_settled_runtime_accounting(self):
        for updates in (dict(h2d_completed_bytes=0), dict(d2h_completed_bytes=0),
                        dict(launch_attempts=3, launches_accepted=3, launches_completed=2)):
            record = self.pipeline("composed")
            record["device_accounting"].update(updates)
            with self.subTest(updates=updates), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([record]))
        for instrumented in (False, True):
            successful = self.pipeline("composed")
            successful["cpu_time"] = instrumented
            self.assertEqual(INVENTORY.pipeline_records(self.receipts([successful]))["status"], "passed")
            for key in ("reserved", "charged", "retiring", "pinned", "pool_used", "pool_reserved"):
                for value in (None, -1, True, "100", 1.5):
                    candidate = copy.deepcopy(successful)
                    candidate["pipeline_device_peak"][key] = value
                    with self.subTest(instrumented=instrumented, key=key, value=value), self.assertRaises(SystemExit):
                        INVENTORY.pipeline_records(self.receipts([candidate]))
                candidate = copy.deepcopy(successful)
                del candidate["pipeline_device_peak"][key]
                with self.subTest(instrumented=instrumented, missing=key), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([candidate]))
            candidate = copy.deepcopy(successful)
            candidate["pipeline_device_peak"] = {}
            with self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([candidate]))

    def test_pipeline_discovery_refuses_unexpected_nonignored_cases(self):
        for mode in ("pipeline-prover", *INVENTORY.HOSTED_REQUIRED):
            required = (INVENTORY.REQUIRED | INVENTORY.HOSTED_REQUIRED)[mode]
            suites = {}
            for binary, name in required | {("unexpected-binary", "unexpected-test")}:
                suites.setdefault(binary, {"testcases": {}})["testcases"][name] = {
                    "ignored": False, "filter-match": {"status": "matches"}}
            path = self.root / "extra-pipeline-test.json"
            path.write_text(json.dumps({"rust-suites": suites}))
            with self.subTest(mode=mode), self.assertRaises(SystemExit):
                INVENTORY.discover(path, required, ignored=False)

    def test_common_pipeline_measurements_accept_old_and_require_complete_new_receipts(self):
        for ingress in ("pinned", "production-materialized"):
            records = self.production_smoke("accounting", ingress)
            self.assertEqual(INVENTORY.pipeline_records(self.receipts(records))["proofs"], 2)
            for record in records:
                record.update(trace_timing=True, guest="production-loop", elf_sha256="ab" * 32,
                              source_caller_topology="local_pool_worker" if ingress == "pinned" and record["route"] != "cpu"
                              else "main_thread_with_global_pool")
                receipt = record["pipeline_metrics"]
                receipt["version"] = 2
                receipt["common_intervals"] = dict(
                    version=1, t_trace_log_start=2.1, t_trace_done=2.6,
                    t_adapter_replay_done=3.0, t_ready=4.0,
                    ready_kind="first_consumer" if record["route"] == "cpu" else "device",
                    ready_status="observed",
                    source_trace_wall_s=0.5, caller_exclusive_source_s=0.25,
                    sink_callbacks_s=0.65, trace_adapter_replay_wall_s=0.9,
                    residual_after_source_s=1.4, trace_to_ready_s=1.9,
                    proof_body_s=4.0, total_s=10.0,
                    overlap="source_workers_can_overlap_synchronous_sink_callbacks",
                    caller_exclusive_source_definition="source_started_to_source_done_minus_synchronous_sink_push_wall",
                    sink_callbacks_definition="synchronous_sink_push_and_finish_wall_including_replay_and_emission",
                )
                receipt["trace_counters"] = dict(
                    source_rows=250, rows_emitted=256, source_bytes_produced=20000,
                    source_instruction_visits=375, source_passes=1.5,
                    trace_passes=dict(source=1.5, adaptation=1.0, replay=1.0, validation=None),
                    adaptation_rows=256, fact_bytes_produced=22528,
                    replay_rows=256, canonical_bytes_produced=22528,
                    trace_passes_scope="source_instruction_visits_adaptation_rows_and_replay_rows",
                    validation_rows=None, validation_rows_status="not_observed_separately",
                    trace_h2d_accepted_bytes=0 if record["route"] == "cpu" else 80,
                    trace_h2d_completed_bytes=0 if record["route"] == "cpu" else 64,
                    h2d_scope="pipeline_start_to_ready",
                )
                for entry in record["host_trace_work"]:
                    if entry["name"] in {"source_trace_emission", "source_adaptation_facts"}:
                        entry.update(extent_elements=250, observed_elements=250,
                                     payload_extent_bytes=20000 if entry["name"] == "source_trace_emission" else 22000)
                    elif entry["name"] in {"witness_replay_words_and_digits", "canonical_emission_words_and_digits"}:
                        entry["payload_extent_bytes"] = 14336
                    elif entry["name"] in {"witness_replay_bits", "canonical_emission_bits"}:
                        entry["payload_extent_bytes"] = 8192
            self.assertEqual(INVENTORY.pipeline_records(self.receipts(records))["proofs"], 2)
            original = records[0]
            for group in ("common_intervals", "trace_counters"):
                for key in (None, *original["pipeline_metrics"][group]):
                    candidate = copy.deepcopy(original)
                    if key is None:
                        del candidate["pipeline_metrics"][group]
                    else:
                        del candidate["pipeline_metrics"][group][key]
                    with self.subTest(missing=(group, key)), self.assertRaises(SystemExit):
                        INVENTORY.pipeline_records(self.receipts([candidate]))
            for group, key, value in (
                ("common_intervals", "version", 0),
                ("common_intervals", "t_trace_done", 1.0),
                ("common_intervals", "source_trace_wall_s", 0.4),
                ("common_intervals", "caller_exclusive_source_s", 1.0),
                ("common_intervals", "sink_callbacks_s", 2.0),
                ("common_intervals", "ready_kind", "first_consumer"),
                ("common_intervals", "proof_body_s", 5.0),
                ("common_intervals", "total_s", 9.0),
                ("common_intervals", "overlap", "disjoint"),
                ("trace_counters", "source_rows", True),
                ("trace_counters", "rows_emitted", 255),
                ("trace_counters", "source_bytes_produced", 0),
                ("trace_counters", "fact_bytes_produced", 0),
                ("trace_counters", "fact_bytes_produced", 1),
                ("trace_counters", "fact_bytes_produced", 22527),
                ("trace_counters", "canonical_bytes_produced", 0),
                ("trace_counters", "canonical_bytes_produced", 1),
                ("trace_counters", "canonical_bytes_produced", 22529),
                ("trace_counters", "source_instruction_visits", 0),
                ("trace_counters", "source_passes", 2.0),
                ("trace_counters", "validation_rows", 0),
                ("trace_counters", "validation_rows_status", "observed"),
                ("trace_counters", "trace_h2d_completed_bytes", 81),
            ):
                candidate = copy.deepcopy(original)
                candidate["pipeline_metrics"][group][key] = value
                with self.subTest(invalid=(group, key)), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([candidate]))
            canonical_prefix = "canonical_emission" if ingress == "pinned" else "witness_replay"
            for name, key, value in (
                ("source_adaptation_facts", "extent_elements", 249),
                ("source_adaptation_facts", "payload_extent_bytes", 1),
                ("source_adaptation_facts", "payload_extent_bytes", 22001),
                (f"{canonical_prefix}_words_and_digits", "extent_elements", 255),
                (f"{canonical_prefix}_words_and_digits", "payload_extent_bytes", 1),
                (f"{canonical_prefix}_bits", "extent_elements", 255),
                (f"{canonical_prefix}_bits", "payload_extent_bytes", 8193),
            ):
                candidate = copy.deepcopy(original)
                entry = next(entry for entry in candidate["host_trace_work"] if entry["name"] == name)
                entry[key] = value
                with self.subTest(inventory=(name, key, value)), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([candidate]))
            for key, value in (("trace_timing", False), ("elf_sha256", "invalid"), ("guest", "fixture"),
                               ("source_caller_topology", "unknown"), ("source_caller_topology", "main_thread_with_global_pool" if ingress == "pinned" else "local_pool_worker")):
                candidate = copy.deepcopy(original)
                candidate[key] = value
                with self.subTest(identity=key), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([candidate]))
            candidate = copy.deepcopy(original)
            del candidate["source_caller_topology"]
            with self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([candidate]))
            for version in (0, 1):
                candidate = copy.deepcopy(original)
                candidate["pipeline_metrics"]["version"] = version
                with self.subTest(version=version), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([candidate]))

    def test_production_matrix_and_receipts_require_real_emitter_and_bounded_pinned_payload(self):
        for ingress in ("pinned", "production-materialized"):
            for program in ("public", "committed"):
                for measurement in ("normal", "accounting"):
                    records = self.production_smoke(measurement, ingress, program)
                    self.assertEqual(INVENTORY.pipeline_records(self.receipts(records), production=(measurement, ingress, program))["proofs"], 2)
        record = self.production_smoke()[0]
        self.assertEqual(record["route"], "composed")
        for key, value in (("slots", 3), ("slab_bytes", 8 << 20), ("accepted_bytes", 0), ("completed_bytes", 0),
                           ("host_mirror_write_bytes", 0), ("host_mirror_zero_init_bytes", 1), ("host_mirror_copy_bytes", 1),
                           ("pageable_copy_bytes", 1), ("max_tile_rows", (1 << 17) + 1), ("unhidden_tail_ns", 0)):
            candidate = copy.deepcopy(record)
            candidate["pinned_ingress"][key] = value
            with self.subTest(key=key), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([candidate]))
        for key in ("workload_identity", "input_sha256", "program_mode", "pinned_ingress"):
            candidate = copy.deepcopy(record)
            del candidate[key]
            with self.subTest(missing=key), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([candidate]))
        terminal, proof = [json.loads(line) for line in self.receipts([record]).read_text().splitlines()]
        for key in ("workload_identity", "input_sha256", "program_mode", "pinned_ingress"):
            duplicate = dict(proof, **{key: terminal[key]})
            with self.subTest(duplicate=key), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([terminal, duplicate]))

    def test_pinned_session_receipt_names_body_clock_and_preserves_historical_sessions(self):
        for ingress, clock in (("pinned", "split_entry"), ("production-materialized", "historical_entry")):
            records = self.production_smoke(ingress=ingress)
            for record in records:
                record.update(proof_clock=clock, prove_s=4.0)
            sessions, summaries = [], []
            for route, pcs in (("composed", "whir-device"),):
                session = dict(kind="session", route=route, pcs=pcs, log_t=8, geometry="terminating",
                               session=0, proof_clock=clock, cold_s=4.0, warm_samples_s=[4.0], warm_s=4.0,
                               prove_total_s=8.0 if clock == "historical_entry" else None)
                if clock == "split_entry":
                    session.update(prove_body_s=8.0, prove_total_unavailable="split_entry_body_clock")
                sessions.append(session)
                summaries.append(dict(kind="summary", route=route, pcs=pcs, log_t=8, geometry="terminating",
                                      proof_clock=clock, sessions=1, warm_median_of_sessions_s=4.0,
                                      warm_min_s=4.0, warm_max_s=4.0))
            emitted = records + sessions + summaries
            with self.subTest(ingress=ingress):
                path = self.receipts(emitted)
                self.assertEqual(INVENTORY.pipeline_records(path)["proofs"], 2)
                receipt = next(json.loads(line) for line in path.read_text().splitlines()
                               if json.loads(line)["kind"] == "session")
                self.assertEqual(receipt["proof_clock"], clock)
                if ingress == "pinned":
                    self.assertIsNone(receipt["prove_total_s"])
                    self.assertEqual(receipt["prove_body_s"], 8.0)
                else:
                    self.assertEqual(receipt["prove_total_s"], 8.0)
                for field, first, second in (("composed_cell", "full", "cpu-f2"),
                                              ("inner", "cpu", "device"),
                                              ("router_slots", "cpu", "device"),
                                              ("opening", "one-shot", "device")):
                    distinct_runs = copy.deepcopy([emitted[index] for index in (0, 1, 2, 3)])
                    extra = copy.deepcopy(distinct_runs)
                    for record in distinct_runs:
                        record[field] = first
                    for record in extra:
                        record[field] = second
                        if record["kind"] == "proof":
                            record["pipeline_metrics"]["attempt_identity"] += 10
                            record["ingress"]["source_identity"] += 10
                            for evidence in (record["pipeline_metrics"]["execution"], record["outcome"]):
                                for name in ("identity", "commit_epoch", "outer_epoch"):
                                    evidence[name] += 100
                    with self.subTest(run_field=field):
                        self.assertEqual(INVENTORY.pipeline_records(self.receipts(distinct_runs + extra))["proofs"], 4)
                for index, field, wrong in ((0, "proof_clock", "unknown"),
                                             (2, "proof_clock", "unknown"), (3, "proof_clock", "unknown"),
                                             (2, "prove_total_s", 8.0 if ingress == "pinned" else 0.0),
                                             (2, "cold_s", 1.0), (2, "warm_samples_s", [1.0]),
                                             (2, "warm_s", 1.0), (3, "warm_min_s", 1.0),
                                             (3, "sessions", 2)):
                    candidate = copy.deepcopy(emitted)
                    candidate[index][field] = wrong
                    with self.subTest(field=field, index=index), self.assertRaises(SystemExit):
                        INVENTORY.pipeline_records(self.receipts(candidate))
                if ingress == "pinned":
                    for field in ("prove_body_s", "prove_total_unavailable"):
                        candidate = copy.deepcopy(emitted)
                        del candidate[2][field]
                        with self.subTest(missing=field), self.assertRaises(SystemExit):
                            INVENTORY.pipeline_records(self.receipts(candidate))
                for index in (2, 3):
                    candidate = emitted[:index] + emitted[index + 1:]
                    with self.subTest(missing_record=index), self.assertRaises(SystemExit):
                        INVENTORY.pipeline_records(self.receipts(candidate))

    def test_two_tile_pinned_ingress_needs_no_slot_reuse_fence(self):
        for program in ("public", "committed"):
            for log_rows in (18, 19):
                record = self.production_smoke(program=program)[0]
                rows = 1 << log_rows
                record.update(log_t=log_rows, log_rows=log_rows)
                for entry in record["host_trace_work"]:
                    if entry.get("observed_elements") == 256:
                        entry["observed_elements"] = rows
                    if "extent_elements" in entry:
                        entry["extent_elements"] = rows
                    if entry.get("written_bytes"):
                        entry["written_bytes"] *= rows // 256
                receipt = record["pinned_ingress"]
                receipt.update(host_mirror_capacity_bytes=rows * 88, host_mirror_write_bytes=rows * 88,
                               accepted_bytes=rows * 88, completed_bytes=rows * 88,
                               submitted_tiles=rows // (1 << 17), max_tile_rows=1 << 17)
                with self.subTest(program=program, log_rows=log_rows):
                    if log_rows == 18:
                        self.assertEqual(receipt["submitted_tiles"], receipt["slots"])
                        self.assertEqual(INVENTORY.pipeline_records(self.receipts([record]))["proofs"], 1)
                    else:
                        with self.assertRaises(ValueError):
                            INVENTORY.check_production_ingress(record)
                        receipt.update(first_reuse_fence_ns=2, last_reuse_fence_ns=2)
                        INVENTORY.check_production_ingress(record)

    def test_pinned_fill_timing_follows_device_opt_in_independently_of_cpu_opt_in(self):
        for cpu_time, device_timing, fill_ns, status in (
            (False, None, None, "requires-device-timing"),
            (False, "per_proof", 7, "observed"),
            (True, None, None, "requires-device-timing"),
            (True, "per_proof", 11, "observed"),
        ):
            record = self.production_smoke("accounting" if cpu_time else "normal")[0]
            record["device_timing"] = device_timing
            record["pinned_ingress"].update(fill_ns=fill_ns, fill_time_status=status)
            path = self.receipts([record])
            with self.subTest(cpu_time=cpu_time, device_timing=device_timing):
                self.assertEqual(INVENTORY.pipeline_records(path), dict(proofs=1, status="passed"))

                emitted = [json.loads(line) for line in path.read_text().splitlines()]
                terminal, proof = emitted
                self.assertNotIn("device_timing", terminal)
                self.assertNotIn("pinned_ingress", proof)
                proof["device_timing"] = "per_proof" if device_timing is None else None
                with self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts(emitted))

    def test_pinned_fill_timing_rejects_malformed_status_and_value(self):
        for measurement, invalid_values in (
            ("normal", (0, 1, False, "1", 1.5)),
            ("accounting", (None, -1, True, "1", 1.5)),
        ):
            record = self.production_smoke(measurement)[0]
            for value in invalid_values:
                candidate = copy.deepcopy(record)
                candidate["pinned_ingress"]["fill_ns"] = value
                with self.subTest(measurement=measurement, fill_ns=value), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([candidate]))
            for status in (None, "", "unavailable", False, 1, [], {}):
                candidate = copy.deepcopy(record)
                candidate["pinned_ingress"]["fill_time_status"] = status
                with self.subTest(measurement=measurement, fill_time_status=status), self.assertRaises(SystemExit):
                    INVENTORY.pipeline_records(self.receipts([candidate]))
            candidate = copy.deepcopy(record)
            del candidate["pinned_ingress"]["fill_time_status"]
            with self.subTest(measurement=measurement, missing_status=True), self.assertRaises(SystemExit):
                INVENTORY.pipeline_records(self.receipts([candidate]))
