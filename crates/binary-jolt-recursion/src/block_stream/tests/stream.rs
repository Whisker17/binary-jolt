use super::*;

// keep: (a) recursive continuation preserves the program's public input under each child policy
#[test]
#[ignore = "builds two Node images and proves three counted Nodes"]
#[expect(clippy::print_stdout, reason = "the runner records Node geometry")]
fn program_with_public_input_verifies_recursive_root() {
    use crate::{
        guest::CensusGuestBuilder, provenance::sha256, recursion_union::Child as NodeChild,
        verify_root, RecursionPolicy, RootError, RootVerification,
    };
    use binary_jolt_verifier::admission::{AdmissionError, ContinuationPolicy};
    use std::{env, path::PathBuf};

    let temp = tempfile::tempdir().unwrap();
    let mut builder = CensusGuestBuilder {
        target: env::var_os("CARGO_TARGET_DIR").map_or_else(
            || temp.path().join("node"),
            |target| PathBuf::from(target).join("generic-driver"),
        ),
        build_runner: "/usr/bin/env".into(),
        llvm_objdump: env::var_os("LLVM_OBJDUMP").unwrap().into(),
    };
    let node_row = rows::node().unwrap();
    let node_admission = Admission::admit(DescriptorPolicy::release(), &node_row.encode()).unwrap();
    let policy = DescriptorPolicy::with_continuations(CHUNK_CAP);
    for mask in [19, 51, 63] {
        let configuration = Configuration::from_mask(mask).unwrap();
        let descriptor = if mask == 63 {
            rows::scoped_eth_block(configuration)
        } else {
            rows::continuation_advice_benchmark(configuration)
        }
        .unwrap()
        .encode();
        let guest = builder.build_for(RecursionPolicy::Experimental).unwrap();
        let image_sha256 = sha256(&guest.elf);
        let mut guest_image = Some(guest);
        let admission = Admission::admit(policy, &descriptor).unwrap();
        let mut guest = BlockGuest::with_public_input(8);
        let layout = MemoryLayout::try_new(&guest.memory).unwrap();
        guest.address(19, layout.input_start);
        guest.pad_to(1 << LOG_T);
        guest.observe_word(19, 0, 19);
        let mut request = guest.request(configuration, LOG_T, b"advised");
        request.public_input = 19_u64.to_le_bytes().to_vec();
        let proved = prove_program(
            request,
            &admission,
            &node_row,
            NodeGuest::Build(&mut || {
                guest_image
                    .take()
                    .ok_or_else(|| "image already loaded".into())
            }),
        )
        .unwrap();
        let first = &proved.chunks[0];
        let verification = RootVerification {
            chunk_context: first.context(),
            chunk_request: first.request(),
            base_descriptor: &descriptor,
            node_key: &proved.node_key,
            pin: &proved.base_pin,
        };
        let frame = &proved.root.frame;
        let verified = verify_root(
            &verification,
            frame,
            policy.continuation,
            RecursionPolicy::Experimental,
        )
        .unwrap();
        assert_eq!(verified.chunk_count, 2);
        #[cfg(feature = "test-utils")]
        if mask == 63 {
            use crate::continuation::{group::verify_requests_cached, KeyRoute, Request};
            use binary_jolt_verifier::join::{group::ContextKeys, union::NodeContext};

            let certified = Admission::admit(DescriptorPolicy::release(), &descriptor).unwrap();
            let chunk = Request::parse(first.request(), first.context()).unwrap();
            let receipt = verified.interval.receipt();
            let keys = NodeContext::from_bytes(&receipt.context).unwrap().keys();
            let checked = verify_requests_cached(
                &chunk,
                &[],
                ContextKeys::Node(&keys.node),
                &mut None,
                KeyRoute::Framed(&certified),
                |_| {},
            )
            .unwrap();
            assert_eq!(checked.receipt().context, receipt.context);
            assert!(matches!(
                verify_root(
                    &verification,
                    frame,
                    ContinuationPolicy::RequireCertified,
                    RecursionPolicy::default()
                ),
                Err(RootError::Disabled)
            ));
        }
        let child = NodeChild::parse(frame).unwrap();
        let (log_trace, log_ram) = child
            .with_node_using(
                &node_admission,
                |pp| pp,
                |node| {
                    let (_, log_trace, log_ram, _) =
                        advised_single_header(node.proof, node.preprocessing, node.statement)
                            .unwrap();
                    Ok((log_trace.get(), log_ram))
                },
            )
            .unwrap();
        println!(
            "mask={mask} image_sha256={image_sha256} expanded_rows={} padded_rows={} log_ram={log_ram} proof_bytes={}",
            proved.root.expanded_rows,
            1usize << log_trace,
            child.proof().len()
        );
        assert!(matches!(
            verify_root(
                &verification,
                frame,
                ContinuationPolicy::RequireCertified,
                RecursionPolicy::Experimental
            ),
            Err(RootError::BaseAdmission(
                AdmissionError::ContinuationNotCertified
            ))
        ));
        assert!(matches!(
            verify_root(
                &verification,
                frame,
                policy.continuation,
                RecursionPolicy::default()
            ),
            Err(RootError::Disabled)
        ));
        assert!(verify_root(
            &verification,
            frame,
            ContinuationPolicy::Experimental {
                chunk_cap: CHUNK_CAP - 1
            },
            RecursionPolicy::Experimental
        )
        .is_err());
    }
}

// keep: (a) overlapped block stream emits runner markers in execution order, matches CPU wire parity, and verifies FlatDecoded join
#[test]
fn block_stream_overlapped_markers_parity_and_join() {
    use serde_json::Value;

    let advice = 7_u64.to_le_bytes();
    let make_request = || {
        let mut guest = BlockGuest::new();
        let layout = MemoryLayout::try_new(&guest.memory).unwrap();
        guest.address(10, layout.untrusted_advice_start);
        guest.words.push(asm::ld(6, 10, 0));
        guest.pad_to((2 << LOG_T) + 2);
        guest.words.push(asm::add(7, 6, 6) | (1 << 25)); // mul x7, x6, x6
        guest.observe_register(7, 49);
        guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_T, &advice)
    };
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();

    let mut baseline = Vec::new();
    make_request()
        .prove_with_backend_wire(&admission, &CpuBackend, |timing, wire| {
            assert_eq!(timing.index, baseline.len());
            assert_eq!(timing.certificate_wire.is_some(), timing.index > 0);
            assert_eq!(timing.certificate_wait.is_some(), timing.index > 0);
            baseline.push((wire.proof.to_vec(), wire.certificate.map(ToOwned::to_owned)));
            Ok(())
        })
        .unwrap();
    assert_eq!(baseline.len(), 3);

    let mut observed = Vec::new();
    let mut markers = Vec::<Value>::new();
    make_request()
        .prove_with_backend_markers(
            &admission,
            &CpuBackend,
            "c3-test",
            "block_stream_3cut",
            "cpu_stream",
            |timing, wire| {
                assert_eq!(timing.index, observed.len());
                observed.push((wire.proof.to_vec(), wire.certificate.map(ToOwned::to_owned)));
                Ok(())
            },
            |row| {
                markers.push(row);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(observed, baseline);

    let receipts: Vec<&Value> = markers
        .iter()
        .filter(|r| r["kind"] == "exclusive_receipt")
        .collect();
    let ops: Vec<(&str, bool)> = receipts
        .iter()
        .map(|r| {
            (
                r["operation"].as_str().unwrap(),
                r["absent"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        ops,
        vec![
            ("continuation.seal", false),
            ("continuation.certificate.wait", true),
            ("continuation.block.publish.proof_wire", false),
            ("continuation.block.publish.verify", false),
            ("continuation.block.publish.certificate_wire", true),
            ("continuation.seal", false),
            ("continuation.certificate.wait", false),
            ("continuation.block.publish.proof_wire", false),
            ("continuation.block.publish.verify", false),
            ("continuation.block.publish.certificate_wire", false),
            ("continuation.seal", false),
            ("continuation.certificate.wait", false),
            ("continuation.block.publish.proof_wire", false),
            ("continuation.block.publish.verify", false),
            ("continuation.block.publish.certificate_wire", false),
            ("continuation.block.join", false),
        ]
    );
    let summary = markers.last().unwrap();
    assert_eq!(summary["kind"], "exclusive_summary");
    assert_eq!(summary["chunks"], 3);
    assert_eq!(summary["seams"], 2);
    assert_eq!(summary["released"], true);
    assert_eq!(summary["verified"], true);
    assert!((summary["join_forecast_ms"].as_f64().unwrap() - join_forecast_ms(3)).abs() < 1e-9);
    assert!(summary["covered_ns"].as_u64().unwrap() <= summary["wall_ns"].as_u64().unwrap());

    // All non-absent exclusive receipts must use actual pairwise-disjoint intervals
    // and independent seal limits rather than self-derived measurements.
    let mut intervals: Vec<(u64, u64, &str, u64)> = receipts
        .iter()
        .filter(|r| !r["absent"].as_bool().unwrap())
        .map(|r| {
            let start = r["start_ns"].as_u64().unwrap();
            let end = r["end_ns"].as_u64().unwrap();
            assert!(start <= end);
            assert_eq!(r["exclusive_ns"].as_u64().unwrap(), end - start);
            if r["operation"] == "continuation.seal" {
                assert!((r["predicted_ms"].as_f64().unwrap() - SEAL_FORECAST_MS).abs() < 1e-9);
                assert!((r["limit_ms"].as_f64().unwrap() - 2.0 * SEAL_FORECAST_MS).abs() < 1e-9);
            }
            (
                start,
                end,
                r["operation"].as_str().unwrap(),
                r["cut"].as_u64().unwrap(),
            )
        })
        .collect();
    intervals.sort_by_key(|&(start, end, _, _)| (start, end));
    for pair in intervals.windows(2) {
        assert!(
            pair[0].1 <= pair[1].0,
            "overlapping exclusive receipts: {:?} vs {:?}",
            pair[0],
            pair[1]
        );
    }
    for cut in [1_u64, 2_u64] {
        let seal_end = receipts
            .iter()
            .find(|r| r["cut"] == cut && r["operation"] == "continuation.seal")
            .unwrap()["end_ns"]
            .as_u64()
            .unwrap();
        let wait_start = receipts
            .iter()
            .find(|r| r["cut"] == cut && r["operation"] == "continuation.certificate.wait")
            .unwrap()["start_ns"]
            .as_u64()
            .unwrap();
        assert!(seal_end <= wait_start);
    }

    // Over-limit seal must trip the independent forecast gate.
    let mut ledger = RunnerMarkerLedger::new(RunnerMarkerSession::new(
        "c3-limit",
        "seal_gate",
        "cpu_stream",
        HashSuite::Sha3_256,
    ));
    let mut over_rows = Vec::new();
    let over_limit_ns = (2.0 * SEAL_FORECAST_MS * 1e6) as u64 + 1_000_000;
    ledger
        .record_chunk(
            ChunkIntervals {
                index: 0,
                role: Role::Single,
                seal_ns: 0..over_limit_ns,
                certificate_wait_ns: None,
                proof_wire_ns: over_limit_ns..(over_limit_ns + 1_000),
                proof_wire_bytes: 16,
                verify_ns: (over_limit_ns + 1_000)..(over_limit_ns + 2_000),
                certificate_wire_ns: None,
                certificate_wire_bytes: 0,
            },
            &mut |row| {
                over_rows.push(row);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(over_rows[0]["operation"], "continuation.seal");
    assert_eq!(over_rows[0]["within_forecast"], false);
    assert_eq!(over_rows[0]["verdict"], "fail");
}

// keep: (e) corrupting original proof, proof wire, certificate wire, decoded seam, or join input stops at the first failure without false completion
#[test]
fn block_stream_corruption_stops_at_first_failure() {
    use serde_json::Value;

    let make_request = || {
        let mut guest = BlockGuest::new();
        guest.pad_to((1 << LOG_T) + 2);
        guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised")
    };
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();

    let cases = [
        (
            TestFault::CorruptOriginalProof { chunk: 0 },
            "continuation.block.publish.proof_wire",
            false,
            0_u64,
        ),
        (
            TestFault::CorruptProofWire { chunk: 0 },
            "continuation.block.publish.proof_wire",
            false,
            0_u64,
        ),
        (
            TestFault::CorruptRedecodedProof { chunk: 0 },
            "continuation.block.publish.verify",
            false,
            0_u64,
        ),
        (
            TestFault::CorruptCertificateWire { chunk: 1 },
            "continuation.block.publish.certificate_wire",
            false,
            1_u64,
        ),
        (
            TestFault::CorruptDecodedSeam { seam: 0 },
            "continuation.block.join",
            true,
            2_u64,
        ),
        (
            TestFault::CorruptJoinInput { chunk: 1 },
            "continuation.block.join",
            true,
            2_u64,
        ),
    ];

    for (fault, expected_stage, expect_released, expect_published) in cases {
        let mut released = false;
        let mut markers = Vec::<Value>::new();
        let err = make_request()
            .prove_with_fault(
                &admission,
                &CpuBackend,
                |event| {
                    if matches!(event, StreamEvent::Released) {
                        released = true;
                    }
                    Ok(())
                },
                |row| {
                    markers.push(row);
                    Ok(())
                },
                fault,
            )
            .unwrap_err();
        assert!(!err.to_string().is_empty(), "missing error for {fault:?}");
        assert_eq!(released, expect_released, "released mismatch for {fault:?}");
        assert!(
            markers.iter().all(|r| r["kind"] != "exclusive_summary"),
            "false summary emitted for {fault:?}"
        );
        let failure = markers.last().unwrap();
        assert_eq!(failure["kind"], "runner_failure", "for {fault:?}");
        assert_eq!(failure["stage"], expected_stage, "for {fault:?}");
        assert_eq!(failure["released"], expect_released, "for {fault:?}");
        assert_eq!(failure["verified"], false, "for {fault:?}");
        assert_eq!(
            failure["published_chunks"], expect_published,
            "for {fault:?}"
        );
    }
}

// keep: (b) releasing chunks on a terminal batch keeps each predecessor receipt until its successor consumes it
#[test]
fn terminal_batch_release_preserves_predecessor_receipt_for_successor() {
    let mut guest = BlockGuest::new();
    guest.pad_to((1 << LOG_T) + 2);
    let request = guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised");
    let row = rows::continuation_advice_benchmark(request.configuration).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let mut checked = false;
    request
        .run_admitted(&admission, StreamPurpose::Recursive, |event| {
            let StreamEvent::Chunk(mut publication) = event else {
                return Ok(());
            };
            if !publication.last {
                return Ok(());
            }
            assert_eq!(publication.chunks.len(), 2);
            let _ = publication.encode_in_scope(0, 2, &row)?;
            publication.release_chunk(0);
            assert!(publication.chunks[0].receipt.is_some());
            assert!(publication.chunks[0].certificate.is_none());
            let _ = publication.encode_in_scope(1, 2, &row)?;
            publication.release_chunk(1);
            assert!(publication.chunks[0].receipt.is_none());
            assert!(publication.chunks[1].receipt.is_none());
            assert!(publication.chunks[1].certificate.is_none());
            checked = true;
            Ok(())
        })
        .unwrap();
    assert!(checked);
}

// keep: (a) the injected session handles each proof in a verified advised stream
#[test]
fn block_stream_uses_injected_proving_backend() {
    use binary_jolt_prover::{
        commitment::BitsCommitmentProver,
        error::BinaryJoltProverError,
        prover::{ProvingBackend, TraceRows},
    };
    use binary_jolt_verifier::{commitment::BitsCommitmentScheme, statement::CheckedInputs};
    use std::cell::Cell;

    struct Backend(Cell<usize>);

    impl ProvingBackend for Backend {
        type Oracle<S: BitsCommitmentProver> = S::DispatchState;
        type Resident = ();

        fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
            state
        }

        fn host_state<S: BitsCommitmentProver>(
            state: S::DispatchState,
        ) -> Result<S::DispatchState, S::DispatchState> {
            Ok(state)
        }

        fn ingress<'a, S: BitsCommitmentScheme>(
            &self,
            _: &CheckedInputs<'_, S>,
            rows: TraceRows<'a>,
        ) -> Result<TraceRows<'a>, BinaryJoltProverError> {
            self.0.update(|count| count + 1);
            Ok(rows)
        }
    }

    let mut guest = BlockGuest::new();
    guest.pad_to((1 << LOG_T) + 1);
    let configuration = RV64IM_ZICCLSM_XKECCAK;
    let row = rows::continuation_advice_benchmark(configuration).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let backend = Backend(Cell::default());
    guest
        .request(configuration, LOG_T, b"advised")
        .prove_with_backend(&admission, &backend)
        .unwrap();
    assert_eq!(backend.0.get(), 2);
}

// keep: (a) chunk and node backend selections report their expected execution routes
#[test]
fn chunk_and_node_backend_routes_match_selection() {
    #[cfg(feature = "cuda-plan")]
    use crate::GpuNodeProver;
    use crate::{ChunkBackend, CpuNodeProver, NodeProver};

    assert_eq!(ChunkBackend::default(), ChunkBackend::Cpu);
    assert_eq!(ChunkBackend::Cpu.route(), "cpu_stream");
    assert_eq!(CpuNodeProver.route(), "cpu");
    #[cfg(feature = "cuda-plan")]
    {
        assert_eq!(ChunkBackend::cuda(0).route(), "strict_release_cuda");
        assert_eq!(
            ChunkBackend::Cuda {
                ordinal: 0,
                retain_scout: true,
            }
            .route(),
            "strict_release_cuda"
        );
        assert_eq!(GpuNodeProver::default().route(), "strict_node_cuda");
    }
}

#[cfg(feature = "cuda-plan")]
fn cuda_two_chunk_request(advice: &[u8]) -> ProgramRequest<'_> {
    const LOG_CUDA_T: u8 = 8;
    let mut guest = BlockGuest::new();
    let layout = MemoryLayout::try_new(&guest.memory).unwrap();
    guest.address(10, layout.untrusted_advice_start);
    guest.words.push(asm::ld(6, 10, 0));
    guest.pad_to((1 << LOG_CUDA_T) + 2);
    guest.observe_register(6, 7);
    guest.request(RV64IM_ALL_XBIGINT, LOG_CUDA_T, advice)
}

// keep: (e) refuse a bad horizon or missing recursive opt-in before building the guest
#[cfg(feature = "cuda-plan")]
#[test]
fn cuda_chunks_refuse_horizon_mismatch_and_missing_recursive_opt_in() {
    use crate::{prove_program_with_backends, ChunkBackend, ChunkSource, GpuNodeProver};
    use binary_jolt_verifier::admission::AdmissionError;

    let advice = 7_u64.to_le_bytes();
    let node_row = rows::node().unwrap();
    let production_row = rows::scoped_eth_block(RV64IM_ALL_XBIGINT).unwrap();

    let refuse = |source, admission: &Admission| {
        prove_program_with_backends(
            source,
            ChunkBackend::cuda(0),
            admission,
            &node_row,
            NodeGuest::Build(&mut || panic!("must refuse before guest build")),
            GpuNodeProver::default(),
            |_| panic!("must not publish a chunk before refusal"),
        )
        .err()
        .unwrap()
    };

    let capped_admission = Admission::admit(
        DescriptorPolicy::with_continuations(2),
        &production_row.encode(),
    )
    .unwrap();
    let mut over_cap = cuda_two_chunk_request(&advice);
    over_cap.chunk_cap = 3;
    assert_eq!(
        refuse(ChunkSource::Stream(over_cap), &capped_admission).downcast_ref::<AdmissionError>(),
        Some(&AdmissionError::ChunkCapExceeded { cap: 3, limit: 2 })
    );

    let release_admission =
        Admission::admit(DescriptorPolicy::release(), &production_row.encode()).unwrap();
    assert_eq!(
        refuse(
            ChunkSource::Stream(cuda_two_chunk_request(&advice)),
            &release_admission
        )
        .downcast_ref::<AdmissionError>(),
        Some(&AdmissionError::ContinuationNotCertified)
    );
}

// keep: (e) strict CUDA refuses invalid sources, rows, chunk counts and missing devices
#[cfg(all(feature = "cuda-plan", not(feature = "cuda")))]
#[test]
fn cuda_chunks_refuse_uncertified_and_missing_device_without_cpu_fallback() {
    use crate::{
        block_stream::cuda::run_strict_release_stream, prove_program_with_backends, ChunkBackend,
        ChunkSource, CudaChunkError, GpuNodeProver,
    };
    use binary_jolt_cuda::GpuError;
    use binary_jolt_verifier::admission::AdmissionError;

    const LOG_CUDA_T: u8 = 8;
    let advice = 7_u64.to_le_bytes();
    let node_row = rows::node().unwrap();
    let refuse = |source, admission: &Admission| {
        prove_program_with_backends(
            source,
            ChunkBackend::cuda(0),
            admission,
            &node_row,
            NodeGuest::Build(&mut || panic!("must refuse before guest build")),
            GpuNodeProver::default(),
            |_| panic!("must not publish a chunk"),
        )
        .err()
        .unwrap()
    };

    let benchmark_row = rows::continuation_advice_benchmark(MIXED).unwrap();
    let benchmark_admission =
        Admission::admit(DescriptorPolicy::experimental(), &benchmark_row.encode()).unwrap();
    assert!(refuse(
        ChunkSource::Stream(BlockGuest::new().request(MIXED, LOG_CUDA_T, &advice)),
        &benchmark_admission,
    )
    .downcast_ref::<AdmissionError>()
    .is_some());

    let production_row = rows::scoped_eth_block(RV64IM_ALL_XBIGINT).unwrap();
    let admission = Admission::admit(
        DescriptorPolicy::with_continuations(CHUNK_CAP),
        &production_row.encode(),
    )
    .unwrap();
    let layout = MemoryLayout::default();
    let mut replay_request = cuda_two_chunk_request(&advice);
    replay_request.replay_cuts = Some((&layout, &[]));
    assert_eq!(
        refuse(ChunkSource::Stream(replay_request), &admission).downcast_ref::<CudaChunkError>(),
        Some(&CudaChunkError::UnsupportedSource("replay cuts"))
    );

    #[cfg(feature = "test-utils")]
    {
        use crate::ChunkProfile;
        use binary_jolt_prover::continuation::{
            capacity::CapacityProfile, DeclarationRule, RunProfile,
        };

        let capacities = CapacityProfile::default();
        let profile = ChunkProfile {
            run: RunProfile::resolve(&production_row, LOG_CUDA_T, Some(capacities)).unwrap(),
            declaration: DeclarationRule::Trial,
            trial: Default::default(),
        };
        assert_eq!(
            refuse(
                ChunkSource::Profiled(cuda_two_chunk_request(&advice), &profile),
                &admission,
            )
            .downcast_ref::<CudaChunkError>(),
            Some(&CudaChunkError::UnsupportedSource("profiled streams"))
        );
    }

    let single_error = run_strict_release_stream(
        0,
        false,
        BlockGuest::new().request(RV64IM_ALL_XBIGINT, LOG_CUDA_T, &advice),
        &admission,
        StreamPurpose::Recursive,
        |_| panic!("must not publish a single chunk"),
    )
    .unwrap_err();
    assert_eq!(
        single_error.downcast_ref::<PlanError>(),
        Some(&PlanError::Chunks(1))
    );

    let missing_device = run_strict_release_stream(
        0,
        false,
        cuda_two_chunk_request(&advice),
        &admission,
        StreamPurpose::Recursive,
        |_| panic!("must not fall back to CPU chunk proving"),
    )
    .unwrap_err();
    assert!(matches!(
        missing_device.downcast_ref::<GpuError>(),
        Some(GpuError::NoDevice(_))
    ));

    // Straddle and binary families pass strict release planning and reach device setup.
    let mut mixed = BlockGuest::new();
    let mixed_layout = MemoryLayout::try_new(&mixed.memory).unwrap();
    mixed.address(10, mixed_layout.untrusted_advice_start);
    mixed.address(18, DATA + 512);
    mixed.words.extend([
        asm::ld(6, 10, 0),
        asm::sd(18, 6, 7),
        asm::sll(7, 6, 6) | (0b101 << 25),
    ]);
    mixed.pad_to((1 << LOG_CUDA_T) + 2);
    mixed.observe_register(7, 21);
    let mixed_missing = run_strict_release_stream(
        0,
        true,
        mixed.request(RV64IM_ALL_XBIGINT, LOG_CUDA_T, &advice),
        &admission,
        StreamPurpose::Recursive,
        |_| panic!("must not fall back to CPU chunk proving"),
    )
    .unwrap_err();
    assert!(matches!(
        mixed_missing.downcast_ref::<GpuError>(),
        Some(GpuError::NoDevice(_))
    ));
}

// keep: (a) strict CUDA chunks and nodes run in order and match the CPU root
#[cfg(all(feature = "cuda", feature = "test-utils"))]
#[test]
#[ignore = "builds the node guest and proves chunks and nodes on CUDA"]
fn cuda_chunks_and_nodes_match_cpu_root() {
    use crate::{
        block_stream::cuda::CHECK_EXECUTIONS,
        guest::{CensusGuestBuilder, GuestImage},
        prove_program_with_backends, verify_root, ChunkBackend, ChunkSource, CpuNodeProver,
        GpuNodeProver, ProofEvent, RecursionPolicy, RootVerification,
    };
    use std::{env, path::PathBuf};

    let temp = tempfile::tempdir().unwrap();
    let builder = CensusGuestBuilder {
        target: env::var_os("CARGO_TARGET_DIR").map_or_else(
            || temp.path().join("node"),
            |target| PathBuf::from(target).join("cuda-tree-chunks"),
        ),
        build_runner: "/usr/bin/env".into(),
        llvm_objdump: env::var_os("LLVM_OBJDUMP").unwrap().into(),
    };
    let guest = builder.build_capped(CHUNK_CAP).unwrap();
    let mut gpu_image = Some(GuestImage {
        elf: guest.elf.clone(),
        traps: guest.traps.clone(),
    });
    let mut cpu_image = Some(guest);

    let advice = 7_u64.to_le_bytes();
    let row = rows::scoped_eth_block(RV64IM_ALL_XBIGINT).unwrap();
    let descriptor = row.encode();
    let policy = DescriptorPolicy::with_continuations(CHUNK_CAP);
    let admission = Admission::admit(policy, &descriptor).unwrap();
    let node_row = rows::node().unwrap();

    let mut gpu_chunk_routes = Vec::new();
    let mut gpu_node_routes = Vec::new();
    let mut gpu_tree_nodes = Vec::new();
    let mut gpu_failed_attempts = 0_usize;
    let mut released = false;
    let mut root_verified = false;
    CHECK_EXECUTIONS.set(Some(|executions| {
        assert_eq!(executions.len(), 2);
        for (cut, execution) in executions.iter().enumerate() {
            assert_eq!(execution.cut, Some(u32::try_from(cut).unwrap()));
            assert!(execution.complete());
        }
    }));
    let gpu = prove_program_with_backends(
        ChunkSource::Stream(cuda_two_chunk_request(&advice)),
        ChunkBackend::cuda(0),
        &admission,
        &node_row,
        NodeGuest::Build(&mut || {
            gpu_image
                .take()
                .ok_or_else(|| "image already loaded".into())
        }),
        GpuNodeProver::default(),
        |event| {
            match event {
                ProofEvent::Chunk { index, route, .. } => {
                    assert!(!released);
                    assert_eq!(index, gpu_chunk_routes.len());
                    assert_eq!(route, "strict_release_cuda");
                    gpu_chunk_routes.push(route);
                }
                ProofEvent::BaseStreamReleased => {
                    assert_eq!(gpu_node_routes, [] as [((usize, usize), &str); 0]);
                    assert_eq!(gpu_tree_nodes, [] as [(usize, usize); 0]);
                    released = true;
                }
                ProofEvent::NodeAttempt(attempt) => {
                    assert!(released);
                    if let Some(phase) = attempt.failed_phase {
                        gpu_failed_attempts += 1;
                        assert!(
                            attempt.overflow
                                && !attempt.retry
                                && attempt.interval.len() >= 2
                                && matches!(phase, "pack" | "prepare")
                                && attempt.route.is_none(),
                            "unexpected GPU node failure: interval={:?}, retry={}, phase={phase}, \
                             overflow={}, route={:?}, advice_bytes={:?}, expanded_rows={:?}, \
                             error={:?}",
                            attempt.interval,
                            attempt.retry,
                            attempt.overflow,
                            attempt.route,
                            attempt.advice_bytes,
                            attempt.expanded_rows,
                            attempt.error
                        );
                    } else {
                        assert!(
                            attempt.error.is_none(),
                            "GPU node attempt recorded error without failed_phase: {:?}",
                            attempt.error
                        );
                        let route = attempt.route.unwrap();
                        assert_eq!(route, "strict_node_cuda");
                        gpu_node_routes
                            .push(((attempt.interval.start, attempt.interval.end), route));
                    }
                }
                ProofEvent::Node { interval, .. } => {
                    assert!(released);
                    assert_eq!(
                        gpu_node_routes.last().copied(),
                        Some((interval, "strict_node_cuda"))
                    );
                    gpu_tree_nodes.push(interval);
                }
                ProofEvent::RootVerified { .. } => root_verified = true,
            }
            Ok(())
        },
    )
    .unwrap();
    assert!(CHECK_EXECUTIONS.take().is_none());
    assert_eq!(
        gpu_chunk_routes,
        vec!["strict_release_cuda", "strict_release_cuda"]
    );
    assert!(released);
    assert_eq!(
        gpu_failed_attempts, 0,
        "two-chunk fixture must fit in one base node without budget overflow"
    );
    assert_eq!(gpu_tree_nodes, vec![(0, 2)]);
    assert_eq!(gpu_node_routes, vec![((0, 2), "strict_node_cuda")]);
    assert!(root_verified);

    let mut cpu_chunk_routes = Vec::new();
    let mut cpu_node_routes = Vec::new();
    let mut cpu_tree_nodes = Vec::new();
    CHECK_EXECUTIONS.set(Some(|_| panic!("CPU proving opened a CUDA chunk session")));
    let cpu = prove_program_with_backends(
        ChunkSource::Stream(cuda_two_chunk_request(&advice)),
        ChunkBackend::Cpu,
        &admission,
        &node_row,
        NodeGuest::Build(&mut || {
            cpu_image
                .take()
                .ok_or_else(|| "image already loaded".into())
        }),
        CpuNodeProver,
        |event| {
            match event {
                ProofEvent::Chunk { index, route, .. } => {
                    assert_eq!(index, cpu_chunk_routes.len());
                    assert_eq!(route, "cpu_stream");
                    cpu_chunk_routes.push(route);
                }
                ProofEvent::NodeAttempt(attempt) => {
                    assert!(
                        attempt.failed_phase.is_none() && attempt.error.is_none(),
                        "unexpected CPU node failure: interval={:?}, retry={}, phase={:?}, \
                         overflow={}, route={:?}, advice_bytes={:?}, expanded_rows={:?}, \
                         error={:?}",
                        attempt.interval,
                        attempt.retry,
                        attempt.failed_phase,
                        attempt.overflow,
                        attempt.route,
                        attempt.advice_bytes,
                        attempt.expanded_rows,
                        attempt.error
                    );
                    let route = attempt.route.unwrap();
                    assert_eq!(route, "cpu");
                    cpu_node_routes.push(((attempt.interval.start, attempt.interval.end), route));
                }
                ProofEvent::Node { interval, .. } => {
                    assert_eq!(cpu_node_routes.last().copied(), Some((interval, "cpu")));
                    cpu_tree_nodes.push(interval);
                }
                ProofEvent::BaseStreamReleased | ProofEvent::RootVerified { .. } => {}
            }
            Ok(())
        },
    )
    .unwrap();
    assert!(CHECK_EXECUTIONS.take().is_some());
    assert_eq!(cpu_chunk_routes, vec!["cpu_stream", "cpu_stream"]);
    assert_eq!(cpu_tree_nodes, gpu_tree_nodes);
    assert_eq!(cpu_node_routes, vec![((0, 2), "cpu")]);
    assert_eq!(gpu.chunks.len(), cpu.chunks.len());
    for (g, c) in gpu.chunks.iter().zip(&cpu.chunks) {
        assert_eq!(g.context(), c.context());
        assert_eq!(g.request(), c.request());
    }
    assert_eq!(gpu.root.frame, cpu.root.frame);
    assert_eq!(gpu.node_key, cpu.node_key);
    assert_eq!(gpu.base_pin, cpu.base_pin);

    let first = &gpu.chunks[0];
    let verified = verify_root(
        &RootVerification {
            chunk_context: first.context(),
            chunk_request: first.request(),
            base_descriptor: &descriptor,
            node_key: &gpu.node_key,
            pin: &gpu.base_pin,
        },
        &gpu.root.frame,
        policy.continuation,
        RecursionPolicy::Experimental,
    )
    .unwrap();
    assert_eq!(verified.chunk_count, 2);
}
