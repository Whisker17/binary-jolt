use super::*;

#[cfg(not(feature = "cuda"))]
fn strict_session_shape() -> Shape {
    let (statement, prep, witness, _) = fixture(Configuration::RV64I, SESSION_LOG_T);
    let checked = CheckedInputs::of_statement(
        &prep,
        &statement,
        witness.trace_exponent().unwrap(),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .unwrap();
    rv64i_shape(&prep, &checked)
}

// keep: (a) strict RV64I sessions refuse extensions even when their tables are empty.
#[cfg(not(feature = "cuda"))]
#[test]
fn unsupported_proofs_stop_before_ingress() {
    use crate::capability::tests::assert_ingress_refused;

    let shape = strict_session_shape();
    let backend = CudaBackend::emulated(&shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let base = Configuration::RV64I;
    for configuration in [
        base.with(Addon::Xkeccak),
        base.with(Addon::M).with(Addon::Xbigint),
        base.with(Addon::Zbc),
    ] {
        let (statement, preprocessing, witness, _) = fixture(configuration, SESSION_LOG_T);
        let expected = CapabilityMiss::Configuration { configuration };
        assert_ingress_refused(&session, &preprocessing, &statement, &witness, expected);
        let partial = bare_shape();
        let other = CudaBackend::emulated(&partial).unwrap();
        let other = other.session(&partial).unwrap();
        if configuration.xkeccak() {
            assert_eq!(
                prove(&preprocessing, &statement, &witness, &other),
                prove(&preprocessing, &statement, &witness, &CpuBackend),
            );
        } else {
            assert_ingress_refused(&other, &preprocessing, &statement, &witness, expected);
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub(super) fn check_single_advice(configuration: Configuration) -> Result<(), Box<dyn StdError>> {
    use binary_jolt_arith::{integer::MOpcode, ROW_WORDS};
    use binary_jolt_prover::prover::{
        backend::AdviceReductionRequest, prove_with_untrusted_advice_in,
    };
    use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
    use binary_jolt_verifier::advice::{AdvicePolicy, AdviceRegion};
    use binary_jolt_verifier::program::MachineConfig;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use common::jolt_device::{MemoryConfig, MemoryLayout};
    use std::{iter, mem};

    let (mut statement, plain, witness, _) = fixture(configuration, SESSION_LOG_T);
    // Reuse the counting loop's input word as advice at the same RAM address.
    let bytes = mem::take(&mut statement.device.inputs);
    let memory = &mut statement.device.memory_layout;
    *memory = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 0,
        max_untrusted_advice_size: memory.max_input_size,
        max_trusted_advice_size: 0,
        max_output_size: memory.max_output_size,
        stack_size: memory.stack_size,
        heap_size: memory.heap_size,
        program_size: Some(memory.program_size),
    })?;
    let row = rows::advice_fixture(configuration)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let bytecode = Arc::clone(plain.shared_bytecode().bytecode());
    let machine = MachineConfig {
        program: ProgramMode::Committed,
        ..Default::default()
    };
    let prep = ProverPreprocessing::<WhirBits>::admitted(
        bytecode,
        plain.image(),
        machine,
        (),
        &admission,
        plain.program().metadata().entry_pc,
    )?;
    let log_ram = u8::try_from(witness.layout().log_K_ram())?;
    let checked = if configuration.m() {
        CheckedInputs::of_integer_header(
            &prep,
            &statement,
            witness.trace_exponent()?,
            log_ram,
            &[0],
            witness.final_pc(),
            &[0; MOpcode::ALL.len()],
        )?
    } else {
        CheckedInputs::of_untrusted_advice_header(
            &prep,
            &statement,
            witness.trace_exponent()?,
            log_ram,
            &[],
            witness.final_pc(),
        )?
    };
    let miss = CapabilityMiss::Stage { stage: "advice" };
    assert!(
        matches!(try_single_shape(&prep, &checked), Err(Rv64iPlanError::Capability(e)) if e == miss)
    );
    let prove = |session: &CudaSession<'_>| {
        prove_with_untrusted_advice_in(
            &prep,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
            session,
            &bytes,
            SourcePreparation::Cpu,
        )
    };
    let shape = try_single_shape(&plain, &checked)?;
    let backend = CudaBackend::emulated(&shape)?;
    let strict = backend.session(&shape)?;
    let error = prove(&strict)
        .err()
        .ok_or("strict session accepted advice")?;
    let cause = iter::successors(Some(&error as &dyn StdError), |&e| e.source())
        .find_map(|e| e.downcast_ref::<CapabilityMiss>());
    assert_eq!(
        cause,
        Some(&CapabilityMiss::Stage {
            stage: "advice.commit"
        }),
        "{error:?}"
    );
    assert_eq!(strict.device_work(), DeviceWork::default());
    assert_eq!(strict.memory_fallbacks(), MemoryWork::default());

    let partial = bare_shape();
    let other = CudaBackend::emulated(&partial)?;
    let session = other.session(&partial)?;
    let proof = prove(&session)?;
    verify_proof(VerifyRequest::bytes(
        prep.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single(AdvicePolicy::Require),
    ))?;

    // Component calls can pass a host oracle directly, bypassing trace ingress.
    let region = AdviceRegion::new(&statement.device.memory_layout, bytes.len() as u64)?;
    let rows = Arc::from(vec![[0; ROW_WORDS]; 1 << region.geometry().log_rows]);
    let mut transcript: BinaryJoltTranscript = region.commit_session()?;
    let refused = |result: Option<BinaryJoltProverError>, stage| {
        assert!(matches!(result, Some(BinaryJoltProverError::Device(e))
            if e.downcast_ref() == Some(&CapabilityMiss::Stage { stage })));
    };
    refused(
        strict.commit_advice(region, &rows, &mut transcript).err(),
        "advice.commit",
    );
    let (_, host) = session.commit_advice(region, &rows, &mut transcript)?;
    let address = vec![F128::zero(); checked.log_K_ram()];
    let bit = [F128::zero(); 6];
    let request = || AdviceReductionRequest {
        region,
        rows: &rows,
        address: &address,
        bit: &bit,
    };
    refused(
        strict
            .reduce_advice(&host, request(), &mut transcript)
            .err(),
        "advice.reduce",
    );
    let (_, claim) = session.reduce_advice(&host, request(), &mut transcript)?;
    refused(
        strict
            .open_advice(host, &claim.opening(), &mut transcript)
            .err(),
        "advice.open",
    );
    Ok(())
}

// keep: (b) only the single-chunk RV64I plan refuses an otherwise supported continuation.
#[cfg(not(feature = "cuda"))]
#[test]
fn continuation_admission_depends_on_session_shape() {
    use crate::capability::tests::assert_ingress_refused;

    let shape = strict_session_shape();
    let backend = CudaBackend::emulated(&shape).unwrap();
    let strict = backend.session(&shape).unwrap();
    let partial = bare_shape();
    let other = CudaBackend::emulated(&partial).unwrap();
    let session = other.session(&partial).unwrap();
    let (preprocessing, chunks) = continuation();
    for chunk in chunks {
        assert_ingress_refused(
            &strict,
            &preprocessing,
            &chunk.statement,
            &chunk.witness,
            CapabilityMiss::Continuation,
        );
        assert_eq!(
            prove(&preprocessing, &chunk.statement, &chunk.witness, &session),
            prove(
                &preprocessing,
                &chunk.statement,
                &chunk.witness,
                &CpuBackend
            ),
        );
    }
}

/// Proves each chunk on the CPU and through its own session of one backend
/// whose shape holds the first chunk, and requires equal bytes and every
/// override on the device.
#[cfg(feature = "cuda")]
fn sessions_match_cpu(
    preprocessing: &ProverPreprocessing<WhirBits>,
    chunks: &[(&Statement, &BinaryJoltWitness)],
    resident: bool,
) {
    let (first, witness) = chunks[0];
    let mut shape = session_shape(preprocessing, first, witness);
    if resident {
        shape
            .expand(ExpandCapacity::for_continuation_fixture(
                witness.trace_exponent().unwrap().get().into(),
                witness.layout().configuration().zicclsm(),
                witness.bytecode().rows().len(),
            ))
            .unwrap();
    }
    let backend = CudaBackend::new(0, &shape).unwrap();
    for &(statement, witness) in chunks {
        let cpu = prove(preprocessing, statement, witness, &CpuBackend);
        let session: CudaSession<'_> = backend.session(&shape).unwrap();
        let device = prove(preprocessing, statement, witness, &session);
        assert_eq!(device, cpu, "log T {:?}", witness.trace_exponent().unwrap());
        let all = DeviceWork {
            ingress: 1,
            commits: 1,
            openings: 1,
            outer: 1,
        };
        assert_eq!(session.device_work(), all);
        assert_eq!(session.expansions(), usize::from(resident));
        assert_eq!(session.resident_outer_runs(), usize::from(resident));
    }
}

// keep: (a) sessions match CPU bytes for supported configurations and refuse the others before device work
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn session_proofs_match_cpu_bytes() {
    use binary_jolt_verifier::admission::DescriptorPolicy;
    use binary_jolt_verifier::admission::{descriptor::rows, Admission};
    use binary_jolt_verifier::program::{Isa, MachineConfig};
    for cfg in configurations() {
        let (st, prep, wit, _) = fixture(cfg, SESSION_LOG_T);
        let expected = if cfg.xgf128() || cfg.xbigint() {
            CapabilityMiss::Configuration { configuration: cfg }
        } else if cfg.zicclsm() {
            CapabilityMiss::ZicclsmControl { configuration: cfg }
        } else {
            sessions_match_cpu(&prep, &[(&st, &wit)], false);
            continue;
        };
        let check_refusal = |preprocessing| {
            let shape = session_shape(preprocessing, &st, &wit);
            assert_session_refused(preprocessing, &st, &wit, &shape, expected);
        };
        check_refusal(&prep);
        if cfg == Configuration::from_mask(63).unwrap() {
            let r = rows::fixture_for(cfg, 2, HashSuite::Keccak256).unwrap();
            let mc = MachineConfig {
                program: ProgramMode::Committed,
                isa: Isa::default(),
            };
            let kp = ProverPreprocessing::new_descriptor(
                prep.bytecode().clone(),
                prep.image(),
                mc,
                (),
                r.digest(),
                &Admission::admit(DescriptorPolicy::experimental(), &r.encode()).unwrap(),
                prep.program().metadata().entry_pc,
            )
            .unwrap();
            check_refusal(&kp);
        }
    }
}

#[cfg(feature = "cuda")]
#[expect(unsafe_code, reason = "the test leases every launch argument")]
pub(super) fn check_resident_patches<const CYCLES: usize>() {
    use crate::device::{Device, DeviceTelemetry};
    use binary_jolt_arith::{BaseWords, LaneWitness, Variant};
    use binary_jolt_kernels::outer::lane_rows::{irregular_rows, IRREGULAR};

    let configuration = Configuration::RV64I;
    let layout =
        Layout::new_with_configuration(4, configuration.min_log_ram(), 0, configuration).unwrap();
    let bytecode =
        [Variant::ADD, Variant::SLTU, Variant::SD, Variant::BEQ].map(|variant| BytecodeRow {
            variant: Some(variant),
            ..BytecodeRow::default()
        });
    let descriptor = Descriptor::new(&layout, &bytecode).unwrap();
    let mut bits = vec![[0; 4]; CYCLES];
    let mut values = vec![0; CYCLES];
    let mut indices = vec![0_u32; CYCLES];
    let mut expected = Vec::new();
    const LANE_ZERO: u8 = 8;
    let mut expected_flags = vec![LANE_ZERO; CYCLES];
    let mut exceptions = vec![0, 31, 32, 33, 127, 128, 16_383, 16_384];
    if CYCLES > 65_536 {
        exceptions.extend([65_535, 65_536, 131_071, 131_072, 196_608]);
    }
    exceptions.push(CYCLES - 1);
    for (i, &cycle) in exceptions.iter().enumerate() {
        let index = i % bytecode.len();
        indices[cycle] = index as u32;
        let code = &bytecode[index];
        let value = 0xbadc_0ffe_0000_0001 | ((i as u64) << 1);
        values[cycle] = value;
        bits[cycle][0] = value;
        let base = BaseWords {
            rs1_value: value,
            rs2_value: value,
            rd_write_value: if code.variant.unwrap().is_store() {
                value
            } else {
                0
            },
            rd_pre_value: value,
            ram_read_value: value,
            next_pc: value,
            ..BaseWords::default()
        };
        let lane = LaneWitness::compute(&layout, code, &base, &bits[cycle]).lane_values();
        assert!(!lane.holds());
        expected_flags[cycle] = IRREGULAR;
        expected.push(F128::from_raw(cycle as u128));
        expected.extend(irregular_rows(cycle, &lane).1.into_iter().flatten());
    }
    let mut shape = Shape::new(CYCLES.ilog2(), 1, Vec::new());
    let lengths = [
        2 * CYCLES,
        CYCLES / 4,
        CYCLES / 2,
        descriptor.words().len().div_ceil(2),
        3 * CYCLES / 2,
        CYCLES / 16,
        expected.len(),
        1,
    ];
    let tables = lengths.map(|n| (shape.table::<F128>(n, OUTER..=OUTER).unwrap(), n));
    let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
    let tables = tables.map(|(id, n)| ctx.reserve(id, n).unwrap());
    let [rows, index, trace, input, words, flags, patches, status] = &tables;
    ctx.stage_table(rows, &bits).unwrap();
    ctx.stage_table(index, &indices).unwrap();
    ctx.stage_table(trace, &values).unwrap();
    ctx.stage_table(input, descriptor.words()).unwrap();
    let buffers = Buffers {
        rows: rows.device().addr() as u64,
        trace: [trace.device().addr() as u64; 8],
        index: index.device().addr() as u64,
        descriptor: input.device().addr() as u64,
        words: words.device().addr() as u64,
        flags: flags.device().addr() as u64,
        status: status.device().addr() as u64,
        patches: patches.device().addr() as u64,
    };
    let run = |capacity| {
        let args = descriptor.args(buffers, CYCLES, capacity);
        let before = DeviceTelemetry::local();
        ctx.launch("bj_outer_resident", tables.iter(), |stream| {
            // SAFETY: all tables are live and sized for CYCLES and the full patch capacity.
            unsafe { resident::launch(&args, stream) }
        })
        .unwrap();
        let receipt = status.to_host().unwrap();
        let traffic = DeviceTelemetry::local().since(before);
        assert_eq!((traffic.h2d_bytes, traffic.d2h_bytes), (0, 16));
        resident::count(&receipt)
    };
    assert_eq!(run(exceptions.len()), Some(exceptions.len()));
    assert_eq!(bytes_of(&flags.to_host().unwrap()), expected_flags);
    assert_eq!(patches.to_host().unwrap(), expected);
    if CYCLES > 65_536 {
        // Initialize unwritten lane words before downloading the scan scratch after them.
        ctx.write_host(words, &vec![F128::zero(); CYCLES]).unwrap();
        // A tile holds 512 blocks. Two 64-bit block entries fit in each field.
        let second_tile = CYCLES + 512 / 2;
        let scratch = words.read_prefix(second_tile + 1).unwrap();
        let offsets = scratch[second_tile].to_raw();
        assert_eq!(
            offsets as u32, 0,
            "offsets must restart at the tile boundary"
        );
        assert_eq!((offsets >> u64::BITS) as u32, 1);
    }
    assert_eq!(run(exceptions.len() - 1), Some(exceptions.len()));
    assert_eq!(run(0), Some(exceptions.len()));
    assert_eq!(bytes_of(&flags.to_host().unwrap()), expected_flags);
    let mut malformed = descriptor.words().to_vec();
    malformed[0] = u64::MAX;
    ctx.stage_table(input, &malformed).unwrap();
    assert_eq!(run(exceptions.len()), None);
    assert_eq!(run(0), None);
    ctx.stage_table(input, descriptor.words()).unwrap();
    indices[32] = bytecode.len() as u32;
    ctx.stage_table(index, &indices).unwrap();
    assert_eq!(run(exceptions.len()), None);
    assert_eq!(run(0), None);

    // A clean launch must clear both halves of the previous error receipt.
    indices.fill(0);
    bits.fill([0; 4]);
    values.fill(0);
    ctx.stage_table(index, &indices).unwrap();
    ctx.stage_table(rows, &bits).unwrap();
    ctx.stage_table(trace, &values).unwrap();
    assert_eq!(run(0), Some(0));
    expected_flags.fill(LANE_ZERO);
    assert_eq!(bytes_of(&flags.to_host().unwrap()), expected_flags);
}

// keep: (d) only the complete shared plan admits every chunk and preserves the CPU proof bytes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn continuation_chunks_match_cpu_bytes() -> Result<(), Box<dyn StdError>> {
    let (preprocessing, chunks) = continuation();
    let cases: Vec<_> = chunks.iter().map(|c| (&c.statement, &c.witness)).collect();
    for resident in [false, true] {
        sessions_match_cpu(&preprocessing, &cases, resident);
    }
    let shape = continuation_shape(&preprocessing, &chunks)?;
    let backend = CudaBackend::new(0, &shape)?;
    let session = backend.session(&shape)?;
    assert!(session.stage_image(&preprocessing));
    let snapshots = session
        .continuation_snapshots()
        .ok_or("missing snapshot slots")?;
    let mut incoming: Option<Box<dyn ResidentSnapshot>> = None;
    for (statement, witness) in cases {
        let boundary = statement.continuation.as_ref().ok_or("missing boundary")?;
        assert_eq!(
            incoming.as_ref().map(|lease| lease.identity()).as_ref(),
            boundary.snapshot_in()
        );
        let outgoing = if let Some(snapshot) = boundary.snapshot_out() {
            let ram = witness.final_ram();
            let used = ram
                .iter()
                .rposition(|&word| word != 0)
                .map_or(0, |index| index + 1);
            let lease = snapshots.commit_for_cut(boundary.index(), ram, used)?;
            assert_eq!(lease.identity(), *snapshot);
            Some(lease)
        } else {
            None
        };
        let cpu = prove(&preprocessing, statement, witness, &CpuBackend);
        assert_eq!(prove(&preprocessing, statement, witness, &session), cpu);
        if let Some(lease) = &outgoing {
            lease.promote_to_incoming();
        }
        incoming = outgoing;
    }
    assert!(incoming.is_none());
    let count = chunks.len();
    assert_eq!(
        session.device_work(),
        DeviceWork {
            ingress: count,
            commits: count,
            openings: count,
            outer: count,
        }
    );
    assert_eq!(session.expansions(), count);
    assert_eq!(session.resident_outer_runs(), count);
    assert_eq!(session.memory_fallbacks(), MemoryWork::default());
    assert_eq!(
        session.memory_work(),
        MemoryWork {
            read: count,
            image: 1,
            value: count,
            bytecode: count,
        }
    );
    Ok(())
}

/// Whether `error` or an error in its source chain is `expected`.
#[cfg(feature = "cuda")]
fn caused_by(error: &(dyn StdError + 'static), expected: &FoldedWhirError) -> bool {
    iter::successors(Some(error), |&error| error.source())
        .any(|error| error.downcast_ref::<FoldedWhirError>() == Some(expected))
}

// keep: (b) equal trace lengths do not admit a different committed program's static opening.
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: requires CUDA device 0")]
fn committed_programs_need_their_own_opening_plans() {
    let (statement_a, preprocessing, witness_a, _) = fixture(Configuration::RV64I, SESSION_LOG_T);
    let (statement_b, prep_b, witness_b, _) = program_words_fixture_with_facts::<WhirBits>(
        Program::ByteCopy,
        SESSION_LOG_T,
        Program::ByteCopy.words(),
        3,
        ProgramMode::Committed,
        Configuration::RV64I,
    );
    let shape = session_shape(&preprocessing, &statement_a, &witness_a);
    let plan = fits(&shape).unwrap();
    let ((rows, geometry, opening), _) = committed(&prep_b, &statement_b, &witness_b);
    let commit = CheckedCommitShape::trace(geometry, ParameterSet::default(), opening).unwrap();
    assert!(whir::rows_offset(&plan, rows).is_some());
    assert!(!whir::admits(&plan, &commit));
    let shape_b = session_shape(&prep_b, &statement_b, &witness_b);
    assert!(whir::admits(&fits(&shape_b).unwrap(), &commit));
    #[cfg(feature = "cuda")]
    {
        sessions_match_cpu(&preprocessing, &[(&statement_a, &witness_a)], false);
        sessions_match_cpu(&prep_b, &[(&statement_b, &witness_b)], false);
    }
}

// keep: (e) on a device, a proof that overlaps a live device oracle on the same session is refused at ingress before its rows reach the arena, rows staged for other host rows or a copy-on-write of their allocation are refused at the commit, and the first proof keeps the CPU's bytes
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn overlapping_proof_is_rejected_before_row_upload() {
    // Both proofs must use this workspace's static key but commit different trace rows.
    let (preprocessing, chunks) = continuation();
    let mut cases = chunks
        .into_iter()
        .map(|chunk| (chunk.statement, chunk.witness));
    let (statement_a, witness_a) = cases.next().unwrap();
    let (statement_b, witness_b) = cases.next().unwrap();
    let (rows_a, rows_b) = (
        committed_rows(&preprocessing, &statement_a, &witness_a),
        committed_rows(&preprocessing, &statement_b, &witness_b),
    );
    assert_eq!(rows_a.len(), rows_b.len());
    assert_ne!(*rows_a, *rows_b, "the proofs commit different rows");
    let cpu_a = prove(&preprocessing, &statement_a, &witness_a, &CpuBackend);
    let cpu_b = prove(&preprocessing, &statement_b, &witness_b, &CpuBackend);
    let shape = session_shape(&preprocessing, &statement_a, &witness_a);
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session: CudaSession<'_> = backend.session(&shape).unwrap();
    let work = |n| DeviceWork {
        ingress: n,
        commits: n,
        openings: n,
        outer: n,
    };

    // B starts inside A's router.slots batch, while A's device oracle holds
    // the workspace.
    let overlapping = RefCell::new(None);
    let parameters = ParameterSet::default();
    let device_a = prove_observed(&preprocessing, &statement_a, &witness_a, &session, |step| {
        if step == "router.slots" {
            let proved = prove_admitted_in(
                &preprocessing,
                &statement_b,
                &witness_b,
                None,
                &BinaryJoltBackend::optimized(),
                &session,
                &parameters,
                SourcePreparation::Cpu,
                |_| {},
            );
            *overlapping.borrow_mut() = Some(proved.err());
        }
    });
    let overlapping = overlapping.into_inner();
    assert!(overlapping.is_some(), "the observer saw router.slots");
    let refused = overlapping.unwrap().unwrap();
    assert!(
        caused_by(&refused, &FoldedWhirError::Claimed),
        "{refused:?}"
    );
    assert_eq!(device_a, cpu_a);
    assert_eq!(session.device_work(), work(1));

    // Rows staged from A's host rows cannot commit B's.
    let ((_, geometry, trace_opening), _) = committed(&preprocessing, &statement_a, &witness_a);
    let proof = prove_admitted_in(
        &preprocessing,
        &statement_a,
        &witness_a,
        None,
        &BinaryJoltBackend::optimized(),
        &CpuBackend,
        &parameters,
        SourcePreparation::Cpu,
        |_| {},
    )
    .unwrap();
    let checked = inspect_checked(&proof, preprocessing.verifier(), &statement_a).unwrap();
    let stage = |host: &Arc<[BitsRow]>| {
        let staged = session.ingress(&checked, TraceRows::Host(host)).unwrap();
        let resident = match staged {
            TraceRows::Resident { resident, .. } => Some(resident),
            TraceRows::Host(_) => None,
        };
        resident.unwrap()
    };
    let refuses = |host: &Arc<[BitsRow]>, resident: CudaResidentRows| {
        let commit = TraceCommit::<WhirBits> {
            setup: &(),
            suite: HashSuite::Sha3_256,
            parameters: &parameters,
            geometry,
            trace_opening,
        };
        let rows = TraceRows::Resident { host, resident };
        let mut transcript = recorded_fixture(b"foreign rows");
        let refused = session.commit_trace(commit, rows, &mut transcript, CommitExecution::Cpu);
        matches!(&refused, Err(PcsDispatchError::Scheme(error))
            if error.downcast_ref::<FoldedWhirError>() == Some(&FoldedWhirError::Binding))
    };
    assert!(
        refuses(&rows_b, stage(&rows_a)),
        "the commit refuses rows staged for other host rows"
    );

    // Staged rows keep a uniquely owned allocation shared, so it cannot change
    // in place, and its copy-on-write is another allocation.
    let mut unique: Arc<[BitsRow]> = Arc::from(rows_a.to_vec());
    assert_eq!(Arc::strong_count(&unique), 1);
    let resident = stage(&unique);
    assert!(Arc::get_mut(&mut unique).is_none());
    Arc::make_mut(&mut unique)[0][0] ^= 1;
    assert!(
        refuses(&unique, resident),
        "the commit refuses a copy-on-write of the staged rows"
    );

    // The refused rows released the workspace, so B proves on the device.
    let device_b = prove(&preprocessing, &statement_b, &witness_b, &session);
    assert_eq!(device_b, cpu_b);
    // A, the two refused stagings and B each staged once; the refused commits
    // did not count.
    assert_eq!(
        session.device_work(),
        DeviceWork {
            ingress: 4,
            ..work(2)
        }
    );
}

// keep: (d) the CUDA comparison and REM decoder primitives preserve the full outer transcript
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
#[test]
fn sparse_member_kernels_match_cpu_proof_bytes() -> Result<(), Box<dyn StdError>> {
    use crate::backend::integer_fixture::{guest_words, prepare_elf_padded_with_scheme, Prepared};
    use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
    let configuration = Configuration::RV64I.with(Addon::M);
    let row = rows::fixture(configuration, 1)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let mut words = guest_words(configuration);
    let success = words.pop().unwrap();
    // DIV, REM, REMW and DIVU exercise unequal suffixes and padded records.
    words.extend([
        0x0241_45b3,
        0x0241_6633,
        0x0241_6633,
        0x0241_6633,
        0x0241_663b,
        0x0241_55b3,
        success,
    ]);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let Prepared {
        statement,
        preprocessing,
        witness,
    } = prepare_elf_padded_with_scheme::<WhirBits>(
        &elf,
        configuration,
        ProgramMode::Public,
        &[],
        (),
        Some(8),
        &admission,
    );
    let probe = Probe::default();
    probe.3.set(Some(0));
    let expected = prove(&preprocessing, &statement, &witness, &CpuBackend);
    assert_eq!(
        prove(&preprocessing, &statement, &witness, &probe),
        expected
    );
    assert!(probe.3.get().unwrap() >= 4);
    Ok(())
}
