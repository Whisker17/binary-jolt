use binary_jolt_verifier::bitz::{
    auxiliary::AuxSource,
    plan::{AuxRoot, BitzVersion, Levels},
};
use binary_jolt_verifier::whir::{error::WhirError, merkle::Leaves};
use binary_jolt_verifier::{commitment::BitsWire, hash_suite::SUB_PROTOCOL_SUITE};

use super::*;
#[cfg(not(feature = "cuda"))]
use crate::device::budget::OPEN as OPEN_STAGE;
use crate::device::whir::levels::KeptLevels;
use crate::device::whir::AuxiliaryWhir;
use crate::device::{ProofContext, DEVICE_BYTES};

// keep: (b) the canonical committed T26 BitZ opening keeps every WHIR level in the planned arena
#[test]
fn bitz_t26_auxiliary_whir_budget_keeps_later_levels() {
    use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, Layout};
    use binary_jolt_verifier::bitz::prepared::PreparedInteger;
    use binary_jolt_verifier::{key::FamilyEntry, statement::FamilyDescriptor};

    let configuration = Configuration::RV64I.with(Addon::M);
    let layout = Layout::new_with_configuration(16, 25, 0, configuration).unwrap();
    let entries = FamilyEntry::of(configuration);
    let counts = MOpcode::ALL.map(|opcode| match opcode {
        MOpcode::MUL | MOpcode::MULH | MOpcode::DIV | MOpcode::REM => 1 << 18,
        _ => 0,
    });
    let families = FamilyDescriptor::new(&layout, 26, &entries, &vec![0; entries.len()])
        .unwrap()
        .with_integer_counts(&counts)
        .unwrap();
    let prepared = PreparedInteger::new(&families).unwrap();
    let source = prepared.auxiliary().unwrap();
    let commit = crate::device::whir::auxiliary_shape(source).unwrap();
    let schedule = commit.plan().schedule();
    let level = &schedule.levels()[1];
    let codeword_bytes = 16_u64 << (level.k + level.d);
    assert_eq!(codeword_bytes, 16 << 20);

    let mut shape = Shape::new(26, 1, vec![20]);
    let slot = shape.auxiliary_whir(source).unwrap();
    let plan = fits(&shape).unwrap();
    assert!(plan.bytes() <= DEVICE_BYTES);
    let rows = &plan.tables[slot.row_slot().index];
    assert_eq!(rows.len, 1 << source.geometry().log_rows);
    let arena = WhirArena::with_rows(
        &plan,
        &commit,
        Some(Span {
            offset: rows.offset,
            bytes: 32 << source.geometry().log_rows,
        }),
    )
    .unwrap();
    let bank_bytes = arena.banks.fold.bytes;
    assert_eq!(bank_bytes, 24 * (1 << 20) + (1 << 17));
    assert!(bank_bytes >= codeword_bytes);
    assert!(KeptLevels::plan(&arena, schedule).is_some(), "{schedule:?}");
}

const AUX_CASES: [(u8, u8, bool); 4] =
    [(10, 8, true), (10, 1, false), (11, 5, true), (11, 1, false)];

// keep: (d) successive heterogeneous commits preserve CPU WHIR bytes in one arena
#[test]
fn continuation_whir_slots_admit_heterogeneous_commits() {
    let small = Pair::new(11, 1);
    let mut large = Pair::folded();
    large.trace = commit_shape(13, SUB_PROTOCOL_SUITE);
    let mut shape = Shape::new(12, 2, Vec::new());
    shape
        .commit_shapes(&[small.trace.clone(), large.trace.clone()])
        .unwrap();
    let sources = [small.source.clone(), large.source.clone()];
    assert_ne!(sources[0].geometry(), sources[1].geometry());
    let trace_only = fits(&shape).unwrap();
    assert!(trace_only.whir_schedule.is_some());
    assert_eq!(trace_only.tables.len(), 2);
    shape.auxiliary_whir_sources(&sources).unwrap();

    let plan = fits(&shape).unwrap();
    assert_eq!(plan.whir_schedule, trace_only.whir_schedule);
    let auxiliary_tables = &plan.tables[trace_only.tables.len()..];
    assert_eq!(auxiliary_tables.len(), 1);
    for trace in [&small.trace, &large.trace] {
        let arena = WhirArena::new(&plan, trace).unwrap();
        let rows = 1 << trace.plan().geometry().log_rows;
        assert_eq!(
            super::super::rows_offset(&plan, rows),
            Some(arena.rows.offset)
        );
        assert_eq!(arena.row_count, rows);
    }
    assert!(super::super::rows_offset(&plan, 1 << 11).is_none());

    let slots = shape.auxiliary_slots().unwrap();
    assert_eq!(slots.len(), sources.len());
    let shared = slots[0].row_slot();
    assert_eq!(shared.index, trace_only.tables.len());
    assert_eq!(
        auxiliary_tables[0].len,
        1 << large.source.geometry().log_rows
    );
    for (slot, source) in slots.iter().zip(&sources) {
        assert!(slot.matches_source(source));
        assert_eq!(slot.row_slot(), shared);
        let commit = crate::device::whir::auxiliary_shape(source).unwrap();
        let rows = Span {
            offset: plan.tables[shared.index].offset,
            bytes: 32 << source.geometry().log_rows,
        };
        let arena = WhirArena::with_rows(&plan, &commit, Some(rows)).unwrap();
        assert_eq!(arena.codeword.bytes, 16 * commit.codeword_len() as u64);
    }

    #[cfg(not(feature = "cuda"))]
    {
        let backend = CudaBackend::emulated(&shape).unwrap();
        let session = backend.session(&shape).unwrap();
        let ctx = session.context();
        let model = Model::new(&plan);
        let small = Pair {
            auxiliary: slots[0].clone(),
            ..small
        };
        let large = Pair {
            auxiliary: slots[1].clone(),
            ..large
        };
        small.parity(ctx, model.clone(), true, || {}, || {});
        large.parity(ctx, model, false, || {}, || {});
    }
}

struct Pair {
    shape: Shape,
    trace: CheckedCommitShape,
    source: AuxSource,
    auxiliary: AuxiliaryWhir,
}

impl Pair {
    fn new(log_bits: u8, rate: u8) -> Self {
        let trace = commit_shape(12, SUB_PROTOCOL_SUITE);
        let levels = Levels::checked(log_bits, &[8, 8], &BitzVersion::DEFAULT).unwrap();
        let root = AuxRoot::at_rate(&levels, rate).unwrap().unwrap();
        let source = AuxSource::new(&levels, Some(&root)).unwrap().unwrap();
        let mut shape = Shape::new(12, 1, Vec::new());
        shape.commit(&trace).unwrap();
        let auxiliary = shape.auxiliary_whir(&source).unwrap();
        Self {
            shape,
            trace,
            source,
            auxiliary,
        }
    }

    fn folded() -> Self {
        let pair = Self::new(20, 3);
        let shape = crate::device::whir::auxiliary_shape(&pair.source).unwrap();
        assert_eq!(shape.plan().lanes(), LANES);
        pair
    }

    fn parity(
        &self,
        ctx: &ProofContext,
        stream: Arc<dyn WhirStream>,
        aux_first: bool,
        after_trace_commit: impl FnOnce(),
        after_aux_open: impl FnOnce(),
    ) {
        let plan = &ctx.device().plan;
        let trace_log_rows = self.trace.plan().geometry().log_rows;
        let trace_rows = rows(trace_log_rows);
        let trace_point = vec![F128::from_raw(13); trace_log_rows];
        let trace_opening = BitsOpening {
            geometry: self.trace.plan().geometry(),
            row_point: &trace_point,
            column_point: &[F128::from_raw(11); 8],
            columns: &columns(&trace_rows, &trace_point),
        };
        let aux_log_rows = self.source.geometry().log_rows;
        let aux_rows = if aux_log_rows == 1 {
            Arc::from([[3, 5, 7, 11], [13, 17, 19, 23]])
        } else {
            rows(aux_log_rows)
        };
        let aux_point = vec![F128::from_raw(17); aux_log_rows];
        let aux_opening = BitsOpening {
            geometry: self.source.geometry(),
            row_point: &aux_point,
            column_point: trace_opening.column_point,
            columns: &columns(&aux_rows, &aux_point),
        };
        let aux_shape = crate::device::whir::auxiliary_shape(&self.source).unwrap();
        let mut cpu = recorded_fixture(b"concurrent-whir");
        let (expected_trace, cpu_trace) =
            commit_with_plan(self.trace.plan().clone(), &trace_rows, &mut cpu).unwrap();
        let (expected_aux, cpu_aux) =
            commit_with_plan(aux_shape.plan().clone(), &aux_rows, &mut cpu).unwrap();

        let mut gpu = recorded_fixture(b"concurrent-whir");
        let arena = WhirArena::new(plan, &self.trace).unwrap();
        stream
            .upload(arena.rows.offset, trace_rows.as_flattened())
            .unwrap();
        let resident = ctx.resident_rows(trace_rows.len());
        #[cfg(feature = "cuda")]
        let (trace_commitment, gpu_trace) =
            crate::device::whir::commit(ctx, resident, self.trace.clone(), &mut gpu).unwrap();
        #[cfg(not(feature = "cuda"))]
        let trace_stream = Arc::clone(&stream);
        #[cfg(not(feature = "cuda"))]
        let (trace_commitment, gpu_trace) = commit_on(
            trace_stream,
            plan,
            ctx.whir_workspace(),
            resident,
            self.trace.clone(),
            &mut gpu,
        )
        .unwrap();
        after_trace_commit();
        let staging = self.auxiliary.reserve(ctx).unwrap();
        #[cfg(feature = "cuda")]
        let (aux_commitment, gpu_aux) =
            staging.upload(&aux_rows).unwrap().commit(&mut gpu).unwrap();
        #[cfg(not(feature = "cuda"))]
        let (aux_commitment, gpu_aux) = {
            let mut staging = staging;
            let (destination, len) = staging.device_destination();
            assert_eq!(len, aux_rows.len());
            stream
                .upload(destination.addr() as u64, aux_rows.as_flattened())
                .unwrap();
            // SAFETY: the model upload initialized every row and no writer retains the destination.
            unsafe { staging.assume_populated() }
                .commit_on(stream, &mut gpu)
                .unwrap()
        };
        let commit_bytes = |commitment: &WhirCommitment| {
            let mut bytes = Vec::new();
            commitment.write(&mut bytes);
            bytes
        };
        assert_eq!(
            [&trace_commitment, &aux_commitment].map(commit_bytes),
            [&expected_trace, &expected_aux].map(commit_bytes)
        );
        assert!(gpu_aux.rows().is_read_only());
        assert!(matches!(
            self.auxiliary.reserve(ctx),
            Err(FoldedWhirError::Gpu(GpuError::Op(OpError::Taken { .. })))
        ));

        let (trace, aux, expected_trace, expected_aux) = if aux_first {
            let aux = gpu_aux.open(&aux_opening, &mut gpu).unwrap();
            after_aux_open();
            let trace = gpu_trace.open(&trace_opening, &mut gpu).unwrap();
            let expected_aux = open(cpu_aux, &aux_opening, &mut cpu).unwrap();
            let expected_trace = open(cpu_trace, &trace_opening, &mut cpu).unwrap();
            (trace, aux, expected_trace, expected_aux)
        } else {
            let trace = gpu_trace.open(&trace_opening, &mut gpu).unwrap();
            let aux = gpu_aux.open(&aux_opening, &mut gpu).unwrap();
            let expected_trace = open(cpu_trace, &trace_opening, &mut cpu).unwrap();
            let expected_aux = open(cpu_aux, &aux_opening, &mut cpu).unwrap();
            (trace, aux, expected_trace, expected_aux)
        };
        let encode = |proof: &WhirOpeningProof, schedule: &Schedule| {
            let mut bytes = Vec::new();
            proof.write_for_schedule(&mut bytes, schedule).unwrap();
            bytes
        };
        for (proof, expected, shape) in [
            (&trace, &expected_trace, &self.trace),
            (&aux, &expected_aux, &aux_shape),
        ] {
            let schedule = shape.plan().schedule();
            assert_eq!(encode(proof, schedule), encode(expected, schedule));
        }
        assert_eq!(gpu.events(), cpu.events());
        assert!(self.auxiliary.reserve(ctx).is_ok());
        self.check_auxiliary(
            (&trace_commitment, &trace_opening, &trace),
            (&aux_commitment, &aux_opening, &aux),
            aux_first,
        );
    }

    fn check_auxiliary(
        &self,
        (trace_commitment, trace_opening, trace): (
            &WhirCommitment,
            &BitsOpening<'_>,
            &WhirOpeningProof,
        ),
        (aux_commitment, aux_opening, aux): (&WhirCommitment, &BitsOpening<'_>, &WhirOpeningProof),
        aux_first: bool,
    ) {
        let verify = |proof| {
            let mut transcript = recorded_fixture(b"concurrent-whir");
            let trace_state = WhirBits::verify_commit(
                &(),
                SUB_PROTOCOL_SUITE,
                trace_opening.geometry,
                TraceOpening::Public,
                trace_commitment,
                &mut transcript,
            )
            .unwrap();
            let aux_state = WhirBits::verify_commit(
                &(),
                SUB_PROTOCOL_SUITE,
                self.source.geometry(),
                AuxSource::OPENING,
                aux_commitment,
                &mut transcript,
            )
            .unwrap();
            if !aux_first {
                WhirBits::verify_opening(&(), trace_state, trace_opening, trace, &mut transcript)
                    .unwrap();
            }
            WhirBits::verify_opening(&(), aux_state, aux_opening, proof, &mut transcript)
        };
        verify(aux).unwrap();
        let mut tampered = aux.clone();
        let leaves = &mut tampered.levels[0].leaves;
        let mut lanes = leaves.lanes().to_vec();
        lanes[0] ^= 1;
        *leaves = Leaves::new(lanes, leaves.width()).unwrap();
        assert_eq!(
            verify(&tampered),
            Err(WhirError::MerkleAuthentication { level: 0 })
        );
    }
}

// keep: (d) a sampled one-symbol oracle opens alongside the trace without evicting its expansion
#[cfg(not(feature = "cuda"))]
#[test]
fn concurrent_auxiliary_and_trace_match_cpu() {
    for (log_bits, rate, aux_first) in AUX_CASES {
        let mut pair = Pair::new(log_bits, rate);
        let row_count = 1 << pair.source.geometry().log_rows;
        pair.shape
            .expand(ExpandCapacity::for_trace(12, false, 64))
            .unwrap();
        let after_open = OPEN_STAGE + 1;
        let late = pair.shape.table::<u64>(1, after_open..=after_open).unwrap();
        let backend = CudaBackend::emulated(&pair.shape).unwrap();
        let session = backend.session(&pair.shape).unwrap();
        let ctx = session.context();
        let _late = ctx.reserve(late, 1).unwrap();
        for wrong in [&[][..], &[[0; 4]; 3][..]] {
            let rows = pair.auxiliary.reserve(ctx).unwrap();
            assert!(matches!(
                rows.upload(wrong),
                Err(FoldedWhirError::Rows {
                    rows,
                    expected
                }) if rows == wrong.len() && expected == row_count
            ));
        }
        let rows = pair
            .auxiliary
            .reserve(ctx)
            .unwrap()
            .upload(&vec![[0; 4]; row_count])
            .unwrap();
        let mut transcript = recorded_fixture(b"failed-auxiliary");
        assert!(rows.commit_on(Arc::new(Faulted), &mut transcript).is_err());
        let mut rows = pair.auxiliary.reserve(ctx).unwrap();
        let (at, len) = rows.device_destination();
        let aux_span = Span {
            offset: at.addr() as u64,
            bytes: len as u64 * 32,
        };
        drop(rows);
        let model = Model::new(&ctx.device().plan);
        pair.parity(
            ctx,
            model.clone(),
            aux_first,
            || {
                let _ = session.publish_leased_trace().unwrap();
            },
            || {
                assert!(session.with_expanded_trace(|_| ()).is_some());
            },
        );
        let bridges = model
            .log
            .lock()
            .unwrap()
            .iter()
            .filter(|entry| entry.0 == Kind::Launch("binary_jolt_launch_whir_bridge_weight"))
            .count();
        assert_eq!(bridges, 2, "log bits {log_bits}, rate {rate}");
        if row_count > 2 {
            assert_eq!(model.touching(Kind::Download, aux_span, 0), [] as [u64; 0]);
        }
    }
}

// keep: (d) both co-resident device oracles match CPU proof bytes and transcript effects in either opening order
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_concurrent_auxiliary_and_trace_match_cpu() {
    use crate::device::whir::ArenaStream;
    use crate::device::{Device, DeviceTelemetry};

    for (log_bits, rate, aux_first) in AUX_CASES {
        let pair = Pair::new(log_bits, rate);
        let device = Device::new(0, &pair.shape).unwrap();
        let ctx = device.begin().unwrap();
        pair.parity(
            &ctx,
            Arc::new(ArenaStream(ctx.clone())),
            aux_first,
            || {},
            || {},
        );
    }
    // A one-lane bridge has no level batch before the closing window.
    let pair = Pair::new(9, 3);
    let device = Device::new(0, &pair.shape).unwrap();
    let ctx = device.begin().unwrap();
    let rows: Arc<[[u64; 4]]> = Arc::from([[3, 5, 7, 11], [13, 17, 19, 23]]);
    let point = [F128::from_raw(17)];
    let opening = BitsOpening {
        geometry: pair.source.geometry(),
        row_point: &point,
        column_point: &[F128::from_raw(11); 8],
        columns: &columns(&rows, &point),
    };
    let shape = crate::device::whir::auxiliary_shape(&pair.source).unwrap();
    let mut cpu = recorded_fixture(b"single-lane");
    let mut gpu = recorded_fixture(b"single-lane");
    let (_, state) = commit_with_plan(shape.plan().clone(), &rows, &mut cpu).unwrap();
    let expected = open(state, &opening, &mut cpu).unwrap();
    let (_, oracle) = pair
        .auxiliary
        .reserve(&ctx)
        .unwrap()
        .upload(&rows)
        .unwrap()
        .commit(&mut gpu)
        .unwrap();
    let before = DeviceTelemetry::now();
    let proof = oracle
        .open(&opening, gpu.integer_prover_transcript())
        .unwrap();
    let work = DeviceTelemetry::now().since(before);
    assert_eq!(proof, expected);
    assert_eq!(work.whir_level_zero_rounds, 0);
    assert_eq!(work.whir_scalar_windows, 1);
    assert_eq!(work.whir_query_waits, 1);
}

// keep: (d) a folded auxiliary oracle matches CPU bytes without downloading its rows
#[cfg(not(feature = "cuda"))]
#[test]
fn concurrent_folded_auxiliary_and_trace_match_cpu() {
    let pair = Pair::folded();
    let backend = CudaBackend::emulated(&pair.shape).unwrap();
    let session = backend.session(&pair.shape).unwrap();
    let ctx = session.context();
    let rows = {
        let mut lease = pair.auxiliary.reserve(ctx).unwrap();
        let (destination, len) = lease.device_destination();
        Span {
            offset: (destination.addr() - ctx.device().arena.addr()) as u64,
            bytes: (len * size_of::<[u64; 4]>()) as u64,
        }
    };
    let model = Model::new(&ctx.device().plan);
    pair.parity(ctx, model.clone(), true, || {}, || {});
    assert_eq!(model.touching(Kind::Download, rows, 0), [] as [u64; 0]);
}

// keep: (d) 32-symbol auxiliary WHIR opens retained device leaves and rejects tampering
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_concurrent_folded_auxiliary_and_trace_match_cpu() {
    use crate::device::whir::ArenaStream;
    use crate::device::Device;

    let pair = Pair::folded();
    let device = Device::new(0, &pair.shape).unwrap();
    let ctx = device.begin().unwrap();
    pair.parity(&ctx, Arc::new(ArenaStream(ctx.clone())), true, || {}, || {});
}

// keep: (d) an occupied BitZ auxiliary batch preserves commitment, reduction and opening bytes
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_bitz_auxiliary_hooks_preserve_cpu_bytes() -> Result<(), &'static str> {
    use crate::bitz::aux_reduce::hosted_reduction;
    use binary_jolt_prover::bitz::auxiliary;
    use binary_jolt_prover::prover::backend::{AuxiliaryCommitted, ProvingBackend};
    use binary_jolt_verifier::bitz::exponent::claims::TensorTerm;
    use binary_jolt_verifier::bitz::leaves::AuxiliaryEndpoint;

    use crate::{CudaBackend, DeviceTelemetry};

    let pair = Pair::new(11, 5);
    let source = &pair.source;
    let table = source.layout().tables().first().unwrap();
    assert_eq!(table.offset(), 0);
    let rows = Arc::from(vec![[1, 0, 0, 0]; 1 << source.geometry().log_rows]);
    let one = F128::from_raw(1);
    let claims = [AuxiliaryEndpoint {
        terms: vec![TensorTerm {
            table: 1,
            rows: vec![one],
            columns: vec![F128::default(); usize::from(table.log_bits())],
        }],
        value: one,
    }];
    let mut cpu = recorded_fixture(b"bitz-auxiliary-hooks");
    let (commitment, committed) =
        auxiliary::commit(source.clone(), Arc::clone(&rows), &mut cpu).unwrap();
    let member = committed.member(&claims, &mut cpu).unwrap();
    let (reduction, claim) = hosted_reduction(member, &mut cpu);
    let opening = auxiliary::open(committed.into_pending(claim.clone()), &mut cpu).unwrap();

    let mut gpu = recorded_fixture(b"bitz-auxiliary-hooks");
    let backend = CudaBackend::new(0, &pair.shape).unwrap();
    let session = backend.session(&pair.shape).unwrap();
    let committed = session
        .commit_bitz_auxiliary(source, rows, &mut gpu)
        .unwrap();
    let AuxiliaryCommitted::Device {
        commitment: gpu_commitment,
        state,
        rows,
    } = committed
    else {
        return Err("the auxiliary commitment fell back to the host");
    };
    let member = auxiliary::member_for_rows(source, rows, &claims, &mut gpu).unwrap();
    let (gpu_reduction, gpu_claim) = hosted_reduction(member, &mut gpu);
    assert_eq!(gpu_claim, claim);
    let before = DeviceTelemetry::now();
    let gpu_opening = session
        .open_bitz_auxiliary(state, &gpu_claim, &mut gpu)
        .unwrap();
    assert!(DeviceTelemetry::now().since(before).launches > 0);
    assert_eq!(
        (gpu_commitment, gpu_reduction, gpu_opening),
        (commitment, reduction, opening)
    );
    assert_eq!(gpu.events(), cpu.events());
    Ok(())
}
