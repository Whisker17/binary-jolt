use binary_jolt_arith::family::capacity::{RecordEntry, RecordType};
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_kernels::outer::lane_rows::OuterLaneRowsCore;
use binary_jolt_prover::{
    bitz::sparse::{fixture_members, prologue},
    prover::backend::CpuBackend,
    recorder::ClaimRecorder,
    stages::hosted::{prove_standalone, HostedRecorder, OuterProduct},
    state::ProofScope,
};
use binary_jolt_verifier::{
    bitz::prepared::PinnedArithmetic,
    grinding::{GroupKind, PhaseGroups, PhaseSite, PhaseTable, VectorProver},
    points::equality_table,
    stages::spartan::lane::{verify::draw_outer, LANE_ROW_VARIABLES},
    sumcheck::degree_schedule,
};
use jolt_sumcheck::{prove_batch, round_pow_bits, SequentialRounds};
use std::{
    error::Error,
    sync::{Arc, Weak},
    thread,
};

use super::super::{lower, Records};
use super::*;
use crate::backend::{
    bitz::native::{oracle, writer::submit::Input, BitzLayouts},
    CudaBackend, OuterLayout, ProofBinding,
};
use crate::bitz::compact::CompactSource;
use crate::bitz::{
    aux_reduce::records_projection::{split_catalogue, ScatterRows},
    compact::folded::tests::SOURCE,
};
use crate::device::schedule::outer::{
    bank_fields, OuterTables, RowPatches, RowTables, SCRATCH_FIELDS,
};
use crate::device::{telemetry::ProofExecution, whir, ExpandedTrace, BITZ_FRONT};

// keep: (d) Both start orders must publish signed comparison, decoder and auxiliary outcomes from one borrowed proof.
#[test]
#[ignore = "requires a CUDA device"]
fn native_bitz_joint_outer() -> Result<(), Box<dyn Error>> {
    joint_outer(None)
}

fn products(
    records: &RecordEntries,
    points: &[Vec<F128>],
) -> Result<Vec<Box<dyn HostedProver>>, Box<dyn Error>> {
    let mut members = Vec::new();
    for ((family, rounds), tau) in gf::rounds(records).zip(points) {
        assert_eq!(tau.len(), rounds);
        let live = records.class_tiles(family)?.live();
        let rows = (0..live)
            .map(|i| {
                let a = F128::from_raw(u128::from(i) + 7);
                let b = F128::from_raw(u128::from(i) + 11);
                let h = F128::from_raw((u128::from(i) + 1) << 64);
                [a, b, a * b + h, h]
            })
            .collect::<Vec<_>>();
        members.push(OuterProduct { rows: &rows, tau }.fixture_member()?);
    }
    Ok(members)
}

// keep: (d) A product without a sparse writer still binds F2 and emits four endpoint fields.
#[test]
#[ignore = "requires a CUDA device"]
fn native_binary_outer() -> Result<(), Box<dyn Error>> {
    let log = 3;
    for ty in [RecordType::GfMultiply(0), RecordType::CarrylessMultiply(0)] {
        for (capacity, count) in [(1, 1), (5, 3), (5, 0), (1, 0)] {
            let records = RecordEntries::new([RecordEntry::new(ty, capacity, Some(count))?])?;
            let rounds = gf::rounds(&records).map(|(_, n)| n).collect::<Vec<_>>();
            let mut phase = PhaseGroups::new(PhaseSite::F2);
            for len in [LANE_ROW_VARIABLES + log, rounds[0]] {
                phase.push(GroupKind::Point { len }, 0);
            }
            let plan = PhaseTable::for_phases([phase])?.planned_phases();
            let mut vectors = VectorProver::for_statement(plan);
            let mut transcript =
                BinaryJoltTranscript::new_with_seed(&[0; 32].into(), &0_u64, [0; 32]);
            let mut wire = WireOutput::default();
            let (batch, points) = draw_outer(
                log,
                &rounds,
                &mut transcript,
                &mut vectors.writing(|word| {
                    wire.append("spartan.f2", "nonce", &word.to_le_bytes());
                }),
            )?;
            let _ = vectors.finish()?;
            let challenges = batch.draw_challenges(&mut transcript)?;
            let mut members = products(&records, &points)?;
            let mut shape = Shape::new(log as u32, 1, vec![]);
            let lane = OuterLayout::declare(&mut shape, log, 1)?;
            let joint = JointBatch::new(&mut shape, None, Some(&records), false)?;
            let draws = shape.table(rounds[0] + 1, OUTER..=OUTER)?;
            let reply = shape.table(4, OUTER..=OUTER)?;
            let backend = CudaBackend::new(0, &shape)?;
            let session = backend.session(&shape)?;
            let result = lane
                .prove(
                    session.context(),
                    &batch,
                    &challenges,
                    (1 << log, |_| Ok(Default::default())),
                    &mut transcript,
                    None,
                    &mut members,
                    None,
                    Some(&joint),
                    &mut wire,
                )?
                .ok_or(BitzError::Shape)?;
            assert_eq!(result.outcomes.len(), 1);
            let outcome = &result.outcomes[0];
            assert_eq!(outcome.point.len(), rounds[0]);
            let product = outcome.member.outer_product().ok_or(BitzError::Shape)?;
            let mut expected = [F128::default(); 4];
            for (row, weight) in product.rows.iter().zip(equality_table(&outcome.point)?) {
                for (value, &word) in expected.iter_mut().zip(row) {
                    *value += weight * word;
                }
            }
            assert_eq!(outcome.output_claims, expected);

            let ctx = session.context();
            let Product { image, buffers } =
                joint.products[0].upload(ctx, outcome.member.as_ref())?;
            let hosted = ProductRounds::new(
                image,
                buffers,
                ctx.reserve(draws, rounds[0] + 1)?,
                ctx.reserve(reply, 4)?,
            )?;
            let prove = |member: Box<dyn HostedProver>| -> Result<_, Box<dyn Error>> {
                let mut tape =
                    BinaryJoltTranscript::new_with_seed(&[1; 32].into(), &0_u64, [1; 32]);
                let degrees = degree_schedule(member.degrees())?;
                let (_, outputs) = prove_standalone(vec![member], degrees, &mut tape)?;
                let end = EndState::capture(&tape).map_err(|_| BitzError::ScheduleReceipt)?;
                Ok((end, outputs[0].output_claims.clone()))
            };
            assert_eq!(prove(Box::new(hosted))?, prove(product.fixture_member()?)?);
        }
    }
    Ok(())
}

// keep: (d) GF and carryless follow the placed M and auxiliary endpoints in the same wire.
#[test]
#[ignore = "requires a CUDA device"]
fn native_binary_bitz_joint_outer() -> Result<(), Box<dyn Error>> {
    let gf = RecordEntry::new(RecordType::GfMultiply(0), 1, Some(1))?;
    let gf_extra = RecordEntry::new(RecordType::GfMultiply(2), 2, Some(2))?;
    let cl = RecordEntry::new(RecordType::CarrylessMultiply(0), 5, Some(3))?;
    let reserved = RecordEntry::new(RecordType::GfMultiply(1), 5, Some(0))?;
    for entries in [
        vec![gf],
        vec![cl],
        vec![gf, cl],
        vec![gf, cl, gf_extra],
        vec![cl, reserved],
    ] {
        joint_outer(Some(&RecordEntries::new(entries)?))?;
    }
    Ok(())
}

fn joint_outer(records: Option<&RecordEntries>) -> Result<(), Box<dyn Error>> {
    for (log, levels, x_count) in [(3usize, 1, 1), (9, 2, 2)] {
        let case = oracle::case(x_count, true, false, levels)?;
        let integer = &case.layout;
        let plan = &case.plan;
        let pinned = PinnedArithmetic::from_layout(integer.clone(), plan.clone())?;
        let geometry = SparseGeometry::new(
            integer,
            pinned.leaves.decoder_count,
            case.source.as_ref().map(AuxSource::variables),
        )?;
        let (windows, _) = split_catalogue(integer, plan)?;
        let prepared = PlacedGeometry {
            layout: integer,
            plan,
            sparse: &geometry,
            auxiliary: case.source.as_ref(),
        };
        let (layout, mut rows) = case.sheet()?;
        let placement = RecordPlacement::new(&layout, log as u32, &case.witness.counts(), &[])?;
        let cycles = 1usize << log;
        let source = CompactSource {
            trace_rows: cycles as u64,
            ..SOURCE
        };
        let sheets = placement.geometry().committed_sheets() as u32;
        let mut shape = Shape::new(log as u32, sheets, vec![]);
        if records.is_some() {
            let joint = JointBatch::new(&mut shape, Some(&geometry), records, true)?;
            shape.outer_products = Some(Arc::new(joint));
        }
        let sparse = SparseLayout::placed(
            &mut shape,
            &prepared,
            &pinned.leaves.combined_classes,
            &windows,
        )?;
        assert_eq!(sparse.len(), 2);
        let layouts =
            BitzLayouts::arithmetic(&mut shape, integer, plan, prepared.auxiliary, sparse, true)?;
        let lane = OuterLayout::declare(&mut shape, log, 1)?;
        let words = (0..6)
            .map(|_| shape.table(2, BITZ_FRONT..=OUTER))
            .collect::<Result<Vec<_>, _>>()?;
        let index = shape.table(2, BITZ_FRONT..=OUTER)?;
        let flag = shape.table(1, BITZ_FRONT..=OUTER)?;
        let backend = CudaBackend::new(0, &shape)?;
        let mut session = backend.session(&shape)?;
        let proof = ProofScope::fixture()?;
        let binding = Arc::new(ProofBinding {
            ram_ports: Default::default(),
            compact_ports: Default::default(),
            proof: 0,
            diagnostic: session.diagnostic(),
            admission: Weak::new(),
            rows: Some(Arc::downgrade(&Arc::from([]))),
            thread: thread::current().id(),
            program: [0; 32],
            resident_generation: None,
            resident_ready_event: None,
            history: Arc::downgrade(&session.proofs),
        });
        {
            let mut history = session
                .proofs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            history.proofs.push(ProofExecution {
                session: session.session_id(),
                proof: 0,
                cut: None,
                scope: None,
                integer: true,
                image: false,
                diagnostic: binding.diagnostic,
                events: vec![],
            });
            history.bindings.push(Arc::downgrade(&binding));
        }
        session.binding = Some(binding);
        let ctx = session.context();
        rows.resize(cycles * sheets as usize, [0; 4]);
        let offset = whir::rows_offset(&ctx.device().plan, rows.len()).ok_or(BitzError::Shape)?;
        let claim = whir::stage_rows(ctx, offset, rows.len(), rows.as_flattened())?;
        let words = words
            .into_iter()
            .enumerate()
            .map(|(i, slot)| {
                let data = case
                    .native
                    .iter()
                    .map(|r| [r.rs1, r.rs2, 0, 0, 0, r.rd][i])
                    .collect::<Vec<_>>();
                DeviceTable::from_host(ctx, slot, &data)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let trace = ExpandedTrace::from_tables(words, DeviceTable::from_host(ctx, index, &[0; 2])?)
            .with_fixture_rows(&layout, cycles, claim.share())
            .bind_proof(proof);
        let fault = ctx.reserve(flag, 1)?;
        let (_, mut scatter) = case.scatter(&layouts, ctx, source)?;
        let mut cpu = case.final_state;
        let mut reference = case.run;
        let (nonce, prologue) = prologue(integer, &geometry, reference.placed_decoder(), &mut cpu)?;
        let mut members = fixture_members(&prologue, &case.witness)?;
        members.extend(reference.fixture_bind_outer(nonce, prologue, &mut cpu)?);
        let mut device = case.seed;
        let mut submit = |t: &mut BinaryJoltTranscript| {
            layouts.submit_placed(
                ctx,
                Some(Input {
                    source,
                    native: Some((
                        &session,
                        ScatterRows {
                            trace: &trace,
                            proof,
                            placement: &placement,
                            source,
                            active: 2,
                            fault: &fault,
                        },
                        prepared,
                    )),
                    transcript: t,
                    scatter: scatter.as_mut(),
                    keccak: None,
                    vectors: None,
                    wire: &mut Default::default(),
                }),
            )
        };
        let initial = EndState::capture(&device);
        ctx.write_host(&fault, &[F128::from_raw(1)])?;
        assert!(submit(&mut device).is_err());
        assert_eq!(initial, EndState::capture(&device));
        assert!(session
            .placed_sparse
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_none());
        ctx.write_host(&fault, &[F128::default()])?;
        let run = submit(&mut device)?;
        assert!(run.placed_outer().is_none());
        let joint = session
            .placed_sparse
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .and_then(|lease| lease.writer.clone())
            .ok_or(BitzError::Shape)?;
        let mut run = joint.bind(
            ctx,
            run,
            prepared,
            &mut device,
            layouts.auxiliary_reduction(),
            &layouts.sparse,
        )?;
        assert_eq!(run.fixture_arithmetic()?, reference.fixture_arithmetic()?);
        assert_eq!(EndState::capture(&cpu), EndState::capture(&device));
        let (_, published) = run.placed_outer().ok_or(BitzError::Shape)?;
        assert!(published.get().is_none());
        let lease = session
            .placed_sparse
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or(BitzError::Shape)?;
        let placed = members.len();
        let mut queued = Vec::new();
        if let Some(records) = records {
            let points = gf::rounds(records)
                .enumerate()
                .map(|(i, (_, n))| {
                    (0..n)
                        .map(|j| F128::from_raw((i * 32 + j + 17) as u128))
                        .collect()
                })
                .collect::<Vec<_>>();
            members.extend(products(records, &points)?);
            queued = products(records, &points)?;
        }
        let writer = lower(
            ctx,
            &mut queued,
            &layouts.sparse,
            Some(Records::Placed(&lease)),
        )?
        .ok_or(BitzError::Shape)?;
        let tau: Vec<_> = (0..LANE_ROW_VARIABLES + log)
            .map(|i| F128::from_raw(i as u128 + 2))
            .collect();
        let batch = SpartanLaneBatchSumchecks::new(log, tau.clone())?;
        let challenges = batch.draw_challenges(&mut cpu)?;
        let device_challenges = batch.draw_challenges(&mut device)?;
        assert_eq!(EndState::capture(&cpu), EndState::capture(&device));
        let mut recorder = HostedRecorder::new(ClaimRecorder::derived_inputs(), members);
        let inputs = SpartanLaneBatchInputClaims {
            spartan_outer: Default::default(),
        };
        let (head, _) = batch.begin_batch(&inputs, &challenges, &mut recorder, &mut cpu)?;
        recorder.schedule(&head, &mut cpu)?;

        let rows: Vec<_> = (0..cycles as u64)
            .map(|a| [a, a + 5, a & (a + 5)])
            .collect();
        let mut core = OuterLaneRowsCore::from_words(rows.clone(), vec![0; cycles], vec![], &tau)?;
        let _ = prove_batch(
            &head,
            &mut [&mut core],
            &mut SequentialRounds,
            &mut recorder,
            &mut cpu,
        )?;
        let expected = core.final_values()?;
        let (recorded, mut outcomes) = recorder.finish_hosted(&expected, None, &mut cpu)?;
        let [tau_id, eq_id, scratch_id, word_id, flag_id, patch_id, row_eq_id] = lane.inputs;
        let (eq, windows) = lane.plan.cycle_equality(&tau).ok_or(BitzError::Shape)?;
        let (row_eq, window) = lane.plan.row_equality(&tau).ok_or(BitzError::Shape)?;
        let tau = DeviceTable::from_host(ctx, tau_id, &tau)?;
        let eq = DeviceTable::from_host(ctx, eq_id, &eq)?;
        let row_eq = DeviceTable::from_host(ctx, row_eq_id, &row_eq)?;
        let words = DeviceTable::from_host(ctx, word_id, &pack(rows.as_flattened()))?;
        let scratch = ctx.reserve(scratch_id, SCRATCH_FIELDS)?;
        let patches = RowPatches::upload(ctx, [flag_id, patch_id], &vec![0; cycles], &[])?;
        let [a, b] = bank_fields(log).ok_or(BitzError::Shape)?;
        let banks = lane
            .banks
            .into_iter()
            .zip([a, a, a, b, b, b])
            .map(|(id, len)| ctx.reserve(id, len))
            .collect::<Result<Vec<_>, _>>()?;
        let native = FoldedOuter::with_rows_prefix(
            &lane.plan,
            OuterTables {
                a: [&banks[0], &banks[1], &banks[2]],
                b: [&banks[3], &banks[4], &banks[5]],
                tau: &tau,
                eq: &eq,
                scratch: &scratch,
            },
            windows,
            RowTables {
                words: &words,
                patches: &patches,
                eq: &row_eq,
                window,
            },
            cycles,
        )?;
        let mut device_wire = WireOutput::default();
        let actual = writer.joint().prove(
            ctx,
            (&native, true),
            Some(writer),
            queued,
            &batch,
            &device_challenges,
            &mut device,
            &mut device_wire,
        )?;
        let mut cpu_wire = WireOutput::default();
        let mut nonces = recorded.proof.pow_nonces.iter();
        for round in &recorded.proof.round_polynomials {
            let coefficients = round.coeffs_except_linear_term();
            cpu_wire.fields("spartan.outer", coefficients);
            if round_pow_bits::<F128, BinaryJoltTranscript>(coefficients.len())? != 0 {
                let nonce = nonces.next().ok_or(BitzError::Shape)?;
                cpu_wire.append("spartan.outer", "nonce", &nonce.to_le_bytes());
            }
        }
        assert!(nonces.next().is_none());
        cpu_wire.fields("spartan.outer", &expected);
        for outcome in &outcomes {
            cpu_wire.fields("spartan.outer", &outcome.output_claims);
        }
        assert_eq!(device_wire.into_bytes(), cpu_wire.into_bytes());
        assert!(actual.used_resident);
        let expected_products = outcomes.split_off(placed);
        if records.is_none() {
            assert!(actual.outcomes.is_empty());
        }
        assert_eq!(actual.outcomes.len(), expected_products.len());
        for (gpu, host) in actual.outcomes.iter().zip(expected_products) {
            assert_eq!(gpu.point, host.point);
            assert_eq!(gpu.output_claims, host.output_claims);
            assert_eq!(gpu.coefficient, host.coefficient);
            assert_eq!(gpu.scale, host.scale);
            assert_eq!(gpu.final_claim, host.final_claim);
        }
        let values = actual.proof.0.values;
        assert_eq!([values.az, values.bz, values.cz], expected);
        let rounds = actual.proof.0.rounds;
        assert_eq!(rounds.pow_nonces, recorded.proof.pow_nonces);
        assert_eq!(
            rounds.round_polynomials.len(),
            recorded.proof.round_polynomials.len()
        );
        for (gpu, host) in rounds
            .round_polynomials
            .iter()
            .zip(recorded.proof.round_polynomials)
        {
            assert_eq!(
                gpu.coeffs_except_linear_term(),
                host.coeffs_except_linear_term()
            );
        }
        assert_eq!(EndState::capture(&cpu), EndState::capture(&device));
        assert_eq!(fault.read_prefix(1)?, [F128::default()]);
        let outputs = published.get().ok_or(BitzError::Shape)?;
        assert_eq!(outputs.len(), outcomes.len());
        for (actual, expected) in outputs.iter().zip(&outcomes) {
            assert_eq!(actual.point, expected.point);
            assert_eq!(actual.output_claims, expected.output_claims);
        }
        drop(published);
        run.fixture_finish_outer(Vec::new())?;
        reference.fixture_finish_outer(outcomes)?;
        let expected = reference.open(&CpuBackend, &mut cpu)?;
        let actual = run.open(&session, &mut device)?;
        assert_eq!(expected, actual);
        assert_eq!(EndState::capture(&cpu), EndState::capture(&device));
        session.retain_placed(lease)?;
        assert!(session.placed_for_reduction(proof)?.is_some());
    }
    Ok(())
}
