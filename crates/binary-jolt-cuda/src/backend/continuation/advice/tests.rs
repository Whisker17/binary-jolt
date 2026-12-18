use std::{error::Error, sync::Arc};

use binary_jolt_arith::ROW_WORDS;
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
use binary_jolt_prover::{continuation::ChunkingError, error::BinaryJoltProverError};
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::whir::fold::FoldForm;
use common::jolt_device::{MemoryConfig, MemoryLayout};

#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
use crate::device::advice::AdviceDeviceError;
use crate::device::Shape;
#[cfg(feature = "cuda")]
use crate::{CudaBackend, CudaSession};

// keep: (d) scalar advice folds stay resident and preserve CPU bytes for partial and full words.
#[test]
#[cfg_attr(feature = "cuda", ignore = "bounded device test: requires CUDA")]
fn device_resident_advice_matches_cpu() -> Result<(), Box<dyn Error>> {
    for log_words in 5..=9 {
        check_advice(log_words, FoldForm::Scalar)?;
    }
    Ok(())
}

// keep: (d) Johnson advice openings submit the affine fold batch and preserve CPU bytes.
#[test]
#[cfg_attr(feature = "cuda", ignore = "requires CUDA for Johnson query grinds")]
fn device_resident_affine_advice_matches_cpu() -> Result<(), Box<dyn Error>> {
    for log_words in 10..=13 {
        check_advice(log_words, FoldForm::Affine)?;
    }
    Ok(())
}

fn check_advice(log_words: u8, form: FoldForm) -> Result<(), Box<dyn Error>> {
    let capacity = 8_u64 << log_words;
    let layout = MemoryLayout::new(&MemoryConfig {
        max_input_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: capacity,
        max_output_size: 8,
        stack_size: 8,
        heap_size: 8,
        program_size: Some(32),
    });
    let mut shape = Shape::new(10, 1, Vec::new());
    shape.continuation_advice(AdviceRegion::new(&layout, capacity)?)?;
    #[cfg(feature = "cuda")]
    let backend = CudaBackend::new(0, &shape)?;
    #[cfg(feature = "cuda")]
    let session = backend.session(&shape)?;
    let lengths: &[u64] = if log_words == 5 {
        &[101, 104]
    } else {
        &[capacity]
    };
    for &byte_length in lengths {
        let region = AdviceRegion::new(&layout, byte_length)?;
        assert_eq!(region.log_words(), log_words);
        let mut rows = vec![[0; ROW_WORDS]; 1 << region.geometry().log_rows];
        for (index, word) in rows
            .as_flattened_mut()
            .iter_mut()
            .take(byte_length.div_ceil(8) as usize)
            .enumerate()
        {
            let bytes = (byte_length - index as u64 * 8).min(8);
            *word = 0x2d7f_b8a4_ceb7_e3d1_u64.rotate_left(index as u32) >> (64 - 8 * bytes);
        }
        let rows = Arc::from(rows);
        #[cfg(feature = "cuda")]
        check_native(&session, region, form, &rows)?;
        #[cfg(not(feature = "cuda"))]
        crate::device::whir::snapshot::tests::check_model_advice(region, form, &rows);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn check_native(
    session: &CudaSession<'_>,
    region: AdviceRegion,
    form: FoldForm,
    rows: &Arc<[[u64; ROW_WORDS]]>,
) -> Result<(), Box<dyn Error>> {
    use crate::device::whir::snapshot::tests::check_resident_opening;
    use binary_jolt_prover::prover::backend::AdviceReductionRequest;
    use binary_jolt_prover::prover::{CpuBackend, ProvingBackend};
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use jolt_field::F128;

    let address_bits = (region.start_word() + region.capacity_bytes() / 8 - 1).ilog2() + 1;
    let address: Vec<_> = (0..address_bits)
        .map(|i| F128::from_raw(u128::from(i + 2) * 0x729c_bf06_4499_a531))
        .collect();
    let bit: Vec<_> = (0..6)
        .map(|i| F128::from_raw((i + 17) * 0x6717_f8b9_6f6a_77b1))
        .collect();
    let request = || AdviceReductionRequest {
        region,
        rows,
        address: &address,
        bit: &bit,
    };
    let mut cpu: BinaryJoltTranscript = region.commit_session()?;
    let mut gpu: BinaryJoltTranscript = region.commit_session()?;
    let (host_commitment, host) = CpuBackend.commit_advice(region, rows, &mut cpu)?;
    let (gpu_commitment, resident) = session.commit_advice(region, rows, &mut gpu)?;
    assert_eq!(host_commitment, gpu_commitment);
    let (host_reduction, host_claim) = CpuBackend.reduce_advice(&host, request(), &mut cpu)?;
    let (gpu_reduction, gpu_claim) = session.reduce_advice(&resident, request(), &mut gpu)?;
    assert_eq!(host_reduction, gpu_reduction);
    let host_opening = CpuBackend.open_advice(host, &host_claim.opening(), &mut cpu)?;
    let gpu_opening = check_resident_opening(&region.schedule()?, form, || {
        session.open_advice(resident, &gpu_claim.opening(), &mut gpu)
    })?;
    assert_eq!(host_opening, gpu_opening);
    Ok(())
}

// keep: (e) failed resident advice re-commit leaves the prior active generation intact, and mismatched wrapper generations are rejected on reduce and open.
#[cfg(not(feature = "cuda"))]
#[test]
fn advice_generation_survives_failed_recommit_and_enforces_wrapper_generation(
) -> Result<(), Box<dyn Error>> {
    use binary_jolt_kernels::column_pass::column_pass;
    use binary_jolt_prover::prover::backend::{AdviceCommitmentState, AdviceReductionRequest};
    use binary_jolt_prover::prover::ProvingBackend;
    use binary_jolt_verifier::commitment::BitsOpening;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use jolt_field::F128;

    use super::ResidentAdvice;
    use crate::CudaBackend;

    let capacity = 8_u64 << 5;
    let layout = MemoryLayout::new(&MemoryConfig {
        max_input_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: capacity,
        max_output_size: 8,
        stack_size: 8,
        heap_size: 8,
        program_size: Some(32),
    });
    let region = AdviceRegion::new(&layout, capacity)?;
    let mut shape = Shape::new(10, 1, Vec::new());
    let framed_id = shape.table::<u64>(1, 0..=u32::MAX)?;
    let latch_id = shape.table::<u32>(1, 0..=u32::MAX)?;
    shape.continuation_advice(region)?;
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;

    let mut rows = vec![[0_u64; ROW_WORDS]; 1 << region.geometry().log_rows];
    rows[0][0] = 0x1122_3344_5566_7788;
    let rows: Arc<[[u64; ROW_WORDS]]> = Arc::from(rows);
    let mut commit_tx: BinaryJoltTranscript = region.commit_session()?;
    let advice_layout = shape
        .advice_layout()
        .ok_or("advice layout should be declared")?;
    let (_commitment, oracle) =
        advice_layout.commit_model(session.context(), region, &rows, &mut commit_tx)?;
    let generation = session.snapshots.allocate_advice_generation();
    assert_eq!(generation, 1);
    let state = AdviceCommitmentState::Device(Box::new(ResidentAdvice {
        region,
        generation,
        oracle,
    }));
    assert!(session.snapshots.is_advice_generation_active(1));

    // Second resident commit fails (slot claimed / short framed buffer) and must not invalidate generation 1.
    let framed = session.context().reserve(framed_id, 1)?;
    let latch = session.context().reserve(latch_id, 1)?;
    let mut fail_tx: BinaryJoltTranscript = region.commit_session()?;
    assert!(session
        .commit_resident_advice(region, 2, &framed, &latch, &mut fail_tx)
        .is_err());
    assert!(session.snapshots.is_advice_generation_active(1));
    assert!(!session.snapshots.is_advice_generation_active(2));

    // Mismatched wrapper generation is refused by both reduce and open dispatch.
    let address_bits = (region.start_word() + region.capacity_bytes() / 8 - 1).ilog2() + 1;
    let address = vec![F128::from_raw(3); address_bits as usize];
    let bit = vec![F128::from_raw(5); 6];
    let mut reduce_tx: BinaryJoltTranscript = region.commit_session()?;
    assert!(session
        .reduce_advice_for_generation(
            &state,
            Some(99),
            AdviceReductionRequest {
                region,
                rows: &rows,
                address: &address,
                bit: &bit,
            },
            &mut reduce_tx,
        )
        .is_err());
    let row_point = vec![F128::from_raw(17); region.geometry().log_rows];
    let column_point = [F128::from_raw(31); 8];
    let columns = column_pass(&rows, &row_point)?;
    let opening = BitsOpening {
        geometry: region.geometry(),
        column_point: &column_point,
        row_point: &row_point,
        columns: &columns,
    };
    assert!(session
        .open_advice_for_generation(state, Some(99), &opening, &mut commit_tx)
        .is_err());

    // Matching generation opens cleanly after a fresh model commit.
    let mut ok_tx: BinaryJoltTranscript = region.commit_session()?;
    let (_commitment2, oracle2) =
        advice_layout.commit_model(session.context(), region, &rows, &mut ok_tx)?;
    let gen2 = session.snapshots.allocate_advice_generation();
    let state2 = AdviceCommitmentState::Device(Box::new(ResidentAdvice {
        region,
        generation: gen2,
        oracle: oracle2,
    }));
    let _proof = session.open_advice_for_generation(state2, Some(gen2), &opening, &mut ok_tx)?;
    Ok(())
}

// keep: (e) streaming ChunkBuilder/ChunkProver rejects mismatched resident advice wrapper generations through prover/advice.rs.
#[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
#[test]
fn streaming_chunk_prover_rejects_mismatched_resident_advice_generation(
) -> Result<(), Box<dyn Error>> {
    use binary_jolt_arith::{Configuration, CycleFacts};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_prover::backend::BinaryJoltBackend;
    use binary_jolt_prover::continuation::ChunkBuilder;
    use binary_jolt_prover::prover::backend::{AdviceCommitmentState, ResidentAdviceCommitment};
    use binary_jolt_prover::prover::ProverPreprocessing;
    use binary_jolt_prover::test_programs::asm;
    use binary_jolt_trace::trace_adapt;
    use binary_jolt_verifier::admission::descriptor::rows;
    use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
    use binary_jolt_verifier::advice::AdviceIdentity;
    use binary_jolt_verifier::statement::{Statement, TraceExponent};
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use binary_jolt_verifier::whir::params::ParameterSet;
    use binary_jolt_verifier::whir::WhirBits;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    use super::ResidentAdvice;
    use crate::CudaBackend;

    let elf = build_elf64(
        &[asm::addi(1, 0, 1), asm::jolt_success()],
        &[],
        StrtabOrder::GnuLd,
    );
    let capacity = 8_u64 << 5;
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: capacity,
        stack_size: 4096,
        heap_size: 4096,
        program_size: Some(4096),
    };
    let row = rows::advice_fixture(Configuration::RV64I)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let (pre, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        memory,
        DecodeMode::Strict,
        (),
        false,
        Configuration::RV64I,
        &admission,
    )?;
    let out = trace_adapt(
        &elf,
        &[],
        &admitted.memory_config(),
        DecodeMode::Strict,
        pre.bytecode(),
        &pre.image(),
        admitted.image().entry_address,
    )?;
    let stall =
        CycleFacts::stall(pre.bytecode(), out.trace.final_pc()).ok_or("missing stall fact")?;
    let mut facts = out.trace.facts;
    facts.resize(facts.len().max(32), stall);
    let statement = Statement {
        continuation: None,
        device: out.device,
    };
    let region = AdviceRegion::new(&statement.device.memory_layout, capacity)?;
    let mut shape = Shape::new(5, 1, Vec::new());
    shape.continuation_advice(region)?;
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;

    let mut rows = vec![[0_u64; ROW_WORDS]; 1 << region.geometry().log_rows];
    rows[0][0] = 0x1122_3344_5566_7788;
    let rows: Arc<[[u64; ROW_WORDS]]> = Arc::from(rows);
    let mut commit_tx: BinaryJoltTranscript = region.commit_session()?;
    let advice_layout = shape
        .advice_layout()
        .ok_or("advice layout should be declared")?;
    let (commitment, oracle) =
        advice_layout.commit_model(session.context(), region, &rows, &mut commit_tx)?;
    let generation = session.snapshots.allocate_advice_generation();
    let identity = AdviceIdentity::new(region, commitment)?;
    let mismatched = ResidentAdviceCommitment::new(
        identity,
        generation + 98,
        AdviceCommitmentState::Device(Box::new(ResidentAdvice {
            region,
            generation,
            oracle,
        })),
    )?;
    let prover_backend = BinaryJoltBackend::optimized();
    let params = ParameterSet::default();
    let mut prover = ChunkBuilder::new(
        &pre,
        &statement,
        TraceExponent::literal::<5>(),
        None,
        &params,
    )?
    .with_resident_untrusted_advice(
        mismatched,
        &[(region.start_word(), 0x1122_3344_5566_7788)],
        1,
        &session,
    )?
    .into_prover_with_backend(&prover_backend, &session)?;
    let mut result = Ok(None);
    for fact in facts {
        if let Err(err) = prover.push(fact) {
            result = Err(err);
            break;
        }
    }
    if result.is_ok() {
        result = prover.finish().map(Some);
    }
    let Err(err) = result else {
        return Err(
            "streaming prover must reject mismatched resident advice wrapper generation".into(),
        );
    };
    let ChunkingError::Prover(BinaryJoltProverError::Device(inner)) = &err else {
        return Err(format!("expected Device(AdviceDeviceError::Binding), got {err:?}").into());
    };
    assert!(
        matches!(
            inner.downcast_ref::<AdviceDeviceError>(),
            Some(AdviceDeviceError::Binding)
        ),
        "expected AdviceDeviceError::Binding from prover/advice.rs, got {err:?}"
    );
    Ok(())
}
