use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::prover::{prove_admitted_in, CpuBackend, ProvingBackend};
use binary_jolt_prover::test_programs::asm;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::params::ParameterSet;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
use tracing::{dispatcher::with_default, span::Id, Dispatch, Subscriber};
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;

use super::FamilyCapacity;
use crate::device::{ExpandCapacity, Shape};
use crate::stage_audit_fixture::{prepare_elf, Fixture};
use crate::CudaBackend;

#[derive(Clone, Default)]
struct Reduction {
    replays: Arc<AtomicUsize>,
    dense: Arc<AtomicUsize>,
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Reduction {
    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        let span = ctx.span(id).unwrap();
        if span.name() == "cuda.reduce_cycles.replay" {
            let _ = self.replays.fetch_add(1, Ordering::Relaxed);
        }
        if span.name() == "mext.reduce_cycles.setup.banks" {
            let _ = self.dense.fetch_add(1, Ordering::Relaxed);
        }
        if let Some((stage, "cpu")) = span.name().rsplit_once('.') {
            assert!(
                !stage.starts_with("cuda.reduce_cycles")
                    && !span
                        .scope()
                        .any(|parent| parent.name() == "rv64i.reduce.cycles"),
                "{}",
                span.name()
            );
        }
    }
}

fn prove(fixture: &Fixture, backend: &impl ProvingBackend) -> Result<Vec<u8>, Box<dyn Error>> {
    let proof = prove_admitted_in(
        &fixture.preprocessing,
        &fixture.statement,
        &fixture.witness,
        None,
        &BinaryJoltBackend::optimized(),
        backend,
        &ParameterSet::default(),
        SourcePreparation::Cpu,
        |_| {},
    )?;
    let verifier = fixture.preprocessing.verifier();
    verify(VerifyRequest::bytes(
        verifier,
        &fixture.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))?;
    Ok(proof)
}

pub(super) fn parity() -> Result<(), Box<dyn Error>> {
    let words = [
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, -21),
        asm::addi(4, 0, 3),
        0x0241_0433,
        asm::jolt_success(),
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let (fixture, _) = prepare_elf(&elf, Configuration::RV64I.with(Addon::M), 8)?;
    // Keep both dispatchers live. With one thread-local subscriber, a
    // concurrent test can register a shared callsite as disabled for everyone.
    let reference = Reduction::default();
    let device_spans = Reduction::default();
    let cpu_dispatch = Dispatch::new(tracing_subscriber::registry().with(reference.clone()));
    let device_dispatch = Dispatch::new(tracing_subscriber::registry().with(device_spans.clone()));
    let cpu = with_default(&cpu_dispatch, || prove(&fixture, &CpuBackend))?;
    assert_eq!(reference.dense.load(Ordering::Relaxed), 1);
    let checked = CheckedInputs::of_statement(
        fixture.preprocessing.verifier(),
        &fixture.statement,
        fixture.witness.trace_exponent()?,
        fixture.witness.layout().log_K_ram() as u8,
        fixture.witness.final_pc(),
    )?;
    let mut shape = Shape::new(8, 1, vec![0]);
    shape.expand(ExpandCapacity::for_trace(
        8,
        false,
        fixture.witness.bytecode().rows().len(),
    ))?;
    if cfg!(feature = "cuda") {
        shape.commit(&CheckedCommitShape::trace(
            BitsGeometry { log_rows: 8 },
            ParameterSet::default(),
            checked.trace_opening(),
        )?)?;
    }
    shape.reduce_cycles(
        checked.layout(),
        Some(FamilyCapacity {
            job_fields: 1 << 16,
            const_fields: 1 << 16,
            work_fields: 1 << 16,
        }),
    )?;
    #[cfg(feature = "cuda")]
    let device = CudaBackend::new(0, &shape)?;
    #[cfg(not(feature = "cuda"))]
    let device = CudaBackend::emulated(&shape)?;
    let session = device.session(&shape)?;
    with_default(&device_dispatch, || -> Result<(), Box<dyn Error>> {
        for _ in 0..2 {
            assert_eq!(prove(&fixture, &session)?, cpu);
        }
        Ok(())
    })?;
    assert_eq!(device_spans.replays.load(Ordering::Relaxed), 2);
    assert_eq!(device_spans.dense.load(Ordering::Relaxed), 0);
    assert_eq!(session.reduce_cycles_work(), 2);
    Ok(())
}
