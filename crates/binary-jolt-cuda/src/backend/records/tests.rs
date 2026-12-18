#![expect(
    clippy::unwrap_used,
    reason = "fixture and parity failures fail the test"
)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::prover::{prove_admitted_in, CpuBackend, ProvingBackend};
use binary_jolt_prover::test_programs::asm;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::proof::inspect;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::params::ParameterSet;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
use tracing::span::Id;
use tracing::Subscriber;
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;

use crate::device::ExpandCapacity;
use crate::stage_audit_fixture::{prepare_elf, Fixture};
use crate::{CudaBackend, DeviceTelemetry, Shape};

// A pinned upload must fit an expansion checkpoint and the static table.
const LOG_T: u8 = 8;
const MUL: u32 = (1 << 25) | (4 << 20) | (2 << 15) | (8 << 7) | 0x33;

fn prepare(instructions: &[u32]) -> Fixture {
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, -21),
        asm::addi(4, 0, 3),
    ];
    words.extend_from_slice(instructions);
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let (fixture, _) = prepare_elf(&elf, Configuration::RV64I.with(Addon::M), LOG_T).unwrap();
    fixture
}

fn prove(fixture: &Fixture, proving: &impl ProvingBackend) -> Vec<u8> {
    let proof = prove_admitted_in(
        &fixture.preprocessing,
        &fixture.statement,
        &fixture.witness,
        None,
        &BinaryJoltBackend::optimized(),
        proving,
        &ParameterSet::default(),
        SourcePreparation::Cpu,
        |_| {},
    )
    .unwrap();
    let verifier = fixture.preprocessing.verifier();
    verify(VerifyRequest::bytes(
        verifier,
        &fixture.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    proof
}

struct Submission {
    name: &'static str,
    counts: Arc<Counts>,
}

#[derive(Default)]
struct Counts {
    launches: AtomicU64,
    fallbacks: AtomicU64,
}

impl<S: Subscriber + for<'lookup> LookupSpan<'lookup>> Layer<S> for Submission {
    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else {
            return;
        };
        match span.name() {
            name if name == self.name => span.extensions_mut().insert(DeviceTelemetry::now()),
            "cuda.memory.bytecode.cpu" | "cuda.memory.bytecode.record_check.cpu" => {
                let _ = self.counts.fallbacks.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            if let Some(before) = span.extensions_mut().remove::<DeviceTelemetry>() {
                let _ = self.counts.launches.fetch_add(
                    DeviceTelemetry::now().since(before).launches,
                    Ordering::Relaxed,
                );
            }
        }
    }
}

// keep: (d) singleton and multi-row M checks in bytecode preserve verified CPU proof bytes and submit CUDA work
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn device_record_checks_match_cpu_bytes() {
    for instructions in [&[MUL][..], &[MUL, MUL | (1 << 12), MUL | 8]] {
        let fixture = prepare(instructions);
        let cpu = prove(&fixture, &CpuBackend);
        let header = inspect(&cpu, fixture.preprocessing.verifier(), &fixture.statement).unwrap();
        let coverage = header.counts().unwrap();
        assert_eq!(
            coverage.integer_counts.iter().sum::<u64>(),
            instructions.len() as u64
        );
        let verifier = fixture.preprocessing.verifier();
        let checked = CheckedInputs::of_statement(
            verifier,
            &fixture.statement,
            fixture.witness.trace_exponent().unwrap(),
            fixture.witness.layout().log_K_ram() as u8,
            fixture.witness.final_pc(),
        )
        .unwrap()
        .with_integer_counts(&coverage.integer_counts)
        .unwrap();
        let placement = checked.families().integer_placement().unwrap();
        assert_eq!(
            placement.log_records(),
            Some(instructions.len().next_power_of_two().ilog2()),
            "{instructions:?}"
        );
        let log_rows = placement.geometry().log_rows();
        let log_t = u32::from(LOG_T);
        let sheets = placement.geometry().committed_sheets();
        let mut shape = Shape::new(log_t, sheets as u32, Vec::new());
        let commit = CheckedCommitShape::trace(
            BitsGeometry { log_rows },
            ParameterSet::default(),
            checked.trace_opening(),
        )
        .unwrap();
        shape.commit(&commit).unwrap();
        shape.outer(1 << log_t).unwrap();
        shape
            .expand(ExpandCapacity::for_trace(
                log_t,
                false,
                fixture.witness.bytecode().rows().len(),
            ))
            .unwrap();
        shape
            .memory_bytecode(checked.layout().log_K_bytecode())
            .unwrap();
        shape.records(placement).unwrap();

        let device = CudaBackend::new(0, &shape).unwrap();
        let session = device.session(&shape).unwrap();
        let counts = Arc::new(Counts::default());
        let subscriber = tracing_subscriber::registry().with(Submission {
            name: "cuda.memory.bytecode.record_check",
            counts: Arc::clone(&counts),
        });
        let gpu = tracing::subscriber::with_default(subscriber, || prove(&fixture, &session));
        assert_eq!(cpu, gpu, "{instructions:?}");
        assert_eq!(session.expansions(), 1, "{instructions:?}");
        assert_eq!(session.memory_work().bytecode, 1, "{instructions:?}");
        assert_eq!(session.memory_fallbacks().bytecode, 0, "{instructions:?}");
        assert!(
            session.memory_telemetry().bytecode.launches > 0,
            "{instructions:?}"
        );
        assert!(
            counts.launches.load(Ordering::Relaxed) > 0,
            "{instructions:?}"
        );
        assert_eq!(
            counts.fallbacks.load(Ordering::Relaxed),
            0,
            "{instructions:?}"
        );
    }
}
