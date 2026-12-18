#![expect(
    clippy::unwrap_used,
    reason = "fixture and proof failures fail the tests"
)]

use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::bitz::front::IntegerRun;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::continuation::capacity::{CapacityPolicy, CapacityRule};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::backend::BitzInput;
use binary_jolt_prover::prover::{
    prove_admitted_in, CpuBackend, ProverPreprocessing, ProvingBackend,
};
use binary_jolt_prover::test_programs::asm;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::{
    inspect_checked,
    stream::{ProofReads, ReadSection},
};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::{PreparedTranscript, RecordedTranscript};
use binary_jolt_verifier::verifier::{
    replay_bytes, verify, ByteAdmission, Bytes, Single, VerifyRequest,
};
use binary_jolt_verifier::whir::{params::ParameterSet, WhirBits};

use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use std::fmt::Debug;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
use tracing::field::{Field, Visit};

use crate::device::{whir, ExpandCapacity};
use crate::{fits, CudaBackend, DeviceTelemetry, Shape};
#[cfg(feature = "cuda")]
use crate::{DeviceWork, MemoryWork};

const SYNCCHECK_LOG_T: u8 = 7;
const SYNCCHECK_PREFIX: usize = 16;

#[derive(Clone, Copy)]
enum FixtureSize {
    Mixed,
    Synccheck,
    Exempt,
    Multilevel,
}

struct Fixture {
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    witness: BinaryJoltWitness,
}

impl Fixture {
    fn new(mode: ProgramMode, size: FixtureSize) -> Self {
        const MUL: u32 = 0x0241_0533; // mul x10, x2, x4
        const DIV: u32 = 0x0241_45b3; // div x11, x2, x4
        const REM: u32 = 0x0241_6633; // rem x12, x2, x4
        let mut words = vec![
            0x0000_0a17, // auipc x20, 0
            0xff8a_0a13, // addi x20, x20, -8
            0xfe90_0113, // addi x2, x0, -23
            0x0030_0213, // addi x4, x0, 3
        ];
        let (mul, div, rem) = match size {
            FixtureSize::Exempt => {
                // A two-row program forces a single affine one-bit Bytecode digit.
                words.clear();
                words.push(DIV);
                (0, 1, 0)
            }
            FixtureSize::Multilevel => {
                // The fixture exercises the tiered schedule with 3,587 records.
                // Unroll each opcode's loop so the trace fits in 4,096 cycles.
                const UNROLL: i32 = 32;
                for (word, blocks) in [(MUL, 32), (DIV, 16), (REM, 64)] {
                    words.push(asm::addi(13, 0, blocks));
                    words.extend(std::iter::repeat_n(word, UNROLL as usize));
                    words.push(asm::addi(13, 13, -1));
                    words.push(asm::bne(13, 0, -4 * (UNROLL + 1)));
                    words.push(word);
                }
                (1025, 513, 2049)
            }
            FixtureSize::Mixed => {
                words.extend([
                    asm::addi(13, 0, 3),
                    MUL,
                    DIV,
                    REM,
                    asm::addi(13, 13, -1),
                    asm::bne(13, 0, -16),
                ]);
                (3, 3, 3)
            }
            FixtureSize::Synccheck => {
                words.extend([MUL, DIV, REM]);
                (1, 1, 1)
            }
        };
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let config = Configuration::RV64I.with(Addon::M);
        let descriptor_mode = match mode {
            ProgramMode::Public => 1,
            ProgramMode::Committed => 2,
        };
        let row = rows::fixture(config, descriptor_mode).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let memory = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 4096,
            heap_size: 0x4000,
            program_size: None,
        };
        let program =
            preprocess_with_configuration(&elf, memory, DecodeMode::Strict, config).unwrap();
        let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
            program.bytecode,
            program.image,
            MachineConfig {
                program: mode,
                ..Default::default()
            },
            (),
            row.digest(),
            &admission,
            program.entry_pc,
        )
        .unwrap();
        let meta = preprocessing.verifier().program().metadata();
        let image_end = meta.image_start + (1_u64 << meta.geometry.log_image_words());
        let ram_start = (RAM_START_ADDRESS - meta.lowest_address) / 8;
        let memory = MemoryConfig {
            program_size: Some(
                program
                    .memory_config
                    .program_size
                    .unwrap_or(0)
                    .max(8 * (image_end - ram_start)),
            ),
            ..program.memory_config
        };
        let mut output = trace_adapt(
            &elf,
            &[],
            &memory,
            DecodeMode::Strict,
            preprocessing.bytecode(),
            &preprocessing.image(),
            program.entry_pc,
        )
        .unwrap();
        if matches!(size, FixtureSize::Synccheck | FixtureSize::Exempt) {
            // Pad to the first 32-lane trace schedule without adding M records.
            assert!(output.trace.facts.len() <= 1 << SYNCCHECK_LOG_T);
            let stall =
                CycleFacts::stall(preprocessing.bytecode(), output.trace.final_pc()).unwrap();
            output.trace.facts.resize(1 << SYNCCHECK_LOG_T, stall);
        }
        let statement = Statement {
            continuation: None,
            device: output.device,
        };
        let log_ram = output
            .trace
            .log_K_ram
            .max((image_end - 1).bit_width() as u8);
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            TraceExponent::try_from(u64::from(output.trace.log_T())).unwrap(),
            log_ram,
            output.trace.final_pc(),
        )
        .unwrap();
        let witness = BinaryJoltWitness::from_facts(
            checked.layout().clone(),
            preprocessing.statics().bytecode.clone(),
            &output.trace.facts,
            preprocessing.initial_ram(&checked),
        )
        .unwrap()
        // Ladder capacities for the multilevel fixture exceed its 4,096 cycles.
        .with_capacity_policy(CapacityPolicy::Rule(CapacityRule::Exact));
        let actual = witness.integer_records().unwrap().counts();
        let expected = MOpcode::ALL.map(|opcode| match opcode {
            MOpcode::MUL => mul,
            MOpcode::DIV => div,
            MOpcode::REM => rem,
            _ => 0,
        });
        assert_eq!(actual, expected);
        Self {
            preprocessing,
            statement,
            witness,
        }
    }

    fn prove(&self, backend: &impl ProvingBackend) -> Vec<u8> {
        let proof = prove_admitted_in(
            &self.preprocessing,
            &self.statement,
            &self.witness,
            None,
            &BinaryJoltBackend::optimized(),
            backend,
            &ParameterSet::default(),
            SourcePreparation::Cpu,
            |_| {},
        )
        .unwrap();
        verify(self.request(&proof)).unwrap();
        proof
    }

    fn request<'a>(
        &'a self,
        proof: &'a [u8],
    ) -> VerifyRequest<WhirBits, Bytes<'a, WhirBits>, Single> {
        VerifyRequest::bytes(
            self.preprocessing.verifier(),
            &self.statement,
            proof,
            ByteAdmission::Execution,
            Single::default(),
        )
    }

    fn checked<'a>(&'a self, proof: &'a [u8]) -> CheckedInputs<'a, WhirBits> {
        inspect_checked(proof, self.preprocessing.verifier(), &self.statement).unwrap()
    }

    fn checked_multilevel<'a>(&'a self, proof: &'a [u8]) -> CheckedInputs<'a, WhirBits> {
        let checked = self.checked(proof);
        assert_eq!(checked.log_T(), 12);
        let prepared = checked.prepared_integer().unwrap();
        assert_eq!(prepared.plan().unwrap().schedule.levels.len(), 4);
        let source = prepared.auxiliary().unwrap();
        assert_eq!(
            source
                .schedule()
                .unwrap()
                .levels()
                .first()
                .unwrap()
                .lanes()
                .unwrap(),
            32
        );
        checked
    }
}

fn session_shape<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> Shape {
    let log_t = checked.log_T() as u32;
    let log_sheets = checked.families().placement().log_committed_sheets();
    Shape::new(log_t, 1 << log_sheets, Vec::new())
}

// keep: (d) a host-emulated session preserves the complete M proof through its CPU fallback
#[cfg(not(feature = "cuda"))]
#[test]
fn host_m_bitz_session_matches_cpu() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let fixture = Fixture::new(mode, FixtureSize::Mixed);
        let cpu = fixture.prove(&CpuBackend);
        let checked = fixture.checked(&cpu);
        assert!(checked.prepared_integer().unwrap().plan().is_some());
        let shape = session_shape(&checked);
        let backend = CudaBackend::emulated(&shape).unwrap();
        let session = backend.session(&shape).unwrap();
        let (gpu, work) = proof_work(|| fixture.prove(&session));
        assert_eq!(work.cycles, None);
        assert_eq!(work.grind.unwrap_or_default(), DeviceTelemetry::default());
        assert_eq!(gpu, cpu);
        assert_eq!(session.bitz_runs(), 0);
    }
}

// keep: (b) single-record endpoints and multi-tile sparse rounds must agree with the CPU through router exit
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
#[test]
fn sparse_rounds_match_cpu_on_native_fixtures() {
    use crate::backend::outer::tests::sparse_probe;
    for size in [FixtureSize::Synccheck, FixtureSize::Multilevel] {
        let fixture = Fixture::new(ProgramMode::Committed, size);
        let proof = fixture.prove(&sparse_probe());
        assert_eq!(proof, fixture.prove(&CpuBackend));
    }
}

fn folded_shape<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
) -> (Shape, CheckedCommitShape) {
    let geometry = BitsGeometry {
        log_rows: checked.log_T() + checked.families().placement().log_committed_sheets(),
    };
    let commit =
        CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())
            .unwrap()
            .with_hash_suite(checked.preprocessing().hash_suite());
    let mut shape = session_shape(checked);
    shape.commit(&commit).unwrap();
    shape.bitz(checked.prepared_integer().unwrap()).unwrap();
    (shape, commit)
}

// keep: (b) the synccheck fixture reaches the device commit and native BitZ admission gates
#[test]
fn host_m_bitz_synccheck_fixture_admits_device_trace_and_bitz() {
    use crate::device::ConstantSuffix;
    use binary_jolt_prover::plane::WitnessTraceRef;

    struct CheckNativeArithmetic;

    impl ProvingBackend for CheckNativeArithmetic {
        type Oracle<S: BitsCommitmentProver> = S::DispatchState;
        type Resident = ();

        fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> Self::Oracle<S> {
            state
        }

        fn host_state<S: BitsCommitmentProver>(
            state: Self::Oracle<S>,
        ) -> Result<S::DispatchState, Self::Oracle<S>> {
            Ok(state)
        }

        fn prove_bitz_stream<S: BitsCommitmentScheme, T: PreparedTranscript>(
            &self,
            checked: &CheckedInputs<'_, S>,
            input: BitzInput<'_>,
            transcript: &mut T,
            wire: &mut WireOutput,
        ) -> Result<IntegerRun, BinaryJoltProverError> {
            assert_eq!(S::BACKEND_ID, Some(1));
            assert!(matches!(input, BitzInput::Prepared(slot) if slot.has_native_arithmetic()));
            assert!(transcript.device_duplex().unwrap().is_some());
            let (shape, commit) = folded_shape(checked);
            let device_plan = fits(&shape).unwrap();
            assert!(whir::admits(&device_plan, &commit));
            assert!(shape.bitz_layouts().is_some());
            let integer = checked.prepared_integer().unwrap();
            let plan = integer.plan().unwrap();
            assert_eq!(plan.schedule.levels.len(), 1);
            assert!(checked
                .sparse_geometry()
                .unwrap()
                .degrees()
                .next()
                .is_some());
            CpuBackend.prove_bitz_stream(checked, input, transcript, wire)
        }
    }

    let fixture = Fixture::new(ProgramMode::Committed, FixtureSize::Synccheck);
    let cycles = fixture.witness.cycle_count();
    assert_eq!(cycles, 1 << SYNCCHECK_LOG_T);
    let suffix = match fixture.witness.trace() {
        WitnessTraceRef::Narrow(t) => ConstantSuffix::of_reader(&t.reader(), cycles),
        WitnessTraceRef::Wide(t) => ConstantSuffix::of_reader(&t.reader(), cycles),
    };
    assert_eq!(suffix.unwrap().start, SYNCCHECK_PREFIX);
    let proof = fixture.prove(&CheckNativeArithmetic);
    assert!(has_outer_nonce(&fixture, &proof));
    let checked = fixture.checked(&proof);
    let shape = strict_shape(&fixture, &checked);
    let empty = CheckedInputs::of_integer_header(
        fixture.preprocessing.verifier(),
        &fixture.statement,
        checked.trace_exponent(),
        checked.layout().log_K_ram().try_into().unwrap(),
        &checked.families().exponents(),
        fixture.witness.final_pc(),
        &[0; MOpcode::ALL.len()],
    )
    .unwrap();
    assert!(shape.check_binding(&empty).is_err());
}

// keep: (c) strict admission must keep the one-bit Bytecode digit in both program modes
#[test]
fn host_m_bitz_exempt_digit_admits_strict_shape() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let fixture = Fixture::new(mode, FixtureSize::Exempt);
        let proof = fixture.prove(&CpuBackend);
        let checked = fixture.checked(&proof);
        assert_exempt(&checked);
        let _ = strict_shape(&fixture, &checked);
    }
}

fn assert_exempt(checked: &CheckedInputs<'_, WhirBits>) {
    let digits = checked.layout().bytecode_ra();
    assert_eq!(digits.len(), 1);
    assert_eq!(digits[0].bits(), 1);
    assert!(!digits[0].needs_mirror());
}

fn strict_shape(fixture: &Fixture, checked: &CheckedInputs<'_, WhirBits>) -> Shape {
    let commit = CheckedCommitShape::trace(
        BitsGeometry {
            log_rows: checked.families().placement().log_rows(),
        },
        ParameterSet::default(),
        checked.trace_opening(),
    )
    .unwrap()
    .with_hash_suite(fixture.preprocessing.hash_suite());
    let capacity = ExpandCapacity::for_trace(
        checked.log_T() as u32,
        false,
        fixture.preprocessing.bytecode().rows().len(),
    );
    let shape = Shape::rv64im(
        &fixture.preprocessing,
        checked.families(),
        &commit,
        capacity,
        fixture.witness.cycle_count(),
    )
    .unwrap();
    assert!(shape.requires_device());
    shape.check_binding(checked).unwrap();
    assert!(shape.bitz_layouts().is_some() && shape.holds_record_rows());
    assert_eq!(
        shape.auxiliary_slots().is_some(),
        checked.prepared_integer().unwrap().auxiliary().is_some()
    );
    assert!(whir::admits(&fits(&shape).unwrap(), &commit));
    shape
}

// keep: (b) shared slot rows can still produce distinct mapped terms at router.cycles.
#[cfg(not(feature = "cuda"))]
#[test]
fn host_m_bitz_projection_fits_real_directory() {
    use crate::device::schedule::router_cycles::bridge::ProjectionProbe;

    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        for size in [
            FixtureSize::Exempt,
            FixtureSize::Synccheck,
            FixtureSize::Multilevel,
        ] {
            let fixture = Fixture::new(mode, size);
            let probe = ProjectionProbe::default();
            let proof = fixture.prove(&probe);
            probe.check(&strict_shape(&fixture, &fixture.checked(&proof)));
        }
    }
}

// keep: (b) the M bridge must reserve every packed read of the single- and multi-level BitZ fixtures
#[cfg(not(feature = "cuda"))]
#[test]
fn host_m_bitz_bridge_admits_packed_reduction() {
    use crate::continuation_plan::bridge::IntegerBridgeCapacity;

    for size in [FixtureSize::Synccheck, FixtureSize::Multilevel] {
        let fixture = Fixture::new(ProgramMode::Committed, size);
        let cpu = fixture.prove(&CpuBackend);
        let checked = fixture.checked(&cpu);
        let bridge = IntegerBridgeCapacity::new(
            checked.families().integer_placement().unwrap(),
            checked.prepared_integer().unwrap(),
        )
        .unwrap();
        let mut shape = session_shape(&checked);
        shape
            .expand(ExpandCapacity::for_trace(
                checked.log_T() as u32,
                false,
                fixture.preprocessing.bytecode().rows().len(),
            ))
            .unwrap();
        shape
            .reduce_cycles(checked.layout(), bridge.reduce_family)
            .unwrap();
        let backend = CudaBackend::emulated(&shape).unwrap();
        let session = backend.session(&shape).unwrap();
        let proof = fixture.prove(&session);
        assert_eq!(proof, cpu);
        assert_eq!(session.reduce_cycles_work(), 1);
    }
}

// keep: (b) the complete arena declaration lowers the mixed fixture's sparse schedule before device setup
#[test]
fn host_m_bitz_lowers_mixed_shape() {
    let fixture = Fixture::new(ProgramMode::Committed, FixtureSize::Mixed);
    let proof = fixture.prove(&CpuBackend);
    let checked = fixture.checked(&proof);
    assert!(checked
        .sparse_geometry()
        .unwrap()
        .degrees()
        .next()
        .is_some());
    let (shape, _) = folded_shape(&checked);
    assert!(shape.bitz_layouts().is_some());
    assert!(fits(&shape).is_ok());
}

fn has_outer_nonce(fixture: &Fixture, proof: &[u8]) -> bool {
    let checked = fixture.checked(proof);
    let schedule = &checked.prepared_integer().unwrap().plan().unwrap().schedule;
    let mut prime = None;
    let reads = ProofReads::capture(|| {
        let transcript = replay_bytes::<RecordedTranscript, _>(fixture.request(proof))?;
        prime = transcript.script().integer_query.get().map(|&(_, q)| q);
        Ok(())
    })
    .unwrap();
    let bits = schedule
        .prime
        .fq_grind(schedule.sites, prime.unwrap())
        .unwrap()
        .joint;
    if bits == 0 {
        return false;
    }
    let first = reads.residue_round_offsets().next().unwrap();
    let found = reads
        .nonce_offsets()
        .any(|(at, n)| at + 8 == first && n.get() == bits);
    assert!(found);
    true
}

#[derive(Clone, Copy, Default)]
struct ProofWork {
    auxiliary: u64,
    opening: u64,
    payload: u64,
    grind: Option<DeviceTelemetry>,
    cycles: Option<u64>,
}

impl Visit for ProofWork {
    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "cycles" {
            assert!(
                self.cycles.replace(value).is_none(),
                "duplicate outer submission"
            );
        }
    }

    fn record_debug(&mut self, _: &Field, _: &dyn Debug) {}
}

fn proof_work<R>(prove: impl FnOnce() -> R) -> (R, ProofWork) {
    use std::sync::{Arc, Mutex};
    use tracing::span::{Attributes, Id};
    use tracing::Subscriber;
    use tracing_subscriber::layer::{Context, Layer};
    use tracing_subscriber::prelude::*;
    use tracing_subscriber::registry::LookupSpan;

    struct Entered(DeviceTelemetry);
    struct Launches(Arc<Mutex<ProofWork>>);

    impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Launches {
        fn on_new_span(&self, attrs: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
            if attrs.metadata().name() == "cuda.outer.resident.submit" {
                attrs.record(&mut *self.0.lock().unwrap());
            }
        }

        fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
            if let Some(span) = ctx.span(id).filter(|span| {
                matches!(
                    span.name(),
                    "bitz.auxiliary_commit"
                        | "rv64i.integer.open"
                        | "bitz.witness.payload"
                        | "bitz.grind_outer"
                )
            }) {
                span.extensions_mut()
                    .insert(Entered(DeviceTelemetry::local()));
            }
        }

        fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
            let Some(span) = ctx.span(id) else { return };
            let Some(Entered(start)) = span.extensions_mut().remove::<Entered>() else {
                return;
            };
            let work = DeviceTelemetry::local().since(start);
            let mut observed = self.0.lock().unwrap();
            match span.name() {
                "bitz.auxiliary_commit" => observed.auxiliary = work.launches,
                "rv64i.integer.open" => observed.opening = work.launches,
                "bitz.witness.payload" => {
                    assert_eq!(work.h2d_bytes, 0, "resident BitZ record upload");
                    assert_eq!(work.d2h_bytes, 0, "resident BitZ record download");
                    observed.payload = work.launches;
                }
                "bitz.grind_outer" => assert!(observed.grind.replace(work).is_none()),
                _ => unreachable!(),
            }
        }
    }

    let observed = Arc::new(Mutex::new(ProofWork::default()));
    let subscriber = tracing_subscriber::registry().with(Launches(Arc::clone(&observed)));
    let result = tracing::subscriber::with_default(subscriber, prove);
    let work = *observed.lock().unwrap();
    (result, work)
}

// keep: (e) strict proofs must refuse a host producer before touching its slot or transcript
#[cfg(not(feature = "cuda"))]
#[test]
fn strict_bitz_rejects_host_auxiliary_rows() {
    use crate::CapabilityMiss;
    use binary_jolt_verifier::transcript::recorded_fixture;

    let fixture = Fixture::new(ProgramMode::Committed, FixtureSize::Multilevel);
    let proof = fixture.prove(&CpuBackend);
    let checked = fixture.checked_multilevel(&proof);
    let shape = strict_shape(&fixture, &checked);
    let source = checked.prepared_integer().unwrap().auxiliary().unwrap();
    let backend = CudaBackend::emulated(&shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let slot = &shape.auxiliary_slots().unwrap()[0];
    let _held = slot.reserve(session.context()).unwrap();
    let label = b"strict-auxiliary";
    let mut transcript = recorded_fixture(label);
    let before = DeviceTelemetry::local();
    let result = session.commit_bitz_auxiliary(source, Vec::new().into(), &mut transcript);
    assert_eq!(DeviceTelemetry::local(), before);
    assert!(matches!(result, Err(BinaryJoltProverError::Device(error))
        if error.downcast_ref() == Some(&CapabilityMiss::Stage { stage: "bitz.auxiliary.host_rows" })));
    assert_eq!(transcript.events(), recorded_fixture(label).events());
}

// keep: (d) public folded M matches the CPU proof bytes, including the 32-symbol auxiliary opening
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_m_bitz_session_matches_cpu_public() {
    device_m_bitz_parity(ProgramMode::Public, FixtureSize::Multilevel);
    device_m_bitz_parity(ProgramMode::Public, FixtureSize::Exempt);
}

// keep: (d) committed folded M matches the CPU proof bytes, including the 32-symbol auxiliary opening
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_m_bitz_session_matches_cpu_committed() {
    device_m_bitz_parity(ProgramMode::Committed, FixtureSize::Multilevel);
    device_m_bitz_parity(ProgramMode::Committed, FixtureSize::Exempt);
}

// keep: (d) the sanitized public session checks full proof parity on a single-level trace
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_m_bitz_session_matches_cpu_public_sanitizer() {
    device_m_bitz_parity(ProgramMode::Public, FixtureSize::Synccheck);
}

// keep: (d) the sanitized committed session checks full proof parity on a single-level trace
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_m_bitz_session_matches_cpu_committed_sanitizer() {
    device_m_bitz_parity(ProgramMode::Committed, FixtureSize::Synccheck);
}

// keep: (d) synccheck covers a complete single-level folded M proof
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_m_bitz_session_synccheck() {
    device_m_bitz_parity(ProgramMode::Committed, FixtureSize::Synccheck);
}

#[cfg(feature = "cuda")]
fn device_m_bitz_parity(mode: ProgramMode, size: FixtureSize) {
    let fixture = Fixture::new(mode, size);
    let multilevel = matches!(size, FixtureSize::Multilevel);
    let cpu = fixture.prove(&CpuBackend);
    let checked = if multilevel {
        fixture.checked_multilevel(&cpu)
    } else {
        let checked = fixture.checked(&cpu);
        let integer = checked.prepared_integer().unwrap();
        assert_eq!(integer.plan().unwrap().schedule.levels.len(), 1);
        checked
    };
    if matches!(size, FixtureSize::Exempt) {
        assert_exempt(&checked);
    }
    let shape = strict_shape(&fixture, &checked);
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let committed = mode == ProgramMode::Committed;
    assert_eq!(session.stage_image(&fixture.preprocessing), committed);
    let (device, work) = proof_work(|| fixture.prove(&session));
    if multilevel {
        assert!(work.auxiliary > 0, "bitz.auxiliary_commit must launch");
        assert!(work.opening > 0, "rv64i.integer.open must launch");
    }
    assert!(work.payload > 0, "resident BitZ gather must launch");
    if matches!(size, FixtureSize::Synccheck) {
        assert_eq!(work.cycles, Some(SYNCCHECK_PREFIX as u64));
        assert!(has_outer_nonce(&fixture, &cpu));
    }
    let grind = if has_outer_nonce(&fixture, &cpu) {
        DeviceTelemetry {
            launches: 1,
            graph_nodes: 0,
            h2d_bytes: 224,
            d2h_bytes: 224,
            ..DeviceTelemetry::default()
        }
    } else {
        DeviceTelemetry::default()
    };
    assert_eq!(work.grind, Some(grind), "bitz.grind_outer");
    assert!(
        matches!(session.executions().as_slice(), [proof] if proof.complete() && proof.integer && proof.image == committed)
    );
    assert_eq!(session.bitz_runs(), 1);
    assert_eq!(
        session.device_work(),
        DeviceWork {
            ingress: 1,
            commits: 1,
            openings: 1,
            outer: 1
        }
    );
    assert_eq!(session.expansions(), 1);
    assert_eq!(session.resident_outer_runs(), 1);
    assert_eq!(session.outer_decline(), None);
    assert_eq!(session.router_slots_work(), 1);
    assert_eq!(session.router_cycles_work(), 1);
    assert_eq!(session.reduce_cycles_work(), 1);
    assert_eq!(
        session.memory_work(),
        MemoryWork {
            read: 1,
            image: usize::from(committed),
            value: 1,
            bytecode: 1
        }
    );
    assert_eq!(session.memory_fallbacks(), MemoryWork::default());
    assert_eq!(device, cpu);
}

// keep: (e) the verifier rejects corrupt arithmetic and auxiliary opening bytes in a public proof
#[test]
fn public_m_bitz_rejects_tampering() {
    bitz_rejects_tampering(ProgramMode::Public);
}

// keep: (e) the verifier rejects corrupt arithmetic and auxiliary opening bytes in a committed proof
#[test]
fn committed_m_bitz_rejects_tampering() {
    bitz_rejects_tampering(ProgramMode::Committed);
}

fn bitz_rejects_tampering(mode: ProgramMode) {
    let fixture = Fixture::new(mode, FixtureSize::Multilevel);
    // The device parity tests compare this fixture's full proof bytes.
    let mut proof = fixture.prove(&CpuBackend);
    let checked = fixture.checked_multilevel(&proof);
    let _ = strict_shape(&fixture, &checked);
    let reads = ProofReads::capture(|| verify(fixture.request(&proof))).unwrap();
    let at = reads.residue_round_offsets().next().unwrap();
    let mut corrupt = proof.clone();
    corrupt[at..at + 16].copy_from_slice(&u128::MAX.to_le_bytes());
    assert!(verify(fixture.request(&corrupt)).is_err());
    let opening = reads.section_start(ReadSection::AuxiliaryOpening).unwrap();
    proof[opening] ^= 1;
    assert!(verify(fixture.request(&proof)).is_err());
}
