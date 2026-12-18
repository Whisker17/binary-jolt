use std::error::Error;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use binary_jolt_arith::{Addon, Configuration, Layout, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{prove_admitted_in, CpuBackend, ProverPreprocessing};
use binary_jolt_prover::test_programs::Program;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::{inspect, inspect_checked};
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use common::jolt_device::MemoryConfig;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use crate::backend::CudaBackend;
use crate::device::schedule::reduce_family::FamilyCapacity;
use crate::device::{fits, ExpandCapacity, Shape, DEVICE_BYTES};

mod dense_m;

type Fixture = (Statement, ProverPreprocessing<WhirBits>, BinaryJoltWitness);

fn fixture(configuration: Configuration, occupied: bool) -> Result<Fixture, Box<dyn Error>> {
    let mut words = Program::CountingLoop.words();
    if occupied {
        words.insert(4, 0x0231_8533); // mul x10, x3, x3
    }
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mode = DecodeMode::Strict;
    let program = preprocess_with_configuration(
        &elf,
        MemoryConfig {
            max_output_size: 8,
            stack_size: 256,
            heap_size: 0x4000,
            ..MemoryConfig::default()
        },
        mode,
        configuration,
    )?;
    let mut execution = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        mode,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )?;
    let log_t = TraceExponent::literal::<7>();
    let facts = &mut execution.trace.facts;
    let stall = *facts.last().ok_or("missing terminal row")?;
    facts.resize(1 << log_t.get(), stall);
    let layout = Layout::new_with_configuration(
        program.bytecode.log_K(),
        execution.trace.log_K_ram.into(),
        program.bytecode.lowest_address(),
        configuration,
    )?;
    let config = MachineConfig {
        program: ProgramMode::Committed,
        ..Default::default()
    };
    let bytecode = Arc::new(program.bytecode);
    let preprocessing = ProverPreprocessing::<WhirBits>::new(
        Arc::clone(&bytecode),
        program.image.clone(),
        config,
        (),
        program.entry_pc,
    )?;
    let statement = Statement {
        device: execution.device,
        continuation: None,
    };
    let witness = BinaryJoltWitness::from_facts(
        layout,
        StaticBytecode::new(bytecode)?,
        facts,
        program.image,
    )?;
    Ok((statement, preprocessing, witness))
}

fn matches_cpu(
    open: impl Fn(&Shape) -> Result<CudaBackend, Box<dyn Error>>,
    traces: &[(Configuration, bool)],
) -> Result<(), Box<dyn Error>> {
    for &(configuration, occupied) in traces {
        let (statement, preprocessing, witness) = fixture(configuration, occupied)?;
        let parameters = ParameterSet::default();
        let backend = BinaryJoltBackend::optimized();
        let cpu = prove_admitted_in(
            &preprocessing,
            &statement,
            &witness,
            None,
            &backend,
            &CpuBackend,
            &parameters,
            SourcePreparation::Cpu,
            |_| {},
        )?;
        let verifier = preprocessing.verifier();
        let header = inspect(&cpu, verifier, &statement)?;
        let checked = inspect_checked(&cpu, verifier, &statement)?;
        assert_eq!(header.counts().is_some(), configuration.m());
        if configuration.m() {
            assert_eq!(checked.prepared_integer()?.plan().is_some(), occupied);
        }
        let log_committed_sheets = checked.families().placement().log_committed_sheets();
        let committed_sheets = 1 << log_committed_sheets;
        assert_eq!(checked.families().has_live_records(), occupied);
        let capacity = configuration.m().then_some(FamilyCapacity {
            job_fields: 1 << 14,
            const_fields: 1 << 16,
            work_fields: 1 << 16,
        });
        let mut cases = vec![(capacity, 1)];
        if occupied {
            cases.extend([
                (None, 0),
                (
                    Some(FamilyCapacity {
                        job_fields: 1,
                        const_fields: 1,
                        work_fields: 1,
                    }),
                    0,
                ),
            ]);
        }
        for (family, expected_runs) in cases {
            let mut shape = Shape::new(
                header.log_T().get().into(),
                committed_sheets,
                header.exponents().iter().copied().map(u32::from).collect(),
            );
            if expected_runs == 1 {
                shape.expand(ExpandCapacity {
                    zicclsm: false,
                    bytecode_rows: witness.bytecode().rows().len(),
                    tape: witness.cycle_count(),
                    patches: witness.cycle_count(),
                })?;
                if cfg!(feature = "cuda") {
                    shape.commit(&CheckedCommitShape::trace(
                        BitsGeometry {
                            log_rows: checked.log_T() + log_committed_sheets,
                        },
                        parameters,
                        checked.trace_opening(),
                    )?)?;
                }
            }
            shape.reduce_cycles(checked.layout(), family)?;
            let device = open(&shape)?;
            let session = device.session(&shape)?;
            let actual = prove_admitted_in(
                &preprocessing,
                &statement,
                &witness,
                None,
                &backend,
                &session,
                &parameters,
                SourcePreparation::Cpu,
                |_| {},
            )?;
            assert_eq!(
                session.reduce_runs.load(Ordering::Relaxed),
                expected_runs,
                "{configuration:?}"
            );
            if expected_runs == 1 {
                assert_eq!(session.expansions(), 1, "{configuration:?}");
                assert_eq!(
                    session.device_work().commits,
                    usize::from(cfg!(feature = "cuda")),
                    "{configuration:?}"
                );
            }
            verify(VerifyRequest::bytes(
                verifier,
                &statement,
                &actual,
                ByteAdmission::Execution,
                Single::default(),
            ))?;
            assert_eq!(actual, cpu, "{configuration:?}");
        }
    }
    Ok(())
}

// keep: (d) the CUDA session's host model preserves the CPU's bytes for base and occupied M batches
#[cfg(not(feature = "cuda"))]
#[test]
fn host_reduce_cycles_session_matches_cpu_bytes() -> Result<(), Box<dyn Error>> {
    matches_cpu(
        |shape| Ok(CudaBackend::emulated(shape)?),
        &[
            (Configuration::RV64I, false),
            (Configuration::RV64I.with(Addon::M), true),
        ],
    )
}

// keep: (b) an RV64IM session with zero M records still submits the native schedule
#[cfg(not(feature = "cuda"))]
#[test]
fn host_zero_m_uses_native_schedule() -> Result<(), Box<dyn Error>> {
    matches_cpu(
        |shape| Ok(CudaBackend::emulated(shape)?),
        &[(Configuration::RV64I.with(Addon::M), false)],
    )
}

// keep: (d) CUDA graph execution preserves the CPU's bytes through the production session
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: requires CUDA device 0"]
fn device_reduce_cycles_session_matches_cpu_bytes() -> Result<(), Box<dyn Error>> {
    let rv64im = Configuration::RV64I.with(Addon::M);
    matches_cpu(
        |shape| Ok(CudaBackend::new(0, shape)?),
        &[
            (Configuration::RV64I, false),
            (rv64im, false),
            (rv64im, true),
        ],
    )
}

// keep: (a) the declared T26 reduction shares the proof arena within the 31 GiB ceiling
#[test]
fn t26_reduce_cycles_arena_fits() -> Result<(), Box<dyn Error>> {
    let log_t = 26;
    let layout = Layout::new(20, 20, 0)?;
    let family = FamilyCapacity {
        job_fields: 1 << 16,
        const_fields: 196_090,
        work_fields: 101_961_872 + 196_090,
    };
    for (name, committed_sheets, domains, capacity) in [
        ("RV64I", 1_u32, vec![], None),
        ("RV64IM and mask-63 family tail", 1, vec![24], Some(family)),
        ("two committed sheets", 2, vec![24], Some(family)),
    ] {
        let mut shape = Shape::new(log_t, committed_sheets, domains);
        shape.commit(&CheckedCommitShape::trace(
            BitsGeometry {
                log_rows: (log_t + committed_sheets.ilog2()) as usize,
            },
            ParameterSet::trace(1)?,
            TraceOpening::Public,
        )?)?;
        shape.outer(1 << (log_t - 12))?;
        shape.memory_image(22)?;
        shape.reduce_cycles(&layout, capacity)?;
        let bytes = fits(&shape)?.bytes();
        assert!(bytes <= DEVICE_BYTES, "{name}: {bytes} B");
    }
    Ok(())
}
