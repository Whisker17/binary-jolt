//! Committed continuation fixtures and the arena shape for each planned cut.

use crate::bridge::IntegerBridgeCapacity;
use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, Layout, TraceExponent};
use binary_jolt_cuda::device::ExpandCapacity;
use binary_jolt_cuda::{ContinuationCapacity, ContinuationCut, Shape};
use binary_jolt_isa::DecodeMode;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::{prover::ProverPreprocessing, test_programs::asm};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_verifier::{
    admission::{
        descriptor::rows::{self, RV64IM_ZICCLSM_XKECCAK},
        Admission, DescriptorPolicy,
    },
    advice::AdviceRegion,
    bitz::prepared::PreparedInteger,
    commitment::BitsGeometry,
    key::FamilyEntry,
    program::{MachineConfig, ProgramMode},
    statement::{FamilyDescriptor, Statement},
    whir::{
        params::{ParameterSet, TraceOpening},
        WhirBits,
    },
};
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::Failure;

const PROLOGUE: u64 = 6;
const ITERATION_FIXED: u64 = 6;
const INNER_ITERATION: u64 = 3;
const MAX_LOG_M_LOOP: u8 = 20;
const MULS: u64 = 3;
pub(super) const SNAPSHOT_SLOTS: usize = 3;

pub(super) struct Fixture {
    pub(super) preprocessing: ProverPreprocessing<WhirBits>,
    pub(super) statement: Statement,
    pub(super) log_t: TraceExponent,
    pub(super) source: BinaryJoltProgram,
    pub(super) tracer: SourceTracerBackend,
    pub(super) memory: MemoryConfig,
    pub(super) snapshot_log_words: u8,
    pub(super) advice: Option<AdviceRegion>,
}

pub(super) struct PlannedCut {
    pub(super) families: FamilyDescriptor,
    commit: CheckedCommitShape,
    pub(super) integer: PreparedInteger,
    bridge: IntegerBridgeCapacity,
}

fn loop_geometry(log_t: u8) -> (u8, u64) {
    let extra = log_t.saturating_sub(MAX_LOG_M_LOOP);
    let log_iterations = log_t - 4 - extra;
    let inner_iterations =
        ((if extra == 0 { 10 } else { 8 }) << extra) - ITERATION_FIXED / INNER_ITERATION;
    (log_iterations, inner_iterations)
}

impl Fixture {
    pub(super) fn new(log_t: u8, advised: bool) -> Result<Self, Failure> {
        let descriptor = if advised {
            rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK)?
        } else {
            rows::benchmark(Configuration::RV64I.with(Addon::M), 2)?
        };
        let configuration = descriptor.fields().configuration;
        let admission = Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode())?;
        // The RV64IM benchmark row admits RAM through 2^20 words.
        let snapshot_log_words = log_t
            .saturating_sub(1)
            .clamp(14, if advised { 26 } else { 20 });
        let advice_bytes = if advised {
            1_u64 << log_t.saturating_sub(1).max(13)
        } else {
            0
        };
        let store_offset = 1_i32 << (snapshot_log_words + 2);
        let (log_iterations, inner_iterations) = loop_geometry(log_t);
        // Use fewer M records per cycle above T20. The shorter second cut then
        // uses a smaller record domain.
        let words = [
            asm::auipc(5, store_offset >> 12),
            asm::addi(6, 0, 7),
            asm::sd(5, 6, 0),
            asm::addi(3, 0, 1),
            asm::slli(3, 3, i32::from(log_iterations)),
            asm::addi(4, 0, 1),
            0x0242_0333, // mul x6, x4, x4
            0x0242_0333,
            0x0242_0333,
            asm::addi(7, 0, i32::try_from(inner_iterations)?),
            asm::addi(4, 4, 1),
            asm::addi(7, 7, -1),
            asm::bne(7, 0, -8),
            asm::addi(3, 3, -1),
            asm::bne(3, 0, -32),
            asm::jolt_success(),
        ];
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let memory = MemoryConfig {
            max_input_size: 0,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: advice_bytes,
            stack_size: 256,
            heap_size: u64::try_from(store_offset)? + (1 << 16),
            program_size: None,
        };
        let decode = DecodeMode::Strict;
        let (preprocessing, memory, protected) = if advised {
            let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
                &elf,
                memory,
                decode,
                (),
                true,
                configuration,
                &admission,
            )?;
            (
                preprocessing,
                admitted.memory_config(),
                Some(admitted.protected_words().clone()),
            )
        } else {
            let program = preprocess_with_configuration(&elf, memory, decode, configuration)?;
            let preprocessing = ProverPreprocessing::new_descriptor(
                program.bytecode,
                program.image,
                MachineConfig {
                    program: ProgramMode::Committed,
                    ..MachineConfig::default()
                },
                (),
                descriptor.digest(),
                &admission,
                program.entry_pc,
            )?;
            (preprocessing, program.memory_config, None)
        };
        let memory_layout = MemoryLayout::try_new(&memory)?;
        let advice = advised
            .then(|| AdviceRegion::new(&memory_layout, advice_bytes))
            .transpose()?;
        let source =
            BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
        let mut tracer = SourceTracerBackend::for_bytecode(preprocessing.bytecode(), decode)
            .with_program_end_limit(memory_layout.stack_end);
        if let Some(protected) = protected {
            tracer = tracer.with_protected_words(protected);
        }
        let statement = Statement {
            device: JoltDevice {
                memory_layout,
                ..JoltDevice::default()
            },
            continuation: None,
        };
        Ok(Self {
            preprocessing,
            statement,
            log_t: TraceExponent::try_from(u64::from(log_t))?,
            source,
            tracer,
            memory,
            snapshot_log_words,
            advice,
        })
    }

    pub(super) fn placed_cut(&self, families: FamilyDescriptor) -> Result<PlannedCut, Failure> {
        let verifier = self.preprocessing.verifier();
        let descriptor = verifier
            .registration()?
            .ok_or("missing continuation descriptor")?;
        let parameters = ParameterSet::trace(u8::try_from(descriptor.fields().parameter_set)?)?;
        let opening = self.opening();
        let commit = CheckedCommitShape::trace(
            BitsGeometry {
                log_rows: families.placement().log_rows(),
            },
            parameters,
            opening,
        )?
        .with_hash_suite(verifier.hash_suite());
        let integer = PreparedInteger::new(&families)?;
        let placement = families
            .integer_placement()
            .ok_or("missing integer placement")?;
        let bridge = IntegerBridgeCapacity::new(placement, &integer)?;
        Ok(PlannedCut {
            families,
            commit,
            integer,
            bridge,
        })
    }

    pub(super) fn shape(&self, log_t: u8, plans: &[PlannedCut]) -> Result<Shape, Failure> {
        let bytecode = self.preprocessing.bytecode();
        let cuts = plans
            .iter()
            .map(|plan| ContinuationCut {
                commit: &plan.commit,
                families: &plan.families,
                bytecode,
                integer: Some(&plan.integer),
                prefix_members: plan.bridge.prefix_members,
                prefix_pairs: plan.bridge.prefix_pairs,
                projection: plan.bridge.projection,
                hosted_cycles: &plan.bridge.hosted_cycles,
                reduce_family: plan.bridge.reduce_family,
            })
            .collect::<Vec<_>>();
        let capacity = ContinuationCapacity {
            log_t: u32::from(log_t),
            statics: self.preprocessing.verifier().program().metadata().geometry,
            advice: self.advice,
            snapshot_log_words: self.snapshot_log_words,
            snapshot_slots: SNAPSHOT_SLOTS,
            expand: ExpandCapacity::for_trace(
                u32::from(log_t),
                bytecode.configuration().zicclsm(),
                bytecode.rows().len(),
            ),
            outer_patches: 1 << log_t.saturating_sub(12).max(6),
        };
        Ok(Shape::continuation(capacity, &cuts)?)
    }

    /// Plan from the guest loop without replaying the trace.
    pub(super) fn budget_cuts(&self, log_t: u8) -> Result<Vec<PlannedCut>, Failure> {
        let verifier = self.preprocessing.verifier();
        let metadata = verifier.program().metadata();
        let descriptor = verifier
            .registration()?
            .ok_or("missing continuation descriptor")?;
        let layout = Layout::new_with_configuration(
            metadata.geometry.log_K_bytecode(),
            usize::from(self.snapshot_log_words),
            metadata.lowest_address,
            self.preprocessing.bytecode().configuration(),
        )?;
        let (log_iterations, inner_iterations) = loop_geometry(log_t);
        let iteration = ITERATION_FIXED + INNER_ITERATION * inner_iterations;
        let cycles = 1_u64 << log_t;
        let total = MULS << log_iterations;
        let first = ((cycles - PROLOGUE) / iteration * MULS
            + ((cycles - PROLOGUE) % iteration).min(MULS))
        .min(total);
        let entries = &metadata.families;
        [first, total - first]
            .into_iter()
            .map(|muls| {
                let mut counts = [0; MOpcode::ALL.len()];
                counts[MOpcode::MUL as usize] = muls;
                let mut families = FamilyDescriptor::new(
                    &layout,
                    usize::from(log_t),
                    entries,
                    &vec![0; FamilyEntry::exponent_entries(entries).count()],
                )?
                .with_integer_counts(&counts)?;
                families.bind_registration(descriptor)?;
                self.placed_cut(families)
            })
            .collect()
    }

    fn opening(&self) -> TraceOpening {
        TraceOpening::Committed {
            statics: self.preprocessing.verifier().program().metadata().geometry,
        }
    }
}
