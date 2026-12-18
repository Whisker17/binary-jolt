#![expect(clippy::unwrap_used, reason = "fixed ELF and proof parity assertions")]

use std::cell::{OnceCell, RefCell};
#[cfg(not(feature = "cuda"))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(not(feature = "cuda"))]
use std::sync::mpsc::sync_channel;
use std::sync::Arc;
#[cfg(not(feature = "cuda"))]
use std::sync::OnceLock;
#[cfg(not(feature = "cuda"))]
use std::thread::{self, ThreadId};
#[cfg(not(feature = "cuda"))]
use std::time::Duration;

#[cfg(not(feature = "cuda"))]
use rayon::ThreadPoolBuilder;

use tracing::span::Attributes;
use tracing::{Id, Subscriber};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::Layer;

use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::{kind_code, Family as StraddleFamily};
use binary_jolt_arith::{Addon, BitsRow, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::{DecodeMode, KeccakCall, PortCall};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::continuation::capacity::{CapacityPolicy, CapacityProfile};
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::backend::MemoryValueInputs;
use binary_jolt_prover::prover::{prove_admitted_in, ProverPreprocessing, TraceRows};
use binary_jolt_prover::test_programs::asm;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Execution};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::stages::memory::value::Output as ValueOutput;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::{params::ParameterSet, WhirBits};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::*;
use crate::backend::{ProofBinding, StagedRows};
use crate::device::schedule::ram::ports::host_compact::{
    check_mirror_weights, class_tile_ranges, cpu_word_weights, emit_compact, rules_for_test,
};
use crate::device::schedule::ram::ports::{CallCounts, PortBinding, Prefix};
use crate::device::{DeviceTelemetry, ExpandCapacity, MEMORY_BYTECODE};
use crate::{CudaBackend, MemoryWork};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Missing {
    Value,
    Expansion,
    Binding,
    Deltas,
    LastDelta,
}

#[derive(Clone, Copy)]
struct Tables {
    events: TableId<u64>,
    deltas: Option<TableId<u64>>,
}

#[derive(Clone, Default)]
struct Spans {
    expansions: Arc<AtomicUsize>,
    memory: Arc<AtomicUsize>,
    cpu: Arc<AtomicUsize>,
    fallback: Arc<AtomicUsize>,
}

impl<S: Subscriber> Layer<S> for Spans {
    fn on_new_span(&self, attrs: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
        let name = attrs.metadata().name();
        if name == "cuda.trace.expand.run" {
            let _ = self.expansions.fetch_add(1, Ordering::Relaxed);
        }
        if name
            .rsplit_once('.')
            .is_some_and(|(_, suffix)| suffix == "cpu")
        {
            let _ = self.cpu.fetch_add(1, Ordering::Relaxed);
        }
        if matches!(name, "cuda.memory.read.cpu" | "cuda.memory.value.cpu") {
            let _ = self.fallback.fetch_add(1, Ordering::Relaxed);
        }
        if matches!(name, "cuda.memory.read" | "cuda.memory.value") {
            let _ = self.memory.fetch_add(1, Ordering::Relaxed);
        }
    }
}

struct Probe<'a> {
    witness: &'a BinaryJoltWitness,
    committed: OnceCell<Arc<[BitsRow]>>,
    events: &'a [[u64; 6]],
    missing: Option<Missing>,
    shape: RefCell<Option<(Shape, Tables)>>,
    device: Option<(&'a CudaSession<'a>, Tables)>,
    proof: RefCell<Option<Arc<ProofBinding>>>,
    binding: RefCell<Option<PortBinding<'a>>>,
}

impl Probe<'_> {
    fn check_writes(&self, read: &Output, cycle: &[F128], actual: &[F128]) {
        let address = read.a_ram().unwrap();
        let bit = &read.final_point().unwrap()[address.len()..];
        let lift = WordLift::new(bit).unwrap();
        let mut expected = F128::zero();
        for &[tag, base, _, _, lo, hi] in self.events {
            let address = |lane| eq_index(address, base as usize + lane).unwrap();
            expected += eq_index(cycle, tag as u32 as usize).unwrap()
                * (address(0) * lift.evaluate(lo) + address(1) * lift.evaluate(hi));
        }
        if self.witness.layout().configuration().xkeccak() {
            assert_eq!(actual, [F128::zero(), expected]);
        } else {
            assert_eq!(actual, [expected]);
        }
    }
}

impl ProvingBackend for Probe<'_> {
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
        _checked: &CheckedInputs<'_, S>,
        rows: TraceRows<'a>,
    ) -> Result<TraceRows<'a>, BinaryJoltProverError> {
        // Admission may recode the address indicators before the CPU commits the rows.
        self.committed.set(Arc::clone(rows.host())).unwrap();
        Ok(rows)
    }

    fn memory_read_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut WireOutput),
        inputs: MemoryReadInputs<'_>,
    ) -> Result<Output, BinaryJoltProverError> {
        let witness = inputs.witness;
        let call = !self.witness.port_calls().is_empty();
        let reserved = witness.layout().configuration().xkeccak() && !call;
        let encoded = events::encode(kernels, witness, checked.port_plan())?;
        assert_eq!(encoded.records, self.events);
        assert!(encoded.deltas.iter().copied().eq(self
            .witness
            .port_calls()
            .iter()
            .flat_map(|call| &call.ports)
            .filter_map(|port| port.xor_deltas.as_deref())
            .flatten()
            .copied()));
        if reserved {
            assert_eq!(checked.families().keccak_ports().len(), 1);
            assert_eq!(
                (encoded.counts.families, encoded.counts.writer_families),
                (3, 2)
            );
        }
        let prefix = if let Some(weights) = inputs.port_prefix {
            Prefix::new(checked.port_plan(), &weights.as_prefix()).unwrap()
        } else {
            assert!(!witness.layout().configuration().xkeccak());
            Prefix::default()
        };
        let prefix_fields = prefix.fields().to_vec();
        let weights = inputs.memory.as_ref().map(cpu_word_weights);
        let output = if let Some((session, tables)) = self.device {
            let id = tables.events;
            let ctx = session.context();
            let scope = kernels.session().proof_scope();
            let layouts = session.shape.memory_layouts_for(checked.families());
            let layout = layouts.read.as_ref().unwrap();
            assert!(layout.holds(checked));
            let ports = layout.ports.as_ref().unwrap();
            // The probe commits on the CPU. Retain the proof binding through
            // Value just as the CUDA oracle would for a complete device run.
            let rows = session.track_ingress(checked, || {
                let rows = TraceRows::Host(self.committed.get().unwrap());
                if self.missing == Some(Missing::Expansion) {
                    Ok(rows)
                } else {
                    session.stage_ingress(rows)
                }
            })?;
            let proof = session.proofs.lock().unwrap().commit(&rows).unwrap();
            assert!(self.proof.replace(proof).is_none());
            if self.missing != Some(Missing::Expansion) {
                let TraceRows::Resident { resident, .. } = rows else {
                    return Err(device_error(shape_error()));
                };
                let expanded = session
                    .expand_trace(
                        kernels,
                        witness,
                        witness.bits().unwrap(),
                        StagedRows::new(&resident),
                        None,
                    )?
                    .ok_or_else(|| device_error(shape_error()))?;
                *session.expanded.lock().unwrap() = Some(expanded.bind_proof(scope));
            }
            if self.missing != Some(Missing::Binding) {
                let mut source = ResidentPorts {
                    events: DeviceTable::from_host(ctx, id, self.events.as_flattened()).unwrap(),
                    calls: CallCounts::default(),
                    call_deltas: None,
                    prefix,
                };
                if let Some(deltas) = tables.deltas {
                    source.calls =
                        CallCounts::new(&[(PortCall::Keccak(KeccakCall::KeccakF), 1)]).unwrap();
                    {
                        let mut full = source.clone();
                        full.call_deltas =
                            Some(DeviceTable::from_host(ctx, deltas, &[0; 25]).unwrap());
                        let _control = ports.bind(scope, full).unwrap();
                        assert!(paired_source(session, ports, checked, scope)?.is_some());
                    }
                    if self.missing == Some(Missing::LastDelta) {
                        source.call_deltas =
                            Some(DeviceTable::from_host(ctx, deltas, &[0; 24]).unwrap());
                    }
                }
                let _ = self
                    .binding
                    .replace(Some(ports.bind(scope, source).unwrap()));
            }
            if let Some(missing) = self.missing {
                let before = transcript.device_duplex().unwrap().unwrap();
                let work = DeviceTelemetry::now();
                assert!(admit(session, layout, checked, scope, transcript, &inputs)?.is_none());
                assert_eq!(transcript.device_duplex().unwrap(), Some(before));
                assert_eq!(DeviceTelemetry::now().since(work).launches, 0);
                assert_eq!(
                    paired_source(session, ports, checked, scope)?.is_some(),
                    missing == Missing::Expansion
                );
            }
            session.memory_read_stream(checked, kernels, (transcript, vectors, wire), inputs)?
        } else {
            let log_t = witness.cycle_count().ilog2();
            let sheets = 1 << checked.families().placement().log_committed_sheets();
            let mut shape = Shape::new(log_t, sheets, Vec::new());
            let used = ExpandCapacity::of_witness(self.witness).unwrap();
            #[cfg(not(feature = "cuda"))]
            if !call {
                // keep: (b) production admission needs a live, proof-scoped source,
                // even when the declared crossing rectangles include padding.
                let mut native = Shape::new(log_t, sheets, Vec::new());
                use crate::device::StrictReleaseCapacities;
                let families = checked.families();
                let (plan, links, ports) = families.staged_ports().unwrap();
                let caps =
                    StrictReleaseCapacities::from_descriptor(families, used.bytecode_rows, &links)
                        .unwrap();
                let fields = Prefix::capacity_for_families(
                    families,
                    plan.families(),
                    caps.ram_weight_fields,
                )
                .unwrap();
                assert!(fields >= prefix.field_count());
                native
                    .memory_read_for_families(families, &plan, &ports, fields)
                    .unwrap();
                native.memory_value(checked.layout()).unwrap();
                let backend = CudaBackend::emulated(&native).unwrap();
                let session = backend.session(&native).unwrap();
                let layout = native.memory_layouts().read.as_ref().unwrap();
                assert!(layout.holds(checked));
                let ports = layout.ports.as_ref().unwrap();
                let scope = kernels.session().proof_scope();
                let (lease, _compact_lease) =
                    layout.stage_ports(&session, kernels, &inputs)?.unwrap();
                assert!(paired_source(&session, ports, checked, scope)?.is_some());
                drop(lease);
                assert!(paired_source(&session, ports, checked, scope)?.is_none());
            }
            let default = ExpandCapacity::for_trace(log_t, used.zicclsm, used.bytecode_rows);
            shape
                .expand(ExpandCapacity {
                    tape: default.tape.max(used.tape),
                    patches: default.patches.max(used.patches),
                    ..default
                })
                .unwrap();
            let groups = self.events.len();
            let calls = usize::from(call);
            let crossings = groups - calls;
            let stores = self
                .events
                .iter()
                .filter(|e| (e[0] >> 63) == 0 && ((e[0] >> 32) & 255) >= 9)
                .count();
            let counts = RamPortCounts {
                groups,
                cycles: groups,
                occurrences: crossings * 2 + 25 * calls,
                writers: stores * 2 + 25 * calls,
                writer_groups: stores + calls,
                families: checked.port_plan().families().len(),
                writer_families: checked.port_plan().writers().count(),
                protected: true,
            };
            assert_eq!(shape.log_t() as usize, checked.log_T());
            assert_eq!(encoded.counts, counts);
            shape
                .memory_read_with_ports(checked, counts, prefix.field_count())
                .unwrap();
            let mut table = |words| shape.table(words, MEMORY_READ..=MEMORY_BYTECODE).unwrap();
            let tables = Tables {
                events: table(groups * 6),
                deltas: call.then(|| table(25)),
            };
            let _ = self.shape.replace(Some((shape, tables)));
            CpuBackend.memory_read_stream(checked, kernels, (transcript, vectors, wire), inputs)?
        };
        if call {
            return Ok(output);
        }
        let address = output.a_ram().unwrap();
        let cycle = output.r_4().unwrap();
        self.check_writes(&output, cycle, &output.claims.ram_read_checking.port_wa);
        let lift = WordLift::new(&output.final_point().unwrap()[address.len()..]).unwrap();
        let memory = output.ports.memory.as_ref().unwrap();
        let weights = weights.unwrap();
        let mut target = F128::zero();
        let ra = &output.claims.ram_read_checking.port_ra;
        if reserved {
            assert_eq!(ra[0], F128::zero());
        }
        let accessors = checked.port_plan().accessors().skip(usize::from(reserved));
        assert_eq!(ra.len(), 2 + usize::from(reserved));
        for (slot, family) in accessors.enumerate() {
            let mut share = F128::zero();
            for (record, event) in self
                .events
                .iter()
                .filter(|e| ((e[0] >> 32) & 255 >= 9) == (slot == 1))
                .enumerate()
            {
                for lane in 0..2 {
                    let w = weights[&(family.id, record, 0, lane)];
                    target += w * lift.evaluate(event[2 + lane]);
                    share += w
                        * memory.fold
                        * eq_index(cycle, event[0] as u32 as usize).unwrap()
                        * eq_index(address, event[1] as usize + lane).unwrap();
                }
            }
            assert_eq!(share, ra[usize::from(reserved) + slot]);
        }
        assert_eq!(target, memory.target);
        if self.device.is_none() {
            let (plan, _, port_families) = checked.families().staged_ports().unwrap();
            let rules = rules_for_test(&plan, &port_families).unwrap();
            let reader = kernels.session().cycle_reader(witness).unwrap();
            let cycles = witness.cycle_count();
            let mut trace_words = vec![0u64; cycles];
            let mut inc_words = vec![0u64; cycles];
            let mut rd_pre_words = vec![0u64; cycles];
            for c in 0..cycles {
                let parts = reader.parts(c).unwrap();
                let fetch = reader.port_fetch(c).unwrap();
                assert_eq!(fetch.fetched.imm, parts.fetched.imm);
                assert_eq!(fetch.variant, parts.variant);
                assert_eq!(fetch.ram_index, parts.sources.ram_index);
                assert_eq!(fetch.pos, parts.sources.pos);
                let (inc, _, _, rd_pre) = reader.link_words(c).unwrap();
                trace_words[c] =
                    parts.sources.ram_index | if parts.variant.is_store() { 1 << 63 } else { 0 };
                inc_words[c] = inc;
                rd_pre_words[c] = rd_pre;
            }
            assert!(matches!(
                reader.port_fetch(cycles),
                Err(BinaryJoltProverError::CycleIndex { cycle, rows })
                    if cycle == cycles && rows == cycles
            ));
            let emitted = emit_compact(
                &encoded.records,
                &encoded.deltas,
                &trace_words,
                &inc_words,
                &rd_pre_words,
                &rules,
                checked.log_T() as u32,
                checked.log_K_ram() as u32,
                plan.families().len(),
                &[],
                1,
                1,
            )
            .unwrap();
            check_mirror_weights(
                &plan,
                &rules,
                &emitted,
                &prefix_fields,
                memory.fold,
                &weights,
            )
            .unwrap();
        }
        Ok(output)
    }

    fn memory_value_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: MemoryValueInputs<'_>,
    ) -> Result<ValueOutput, BinaryJoltProverError> {
        let read = inputs.memory_read;
        let result = if let Some((session, _)) = self.device {
            let result = session.memory_value_stream(checked, kernels, channels, inputs)?;
            if self.missing.is_none() {
                let projection = self
                    .binding
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .projection(kernels.session().proof_scope())
                    .unwrap();
                let indices = projection.indices.to_host().unwrap();
                let first = checked.families().keccak_ports().len() as u64;
                let entries = checked.records().unwrap();
                let mut ranges =
                    StraddleFamily::ALL.map(|f| class_tile_ranges(entries, f).unwrap());
                let expected_indices: Vec<u64> = self
                    .events
                    .iter()
                    .map(|event| {
                        let code = ((event[0] >> 32) & 255) as u8;
                        let offset = ((event[0] >> 40) & 255) as u8;
                        let slot = usize::from(code >= 9);
                        let family = StraddleFamily::ALL[slot];
                        let local = family
                            .pairs()
                            .iter()
                            .position(|pair| {
                                kind_code(pair.kind) == Some(code) && pair.offset == offset
                            })
                            .unwrap();
                        let tile = ranges[slot][local].last_mut().unwrap();
                        let rank = tile.next().unwrap();
                        if Range::is_empty(tile) {
                            let _ = ranges[slot][local].pop();
                        }
                        (rank as u64) | ((local as u64) << 32) | ((first + slot as u64) << 48)
                    })
                    .collect();
                assert_eq!(indices, expected_indices);
                assert_eq!(projection.address, read.a_ram().unwrap());
            }
            result
        } else {
            CpuBackend.memory_value_stream(checked, kernels, channels, inputs)?
        };
        if self.witness.port_calls().is_empty() {
            self.check_writes(
                read,
                result.r_5(),
                &result.claims.ram_val_evaluation.port_wa,
            );
        }
        Ok(result)
    }
}

pub(in crate::backend::memory) fn check(native: bool, discard: bool) {
    run(native, discard, Case::Mixed);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    Mixed,
    MixedTail,
    Stripes,
    Prefix,
    Incomplete,
    CallOnly,
    CallAndStraddles,
    ReservedKeccak,
    ReservedEmptyStore,
}

struct Fixture {
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    layout: Layout,
    witness: BinaryJoltWitness,
    trace: Execution,
}

fn build_fixture(words: &[u32], configuration: Configuration, log_t: u32) -> Fixture {
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let mem = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65_536,
        heap_size: 0x4000,
        program_size: None,
    };
    let program =
        preprocess_with_configuration(&elf, mem, DecodeMode::Strict, configuration).unwrap();
    let preprocessing = ProverPreprocessing::<WhirBits>::new(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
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
    assert!(!output.device.panic);
    let final_pc = output.trace.final_pc();
    let stall = CycleFacts::stall(preprocessing.bytecode(), final_pc).unwrap();
    assert!(output.trace.facts.len() <= 1 << log_t);
    output.trace.facts.resize(1 << log_t, stall);
    let log_k_ram = output
        .trace
        .log_K_ram
        .max((image_end - 1).bit_width() as u8);
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let checked = CheckedInputs::of_statement(
        preprocessing.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(log_t)).unwrap(),
        log_k_ram,
        final_pc,
    )
    .unwrap();
    let layout = checked.layout().clone();
    let precompile_records = output.trace.precompile_records.take();
    let witness = BinaryJoltWitness::from_facts_with_port_records(
        layout.clone(),
        preprocessing.statics().bytecode.clone(),
        &output.trace.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &output.trace.ports,
        &output.trace.straddles,
        precompile_records,
    )
    .unwrap();
    Fixture {
        preprocessing,
        statement,
        layout,
        witness,
        trace: output.trace,
    }
}

fn run(use_session: bool, discard: bool, case: Case) {
    let log_t: u32 = match case {
        Case::Stripes => 11,
        Case::Prefix => 9,
        _ => 8,
    };
    let mut configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let mut words = match case {
        Case::MixedTail => vec![
            asm::auipc(9, 1),
            asm::addi(5, 0, -17),
            asm::sd(9, 5, 5),
            asm::ld(6, 9, 5),
            asm::sw(9, 5, 6),
            asm::lw(7, 9, 6),
            asm::sh(9, 5, 7),
            asm::lh(6, 9, 7),
            asm::sd(9, 5, 5),
            asm::ld(6, 9, 5),
            asm::sd(9, 5, 5),
            asm::ld(6, 9, 5),
        ],
        Case::ReservedEmptyStore => vec![
            asm::auipc(9, 1),
            asm::addi(5, 0, -17),
            asm::sd(9, 5, 0),
            asm::sd(9, 5, 8),
            asm::ld(6, 9, 5),
            asm::lw(7, 9, 6),
        ],
        _ => vec![
            asm::auipc(9, 1),
            asm::addi(5, 0, -17),
            asm::sd(9, 5, 5),
            asm::ld(6, 9, 5),
            asm::sd(9, 5, 5),
            asm::lw(if discard { 0 } else { 7 }, 9, 7),
        ],
    };
    if case == Case::Stripes {
        words.extend([
            asm::addi(10, 0, 263),
            asm::sd(9, 0, 5),
            asm::sd(9, 5, 5),
            asm::sd(9, 0, 5),
            asm::sd(9, 5, 5),
            asm::addi(10, 10, -1),
            asm::bne(10, 0, -20),
        ]);
    }
    if case == Case::Prefix {
        // Tile two must resume both record ranks and both occurrence offsets.
        for _ in 0..126 {
            words.extend([asm::sd(9, 5, 5), asm::ld(6, 9, 5)]);
        }
        words.extend([asm::sd(9, 0, 5), asm::ld(6, 9, 5)]);
    }
    let call = matches!(case, Case::CallOnly | Case::CallAndStraddles);
    if case == Case::CallOnly {
        words.clear();
        configuration = Configuration::RV64I;
    }
    if call || case == Case::ReservedKeccak {
        configuration = configuration.with(Addon::Xkeccak);
    }
    if call {
        words.extend([
            asm::auipc(10, 2),
            asm::addi(10, 10, -4 * (words.len() as i32)),
            KeccakCall::KeccakF.word(),
        ]);
    }
    words.push(asm::jolt_success());
    let Fixture {
        preprocessing,
        statement,
        layout,
        witness,
        trace,
    } = build_fixture(&words, configuration, log_t);
    let meta = preprocessing.verifier().program().metadata();
    let witness = if matches!(case, Case::ReservedKeccak | Case::ReservedEmptyStore) {
        assert_eq!(witness.port_calls(), []);
        let mut counts = [0u32; RecordType::COUNT];
        if case == Case::ReservedKeccak {
            counts[usize::from(RecordType::Keccak(KeccakPartition::Sponge).id())] = 1;
            counts[usize::from(RecordType::StraddleLoad(0).id())] = 1;
        }
        counts[usize::from(RecordType::StraddleStore(0).id())] = 1;
        for s in &trace.straddles {
            counts[usize::from(RecordType::straddle(s.pair).unwrap().id())] += 1;
        }
        let entries = counts
            .into_iter()
            .enumerate()
            .filter(|&(_, cap)| cap > 0)
            .map(|(id, cap)| (RecordType::from_id(id as u8).unwrap(), cap));
        let profile = CapacityProfile::from_capacities(entries).unwrap();
        witness.with_capacity_policy(CapacityPolicy::Profile(profile))
    } else {
        witness
    };
    let mut events: Vec<_> = trace
        .straddles
        .iter()
        .map(|e| {
            let delta = e.words.xor_deltas.as_deref().unwrap_or(&[0, 0]);
            [
                e.cycle as u64
                    | (u64::from(kind_code(e.pair.kind).unwrap()) << 32)
                    | (u64::from(e.pair.offset) << 40),
                (e.words.first_address - meta.lowest_address) / 8,
                e.words.pre_words[0],
                e.words.pre_words[1],
                delta[0],
                delta[1],
            ]
        })
        .collect();
    assert_eq!(
        events.len(),
        match case {
            Case::Stripes => 1056,
            Case::Prefix => 258,
            Case::MixedTail => 10,
            Case::ReservedEmptyStore => 2,
            Case::CallOnly => 0,
            _ => 4,
        }
    );
    if call {
        let record = &trace.ports[0];
        let tag = record.cycle as u64 | (u64::from(record.call.advice_code()) << 32) | (1 << 63);
        let base = (record.ports[0].first_address - meta.lowest_address) / 8;
        events.push([tag, base, 0, 0, 0, 0]);
    }
    if !matches!(
        case,
        Case::CallOnly | Case::MixedTail | Case::ReservedEmptyStore
    ) {
        assert_eq!(events[2][4..], [0; 2]);
    }
    if case == Case::Prefix {
        assert!(events[256][4..].iter().all(|&delta| delta != 0));
        assert_eq!(events[257][2..4], [0; 2]);
    }
    let prove = |probe: &Probe<'_>| {
        let proof = prove_admitted_in(
            &preprocessing,
            &statement,
            &witness,
            None,
            &BinaryJoltBackend::optimized(),
            probe,
            &ParameterSet::default(),
            SourcePreparation::Cpu,
            |_| {},
        )
        .unwrap();
        verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            &statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap();
        proof
    };
    let cpu = Probe {
        witness: &witness,
        committed: OnceCell::new(),
        events: &events,
        missing: None,
        shape: RefCell::default(),
        device: None,
        proof: RefCell::default(),
        binding: RefCell::default(),
    };
    let bytes = prove(&cpu);
    let (mut shape, id) = cpu.shape.take().unwrap();
    let compare = |shape: &Shape, missing: Option<Missing>| {
        #[cfg(not(feature = "cuda"))]
        let backend = CudaBackend::emulated(shape).unwrap();
        #[cfg(feature = "cuda")]
        let backend = CudaBackend::new(0, shape).unwrap();
        let session = backend.session(shape).unwrap();
        let device = Probe {
            witness: &witness,
            committed: OnceCell::new(),
            events: &events,
            missing,
            shape: RefCell::default(),
            device: Some((&session, id)),
            proof: RefCell::default(),
            binding: RefCell::default(),
        };
        let spans = Spans::default();
        let subscriber = tracing_subscriber::registry().with(spans.clone());
        let actual = tracing::subscriber::with_default(subscriber, || prove(&device));
        assert_eq!(bytes, actual);
        if call {
            assert_eq!(session.memory_telemetry().read.launches, 0);
            assert_eq!(session.memory_telemetry().value.launches, 0);
        }
        assert_eq!(
            spans.expansions.load(Ordering::Relaxed),
            usize::from(missing != Some(Missing::Expansion))
        );
        assert_eq!(spans.memory.load(Ordering::Relaxed), 2);
        assert_eq!(
            spans.fallback.load(Ordering::Relaxed),
            2 * usize::from(missing.is_some())
        );
        let both = MemoryWork {
            read: 1,
            value: 1,
            ..MemoryWork::default()
        };
        let none = MemoryWork::default();
        let expected = if missing.is_some() {
            (none, both, 2)
        } else {
            (both, none, 0)
        };
        assert_eq!(
            (
                session.memory_work(),
                session.memory_fallbacks(),
                spans.cpu.load(Ordering::Relaxed)
            ),
            expected
        );
    };
    if case == Case::Incomplete {
        compare(&shape, Some(Missing::Value));
    }
    shape.memory_value(&layout).unwrap();
    if case == Case::Incomplete {
        compare(&shape, Some(Missing::Expansion));
        compare(&shape, Some(Missing::Binding));
    } else if call {
        compare(&shape, Some(Missing::Deltas));
        compare(&shape, Some(Missing::LastDelta));
    } else if use_session {
        #[cfg(feature = "cuda")]
        compare(&shape, None);
        // Emulation builds and submits the expansion but cannot read device results.
        #[cfg(not(feature = "cuda"))]
        compare(&shape, Some(Missing::Binding));
    }
}

// keep: (b) KeccakF requires all 25 writer words before Read can draw a challenge.
#[test]
#[cfg_attr(feature = "cuda", ignore = "requires a CUDA device")]
fn call_only_refuses_missing_and_short_deltas() {
    run(cfg!(feature = "cuda"), true, Case::CallOnly);
}

// keep: (b) Inline store deltas cannot supply a missing or short KeccakF table.
#[test]
#[cfg_attr(feature = "cuda", ignore = "requires a CUDA device")]
fn mixed_ports_refuse_missing_and_short_deltas() {
    run(cfg!(feature = "cuda"), true, Case::CallAndStraddles);
}

// keep: (b) incomplete shapes must produce and consume the projection on the CPU
#[cfg(not(feature = "cuda"))]
#[test]
fn incomplete_port_shapes_keep_read_and_value_together() {
    run(false, true, Case::Incomplete);
}

// keep: (c) the reference proof checks both family openings across the scan tile boundary
#[test]
fn straddle_occurrence_prefix() {
    run(false, true, Case::Prefix);
}

// keep: (b) The second scan tile needs 256 tape words, twice the default for 512 cycles.
#[cfg(not(feature = "cuda"))]
#[test]
fn straddle_prefix_expands_past_default_tape() {
    run(true, true, Case::Prefix);
}

// keep: (c) alternating crossing writes carry nonzero deltas across warp and checkpoint boundaries
#[test]
#[cfg_attr(feature = "cuda", ignore = "requires a CUDA device")]
fn straddle_writes_across_scan_stripes() {
    run(true, true, Case::Stripes);
}

// keep: (c) the second 256-event scan tile resumes both family ranks and address histories
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn native_straddle_occurrence_prefix() {
    run(true, true, Case::Prefix);
}

// keep: (c) the virtual read target and the protected writer share use chronological record indices
#[test]
fn straddle_targets_and_openings() {
    check(false, true);
    run(false, false, Case::MixedTail);
    run(false, false, Case::ReservedEmptyStore);
}

// keep: (b) an empty Keccak partition must retain its slots without blocking live crossings.
#[cfg(not(feature = "cuda"))]
#[test]
fn reserved_keccak_admits_live_crossings() {
    run(false, true, Case::ReservedKeccak);
}

// keep: (d) occupied Read and Value must reproduce the CPU prover's complete verified transcript
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn native_straddle_read_value_transcript() {
    check(true, true);
    run(true, false, Case::MixedTail);
    run(true, true, Case::Incomplete);
    run(true, true, Case::ReservedKeccak);
    run(true, false, Case::ReservedEmptyStore);
}

#[cfg(not(feature = "cuda"))]
#[derive(Clone, Default)]
struct PrecomputeSpans {
    half0: Arc<AtomicUsize>,
    half1: Arc<AtomicUsize>,
    half0_tid: Arc<OnceLock<ThreadId>>,
    half1_tid: Arc<OnceLock<ThreadId>>,
}

#[cfg(not(feature = "cuda"))]
impl<S: Subscriber> Layer<S> for PrecomputeSpans {
    fn on_new_span(&self, attrs: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
        match attrs.metadata().name() {
            "cuda.memory.read.precompute.half0" => {
                let _ = self.half0.fetch_add(1, Ordering::Relaxed);
                let _ = self.half0_tid.set(thread::current().id());
            }
            "cuda.memory.read.precompute.half1" => {
                let _ = self.half1.fetch_add(1, Ordering::Relaxed);
                let _ = self.half1_tid.set(thread::current().id());
            }
            _ => {}
        }
    }
}

#[cfg(not(feature = "cuda"))]
struct TwoCorePrecomputeProbe {
    committed: OnceCell<Arc<[BitsRow]>>,
    checked_precompute: AtomicBool,
}

#[cfg(not(feature = "cuda"))]
impl ProvingBackend for TwoCorePrecomputeProbe {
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
        _checked: &CheckedInputs<'_, S>,
        rows: TraceRows<'a>,
    ) -> Result<TraceRows<'a>, BinaryJoltProverError> {
        self.committed.set(Arc::clone(rows.host())).unwrap();
        Ok(rows)
    }

    fn memory_read_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut WireOutput),
        inputs: MemoryReadInputs<'_>,
    ) -> Result<Output, BinaryJoltProverError> {
        let witness = inputs.witness;
        let log_t = witness.cycle_count().ilog2();
        let sheets = 1 << checked.families().placement().log_committed_sheets();
        let mut native = Shape::new(log_t, sheets, Vec::new());
        let families = checked.families();
        let (plan, _, ports) = families.staged_ports().unwrap();
        native
            .memory_read_for_families(families, &plan, &ports, 0)
            .unwrap();
        native.memory_value(checked.layout()).unwrap();
        let backend = CudaBackend::emulated(&native).unwrap();
        let session = backend.session(&native).unwrap();
        let rows = session.track_ingress(checked, || {
            Ok(TraceRows::Host(self.committed.get().unwrap()))
        })?;
        let _proof = session.proofs.lock().unwrap().commit(&rows).unwrap();
        let bound = session.for_proof(checked)?;
        let scope = kernels.session().proof_scope();
        let spans = PrecomputeSpans::default();
        let subscriber = tracing_subscriber::registry().with(spans.clone());
        let marker = tracing::subscriber::with_default(subscriber, || {
            bound.with_read_preparation(checked, kernels, witness, || Ok(42_usize))
        })?;
        assert_eq!(marker, 42);
        assert_eq!(spans.half0.load(Ordering::Relaxed), 1);
        assert_eq!(spans.half1.load(Ordering::Relaxed), 1);
        assert_ne!(spans.half0_tid.get(), spans.half1_tid.get());
        let prepared = bound.take_read_events(scope, witness, &plan).unwrap();
        let expected = events::encode(kernels, witness, &plan)?;
        assert_eq!(prepared.records.len(), 6);
        assert_eq!(prepared.deltas.len(), 50);
        assert_eq!(prepared.records, expected.records);
        assert_eq!(prepared.deltas, expected.deltas);
        assert_eq!(prepared.counts, expected.counts);
        assert_eq!(
            format!("{:?}", prepared.calls),
            format!("{:?}", expected.calls)
        );
        assert!(bound
            .with_read_preparation(checked, kernels, witness, || {
                Err::<(), _>(device_error(shape_error()))
            })
            .is_err());
        assert!(bound.take_read_events(scope, witness, &plan).is_none());
        self.checked_precompute.store(true, Ordering::Relaxed);
        CpuBackend.memory_read_stream(checked, kernels, (transcript, vectors, wire), inputs)
    }
}

// keep: (b) first-chunk two-core read precompute matches sequential encoding on a 1-worker pool
#[cfg(not(feature = "cuda"))]
#[test]
fn read_precompute_two_core_completes_on_one_worker_global_pool() {
    let _ = ThreadPoolBuilder::new().num_threads(1).build_global();
    let configuration = Configuration::RV64I
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let words = [
        asm::auipc(9, 1),
        asm::addi(5, 0, -17),
        asm::sd(9, 5, 5),
        asm::ld(6, 9, 5),
        asm::auipc(10, 2),
        asm::addi(10, 10, -16),
        KeccakCall::KeccakF.word(),
        asm::sd(9, 5, 5),
        asm::ld(6, 9, 5),
        KeccakCall::KeccakF.word(),
        asm::jolt_success(),
    ];
    let Fixture {
        preprocessing,
        statement,
        witness,
        ..
    } = build_fixture(&words, configuration, 8);
    let (tx, rx) = sync_channel(1);
    let helper = thread::spawn(move || {
        let (result, ()) = rayon::join(
            move || {
                assert!(rayon::current_thread_index().is_some());
                let probe = TwoCorePrecomputeProbe {
                    committed: OnceCell::new(),
                    checked_precompute: AtomicBool::new(false),
                };
                let proof = prove_admitted_in(
                    &preprocessing,
                    &statement,
                    &witness,
                    None,
                    &BinaryJoltBackend::optimized(),
                    &probe,
                    &ParameterSet::default(),
                    SourcePreparation::Cpu,
                    |_| {},
                )
                .unwrap();
                verify(VerifyRequest::bytes(
                    preprocessing.verifier(),
                    &statement,
                    &proof,
                    ByteAdmission::Execution,
                    Single::default(),
                ))
                .unwrap();
                probe.checked_precompute.load(Ordering::Relaxed)
            },
            || (),
        );
        let _ = tx.send(result);
    });
    let checked_precompute = rx.recv_timeout(Duration::from_secs(30)).unwrap();
    helper.join().unwrap();
    assert!(checked_precompute);
}
