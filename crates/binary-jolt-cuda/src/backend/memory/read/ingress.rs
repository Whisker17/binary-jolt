#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use std::collections::BTreeMap;

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use binary_jolt_prover::plane::BinaryWitnessView;
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use binary_jolt_prover::state::PortReplayState;
use binary_jolt_prover::state::ProofScope;
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::stages::reduce::ports::PortFamilies;
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::statement::FamilyDescriptor;
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use jolt_field::F128;

use super::super::MemoryLayouts;
use super::{
    device_error, events, gf_capacity, shape_error, BinaryJoltProverError, CpuKernels, CudaSession,
    DeviceTable, DigitWord, MemoryReadInputs, PortLayout, RamPortCounts, ReadLayout, ResidentPorts,
    ScheduleError, Shape, TableId, BATCH, MEMORY_READ,
};
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use crate::device::schedule::hosted_records::ports::HostPortSource;
use crate::device::schedule::ram::ports::{
    CompactPortIdentity, CompactPortIngress, CompactPortLease, PortLease, Prefix,
};
use crate::device::MEMORY_VALUE;

#[derive(Debug)]
pub(super) struct Ingress {
    events: TableId<u64>,
    deltas: Option<TableId<u64>>,
}

// A record selects one active flavour. Only calls need separate delta storage.
// The radix scan uses the actual occupancy, never these padded capacities.
fn capacity(
    cycles: usize,
    plan: &RamPortPlan,
    ports: &PortFamilies,
) -> Result<(RamPortCounts, usize), ScheduleError> {
    let mut counts = RamPortCounts {
        families: plan.families().len(),
        writer_families: plan.writers().count(),
        ..RamPortCounts::default()
    };
    counts.protected = counts.writer_families != 0;
    let mut deltas = 0;
    for (family, geometry) in plan.families().iter().zip(ports.families()) {
        let records = usize::try_from(geometry.capacity().map_err(|_| shape_error())?)
            .map_err(|_| shape_error())?
            .min(cycles);
        let lowering = &family.lowering;
        let mut words = 0;
        let mut writes = 0;
        for flag in lowering.active_flavours() {
            let active = lowering.active().filter(|(f, _, _)| *f == flag);
            let (mut n, mut w) = (0, 0);
            for (_, _, port) in active {
                n += port.words;
                if port.increment.is_some() {
                    w += port.words;
                }
            }
            words = words.max(n);
            writes = writes.max(w);
        }
        counts.groups += records;
        counts.occurrences += words * records;
        counts.writers += writes * records;
        if family.writes {
            counts.writer_groups += records;
        }
        if lowering.straddle_family().is_none() {
            deltas += writes * records;
        }
    }
    counts.groups = counts.groups.min(cycles);
    counts.cycles = counts.groups;
    counts.writer_groups = counts.writer_groups.min(cycles);
    Ok((counts, deltas))
}

impl Shape {
    pub(crate) fn memory_read_for_families(
        &mut self,
        families: &FamilyDescriptor,
        plan: &RamPortPlan,
        ports: &PortFamilies,
        prefix_capacity: usize,
    ) -> Result<(), ScheduleError> {
        let layout = families.layout();
        let gf = gf_capacity(families);
        if plan.is_empty() {
            return self.declare_memory(
                BATCH,
                |slots| &mut slots.read,
                |shape| ReadLayout::configured(shape, layout, gf, None),
            );
        }
        let (counts, deltas) = capacity(1 << families.log_T(), plan, ports)?;
        let prefix_capacity =
            prefix_capacity.max(Prefix::capacity_for_families(families, plan.families(), 0)?);
        self.declare_memory(
            BATCH,
            |slots| &mut slots.read,
            |shape| {
                let port_layout = PortLayout::declare_with_compact(
                    shape,
                    layout.log_K_ram(),
                    plan,
                    ports,
                    counts,
                    prefix_capacity,
                )?;
                let mut read =
                    ReadLayout::configured(shape, layout, gf, Some((port_layout, counts)))?;
                let live = MEMORY_READ..=MEMORY_VALUE;
                read.ingress = Some(Ingress {
                    events: shape.table(6 * counts.groups, live.clone())?,
                    deltas: (deltas != 0)
                        .then(|| shape.table(deltas, live))
                        .transpose()?,
                });
                Ok(read)
            },
        )
    }
}

impl ReadLayout {
    pub(super) fn stage_ports<D: DigitWord>(
        &self,
        session: &CudaSession<'_>,
        kernels: &CpuKernels<'_, D>,
        inputs: &MemoryReadInputs<'_>,
    ) -> Result<Option<(PortLease, Option<CompactPortLease>)>, BinaryJoltProverError> {
        let Some(ingress) = &self.ingress else {
            return Ok(None);
        };
        let ports = self
            .ports
            .as_ref()
            .ok_or_else(|| device_error(shape_error()))?;
        let ctx = session.context();
        let proof = kernels.session().proof_scope();
        let encoded = match session.take_read_events(proof, inputs.witness, &ports.plan) {
            Some(encoded) if kernels.session().has_host_replay_trace() => encoded,
            _ => events::encode_reusing(
                kernels,
                inputs.witness,
                &ports.plan,
                session.take_read_port_scratch(),
            )?,
        };
        let prefix = inputs
            .port_prefix
            .map(|weights| Prefix::new(&ports.plan, &weights.as_prefix()))
            .transpose()
            .map_err(device_error)?
            .unwrap_or_default();
        let call_deltas = if encoded.deltas.is_empty() {
            None
        } else {
            let id = ingress.deltas.ok_or_else(|| device_error(shape_error()))?;
            Some(DeviceTable::from_host(ctx, id, &encoded.deltas).map_err(device_error)?)
        };
        let source = ResidentPorts {
            events: DeviceTable::from_host(ctx, ingress.events, encoded.records.as_flattened())
                .map_err(device_error)?,
            calls: encoded.calls,
            call_deltas,
            prefix,
        };
        session.return_read_port_buffers(encoded.records, encoded.deltas);
        let lease = ports
            .bind_live(proof, source, encoded.counts)
            .map_err(device_error)?;
        let compact = ports
            .reserve_compact(proof, inputs.witness.layout().lowest_address())
            .map_err(device_error)?;
        Ok(Some((lease, compact)))
    }
}

impl MemoryLayouts {
    pub(in crate::backend) fn clear_compact_ports(&self) {
        if let Some(ports) = self.read.as_ref().and_then(|read| read.ports.as_ref()) {
            ports.clear_compact_ingress();
        }
    }

    pub(in crate::backend) fn compact_port_reservation(
        &self,
        proof: ProofScope,
    ) -> Option<(CompactPortIdentity, u64)> {
        self.read
            .as_ref()?
            .ports
            .as_ref()?
            .compact_reservation(proof)
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(in crate::backend) fn compact_port_ingress(
        &self,
        expected: CompactPortIdentity,
        invocation: u64,
    ) -> Result<CompactPortIngress, ScheduleError> {
        self.read
            .as_ref()
            .and_then(|read| read.ports.as_ref())
            .ok_or_else(shape_error)?
            .compact_ingress(expected, invocation)
    }

    pub(in crate::backend) fn take_compact_port_ingress(
        &self,
        expected: CompactPortIdentity,
        invocation: u64,
    ) -> Result<CompactPortIngress, ScheduleError> {
        self.read
            .as_ref()
            .and_then(|read| read.ports.as_ref())
            .ok_or_else(shape_error)?
            .take_compact_ingress(expected, invocation)
    }
}

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
type AuditPortSources = (BTreeMap<usize, HostPortSource>, Option<Vec<F128>>);

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
pub(in crate::backend::memory) fn emit_compact_for_audit<S: BitsCommitmentScheme, D: DigitWord>(
    checked: &CheckedInputs<'_, S>,
    kernels: &CpuKernels<'_, D>,
    witness: BinaryWitnessView<'_>,
    port_replay: Option<&PortReplayState>,
) -> Result<AuditPortSources, BinaryJoltProverError> {
    use crate::device::schedule::hosted_records::ports::compact::PortHeaderKind;
    use crate::device::schedule::ram::ports::host_compact::{emit_compact, rules_for_test};
    use crate::device::schedule::ram::ports::{
        compact_family_capacity, validate_compact_meta, CompactPortKind, CompactSlotSpec,
    };

    const STORE_BIT: u64 = 1 << 63;

    let plan = checked.port_plan();
    let ports = checked.port_families();
    let encoded = events::encode(kernels, witness, plan)?;
    let reader = kernels
        .session()
        .cycle_reader(witness)
        .map_err(device_error)?;
    let log_t = checked.log_T() as u32;
    let cycles = 1usize << log_t;
    let mut trace_words = vec![0u64; cycles];
    let mut inc_words = vec![0u64; cycles];
    let mut rd_pre_words = vec![0u64; cycles];
    for c in 0..cycles {
        let parts = reader.parts(c).map_err(device_error)?;
        let addr = parts.sources.ram_index;
        let store = parts.variant.is_store();
        let (inc, _, _, rd_pre) = reader
            .link_words(c)
            .ok_or_else(|| device_error(shape_error()))?;
        trace_words[c] = addr | if store { STORE_BIT } else { 0 };
        inc_words[c] = inc;
        rd_pre_words[c] = rd_pre;
    }

    let rules = rules_for_test(plan, ports).map_err(device_error)?;
    let slot_count = plan.families().len();
    let mut specs = Vec::new();
    for (slot, (family, geometry)) in plan.families().iter().zip(ports.families()).enumerate() {
        let Some(kind) = CompactPortKind::for_family(family).map_err(device_error)? else {
            continue;
        };
        let cap = compact_family_capacity(geometry, log_t).map_err(device_error)?;
        specs.push(CompactSlotSpec {
            slot,
            family_id: family.id,
            kind,
            record_bits: geometry.family.records,
            capacity: cap,
        });
    }
    let emitted = emit_compact(
        &encoded.records,
        &encoded.deltas,
        &trace_words,
        &inc_words,
        &rd_pre_words,
        &rules,
        log_t,
        checked.log_K_ram() as u32,
        slot_count,
        &specs,
        1,
        1,
    )
    .map_err(|_| device_error(shape_error()))?;
    let live_counts =
        validate_compact_meta(&emitted.meta, slot_count, 1, 1, &specs).map_err(device_error)?;

    let prefix_fields = port_replay
        .and_then(|r| r.prefix.as_ref())
        .map(|owned| {
            Prefix::new(plan, &owned.as_prefix())
                .map(|p| p.fields().to_vec())
                .map_err(device_error)
        })
        .transpose()?;

    let mut map = BTreeMap::new();
    for ((spec, slot_out), live) in specs.into_iter().zip(emitted.slots).zip(live_counts) {
        let crossing = spec.kind.is_crossing();
        let word_stride = spec.kind.word_stride() as u32;
        let header_kind = if crossing {
            PortHeaderKind::Key64
        } else {
            PortHeaderKind::Call4
        };
        let _ = map.insert(
            spec.family_id,
            HostPortSource {
                header_kind,
                live,
                capacity: spec.capacity,
                flavour_base: 0,
                flavour_count: spec.kind.max_local_flavours() as u32,
                word_stride,
                word_offset: 0,
                word_count: word_stride,
                headers_u32: (!crossing).then_some(slot_out.headers),
                keys_u64: crossing.then_some(slot_out.keys),
                words_u64: Some(slot_out.words),
                prefix: prefix_fields.clone(),
            },
        );
    }
    Ok((map, prefix_fields))
}

#[cfg(all(test, feature = "test-utils"))]
mod tests {
    use std::cell::{Cell, OnceCell};
    use std::num::NonZeroU32;
    use std::ops::Range;
    use std::sync::Arc;

    use binary_jolt_arith::family::capacity::RecordType;
    use binary_jolt_arith::keccak::KeccakPartition;
    use binary_jolt_arith::records::KeccakRecord;
    use binary_jolt_arith::straddle::{Family as StraddleFamily, StraddleCycle};
    use binary_jolt_arith::{
        Addon, BitLinearMap, BitsRow, Configuration, CycleFacts, TraceExponent,
    };
    use binary_jolt_isa::{DecodeMode, KeccakCall, PortCall, PortCycle};
    use binary_jolt_kernels::ram::{RamError, RamPortProtection, RamReadPorts};
    use binary_jolt_prover::backend::BinaryJoltBackend;
    use binary_jolt_prover::commitment::BitsCommitmentProver;
    use binary_jolt_prover::continuation::capacity::{CapacityPolicy, CapacityProfile};
    use binary_jolt_prover::optimized::source::SourcePreparation;
    use binary_jolt_prover::plane::BinaryJoltWitness;
    use binary_jolt_prover::prover::{
        prove_admitted_in, CpuBackend, ProverPreprocessing, ProvingBackend, TraceRows,
    };
    use binary_jolt_prover::stages::link::keccak::port_record::port_records;
    use binary_jolt_prover::test_programs::asm;
    use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
    use binary_jolt_transcript::schedule::Output as WireOutput;
    use binary_jolt_verifier::commitment::BitsCommitmentScheme;
    use binary_jolt_verifier::grinding::VectorProver;
    use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
    use binary_jolt_verifier::stages::link::keccak_port::{KeccakPortRecord, KeccakPortShape};
    use binary_jolt_verifier::stages::memory::read::verify::Output;
    use binary_jolt_verifier::stages::reduce::ports::WordSource;
    use binary_jolt_verifier::statement::{CheckedInputs, Statement};
    use binary_jolt_verifier::transcript::PreparedTranscript;
    use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
    use binary_jolt_verifier::whir::{params::ParameterSet, WhirBits};
    use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
    use jolt_field::F128;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    use super::*;
    use crate::device::schedule::ram::ports::host_compact::{
        check_mirror_weights, class_tile_ranges, cpu_word_weights, emit_compact, rules_for_test,
        HostEmitOutput,
    };
    #[cfg(feature = "cuda")]
    use crate::device::schedule::ram::ports::CompactPortHeaders;
    use crate::device::schedule::ram::ports::{
        validate_compact_meta, CompactPortKind, CompactSlotSpec,
    };

    const STORE_BIT: u64 = 1 << 63;

    struct CompactProbe<'a> {
        witness: &'a BinaryJoltWitness,
        committed: OnceCell<Arc<[BitsRow]>>,
        ports: &'a [PortCycle],
        straddles: &'a [StraddleCycle],
        lowest_address: u64,
        log_t: u32,
        log_k_ram: u8,
        live: usize,
        cap: u32,
        expected_slots: usize,
        #[cfg(feature = "cuda")]
        run_device: bool,
        #[cfg(not(feature = "cuda"))]
        check_abort: bool,
        checked: Cell<bool>,
    }

    #[expect(clippy::unwrap_used, reason = "fixed valid RV64I test programs")]
    fn check_session_ingress<S: BitsCommitmentProver, D: DigitWord>(
        probe: &CompactProbe<'_>,
        checked: &CheckedInputs<'_, S>,
        kernels: &CpuKernels<'_, D>,
        inputs: &MemoryReadInputs<'_>,
        (plan, ports): (&RamPortPlan, &PortFamilies),
        mirror: (&[CompactSlotSpec], &HostEmitOutput),
    ) {
        use crate::backend::StagedRows;
        use crate::device::ExpandCapacity;
        #[cfg(not(feature = "cuda"))]
        use crate::device::{GpuError, OpError, MEMORY_BYTECODE, ROUTER_CYCLES};
        use crate::CudaBackend;

        let sheets = 1 << checked.families().placement().log_committed_sheets();
        let used = ExpandCapacity::of_witness(probe.witness).unwrap();
        let prefix_fields = inputs.port_prefix.map_or(0, |weights| {
            Prefix::new(plan, &weights.as_prefix())
                .unwrap()
                .field_count()
        });
        let mut shape = Shape::new(probe.log_t, sheets, Vec::new());
        shape
            .memory_read_for_families(checked.families(), plan, ports, prefix_fields)
            .unwrap();
        shape.memory_value(checked.layout()).unwrap();
        let default = ExpandCapacity::for_trace(probe.log_t, used.zicclsm, used.bytecode_rows);
        shape
            .expand(ExpandCapacity {
                tape: default.tape.max(used.tape),
                patches: default.patches.max(used.patches),
                ..default
            })
            .unwrap();
        #[cfg(not(feature = "cuda"))]
        let abort_tables = probe.check_abort.then(|| {
            let next_stage = shape
                .table::<u64>(65_536, (MEMORY_BYTECODE + 1)..=(MEMORY_BYTECODE + 1))
                .unwrap();
            let next_cut = shape
                .table::<u64>(65_536, ROUTER_CYCLES..=ROUTER_CYCLES)
                .unwrap();
            (next_stage, next_cut)
        });
        #[cfg(not(feature = "cuda"))]
        let backend = CudaBackend::emulated(&shape).unwrap();
        #[cfg(feature = "cuda")]
        let backend = CudaBackend::new(0, &shape).unwrap();
        let session = backend.session(&shape).unwrap();
        let read = shape.memory_layouts().read.as_ref().unwrap();
        let port_layout = read.ports.as_ref().unwrap();
        let scope = kernels.session().proof_scope();

        let proof = {
            let rows = session
                .track_ingress(checked, || {
                    session.stage_ingress(TraceRows::Host(probe.committed.get().unwrap()))
                })
                .unwrap();
            let proof = session.proofs.lock().unwrap().commit(&rows).unwrap();
            let resident = match rows {
                TraceRows::Resident { resident, .. } => Some(resident),
                TraceRows::Host(_) => None,
            }
            .unwrap();
            let expanded = session
                .expand_trace(
                    kernels,
                    inputs.witness,
                    inputs.witness.bits().unwrap(),
                    StagedRows::new(&resident),
                    None,
                )
                .unwrap()
                .unwrap();
            *session.expanded.lock().unwrap() = Some(expanded.bind_proof(scope));
            proof
        };

        let (lease, compact_lease) = read
            .stage_ports(&session, kernels, inputs)
            .unwrap()
            .unwrap();
        let (id, inv) = session
            .compact_port_reservation(checked.families(), scope)
            .unwrap();
        // Not published yet -> lookup must fail.
        assert!(session
            .compact_port_ingress(checked.families(), id, inv)
            .is_err());
        let bit = &inputs.router_slots.x[..6];
        let prepared = session
            .with_expanded_trace(|expanded| {
                let live_src = port_layout.source(scope).unwrap().unwrap();
                port_layout
                    .prepare_build(session.context(), live_src, expanded, bit, read.lift)
                    .unwrap()
                    .unwrap()
            })
            .unwrap();
        let addr = vec![F128::from_raw(2); usize::from(probe.log_k_ram)];
        #[cfg(not(feature = "cuda"))]
        {
            let _ = mirror;
            port_layout
                .publish(scope, prepared.layout_for_test(), &addr)
                .unwrap();
            drop(prepared);
        }
        #[cfg(feature = "cuda")]
        {
            let built = prepared.launch().unwrap();
            port_layout.publish(scope, &built, &addr).unwrap();
            drop(built);
        }
        // Drop PortLease (as memory.value does): CompactPortIngress must survive into memory.bytecode.
        drop(lease);
        let ingress = session
            .compact_port_ingress(checked.families(), id, inv)
            .unwrap();
        assert_eq!(ingress.slots().len(), probe.expected_slots);
        assert!(ingress.prefix().is_some());
        #[cfg(feature = "cuda")]
        {
            let (specs, emitted) = mirror;
            let validated = ingress.validate(id, inv, ports).unwrap();
            assert_eq!(validated.slots().len(), specs.len());
            for (vslot, (spec, expected)) in validated
                .slots()
                .iter()
                .zip(specs.iter().zip(&emitted.slots))
            {
                assert_eq!(
                    (vslot.slot, vslot.family_id, vslot.kind, vslot.capacity),
                    (spec.slot, spec.family_id, spec.kind, spec.capacity)
                );
                assert_eq!(vslot.live, probe.live);
                match vslot.headers.as_ref().unwrap() {
                    CompactPortHeaders::Crossing(keys) => {
                        assert_eq!(
                            keys.to_host_prefix(vslot.live).unwrap(),
                            expected.keys[..vslot.live]
                        );
                    }
                    CompactPortHeaders::Keccak(headers) => {
                        assert_eq!(
                            headers.to_host_prefix(4 * vslot.live).unwrap(),
                            expected.headers[..4 * vslot.live]
                        );
                    }
                }
                let word_count = vslot.live * spec.kind.word_stride();
                assert_eq!(
                    vslot
                        .words
                        .as_ref()
                        .unwrap()
                        .to_host_prefix(word_count)
                        .unwrap(),
                    expected.words[..word_count]
                );
            }
        }
        // Mismatched generation / invocation must be rejected.
        let mut wrong_gen = id;
        wrong_gen.generation += 1;
        assert!(session
            .compact_port_ingress(checked.families(), wrong_gen, inv)
            .is_err());
        assert!(session
            .compact_port_ingress(checked.families(), id, inv + 1)
            .is_err());
        #[cfg(not(feature = "cuda"))]
        if let Some((next_stage, next_cut)) = abort_tables {
            drop(ingress);
            *session.expanded.lock().unwrap() = None;
            *proof.as_ref().unwrap().compact_ports.lock().unwrap() = compact_lease;
            assert!(matches!(
                session.context().reserve(next_stage, 65_536),
                Err(GpuError::Op(OpError::Overlap { .. }))
            ));
            assert!(matches!(
                session.context().reserve(next_cut, 65_536),
                Err(GpuError::Op(OpError::Overlap { .. }))
            ));
            // Simulate aborting the proof before `memory.bytecode::fold`: dropping
            // `ProofBinding` releases `CompactPortLease` and all compact scatter tables.
            drop(proof);
            assert!(session
                .compact_port_reservation(checked.families(), scope)
                .is_none());
            drop(session.context().reserve(next_stage, 65_536).unwrap());
            drop(session.context().reserve(next_cut, 65_536).unwrap());

            // Also verify a refused read before `publish` leaves no stale `Reserved` state.
            let (lease2, compact2) = read
                .stage_ports(&session, kernels, inputs)
                .unwrap()
                .unwrap();
            assert!(session
                .compact_port_reservation(checked.families(), scope)
                .is_some());
            drop(compact2);
            drop(lease2);
            assert!(session
                .compact_port_reservation(checked.families(), scope)
                .is_none());
            drop(session);
            let _reopened = backend.session(&shape).unwrap();
            return;
        }
        if probe.live != 4 {
            // Take consumes the ingress once; second take fails.
            let taken = session
                .take_compact_port_ingress(checked.families(), id, inv)
                .unwrap();
            assert_eq!(taken.invocation(), inv);
            assert!(session
                .take_compact_port_ingress(checked.families(), id, inv)
                .is_err());
            drop(taken);
        }
        // On live == 4, leave CompactPortIngress unconsumed on Shape so Drop for SessionResources cleans it.
        drop(ingress);
        drop(proof);
        drop(session);
        drop(compact_lease);
        // Session drop must not leak ProofContext leases into Shape.
        let _reopened = backend.session(&shape).unwrap();
    }

    #[expect(clippy::unwrap_used, reason = "fixed valid RV64I test programs")]
    impl ProvingBackend for CompactProbe<'_> {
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
            channels: (&mut T, &mut VectorProver, &mut WireOutput),
            inputs: MemoryReadInputs<'_>,
        ) -> Result<Output, BinaryJoltProverError> {
            let witness = inputs.witness;
            let (plan, _links, ports) = checked.families().staged_ports().unwrap();
            let encoded = events::encode(kernels, witness, &plan)?;
            let reader = kernels.session().cycle_reader(witness).unwrap();
            let cycles = 1usize << self.log_t;
            let mut trace_words = vec![0u64; cycles];
            let mut inc_words = vec![0u64; cycles];
            let mut rd_pre_words = vec![0u64; cycles];
            for c in 0..cycles {
                let parts = reader.parts(c).unwrap();
                let addr = parts.sources.ram_index;
                let store = parts.variant.is_store();
                let (inc, _, _, rd_pre) = reader.link_words(c).unwrap();
                trace_words[c] = addr | if store { STORE_BIT } else { 0 };
                inc_words[c] = inc;
                rd_pre_words[c] = rd_pre;
            }

            let rules = rules_for_test(&plan, &ports).unwrap();
            let slot_count = plan.families().len();
            let mut specs = Vec::new();
            for (slot, (family, geometry)) in
                plan.families().iter().zip(ports.families()).enumerate()
            {
                let kind = CompactPortKind::for_family(family).unwrap().unwrap();
                let geom_cap = usize::try_from(geometry.capacity().unwrap()).unwrap();
                assert_eq!(geom_cap, self.cap as usize);
                specs.push(CompactSlotSpec {
                    slot,
                    family_id: family.id,
                    kind,
                    record_bits: geometry.family.records,
                    capacity: geom_cap.min(cycles).min(1 << geometry.family.records),
                });
            }
            assert_eq!(specs.len(), self.expected_slots);

            let generation = 11;
            let invocation = 99;
            if self.live == 0 {
                assert_eq!(encoded.records, [] as [[u64; 6]; 0]);
                assert_eq!(encoded.deltas, [] as [u64; 0]);
            }
            let emitted = emit_compact(
                &encoded.records,
                &encoded.deltas,
                &trace_words,
                &inc_words,
                &rd_pre_words,
                &rules,
                self.log_t,
                u32::from(self.log_k_ram),
                slot_count,
                &specs,
                generation,
                invocation,
            )
            .unwrap();
            let live_counts =
                validate_compact_meta(&emitted.meta, slot_count, generation, invocation, &specs)
                    .unwrap();
            assert_eq!(live_counts, vec![self.live; self.expected_slots]);

            if let (Some(weights), Some(memory)) = (inputs.port_prefix, inputs.memory.as_ref()) {
                let packet = Prefix::new(&plan, &weights.as_prefix()).unwrap();
                check_mirror_weights(
                    &plan,
                    &rules,
                    &emitted,
                    packet.fields(),
                    F128::from_raw(7),
                    &cpu_word_weights(memory),
                )
                .unwrap();
            }

            // Compare every scattered record word-for-word against the CPU prover's records.
            for (idx, spec) in specs.iter().enumerate() {
                let out = &emitted.slots[idx];
                match spec.kind {
                    CompactPortKind::KeccakShort | CompactPortKind::KeccakSponge => {
                        let partition = if spec.kind == CompactPortKind::KeccakShort {
                            KeccakPartition::Short
                        } else {
                            KeccakPartition::Sponge
                        };
                        let shape = KeccakPortShape::with_capacity(
                            partition,
                            NonZeroU32::new(self.cap).unwrap(),
                            self.log_t as usize,
                            checked.layout(),
                        )
                        .unwrap();
                        let placed: Vec<_> = self
                            .ports
                            .iter()
                            .filter(|c| {
                                matches!(
                                    c.call,
                                    PortCall::Keccak(k) if KeccakPartition::of(k) == partition
                                )
                            })
                            .map(|c| {
                                let rec = KeccakRecord::from_cycle(c).unwrap();
                                KeccakPortRecord::place(&rec, &shape, checked.layout()).unwrap()
                            })
                            .collect();
                        let cpu_records = port_records(partition, &placed).unwrap();
                        assert_eq!(cpu_records.len(), self.live);
                        let stride = spec.kind.word_stride();
                        for (g, rec) in cpu_records.iter().enumerate() {
                            let local = rec.flavour.unwrap() as u32;
                            assert_eq!(out.headers[4 * g], (rec.cycle as u32) | (local << 26));
                            assert_eq!(out.headers[4 * g + 1], rec.bases[0] as u32);
                            assert_eq!(
                                out.headers[4 * g + 2],
                                rec.bases.get(1).copied().unwrap_or(0) as u32
                            );
                            assert_eq!(
                                out.headers[4 * g + 3],
                                rec.bases.get(2).copied().unwrap_or(0) as u32
                            );
                            let (writer, _) = partition.writer().unwrap();
                            let (_, expected_deltas) = rec
                                .words
                                .iter()
                                .find(|(src, _)| *src == WordSource::Increment(writer))
                                .unwrap();
                            assert_eq!(expected_deltas.len(), stride);
                            assert_eq!(
                                &out.words[stride * g..stride * (g + 1)],
                                &expected_deltas[..]
                            );
                        }
                    }
                    CompactPortKind::StraddleLoad | CompactPortKind::StraddleStore => {
                        let family = if spec.kind == CompactPortKind::StraddleLoad {
                            StraddleFamily::StraddleLoad
                        } else {
                            StraddleFamily::StraddleStore
                        };
                        let cpu_straddles: Vec<_> = self
                            .straddles
                            .iter()
                            .filter(|s| {
                                s.pair.kind.is_store() == (family == StraddleFamily::StraddleStore)
                            })
                            .collect();
                        assert_eq!(cpu_straddles.len(), self.live);
                        assert_eq!(out.words.len(), 2 * spec.capacity);
                        let mut ranges =
                            class_tile_ranges(checked.records().unwrap(), family).unwrap();
                        for s in &cpu_straddles {
                            let local = family.pairs().iter().position(|p| *p == s.pair).unwrap();
                            let tile = ranges[local].last_mut().unwrap();
                            let rank = tile.next().unwrap();
                            if Range::is_empty(tile) {
                                let _ = ranges[local].pop();
                            }
                            let base0 = (s.words.first_address - self.lowest_address) / 8;
                            let expected_key =
                                (s.cycle as u64) | (base0 << 32) | ((local as u64) << 57);
                            let expected_delta = s.words.xor_deltas.as_deref().unwrap_or(&[0, 0]);
                            assert_eq!(out.keys[rank], expected_key);
                            assert_eq!(out.words[2 * rank], expected_delta[0]);
                            assert_eq!(out.words[2 * rank + 1], expected_delta[1]);
                        }
                    }
                }
            }

            #[cfg(not(feature = "cuda"))]
            check_session_ingress(
                self,
                checked,
                kernels,
                &inputs,
                (&plan, &ports),
                (&specs, &emitted),
            );
            #[cfg(feature = "cuda")]
            if self.run_device {
                check_session_ingress(
                    self,
                    checked,
                    kernels,
                    &inputs,
                    (&plan, &ports),
                    (&specs, &emitted),
                );
            }

            self.checked.set(true);
            let output = CpuBackend.memory_read_stream(checked, kernels, channels, inputs)?;
            if self.live == 0 {
                // Reserved writers bind q, but passing it to an empty projection is invalid.
                let bits = checked.log_K_ram();
                let protection = RamPortProtection::new(bits, &[], F128::from_raw(1)).unwrap();
                let ports = RamReadPorts {
                    events: witness.ram_port_events(),
                    memory: None,
                    protection: Some(&protection),
                    q: output.ports.q.as_deref(),
                };
                let lift = BitLinearMap::new(&[F128::from_raw(1); 64]);
                assert!(matches!(
                    ports.project(cycles, bits, &lift),
                    Err(RamError::UnexpectedPortProtectionPoint)
                ));
            }
            Ok(output)
        }
    }

    #[expect(clippy::unwrap_used, reason = "fixed valid RV64I test programs")]
    fn run_guest_mode(
        live: usize,
        explicit_cap: Option<u32>,
        include_straddles: bool,
        run_device: bool,
        check_abort: bool,
    ) {
        #[cfg(not(feature = "cuda"))]
        let _ = run_device;
        #[cfg(feature = "cuda")]
        let _ = check_abort;
        let log_t: u32 = 8;
        let mut configuration = Configuration::RV64I.with(Addon::Xkeccak);
        if include_straddles {
            configuration = configuration.with(Addon::Zicclsm);
        }
        let mut words = vec![
            asm::auipc(9, 1),
            asm::addi(5, 0, -17),
            asm::addi(10, 9, 64),
            asm::addi(11, 9, 320),
            asm::addi(12, 9, 512),
            // Seed non-zero pre-words for Keccak inputs and straddles.
            asm::sd(10, 5, 0),
            asm::sd(11, 5, 0),
            asm::sd(9, 5, 0),
            asm::sd(9, 5, 8),
        ];
        for i in 0..live {
            if i % 2 == 0 {
                words.push(KeccakCall::KeccakF.word());
                words.push(KeccakCall::Sha3_256_64.word());
            } else {
                words.push(KeccakCall::KeccakFXor.word());
                words.push(KeccakCall::Keccak256_64.word());
            }
            match i % 4 {
                0 => {
                    words.push(asm::sd(9, 5, 5));
                    words.push(asm::ld(6, 9, 5));
                }
                1 => {
                    words.push(asm::sw(9, 5, 6));
                    words.push(asm::lw(7, 9, 6));
                }
                2 => {
                    words.push(asm::sh(9, 5, 7));
                    words.push(asm::lh(6, 9, 7));
                }
                _ => {
                    words.push(asm::sd(9, 5, 3));
                    words.push(asm::lhu(7, 9, 7));
                }
            }
            // Shift bases slightly on subsequent iterations so bases vary across records.
            words.push(asm::addi(10, 10, 8));
            words.push(asm::addi(11, 11, 8));
            words.push(asm::addi(12, 12, 8));
        }
        words.push(asm::jolt_success());

        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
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
        let cap = explicit_cap.unwrap_or(live.max(1) as u32);
        let mut entries = vec![
            (RecordType::Keccak(KeccakPartition::Short), cap),
            (RecordType::Keccak(KeccakPartition::Sponge), cap),
        ];
        if include_straddles {
            for family in StraddleFamily::ALL {
                let mut spare = cap - live as u32;
                for &pair in family.pairs() {
                    let count = output
                        .trace
                        .straddles
                        .iter()
                        .filter(|s| s.pair == pair)
                        .count();
                    if count > 0 || live == 0 {
                        entries.push((RecordType::straddle(pair).unwrap(), count as u32 + spare));
                        spare = 0;
                        if live == 0 {
                            break;
                        }
                    }
                }
            }
        }
        let profile = CapacityProfile::from_capacities(entries).unwrap();
        let witness = BinaryJoltWitness::from_facts_with_port_records(
            checked.layout().clone(),
            preprocessing.statics().bytecode.clone(),
            &output.trace.facts,
            preprocessing.initial_ram(&checked),
            &statement.device.memory_layout,
            &output.trace.ports,
            &output.trace.straddles,
            output.trace.precompile_records,
        )
        .unwrap()
        .with_capacity_policy(CapacityPolicy::Profile(profile));

        let probe = CompactProbe {
            witness: &witness,
            committed: OnceCell::new(),
            ports: &output.trace.ports,
            straddles: &output.trace.straddles,
            lowest_address: meta.lowest_address,
            log_t,
            log_k_ram,
            live,
            cap,
            expected_slots: if include_straddles { 4 } else { 2 },
            #[cfg(feature = "cuda")]
            run_device,
            #[cfg(not(feature = "cuda"))]
            check_abort,
            checked: Cell::new(false),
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
        assert!(probe.checked.get());
        verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            &statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap();
    }

    fn run_guest(
        live: usize,
        explicit_cap: Option<u32>,
        include_straddles: bool,
        run_device: bool,
    ) {
        run_guest_mode(live, explicit_cap, include_straddles, run_device, false);
    }

    // keep: (c) host mirror matches CPU prover records for Sponge, Short, StraddleLoad and StraddleStore across live=0,1,3,4
    #[test]
    fn compact_scatter_matches_cpu_prover_for_all_families_and_occupancies() {
        for (live, cap) in [
            (0, Some(2)),
            (1, None),
            (3, Some(4)),
            (3, Some(3)),
            (4, None),
        ] {
            run_guest(live, cap, true, false);
        }
    }

    // keep: (b) dropping ProofBinding before memory.bytecode::fold releases published compact ingress leases so subsequent stages and cuts reserve without Overlap
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn compact_port_ingress_releases_on_abort_before_fold_without_overlap() {
        run_guest_mode(3, Some(4), true, false, true);
    }

    // keep: (c) GPU port_scatter_compact and compact_init_zero_kernel match the host mirror across all families and zero-event cuts
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn native_compact_scatter_matches_host_mirror() {
        run_guest(0, Some(2), false, true);
        for (live, cap) in [
            (0, Some(2)),
            (1, None),
            (3, Some(4)),
            (3, Some(3)),
            (4, None),
        ] {
            run_guest(live, cap, true, true);
        }
    }
}
