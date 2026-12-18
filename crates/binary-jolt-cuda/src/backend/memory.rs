//! The memory batches on a session: `memory.read`, `memory.image`,
//! `memory.value` and `memory.bytecode`.
//!
mod bytecode;
mod composite;
pub(super) use composite::run_batch;

mod image;
mod read;
mod registers;
mod value;

pub(crate) use image::ImageLayout;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use binary_jolt_arith::{integer::placement::RecordPlacement, Layout, MemoryFamily};
use binary_jolt_isa::PortCall;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::{BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::backend::{
    MemoryBytecodeInputs, MemoryReadInputs, MemoryValueInputs,
};
use binary_jolt_prover::prover::bigint::ports::class_flavour;
use binary_jolt_prover::prover::{CpuKernels, ProverPreprocessing};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::stages::memory::bytecode::Output as MemoryBytecodeBatchOutput;
use binary_jolt_verifier::stages::memory::image::Output as MemoryImageBatchOutput;
use binary_jolt_verifier::stages::memory::read::{Output as MemoryReadBatchOutput, RamPortPlan};
use binary_jolt_verifier::stages::memory::value::Output as MemoryValueBatchOutput;
use binary_jolt_verifier::stages::reduce::ports::PortFamilies;
use binary_jolt_verifier::stages::router::cycles::ports::PortLinks;
use binary_jolt_verifier::stages::router::slots::Output as RouterSlotsBatchOutput;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use jolt_field::F128;

use self::bytecode::RecordBytecodeLayout;
use self::image::{prove_image, OnDevice, StagedImage};
use self::read::ReadLayout;
pub(super) use self::read::ReadPorts;
use self::value::ValueLayout;
use super::CudaSession;
use crate::continuation_plan::bridge::IntegerBridgeCapacity;
use crate::device::schedule::bigint::{
    BigintBytecodePlans, BigintCyclesLayout, BigintPortLayout, BigintRecordProjectionPlan,
    ClassLinkScratchLayout, StagedBigintViewSlots, PREFIX_BIT_SUMS_LEN,
};
use crate::device::schedule::bytecode::projection::{Family, ProjectionPlan};
use crate::device::schedule::hosted_records::ports::PortProjectionPlan;
use crate::device::schedule::router_slots::ResidentPrefixTables;
use crate::device::schedule::{bytecode::BytecodeLayout, ScheduleError};
use crate::device::{
    family_prefix_shares, telemetry::Stage, DeviceTelemetry, Shape, BITZ_FRONT, MEMORY_BYTECODE,
    ROUTER_CYCLES, ROUTER_SLOTS,
};
use crate::CapabilityMiss;

pub(super) fn replay_verifier(transcript: &BinaryJoltTranscript) -> BinaryJoltTranscript {
    bytecode::replay_verifier(transcript)
}

/// The optional device layout for each memory batch.
#[derive(Debug, Default)]
pub(crate) struct MemoryLayouts {
    read: Option<ReadLayout>,
    pub(crate) image: Option<ImageLayout>,
    value: Option<ValueLayout>,
    bytecode: Option<BytecodeLayout>,
    record_bytecode: Option<RecordBytecodeLayout>,
    pub(crate) bigint_ports: Option<BigintPortLayout>,
}

impl MemoryLayouts {
    #[cfg(all(test, not(feature = "cuda")))]
    pub(super) fn check_record_batch<S: BitsCommitmentScheme, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        upstream: &MemoryBytecodeInputs<'_>,
        before_host: &BinaryJoltTranscript,
        session: &CudaSession<'_>,
        resident: &CudaSession<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        use crate::device::schedule::bytecode::projection::Sources;
        let rows = upstream.witness.bytecode().rows().len();
        use binary_jolt_prover::state::{Host, RestoreHosted, TakeHosted};
        assert!(self
            .bytecode
            .as_ref()
            .is_some_and(|layout| layout.holds_geometry(checked.log_T(), rows)));
        assert!(self.covers_hosted_ports(checked));
        let members = kernels
            .apply_state(TakeHosted(Host::Bytecode))
            .map_err(super::device)?;
        let malformed = || super::device(composite::shape_error());
        let layout = self.record_bytecode.as_ref().ok_or_else(malformed)?;
        layout.validate(checked, &members)?;
        let trace = session
            .expanded
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let sources = Sources {
            context: session.context(),
            proof: kernels.session().proof_scope(),
            trace: trace.as_ref().ok_or_else(malformed)?,
            committed: None,
            upstream,
            before_host,
            ports: checked,
            port_replay: kernels.session().port_replay(),
            port_interpolation: None,
            port_fault: None,
            port_prefix: None,
        };
        let members = layout.check_occupied(checked, kernels, sources, members, resident)?;
        kernels
            .apply_state(&mut RestoreHosted {
                batch: Host::Bytecode,
                members,
            })
            .map_err(super::device)
    }

    #[cfg(test)]
    pub(crate) fn has_pair_reads(&self) -> bool {
        self.read.as_ref().is_some_and(ReadLayout::has_pair_reads)
    }

    #[cfg(test)]
    pub(crate) fn has_pair_writes(&self) -> bool {
        self.value
            .as_ref()
            .is_some_and(ValueLayout::has_pair_writes)
    }

    pub(crate) fn declared_read(&self) -> bool {
        self.read.is_some()
    }

    pub(crate) fn declared_value(&self) -> bool {
        self.value.is_some()
    }

    pub(crate) fn declared_records(&self) -> bool {
        self.record_bytecode.is_some()
    }

    pub(crate) fn declared_bytecode(&self) -> bool {
        self.bytecode.is_some()
    }

    pub(crate) fn declared_hosted_ports(&self) -> bool {
        self.record_bytecode
            .as_ref()
            .is_some_and(RecordBytecodeLayout::has_hosted_ports)
    }

    pub(crate) fn covers_compact_port_read<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> bool {
        self.read
            .as_ref()
            .is_some_and(|read| read.covers_compact_ports(checked))
            && self
                .value
                .as_ref()
                .is_some_and(|value| value.holds(checked))
    }

    pub(crate) fn covers_compact_port_read_descriptor(
        &self,
        descriptor: &FamilyDescriptor,
        ports: &PortFamilies,
    ) -> bool {
        self.read
            .as_ref()
            .is_some_and(|read| read.covers_compact_ports_descriptor(descriptor, ports))
            && self
                .value
                .as_ref()
                .is_some_and(|value| value.holds_descriptor(descriptor))
    }

    pub(crate) fn check_hosted_port_capability<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<bool, CapabilityMiss> {
        let bytecode_ports = self
            .record_bytecode
            .as_ref()
            .is_some_and(|layout| layout.covers_hosted_ports(checked));
        if !bytecode_ports {
            return Ok(false);
        }
        if !self.covers_compact_port_read(checked) {
            return Err(CapabilityMiss::HostedPortReadLayout);
        }
        Ok(true)
    }

    pub(crate) fn covers_hosted_ports<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> bool {
        self.check_hosted_port_capability(checked).unwrap_or(false)
    }
}

impl Shape {
    /// Declares the native memory read producers for this layout.
    pub fn memory_read(&mut self, layout: &Layout) -> Result<(), ScheduleError> {
        self.declare_memory(
            "memory.read",
            |slots| &mut slots.read,
            |shape| ReadLayout::declare(shape, layout),
        )
    }

    /// Declares the native memory value producers for this layout. Declare
    /// Read first so both stages use the same occupied register family.
    pub fn memory_value(&mut self, layout: &Layout) -> Result<(), ScheduleError> {
        self.declare_memory(
            "memory.value",
            |slots| &mut slots.value,
            |shape| ValueLayout::declare(shape, layout),
        )
    }

    /// Declares the native bytecode producer over resident expanded indices.
    pub fn memory_bytecode(&mut self, log_k: usize) -> Result<(), ScheduleError> {
        self.declare_memory(
            "memory.bytecode",
            |slots| &mut slots.bytecode,
            |shape| {
                let stage = MEMORY_BYTECODE;
                BytecodeLayout::declare_resident(shape, log_k, stage..=stage)
            },
        )
    }

    pub(crate) fn declare_record_bytecode(
        &mut self,
        placement: &RecordPlacement,
    ) -> Result<(), ScheduleError> {
        let log_k = self
            .memory_layouts()
            .bytecode
            .as_ref()
            .map(BytecodeLayout::log_k)
            .ok_or_else(composite::shape_error)?;
        self.declare_memory(
            "memory.bytecode:RecordCheck",
            |slots| &mut slots.record_bytecode,
            |shape| RecordBytecodeLayout::declare(shape, placement, log_k),
        )
    }

    /// Declares concrete resident Xbigint record and port projection plans into
    /// `memory.bytecode` for every Xbigint family in `checked`, returning proof-time
    /// binding handles (`BigintBytecodePlans`).
    pub fn declare_bigint_bytecode<S: BitsCommitmentScheme>(
        &mut self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<BigintBytecodePlans, ScheduleError> {
        let placement = checked
            .families()
            .bigint_placement()
            .ok_or_else(composite::shape_error)?;
        let port_families = checked.port_families();
        let mut record_plans = Vec::new();
        let mut port_plans = Vec::new();
        self.hosted_bytecode(checked, |shape, group, stage| match group.family {
            Family::BigintRecord { class } => {
                let class_placement = placement
                    .classes()
                    .iter()
                    .find(|c| c.ordinal() == class)
                    .ok_or_else(composite::shape_error)?;
                let plan = Arc::new(BigintRecordProjectionPlan::declare(
                    shape,
                    group,
                    stage,
                    class_placement,
                )?);
                record_plans.push(Arc::clone(&plan));
                Ok(Box::new(plan) as Box<dyn ProjectionPlan>)
            }
            Family::Port { id } => {
                let (prefix_slot, geometry) = port_families
                    .families()
                    .iter()
                    .enumerate()
                    .find(|(_, g)| g.id == id)
                    .ok_or_else(composite::shape_error)?;
                if geometry.kind() != Ok(MemoryFamily::Bigint) {
                    return Err(ScheduleError::Unsupported {
                        op_index: 0,
                        op: "declare_bigint_bytecode only declares Xbigint port projections",
                    });
                }
                let plan = Arc::new(PortProjectionPlan::declare(
                    shape,
                    geometry,
                    group,
                    stage,
                    prefix_slot,
                )?);
                port_plans.push(Arc::clone(&plan));
                Ok(Box::new(plan) as Box<dyn ProjectionPlan>)
            }
            _ => Err(ScheduleError::Unsupported {
                op_index: 0,
                op: "declare_bigint_bytecode encountered a non-Xbigint hosted family",
            }),
        })?;
        Ok(BigintBytecodePlans::new(record_plans, port_plans))
    }

    /// Declares all device tables and concrete `memory.bytecode` projection plans for
    /// resident Xbigint ports, prefix staging, and cycle links on this [`Shape`].
    pub fn declare_bigint_ports<S: BitsCommitmentScheme>(
        &mut self,
        checked: &CheckedInputs<'_, S>,
        prefix_pairs_cap: usize,
    ) -> Result<(), ScheduleError> {
        let bytecode_plans = self.declare_bigint_bytecode(checked)?;
        let bridge = IntegerBridgeCapacity::for_families(checked.families())
            .map_err(|_| composite::shape_error())?;
        self.declare_bigint_port_tables(
            checked.families(),
            checked.port_links(),
            bytecode_plans,
            bridge.prefix_members,
            prefix_pairs_cap,
            false,
        )
    }

    /// Declares device-resident Xbigint port scratch, prefix/cycle staging tables,
    /// and host-promotion staging slots from a cut's [`FamilyDescriptor`] and
    /// already-declared `bytecode_plans`.
    pub(crate) fn declare_bigint_ports_for_descriptor(
        &mut self,
        families: &FamilyDescriptor,
        port_links: &PortLinks,
        bytecode_plans: BigintBytecodePlans,
        prefix_members_cap: usize,
        prefix_pairs_cap: usize,
    ) -> Result<(), ScheduleError> {
        self.declare_bigint_port_tables(
            families,
            port_links,
            bytecode_plans,
            prefix_members_cap,
            prefix_pairs_cap,
            true,
        )
    }

    fn declare_bigint_port_tables(
        &mut self,
        families: &FamilyDescriptor,
        port_links: &PortLinks,
        bytecode_plans: BigintBytecodePlans,
        prefix_members_cap: usize,
        prefix_pairs_cap: usize,
        stage_views: bool,
    ) -> Result<(), ScheduleError> {
        let placement = families
            .bigint_placement()
            .ok_or_else(composite::shape_error)?;
        let ported_count = placement.ported().count();
        let max_record_bits = placement
            .ported()
            .filter_map(|c| c.ports().map(|t| t.capacity_log() as usize))
            .max()
            .unwrap_or(0);
        let max_live = placement
            .ported()
            .map(|c| usize::try_from(c.live()).unwrap_or(usize::MAX))
            .max()
            .unwrap_or(0);
        let prefix_max_live = BigintPortLayout::prefix_record_weights_len(max_live);
        let max_ports = port_links
            .classes
            .iter()
            .map(|l| l.registers.len())
            .max()
            .unwrap_or(3)
            .max(1);
        let prefix_fields_cap = ResidentPrefixTables::gather_fields(
            prefix_members_cap,
            family_prefix_shares(families),
            prefix_pairs_cap,
        )?;
        let class_specs: Vec<(usize, bool)> = placement
            .ported()
            .map(|class| {
                let record_bits = class
                    .ports()
                    .ok_or_else(composite::shape_error)?
                    .capacity_log() as usize;
                let flavour = class_flavour(class).map_err(|_| composite::shape_error())?;
                let family_id = RamPortPlan::family(PortCall::Bigint(flavour));
                let has_link = port_links
                    .classes
                    .iter()
                    .any(|link| link.family == family_id);
                Ok((record_bits, has_link))
            })
            .collect::<Result<_, ScheduleError>>()?;
        let log_t = families.log_T();
        self.declare_memory(
            "bigint.ports",
            |slots| &mut slots.bigint_ports,
            |shape| {
                let link_scratch = ClassLinkScratchLayout::declare(
                    shape,
                    max_record_bits,
                    max_ports,
                    ROUTER_CYCLES,
                )
                .map_err(|_| composite::shape_error())?;
                let prefix_fields =
                    shape.table::<F128>(prefix_fields_cap, ROUTER_SLOTS..=ROUTER_SLOTS)?;
                let prefix_record_weights =
                    shape.table::<F128>(prefix_max_live, ROUTER_SLOTS..=ROUTER_SLOTS)?;
                let prefix_bit_sums =
                    shape.table::<F128>(PREFIX_BIT_SUMS_LEN, ROUTER_SLOTS..=ROUTER_SLOTS)?;
                let cycles = (!class_specs.is_empty())
                    .then(|| BigintCyclesLayout::declare(shape, log_t, &class_specs, ROUTER_CYCLES))
                    .transpose()?;
                let staged_count = if stage_views { ported_count } else { 0 };
                let mut staged_views = Vec::with_capacity(staged_count);
                for class in placement.ported().take(staged_count) {
                    let tiles = class.ports().ok_or_else(composite::shape_error)?;
                    let live = usize::try_from(class.live())
                        .map_err(|_| composite::shape_error())?
                        .max(1);
                    let words = tiles.words().max(1);
                    let accessors = tiles.bases().len().max(1);
                    let headers = shape.table::<u32>(live * 4, BITZ_FRONT..=MEMORY_BYTECODE)?;
                    let old = shape
                        .table::<u64>(live * accessors * words, BITZ_FRONT..=MEMORY_BYTECODE)?;
                    let deltas = shape.table::<u64>(live * words, BITZ_FRONT..=MEMORY_BYTECODE)?;
                    let fault = shape.table::<u32>(2, BITZ_FRONT..=MEMORY_BYTECODE)?;
                    staged_views.push(StagedBigintViewSlots {
                        ordinal: class.ordinal(),
                        headers,
                        old,
                        deltas,
                        fault,
                    });
                }
                Ok(BigintPortLayout {
                    bytecode_plans,
                    link_scratch,
                    prefix_fields,
                    prefix_record_weights,
                    prefix_bit_sums,
                    prefix_fields_cap,
                    prefix_max_live,
                    cycles,
                    staged_views,
                })
            },
        )
    }

    pub(crate) fn bigint_ports_for(
        &self,
        families: &FamilyDescriptor,
    ) -> Option<&BigintPortLayout> {
        self.memory_layouts_for(families).bigint_ports.as_ref()
    }
}

/// One count per memory batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryWork {
    pub read: usize,
    pub image: usize,
    pub value: usize,
    pub bytecode: usize,
}

/// The kernel launches and copies each memory batch's override counted, as
/// [`DeviceTelemetry`] deltas summed over its calls, with the caveat of
/// [`StageTelemetry`](crate::StageTelemetry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryTelemetry {
    pub read: DeviceTelemetry,
    pub image: DeviceTelemetry,
    pub value: DeviceTelemetry,
    pub bytecode: DeviceTelemetry,
}

const READ: usize = 0;
const IMAGE: usize = 1;
const VALUE: usize = 2;
const BYTECODE: usize = 3;

/// A session's memory batch counters and its staged program image.
#[derive(Debug, Default)]
pub(crate) struct MemoryState {
    /// Runs on the device, in [`MemoryWork`] order.
    device: [AtomicUsize; 4],
    /// Runs of the CPU batch, in [`MemoryWork`] order.
    host: [AtomicUsize; 4],
    telemetry: Mutex<[DeviceTelemetry; 4]>,
    staged: Mutex<Option<Arc<StagedImage>>>,
}

fn counts(counters: &[AtomicUsize; 4]) -> MemoryWork {
    let [read, image, value, bytecode] = counters.each_ref().map(|n| n.load(Ordering::Relaxed));
    MemoryWork {
        read,
        image,
        value,
        bytecode,
    }
}

impl CudaSession<'_> {
    /// Stages the committed program image of `preprocessing` for batch
    /// `memory.image`, replacing any earlier staging, and returns whether it
    /// staged one. A public program has no committed image: it clears the
    /// staging and returns `false`. A later proof of another program finds
    /// the staging foreign and proves the batch on the CPU.
    pub fn stage_image<S: BitsCommitmentProver>(
        &self,
        preprocessing: &ProverPreprocessing<S>,
    ) -> bool {
        let staged = StagedImage::new(preprocessing).map(Arc::new);
        let held = staged.is_some();
        *self
            .memory
            .staged
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = staged;
        held
    }

    /// How many times each memory batch ran on the device.
    pub fn memory_work(&self) -> MemoryWork {
        counts(&self.memory.device)
    }

    /// How many times each memory batch ran its CPU stage.
    pub fn memory_fallbacks(&self) -> MemoryWork {
        counts(&self.memory.host)
    }

    /// The telemetry each memory batch's override added so far.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn memory_telemetry(&self) -> MemoryTelemetry {
        let [read, image, value, bytecode] = *self
            .memory
            .telemetry
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        MemoryTelemetry {
            read,
            image,
            value,
            bytecode,
        }
    }

    /// Runs `body`, adds its telemetry delta to memory batch `index`, and
    /// counts a device run when it returns `(_, true)`, else a CPU run.
    fn measure_memory<R>(
        &self,
        index: usize,
        body: impl FnOnce() -> Result<(R, bool), BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        let stage = [Stage::Read, Stage::Image, Stage::Value, Stage::Bytecode][index];
        let before = DeviceTelemetry::local();
        let result = self.track(stage, body);
        let delta = DeviceTelemetry::local().since(before);
        {
            let mut telemetry = self
                .memory
                .telemetry
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            telemetry[index] = telemetry[index].plus(delta);
        }
        let (value, device) = result?;
        let counters = if device {
            &self.memory.device
        } else {
            &self.memory.host
        };
        let _ = counters[index].fetch_add(1, Ordering::Relaxed);
        Ok(value)
    }

    pub(super) fn prove_memory_read<
        S: BitsCommitmentProver,
        T: PreparedTranscript,
        D: DigitWord,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut WireOutput),
        inputs: MemoryReadInputs<'_>,
    ) -> Result<MemoryReadBatchOutput, BinaryJoltProverError> {
        let _span = tracing::info_span!("cuda.memory.read").entered();
        self.measure_memory(READ, || {
            self.bind_scope(kernels.session().proof_scope())?;
            read::prove_read(
                self,
                self.shape
                    .memory_layouts_for(checked.families())
                    .read
                    .as_ref(),
                checked,
                kernels,
                (transcript, vectors, wire),
                inputs,
            )
        })
    }

    pub(super) fn prove_memory_image<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
        D: DigitWord,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        channels: (&mut T, &mut WireOutput),
        slots: &RouterSlotsBatchOutput,
        read: &MemoryReadBatchOutput,
    ) -> Result<MemoryImageBatchOutput, BinaryJoltProverError> {
        let _span = tracing::info_span!("cuda.memory.image").entered();
        let (layout, staged) = tracing::info_span!("cuda.memory.image.staging").in_scope(|| {
            let staged = self
                .memory
                .staged
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            (self.shape.memory_layouts().image.as_ref(), staged)
        });
        let proved = self.measure_memory(IMAGE, || {
            self.bind_scope(kernels.session().proof_scope())?;
            prove_image(
                layout,
                staged.as_deref(),
                checked,
                kernels,
                witness,
                channels,
                slots,
                read,
                || self.allow_host("memory.image"),
                |layout, staged, offset| OnDevice::open(&self.context, layout, staged, offset),
            )
        });
        tracing::info_span!("cuda.memory.image.staged_drop").in_scope(|| drop(staged));
        proved
    }

    pub(super) fn prove_memory_value<
        S: BitsCommitmentProver,
        T: PreparedTranscript,
        D: DigitWord,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: MemoryValueInputs<'_>,
    ) -> Result<MemoryValueBatchOutput, BinaryJoltProverError> {
        let _span = tracing::info_span!("cuda.memory.value").entered();
        self.measure_memory(VALUE, || {
            self.bind_scope(kernels.session().proof_scope())?;
            let _ports = self.binding.as_ref().and_then(|proof| {
                proof
                    .ram_ports
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .lease
                    .take()
            });
            value::prove_value(
                self,
                self.shape
                    .memory_layouts_for(checked.families())
                    .value
                    .as_ref(),
                checked,
                kernels,
                channels,
                inputs,
            )
        })
    }

    pub(super) fn prove_memory_bytecode<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
        D: DigitWord,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: MemoryBytecodeInputs<'_>,
        host: impl FnOnce(
            &mut T,
            &mut CpuKernels<'_, D>,
            &mut WireOutput,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<MemoryBytecodeBatchOutput, BinaryJoltProverError> {
        let _span = tracing::info_span!("cuda.memory.bytecode").entered();
        let layouts = self.shape.memory_layouts_for(checked.families());
        self.measure_memory(BYTECODE, || {
            self.bind_scope(kernels.session().proof_scope())?;
            bytecode::prove_bytecode(
                self,
                layouts.bytecode.as_ref(),
                layouts.record_bytecode.as_ref(),
                checked,
                kernels,
                channels,
                inputs,
                host,
            )
        })
    }
}

#[cfg(test)]
mod tests;
