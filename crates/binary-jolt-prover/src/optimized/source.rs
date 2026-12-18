//! The prover's source lifecycle: the validated trace view, its groups and
//! the scatter plan.

use crate::plane::DigitWord;
use crate::state::ProofScope;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::router::cycle::RoutersCycleCore;
use binary_jolt_kernels::router::shape::RouterShape;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::TraceView;
use binary_jolt_kernels::source::{
    ColumnDecode, CycleSource, GroupPlan, OptionalGroup, PrepareRequest, PresentGroup,
    TraceDecodePlan, ValidatedTrace,
};
use binary_jolt_kernels::BinaryJoltKernelError;
use jolt_field::F128;
use jolt_kernels::{KernelError, LifecycleViolation};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::sync::Arc;

/// Traces at or above this cycle count validate without materializing the seven
/// unpacked byte groups upfront, decoding each group on demand when taken.
const LAZY_GROUP_CYCLES: usize = 1 << 12;
const DECODE_CHUNK_CYCLES: usize = 1 << 14;

/// Where [`SharedSource::prepare`] decodes the groups. The CPU walk is the only
/// preparation; a device backend places its batches through `ProvingBackend`.
#[derive(Clone, Default)]
pub enum SourcePreparation {
    #[default]
    Cpu,
}
impl SourcePreparation {
    /// The preparation's injected fault at `step`; the CPU walk injects none.
    #[cfg(feature = "test-utils")]
    pub(crate) fn step_fault(
        &self,
        #[expect(unused_variables, reason = "the CPU walk injects no faults")] step: &'static str,
    ) -> Result<(), KernelError<F128>> {
        match self {
            Self::Cpu => Ok(()),
        }
    }
}

/// The proof a source is prepared for: its state's scope and, on an outer device
/// route, its epoch; on a device, the record of the proof contexts it admits.
#[derive(Clone)]
pub(crate) struct ProofIdentity {
    #[expect(dead_code, reason = "only device outer groups record their proof")]
    pub(crate) scope: ProofScope,
}

pub type SourceTrace<D> = Arc<ValidatedTrace<TraceView<D>>>;

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct PreparedSource<D: DigitWord> {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    trace: Option<SourceTrace<D>>,
    groups: PreparedGroups,
    plan: ScatterPlanState<D>,
}

/// A group built with the source; once transferred it is never rebuilt.
#[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
pub enum GroupState<T> {
    Held(#[cfg_attr(feature = "allocative", allocative(skip))] T),
    Taken,
}

fn already_taken(resource: &'static str) -> KernelError<F128> {
    KernelError::Lifecycle {
        resource,
        violation: LifecycleViolation::AlreadyTaken,
    }
}

/// The source's handle on the scatter plan; release drops it for good.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum ScatterPlanState<D: DigitWord> {
    Unwritten,
    Held(#[cfg_attr(feature = "allocative", allocative(skip))] Arc<ScatterPlan<TraceView<D>>>),
    Released,
}

const BYTECODE_CHUNKS: &str = "bytecode chunk group";
const RAM_CHUNKS: &str = "RAM chunk group";

/// The bytecode and RAM chunk groups, held on the host for their chunk
/// products, or `Device` when the device decodes them.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum ChunkGroupsState {
    Device,
    Available {
        bytecode: GroupState<PresentGroup>,
        ram: GroupState<PresentGroup>,
    },
}

#[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
enum LazyGroup<T> {
    Held(#[cfg_attr(feature = "allocative", allocative(skip))] T),
    Planned(#[cfg_attr(feature = "allocative", allocative(skip))] GroupPlan),
    Taken,
}

impl<T> LazyGroup<T> {
    fn take<D: DigitWord>(
        &mut self,
        resource: &'static str,
        trace: Option<&SourceTrace<D>>,
        decode: impl FnOnce(&TraceView<D>, GroupPlan) -> Result<T, KernelError<F128>>,
    ) -> Result<T, KernelError<F128>> {
        match std::mem::replace(self, Self::Taken) {
            Self::Held(group) => Ok(group),
            Self::Planned(plan) => {
                let trace = trace.ok_or(KernelError::InvariantViolation {
                    reason: "device-only source has no host trace",
                })?;
                decode(trace.source(), plan)
            }
            Self::Taken => Err(already_taken(resource)),
        }
    }
}

enum CompiledColumn {
    Field {
        shift: usize,
        mask: u64,
        offset: u16,
    },
    Kind([u8; TraceDecodePlan::VARIANT_ROWS]),
    Register(Vec<u8>),
    RegisterDirect(usize),
}

fn decode_group_bytes<D: DigitWord>(
    trace: &TraceView<D>,
    plan: &GroupPlan,
    optional: bool,
) -> Result<Vec<u8>, KernelError<F128>> {
    let cycles = plan.cycles();
    let cols = plan.columns();
    let width = cols.len();
    if width == 0 || cycles == 0 {
        return Ok(Vec::new());
    }
    let decode = trace.decode_plan();
    let digits = trace.as_slice().digits();
    let bias = u16::from(!optional);
    let rules: Vec<ColumnDecode> = cols
        .iter()
        .map(|&col| {
            decode
                .columns
                .get(col)
                .copied()
                .ok_or(KernelError::InvariantViolation {
                    reason: "group plan column leaves the trace decode plan",
                })
        })
        .collect::<Result<_, _>>()?;
    let mut bytes = unsafe_allocate_zero_vec::<u8>(plan.len());
    if let Some(fields) = rules
        .iter()
        .map(|rule| match *rule {
            ColumnDecode::Field(field) => {
                Some((field.shift, field.mask, field.add.wrapping_sub(bias)))
            }
            ColumnDecode::Kind { .. } | ColumnDecode::Register { .. } => None,
        })
        .collect::<Option<Vec<_>>>()
    {
        bytes
            .par_chunks_mut(DECODE_CHUNK_CYCLES * width)
            .zip(digits.par_chunks(DECODE_CHUNK_CYCLES))
            .for_each(|(out, words)| {
                for (dst, &word) in out.chunks_exact_mut(width).zip(words) {
                    for (slot, &(shift, mask, offset)) in dst.iter_mut().zip(&fields) {
                        *slot =
                            (((word >> shift).low_u64() & mask) as u16).wrapping_add(offset) as u8;
                    }
                }
            });
        return Ok(bytes);
    }
    if rules
        .iter()
        .all(|rule| matches!(rule, ColumnDecode::Register { .. }))
    {
        let rows = trace.bytecode_rows();
        let bc_shift = decode.bytecode_index.shift;
        let bc_mask = decode.bytecode_index.mask;
        if rows <= cycles {
            let mut table = vec![0_u8; rows * width];
            for (row, dst) in table.chunks_exact_mut(width).enumerate() {
                for (slot, &col) in dst.iter_mut().zip(cols) {
                    let encoded = trace.row_digit(col, row).map_or(0_u16, |d| (d + 1) as u16);
                    *slot = encoded.wrapping_sub(bias) as u8;
                }
            }
            bytes
                .par_chunks_mut(DECODE_CHUNK_CYCLES * width)
                .zip(digits.par_chunks(DECODE_CHUNK_CYCLES))
                .for_each(|(out, words)| {
                    for (dst, &word) in out.chunks_exact_mut(width).zip(words) {
                        let row = ((word >> bc_shift).low_u64() & bc_mask) as usize;
                        if let Some(src) = table.get(row * width..(row + 1) * width) {
                            dst.copy_from_slice(src);
                        }
                    }
                });
        } else {
            // Avoid a `rows * width` temporary table on sparse high-row/low-cycle traces.
            bytes
                .par_chunks_mut(DECODE_CHUNK_CYCLES * width)
                .zip(digits.par_chunks(DECODE_CHUNK_CYCLES))
                .for_each(|(out, words)| {
                    for (dst, &word) in out.chunks_exact_mut(width).zip(words) {
                        let row = ((word >> bc_shift).low_u64() & bc_mask) as usize;
                        if row < rows {
                            for (slot, &col) in dst.iter_mut().zip(cols) {
                                let encoded =
                                    trace.row_digit(col, row).map_or(0_u16, |d| (d + 1) as u16);
                                *slot = encoded.wrapping_sub(bias) as u8;
                            }
                        }
                    }
                });
        }
        return Ok(bytes);
    }
    if let [ColumnDecode::Kind { selector }] = rules.as_slice() {
        let mut lut = [0_u8; TraceDecodePlan::VARIANT_ROWS];
        for (variant, slot) in lut.iter_mut().enumerate() {
            *slot = decode.kinds[variant * decode.kind_stride + *selector].wrapping_sub(bias) as u8;
        }
        let v_shift = decode.variant.shift;
        let v_mask = decode.variant.mask;
        bytes
            .par_chunks_mut(DECODE_CHUNK_CYCLES)
            .zip(digits.par_chunks(DECODE_CHUNK_CYCLES))
            .for_each(|(out, words)| {
                for (slot, &word) in out.iter_mut().zip(words) {
                    let variant = (((word >> v_shift).low_u64() & v_mask) as usize)
                        % TraceDecodePlan::VARIANT_ROWS;
                    *slot = lut[variant];
                }
            });
        return Ok(bytes);
    }
    let rows = trace.bytecode_rows();
    let compiled: Vec<CompiledColumn> = cols
        .iter()
        .zip(&rules)
        .map(|(&col, &rule)| match rule {
            ColumnDecode::Field(field) => CompiledColumn::Field {
                shift: field.shift,
                mask: field.mask,
                offset: field.add.wrapping_sub(bias),
            },
            ColumnDecode::Kind { selector } => {
                let mut lut = [0_u8; TraceDecodePlan::VARIANT_ROWS];
                for (variant, slot) in lut.iter_mut().enumerate() {
                    *slot = decode.kinds[variant * decode.kind_stride + selector].wrapping_sub(bias)
                        as u8;
                }
                CompiledColumn::Kind(lut)
            }
            ColumnDecode::Register { .. } if rows <= cycles => {
                let mut table = vec![0_u8; rows];
                for (row, slot) in table.iter_mut().enumerate() {
                    let encoded = trace.row_digit(col, row).map_or(0_u16, |d| (d + 1) as u16);
                    *slot = encoded.wrapping_sub(bias) as u8;
                }
                CompiledColumn::Register(table)
            }
            ColumnDecode::Register { .. } => CompiledColumn::RegisterDirect(col),
        })
        .collect();
    let v_shift = decode.variant.shift;
    let v_mask = decode.variant.mask;
    let bc_shift = decode.bytecode_index.shift;
    let bc_mask = decode.bytecode_index.mask;
    bytes
        .par_chunks_mut(DECODE_CHUNK_CYCLES * width)
        .zip(digits.par_chunks(DECODE_CHUNK_CYCLES))
        .for_each(|(out, words)| {
            for (dst, &word) in out.chunks_exact_mut(width).zip(words) {
                let variant = (((word >> v_shift).low_u64() & v_mask) as usize)
                    % TraceDecodePlan::VARIANT_ROWS;
                for (slot, col) in dst.iter_mut().zip(&compiled) {
                    *slot = match col {
                        CompiledColumn::Field {
                            shift,
                            mask,
                            offset,
                        } => (((word >> *shift).low_u64() & *mask) as u16).wrapping_add(*offset)
                            as u8,
                        CompiledColumn::Kind(lut) => lut[variant],
                        CompiledColumn::Register(table) => {
                            let row = ((word >> bc_shift).low_u64() & bc_mask) as usize;
                            table.get(row).copied().unwrap_or(0)
                        }
                        CompiledColumn::RegisterDirect(col) => {
                            let row = ((word >> bc_shift).low_u64() & bc_mask) as usize;
                            if row < rows {
                                let encoded =
                                    trace.row_digit(*col, row).map_or(0_u16, |d| (d + 1) as u16);
                                encoded.wrapping_sub(bias) as u8
                            } else {
                                0
                            }
                        }
                    };
                }
            }
        });
    Ok(bytes)
}

fn decode_present<D: DigitWord>(
    trace: &TraceView<D>,
    plan: GroupPlan,
) -> Result<PresentGroup, KernelError<F128>> {
    let bytes = decode_group_bytes(trace, &plan, false)?;
    PresentGroup::from_bytes(plan, bytes).map_err(KernelError::backend)
}

fn decode_optional<D: DigitWord>(
    trace: &TraceView<D>,
    plan: GroupPlan,
) -> Result<OptionalGroup, KernelError<F128>> {
    let bytes = decode_group_bytes(trace, &plan, true)?;
    OptionalGroup::from_bytes(plan, bytes).map_err(KernelError::backend)
}

fn take_prepared_groups(
    present: &mut impl Iterator<Item = LazyGroup<PresentGroup>>,
    optional: &mut impl Iterator<Item = LazyGroup<OptionalGroup>>,
) -> Result<PreparedGroups, KernelError<F128>> {
    let mut next_present = || {
        present.next().ok_or(KernelError::InvariantViolation {
            reason: "preparation omitted a present group",
        })
    };
    let mut next_optional = || {
        optional.next().ok_or(KernelError::InvariantViolation {
            reason: "preparation omitted an optional group",
        })
    };
    Ok(PreparedGroups {
        bytecode: next_present()?,
        ram: next_present()?,
        pos: next_present()?,
        registers: next_present()?,
        selectors: next_optional()?,
        store: next_optional()?,
        flag: next_optional()?,
    })
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct PreparedGroups {
    bytecode: LazyGroup<PresentGroup>,
    ram: LazyGroup<PresentGroup>,
    pos: LazyGroup<PresentGroup>,
    registers: LazyGroup<PresentGroup>,
    selectors: LazyGroup<OptionalGroup>,
    store: LazyGroup<OptionalGroup>,
    flag: LazyGroup<OptionalGroup>,
}

/// One fixed request per session: four present groups and three optional groups.
/// Chunk products take bytecode and RAM; the cycle group takes selectors; the
/// packed outer block takes Pos and the flag; MemoryTrace takes registers and
/// store. On the device route the packed outer block's Pos and flag are its
/// device groups; the host Pos and flag are never held.
/// On the router route the cycle group's selectors are the router member's
/// device group too, and the host selectors are never held either.
/// Untaken groups and the trace drop with the session. A taken group or a
/// released plan is never rebuilt.
#[derive(Default)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum SharedSource<D: DigitWord> {
    #[default]
    Unwritten,
    Prepared(Box<PreparedSource<D>>),
}

/// The canonical source request: the bytecode and RAM chunks, Pos and the register
/// fields, then the cycle group's selectors under `shapes`, the store and the flag.
pub(crate) fn canonical_request(
    columns: &TraceLayout,
    shapes: &[RouterShape],
) -> Result<PrepareRequest, KernelError<F128>> {
    let pos = (0..columns.pos_digits())
        .map(|digit| {
            columns.pos(digit).ok_or(KernelError::InvariantViolation {
                reason: "position digit is absent from the layout",
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(PrepareRequest {
        present: vec![
            columns.bytecode_chunks().to_vec(),
            columns.ram_chunks().to_vec(),
            pos,
            vec![columns.rs1(), columns.rs2(), columns.rd()],
        ],
        optional: vec![
            RoutersCycleCore::columns(shapes),
            vec![columns.store()],
            vec![columns.keys_differ()],
        ],
    })
}

impl<D: DigitWord> SharedSource<D> {
    pub(crate) fn is_prepared(&self) -> bool {
        !matches!(self, Self::Unwritten)
    }

    pub(crate) fn prepared_trace(&self) -> Option<SourceTrace<D>> {
        match self {
            Self::Prepared(prepared) => prepared.trace.as_ref().map(Arc::clone),
            Self::Unwritten => None,
        }
    }
}
impl<D: DigitWord> SharedSource<D> {
    /// Canonical lazy source preparation, with no fallback: the first call
    /// makes the one request and publishes the trace and its groups; later
    /// calls share the trace. `shapes` are the proof's router shapes; they
    /// select the cycle group's selector columns. The device route records
    /// `identity` with its outer groups, and continues from `validated`, the
    /// preflight's host checks of `trace`, when they ran.
    pub(crate) fn prepare(
        &mut self,
        trace: &Arc<TraceView<D>>,
        shapes: &[RouterShape],
        preparation: &SourcePreparation,
        #[expect(unused_variables, reason = "only the device route records it")]
        identity: ProofIdentity,
    ) -> Result<SourceTrace<D>, KernelError<F128>> {
        if let Self::Prepared(prepared) = self {
            return prepared.trace.as_ref().map(Arc::clone).ok_or_else(|| {
                KernelError::InvariantViolation {
                    reason: "device-only source has no host trace",
                }
            });
        }
        let _prepare = tracing::info_span!("source.prepare").entered();
        let source = Arc::clone(trace);
        let request = canonical_request(source.layout(), shapes)?;
        let lazy = source.cycles() >= LAZY_GROUP_CYCLES;
        let (trace, groups) = match preparation {
            SourcePreparation::Cpu if lazy => {
                let (trace, plans) = tracing::info_span!("source.validate")
                    .in_scope(|| ValidatedTrace::validate(source, request))
                    .map_err(BinaryJoltKernelError::from)?;
                let mut present = plans.present.into_iter().map(LazyGroup::Planned);
                let mut optional = plans.optional.into_iter().map(LazyGroup::Planned);
                (trace, take_prepared_groups(&mut present, &mut optional)?)
            }
            SourcePreparation::Cpu => {
                let (trace, groups) = tracing::info_span!("source.validate")
                    .in_scope(|| ValidatedTrace::prepare(source, request))
                    .map_err(BinaryJoltKernelError::from)?;
                let mut present = groups.present.into_iter().map(LazyGroup::Held);
                let mut optional = groups.optional.into_iter().map(LazyGroup::Held);
                (trace, take_prepared_groups(&mut present, &mut optional)?)
            }
        };
        let trace = Arc::new(trace);
        *self = Self::Prepared(Box::new(PreparedSource {
            trace: Some(Arc::clone(&trace)),
            groups,
            plan: ScatterPlanState::Unwritten,
        }));
        Ok(trace)
    }

    fn take_group<T>(
        &mut self,
        take: impl FnOnce(&mut PreparedSource<D>) -> Result<T, KernelError<F128>>,
    ) -> Result<T, KernelError<F128>> {
        match self {
            Self::Prepared(prepared) => take(prepared),
            Self::Unwritten => Err(KernelError::Lifecycle {
                resource: "source",
                violation: LifecycleViolation::Unwritten,
            }),
        }
    }
    pub fn take_bytecode_group(&mut self) -> Result<PresentGroup, KernelError<F128>> {
        self.take_group(|prepared| {
            prepared
                .groups
                .bytecode
                .take(BYTECODE_CHUNKS, prepared.trace.as_ref(), decode_present)
        })
    }
    pub fn take_ram_group(&mut self) -> Result<PresentGroup, KernelError<F128>> {
        self.take_group(|prepared| {
            prepared
                .groups
                .ram
                .take(RAM_CHUNKS, prepared.trace.as_ref(), decode_present)
        })
    }
    pub fn take_pos_group(&mut self) -> Result<PresentGroup, KernelError<F128>> {
        self.take_group(|prepared| {
            prepared
                .groups
                .pos
                .take("Pos group", prepared.trace.as_ref(), decode_present)
        })
    }

    pub fn take_register_group(&mut self) -> Result<PresentGroup, KernelError<F128>> {
        self.take_group(|prepared| {
            prepared.groups.registers.take(
                "register group",
                prepared.trace.as_ref(),
                decode_present,
            )
        })
    }
    pub fn take_selector_group(&mut self) -> Result<OptionalGroup, KernelError<F128>> {
        self.take_group(|prepared| {
            prepared.groups.selectors.take(
                "selector group",
                prepared.trace.as_ref(),
                decode_optional,
            )
        })
    }

    pub fn take_store_group(&mut self) -> Result<OptionalGroup, KernelError<F128>> {
        self.take_group(|prepared| {
            prepared
                .groups
                .store
                .take("store group", prepared.trace.as_ref(), decode_optional)
        })
    }
    pub fn take_flag_group(&mut self) -> Result<OptionalGroup, KernelError<F128>> {
        self.take_group(|prepared| {
            prepared
                .groups
                .flag
                .take("flag group", prepared.trace.as_ref(), decode_optional)
        })
    }
    /// Canonical lazy scatter plan, with no fallback: the first caller builds
    /// it from the prepared trace and later callers share it. A released plan
    /// is never rebuilt.
    pub fn plan(&mut self) -> Result<Arc<ScatterPlan<TraceView<D>>>, KernelError<F128>> {
        let Self::Prepared(prepared) = self else {
            return Err(KernelError::Lifecycle {
                resource: "source",
                violation: LifecycleViolation::Unwritten,
            });
        };
        match &prepared.plan {
            ScatterPlanState::Held(plan) => return Ok(Arc::clone(plan)),
            ScatterPlanState::Released => return Err(already_taken("scatter plan")),
            ScatterPlanState::Unwritten => {}
        }
        let plan = Arc::new(
            ScatterPlan::new(Arc::clone(prepared.trace.as_ref().ok_or(
                KernelError::InvariantViolation {
                    reason: "device-only source has no host scatter plan",
                },
            )?))
            .map_err(BinaryJoltKernelError::from)?,
        );
        prepared.plan = ScatterPlanState::Held(Arc::clone(&plan));
        Ok(plan)
    }
    pub fn release_plan(&mut self) -> Result<(), KernelError<F128>> {
        match self {
            Self::Prepared(prepared) => prepared.release_plan(),
            Self::Unwritten => Err(KernelError::Lifecycle {
                resource: "source",
                violation: LifecycleViolation::Unwritten,
            }),
        }
    }
}

impl<D: DigitWord> PreparedSource<D> {
    fn release_plan(&mut self) -> Result<(), KernelError<F128>> {
        if matches!(self.plan, ScatterPlanState::Unwritten) {
            return Err(KernelError::Lifecycle {
                resource: "scatter plan",
                violation: LifecycleViolation::Unwritten,
            });
        }
        self.plan = ScatterPlanState::Released;
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "literal fixtures fail their tests")]
mod tests {
    use super::*;
    use crate::key::StaticBytecode;
    use crate::plane::{BinaryJoltWitness, TraceRef, WitnessTrace};
    use crate::state::BinaryProofState;
    use binary_jolt_arith::{Bytecode, Configuration, CycleFacts, Layout};
    use binary_jolt_isa::{decode_instruction, Profile};

    // keep: (c) lazy group decoding matches eager ValidatedTrace::prepare byte-for-byte across all seven groups
    #[test]
    fn lazy_groups_match_eager_prepare_across_configurations() {
        for configuration in [Configuration::RV64I, Configuration::from_mask(63).unwrap()] {
            let layout = Layout::new_with_configuration(3, 6, 0, configuration).unwrap();
            let instructions: Vec<_> = [0x0070_0093, 0xffe0_8093, 0x0010_3023, 0x0000_006f]
                .into_iter()
                .enumerate()
                .map(|(i, word)| {
                    decode_instruction(word, 4 * i as u64, false, &Profile::RV64I).unwrap()
                })
                .collect();
            let bytecode =
                StaticBytecode::new(Bytecode::preprocess(&instructions, &layout).unwrap()).unwrap();
            let mut facts = vec![
                CycleFacts {
                    bytecode_index: 3,
                    next_pc: 12,
                    ..CycleFacts::default()
                };
                LAZY_GROUP_CYCLES
            ];
            facts[0] = CycleFacts {
                bytecode_index: 0,
                rd_post_value: 7,
                next_pc: 4,
                ..CycleFacts::default()
            };
            facts[1] = CycleFacts {
                bytecode_index: 1,
                rs1_value: 7,
                rd_pre_value: 7,
                rd_post_value: 5,
                next_pc: 8,
                ..CycleFacts::default()
            };
            facts[2] = CycleFacts {
                bytecode_index: 2,
                rd_pre_value: 5,
                rd_post_value: 5,
                ram_pre_value: 9,
                ram_post_value: 5,
                next_pc: 12,
                ..CycleFacts::default()
            };
            let witness =
                BinaryJoltWitness::from_facts(layout, bytecode, &facts, vec![(0, 9)]).unwrap();
            let WitnessTrace::Narrow(packed) = &witness.trace else {
                unreachable!("narrow layout");
            };
            let trace_ref = TraceRef::new(witness.view(), packed);
            let mut session = BinaryProofState::for_witness(trace_ref).unwrap();
            let validated = session.prepare_source().unwrap();
            let request =
                canonical_request(validated.source().layout(), &session.router_shapes()).unwrap();
            let (_, eager) =
                ValidatedTrace::prepare(Arc::clone(validated.source()), request).unwrap();
            let shared = session.source_mut();
            let lazy_present = [
                shared.take_bytecode_group().unwrap(),
                shared.take_ram_group().unwrap(),
                shared.take_pos_group().unwrap(),
                shared.take_register_group().unwrap(),
            ];
            let lazy_optional = [
                shared.take_selector_group().unwrap(),
                shared.take_store_group().unwrap(),
                shared.take_flag_group().unwrap(),
            ];
            for (lazy, eager) in lazy_present.iter().zip(&eager.present) {
                assert_eq!(lazy.columns(), eager.columns());
                assert_eq!(lazy.bytes(), eager.bytes());
            }
            for (lazy, eager) in lazy_optional.iter().zip(&eager.optional) {
                assert_eq!(lazy.columns(), eager.columns());
                assert_eq!(lazy.bytes(), eager.bytes());
            }
        }
    }

    // keep: (b) sparse high-row/low-cycle traces decode registers directly without a rows*width table
    #[test]
    fn sparse_high_row_register_decode_matches_eager_prepare() {
        let layout = Layout::new_with_configuration(13, 6, 0, Configuration::RV64I).unwrap();
        let instructions: Vec<_> = [0x0070_0093, 0xffe0_8093, 0x0010_3023, 0x0000_006f]
            .into_iter()
            .enumerate()
            .map(|(i, word)| {
                decode_instruction(word, 4 * i as u64, false, &Profile::RV64I).unwrap()
            })
            .collect();
        let bytecode =
            StaticBytecode::new(Bytecode::preprocess(&instructions, &layout).unwrap()).unwrap();
        let mut facts = vec![
            CycleFacts {
                bytecode_index: 3,
                next_pc: 12,
                ..CycleFacts::default()
            };
            LAZY_GROUP_CYCLES
        ];
        facts[0] = CycleFacts {
            bytecode_index: 0,
            rd_post_value: 7,
            next_pc: 4,
            ..CycleFacts::default()
        };
        facts[1] = CycleFacts {
            bytecode_index: 1,
            rs1_value: 7,
            rd_pre_value: 7,
            rd_post_value: 5,
            next_pc: 8,
            ..CycleFacts::default()
        };
        facts[2] = CycleFacts {
            bytecode_index: 2,
            rd_pre_value: 5,
            rd_post_value: 5,
            ram_pre_value: 9,
            ram_post_value: 5,
            next_pc: 12,
            ..CycleFacts::default()
        };
        let witness =
            BinaryJoltWitness::from_facts(layout, bytecode, &facts, vec![(0, 9)]).unwrap();
        let WitnessTrace::Narrow(packed) = &witness.trace else {
            unreachable!("narrow layout");
        };
        let trace_ref = TraceRef::new(witness.view(), packed);
        let mut session = BinaryProofState::for_witness(trace_ref).unwrap();
        let validated = session.prepare_source().unwrap();
        assert!(validated.source().bytecode_rows() > validated.source().cycles());
        let request =
            canonical_request(validated.source().layout(), &session.router_shapes()).unwrap();
        let (_, eager) = ValidatedTrace::prepare(Arc::clone(validated.source()), request).unwrap();
        let lazy_registers = session.source_mut().take_register_group().unwrap();
        assert_eq!(lazy_registers.columns(), eager.present[3].columns());
        assert_eq!(lazy_registers.bytes(), eager.present[3].bytes());
    }
}
