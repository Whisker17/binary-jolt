use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::bitz::prepared::PreparedInteger;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::hosting::Hosting;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::whir::params::{OracleContext, SetRole, TraceContext, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use thiserror::Error;

use super::reduce::placed_reduce_capacity;
use super::router::family_prefix_shares;
use super::{ExpandRefusal, Refusal, Shape};
use crate::backend::bitz::BitzError;
use crate::continuation_plan::bridge::IntegerBridgeCapacity;
use crate::device::schedule::ram::ports::Prefix;
#[cfg(feature = "test-utils")]
use crate::device::schedule::reduce_family::FamilyCapacity;
use crate::device::schedule::router_cycles::HostedCyclesCapacity;
use crate::device::schedule::ScheduleError;
use crate::device::ExpandCapacity;
use crate::CapabilityMiss;

#[derive(Debug, Error)]
pub enum Rv64iPlanError {
    #[error(transparent)]
    Capability(#[from] CapabilityMiss),
    #[error("Trace, program and WHIR commitment geometries disagree")]
    Geometry,
    #[error(transparent)]
    Capacity(#[from] Refusal),
    #[error(transparent)]
    Expand(#[from] ExpandRefusal),
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Bitz(#[from] BitzError),
    #[error("invalid RV64IM bridge geometry: {0}")]
    Bridge(String),
    #[error(transparent)]
    Verifier(#[from] BinaryJoltVerifierError),
}

#[derive(Debug)]
pub(super) struct ProofBinding {
    program: [u8; 32],
    families: FamilyDescriptor,
    #[cfg(feature = "test-utils")]
    bridge: IntegerBridgeCapacity,
}

// A single proof can carry advice without a continuation header.
fn check_advice(admission: &Admission) -> Result<(), CapabilityMiss> {
    if admission.selected_row().supports_single_advice() {
        return Err(CapabilityMiss::Stage { stage: "advice" });
    }
    Ok(())
}

impl Shape {
    /// Plans all device batches for one unadvised RV64I proof. A session with this shape
    /// refuses a batch that would fall back to the CPU. For a committed program,
    /// call [`crate::CudaSession::stage_image`] before proving.
    pub fn rv64i(
        preprocessing: &ProverPreprocessing<WhirBits>,
        families: &FamilyDescriptor,
        commit: &CheckedCommitShape,
        capacity: ExpandCapacity,
        patches: usize,
    ) -> Result<Self, Rv64iPlanError> {
        Self::native(
            Configuration::RV64I,
            preprocessing,
            families,
            commit,
            capacity,
            patches,
        )
    }

    /// Plans every unadvised RV64IM batch from the admitted opcode counts, including
    /// the hosted M bridge and the auxiliary WHIR opening when present.
    pub fn rv64im(
        preprocessing: &ProverPreprocessing<WhirBits>,
        families: &FamilyDescriptor,
        commit: &CheckedCommitShape,
        capacity: ExpandCapacity,
        patches: usize,
    ) -> Result<Self, Rv64iPlanError> {
        Self::native(
            Configuration::RV64I.with(Addon::M),
            preprocessing,
            families,
            commit,
            capacity,
            patches,
        )
    }

    fn native(
        expected: Configuration,
        preprocessing: &ProverPreprocessing<WhirBits>,
        families: &FamilyDescriptor,
        commit: &CheckedCommitShape,
        capacity: ExpandCapacity,
        patches: usize,
    ) -> Result<Self, Rv64iPlanError> {
        let layout = families.layout();
        let bytecode = preprocessing.bytecode();
        let actual = layout.configuration();
        let allowed = [expected, expected.with(Addon::Zicclsm)];
        for configuration in [actual, bytecode.configuration()] {
            if !allowed.contains(&configuration) || configuration != actual {
                return Err(CapabilityMiss::Configuration { configuration }.into());
            }
        }
        check_advice(preprocessing.verifier().admission())?;
        let program = preprocessing.verifier().program();
        let statics = program.metadata().geometry;
        let plan = commit.plan();
        let committed = preprocessing.key().is_some();
        let integer = families
            .integer_placement()
            .map(|placement| {
                PreparedInteger::new(families)
                    .map(|integer| (placement, integer))
                    .map_err(|_| Rv64iPlanError::Geometry)
            })
            .transpose()?;
        let opening = if committed {
            TraceOpening::Committed { statics }
        } else if integer
            .as_ref()
            .is_some_and(|(_, prepared)| prepared.auxiliary().is_some())
        {
            TraceOpening::BeforeAuxiliary
        } else {
            TraceOpening::Public
        };
        let parameters = plan
            .trace_parameter_set()
            .filter(|set| set.role() == SetRole::Trace)
            .ok_or(Rv64iPlanError::Geometry)?;
        let context = TraceContext::for_opening(plan.geometry(), parameters, opening)
            .map_err(|_| Rv64iPlanError::Geometry)?;
        if !families.binary().is_empty()
            || !families.keccak_ports().is_empty()
            || families.has_bigint_records()
            || families.integer_placement().is_some() != expected.m()
            || families.placement().log_rows() != plan.geometry().log_rows
            || plan.context() != &OracleContext::Trace(context)
            || plan.hash_suite() != preprocessing.hash_suite()
            || capacity.zicclsm != actual.zicclsm()
            || bytecode.rows().len() > capacity.bytecode_rows
            || layout.log_K_bytecode() != statics.log_K_bytecode()
            || layout.lowest_address() != program.metadata().lowest_address
        {
            return Err(Rv64iPlanError::Geometry);
        }
        let log_t = u32::try_from(families.log_T()).map_err(|_| Refusal::Overflow)?;
        let sheets = u32::try_from(families.placement().committed_sheets())
            .map_err(|_| Refusal::Overflow)?;
        let mut shape = Self::new(log_t, sheets, Vec::new());
        shape.commit(commit)?;
        let mut bridge = if let Some((placement, integer)) = integer {
            shape.declare_bitz(&integer, true)?;
            if shape.bitz_layouts().is_some() != families.has_integer_records() {
                return Err(CapabilityMiss::IntegerRecords {
                    configuration: expected,
                }
                .into());
            }
            IntegerBridgeCapacity::new(placement, &integer)
                .map_err(|error| Rv64iPlanError::Bridge(error.to_string()))?
        } else {
            IntegerBridgeCapacity::default()
        };
        if families.straddle_records().iter().any(Option::is_some) {
            bridge
                .add_straddles(families)
                .map_err(|error| Rv64iPlanError::Bridge(error.to_string()))?;
        }
        shape.binding = Some(ProofBinding {
            program: *program.binding_digest(),
            families: families.clone(),
            #[cfg(feature = "test-utils")]
            bridge: bridge.clone(),
        });
        shape.outer(patches)?;
        shape.router_slots_for_families(
            layout,
            bytecode,
            families,
            bridge.prefix_members,
            bridge.prefix_pairs,
            family_prefix_shares(families),
        )?;
        let mut hosted_cycles = bridge.hosted_cycles.clone();
        let mut first_straddle = true;
        for (family, exp) in Family::ALL.into_iter().zip(families.straddle_records()) {
            let Some(log_records) = exp else {
                continue;
            };
            let records = 1_usize
                .checked_shl(log_records as u32)
                .ok_or(Refusal::Overflow)?;
            hosted_cycles.push(HostedCyclesCapacity::straddle(
                log_t as usize,
                bytecode.rows().len().max(1),
                records,
                family,
                first_straddle,
                layout.ram_ra().len(),
            )?);
            first_straddle = false;
        }
        shape.router_cycles(layout, bytecode, families, &hosted_cycles)?;
        shape.declare_router_bridge_if_fits(bridge.prefix_members, bridge.projection)?;
        shape.native_memory(families)?;
        if committed {
            shape.memory_image(statics.log_image_words())?;
        }
        let reduce_family = if families.straddle_records().iter().any(Option::is_some) {
            Some(placed_reduce_capacity(families, bridge.reduce_family)?)
        } else {
            bridge.reduce_family
        };
        shape.reduce_cycles(layout, reduce_family)?;
        shape.expand(capacity)?;
        Ok(shape)
    }

    pub(super) fn native_memory(
        &mut self,
        families: &FamilyDescriptor,
    ) -> Result<(), ScheduleError> {
        let (plan, links, ports) = families
            .staged_ports()
            .map_err(|_| ScheduleError::ForeignSchedule)?;
        let prefix = Prefix::capacity_for_families(families, plan.families(), 0)?;
        self.memory_read_for_families(families, &plan, &ports, prefix)?;
        self.memory_value(families.layout())?;
        self.memory_bytecode(families.layout().log_K_bytecode())?;
        if !plan.is_empty() {
            let hosting = Hosting::for_staged_descriptor(families)
                .map_err(|_| ScheduleError::ForeignSchedule)?;
            let _ = self.hosted_bytecode_for_descriptor(families, &hosting, &ports, &links)?;
        } else if let Some(placement) = families.integer_placement() {
            self.records(placement)?;
        }
        Ok(())
    }

    /// Checks the router and reduction tables observed by the CPU audit
    /// against the capacity derived before the proof's transcript draws.
    #[cfg(feature = "test-utils")]
    pub fn admits_bridge(
        &self,
        prefix: (usize, usize),
        cycles: &[HostedCyclesCapacity],
        family: Option<FamilyCapacity>,
    ) -> bool {
        let Some(binding) = &self.binding else {
            return false;
        };
        let plan = &binding.bridge;
        prefix.0 == plan.prefix_members
            && prefix.1 <= plan.prefix_pairs
            && cycles.len() == plan.hosted_cycles.len()
            && cycles
                .iter()
                .zip(&plan.hosted_cycles)
                .all(|(actual, planned)| {
                    actual.columns <= planned.columns
                        && actual.input_fields <= planned.input_fields
                        && actual.wire_fields == planned.wire_fields
                })
            && match (family, plan.reduce_family) {
                (None, None) => true,
                (Some(actual), Some(planned)) => {
                    actual.job_fields <= planned.job_fields
                        && actual.const_fields <= planned.const_fields
                        && actual.work_fields <= planned.work_fields
                }
                _ => false,
            }
    }

    pub(crate) fn requires_device(&self) -> bool {
        self.binding.is_some() || self.is_stream() || self.release.is_some()
    }

    pub(crate) fn check_binding<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<(), CapabilityMiss> {
        if self.release.is_some() {
            return self.check_strict_release_binding(checked);
        }
        if self.is_stream() {
            return self.check_stream(checked);
        }
        let Some(binding) = &self.binding else {
            return Ok(());
        };
        if checked.continuation().is_some() {
            return Err(CapabilityMiss::Continuation);
        }
        let configuration = checked.layout().configuration();
        if configuration != binding.families.layout().configuration() {
            return Err(CapabilityMiss::Configuration { configuration });
        }
        check_advice(checked.preprocessing().admission())?;
        if checked.log_T() != self.log_t() as usize
            || checked.families() != &binding.families
            || checked.layout() != binding.families.layout()
            || checked.preprocessing().program().binding_digest() != &binding.program
        {
            return Err(CapabilityMiss::Stage { stage: "ingress" });
        }
        Ok(())
    }
}
