//! Strict release shape admission (`Shape::strict_release`) for masks
//! `0, 1, 4, 5` and the strict ladder `17 -> 19 -> 51 -> 63`
//! (`Configuration::ALL_ON.with(Addon::Xbigint)`), binding resident WHIR commit
//! and auxiliary schedules (`S0.2b`), `reduce_family`, routers, memory, outer,
//! and replay expansion under fail-closed `requires_device()` enforcement.

use std::mem;

use binary_jolt_arith::straddle::Family as StraddleFamily;
use binary_jolt_arith::{Bytecode, Configuration};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::bitz::front::PlacedGeometry;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::admission::{
    descriptor::{rows, DescriptorDigest},
    DescriptorPolicy,
};
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::bitz::bridge::bigint::BigintCycleValues;
use binary_jolt_verifier::bitz::prepared::PreparedInteger;
use binary_jolt_verifier::chains::Chains;
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry};
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::hosting::Hosting;
use binary_jolt_verifier::proof;
use binary_jolt_verifier::stages::router::cycles::ports::PortLinks;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::whir::params::{OracleContext, SetRole, TraceContext, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use binary_jolt_verifier::HashSuite;

use super::continuation::ContinuationLayouts;
use super::reduce::placed_reduce_capacity;
use super::router::family_prefix_shares;
use super::{fits, Refusal, Rv64iPlanError, Shape, Storage, WhirExtents, BITZ_FRONT, EXPAND};
use crate::backend::bitz::{check_whir_close, AdmittedArithmetic, BitzError};
use crate::capability::strict_release_proof_capability;
use crate::continuation_plan::bridge::IntegerBridgeCapacity;
use crate::device::schedule::ram::ports::Prefix;
use crate::device::schedule::reduce_family::FamilyCapacity;
use crate::device::schedule::router_cycles::bridge::BridgeProjectionCapacity;
use crate::device::schedule::router_cycles::HostedCyclesCapacity;
use crate::device::{keccak, whir, ExpandCapacity};
use crate::CapabilityMiss;

/// Checked router and `reduce_family` capacities for [`Shape::strict_release`].
#[derive(Clone, Debug, Default)]
pub struct StrictReleaseCapacities {
    pub prefix_members: usize,
    pub prefix_pairs: usize,
    pub projection: Option<BridgeProjectionCapacity>,
    pub ram_weight_fields: usize,
    pub hosted_cycles: Vec<HostedCyclesCapacity>,
    pub reduce_family: Option<FamilyCapacity>,
}

impl StrictReleaseCapacities {
    /// Derives verifier-owned router (`Host::Slots` prefix gathers and
    /// `Host::Cycles` `PortLinks -> Gather -> Straddles` members) and
    /// `reduce_family` capacities from `families`, `bytecode_rows`, and `port_links`.
    pub fn from_descriptor(
        families: &FamilyDescriptor,
        bytecode_rows: usize,
        port_links: &PortLinks,
    ) -> Result<Self, Rv64iPlanError> {
        let log_t = families.log_T();
        let layout = families.layout();
        let rows = bytecode_rows.max(1);
        let bridge = IntegerBridgeCapacity::for_families(families)
            .map_err(|error| Rv64iPlanError::Bridge(error.to_string()))?;

        // `Host::Cycles` order: `PortLinks` (flags then classes), `Gather`, `Straddles`.
        let mut hosted_cycles = Vec::new();
        for flag in &port_links.flags {
            let bits = u32::try_from(flag.record_bits.min(log_t)).map_err(|_| Refusal::Overflow)?;
            let records = 1_usize.checked_shl(bits).ok_or(Refusal::Overflow)?;
            hosted_cycles.push(HostedCyclesCapacity::port_flag(log_t, rows, records, flag)?);
        }
        for class in &port_links.classes {
            hosted_cycles.push(HostedCyclesCapacity::resident(class.output_slots().len()));
        }
        if families.has_bigint_records() {
            let bigint_wire_fields =
                BigintCycleValues::field_count(families).map_err(|_| Rv64iPlanError::Geometry)?;
            let slot = match bridge.hosted_cycles.first().copied() {
                Some(host_cap) => HostedCyclesCapacity::joined(host_cap, bigint_wire_fields),
                None => HostedCyclesCapacity::resident(bigint_wire_fields),
            };
            hosted_cycles.push(slot);
        } else {
            hosted_cycles.extend(bridge.hosted_cycles.iter().copied());
        }
        let mut first_straddle = true;
        for (family, exp) in StraddleFamily::ALL
            .into_iter()
            .zip(families.straddle_records())
        {
            let Some(log_records) = exp else {
                continue;
            };
            let bits = u32::try_from(log_records.min(log_t)).map_err(|_| Refusal::Overflow)?;
            let records = 1_usize.checked_shl(bits).ok_or(Refusal::Overflow)?;
            hosted_cycles.push(HostedCyclesCapacity::straddle(
                log_t,
                rows,
                records,
                family,
                first_straddle,
                layout.ram_ra().len(),
            )?);
            first_straddle = false;
        }

        let reduce_family = if (bridge.hosted.reduction != 0 && bridge.reduce_family.is_none())
            || families.first_present().is_some()
            || families.has_bigint_records()
            || !port_links.flags.is_empty()
            || !port_links.classes.is_empty()
            || families.straddle_records().iter().any(Option::is_some)
        {
            Some(placed_reduce_capacity(families, bridge.reduce_family)?)
        } else {
            bridge.reduce_family
        };

        Ok(Self {
            prefix_members: bridge.prefix_members,
            prefix_pairs: bridge.prefix_pairs,
            projection: bridge.projection,
            ram_weight_fields: bridge.ram_weight_fields,
            hosted_cycles,
            reduce_family,
        })
    }

    /// Derives capacities from the staged descriptor, checking port presence.
    pub fn from_families(
        families: &FamilyDescriptor,
        ports_present: bool,
    ) -> Result<Self, Rv64iPlanError> {
        let (_, links, ports) = families.staged_ports()?;
        if ports_present == ports.is_empty() {
            return Err(Rv64iPlanError::Geometry);
        }
        let rows = Self::bytecode_rows(families.layout().log_K_bytecode())?;
        let capacities = Self::from_descriptor(families, rows, &links)?;
        if ports_present && capacities.reduce_family.is_none() {
            return Err(Rv64iPlanError::Geometry);
        }
        Ok(capacities)
    }

    fn bytecode_rows(log_k: usize) -> Result<usize, Refusal> {
        1_usize
            .checked_shl(u32::try_from(log_k).map_err(|_| Refusal::Overflow)?)
            .ok_or(Refusal::Overflow)
    }

    /// Derives strict router and `reduce_family` capacities from `checked`.
    /// Populates `Host::Cycles` (`PortLinks`, `Gather`, `Straddles`) and
    /// `Host::Slots` prefix capacities across M-only and mixed mask-63 panels.
    pub fn from_checked(checked: &CheckedInputs<'_, WhirBits>) -> Result<Self, Rv64iPlanError> {
        let rows = Self::bytecode_rows(checked.layout().log_K_bytecode())?;
        Self::from_descriptor(checked.families(), rows, checked.port_links())
    }
}

/// Verifier-derived completion expectations for one strict release cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StrictReleaseExpectations {
    pub(crate) has_arithmetic: bool,
    pub(crate) has_shared_ticks: bool,
    pub(crate) has_reduce_family: bool,
    pub(crate) has_whir_auxiliary: bool,
}

/// Per-cut verifier-derived expectations bound onto a strict release [`Shape`].
#[derive(Clone, Debug)]
pub(super) struct StrictReleaseCutBinding {
    pub(super) families: FamilyDescriptor,
    pub(super) has_arithmetic: bool,
    pub(super) has_reduce_family: bool,
    pub(super) has_whir_auxiliary: bool,
    pub(super) has_shared_ticks: bool,
}

/// Immutable Stage A strict release plan bound onto a [`Shape`].
#[derive(Debug)]
pub(super) struct StrictReleaseBinding {
    program: [u8; 32],
    descriptor: Option<DescriptorDigest>,
    suite: HashSuite,
    configuration: Configuration,
    require_release_policy: bool,
    cuts: Vec<StrictReleaseCutBinding>,
}

impl Shape {
    /// Only the advice and seam oracles survive a cut. An empty binding
    /// admits the program for setup but cannot dispatch any proof.
    pub(crate) fn release_oracles(
        preprocessing: &ProverPreprocessing<WhirBits>,
        advice: AdviceRegion,
    ) -> Result<Self, Refusal> {
        let verifier = preprocessing.verifier();
        let mut shape = Self::new(0, 1, Vec::new());
        shape.release = Some(StrictReleaseBinding {
            program: *verifier.program().binding_digest(),
            descriptor: verifier.key().map(|key| key.descriptor_digest()),
            suite: verifier.hash_suite(),
            configuration: preprocessing.bytecode().configuration(),
            require_release_policy: true,
            cuts: Vec::new(),
        });
        shape.storage = Storage::Oracles;
        shape.continuation_advice(advice)?;
        Ok(shape)
    }

    pub(crate) fn is_release_oracle(&self) -> bool {
        matches!(self.storage, Storage::Oracles)
    }

    pub(crate) fn external_oracles(&mut self, oracle_bytes: u64) {
        self.storage = Storage::Working { oracle_bytes };
    }

    /// Plan an advised Single under the committed recursion node registration.
    /// `expansion` holds the measured expansion inputs of the node trace.
    pub fn strict_node(
        preprocessing: &ProverPreprocessing<WhirBits>,
        checked: &CheckedInputs<'_, WhirBits>,
        advice: AdviceRegion,
        expansion: ExpandCapacity,
    ) -> Result<Self, Rv64iPlanError> {
        let row = rows::node().map_err(BinaryJoltVerifierError::from)?;
        if checked.role() != Role::Single
            || checked.families().has_bigint_records()
            || *preprocessing.admission().policy() != DescriptorPolicy::release()
            || preprocessing.key().map(|key| key.descriptor_digest()) != Some(row.digest())
            || checked.families().registration_digest() != Some(row.digest())
        {
            return Err(CapabilityMiss::Stage {
                stage: "node.registration",
            }
            .into());
        }
        let log_t = checked.trace_exponent().get();
        let commit = CheckedCommitShape::trace(
            BitsGeometry {
                log_rows: checked.families().placement().log_rows(),
            },
            preprocessing
                .registered_parameters()
                .map_err(|_| Rv64iPlanError::Geometry)?,
            checked.trace_opening(),
        )
        .map_err(|_| Rv64iPlanError::Geometry)?
        .with_hash_suite(preprocessing.hash_suite());
        // The node plans from its measured witness (`ExpandCapacity::of_witness`)
        // and checks `arena.expansion.holds(expansion)` before reusing an arena,
        // so it needs neither the old `cycles / 4` guess nor the descriptor's
        // worst-case `GfMultiply` patch bound.
        // The mask-63 release gate pins the block row. The node row is pinned above.
        let mut shape = Self::strict_release(
            preprocessing,
            checked,
            &commit,
            expansion,
            1 << log_t.saturating_sub(12).max(6),
            StrictReleaseCapacities::from_checked(checked)?,
            false,
        )?;
        shape.continuation_advice(advice)?;
        let chains = checked
            .chains()
            .map_err(BinaryJoltVerifierError::ProofShape)?;
        let bytes = keccak::capacity(chains, checked.families())?;
        shape.finish_node(bytes).map_err(Into::into)
    }

    pub(super) fn finish_node(mut self, gkr: Option<usize>) -> Result<Self, Refusal> {
        self.declare_keccak(gkr)?;
        let _ = fits(&self)?;
        Ok(self)
    }

    fn declare_keccak(&mut self, gkr: Option<usize>) -> Result<(), Refusal> {
        // Both the standalone reduction and the shared BitZ ticks run between
        // commitment and spartan.outer, through the final input fold.
        if let Some(bytes) = gkr {
            let table = self
                .table::<u8>(bytes, BITZ_FRONT..=BITZ_FRONT)
                .map_err(|_| Refusal::Overflow)?;
            self.keccak = Some((table, bytes));
        }
        Ok(())
    }

    /// Plans a complete strict release shape across masks `0, 1, 4, 5` and
    /// `17 -> 19 -> 51 -> 63` (`Configuration::ALL_ON.with(Addon::Xbigint)`).
    ///
    /// Runs Stage A validation against verifier owners (`strict_release_proof_capability`,
    /// `CheckedInputs::hosting`, `proof::check_frontend`, `CheckedInputs::chains`,
    /// and WHIR `TraceContext::for_opening`) before declaring resident WHIR commit,
    /// auxiliary WHIR, outer, routers, memory, `reduce_family`, and replay expansion.
    /// A session opened with this shape sets `requires_device() == true` and refuses
    /// any CPU fallback.
    pub fn strict_release(
        preprocessing: &ProverPreprocessing<WhirBits>,
        checked: &CheckedInputs<'_, WhirBits>,
        commit: &CheckedCommitShape,
        capacity: ExpandCapacity,
        patches: usize,
        capacities: StrictReleaseCapacities,
        require_release_policy: bool,
    ) -> Result<Self, Rv64iPlanError> {
        let chains = checked
            .chains()
            .map_err(BinaryJoltVerifierError::ProofShape)?;
        strict_release_proof_capability(checked, chains, require_release_policy)?;
        let hosting = checked.hosting().map_err(BinaryJoltVerifierError::from)?;
        let _ = proof::check_frontend(checked, &hosting)?;

        let families = checked.families();
        let layout = families.layout();
        let configuration = layout.configuration();
        let bytecode = preprocessing.bytecode();
        if bytecode.configuration() != configuration {
            return Err(CapabilityMiss::Configuration { configuration }.into());
        }
        let program = preprocessing.verifier().program();
        if checked.preprocessing().program().binding_digest() != program.binding_digest() {
            return Err(Rv64iPlanError::Geometry);
        }
        let statics = program.metadata().geometry;
        let plan = commit.plan();
        let committed = preprocessing.key().is_some();
        let admitted =
            AdmittedArithmetic::from_checked(checked).map_err(|_| Rv64iPlanError::Geometry)?;
        let prepared_integer = if families.integer_placement().is_some() && !configuration.xbigint()
        {
            Some(PreparedInteger::new(families).map_err(|_| Rv64iPlanError::Geometry)?)
        } else {
            None
        };
        let aux_source = admitted.auxiliary();
        let opening = if committed {
            TraceOpening::Committed { statics }
        } else if aux_source.is_some() {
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
        if families.placement().log_rows() != plan.geometry().log_rows
            || plan.context() != &OracleContext::Trace(context)
            || plan.hash_suite() != preprocessing.hash_suite()
            || capacity.zicclsm != configuration.zicclsm()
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
        shape.declare_outer_products(
            families,
            admitted.placed_geometry().map(|geometry| geometry.sparse),
            prepared_integer.is_none(),
        )?;
        if let Some(prepared) = prepared_integer.as_ref() {
            shape.declare_bitz(prepared, true)?;
        } else if let Some(geometry) = admitted.placed_geometry() {
            shape.declare_bigint_bitz(
                &geometry,
                admitted.piece_classes(),
                bytecode.rows().len(),
                true,
            )?;
        } else if let Some(source) = aux_source {
            let _ = shape.declare_auxiliary_whir(source)?;
        }
        let descriptor = preprocessing
            .verifier()
            .registration()
            .map_err(BinaryJoltVerifierError::from)?
            .map(|row| row.digest());
        shape.release = Some(StrictReleaseBinding {
            program: *program.binding_digest(),
            descriptor,
            suite: preprocessing.hash_suite(),
            configuration,
            require_release_policy,
            cuts: vec![StrictReleaseCutBinding {
                families: families.clone(),
                has_arithmetic: admitted.plan().is_some(),
                has_reduce_family: capacities.reduce_family.is_some(),
                has_whir_auxiliary: aux_source.is_some(),
                has_shared_ticks: chains.has_shared_ticks(),
            }],
        });
        shape.outer(patches)?;
        shape.router_slots_for_families(
            layout,
            bytecode,
            families,
            capacities.prefix_members,
            capacities.prefix_pairs,
            family_prefix_shares(families),
        )?;
        shape.router_cycles(layout, bytecode, families, &capacities.hosted_cycles)?;
        shape.declare_router_bridge_if_fits(capacities.prefix_members, capacities.projection)?;
        shape.memory_read_for_families(
            families,
            checked.port_plan(),
            checked.port_families(),
            Prefix::capacity_for_families(
                families,
                checked.port_plan().families(),
                capacities.ram_weight_fields,
            )?,
        )?;
        if committed {
            shape.memory_image(statics.log_image_words())?;
        }
        shape.memory_value(layout)?;
        shape.memory_bytecode(layout.log_K_bytecode())?;
        let hosting = checked.hosting().map_err(|_| Rv64iPlanError::Geometry)?;
        let bigint_bytecode = shape.hosted_bytecode_for_descriptor(
            families,
            &hosting,
            checked.port_families(),
            checked.port_links(),
        )?;
        if let Some(bytecode_plans) = bigint_bytecode {
            shape.declare_bigint_ports_for_descriptor(
                families,
                checked.port_links(),
                bytecode_plans,
                capacities.prefix_members,
                capacities.prefix_pairs,
            )?;
        }
        shape.reduce_cycles(layout, capacities.reduce_family)?;
        shape.expand(capacity)?;
        check_whir_close(checked, &admitted, commit, &shape).map_err(|error| match error {
            BitzError::Capacity(refusal) => Rv64iPlanError::Capacity(refusal),
            _ => Rv64iPlanError::Geometry,
        })?;
        Ok(shape)
    }

    /// Declares per-cut layouts (placed BitZ/auxiliary WHIR, mixed routers,
    /// hosted Bytecode projections + cooperative ports, and `reduce_family`) for
    /// every distinct cut in a strict release stream and binds their exact
    /// verifier-derived chain expectations onto this [`Shape`].
    pub(crate) fn declare_strict_release_stream(
        &mut self,
        cuts: &[&FamilyDescriptor],
        bytecode: &Bytecode,
        program: [u8; 32],
        descriptor: Option<DescriptorDigest>,
        suite: HashSuite,
        configuration: Configuration,
    ) -> Result<(), Rv64iPlanError> {
        let working = matches!(self.storage, Storage::Working { .. });
        if cuts.is_empty() || (working && cuts.len() != 1) {
            return Err(Rv64iPlanError::Geometry);
        }
        self.variable_trace_rows = self.trace_log_rows.len() > 1;
        let _ = self
            .declare_memory_trace()
            .map_err(|_| Rv64iPlanError::Geometry)?;

        let mut distinct = Vec::<&FamilyDescriptor>::new();
        let mut auxiliary: Option<WhirExtents> = None;
        for &families in cuts {
            let prepared = PreparedInteger::for_record_census(families)
                .map_err(|_| Rv64iPlanError::Geometry)?;
            if let Some(source) = families
                .record_arithmetic(prepared.as_ref())
                .and_then(|arith| arith.auxiliary())
            {
                let extents =
                    WhirExtents::record(&whir::auxiliary_shape(source)?, &mut self.whir_openings)?;
                auxiliary = Some(auxiliary.map_or(extents, |current| current.max(extents)));
            }
            if !distinct.contains(&families) {
                distinct.push(families);
            }
        }
        if let Some(extents) = auxiliary {
            self.declare_whir_schedule()?;
            let log_rows = u32::try_from(extents.log_rows).map_err(|_| Refusal::Overflow)?;
            let rows = 1_usize.checked_shl(log_rows).ok_or(Refusal::Overflow)?;
            let rows = self
                .table(rows, EXPAND..=u32::MAX)
                .map_err(|_| Rv64iPlanError::Geometry)?;
            self.continuation_auxiliary = Some((extents, rows));
        }

        // Static inputs cached by the stream must stay live across stages and cuts.
        self.release = Some(StrictReleaseBinding {
            program,
            descriptor,
            suite,
            configuration,
            require_release_policy: true,
            cuts: Vec::with_capacity(distinct.len()),
        });
        for (index, families) in distinct.into_iter().enumerate() {
            self.tables.set_variant(Some(index));
            let (layouts, binding) = self.declare_strict_release_cut(families, bytecode)?;
            self.continuation_cuts.push(layouts);
            self.release
                .as_mut()
                .ok_or(Rv64iPlanError::Geometry)?
                .cuts
                .push(binding);
        }
        self.tables.set_variant(None);
        Ok(())
    }

    fn declare_strict_release_cut(
        &mut self,
        families: &FamilyDescriptor,
        bytecode: &Bytecode,
    ) -> Result<(ContinuationLayouts, StrictReleaseCutBinding), Rv64iPlanError> {
        let layout = families.layout();
        let prepared =
            PreparedInteger::for_record_census(families).map_err(|_| Rv64iPlanError::Geometry)?;
        let arith = families.record_arithmetic(prepared.as_ref());
        let chains = Chains::of_families(arith.map(|a| &a.plan().schedule.levels), families)
            .map_err(|_| Rv64iPlanError::Geometry)?;
        if matches!(self.storage, Storage::Working { .. }) {
            self.declare_keccak(keccak::capacity(chains, families)?)?;
        }
        let hosting =
            Hosting::for_staged_descriptor(families).map_err(|_| Rv64iPlanError::Geometry)?;
        let (plan, links, ports) = families
            .staged_ports()
            .map_err(|_| Rv64iPlanError::Geometry)?;
        let capacities =
            StrictReleaseCapacities::from_descriptor(families, bytecode.rows().len(), &links)?;

        let aux_source = arith.and_then(|a| a.auxiliary());
        let placed = layout.configuration().xbigint() || families.has_bigint_records();
        self.declare_outer_products(families, arith.map(|a| &a.sparse), placed)?;
        if let Some(shape_arith) = arith {
            if placed {
                let placed = PlacedGeometry {
                    layout: shape_arith.layout(),
                    plan: shape_arith.plan(),
                    sparse: &shape_arith.sparse,
                    auxiliary: aux_source,
                };
                self.declare_bigint_bitz(
                    &placed,
                    &shape_arith.leaves.combined_classes,
                    bytecode.rows().len(),
                    true,
                )?;
            } else if let Some(prepared_int) = prepared.as_ref() {
                self.declare_bitz(prepared_int, true)?;
            } else if let Some(source) = aux_source {
                let _ = self.declare_auxiliary_whir(source)?;
            }
        }

        self.memory_read_for_families(
            families,
            &plan,
            &ports,
            Prefix::capacity_for_families(families, plan.families(), capacities.ram_weight_fields)?,
        )?;
        self.memory_value(layout)?;
        self.memory_bytecode(layout.log_K_bytecode())?;
        let bigint_bytecode =
            self.hosted_bytecode_for_descriptor(families, &hosting, &ports, &links)?;
        if let Some(bytecode_plans) = bigint_bytecode {
            self.declare_bigint_ports_for_descriptor(
                families,
                &links,
                bytecode_plans,
                capacities.prefix_members,
                capacities.prefix_pairs,
            )?;
        }
        self.router_slots_for_families(
            layout,
            bytecode,
            families,
            capacities.prefix_members,
            capacities.prefix_pairs,
            family_prefix_shares(families),
        )?;
        self.router_cycles(layout, bytecode, families, &capacities.hosted_cycles)?;
        self.declare_router_bridge_if_fits(capacities.prefix_members, capacities.projection)?;
        self.reduce_cycles(layout, capacities.reduce_family)?;

        let layouts = ContinuationLayouts {
            outer_products: self.outer_products.take(),
            families: families.clone(),
            late_expansion: None,
            memory: mem::take(&mut self.memory),
            routers: mem::take(&mut self.routers),
            reduce: mem::take(&mut self.reduce),
            bitz: self.bitz.take(),
        };
        let binding = StrictReleaseCutBinding {
            families: families.clone(),
            has_arithmetic: arith.is_some(),
            has_reduce_family: capacities.reduce_family.is_some(),
            has_whir_auxiliary: aux_source.is_some(),
            has_shared_ticks: chains.has_shared_ticks(),
        };
        Ok((layouts, binding))
    }

    /// Whether this shape carries a validated Stage A strict release binding.
    pub fn is_strict_release(&self) -> bool {
        self.release.is_some()
    }

    /// Configuration bound into a strict release shape, if any.
    pub(crate) fn strict_release_configuration(&self) -> Option<Configuration> {
        self.release.as_ref().map(|binding| binding.configuration)
    }

    pub(crate) fn strict_release_expectations_for(
        &self,
        families: Option<&FamilyDescriptor>,
    ) -> Option<StrictReleaseExpectations> {
        let binding = self.release.as_ref()?;
        let cut = match families {
            Some(target) => binding.cuts.iter().find(|cut| &cut.families == target)?,
            None => binding.cuts.first()?,
        };
        Some(StrictReleaseExpectations {
            has_arithmetic: cut.has_arithmetic,
            has_shared_ticks: cut.has_shared_ticks,
            has_reduce_family: cut.has_reduce_family,
            has_whir_auxiliary: cut.has_whir_auxiliary,
        })
    }

    pub(crate) fn check_strict_release_binding<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<(), CapabilityMiss> {
        let Some(binding) = &self.release else {
            return Err(CapabilityMiss::Stage {
                stage: "release.binding",
            });
        };
        let chains = checked
            .chains()
            .map_err(|_| CapabilityMiss::Configuration {
                configuration: checked.layout().configuration(),
            })?;
        strict_release_proof_capability(checked, chains, binding.require_release_policy)?;
        let preprocessing = checked.preprocessing();
        let actual_descriptor = preprocessing
            .registration()
            .map_err(|_| CapabilityMiss::Configuration {
                configuration: binding.configuration,
            })?
            .map(|row| row.digest());
        if *preprocessing.program().binding_digest() != binding.program
            || actual_descriptor != binding.descriptor
            || preprocessing.hash_suite() != binding.suite
            || checked.layout().configuration() != binding.configuration
        {
            return Err(CapabilityMiss::Continuation);
        }
        let cut = binding
            .cuts
            .iter()
            .find(|cut| &cut.families == checked.families())
            .ok_or(CapabilityMiss::Continuation)?;
        if chains.has_shared_ticks() != cut.has_shared_ticks {
            return Err(CapabilityMiss::Continuation);
        }
        Ok(())
    }
}
