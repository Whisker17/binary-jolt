mod placement;
mod ports;
mod shapes;

pub(super) use ports::class_exponents;

pub(crate) use placement::BigintNativePlacement;
pub(crate) use shapes::ShapePlans;

use super::*;
use crate::admission::descriptor::INTEGER_SLOT;
use crate::admission::descriptor::{
    contains, DomainError, RecordDomain, RecordKey, RegistrationDescriptor,
};
use crate::bitz::bigint::{pointer::BigintPointer, BigintClassPlacement};
#[cfg(feature = "test-utils")]
use crate::bitz::leaves::{BigintLeafTerms, LeafSchedule};
use crate::bitz::piop::{BigintCounts, IntegerLayout};
use crate::bitz::plan::{self, present_classes, BitzPlan};
use crate::bitz::plan::{IntegerClass, BIGINT_CLASSES};
use crate::bitz::prepared::PreparedInteger;
use crate::bitz::{auxiliary::AuxSource, bigint::BigintHeader, front::FrontError};
#[cfg(any(test, feature = "test-utils"))]
use crate::proof::header_probe;
use crate::public::bytecode::BytecodeView;
use crate::stages::link::binary::descriptor::RetainedFamily;
#[cfg(feature = "test-utils")]
use crate::stages::{memory::read::RamPortFields, reduce::ports::PortContribution};
use binary_jolt_arith::family::{
    capacity::{check_capacity, spans},
    pointer::Pointer,
};
use binary_jolt_arith::integer::placement::{prefix_segments, PrefixEntry, PrefixSegment};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::Codec;
use {
    crate::proof::LinkPresence,
    ports::{ClassTiles, PortClass},
};

#[derive(Clone, Copy)]
pub(crate) enum BigintSchedule<'a> {
    Plan,
    Pinned(&'a PinnedIntegerRecipe, &'a IntegerHeader<'a>),
}

impl<'a> From<Option<(&'a PinnedIntegerRecipe, &'a IntegerHeader<'a>)>> for BigintSchedule<'a> {
    fn from(recipe: Option<(&'a PinnedIntegerRecipe, &'a IntegerHeader<'a>)>) -> Self {
        match recipe {
            Some((recipe, header)) => Self::Pinned(recipe, header),
            None => Self::Plan,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum JointGeometry<'a> {
    Online,
    Key(&'a RamPortPlan, &'a [usize]),
    Cut(&'a CutPorts),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CutRefresh {
    Unchanged,
    Updated,
    Fallback,
}

pub(crate) struct CutPorts {
    pointer: Pointer,
    classes: Vec<PortClass>,
    native: FamilyDescriptor,
    exponents: Vec<u8>,
    order: Vec<RetainedFamily>,
    entries: Vec<PrefixEntry>,
}

impl CutPorts {
    pub(crate) fn new(native: &FamilyDescriptor) -> Option<Self> {
        if !native.layout.configuration().xbigint() {
            return None;
        }
        // Record exponents set comparison widths only. A unit population
        // exposes each class's writer and lanes without admitting a header.
        let unit = BigintHeader {
            counts: [1; BIGINT_CLASSES],
            integer_counts: Default::default(),
        };
        let (plan, records, _) = native.key_port_plan(Some(&unit.counts)).ok()?;
        let order = native.native_prefix_order().ok()?;
        Some(Self {
            pointer: BigintPointer::geometry(u32::from(native.log_T.get())).ok()?,
            classes: ports::port_classes(&plan, &records, &unit).ok()?,
            exponents: native.exponents(),
            native: native.clone(),
            entries: native.prefix_entries(&order).ok()?,
            order,
        })
    }

    pub(crate) fn pointer(&self) -> &Pointer {
        &self.pointer
    }

    pub(crate) fn exponents(&self) -> &[u8] {
        &self.exponents
    }

    pub(crate) fn refresh(&mut self, native: &FamilyDescriptor) -> CutRefresh {
        if &self.native == native {
            return CutRefresh::Unchanged;
        }
        if native.log_T != self.native.log_T
            || native.layout.configuration() != self.native.layout.configuration()
            || native.key_port_plan(None).is_err()
        {
            return CutRefresh::Fallback;
        }
        let Ok(order) = native.native_prefix_order() else {
            return CutRefresh::Fallback;
        };
        let Ok(entries) = native.prefix_entries(&order) else {
            return CutRefresh::Fallback;
        };
        self.exponents = native.exponents();
        self.native = native.clone();
        self.order = order;
        self.entries = entries;
        CutRefresh::Updated
    }
}

impl FamilyDescriptor {
    /// Places the mixed arithmetic counts of an Xbigint header. A selected cut
    /// supplies its final role. Cut search uses provisional middle-chunk geometry.
    pub fn with_bigint_counts<S: BitsCommitmentScheme>(
        self,
        preprocessing: &VerifierPreprocessing<S>,
        header: &BigintHeader,
        final_role: Option<Role>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let row = preprocessing
            .integer_registration()?
            .ok_or(DomainError::NotAdmitted)?;
        let Some(role) = final_role else {
            let mut families = if row.uses_joint_continuation_budget() {
                row.joint_placement(preprocessing, &self, Role::Middle, header)?
            } else {
                self.with_bigint_placement(preprocessing, row, header, JointGeometry::Online)?
            };
            families.refresh_records()?;
            return Ok(families);
        };
        let (mut families, plan) = if row.requires_advice_envelope() {
            let admitted = row.check_joint_budget(preprocessing, &self, role, header)?;
            (admitted.families, admitted.arithmetic)
        } else {
            let mut families =
                self.with_bigint_placement(preprocessing, row, header, JointGeometry::Online)?;
            families.refresh_records()?;
            let plan = families.plan_bigint(header)?;
            (families, plan)
        };
        families.bigint_arithmetic = families.bigint_shape(header, plan)?.map(Arc::new);
        Ok(families)
    }

    fn plan_bigint(
        &self,
        header: &BigintHeader,
    ) -> Result<Option<BitzPlan>, BinaryJoltVerifierError> {
        let log_T = self.log_T.get();
        Ok(
            plan::plan_bigint_records(&header.integer_counts, &header.counts, log_T)
                .map_err(FrontError::from)?,
        )
    }

    fn bigint_shape(
        &self,
        header: &BigintHeader,
        plan: Option<BitzPlan>,
    ) -> Result<Option<ArithmeticShape>, ProofDecodeError> {
        plan.map(|plan| {
            let plan = match self.integer_placement().filter(|p| p.pointer().is_some()) {
                Some(placement) => plan
                    .with_admitted_pointer(placement, self.bigint_placement())
                    .map_err(|_| ProofDecodeError::ProofShape)?,
                None => plan,
            };
            let capacities = self.bigint_capacities()?;
            let mut layout = IntegerLayout::from_bigint_plan(
                &capacities.integer_counts,
                &capacities.counts,
                &plan.layout,
            )
            .map_err(|_| ProofDecodeError::ProofShape)?;
            if &capacities != header {
                layout
                    .bind_bigint_counts(&header.integer_counts, &header.counts)
                    .map_err(|_| ProofDecodeError::RecordCountBucket)?;
            }
            ArithmeticShape::from_layout(layout, plan)
        })
        .transpose()
    }

    pub(crate) fn with_bigint_placement<S: BitsCommitmentScheme>(
        mut self,
        preprocessing: &VerifierPreprocessing<S>,
        row: &RegistrationDescriptor,
        header: &BigintHeader,
        geometry: JointGeometry<'_>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let bigint_records = self.check_bigint_header(row, header)?;
        #[cfg(any(test, feature = "test-utils"))]
        header_probe::record_count_geometry();
        let owned_ports;
        let cut_ports;
        let (ports, prepared) = match geometry {
            JointGeometry::Online => {
                owned_ports = if bigint_records == 0 {
                    Vec::new()
                } else {
                    let (plan, records, _) = self.key_port_plan(Some(&header.counts))?;
                    ports::port_classes(&plan, &records, header)?
                };
                (owned_ports.as_slice(), None)
            }
            JointGeometry::Key(plan, records) => {
                owned_ports = ports::port_classes(plan, records, header)?;
                (owned_ports.as_slice(), None)
            }
            JointGeometry::Cut(fixed) => {
                cut_ports = ports::live_classes(&fixed.classes, header)?;
                (cut_ports.as_slice(), Some(fixed))
            }
        };
        self.place_bigint_ports(
            &preprocessing.bigint_native_placement,
            header,
            bigint_records,
            ports,
            prepared,
        )?;
        Ok(self)
    }

    /// A reserved class still contributes commitments and bridge fields at zero live calls.
    pub(crate) fn has_bigint_classes(&self) -> bool {
        self.bigint_placement()
            .is_some_and(|placement| !placement.classes().is_empty())
    }

    pub(super) fn bigint_capacities(&self) -> Result<BigintHeader, ProofDecodeError> {
        let mut counts = BigintCounts::default();
        for class in self
            .bigint_placement()
            .ok_or(ProofDecodeError::ProofShape)?
            .classes()
        {
            let capacity = class.capacity();
            let tiles = class.ports().ok_or(ProofDecodeError::ProofShape)?;
            if ports::capacity_log(capacity) != Some(tiles.capacity_log()) {
                return Err(ProofDecodeError::ProofShape);
            }
            *counts
                .get_mut(class.ordinal())
                .ok_or(ProofDecodeError::ProofShape)? = capacity;
        }
        Ok(BigintHeader {
            counts,
            integer_counts: self
                .integer_placement()
                .map(|placement| *placement.capacities())
                .unwrap_or_default(),
        })
    }

    pub(crate) fn bind_bigint_counts(
        &mut self,
        header: &BigintHeader,
    ) -> Result<(), ProofDecodeError> {
        if self.bigint.is_none()
            && self.integer.is_some()
            && !self.layout.configuration().xbigint()
            && header.counts == BigintCounts::default()
        {
            return self.bind_m_counts(&header.integer_counts);
        }
        let capacities = self.bigint_capacities()?;
        if let Some(arithmetic) = &self.bigint_arithmetic {
            arithmetic.check_capacities(&capacities)?;
        }
        for (&capacity, &live) in capacities.counts.iter().zip(&header.counts) {
            if capacity != 0 || live != 0 {
                check_capacity(
                    u32::try_from(capacity).map_err(|_| ProofDecodeError::ProofShape)?,
                    u32::try_from(live).map_err(|_| ProofDecodeError::RecordCountBucket)?,
                )
                .map_err(|_| ProofDecodeError::RecordCountBucket)?;
            }
        }
        self.bind_m_counts(&header.integer_counts)?;
        let bigint = self.bigint.as_mut().ok_or(ProofDecodeError::ProofShape)?;
        bigint.counts = header.counts;
        for class in &mut bigint.classes {
            class.live = *header
                .counts
                .get(class.ordinal)
                .ok_or(ProofDecodeError::ProofShape)?;
        }
        Ok(())
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn native_prefix_exponents(&self) -> Result<Vec<u32>, BinaryJoltVerifierError> {
        let prefix = self.prefix_entries(&self.native_prefix_order()?)?;
        Ok(exponents_on(&prefix, &self.layout)?)
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn project_bigint_class(
        &self,
        pointer: &Pointer,
        ordinal: usize,
        live: u64,
        port_fields: Option<RamPortFields>,
    ) -> Result<(Vec<u32>, Option<PortContribution>), BinaryJoltVerifierError> {
        let mut prefix = Vec::new();
        let _ = ClassShape::append(ordinal, live, pointer, 0, &mut prefix)?;
        let port = Self::project_bigint_port(
            &self.layout,
            pointer,
            ordinal,
            live,
            port_fields,
            &mut prefix,
        )?;
        Ok((exponents_on(&prefix, &self.layout)?, port))
    }

    fn check_bigint_header(
        &self,
        row: &RegistrationDescriptor,
        header: &BigintHeader,
    ) -> Result<u64, BinaryJoltVerifierError> {
        if !self.layout.configuration().xbigint()
            || self.integer_placement().is_some()
            || self.registration_digest().is_some()
        {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let log_T = self.log_T();
        let counts = &header.integer_counts;
        let configuration = self.layout.configuration();
        if !configuration.m() && counts.iter().any(|&count| count != 0) {
            return Err(DomainError::Declarations.into());
        }
        let domains = &row.fields().record_domains;
        let mut m_domains: [Option<&RecordDomain>; MOpcode::ALL.len()] = [None; MOpcode::ALL.len()];
        let mut bigint_domains: [Option<&RecordDomain>; BIGINT_CLASSES] = [None; BIGINT_CLASSES];
        for domain in domains {
            if domain.key.component_slot != INTEGER_SLOT {
                continue;
            }
            let id = usize::from(domain.key.class_id);
            if let Some(slot) = m_domains.get_mut(id) {
                if slot.is_none() {
                    *slot = Some(domain);
                }
            } else if let Some(slot) = id
                .checked_sub(MOpcode::ALL.len())
                .and_then(|ordinal| bigint_domains.get_mut(ordinal))
            {
                if slot.is_none() {
                    *slot = Some(domain);
                }
            }
        }
        let bigint_records = validate_bigint_counts(&bigint_domains, &header.counts)?;
        let records = MOpcode::ALL.iter().zip(counts).try_fold(
            bigint_records,
            |total, (&opcode, &live)| {
                if configuration.m() {
                    let class_id = IntegerClass::of_opcode(opcode) as usize;
                    let domain = m_domains
                        .get(class_id)
                        .copied()
                        .flatten()
                        .ok_or(DomainError::RecordDomains)?;
                    validate_live(domain, live)?;
                }
                total.checked_add(live).ok_or(DomainError::Declarations)
            },
        )?;
        if records > 1u64 << log_T {
            return Err(DomainError::Declarations.into());
        }
        Ok(bigint_records)
    }

    /// Places the live classes in ordinal order; `tiles` appends a class's
    /// segments after its call pointer.
    fn place_classes(
        &mut self,
        native: &BigintNativePlacement,
        header: &BigintHeader,
        bigint_records: u64,
        prepared: Option<&CutPorts>,
        mut tiles: impl FnMut(&mut ClassShape, usize, &mut Vec<PrefixEntry>) -> Result<(), DomainError>,
    ) -> Result<(), BinaryJoltVerifierError> {
        let log_T = u32::try_from(self.log_T()).map_err(|_| DomainError::Geometry)?;
        let counts = &header.integer_counts;
        let pointer;
        let pointer_geometry = if bigint_records == 0 {
            None
        } else if let Some(fixed) = prepared {
            Some(&fixed.pointer)
        } else {
            pointer = BigintPointer::geometry(log_T).map_err(|_| DomainError::Geometry)?;
            Some(&pointer)
        };
        let mut prefix_buf = if let Some(fixed) = prepared {
            let mut entries = Vec::with_capacity(fixed.entries.len() + 128);
            entries.extend_from_slice(&fixed.entries);
            entries
        } else {
            Vec::new()
        };
        let class_base = prefix_buf.len();
        let mut classes = Vec::new();
        if let Some(pointer) = pointer_geometry {
            for (ordinal, live) in present_classes(0.., &header.counts) {
                let mut class =
                    ClassShape::append(ordinal, live, pointer, class_base, &mut prefix_buf)?;
                tiles(&mut class, class_base, &mut prefix_buf)?;
                classes.push(class);
            }
        }
        let owned;
        let order = if let Some(fixed) = prepared {
            &fixed.order
        } else {
            owned = self.native_prefix_order()?;
            &owned
        };
        let prefix = if prepared.is_some() {
            prefix_buf
        } else {
            let mut entries = self.prefix_entries(order)?;
            entries.extend(prefix_buf);
            entries
        };
        let (layout, placement, integer) = if self.layout.configuration().m() {
            let (layout, integer) = native
                .place(&self.layout, log_T, counts, &prefix)
                .map_err(|_| DomainError::Geometry)?;
            (layout, integer.geometry().clone(), Some(integer))
        } else {
            let exponents = exponents_on(&prefix, &self.layout)?;
            let placement = Placement::new(&self.layout, self.log_T(), &exponents)
                .map_err(|_| DomainError::Geometry)?;
            (self.layout.clone(), placement, None)
        };
        let class_rects = self.place_native_prefix(order, &layout, placement.rects())?;
        let ram_base = (!classes.is_empty())
            .then(|| ports::ram_base_pointer(&layout))
            .transpose()?;
        let classes = classes
            .into_iter()
            .map(|class| class.placed(class_rects, pointer_geometry, ram_base.as_ref()))
            .collect::<Result<_, _>>()?;
        self.layout = layout;
        self.placement = placement;
        self.integer = integer;
        self.bigint = Some(BigintPlacement {
            counts: header.counts,
            classes,
        });
        Ok(())
    }
}

impl<'a, S: BitsCommitmentScheme> UnportedInputs<'a, S> {
    /// [`CheckedInputs::with_key_bigint_schedule`], which replans the ports for
    /// `header` and then builds the port families once.
    pub(crate) fn with_key_bigint_schedule<'schedule>(
        self,
        header: BigintHeader,
        schedule: impl Into<BigintSchedule<'schedule>>,
        row: &RegistrationDescriptor,
    ) -> Result<CheckedInputs<'a, S>, BinaryJoltVerifierError> {
        self.0.with_key_bigint_schedule(header, schedule, row)
    }
}

#[cfg(all(test, feature = "test-utils"))]
impl<'a, S: BitsCommitmentScheme> CheckedInputs<'a, S> {
    pub(crate) fn of_typed_bigint_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        integer: &IntegerHeader<'_>,
        row: &RegistrationDescriptor,
        header: BigintHeader,
        advised: bool,
    ) -> Result<Self, BinaryJoltVerifierError> {
        preprocessing.check_bigint_single(row, statement, integer.log_T, &header, advised)?;
        Self::admit_native_shape(preprocessing, statement, integer, row)?;
        Self::preflight_registered_class_header(
            row,
            preprocessing,
            statement,
            (integer.log_T, integer.log_K_ram),
            integer.native.exponents,
            RegisteredRecords::Bigint(&header),
            integer.final_pc,
        )?;
        Self::of_capacity_shape(preprocessing, statement, integer, row, header)
    }
}

impl<S: BitsCommitmentScheme> CheckedInputs<'_, S> {
    /// Admits the mixed arithmetic counts before building commitment geometry.
    pub fn with_bigint_counts(self, header: BigintHeader) -> Result<Self, BinaryJoltVerifierError> {
        let row = self
            .preprocessing
            .integer_registration()?
            .ok_or(DomainError::NotAdmitted)?;
        if self.xbigint_families().next().is_some() {
            return self.with_bigint_counts_with_registration(header, row);
        }
        self.with_key_bigint_schedule(header, BigintSchedule::Plan, row)
    }

    /// [`Self::with_bigint_counts`] as the verifier admits a production
    /// header: the key's port plan for the live classes, then the occupied
    /// port families, through [`Self::with_key_bigint_schedule`].
    pub fn with_key_bigint_counts(
        self,
        header: BigintHeader,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let row = self
            .preprocessing
            .integer_registration()?
            .ok_or(DomainError::NotAdmitted)?;
        self.with_key_bigint_schedule(header, BigintSchedule::Plan, row)
    }

    pub(crate) fn with_bigint_counts_with_registration(
        self,
        header: BigintHeader,
        row: &RegistrationDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        self.with_bigint_schedule(header, BigintSchedule::Plan, row)
    }

    /// [`Self::with_bigint_schedule`] for a production proof: the key's port
    /// plan for `header`'s live classes before placement, and the geometry of
    /// every occupied port family after it.
    pub(crate) fn with_key_bigint_schedule<'schedule>(
        self,
        header: BigintHeader,
        schedule: impl Into<BigintSchedule<'schedule>>,
        row: &RegistrationDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let schedule = schedule.into();
        if matches!(schedule, BigintSchedule::Plan) {
            self.check_producer_capacities(row, &header)?;
        }
        let checked = self.with_key_port_plan(Some(&header))?;
        checked
            .prepare_bigint_shape(header, schedule, row, true)?
            .with_key_port_families()
    }

    /// Admits the counts with an arithmetic schedule planned online, or with the
    /// schedule of an image row. The schedule was generated for the row's counts.
    pub(crate) fn with_bigint_schedule<'schedule>(
        self,
        header: BigintHeader,
        schedule: impl Into<BigintSchedule<'schedule>>,
        row: &RegistrationDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let schedule = schedule.into();
        if matches!(schedule, BigintSchedule::Plan) {
            self.check_producer_capacities(row, &header)?;
        }
        self.prepare_bigint_shape(header, schedule, row, false)
    }

    fn prepare_bigint_shape(
        mut self,
        header: BigintHeader,
        schedule: BigintSchedule<'_>,
        row: &RegistrationDescriptor,
        key_ports: bool,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let _ = self.structural_hosting.take();
        let preprocessing = self.preprocessing;
        let joint = row.requires_advice_envelope();
        let ported = self.xbigint_families().next().is_some();
        if !joint {
            if ported && matches!(schedule, BigintSchedule::Pinned(..)) {
                return Err(DomainError::Geometry.into());
            }
            let bigint_records = self.families.check_bigint_header(row, &header)?;
            let ports = ports::port_classes(&self.ports, &self.port_records, &header)?;
            self.families.place_bigint_ports(
                &preprocessing.bigint_native_placement,
                &header,
                bigint_records,
                &ports,
                None,
            )?;
            self.bind_registration(row)?;
        }
        let admitted = (joint && !matches!(&schedule, BigintSchedule::Pinned(..)))
            .then(|| {
                let geometry = if key_ports {
                    JointGeometry::Key(&self.ports, &self.port_records)
                } else {
                    JointGeometry::Online
                };
                row.joint_shape(
                    preprocessing,
                    &self.families,
                    self.role(),
                    &header,
                    geometry,
                    None,
                )
            })
            .transpose()?;
        let selected = admitted.map(|admitted| {
            self.families = admitted.families;
            admitted.arithmetic
        });
        let arithmetic = match schedule {
            BigintSchedule::Plan => {
                let plan = selected.map_or_else(|| self.families.plan_bigint(&header), Ok)?;
                self.families.bigint_shape(&header, plan)?
            }
            BigintSchedule::Pinned(recipe, integer) => {
                let arithmetic = recipe.bind_bigint(self.statement, &header, integer, row)?;
                if joint {
                    self.families =
                        row.joint_placement(preprocessing, &self.families, self.role(), &header)?;
                }
                arithmetic
                    .map(|schedule| {
                        if let Some(placement) = self
                            .families
                            .integer_placement()
                            .filter(|p| p.pointer().is_some())
                        {
                            ArithmeticShape::check_pointer_chunks(placement, &schedule.plan)?;
                        }
                        let shape = ArithmeticShape::from_schedule(*schedule)?;
                        shape.check_capacities(&self.families.bigint_capacities()?)?;
                        Ok::<_, ProofDecodeError>(shape)
                    })
                    .transpose()?
            }
        };
        if joint && (!key_ports || matches!(schedule, BigintSchedule::Pinned(..))) {
            let capacities = self.families.bigint_capacities()?;
            let _ = ports::port_classes(&self.ports, &self.port_records, &capacities)?;
        }
        self.layout = self.families.layout.clone();
        self.set_admitted_registration(Some(row.clone()));
        self.families.refresh_records()?;
        self.families.bigint_arithmetic = arithmetic.map(Arc::new);
        if self.layout.configuration().m() {
            self.integer = Some(Box::new(PreparedInteger::for_bigint_records(
                &self.families,
            )?));
        }
        Ok(self)
    }

    /// Reports original-leaf terms for one live bigint class.
    #[cfg(feature = "test-utils")]
    pub fn bigint_leaf_terms(&self) -> Result<Option<BigintLeafTerms>, BinaryJoltVerifierError> {
        self.bigint_arithmetic()
            .filter(|shape| shape.layout.is_bigint())
            .map(|shape| {
                LeafSchedule::bigint_terms(&shape.layout, &shape.plan.schedule.levels)
                    .map_err(FrontError::from)
                    .map_err(Into::into)
            })
            .transpose()
    }

    pub fn bigint_plan(&self) -> Option<&BitzPlan> {
        self.bigint_arithmetic().map(|shape| shape.plan.as_ref())
    }

    pub fn bigint_layout(&self) -> Option<&IntegerLayout> {
        self.bigint_arithmetic().map(|shape| &shape.layout)
    }

    #[cfg(feature = "test-utils")]
    pub fn bigint_sparse_prologue_loss(&self) -> Option<usize> {
        self.bigint_arithmetic()
            .map(|shape| shape.sparse.prologue_loss())
    }

    pub fn bigint_auxiliary(&self) -> Option<&AuxSource> {
        self.bigint_arithmetic()
            .and_then(|shape| shape.auxiliary.as_ref())
    }

    /// The canonical bytecode table, or the public port fixture's separate table.
    /// For committed programs, the key supplies the geometry and the static
    /// opening authenticates the columns sent by `memory.bytecode`.
    pub fn bytecode_view(&self) -> Result<BytecodeView<'_>, ProofDecodeError> {
        let program = self.preprocessing.program();
        if let Some(view) = (self.ports.fixture_bytecode_view())
            .filter(|_| LinkPresence::of_families(&self.families).has_ports())
        {
            return program
                .public()
                .map(|_| view)
                .ok_or(ProofDecodeError::ProofShape);
        }
        let metadata = program.metadata();
        let codec = Codec::for_configuration(
            metadata.profile.configuration(),
            metadata.lowest_address,
            metadata.pc_base,
        );
        let rows = program.public().map(|public| public.rows().as_slice());
        Ok(BytecodeView::new(
            rows,
            codec,
            metadata.geometry.log_K_bytecode(),
            metadata.extent,
        ))
    }
}

/// The prefix's segment exponents on `layout`'s RAM widths.
fn exponents_on(prefix: &[PrefixEntry], layout: &Layout) -> Result<Vec<u32>, DomainError> {
    let ram: Vec<_> = layout.ram_ra().iter().map(|chunk| chunk.bits()).collect();
    let segments = prefix_segments(prefix, &ram).ok_or(DomainError::Geometry)?;
    Ok(segments.iter().map(|segment| segment.exponent).collect())
}

#[inline]
fn validate_bigint_counts(
    domains: &[Option<&RecordDomain>; BIGINT_CLASSES],
    counts: &BigintCounts,
) -> Result<u64, DomainError> {
    counts
        .iter()
        .enumerate()
        .try_fold(0u64, |total, (ordinal, &live)| {
            let class =
                IntegerClass::bigint_arithmetic(ordinal).ok_or(DomainError::RecordDomains)?;
            let key = RecordKey::bigint(class);
            let domain = domains
                .get(ordinal)
                .copied()
                .flatten()
                .filter(|domain| domain.key == key)
                .ok_or(DomainError::RecordDomains)?;
            validate_live(domain, live)?;
            total.checked_add(live).ok_or(DomainError::Declarations)
        })
}

fn validate_live(domain: &RecordDomain, live: u64) -> Result<(), DomainError> {
    let capacity = live
        .checked_next_power_of_two()
        .ok_or(DomainError::Declarations)?;
    if live > domain.max_real_records
        || (live == 0 && !domain.allow_absent)
        || (live != 0 && !contains(domain.present_log_rows, capacity.ilog2() as usize))
    {
        return Err(DomainError::Declarations);
    }
    Ok(())
}

struct ClassShape {
    ordinal: usize,
    capacity: u64,
    first_rect: usize,
    first_pointer: usize,
    end: usize,
    bits: Vec<u32>,
    ports: Option<ClassTiles>,
}

impl ClassShape {
    fn append(
        ordinal: usize,
        capacity: u64,
        pointer: &Pointer,
        base: usize,
        prefix: &mut Vec<PrefixEntry>,
    ) -> Result<Self, DomainError> {
        let class = IntegerClass::bigint_arithmetic(ordinal).ok_or(DomainError::Geometry)?;
        let hint_start = class.logical_bits() - class.hint_bits();
        let first_rect = prefix.len() - base;
        let span_count = capacity.count_ones() as usize;
        let mut bits = Vec::with_capacity(class.advice_blocks().count() * span_count);
        for chunk in class.advice_blocks() {
            for log in spans(capacity) {
                prefix.push(PrefixEntry::Segment(PrefixSegment {
                    exponent: chunk.width().ilog2() + log,
                    packed_read: true,
                }));
                bits.push(hint_start + chunk.first());
            }
        }
        let first_pointer = prefix.len() - base;
        for (_, width) in BigintPointer::blocks_for(pointer) {
            prefix.extend(spans(capacity).map(|log| {
                PrefixEntry::Segment(PrefixSegment {
                    exponent: width + log,
                    packed_read: false,
                })
            }));
        }
        Ok(Self {
            ordinal,
            capacity,
            first_rect,
            first_pointer,
            end: prefix.len() - base,
            bits,
            ports: None,
        })
    }

    fn placed(
        self,
        rects: &[Rect],
        pointer: Option<&Pointer>,
        ram_base: Option<&Pointer>,
    ) -> Result<BigintClassPlacement, DomainError> {
        let advice = rects
            .get(self.first_rect..self.first_pointer)
            .ok_or(DomainError::Geometry)?;
        let pointer_rects = rects
            .get(self.first_pointer..self.end)
            .ok_or(DomainError::Geometry)?;
        let pointer = BigintPointer::placed_spans(
            pointer.cloned().ok_or(DomainError::Geometry)?,
            self.capacity,
            pointer_rects,
        )
        .ok_or(DomainError::Geometry)?;
        let ram_base = ram_base.ok_or(DomainError::Geometry)?;
        Ok(BigintClassPlacement {
            ordinal: self.ordinal,
            live: self.capacity,
            rects: self.bits.into_iter().zip(advice.iter().copied()).collect(),
            pointer: Some(pointer),
            ports: Some(
                self.ports
                    .ok_or(DomainError::Geometry)?
                    .placed(rects, ram_base)?,
            ),
        })
    }
}

#[cfg(test)]
impl FamilyDescriptor {
    pub(crate) fn with_joint_m_fixture(
        mut self,
        capacities: &BigintHeader,
        live: &BigintHeader,
    ) -> Result<Self, BinaryJoltVerifierError> {
        self.place_bigint_ports(&BigintNativePlacement::default(), capacities, 0, &[], None)?;
        self.bind_bigint_counts(live)?;
        self.bigint_arithmetic = self
            .bigint_shape(live, self.plan_bigint(capacities)?)?
            .map(Arc::new);
        Ok(self)
    }
}
