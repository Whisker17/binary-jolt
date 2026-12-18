//! Canonical integer geometry retained by admitted statement inputs.

use super::{
    auxiliary::AuxSource,
    bigint::BigintHeader,
    bridge::{
        claims::{SourceComposition, SourceId},
        classes::MEMBERSHIP_SOURCES,
        committed::CoverageShape,
        reads::ReadPlan,
    },
    exponent::proof::WireShape as ExponentWire,
    leaves::LeafSchedule,
    piop::{catalog_counts, IntegerLayout, LayoutError, RecordCounts},
    plan::{BitzPlan, BitzVersion, IntegerClass, IntegerShape, PlanError, PrimeSource},
    prime,
    sparse::{self, SparseGeometry},
};
use crate::{
    admission::descriptor::DescriptorDigest, error::ProofDecodeError, hosting::Hosting,
    statement::FamilyDescriptor, transcript::BinaryJoltTranscript,
};
#[cfg(not(target_os = "zkvm"))]
use crate::{
    admission::descriptor::{DomainError, RegistrationDescriptor},
    error::BinaryJoltVerifierError,
};
use binary_jolt_arith::integer::{placement::RecordPlacement, MOpcode};
use std::collections::BTreeMap;
use std::sync::Arc;

#[cfg(any(feature = "test-utils", not(target_os = "zkvm")))]
mod image;

/// Counted M-only schedules, indexed by registration, trace exponent and live counts.
pub(crate) type ContinuationPlans =
    BTreeMap<(DescriptorDigest, u8, RecordCounts), Option<BitzPlan>>;

/// Immutable geometry derived by canonical admission. The checked statement owns
/// this value alongside the descriptor that fixes its counts and native placement.
#[derive(Clone, Debug)]
pub struct PreparedInteger {
    version: BitzVersion,
    shape: IntegerShape,
    arithmetic: Option<Arc<ArithmeticShape>>,
    composition: Arc<SourceComposition>,
    reads: Arc<ReadPlan>,
    hosting: Arc<Hosting>,
    coverage: Arc<CoverageShape>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedArithmetic {
    pub plan: BitzPlan,
    pub layout: IntegerLayout,
    pub leaves: LeafSchedule,
    pub exponent: ExponentWire,
    pub endpoints: Vec<(MOpcode, SourceId)>,
}

impl PinnedArithmetic {
    /// Derives the arithmetic wire shapes from an admitted layout and plan.
    pub fn from_layout(layout: IntegerLayout, plan: BitzPlan) -> Result<Self, ProofDecodeError> {
        if (layout.shared_width().is_some() && layout.is_bigint())
            || layout.shared_width() != plan.shared_width.map(usize::from)
            || layout.log_bits() != usize::from(plan.layout.log_N)
            || layout.log_slots() != usize::from(plan.log_records)
            || plan
                .schedule
                .levels
                .first()
                .is_none_or(|level| usize::from(level.n()) != layout.log_bits())
        {
            return Err(ProofDecodeError::ProofShape);
        }
        let mut leaves = LeafSchedule::new(&layout, &plan.schedule.levels)
            .map_err(|_| ProofDecodeError::ProofShape)?;
        let exponent = ExponentWire::new::<BinaryJoltTranscript>(&plan.schedule.levels)?;
        let mut endpoints = std::mem::take(&mut leaves.native_endpoints);
        endpoints.extend(
            sparse::planned_native_sources(&layout).map_err(|_| ProofDecodeError::ProofShape)?,
        );
        Ok(Self {
            plan,
            layout,
            leaves,
            exponent,
            endpoints,
        })
    }
}

impl PinnedArithmetic {
    /// Emits the canonical arithmetic schedule without depending on a program image.
    /// The count-only schedule leaves native pointer geometry to statement admission.
    #[cfg(not(target_os = "zkvm"))]
    pub fn integer_image_source(
        row: &RegistrationDescriptor,
        log_T: u8,
        counts: &RecordCounts,
    ) -> Result<String, BinaryJoltVerifierError> {
        if !row.fields().configuration.m() {
            return Err(DomainError::NotAdmitted.into());
        }
        row.validate_integer_counts(counts, log_T)
            .map_err(BinaryJoltVerifierError::InvalidHeader)?;
        let (_, plan) = select_records(counts, log_T, &BitzVersion::DEFAULT)
            .map_err(|_| ProofDecodeError::ProofShape)?;
        let arithmetic = match plan {
            Some(plan) => {
                let layout =
                    selected_layout(counts, &plan).map_err(|_| ProofDecodeError::ProofShape)?;
                ArithmeticShape::from_layout(layout, plan)?
                    .pin()
                    .image_source_for(false)
                    .map_err(|_| ProofDecodeError::ProofShape)?
            }
            None => String::from("None"),
        };
        Ok(arithmetic)
    }
}

pub(crate) enum IntegerPreparation {
    Plan,
    Selected(Option<BitzPlan>),
    Generated {
        arithmetic: Option<Box<PinnedArithmetic>>,
        hosting: Hosting,
    },
    Pinned {
        arithmetic: Option<Box<PinnedArithmetic>>,
        hosting: Option<Hosting>,
        rounded_shared_log_records: Option<u8>,
    },
}

/// The admitted BitZ schedule and its derived geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArithmeticShape {
    pub(crate) plan: Arc<BitzPlan>,
    pub(crate) layout: IntegerLayout,
    pub(crate) auxiliary: Option<AuxSource>,
    pub leaves: Arc<LeafSchedule>,
    pub(crate) terminal_columns: usize,
    pub(crate) prime_nonce_bits: u32,
    pub(crate) fq_bound: u128,
    pub(crate) exponent: Arc<ExponentWire>,
    pub sparse: SparseGeometry,
    endpoints: Arc<[(MOpcode, SourceId)]>,
}

impl ArithmeticShape {
    pub fn plan(&self) -> &BitzPlan {
        &self.plan
    }

    pub fn layout(&self) -> &IntegerLayout {
        &self.layout
    }

    pub fn prime_nonce_bits(&self) -> u32 {
        self.prime_nonce_bits
    }

    pub fn sparse_prologue_loss(&self) -> usize {
        self.sparse.prologue_loss()
    }

    pub fn auxiliary(&self) -> Option<&AuxSource> {
        self.auxiliary.as_ref()
    }

    fn new(placement: &RecordPlacement, plan: BitzPlan) -> Result<Self, ProofDecodeError> {
        let layout = placed_layout(placement, &plan)?;
        Self::check_pointer_chunks(placement, &plan)?;
        Self::from_layout(layout, plan)
    }

    pub(crate) fn check_capacities(
        &self,
        capacities: &BigintHeader,
    ) -> Result<(), ProofDecodeError> {
        let expected = capacities.integer_counts.iter().chain(&capacities.counts);
        if IntegerClass::ALL
            .into_iter()
            .zip(expected)
            .any(|(class, &capacity)| u64::from(self.layout.class_capacity(class)) != capacity)
            || self.layout.bigint_blocks().any(|(class, block)| {
                capacities
                    .counts
                    .get(class.ordinal())
                    .and_then(|count| count.checked_sub(1))
                    .map(|count| count.bit_width() as usize)
                    != Some(block.log_capacity)
            })
        {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok(())
    }

    pub(crate) fn check_pointer_chunks(
        placement: &RecordPlacement,
        plan: &BitzPlan,
    ) -> Result<(), ProofDecodeError> {
        if plan.pointer_chunks.map(usize::from)
            != placement.pointer().map(|pointer| pointer.widths().len())
        {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok(())
    }

    pub(crate) fn from_layout(
        layout: IntegerLayout,
        plan: BitzPlan,
    ) -> Result<Self, ProofDecodeError> {
        let pinned = PinnedArithmetic::from_layout(layout, plan)?;
        Self::from_schedule(pinned)
    }

    #[cfg(any(test, feature = "test-utils", not(target_os = "zkvm")))]
    pub(crate) fn pin(&self) -> PinnedArithmetic {
        PinnedArithmetic {
            plan: (*self.plan).clone(),
            layout: self.layout.clone(),
            leaves: (*self.leaves).clone(),
            exponent: (*self.exponent).clone(),
            endpoints: self.endpoints.to_vec(),
        }
    }

    pub(crate) fn from_schedule(schedule: PinnedArithmetic) -> Result<Self, ProofDecodeError> {
        let PinnedArithmetic {
            layout,
            plan,
            leaves,
            exponent,
            endpoints,
        } = schedule;
        let auxiliary = AuxSource::new(&plan.schedule.levels, plan.schedule.aux.as_ref())
            .map_err(|_| ProofDecodeError::Scheme)?;
        let sparse = SparseGeometry::new(
            &layout,
            leaves.decoder_count,
            auxiliary.as_ref().map(AuxSource::variables),
        )
        .map_err(|_| ProofDecodeError::ProofShape)?;
        let terminal_columns = plan
            .schedule
            .levels
            .terminal()
            .ok_or(ProofDecodeError::ProofShape)?
            .columns();
        let prime_nonce_bits = prime::projection_bits(plan.schedule.prime)
            .map_err(|_| ProofDecodeError::ProofShape)?
            .map_or(0, |bits| u32::from(bits.get()));
        let fq_bound = match plan.schedule.prime {
            PrimeSource::Fixed { q0, .. } => q0,
            PrimeSource::Sampled { high, .. } => high,
        };
        Ok(Self {
            plan: Arc::new(plan),
            layout,
            auxiliary,
            leaves: Arc::new(leaves),
            terminal_columns,
            prime_nonce_bits,
            fq_bound,
            exponent: Arc::new(exponent),
            sparse,
            endpoints: Arc::from(endpoints),
        })
    }
}

pub(crate) fn selected_layout(
    counts: &RecordCounts,
    plan: &BitzPlan,
) -> Result<IntegerLayout, LayoutError> {
    match plan.shared_width {
        Some(width) => IntegerLayout::from_shared(counts, plan.log_records, width),
        None => IntegerLayout::from_plan(counts, &plan.layout),
    }
}

fn placed_layout(
    placement: &RecordPlacement,
    plan: &BitzPlan,
) -> Result<IntegerLayout, ProofDecodeError> {
    let mut layout =
        selected_layout(placement.capacities(), plan).map_err(|_| ProofDecodeError::ProofShape)?;
    if placement.counts() != placement.capacities() {
        layout
            .bind_bigint_counts(placement.counts(), &Default::default())
            .map_err(|_| ProofDecodeError::RecordCountBucket)?;
    }
    Ok(layout)
}

/// Plans the integer component from opcode-ordered capacities and a trace exponent.
/// Feasibility does not admit the combined statement or its other components.
pub fn plan_records(counts: &RecordCounts, log_T: u8) -> Result<Option<BitzPlan>, PlanError> {
    select_records(counts, log_T, &BitzVersion::DEFAULT).map(|(_, plan)| plan)
}

pub(crate) fn select_records(
    counts: &RecordCounts,
    log_T: u8,
    version: &BitzVersion,
) -> Result<(IntegerShape, Option<BitzPlan>), PlanError> {
    let shape = record_shape(counts, log_T);
    let plan = super::plan::plan_m(&shape, version)?;
    Ok((shape, plan))
}

fn record_shape(counts: &RecordCounts, log_T: u8) -> IntegerShape {
    IntegerShape {
        counts: catalog_counts(counts),
        log_T,
    }
}

impl PreparedInteger {
    pub(crate) fn placement(
        families: &FamilyDescriptor,
    ) -> Result<(&RecordPlacement, u8), ProofDecodeError> {
        let placement = families
            .integer_placement()
            .filter(|_| families.layout().configuration().m())
            .ok_or(ProofDecodeError::ProofShape)?;
        let log_T = u8::try_from(placement.log_t()).map_err(|_| ProofDecodeError::Length)?;
        Ok((placement, log_T))
    }

    pub fn new(families: &FamilyDescriptor) -> Result<Self, ProofDecodeError> {
        Self::prepare(families, IntegerPreparation::Plan)
    }

    /// Prepares the M bridge for census export, using the admitted schedule on the Xbigint route.
    pub fn for_record_census(
        families: &FamilyDescriptor,
    ) -> Result<Option<Self>, ProofDecodeError> {
        let Some(placement) = families.integer_placement() else {
            return Ok(None);
        };
        if families.bigint_placement().is_some() {
            if families.bigint_arithmetic.is_none() && placement.pointer().is_some() {
                return Err(ProofDecodeError::ProofShape);
            }
            Self::for_bigint_records(families).map(Some)
        } else {
            Self::new(families).map(Some)
        }
    }

    pub(crate) fn prepare(
        families: &FamilyDescriptor,
        preparation: IntegerPreparation,
    ) -> Result<Self, ProofDecodeError> {
        let (placement, log_T) = Self::placement(families)?;
        let version = families.bitz_version();
        let mut shape = record_shape(placement.capacities(), log_T);
        let (arithmetic, hosting) =
            Self::admitted_arithmetic(placement, &shape, &version, preparation)?;
        shape.counts = catalog_counts(placement.counts());
        if placement.pointer().is_some() != arithmetic.is_some() {
            return Err(ProofDecodeError::ProofShape);
        }
        Self::with_arithmetic(
            families,
            placement,
            version,
            shape,
            arithmetic.map(Arc::new),
            hosting,
        )
    }

    /// Counts-only schedules bind the admitted pointer. Exact images check their geometry.
    fn admitted_arithmetic(
        placement: &RecordPlacement,
        shape: &IntegerShape,
        version: &BitzVersion,
        preparation: IntegerPreparation,
    ) -> Result<(Option<ArithmeticShape>, Option<Hosting>), ProofDecodeError> {
        Ok(match preparation {
            IntegerPreparation::Plan | IntegerPreparation::Selected(_) => {
                let plan = if let IntegerPreparation::Selected(plan) = preparation {
                    plan
                } else {
                    super::plan::plan_m(shape, version).map_err(|_| ProofDecodeError::ProofShape)?
                };
                let plan = plan
                    .map(|plan| plan.with_admitted_pointer(placement, None))
                    .transpose()
                    .map_err(|_| ProofDecodeError::ProofShape)?;
                (
                    plan.map(|plan| ArithmeticShape::new(placement, plan))
                        .transpose()?,
                    None,
                )
            }
            IntegerPreparation::Generated {
                arithmetic,
                hosting,
            } => (
                arithmetic
                    .map(|arithmetic| {
                        if !version.includes_xbigint() && arithmetic.layout.is_bigint() {
                            return Err(ProofDecodeError::ProofShape);
                        }
                        ArithmeticShape::check_pointer_chunks(placement, &arithmetic.plan)?;
                        ArithmeticShape::from_schedule(*arithmetic)
                    })
                    .transpose()?,
                Some(hosting),
            ),
            IntegerPreparation::Pinned {
                arithmetic,
                hosting,
                ..
            } => (
                arithmetic
                    .map(|arithmetic| {
                        ArithmeticShape::check_pointer_chunks(placement, &arithmetic.plan)?;
                        if placed_layout(placement, &arithmetic.plan)? != arithmetic.layout {
                            return Err(ProofDecodeError::ProofShape);
                        }
                        ArithmeticShape::from_schedule(*arithmetic)
                    })
                    .transpose()?,
                hosting,
            ),
        })
    }

    pub(crate) fn for_bigint_records(
        families: &FamilyDescriptor,
    ) -> Result<Self, ProofDecodeError> {
        let (placement, log_T) = Self::placement(families)?;
        let shape = record_shape(placement.counts(), log_T);
        Self::with_arithmetic(
            families,
            placement,
            BitzVersion::XBIGINT,
            shape,
            families.bigint_arithmetic.clone(),
            None,
        )
    }

    fn with_arithmetic(
        families: &FamilyDescriptor,
        placement: &RecordPlacement,
        version: BitzVersion,
        shape: IntegerShape,
        arithmetic: Option<Arc<ArithmeticShape>>,
        hosting: Option<Hosting>,
    ) -> Result<Self, ProofDecodeError> {
        if !version.includes_xbigint()
            && arithmetic
                .as_ref()
                .is_some_and(|arithmetic| arithmetic.layout.is_bigint())
        {
            return Err(ProofDecodeError::ProofShape);
        }
        let mut composition = SourceComposition::default();
        if let Some(arithmetic) = &arithmetic {
            let layout = &arithmetic.layout;
            if !layout.matches_m_counts(placement.counts())
                || MOpcode::ALL.into_iter().zip(placement.capacities()).any(
                    |(opcode, &capacity)| {
                        u64::from(layout.class_capacity(IntegerClass::of_opcode(opcode)))
                            != capacity
                    },
                )
            {
                return Err(ProofDecodeError::ProofShape);
            }
            for &(_, source) in arithmetic.endpoints.iter() {
                composition.push(source);
            }
        }
        if placement.pointer().is_some() {
            for source in MEMBERSHIP_SOURCES {
                composition.push(source);
            }
        }
        composition.sort_sources();
        let reads = ReadPlan::new(composition.sources().iter().copied(), families.layout())
            .map_err(|_| ProofDecodeError::ProofShape)?;
        let hosting = match hosting {
            Some(hosting) => hosting.restore_family_phases(families)?,
            None => Hosting::of_descriptor(families)?,
        }
        .with_integer_phases(families, Some((placement, composition.sources().len())))?
        .with_sparse(arithmetic.as_deref())?;
        let coverage = CoverageShape::new(placement, &composition, &reads);
        Ok(Self {
            version,
            shape,
            arithmetic,
            composition: Arc::new(composition),
            reads: Arc::new(reads),
            hosting: Arc::new(hosting),
            coverage: Arc::new(coverage),
        })
    }

    pub(crate) fn bind_m_counts(&mut self, counts: &RecordCounts) -> Result<(), ProofDecodeError> {
        let arithmetic = Arc::make_mut(
            self.arithmetic
                .as_mut()
                .ok_or(ProofDecodeError::ProofShape)?,
        );
        arithmetic
            .layout
            .bind_bigint_counts(counts, &Default::default())
            .map_err(|_| ProofDecodeError::RecordCountBucket)?;
        arithmetic.sparse.bind_counts(counts)?;
        self.shape.counts = catalog_counts(counts);
        Ok(())
    }

    pub(crate) fn bind_bigint_counts(
        &mut self,
        counts: &RecordCounts,
        families: &FamilyDescriptor,
    ) {
        self.shape.counts = catalog_counts(counts);
        self.arithmetic.clone_from(&families.bigint_arithmetic);
    }

    pub fn version(&self) -> &BitzVersion {
        &self.version
    }
    pub fn shape(&self) -> &IntegerShape {
        &self.shape
    }
    pub fn plan(&self) -> Option<&BitzPlan> {
        self.arithmetic.as_ref().map(|a| a.plan.as_ref())
    }
    pub fn layout(&self) -> Option<&IntegerLayout> {
        self.arithmetic.as_ref().map(|a| &a.layout)
    }
    pub fn read_plan(&self) -> &ReadPlan {
        &self.reads
    }
    pub fn hosting(&self) -> &Hosting {
        &self.hosting
    }
    pub fn auxiliary(&self) -> Option<&AuxSource> {
        self.arithmetic.as_ref().and_then(|a| a.auxiliary.as_ref())
    }

    pub fn prime_nonce_bits(&self) -> Option<u32> {
        self.arithmetic
            .as_deref()
            .map(ArithmeticShape::prime_nonce_bits)
    }

    pub fn sparse_prologue_loss(&self) -> Option<usize> {
        self.arithmetic
            .as_deref()
            .map(ArithmeticShape::sparse_prologue_loss)
    }

    pub fn gather_draws(&self) -> usize {
        self.composition.gather_draws()
    }

    pub fn record_draws(&self) -> usize {
        self.composition.record_draws()
    }

    pub(crate) fn composition(&self) -> &SourceComposition {
        &self.composition
    }
    pub(crate) fn coverage(&self) -> &CoverageShape {
        &self.coverage
    }
    pub fn arithmetic(&self) -> Option<&ArithmeticShape> {
        self.arithmetic.as_deref()
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn pin_arithmetic(&self) -> Option<Box<PinnedArithmetic>> {
        self.arithmetic.as_ref().map(|a| Box::new(a.pin()))
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the fixtures use admitted public counts"
)]
mod tests {
    use super::{
        record_shape, FamilyDescriptor, IntegerPreparation, MOpcode, PreparedInteger,
        ProofDecodeError,
    };
    use crate::bitz::front;
    use crate::hosting::Hosting;
    use crate::key::FamilyEntry;
    use binary_jolt_arith::integer::{RecordLayout, M_RECORD_BITS};
    use binary_jolt_arith::{Addon, Configuration, Layout};

    // keep: (e) Node admission rejects arbitrary oversized trace and count inputs
    #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
    #[test]
    fn node_rejects_out_of_bounds_geometry() {
        use super::RecordCounts;
        use crate::admission::descriptor::rows;

        let row = rows::node().unwrap();
        let validate =
            |exponent, counts: &RecordCounts| row.validate_integer_counts(counts, exponent);
        let mut state = 93u64;
        for exponent in 0..=u8::MAX {
            let counts = MOpcode::ALL.map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            });
            assert!(validate(exponent, &counts).is_err());
        }
        let count = MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL));
        validate(23, &count).unwrap();
    }

    /// MUL=60 and DIV=68 at trace exponent 12: 128 records pay for the wider pointer.
    fn mul_div() -> FamilyDescriptor {
        let configuration = Configuration::RV64I.with(Addon::M);
        let layout = Layout::new_with_configuration(4, 5, 0, configuration).unwrap();
        let entries = FamilyEntry::of(configuration);
        let counts = MOpcode::ALL.map(|opcode| {
            u64::from(opcode == MOpcode::MUL) * 60 + u64::from(opcode == MOpcode::DIV) * 68
        });
        FamilyDescriptor::new(&layout, 12, &entries, &vec![0; entries.len()])
            .unwrap()
            .with_integer_counts(&counts)
            .unwrap()
    }

    // keep: (c) the planned arithmetic carries the admitted pointer, not the P7 estimate
    #[test]
    fn planned_arithmetic_uses_the_admitted_pointer() {
        let families = mul_div();
        let (placement, log_T) = PreparedInteger::placement(&families).unwrap();
        let pointer = placement.pointer().unwrap();
        let estimate = RecordLayout::new(64, 12, M_RECORD_BITS).unwrap();
        assert_eq!(pointer.widths(), [6, 6]);
        assert_eq!(estimate.pointer().widths().len(), 3);
        let (arithmetic, _) = PreparedInteger::admitted_arithmetic(
            placement,
            &record_shape(placement.counts(), log_T),
            &families.bitz_version(),
            IntegerPreparation::Plan,
        )
        .unwrap();
        let plan = arithmetic.unwrap().plan;
        assert_eq!(plan.pointer_chunks, Some(2));
        assert_eq!(plan.committed_bits, placement.committed_bits());
    }

    // keep: (b) Admitting an M pointer preserves reserved Bigint words and call indicators.
    #[test]
    fn admitted_pointer_prices_both_reserved_families() {
        use crate::bitz::bigint::{pointer::BigintPointer, BigintClassPlacement, BigintPlacement};
        use crate::bitz::plan::plan_bigint_records;
        use binary_jolt_arith::family::segments::Placement;

        let families = mul_div();
        let (placement, log_T) = PreparedInteger::placement(&families).unwrap();
        let dead = placement
            .clone()
            .with_live_counts(&Default::default())
            .unwrap();
        let geometry = BigintPointer::geometry(u32::from(log_T)).unwrap();
        let extents = BigintPointer::blocks_for(&geometry)
            .map(|(_, width)| width)
            .collect::<Vec<_>>();
        let rects = Placement::new(families.layout(), usize::from(log_T), &extents).unwrap();
        let bigint_bits = 513 + geometry.committed_bits() as u128;
        let bigint = BigintPlacement {
            counts: Default::default(),
            classes: vec![BigintClassPlacement {
                ordinal: 0,
                live: 0,
                rects: Vec::new(),
                ports: None,
                pointer: Some(BigintPointer::placed(geometry, rects.rects()).unwrap()),
            }],
        };
        let mut capacities = bigint.counts;
        *capacities.first_mut().unwrap() = 1;
        let plan = plan_bigint_records(dead.capacities(), &capacities, log_T)
            .unwrap()
            .unwrap()
            .with_admitted_pointer(&dead, Some(&bigint))
            .unwrap();
        assert_eq!(dead.committed_bits(), 0);
        assert_eq!(
            plan.committed_bits,
            placement.committed_bits() + bigint_bits
        );
    }

    // keep: (e) image arithmetic must carry the admitted pointer's chunk count
    #[test]
    fn image_arithmetic_rejects_a_changed_pointer_chunk_count() {
        let families = mul_div();
        let (placement, log_T) = PreparedInteger::placement(&families).unwrap();
        let shape = record_shape(placement.counts(), log_T);
        let version = families.bitz_version();
        let admit = |preparation| {
            PreparedInteger::admitted_arithmetic(placement, &shape, &version, preparation)
                .map(|(arithmetic, _)| arithmetic.map(|a| a.plan.pointer_chunks))
        };
        let pinned = Box::new(
            PreparedInteger::admitted_arithmetic(
                placement,
                &shape,
                &version,
                IntegerPreparation::Plan,
            )
            .unwrap()
            .0
            .unwrap()
            .pin(),
        );
        let mut changed = pinned.clone();
        changed.plan.pointer_chunks = Some(3);
        for (arithmetic, expected) in [
            (pinned, Ok(Some(Some(2)))),
            (changed, Err(ProofDecodeError::ProofShape)),
        ] {
            let generated = IntegerPreparation::Generated {
                arithmetic: Some(arithmetic.clone()),
                hosting: Hosting::native(),
            };
            let pinned = IntegerPreparation::Pinned {
                arithmetic: Some(arithmetic),
                hosting: None,
                rounded_shared_log_records: None,
            };
            assert_eq!(admit(generated), expected);
            assert_eq!(admit(pinned), expected);
        }
    }

    // keep: (a) preparation requires an arithmetic schedule exactly when M records are live.
    #[test]
    fn preparation_selects_arithmetic_only_for_live_m() {
        let configuration = Configuration::RV64I.with(Addon::M);
        let layout = Layout::new_with_configuration(1, 5, 0, configuration).unwrap();
        let entries = FamilyEntry::of(configuration);
        let prepare = |counts: &[u64; 13]| {
            let families = FamilyDescriptor::new(&layout, 8, &entries, &vec![0; entries.len()])
                .unwrap()
                .with_integer_counts(counts)
                .unwrap();
            PreparedInteger::new(&families).map(|prepared| prepared.plan().is_some())
        };
        assert_eq!(prepare(&[0; 13]), Ok(false));
        let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
        assert_eq!(prepare(&counts), Ok(true));
    }

    // keep: (e) a sparse cache hit preserves the reserved cube even at zero live records
    #[test]
    fn declared_div_capacity_controls_cached_sparse_rounds() {
        let config = Configuration::RV64I.with(Addon::M);
        let layout = Layout::new_with_configuration(4, 5, 0, config).unwrap();
        let entries = FamilyEntry::of(config);
        let native = FamilyDescriptor::new(&layout, 12, &entries, &vec![0; entries.len()]).unwrap();
        let div = |n| MOpcode::ALL.map(|opcode| if opcode == MOpcode::DIV { n } else { 0 });
        let cold = |capacity, live| {
            let families = native
                .clone()
                .with_integer_capacities(&div(capacity), &div(live))
                .unwrap();
            let prepared = PreparedInteger::new(&families).unwrap();
            assert_eq!(front::plan(&families).unwrap().as_ref(), prepared.plan());
            prepared
        };
        let mut shape = cold(16, 16).arithmetic().unwrap().clone();
        for live in [0, 1, 16, 1, 0] {
            shape
                .layout
                .bind_bigint_counts(&div(live), &Default::default())
                .unwrap();
            shape.sparse.bind_counts(&div(live)).unwrap();
            let prepared = cold(16, live);
            let fresh = prepared.arithmetic().unwrap();
            assert_eq!(shape.plan, fresh.plan);
            assert_eq!(shape.layout, fresh.layout);
            assert_eq!(shape.sparse, fresh.sparse);
            assert_eq!(shape.layout.m_blocks().next().unwrap().1.log_capacity, 4);
        }
        let mut sparse = cold(18, 18).arithmetic().unwrap().sparse.clone();
        assert_eq!(
            sparse.bind_counts(&div(19)),
            Err(ProofDecodeError::RecordCountBucket)
        );
        assert!(native.with_integer_capacities(&div(18), &div(19)).is_err());
    }

    // keep: (e) M-only admission rejects layouts containing bigint blocks
    #[test]
    fn m_only_admission_rejects_bigint_blocks() {
        use super::IntegerLayout;

        let families = mul_div();
        let (placement, log_T) = PreparedInteger::placement(&families).unwrap();
        let shape = record_shape(placement.counts(), log_T);
        let version = families.bitz_version();
        let mut pinned = PreparedInteger::admitted_arithmetic(
            placement,
            &shape,
            &version,
            IntegerPreparation::Plan,
        )
        .unwrap()
        .0
        .unwrap()
        .pin();
        pinned.layout = IntegerLayout::new_bigint(1).unwrap();
        let arithmetic = Box::new(pinned);
        for preparation in [
            IntegerPreparation::Generated {
                arithmetic: Some(arithmetic.clone()),
                hosting: Hosting::native(),
            },
            IntegerPreparation::Pinned {
                arithmetic: Some(arithmetic),
                hosting: None,
                rounded_shared_log_records: None,
            },
        ] {
            assert!(matches!(
                PreparedInteger::prepare(&families, preparation),
                Err(ProofDecodeError::ProofShape)
            ));
        }
    }
}
