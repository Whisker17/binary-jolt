use super::*;
use crate::admission::descriptor::DescriptorDigest;
use crate::bitz::piop::RecordCounts;
use crate::bitz::plan::{BitzVersion, PlanError};
use crate::bitz::prepared::{select_records, ContinuationPlans};
use crate::join::union::MAX_CHILDREN;
use crate::stages::reduce::ports::PortPlanCache;
use crate::statement::records::Flags;
use std::collections::BTreeMap;
#[cfg(all(test, feature = "test-utils"))]
use std::ops::Bound;
use std::sync::Mutex;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct NativeKey {
    registration: DescriptorDigest,
    caps: [u128; 3],
    log_T: u8,
    log_K_ram: u8,
    flags: Flags,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum ShapeRoute {
    Integer,
    Bigint,
}

impl NativeKey {
    fn for_header<S: BitsCommitmentScheme>(
        preprocessing: &VerifierPreprocessing<S>,
        row: &RegistrationDescriptor,
        header: &IntegerHeader<'_>,
    ) -> Option<Self> {
        if header.native.exponents.len()
            != FamilyEntry::exponent_entries(&preprocessing.program().metadata().families).count()
        {
            return None;
        }
        let caps = row.fields().caps;
        Some(Self {
            registration: row.digest(),
            // Tests can narrow compiler caps while retaining the canonical digest.
            caps: [
                caps.tiles,
                caps.expanded_coefficients,
                caps.pointer_read_entries,
            ],
            log_T: header.log_T.get(),
            log_K_ram: header.log_K_ram,
            flags: match header.native.entries {
                Some(entries) => Flags::from_records(entries),
                None => Flags::from_slots(
                    FamilyEntry::exponent_entries(&preprocessing.program().metadata().families)
                        .zip(header.native.exponents.iter().copied()),
                )
                .ok()?,
            },
        })
    }
}

// Key order is the integer suffix of the global record catalogue.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ShapeCounts([u32; MOpcode::ALL.len() + BIGINT_CLASSES]);

impl ShapeCounts {
    fn new(capacities: &BigintHeader) -> Result<Self, ProofDecodeError> {
        let mut key = Self([0; MOpcode::ALL.len() + BIGINT_CLASSES]);
        for (slot, &capacity) in key
            .0
            .iter_mut()
            .zip(capacities.integer_counts.iter().chain(&capacities.counts))
        {
            *slot = u32::try_from(capacity).map_err(|_| ProofDecodeError::Dimensions)?;
        }
        Ok(key)
    }
}

struct ShapePlan {
    families: FamilyDescriptor,
    integer: Option<Box<PreparedInteger>>,
    ports: Arc<RamPortPlan>,
    port_families: PortFamilies,
    port_records: Arc<[usize]>,
    port_links: Arc<PortLinks>,
    family_terminal: Arc<FamilyTerminalPlan>,
    bigint_advice: Option<Arc<AdvicePlan>>,
}

impl ShapePlan {
    fn compile<S: BitsCommitmentScheme>(
        checked: &mut CheckedInputs<'_, S>,
        retain: bool,
    ) -> Result<Option<Arc<Self>>, BinaryJoltVerifierError> {
        let family_terminal = Arc::new(FamilyTerminalPlan::compile(
            &checked.families,
            &checked.port_families,
        )?);
        let bigint_advice = checked
            .bigint_arithmetic()
            .zip(checked.families.bigint_placement())
            .map(|(arithmetic, placement)| {
                AdvicePlan::compile(&arithmetic.layout, &arithmetic.leaves, placement)
                    .map(Arc::new)
                    .map_err(FrontError::from)
            })
            .transpose()?;
        checked.family_terminal = Some(Arc::clone(&family_terminal));
        checked.bigint_advice.clone_from(&bigint_advice);
        Ok(retain.then(|| {
            Arc::new(Self {
                family_terminal,
                bigint_advice,
                families: checked.families.clone(),
                integer: checked.integer.clone(),
                ports: checked.ports.clone(),
                port_families: checked.port_families.clone(),
                port_records: checked.port_records.clone(),
                port_links: checked.port_links.clone(),
            })
        }))
    }

    fn attach<S: BitsCommitmentScheme>(&self, checked: &mut CheckedInputs<'_, S>) {
        checked.family_terminal = Some(Arc::clone(&self.family_terminal));
        checked.bigint_advice.clone_from(&self.bigint_advice);
    }

    fn instantiate<'a, S: BitsCommitmentScheme>(
        &self,
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        final_pc: u64,
        row: &RegistrationDescriptor,
    ) -> Result<CheckedInputs<'a, S>, BinaryJoltVerifierError> {
        let mut checked =
            CheckedInputs::pack_io(preprocessing, statement, final_pc, self.families.clone())?;
        checked.admitted_registration = Some(row.clone());
        checked.integer.clone_from(&self.integer);
        checked.ports.clone_from(&self.ports);
        checked.port_families.clone_from(&self.port_families);
        checked.port_records.clone_from(&self.port_records);
        checked.port_links.clone_from(&self.port_links);
        self.attach(&mut checked);
        Ok(checked)
    }
}

impl<S: BitsCommitmentScheme> CheckedInputs<'_, S> {
    #[cfg(feature = "test-utils")]
    pub(crate) fn shape_record_counts(&self) -> Option<[BigintHeader; 2]> {
        // The terminal identifies the compiled plan before live counts are rebound.
        let terminal = self.family_terminal.as_ref()?;
        let cache = self.preprocessing.shape_plans.0.lock().ok()?;
        let plan = cache
            .plans
            .values()
            .flat_map(|native| native.shapes.values())
            .find(|plan| Arc::ptr_eq(&plan.family_terminal, terminal))?;
        let counts = |families: &FamilyDescriptor| {
            Some(BigintHeader {
                counts: *families.bigint_placement()?.counts(),
                integer_counts: *families.integer_placement()?.counts(),
            })
        };
        Some([counts(&plan.families)?, counts(&self.families)?])
    }

    pub(crate) fn bind_shape_counts(
        mut self,
        header: &BigintHeader,
        capacities: &BigintHeader,
    ) -> Result<Self, BinaryJoltVerifierError> {
        if header != capacities || self.families.declarations.is_some() {
            if header
                .integer_counts
                .iter()
                .chain(&header.counts)
                .zip(capacities.integer_counts.iter().chain(&capacities.counts))
                .any(|(c, b)| c > b)
            {
                return Err(ProofDecodeError::RecordCountBucket.into());
            }
            let _ = self.structural_hosting.take();
            self.families.bind_bigint_counts(header)?;
            if self.families.bigint.is_none() {
                self.integer
                    .as_mut()
                    .ok_or(ProofDecodeError::ProofShape)?
                    .bind_m_counts(&header.integer_counts)?;
                return Ok(self);
            }
            self.port_families.bind_bigint_counts(&header.counts)?;
            if let Some(arithmetic) = &mut self.families.bigint_arithmetic {
                let arithmetic = Arc::make_mut(arithmetic);
                arithmetic
                    .layout
                    .bind_bigint_counts(&header.integer_counts, &header.counts)
                    .map_err(|_| ProofDecodeError::ProofShape)?;
                arithmetic.sparse.bind_counts(&header.integer_counts)?;
            }
            if let Some(integer) = &mut self.integer {
                integer.bind_bigint_counts(&header.integer_counts, &self.families);
            }
        }
        Ok(self)
    }
}

struct NativePlan {
    families: FamilyDescriptor,
    shapes: BTreeMap<ShapeCounts, Arc<ShapePlan>>,
}

#[derive(Default)]
struct CachedShapes {
    plans: BTreeMap<(NativeKey, ShapeRoute), NativePlan>,
    len: usize,
}

/// The preprocessing fixes the program key. The remaining keys are the header
/// dimensions and the count geometry selected by the admitted route.
#[derive(Default)]
pub(crate) struct ShapePlans(Mutex<CachedShapes>, Mutex<ContinuationPlans>, PortPlanCache);

impl ShapePlans {
    pub(crate) fn port_plans(&self) -> &PortPlanCache {
        &self.2
    }
    pub(crate) fn integer(
        &self,
        row: DescriptorDigest,
        log_T: u8,
        counts: &RecordCounts,
        version: &BitzVersion,
    ) -> Result<Option<BitzPlan>, PlanError> {
        let key = (row, log_T, *counts);
        let Ok(mut plans) = self.1.lock() else {
            return Ok(select_records(counts, log_T, version)?.1);
        };
        if let Some(plan) = plans.get(&key) {
            return Ok(plan.clone());
        }
        let (_, plan) = select_records(counts, log_T, version)?;
        if plans.len() < MAX_CHILDREN {
            let _ = plans.insert(key, plan.clone());
        }
        Ok(plan)
    }
}

impl<'a, S: BitsCommitmentScheme> CheckedInputs<'a, S> {
    /// Admits the native header like `admit_header`. A cached shape proves the placement
    /// search succeeds, so only a miss runs it.
    #[cfg(all(test, feature = "test-utils"))]
    pub(super) fn admit_native_shape(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        integer: &IntegerHeader<'_>,
        row: &RegistrationDescriptor,
    ) -> Result<(), BinaryJoltVerifierError> {
        if let Some(native) = NativeKey::for_header(preprocessing, row, integer) {
            // Integer sorts before every Bigint route.
            let start = (native, ShapeRoute::Integer);
            let placed = preprocessing
                .shape_plans
                .0
                .lock()
                .map_err(|_| ProofDecodeError::ProofShape)?
                .plans
                .range((Bound::Included(&start), Bound::Unbounded))
                .next()
                .is_some_and(|((native, _), _)| *native == start.0);
            if placed {
                return Self::check_placed_native(preprocessing, statement, integer, row);
            }
        }
        Self::admit_header(
            preprocessing,
            statement,
            integer.log_T,
            integer.log_K_ram,
            integer.native.exponents,
            integer.final_pc,
            Some(row),
        )
        .map(drop)
    }

    fn check_placed_native(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        integer: &IntegerHeader<'_>,
        row: &RegistrationDescriptor,
    ) -> Result<(), BinaryJoltVerifierError> {
        let _ = Self::admit_geometry(
            preprocessing,
            statement,
            (integer.log_T, integer.log_K_ram),
            integer.native,
            RegisteredRecords::Native,
            None,
            Some(row),
        )?;
        Self::check_header(
            preprocessing,
            statement,
            integer.log_T,
            integer.log_K_ram,
            integer.final_pc,
        )
    }

    pub(in crate::statement) fn of_exact_shape(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        header: &IntegerHeader<'_>,
        row: &RegistrationDescriptor,
        check_hit: impl FnOnce() -> Result<(), BinaryJoltVerifierError>,
        prepare: impl FnOnce() -> Result<Self, BinaryJoltVerifierError>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let Some(native) = NativeKey::for_header(preprocessing, row, header) else {
            return prepare();
        };
        let key = (native, ShapeRoute::Integer);
        let counts = ShapeCounts::new(&BigintHeader {
            counts: BigintCounts::default(),
            integer_counts: *header.counts,
        })?;
        let mut cache = preprocessing
            .shape_plans
            .0
            .lock()
            .map_err(|_| ProofDecodeError::ProofShape)?;
        if let Some(plan) = cache
            .plans
            .get(&key)
            .and_then(|entry| entry.shapes.get(&counts))
        {
            let plan = Arc::clone(plan);
            drop(cache);
            check_hit()?;
            Self::check_header(
                preprocessing,
                statement,
                header.log_T,
                header.log_K_ram,
                header.final_pc,
            )?;
            return plan.instantiate(preprocessing, statement, header.final_pc, row);
        }
        let mut checked = prepare()?;
        if let Some(plan) = ShapePlan::compile(&mut checked, cache.len < MAX_CHILDREN)? {
            let shapes = &mut cache
                .plans
                .entry(key)
                .or_insert_with(|| NativePlan {
                    families: checked.families.clone(),
                    shapes: BTreeMap::new(),
                })
                .shapes;
            let _ = shapes.insert(counts, plan);
            cache.len += 1;
        }
        Ok(checked)
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn of_bigint_single(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        (log_T, log_K_ram): (TraceExponent, u8),
        exponents: &[u8],
        final_pc: u64,
        row: &RegistrationDescriptor,
        header: BigintHeader,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let integer = IntegerHeader {
            log_T,
            log_K_ram,
            native: exponents.into(),
            final_pc,
            counts: &header.integer_counts,
        };
        Self::preflight_registered_class_header(
            row,
            preprocessing,
            statement,
            (log_T, log_K_ram),
            exponents,
            RegisteredRecords::Bigint(&header),
            final_pc,
        )?;
        Self::of_capacity_shape(preprocessing, statement, &integer, row, header)
    }

    pub(crate) fn of_capacity_shape(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        integer: &IntegerHeader<'_>,
        row: &RegistrationDescriptor,
        header: BigintHeader,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let counts = ShapeCounts::new(&header)?;
        let cache = match NativeKey::for_header(preprocessing, row, integer) {
            Some(native) => Some((
                preprocessing
                    .shape_plans
                    .0
                    .lock()
                    .map_err(|_| ProofDecodeError::ProofShape)?,
                (native, ShapeRoute::Bigint),
            )),
            None => None,
        };
        // No sibling can follow a completion port. Keeping a new snapshot
        // would force live-count binding to copy the guest's arithmetic plan.
        let retain = cache
            .as_ref()
            .is_some_and(|(shapes, _)| shapes.len < MAX_CHILDREN)
            && !(cfg!(target_os = "zkvm")
                && statement
                    .continuation
                    .as_ref()
                    .is_some_and(|chunk| !chunk.has_output()));
        let cached = cache
            .as_ref()
            .and_then(|(shapes, key)| shapes.plans.get(key));
        let mut native = None;
        let input = if let Some(cached) = cached {
            Self::check_placed_native(preprocessing, statement, integer, row)?;
            if let Some(plan) = cached.shapes.get(&counts) {
                let plan = Arc::clone(plan);
                drop(cache);
                return plan.instantiate(preprocessing, statement, integer.final_pc, row);
            }
            Self::pack_unported_header(
                preprocessing,
                statement,
                integer.final_pc,
                cached.families.clone(),
                Some(row),
            )?
        } else {
            let families = Self::admit_native_records(
                preprocessing,
                statement,
                integer.log_T,
                integer.log_K_ram,
                integer.native,
                integer.final_pc,
                Some(row),
            )?;
            native = retain.then(|| families.clone());
            Self::pack_unported_header(
                preprocessing,
                statement,
                integer.final_pc,
                families,
                Some(row),
            )?
        };
        let mut checked = input
            .0
            .with_key_port_plan(Some(&header))?
            .prepare_bigint_shape(header, BigintSchedule::Plan, row, true)?
            .with_key_port_families()?;
        let plan = ShapePlan::compile(&mut checked, retain)?;
        if let (Some((mut shapes, key)), Some(plan)) = (cache, plan) {
            if let Some(native) = native {
                let _ = shapes.plans.insert(
                    key.clone(),
                    NativePlan {
                        families: native,
                        shapes: BTreeMap::new(),
                    },
                );
            }
            if let Some(native) = shapes.plans.get_mut(&key) {
                let _ = native.shapes.insert(counts, plan);
                shapes.len += 1;
            }
        }
        Ok(checked)
    }
}
