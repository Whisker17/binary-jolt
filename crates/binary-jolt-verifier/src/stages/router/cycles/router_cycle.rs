//! Concrete cycle reductions with shared bit and position opening points.

use crate::proof::DimensionedRelation;
use crate::stages::memory::read::verify::evaluate_output;
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

use binary_jolt_arith::{Configuration, KindSelector, Layout};
use jolt_field::JoltField;
use jolt_protocol_traits::claims::NoChallenges;
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::VerifierError;

pub use crate::claims::router_cycle::{
    RouterCycleBranchInputClaims, RouterCycleBranchOutputClaims, RouterCycleCompareInputClaims,
    RouterCycleCompareOutputClaims, RouterCycleMemoryInputClaims, RouterCycleMemoryOutputClaims,
    RouterCycleShiftInputClaims, RouterCycleShiftOutputClaims, RouterCycleVariantInputClaims,
    RouterCycleVariantOutputClaims,
};
use crate::claims::router_cycle::{
    RouterCycleBranchSymbolic, RouterCycleCompareSymbolic, RouterCycleMemorySymbolic,
    RouterCycleShiftSymbolic, RouterCycleVariantSymbolic,
};
use crate::ids::{
    CommittedPolynomial, DerivedId, FamilyExpr, OpeningId, RelationId, Router, RouterCycleDerived,
    VirtualPolynomial, FAMILY,
};
use crate::points::{self, PointsError};
use crate::public::routes::{self, Factor, SHORT_VARIABLES, VARIANT_ONE_SOURCE};

#[derive(Clone)]
struct CycleGeometry<F: JoltField> {
    r_1: Arc<Vec<F>>,
    x: Arc<Vec<F>>,
    word_weights: [F; 8],
    one_weight: F,
    configuration: Configuration,
}

impl<F: JoltField> CycleGeometry<F> {
    /// Checks the short slots, returning `Dimension` for another width; no trace width is supplied here.
    /// `verify::from_upstream` and `RouterCyclesBatchSumchecks::for_geometry` establish the cycle width before construction.
    fn new(
        layout: &Layout,
        r_1: Arc<Vec<F>>,
        x: Arc<Vec<F>>,
        router: Router,
    ) -> Result<Self, PointsError> {
        if x.len() != SHORT_VARIABLES {
            return Err(PointsError::Dimension {
                expected: SHORT_VARIABLES,
                actual: x.len(),
            });
        }
        let words = routes::word_slots_for(router, layout.configuration());
        let slot = x.get(words.clone()).ok_or(PointsError::Dimension {
            expected: words.end,
            actual: x.len(),
        })?;
        let mut word_weights = [F::zero(); 8];
        let mut one_weight = F::zero();
        match router {
            Router::Variant => {
                for (n, weight) in word_weights.iter_mut().enumerate() {
                    *weight = points::eq_index(slot, n)?;
                }
                one_weight = points::eq_index(
                    x.get(..words.end).ok_or(PointsError::Dimension {
                        expected: words.end,
                        actual: x.len(),
                    })?,
                    VARIANT_ONE_SOURCE,
                )?;
            }
            Router::Memory | Router::Branch => {
                for (n, weight) in word_weights
                    .iter_mut()
                    .take(
                        routes::source_list(router, layout, layout.configuration().zicclsm())
                            .words
                            .len(),
                    )
                    .enumerate()
                {
                    *weight = points::eq_index(slot, n)?;
                }
            }
            Router::Compare => {
                for (n, weight) in word_weights.iter_mut().take(3).enumerate() {
                    *weight = points::eq_index(slot, n)?;
                }
                let bit = x.get(..6).ok_or(PointsError::Dimension {
                    expected: 6,
                    actual: x.len(),
                })?;
                one_weight = points::eq_index(bit, 0)? * points::eq_index(slot, 3)?;
            }
            Router::Shift => {}
        }
        Ok(Self {
            r_1,
            x,
            word_weights,
            one_weight,
            configuration: layout.configuration(),
        })
    }

    fn opening_point(&self, slots: Range<usize>, cycle: &[F]) -> Vec<F> {
        self.x
            .iter()
            .skip(slots.start)
            .take(slots.len())
            .chain(cycle)
            .copied()
            .collect()
    }

    fn factor_point(
        &self,
        router: Router,
        factor: Factor,
        cycle: &[F],
    ) -> Result<Vec<F>, VerifierError> {
        let slots =
            routes::factor_slots_for(router, factor, self.configuration).map_err(Self::error)?;
        Ok(self.opening_point(slots, cycle))
    }

    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived identifiers fail closed as missing claims"
    )]
    fn term(&self, router: Router, id: &DerivedId, cycle: &[F]) -> Result<F, VerifierError> {
        match id {
            DerivedId::RouterCycle(owner, term) if *owner == router => match term {
                RouterCycleDerived::EqCycle => points::eq(&self.r_1, cycle).map_err(Self::error),
                RouterCycleDerived::WordWeight(n) => self
                    .word_weights
                    .get(*n)
                    .copied()
                    .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
                RouterCycleDerived::OneWeight => Ok(self.one_weight),
                RouterCycleDerived::CountWeight(_) => {
                    Err(VerifierError::MissingStageClaimDerived { id: (*id).into() })
                }
            },
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }

    fn error(error: PointsError) -> VerifierError {
        VerifierError::StageClaimSumcheckFailed {
            stage: "RouterCycle".to_owned(),
            reason: error.to_string(),
        }
    }
}

/// Evaluates the output expression built once per instance, deriving each public term once.
macro_rules! cached_expected_output {
    ($inputs:ident, $outputs:ident) => {
        fn cached_output_expression(&self) -> Option<&FamilyExpr<F>> {
            Some(&self.output)
        }
        fn expected_output(
            &self,
            input_points: &$inputs<Vec<F>>,
            output_values: &$outputs<F>,
            output_points: &$outputs<Vec<F>>,
            challenges: &NoChallenges<F>,
        ) -> Result<F, VerifierError> {
            evaluate_output(&self.output, output_values, challenges, |id| {
                self.derive_output_term(id, input_points, output_points, challenges)
            })
        }
    };
}

/// Cycle reduction of the variant router, binding low-variable-first cycle coordinates after its fixed short slots.
/// `new` validates those slots; input values and their restricted points come from batch `router.slots`.
#[derive(Clone)]
pub struct RouterCycleVariant<F: JoltField> {
    symbolic: RouterCycleVariantSymbolic,
    output: FamilyExpr<F>,
    geometry: CycleGeometry<F>,
    count_weights: Option<[F; 2]>,
    advice: bool,
}

impl<F: JoltField> RouterCycleVariant<F> {
    /// Checks the low-variable-first short slots from batch `router.slots` and returns `PointsError` for malformed geometry.
    /// The caller supplies the checked layout and verified batch `spartan.outer` cycle point, whose width checked inputs establish.
    pub fn new(layout: &Layout, r_1: Vec<F>, x: Vec<F>) -> Result<Self, PointsError> {
        Self::new_shared(layout, Arc::new(r_1), Arc::new(x))
    }
    pub(crate) fn new_shared(
        layout: &Layout,
        r_1: Arc<Vec<F>>,
        x: Arc<Vec<F>>,
    ) -> Result<Self, PointsError> {
        let symbolic = Self::symbolic_for(r_1.len(), layout);
        Ok(Self {
            output: symbolic.output_expression(),
            symbolic,
            geometry: CycleGeometry::new(layout, r_1, x, Router::Variant)?,
            count_weights: None,
            advice: false,
        })
    }
    pub(crate) fn set_straddle_presence(&mut self, presence: [bool; 2]) -> Result<(), PointsError> {
        self.count_weights = Some(routes::variant_count_weights(&self.geometry.x)?);
        self.symbolic.straddle = presence;
        self.output = self.symbolic.output_expression();
        Ok(())
    }

    /// Sends `Advice(r_3)`, for a proof in which an advice family has a record.
    pub(in crate::stages::router::cycles) fn set_advice(&mut self) {
        self.advice = true;
    }
    /// Whether the member sends `Advice(r_3)`.
    pub fn sends_advice(&self) -> bool {
        self.advice
    }
    /// The verified batch `spartan.outer` cycle point, low variable first.
    pub fn r_1(&self) -> &[F] {
        &self.geometry.r_1
    }
    /// The low-variable-first short coordinates verified by batch `router.slots`.
    pub fn x(&self) -> &[F] {
        &self.geometry.x
    }
    /// The router's restriction of the verified batch `router.slots` short point.
    /// Returns `PointsError` when that restriction cannot be represented with the required slot geometry.
    pub fn input_points(&self) -> Result<RouterCycleVariantInputClaims<Vec<F>>, PointsError> {
        Ok(RouterCycleVariantInputClaims {
            fold: routes::restriction_for(
                Router::Variant,
                &self.geometry.x,
                self.geometry.configuration,
            )?,
        })
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for RouterCycleVariant<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    cached_expected_output!(
        RouterCycleVariantInputClaims,
        RouterCycleVariantOutputClaims
    );
    type Symbolic = RouterCycleVariantSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &RouterCycleVariantInputClaims<Vec<F>>,
    ) -> Result<RouterCycleVariantOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(CycleGeometry::<F>::error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        Ok(RouterCycleVariantOutputClaims {
            capture: None,
            rs1_value: self.geometry.opening_point(0..6, point),
            rs2_value: self.geometry.opening_point(0..6, point),
            rd_pre_value: self.geometry.opening_point(0..6, point),
            imm: self.geometry.opening_point(0..6, point),
            fall_through_pc: self.geometry.opening_point(0..6, point),
            pc_plus_imm: self.geometry.opening_point(0..6, point),
            pc: self.geometry.opening_point(0..6, point),
            next_pc: self.geometry.opening_point(0..6, point),
            variant_bits: self.geometry.opening_point(
                0..routes::word_slots_for(Router::Variant, self.geometry.configuration).end,
                point,
            ),
            variant: self
                .geometry
                .factor_point(Router::Variant, Factor::Variant, point)?,
            advice: self.advice.then(|| point.to_vec()),
            straddle_load: matches!(self.symbolic.straddle, [true, _]).then(|| point.to_vec()),
            straddle_store: matches!(self.symbolic.straddle, [_, true]).then(|| point.to_vec()),
        })
    }
    fn wire_output_openings(&self) -> BTreeSet<OpeningId> {
        let mut openings = BTreeSet::new();
        for &id in self.output.openings() {
            let _ = openings.insert(id);
        }
        if self.advice {
            let _ = openings.insert(OpeningId::virtual_polynomial(
                VirtualPolynomial::Advice,
                RelationId::RouterCycleVariant,
            ));
        }
        openings
    }
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &RouterCycleVariantInputClaims<Vec<F>>,
        outputs: &RouterCycleVariantOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        if let DerivedId::RouterCycle(Router::Variant, RouterCycleDerived::CountWeight(family)) = id
        {
            return self
                .count_weights
                .as_ref()
                .and_then(|weights| weights.get(*family))
                .copied()
                .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() });
        }
        let cycle = outputs
            .variant
            .get(self.geometry.configuration.selector_bits()..)
            .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() })?;
        self.geometry.term(Router::Variant, id, cycle)
    }
}

/// Cycle reduction of the shift router, binding low-variable-first cycle coordinates after its fixed short slots.
/// `new` validates those slots; input values and their restricted points come from batch `router.slots`.
#[derive(Clone)]
pub struct RouterCycleShift<F: JoltField> {
    symbolic: RouterCycleShiftSymbolic,
    output: FamilyExpr<F>,
    geometry: CycleGeometry<F>,
}

impl<F: JoltField> RouterCycleShift<F> {
    /// Checks the low-variable-first short slots from batch `router.slots` and returns `PointsError` for malformed geometry.
    /// The caller supplies the checked layout and verified batch `spartan.outer` cycle point, whose width checked inputs establish.
    pub fn new(layout: &Layout, r_1: Vec<F>, x: Vec<F>) -> Result<Self, PointsError> {
        Self::new_shared(layout, Arc::new(r_1), Arc::new(x))
    }
    pub(crate) fn new_shared(
        layout: &Layout,
        r_1: Arc<Vec<F>>,
        x: Arc<Vec<F>>,
    ) -> Result<Self, PointsError> {
        let symbolic = Self::symbolic_for(r_1.len(), layout);
        Ok(Self {
            output: symbolic.output_expression(),
            symbolic,
            geometry: CycleGeometry::new(layout, r_1, x, Router::Shift)?,
        })
    }
    /// The verified batch `spartan.outer` cycle point, low variable first.
    pub fn r_1(&self) -> &[F] {
        &self.geometry.r_1
    }
    /// The low-variable-first short coordinates verified by batch `router.slots`.
    pub fn x(&self) -> &[F] {
        &self.geometry.x
    }
    /// The router's restriction of the verified batch `router.slots` short point.
    /// Returns `PointsError` when that restriction cannot be represented with the required slot geometry.
    pub fn input_points(&self) -> Result<RouterCycleShiftInputClaims<Vec<F>>, PointsError> {
        Ok(RouterCycleShiftInputClaims {
            fold: routes::restriction_for(
                Router::Shift,
                &self.geometry.x,
                self.geometry.configuration,
            )?,
        })
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for RouterCycleShift<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    cached_expected_output!(RouterCycleShiftInputClaims, RouterCycleShiftOutputClaims);
    type Symbolic = RouterCycleShiftSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &RouterCycleShiftInputClaims<Vec<F>>,
    ) -> Result<RouterCycleShiftOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(CycleGeometry::<F>::error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        Ok(RouterCycleShiftOutputClaims {
            rs2_value: self.geometry.opening_point(0..6, point),
            shift_kind: self
                .geometry
                .factor_point(Router::Shift, Factor::ShiftKind, point)?,
            pos_ra_0: self
                .geometry
                .factor_point(Router::Shift, Factor::Pos(0), point)?,
            pos_ra_1: self
                .geometry
                .factor_point(Router::Shift, Factor::Pos(1), point)?,
        })
    }
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &RouterCycleShiftInputClaims<Vec<F>>,
        outputs: &RouterCycleShiftOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        let cycle = outputs
            .shift_kind
            .get(KindSelector::Shift.bits()..)
            .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() })?;
        self.geometry.term(Router::Shift, id, cycle)
    }
    fn aliased_output_openings() -> Vec<(OpeningId, OpeningId)> {
        vec![(
            OpeningId::virtual_polynomial(
                VirtualPolynomial::Rs2Value,
                RelationId::RouterCycleShift,
            ),
            OpeningId::virtual_polynomial(
                VirtualPolynomial::Rs2Value,
                RelationId::RouterCycleVariant,
            ),
        )]
    }
}

/// Cycle reduction of the memory router, binding low-variable-first cycle coordinates after its fixed short slots.
/// `new` validates those slots; input values and their restricted points come from batch `router.slots`.
#[derive(Clone)]
pub struct RouterCycleMemory<F: JoltField> {
    symbolic: RouterCycleMemorySymbolic,
    output: FamilyExpr<F>,
    geometry: CycleGeometry<F>,
}

impl<F: JoltField> RouterCycleMemory<F> {
    /// Checks the low-variable-first short slots from batch `router.slots` and returns `PointsError` for malformed geometry.
    /// The caller supplies the checked layout and verified batch `spartan.outer` cycle point, whose width checked inputs establish.
    pub fn new(layout: &Layout, r_1: Vec<F>, x: Vec<F>) -> Result<Self, PointsError> {
        Self::new_shared(layout, Arc::new(r_1), Arc::new(x))
    }
    pub(crate) fn new_shared(
        layout: &Layout,
        r_1: Arc<Vec<F>>,
        x: Arc<Vec<F>>,
    ) -> Result<Self, PointsError> {
        let symbolic = Self::symbolic_for(r_1.len(), layout);
        Ok(Self {
            output: symbolic.output_expression(),
            symbolic,
            geometry: CycleGeometry::new(layout, r_1, x, Router::Memory)?,
        })
    }
    /// The verified batch `spartan.outer` cycle point, low variable first.
    pub fn r_1(&self) -> &[F] {
        &self.geometry.r_1
    }
    /// The low-variable-first short coordinates verified by batch `router.slots`.
    pub fn x(&self) -> &[F] {
        &self.geometry.x
    }
    pub(crate) fn set_straddle_load(&mut self) {
        self.symbolic.straddle_load = true;
        self.output = self.symbolic.output_expression();
    }

    /// Whether Memory owns `Inc(r_bit, r_3)` for an occupied straddle load.
    pub fn sends_inc(&self) -> bool {
        self.symbolic.straddle_load
    }
    /// The router's restriction of the verified batch `router.slots` short point.
    /// Returns `PointsError` when that restriction cannot be represented with the required slot geometry.
    pub fn input_points(&self) -> Result<RouterCycleMemoryInputClaims<Vec<F>>, PointsError> {
        Ok(RouterCycleMemoryInputClaims {
            fold: routes::restriction_for(
                Router::Memory,
                &self.geometry.x,
                self.geometry.configuration,
            )?,
        })
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for RouterCycleMemory<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    cached_expected_output!(RouterCycleMemoryInputClaims, RouterCycleMemoryOutputClaims);
    type Symbolic = RouterCycleMemorySymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &RouterCycleMemoryInputClaims<Vec<F>>,
    ) -> Result<RouterCycleMemoryOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(CycleGeometry::<F>::error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        Ok(RouterCycleMemoryOutputClaims {
            ram_read_value: self.geometry.opening_point(0..6, point),
            rd_pre_value: self.geometry.opening_point(0..6, point),
            inc: (self.geometry.configuration.zicclsm())
                .then(|| self.geometry.opening_point(0..6, point)),
            access_kind: self
                .geometry
                .factor_point(Router::Memory, Factor::AccessKind, point)?,
            pos_ra_0: self
                .geometry
                .factor_point(Router::Memory, Factor::Pos(0), point)?,
        })
    }
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &RouterCycleMemoryInputClaims<Vec<F>>,
        outputs: &RouterCycleMemoryOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        let cycle = outputs
            .access_kind
            .get(KindSelector::Access.bits()..)
            .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() })?;
        self.geometry.term(Router::Memory, id, cycle)
    }
    fn aliased_output_openings() -> Vec<(OpeningId, OpeningId)> {
        vec![
            (
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::RdPreValue,
                    RelationId::RouterCycleMemory,
                ),
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::RdPreValue,
                    RelationId::RouterCycleVariant,
                ),
            ),
            (
                OpeningId::committed(CommittedPolynomial::PosRa0, RelationId::RouterCycleMemory),
                OpeningId::committed(CommittedPolynomial::PosRa0, RelationId::RouterCycleShift),
            ),
        ]
    }
}

/// Cycle reduction of the compare router, binding low-variable-first cycle coordinates after its fixed short slots.
/// `new` validates those slots; input values and their restricted points come from batch `router.slots`.
#[derive(Clone)]
pub struct RouterCycleCompare<F: JoltField> {
    symbolic: RouterCycleCompareSymbolic,
    output: FamilyExpr<F>,
    geometry: CycleGeometry<F>,
}

impl<F: JoltField> RouterCycleCompare<F> {
    /// Checks the low-variable-first short slots from batch `router.slots` and returns `PointsError` for malformed geometry.
    /// The caller supplies the checked layout and verified batch `spartan.outer` cycle point, whose width checked inputs establish.
    pub fn new(layout: &Layout, r_1: Vec<F>, x: Vec<F>) -> Result<Self, PointsError> {
        Self::new_shared(layout, Arc::new(r_1), Arc::new(x))
    }
    pub(crate) fn new_shared(
        layout: &Layout,
        r_1: Arc<Vec<F>>,
        x: Arc<Vec<F>>,
    ) -> Result<Self, PointsError> {
        let symbolic = Self::symbolic_for(r_1.len(), layout);
        Ok(Self {
            output: symbolic.output_expression(),
            symbolic,
            geometry: CycleGeometry::new(layout, r_1, x, Router::Compare)?,
        })
    }
    /// The verified batch `spartan.outer` cycle point, low variable first.
    pub fn r_1(&self) -> &[F] {
        &self.geometry.r_1
    }
    /// The low-variable-first short coordinates verified by batch `router.slots`.
    pub fn x(&self) -> &[F] {
        &self.geometry.x
    }
    /// The router's restriction of the verified batch `router.slots` short point.
    /// Returns `PointsError` when that restriction cannot be represented with the required slot geometry.
    pub fn input_points(&self) -> Result<RouterCycleCompareInputClaims<Vec<F>>, PointsError> {
        Ok(RouterCycleCompareInputClaims {
            fold: routes::restriction_for(
                Router::Compare,
                &self.geometry.x,
                self.geometry.configuration,
            )?,
        })
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for RouterCycleCompare<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    cached_expected_output!(
        RouterCycleCompareInputClaims,
        RouterCycleCompareOutputClaims
    );
    type Symbolic = RouterCycleCompareSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &RouterCycleCompareInputClaims<Vec<F>>,
    ) -> Result<RouterCycleCompareOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(CycleGeometry::<F>::error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        Ok(RouterCycleCompareOutputClaims {
            rs1_value: self.geometry.opening_point(0..6, point),
            rs2_value: self.geometry.opening_point(0..6, point),
            imm: self.geometry.opening_point(0..6, point),
            key_kind: self
                .geometry
                .factor_point(Router::Compare, Factor::KeyKind, point)?,
            pos_ra_0: self
                .geometry
                .factor_point(Router::Compare, Factor::Pos(0), point)?,
            pos_ra_1: self
                .geometry
                .factor_point(Router::Compare, Factor::Pos(1), point)?,
        })
    }
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &RouterCycleCompareInputClaims<Vec<F>>,
        outputs: &RouterCycleCompareOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        let cycle = outputs
            .key_kind
            .get(KindSelector::Key.bits()..)
            .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() })?;
        self.geometry.term(Router::Compare, id, cycle)
    }
    fn aliased_output_openings() -> Vec<(OpeningId, OpeningId)> {
        vec![
            (
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::Rs1Value,
                    RelationId::RouterCycleCompare,
                ),
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::Rs1Value,
                    RelationId::RouterCycleVariant,
                ),
            ),
            (
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::Rs2Value,
                    RelationId::RouterCycleCompare,
                ),
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::Rs2Value,
                    RelationId::RouterCycleVariant,
                ),
            ),
            (
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::Imm,
                    RelationId::RouterCycleCompare,
                ),
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::Imm,
                    RelationId::RouterCycleVariant,
                ),
            ),
            (
                OpeningId::committed(CommittedPolynomial::PosRa0, RelationId::RouterCycleCompare),
                OpeningId::committed(CommittedPolynomial::PosRa0, RelationId::RouterCycleShift),
            ),
            (
                OpeningId::committed(CommittedPolynomial::PosRa1, RelationId::RouterCycleCompare),
                OpeningId::committed(CommittedPolynomial::PosRa1, RelationId::RouterCycleShift),
            ),
        ]
    }
}

/// Cycle reduction of the branch router, binding low-variable-first cycle coordinates after its fixed short slots.
/// `new` validates those slots; input values and their restricted points come from batch `router.slots`.
#[derive(Clone)]
pub struct RouterCycleBranch<F: JoltField> {
    symbolic: RouterCycleBranchSymbolic,
    output: FamilyExpr<F>,
    geometry: CycleGeometry<F>,
}

impl<F: JoltField> RouterCycleBranch<F> {
    /// Checks the low-variable-first short slots from batch `router.slots` and returns `PointsError` for malformed geometry.
    /// The caller supplies the checked layout and verified batch `spartan.outer` cycle point, whose width checked inputs establish.
    pub fn new(layout: &Layout, r_1: Vec<F>, x: Vec<F>) -> Result<Self, PointsError> {
        Self::new_shared(layout, Arc::new(r_1), Arc::new(x))
    }
    pub(crate) fn new_shared(
        layout: &Layout,
        r_1: Arc<Vec<F>>,
        x: Arc<Vec<F>>,
    ) -> Result<Self, PointsError> {
        let symbolic = Self::symbolic_for(r_1.len(), layout);
        Ok(Self {
            output: symbolic.output_expression(),
            symbolic,
            geometry: CycleGeometry::new(layout, r_1, x, Router::Branch)?,
        })
    }
    /// The verified batch `spartan.outer` cycle point, low variable first.
    pub fn r_1(&self) -> &[F] {
        &self.geometry.r_1
    }
    /// The low-variable-first short coordinates verified by batch `router.slots`.
    pub fn x(&self) -> &[F] {
        &self.geometry.x
    }
    /// The router's restriction of the verified batch `router.slots` short point.
    /// Returns `PointsError` when that restriction cannot be represented with the required slot geometry.
    pub fn input_points(&self) -> Result<RouterCycleBranchInputClaims<Vec<F>>, PointsError> {
        Ok(RouterCycleBranchInputClaims {
            fold: routes::restriction_for(
                Router::Branch,
                &self.geometry.x,
                self.geometry.configuration,
            )?,
        })
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for RouterCycleBranch<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    cached_expected_output!(RouterCycleBranchInputClaims, RouterCycleBranchOutputClaims);
    type Symbolic = RouterCycleBranchSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &RouterCycleBranchInputClaims<Vec<F>>,
    ) -> Result<RouterCycleBranchOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(CycleGeometry::<F>::error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        Ok(RouterCycleBranchOutputClaims {
            exit: self.geometry.configuration.ap().then(|| point.to_vec()),
            fall_through_pc: self.geometry.opening_point(0..6, point),
            pc_plus_imm: self.geometry.opening_point(0..6, point),
            branch: self
                .geometry
                .factor_point(Router::Branch, Factor::Branch, point)?,
            should_branch: self.geometry.factor_point(
                Router::Branch,
                Factor::ShouldBranch,
                point,
            )?,
        })
    }
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &RouterCycleBranchInputClaims<Vec<F>>,
        outputs: &RouterCycleBranchOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        let cycle = outputs
            .branch
            .get(KindSelector::Branch.bits()..)
            .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() })?;
        self.geometry.term(Router::Branch, id, cycle)
    }
    fn aliased_output_openings() -> Vec<(OpeningId, OpeningId)> {
        vec![
            (
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::FallThroughPC,
                    RelationId::RouterCycleBranch,
                ),
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::FallThroughPC,
                    RelationId::RouterCycleVariant,
                ),
            ),
            (
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::PCPlusImm,
                    RelationId::RouterCycleBranch,
                ),
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::PCPlusImm,
                    RelationId::RouterCycleVariant,
                ),
            ),
        ]
    }
}

impl<F: JoltField> DimensionedRelation<F> for RouterCycleVariant<F> {
    type Dimensions = usize;

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RouterCycleVariantSymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, _layout: &Layout) -> Self::Dimensions {
        log_T
    }
}

impl<F: JoltField> DimensionedRelation<F> for RouterCycleShift<F> {
    type Dimensions = usize;

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RouterCycleShiftSymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, _layout: &Layout) -> Self::Dimensions {
        log_T
    }
}

impl<F: JoltField> DimensionedRelation<F> for RouterCycleMemory<F> {
    type Dimensions = (usize, Configuration);

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RouterCycleMemorySymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, layout: &Layout) -> Self::Dimensions {
        (log_T, layout.configuration())
    }
}

impl<F: JoltField> DimensionedRelation<F> for RouterCycleCompare<F> {
    type Dimensions = usize;

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RouterCycleCompareSymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, _layout: &Layout) -> Self::Dimensions {
        log_T
    }
}

impl<F: JoltField> DimensionedRelation<F> for RouterCycleBranch<F> {
    type Dimensions = (usize, Configuration);

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RouterCycleBranchSymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, layout: &Layout) -> Self::Dimensions {
        (log_T, layout.configuration())
    }
}
