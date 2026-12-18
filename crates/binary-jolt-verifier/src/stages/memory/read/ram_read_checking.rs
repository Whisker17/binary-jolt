//! Concrete ram read checking with address variables before cycles.
use super::ports::{RamPortPlan, RamReadPorts};
use super::verify::{check_read_points, evaluate_output, term_error};
use crate::claims::ram::read_checking::RamReadCheckingSymbolic;
pub use crate::claims::ram::read_checking::{
    RamReadCheckingChallenges, RamReadCheckingInputClaims, RamReadCheckingOutputClaims,
};
use crate::ids::{DerivedId, ReadCheckingDerived, FAMILY};
use crate::points::{self, PointsError};
use crate::proof::DimensionedRelation;
use binary_jolt_arith::Layout;
use jolt_field::JoltField;
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::VerifierError;
use std::{ops::Range, sync::Arc};

/// Read checking over low-variable-first RAM addresses followed by cycles, at the shared batch `router.slots` bit point.
/// The read claims and their bit-then-cycle points must come from batch `router.cycles`.
#[derive(Clone)]
pub struct RamReadChecking<F: JoltField> {
    symbolic: RamReadCheckingSymbolic,
    r_bit: Arc<Vec<F>>,
    r_3: Arc<Vec<F>>,
    a: usize,
    protection: Option<(Arc<[Range<u64>]>, F)>,
    ports: RamReadPorts<F>,
}

impl<F: JoltField> RamReadChecking<F> {
    /// Establishes six bit coordinates and a nonempty cycle point bounded by `LOG_T_MAX`, returning `PointsError` on mismatch.
    /// The layout must admit the configuration's minimum RAM address width, which this constructor checks.
    pub fn new(layout: &Layout, r_bit: Vec<F>, r_3: Vec<F>) -> Result<Self, PointsError> {
        Self::new_shared(
            layout,
            Arc::new(r_bit),
            Arc::new(r_3),
            RamPortPlan::default(),
        )
    }

    /// Enforces `new`'s point bounds while sharing coordinates with the other batch `memory.read` members.
    pub(crate) fn new_shared(
        layout: &Layout,
        r_bit: Arc<Vec<F>>,
        r_3: Arc<Vec<F>>,
        ports: RamPortPlan,
    ) -> Result<Self, PointsError> {
        check_read_points(&r_bit, &r_3)?;
        let a = layout.log_K_ram();
        if a < layout.configuration().min_log_ram() {
            return Err(PointsError::Dimension {
                expected: layout.configuration().min_log_ram(),
                actual: a,
            });
        }
        let fields = ports.fields(false);
        let symbolic = Self::symbolic_for(r_3.len(), layout)
            .with_port_counts(fields.ra(), fields.read_writers);
        Ok(Self {
            symbolic,
            r_bit,
            r_3,
            a,
            protection: None,
            ports: RamReadPorts::new(ports),
        })
    }
    pub fn a(&self) -> usize {
        self.a
    }

    /// Selects the v8 protected read-value semantics. The caller supplies the
    /// checked, merged protected-word intervals and the post-input coefficient.
    /// The read endpoint then represents Z; RAM state remains unmodified.
    /// Each writing port family then enters through its `WA_P` at `r_4`.
    pub fn with_protection(mut self, intervals: Arc<[Range<u64>]>, gamma: F) -> Self {
        self.set_protection(intervals, gamma);
        self
    }

    pub(super) fn set_protection(&mut self, intervals: Arc<[Range<u64>]>, gamma: F) {
        let fields = self.ports.plan().fields(true);
        self.symbolic = self
            .symbolic
            .clone()
            .with_port_counts(fields.ra(), fields.read_writers);
        self.protection = Some((intervals, gamma));
    }

    /// The port plan fixed at construction and its drawn terms.
    pub fn ports(&self) -> &RamReadPorts<F> {
        &self.ports
    }

    pub fn ports_mut(&mut self) -> &mut RamReadPorts<F> {
        &mut self.ports
    }

    pub fn protection(&self) -> Option<(&[Range<u64>], F)> {
        self.protection
            .as_ref()
            .map(|(ranges, gamma)| (ranges.as_ref(), *gamma))
    }

    /// The six low-variable-first bit coordinates verified by batch `router.slots`.
    pub fn r_bit(&self) -> &[F] {
        &self.r_bit
    }
    /// The low-variable-first cycle coordinates verified by batch `router.cycles`.
    pub fn r_3(&self) -> &[F] {
        &self.r_3
    }
    /// Consumed read points in six-bit-then-cycle order, low variable first in each part.
    pub fn input_points(&self) -> RamReadCheckingInputClaims<Vec<F>> {
        let point: Vec<_> = self.r_bit.iter().chain(self.r_3.iter()).copied().collect();
        RamReadCheckingInputClaims {
            ram_read_value: point,
        }
    }
}
impl<F: JoltField> ConcreteSumcheck<F> for RamReadChecking<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    type Symbolic = RamReadCheckingSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &RamReadCheckingInputClaims<Vec<F>>,
    ) -> Result<RamReadCheckingOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        let address = point.get(..self.a).ok_or_else(|| {
            term_error(PointsError::Dimension {
                expected: self.a,
                actual: point.len(),
            })
        })?;
        let cycle = point.get(self.a..).ok_or_else(|| {
            term_error(PointsError::Dimension {
                expected: self.a,
                actual: point.len(),
            })
        })?;
        let ram_val: Vec<F> = address
            .iter()
            .chain(self.r_bit.iter())
            .chain(cycle)
            .copied()
            .collect();
        let plan = self.ports.plan();
        let writers = if self.protection.is_some() {
            plan.writers().count()
        } else {
            0
        };
        Ok(RamReadCheckingOutputClaims {
            ram_ra: point.to_vec(),
            port_ra: vec![point.to_vec(); plan.accessors().count()],
            port_wa: vec![ram_val.clone(); writers],
            ram_val,
        })
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_input_term(
        &self,
        id: &DerivedId,
        _challenges: &RamReadCheckingChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::RamReadChecking(ReadCheckingDerived::PortTargets) => {
                Ok(self.ports.targets())
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &RamReadCheckingInputClaims<Vec<F>>,
        outputs: &RamReadCheckingOutputClaims<Vec<F>>,
        _challenges: &RamReadCheckingChallenges<F>,
    ) -> Result<F, VerifierError> {
        if *id == DerivedId::RamReadChecking(ReadCheckingDerived::PortProtect) {
            let a_ram = outputs.ram_ra.get(..self.a).ok_or_else(|| {
                term_error(PointsError::Dimension {
                    expected: self.a,
                    actual: outputs.ram_ra.len(),
                })
            })?;
            let protection = self
                .protection()
                .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() })?;
            return self.ports.protect(protection, a_ram);
        }
        match id {
            DerivedId::RamReadChecking(ReadCheckingDerived::EqCycle) => {
                let point = outputs.ram_ra.get(self.a..).ok_or_else(|| {
                    term_error(PointsError::Dimension {
                        expected: self.rounds(),
                        actual: outputs.ram_ra.len(),
                    })
                })?;
                points::eq(&self.r_3, point).map_err(term_error)
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
    fn expected_output(
        &self,
        inputs: &RamReadCheckingInputClaims<Vec<F>>,
        values: &RamReadCheckingOutputClaims<F>,
        outputs: &RamReadCheckingOutputClaims<Vec<F>>,
        challenges: &RamReadCheckingChallenges<F>,
    ) -> Result<F, VerifierError> {
        evaluate_output(
            &self.symbolic.output_expression(),
            values,
            challenges,
            |id| self.derive_output_term(id, inputs, outputs, challenges),
        )
    }
}

impl<F: JoltField> DimensionedRelation<F> for RamReadChecking<F> {
    type Dimensions = (usize, usize);

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RamReadCheckingSymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, layout: &Layout) -> Self::Dimensions {
        (layout.log_K_ram(), log_T)
    }
}
