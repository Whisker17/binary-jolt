//! The pending gather claim hosted in batch `router.cycles`:
//!
//! `c_gather = α Σ_t Σ_j W_j(t, r_bit) S_j(t, r_bit)`,
//!
//! of cycle degree two, below the native maximum of five. It ends at the
//! native `r_3`, where `S_j(r_3, r_bit)` is the batch's own output for source
//! `j`, or its formula over column reads the prover sends
//! ([`super::reads`]), and the prover supplies each pushed weight
//! `W_j(r_3, r_bit)`. The member's outputs are the weights, then the reads.

use super::claims::{
    MixedClaim, NativeSourceClaim, PendingCycleClaim, SourceGather, SourceId, SourceShape,
};
use super::failure;
use super::reads::ReadPlan;
use super::verify::register_claim;
use super::weights::{Omega, SourceBudgets, TableBits, TermBudget};
use crate::proof::RouterCycleValues;
use crate::stages::hosted::HostedMember;
use crate::stages::reduce::cycles::family::TensorClaim;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

pub(super) const SOURCE_COUNT: usize = SourceId::RdPreHi.code() as usize + 1;

/// Map stable source codes to positions in a possibly sparse wire or column list.
#[derive(Default)]
pub struct SourceIndex([Option<usize>; SOURCE_COUNT]);

impl SourceIndex {
    pub fn new(sources: impl IntoIterator<Item = SourceId>) -> Result<Self, VerifierError> {
        let mut index = Self::default();
        for (position, source) in sources.into_iter().enumerate() {
            if index.intern(source, position)? != position {
                return Err(failure("duplicate bridge source"));
            }
        }
        Ok(index)
    }

    /// Remember the first position even when a later wire repeats a source.
    pub fn intern(&mut self, source: SourceId, position: usize) -> Result<usize, VerifierError> {
        let slot = self
            .0
            .get_mut(source.code() as usize)
            .ok_or_else(|| failure("unknown bridge source"))?;
        Ok(*slot.get_or_insert(position))
    }

    pub fn lookup(&self, source: SourceId) -> Option<usize> {
        self.0.get(source.code() as usize).copied().flatten()
    }

    pub fn slot(&self, source: SourceId) -> Result<usize, VerifierError> {
        self.lookup(source)
            .ok_or_else(|| failure("missing bridge source"))
    }
}

impl SourceGather {
    pub(super) fn allocate(budgets: &[(SourceId, TermBudget)]) -> Result<Vec<Self>, VerifierError> {
        let mut gathers = Vec::with_capacity(budgets.len());
        for &(source, budget) in budgets {
            let terms = budget
                .total()
                .ok_or_else(|| failure("gather size overflow"))?;
            gathers.push(Self {
                source,
                omega: Omega::with_capacity(terms),
                value: F128::default(),
            });
        }
        Ok(gathers)
    }
}

impl MixedClaim {
    /// Batch a family's fixed trace parts on one record domain. Send the
    /// returned tensor claims to the family's reduction in the same order.
    pub fn register(
        claims: Vec<Self>,
        log_records: usize,
        transcript: &mut impl FieldTranscript<F128>,
    ) -> Result<(Vec<SourceGather>, Vec<TensorClaim>), VerifierError> {
        Self::register_with(claims, log_records, || super::draw(transcript))
    }

    pub(super) fn register_with(
        claims: Vec<Self>,
        log_records: usize,
        mut coefficient: impl FnMut() -> Result<F128, VerifierError>,
    ) -> Result<(Vec<SourceGather>, Vec<TensorClaim>), VerifierError> {
        let mut budgets = SourceBudgets::default();
        for claim in &claims {
            if claim.trace.is_empty() {
                return Err(failure("mixed claim has no trace term"));
            }
            for (source, omega) in &claim.trace {
                let bits = match source.shape() {
                    SourceShape::Word => TableBits::Word,
                    SourceShape::Scalar => TableBits::Scalar,
                };
                if omega
                    .table_tensors()
                    .iter()
                    .any(|tensor| tensor.bits() != bits || !tensor.fits(log_records))
                {
                    return Err(failure(
                        "mixed claim weight disagrees with its source or domain",
                    ));
                }
                budgets.charge(*source, omega.term_count())?;
            }
        }
        let mut gathers = SourceGather::allocate(&budgets.entries())?;
        let index = SourceIndex::new(gathers.iter().map(|g| g.source))?;
        let mut committed = Vec::new();
        for claim in claims {
            register_claim(
                &mut gathers,
                &index,
                claim.trace.iter().map(|(source, omega)| (*source, omega)),
                claim.trace_value,
                None,
                coefficient()?,
            )?;
            committed.extend(claim.committed);
        }
        Ok((gathers, committed))
    }
}

/// A weight times a source, both multilinear in each cycle coordinate.
pub const CYCLE_DEGREE: usize = 2;

/// The verifier's `router.cycles` gather member.
pub(crate) struct CycleGather {
    degrees: Vec<usize>,
    residual: F128,
    alphas: Vec<F128>,
    /// The pushed weights, one per source, then the column reads.
    outputs: Vec<F128>,
    sources: Vec<NativeSourceClaim>,
}

impl CycleGather {
    /// Pairs each registered source with its native claim, by source
    /// identity, and with the proof's pushed weight; `reads` are the
    /// proof's column reads in `plan` order.
    pub fn new(
        log_T: usize,
        pending: &PendingCycleClaim,
        gathers: &[SourceGather],
        values: &RouterCycleValues,
        (weights, reads, plan): (&[F128], &[F128], &ReadPlan),
    ) -> Result<Self, VerifierError> {
        Self::with_reflected(
            log_T,
            pending,
            gathers,
            values,
            (weights, reads, plan),
            None,
        )
    }

    pub fn with_reflected(
        log_T: usize,
        pending: &PendingCycleClaim,
        gathers: &[SourceGather],
        values: &RouterCycleValues,
        (weights, reads, plan): (&[F128], &[F128], &ReadPlan),
        high: Option<[F128; 3]>,
    ) -> Result<Self, VerifierError> {
        if weights.len() != gathers.len() || pending.alphas.len() != gathers.len() {
            return Err(failure("one pushed weight per registered source"));
        }
        if reads.len() != plan.len() {
            return Err(failure("one value per column read"));
        }
        let sources = gathers
            .iter()
            .enumerate()
            .map(|(index, gather)| {
                gather.source.native_claim_with_high(
                    values,
                    plan.of(index, reads)?,
                    &pending.r_bit,
                    high,
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            degrees: vec![CYCLE_DEGREE; log_T],
            residual: pending.residual,
            alphas: pending.alphas.clone(),
            outputs: weights
                .iter()
                .chain(reads)
                .copied()
                .chain(high.into_iter().flatten())
                .collect(),
            sources,
        })
    }

    fn weights(&self) -> &[F128] {
        self.outputs.get(..self.sources.len()).unwrap_or_default()
    }
}

impl HostedMember for CycleGather {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.residual
    }

    fn output_claims(&self) -> &[F128] {
        &self.outputs
    }

    /// `α Σ_j W_j(r_3, r_bit) S_j(r_3, r_bit)`. The caller checks that the
    /// member's endpoint is the native `r_3` its sources were read at.
    fn expected_final_claim(&self, _point: &[F128]) -> Result<F128, VerifierError> {
        Ok(self
            .alphas
            .iter()
            .zip(self.weights())
            .zip(&self.sources)
            .map(|((&alpha, &weight), source)| alpha * weight * source.value)
            .sum())
    }
}
