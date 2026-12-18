//! Native Keccak and BitZ grinding outside the hosted rounds, including the
//! real auxiliary opening.

#[cfg(any(test, feature = "test-utils"))]
use binary_jolt_verifier::bitz::prime;
use binary_jolt_verifier::bitz::{
    auxiliary::AuxSource,
    exponent::batch::{Batch, GrindSite},
    leaves,
    plan::{BitzPlan, Levels, PrimeSource},
    prepared::PreparedInteger,
};
#[cfg(test)]
use binary_jolt_verifier::bitz::{prepared::PinnedArithmetic, sparse::SparseGeometry};
use binary_jolt_verifier::chains::Chains;
use binary_jolt_verifier::error::ProofDecodeError;
use binary_jolt_verifier::grinding::policy::GrindingClass;
use binary_jolt_verifier::grinding::{
    phase_bits, BitzSite, GrindBits, KeccakPhase, PhaseTable, RowSite,
};
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::whir::{
    error::WhirPhase,
    params::{OpeningSite, Schedule},
};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::{statement::CheckedInputs, whir::WhirBits};

/// Transcript sites outside the native hosted round schedule. Repeated equal
/// difficulties at one site have an explicit multiplicity in [`Event::count`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    Keccak(KeccakPhase),
    PrimeProjection,
    FqJoint,
    FqOuter,
    FqLambda,
    FqInner,
    ExponentColumn,
    ExponentSlot,
    ExponentRound {
        /// GKR layer, numbered from the batched roots.
        layer: usize,
    },
    ExponentChild {
        layer: usize,
    },
    /// A sumcheck round that a BitZ layer shares with a Keccak layer.
    TickRound {
        layer: usize,
        round: usize,
    },
    EquationCombination,
    SparsePrologue,
    Membership,
    Gather,
    RecordCoefficients,
    PointerCertificate,
    AuxiliaryCommitSamples,
    AuxiliarySamples {
        level: usize,
    },
    AuxiliaryBridge,
    AuxiliaryFold {
        level: usize,
    },
    AuxiliaryQueries {
        level: usize,
    },
    AuxiliaryBatch {
        level: usize,
    },
    AuxiliaryClosing,
}

impl Site {
    /// Only prime and auxiliary-opening sites trade difficulty for other work.
    pub fn grinding_class(self) -> Option<GrindingClass> {
        match self {
            Self::PrimeProjection
            | Self::FqJoint
            | Self::FqOuter
            | Self::FqLambda
            | Self::FqInner => Some(GrindingClass::BitzPrime),
            Self::AuxiliaryCommitSamples
            | Self::AuxiliarySamples { .. }
            | Self::AuxiliaryBridge
            | Self::AuxiliaryFold { .. }
            | Self::AuxiliaryQueries { .. }
            | Self::AuxiliaryBatch { .. }
            | Self::AuxiliaryClosing => Some(GrindingClass::Default),
            Self::Keccak(_)
            | Self::ExponentColumn
            | Self::ExponentSlot
            | Self::ExponentRound { .. }
            | Self::ExponentChild { .. }
            | Self::TickRound { .. }
            | Self::EquationCombination
            | Self::SparsePrologue
            | Self::Membership
            | Self::Gather
            | Self::RecordCoefficients
            | Self::PointerCertificate => None,
        }
    }
}

/// One public site. `bits == 0` performs no hash search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub site: Site,
    pub bits: u32,
    pub count: usize,
}

impl Event {
    pub fn expected_hashes(self) -> Result<u128, ProofDecodeError> {
        if self.bits == 0 {
            return Ok(0);
        }
        let bits = GrindBits::new(self.bits)
            .ok_or(ProofDecodeError::GrindingDifficulty { bits: self.bits })?;
        if self
            .site
            .grinding_class()
            .is_some_and(|class| self.bits > class.maximum())
        {
            return Err(ProofDecodeError::GrindingDifficulty { bits: self.bits });
        }
        Ok((self.count as u128) << bits.get())
    }
}

/// Pre-q inventory. P4 uses q0 for a fixed prime and the interval's lower
/// bound for a sampled prime, bounding the work of every admitted q.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Inventory {
    events: Vec<Event>,
}

impl Inventory {
    /// Keccak and integer sites for this admitted descriptor.
    pub fn for_descriptor(descriptor: &FamilyDescriptor) -> Result<Option<Self>, ProofDecodeError> {
        let prepared = PreparedInteger::for_record_census(descriptor)?;
        let prepared = prepared.as_ref();
        let arithmetic = descriptor.record_arithmetic(prepared);
        if arithmetic.is_none() && descriptor.has_bigint_records() {
            return Err(ProofDecodeError::ProofShape);
        }
        if prepared.is_none() && arithmetic.is_none() && descriptor.keccak_ports().is_empty() {
            return Ok(None);
        }
        Self::for_prepared(descriptor, prepared, None).map(Some)
    }

    /// Ground the arithmetic inventory in the admitted plan and the verifier's live modulus.
    #[cfg(feature = "test-utils")]
    pub(crate) fn for_replay(
        checked: &CheckedInputs<'_, WhirBits>,
        q: Option<u128>,
    ) -> Result<Self, ProofDecodeError> {
        if let Some(plan) = checked.bigint_plan() {
            let prologue_loss = checked
                .bigint_sparse_prologue_loss()
                .ok_or(ProofDecodeError::ProofShape)?;
            let bits = prime::projection_bits(plan.schedule.prime)
                .map_err(|_| ProofDecodeError::ProofShape)?
                .map_or(0, |bits| u32::from(bits.get()));
            let mut inventory = Self::default();
            inventory.arithmetic_parts(
                plan,
                checked.chains()?,
                bits,
                prologue_loss,
                checked.bigint_auxiliary(),
                q,
            )?;
            return Ok(inventory);
        }
        if checked.layout().configuration().m() {
            let prepared = checked
                .prepared_integer()
                .map_err(|_| ProofDecodeError::ProofShape)?;
            Self::for_prepared(checked.families(), Some(prepared), q)
        } else {
            Ok(Self::default())
        }
    }

    fn for_prepared(
        descriptor: &FamilyDescriptor,
        prepared: Option<&PreparedInteger>,
        q: Option<u128>,
    ) -> Result<Self, ProofDecodeError> {
        let arithmetic = descriptor.record_arithmetic(prepared);
        let mut inventory = Self::default();
        if let Some(arithmetic) = arithmetic {
            let plan = arithmetic.plan();
            inventory.arithmetic_parts(
                plan,
                Chains::of_families(Some(&plan.schedule.levels), descriptor)?,
                arithmetic.prime_nonce_bits(),
                arithmetic.sparse_prologue_loss(),
                arithmetic.auxiliary(),
                q,
            )?;
        }
        for row in PhaseTable::record_rows_for_prepared(descriptor, prepared)? {
            let (site, bits, executions) = match row.site {
                RowSite::Keccak(phase) => (
                    Site::Keccak(phase),
                    row.realize(None)?.applied_bits,
                    row.executions,
                ),
                RowSite::Bitz(BitzSite::Membership) => (
                    Site::Membership,
                    row.realize(None)?.applied_bits,
                    row.executions,
                ),
                RowSite::Bitz(BitzSite::PointerCertificate) => (
                    Site::PointerCertificate,
                    row.realize(None)?.applied_bits,
                    row.executions,
                ),
                RowSite::Bitz(BitzSite::TickRound { layer, round }) => (
                    Site::TickRound { layer, round },
                    row.realize(None)?.applied_bits,
                    row.executions,
                ),
                RowSite::Bitz(_) => continue,
            };
            inventory.push(site, bits, executions)?;
            if let Some(integer) =
                prepared.filter(|integer| site == Site::Membership && integer.record_draws() > 1)
            {
                inventory.push(Site::Gather, 0, integer.gather_draws())?;
                inventory.push(Site::RecordCoefficients, 0, integer.record_draws())?;
            }
        }
        Ok(inventory)
    }

    #[cfg(test)]
    pub(crate) fn for_arithmetic(arithmetic: &PinnedArithmetic) -> Result<Self, ProofDecodeError> {
        let mut inventory = Self::default();
        let prime_nonce_bits = prime::projection_bits(arithmetic.plan.schedule.prime)
            .map_err(|_| ProofDecodeError::ProofShape)?
            .map_or(0, |bits| u32::from(bits.get()));
        let auxiliary = AuxSource::new(
            &arithmetic.plan.schedule.levels,
            arithmetic.plan.schedule.aux.as_ref(),
        )
        .map_err(|_| ProofDecodeError::Scheme)?;
        let sparse = SparseGeometry::new(
            &arithmetic.layout,
            arithmetic.leaves.decoder_count,
            auxiliary.as_ref().map(AuxSource::variables),
        )
        .map_err(|_| ProofDecodeError::ProofShape)?;
        inventory.arithmetic_parts(
            &arithmetic.plan,
            Chains::new(Some(&arithmetic.plan.schedule.levels), None),
            prime_nonce_bits,
            sparse.prologue_loss(),
            auxiliary.as_ref(),
            None,
        )?;
        Ok(inventory)
    }

    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// All non-opening sites, including the sparse prologue.
    pub fn nonopening_hashes(&self) -> Result<u128, ProofDecodeError> {
        self.expected_hashes(false)
    }

    /// The auxiliary root's complete real commit/open session.
    pub fn auxiliary_hashes(&self) -> Result<u128, ProofDecodeError> {
        self.expected_hashes(true)
    }

    fn expected_hashes(&self, auxiliary: bool) -> Result<u128, ProofDecodeError> {
        self.events
            .iter()
            .filter(|event| {
                (event.site.grinding_class() == Some(GrindingClass::Default)) == auxiliary
            })
            .try_fold(0u128, |total, event| {
                total
                    .checked_add(event.expected_hashes()?)
                    .ok_or(ProofDecodeError::Length)
            })
    }

    fn push(&mut self, site: Site, bits: u32, count: usize) -> Result<(), ProofDecodeError> {
        let event = Event { site, bits, count };
        let _ = event.expected_hashes()?;
        if count != 0 {
            self.events.push(event);
        }
        Ok(())
    }

    fn arithmetic_parts(
        &mut self,
        plan: &BitzPlan,
        chains: Chains<'_>,
        prime_nonce_bits: u32,
        prologue_loss: usize,
        auxiliary: Option<&AuxSource>,
        q: Option<u128>,
    ) -> Result<(), ProofDecodeError> {
        let q = q.unwrap_or(match plan.schedule.prime {
            PrimeSource::Fixed { q0, .. } => q0,
            PrimeSource::Sampled { low, .. } => low,
        });
        self.push(Site::PrimeProjection, prime_nonce_bits, 1)?;
        let sites = plan.schedule.sites;
        let grind = plan
            .schedule
            .prime
            .fq_grind(sites, q)
            .map_err(|_| ProofDecodeError::ProofShape)?;
        let fq = [Site::FqJoint, Site::FqOuter, Site::FqLambda, Site::FqInner];
        for (site, (_, count, bits)) in fq.into_iter().zip(sites.priced(grind)) {
            self.push(
                site,
                u32::from(bits),
                usize::try_from(count).map_err(|_| ProofDecodeError::ProofShape)?,
            )?;
        }
        self.exponent(&plan.schedule.levels, chains)?;
        if prologue_loss != 0 {
            let bits = phase_bits(prologue_loss as u64)?.map_or(0, |bits| u32::from(bits.get()));
            self.push(Site::SparsePrologue, bits, 1)?;
        }
        if let Some(source) = auxiliary {
            let schedule = source
                .schedule()
                .map_err(|_| ProofDecodeError::ProofShape)?;
            self.auxiliary(&schedule)?;
        }
        Ok(())
    }

    fn exponent(&mut self, levels: &Levels, chains: Chains<'_>) -> Result<(), ProofDecodeError> {
        if levels.is_empty() {
            return Ok(());
        }
        let sites = Batch::new(levels)
            .grind_sites_with_ticks::<BinaryJoltTranscript>(chains)
            .map_err(|_| ProofDecodeError::ProofShape)?;
        for (kind, bits, count) in sites {
            let site = match kind {
                GrindSite::Root => Site::ExponentColumn,
                GrindSite::Slot => Site::ExponentSlot,
                GrindSite::Round { layer } => Site::ExponentRound { layer },
                GrindSite::Child { layer } => Site::ExponentChild { layer },
            };
            self.push(site, bits, count)?;
        }
        self.push(
            Site::EquationCombination,
            leaves::combination_grind_bits::<BinaryJoltTranscript>()
                .map_err(|_| ProofDecodeError::ProofShape)?,
            1,
        )
    }

    fn auxiliary(&mut self, schedule: &Schedule) -> Result<(), ProofDecodeError> {
        for site in schedule.grind_sites(true, None) {
            let (site, bits, count) = match site {
                OpeningSite::CommitSamples(count) => (Site::AuxiliaryCommitSamples, None, count),
                OpeningSite::Samples { level, count } => {
                    (Site::AuxiliarySamples { level: level + 1 }, None, count)
                }
                OpeningSite::Grind {
                    phase, level, bits, ..
                } => {
                    let site = match phase {
                        WhirPhase::Bridge => Site::AuxiliaryBridge,
                        WhirPhase::Fold => Site::AuxiliaryFold { level },
                        WhirPhase::Positions => Site::AuxiliaryQueries { level },
                        WhirPhase::Batch => Site::AuxiliaryBatch { level: level - 1 },
                        WhirPhase::Closing => Site::AuxiliaryClosing,
                    };
                    (site, bits, 1)
                }
            };
            self.push(site, bits.map_or(0, |b| u32::from(b.get())), count)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
