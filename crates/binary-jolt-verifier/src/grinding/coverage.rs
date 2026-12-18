use super::{phase, PhaseTable};
use crate::{
    commitment::BitsCommitmentScheme,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    statement::CheckedInputs,
};
use binary_jolt_integer::MIN_MODULUS;
use binary_jolt_keccak::{
    Action, EventSchedule, Phase, Shape, MAX_PRODUCT_DRAWS, PRODUCT_CHALLENGE_SET,
};
use jolt_transcript::{grind_bits_for_loss, ChallengeSetSize, SECURITY_BITS};

mod bitz;
pub use bitz::BitzSite;

const F128_SET: ChallengeSetSize = ChallengeSetSize::power_of_two(128);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowSite {
    Keccak(Phase),
    Bitz(BitzSite),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhasePrice {
    Field {
        loss: u64,
        challenges: ChallengeSetSize,
        applied_bits: u32,
    },
    PrimeField {
        loss: usize,
    },
    IntegerPrime {
        applied_bits: u32,
        required_bits: u32,
    },
    Whir {
        bits: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinates {
    Fixed(usize),
    KeccakProduct { coefficients: usize },
    PrimeSampler,
}

impl Coordinates {
    pub fn realize(self, observed: Option<usize>) -> Result<usize, ProofDecodeError> {
        match (self, observed) {
            (Self::Fixed(n), None) => Ok(n),
            (Self::Fixed(n), Some(actual)) if n == actual => Ok(n),
            (Self::KeccakProduct { coefficients }, Some(n))
                if n.checked_sub(coefficients)
                    .is_some_and(|attempts| (1..=MAX_PRODUCT_DRAWS).contains(&attempts)) =>
            {
                Ok(n)
            }
            (Self::PrimeSampler, Some(n)) if n != 0 => Ok(n),
            _ => Err(ProofDecodeError::ProofShape),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RealizedPrice {
    pub applied_bits: u32,
    pub required_bits: u32,
    pub executions: usize,
}

impl RealizedPrice {
    pub const fn shortfall(self) -> u32 {
        self.required_bits.saturating_sub(self.applied_bits)
    }

    pub const fn positive_grinds(self) -> usize {
        if self.applied_bits == 0 {
            0
        } else {
            self.executions
        }
    }

    pub const fn expected_hashes(self) -> u128 {
        (self.positive_grinds() as u128) << self.applied_bits
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PricedRow {
    pub site: RowSite,
    pub price: PhasePrice,
    pub executions: usize,
    pub coordinates: Coordinates,
    /// Additional site widths when multiple sites share a squeeze phase.
    pub shared: Vec<(BitzSite, usize)>,
}

impl PricedRow {
    pub fn realize(&self, q: Option<u128>) -> Result<RealizedPrice, ProofDecodeError> {
        let (applied_bits, required_bits) = match self.price {
            PhasePrice::Field {
                loss,
                challenges,
                applied_bits,
            } => (
                applied_bits,
                phase::price(loss, challenges)?.map_or(0, |bits| u32::from(bits.get())),
            ),
            PhasePrice::PrimeField { loss } => {
                let q = q.ok_or(ProofDecodeError::ProofShape)?;
                if q < MIN_MODULUS || q & 1 == 0 {
                    return Err(ProofDecodeError::ProofShape);
                }
                let bits = if loss == 0 {
                    0
                } else {
                    let challenges = ChallengeSetSize::field_order(q, 1)
                        .map_err(|_| ProofDecodeError::ProofShape)?;
                    let loss = u64::try_from(loss).map_err(|_| ProofDecodeError::ProofShape)?;
                    grind_bits_for_loss(loss, challenges, SECURITY_BITS)
                        .map_err(|_| ProofDecodeError::ProofShape)?
                };
                (bits, bits)
            }
            PhasePrice::IntegerPrime {
                applied_bits,
                required_bits,
            } => (applied_bits, required_bits),
            PhasePrice::Whir { bits } => (bits, bits),
        };
        Ok(RealizedPrice {
            applied_bits,
            required_bits,
            executions: self.executions,
        })
    }

    const fn field(loss: u64, applied_bits: u32) -> PhasePrice {
        PhasePrice::Field {
            loss,
            challenges: F128_SET,
            applied_bits,
        }
    }
}

impl PhaseTable {
    /// The structural schedule of an admitted statement, including its native
    /// Keccak GKR, BitZ arithmetic and bridge.
    pub fn for_checked<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let hosting = checked.hosting()?;
        let plan = checked.chains()?;
        let mut table = Self::for_statement(
            checked.log_T(),
            checked.layout(),
            checked.program_shape().log_image_words(),
            checked.static_geometry().is_some(),
            checked.role(),
            &hosting,
        )?
        .with_shared_ticks(plan.has_shared_ticks());
        let integer = checked
            .families()
            .integer_placement()
            .map(|_| checked.prepared_integer())
            .transpose()?;
        let arithmetic = checked.families().record_arithmetic(integer);
        let bitz = bitz::rows(checked.families(), integer, arithmetic, plan)?;
        table.priced_rows = bitz.front;
        table.priced_rows.extend(bitz.bridge);
        table.priced_rows.extend(bitz.auxiliary);
        Ok(table)
    }

    pub fn priced_rows(&self) -> &[PricedRow] {
        &self.priced_rows
    }
}

fn keccak_rows(shape: Shape, ticked: u32) -> Result<Vec<PricedRow>, ProofDecodeError> {
    let mut rows = Vec::new();
    let schedule =
        EventSchedule::shared(shape, ticked).map_err(|_| ProofDecodeError::ProofShape)?;
    for event in schedule.events() {
        if let Some(row) = event.challenge_row() {
            let product = matches!(row.phase, Phase::Product { .. });
            let shared =
                matches!(row.phase, Phase::Product { layer } if ticked & (1 << layer) != 0);
            // Charge the coefficient cancellation term at the smaller product
            // challenge set as a conservative bound on its full-field loss.
            let loss = row.degree as u64 + u64::from(shared);
            rows.push(PricedRow {
                site: RowSite::Keccak(row.phase),
                price: PhasePrice::Field {
                    loss,
                    challenges: if product {
                        PRODUCT_CHALLENGE_SET
                    } else {
                        F128_SET
                    },
                    applied_bits: row.bits,
                },
                executions: 1,
                coordinates: if product {
                    Coordinates::KeccakProduct {
                        coefficients: if shared { 2 } else { 0 },
                    }
                } else {
                    Coordinates::Fixed(1)
                },
                shared: Vec::new(),
            });
        } else if let Action::Sample { coordinate, .. } = event.action {
            if coordinate == 0 {
                return Err(ProofDecodeError::ProofShape);
            }
            let row = rows.last_mut().ok_or(ProofDecodeError::ProofShape)?;
            if matches!(
                row.coordinates,
                Coordinates::KeccakProduct { coefficients: 2 }
            ) && row.site == RowSite::Keccak(event.phase)
            {
                continue;
            }
            let Coordinates::Fixed(n) = &mut row.coordinates else {
                return Err(ProofDecodeError::ProofShape);
            };
            if row.site != RowSite::Keccak(event.phase) {
                return Err(ProofDecodeError::ProofShape);
            }
            *n += 1;
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests;
