//! Auxiliary member of `spartan.outer`: every auxiliary bit claim, batched with its own
//! coefficient, reduced to one claim on the root.
//!
//! With `A` the payload bits and `W = sum_i gamma_i sum_T W_T` the batched claim weight, the
//! reduction proves `sum_i gamma_i v_i = sum_s W(s) A(s)` over all `variables` payload
//! coordinates, low first, in degree-two rounds. Its endpoint `q` closes with the 128 partials
//! `P_b = sum_z eq(q[7..], z) A(b, z)`: the verifier checks
//! `W(q) sum_b eq(q[..7], b) P_b` and passes `(q[..LOG_SHEET_COLUMNS], q[LOG_SHEET_COLUMNS..], P)`
//! to the opening as a
//! [`ColumnsClaim`].
//!
//! The tail after the last table is unconstrained: every `W_T` vanishes outside
//! its table ([`term_table`] admits only layout tables), so the sum ignores the tail bits, and
//! the opening binds the partials to the committed polynomial, tail included. A nonzero tail
//! changes the proof, not what it proves.
//!
use super::{AuxCommitted, AuxError, AuxPending, AuxSource};
use crate::{
    bitz::{
        exponent::claims::TensorTerm,
        leaves::AuxiliaryEndpoint,
        plan::{AuxLayout, AuxTable},
    },
    points::{eq, fold_high, PointsError},
    stages::{
        hosted::HostedMember,
        reduce::cycles::columns::{bits_at, ColumnsClaim, PARTIALS},
    },
};
use binary_jolt_arith::LOG_SHEET_COLUMNS;
use jolt_field::{One, Zero, F128};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

/// Both the claim weight and the payload are multilinear in each coordinate.
pub const DEGREE: usize = 2;

/// The table a term reads, after checking that its row and column factors span exactly that
/// table and that the table lies inside `variables` coordinates.
pub fn term_table(
    layout: &AuxLayout,
    term: &TensorTerm,
    variables: usize,
) -> Result<AuxTable, AuxError> {
    let table = term
        .table
        .checked_sub(1)
        .and_then(|index| layout.tables().get(index))
        .copied()
        .ok_or(AuxError::Term)?;
    let log_bits = usize::from(table.log_bits());
    let rows = term.rows.len();
    let aligned = table.offset().trailing_zeros() as usize >= log_bits;
    let inside = table.offset().checked_shr(variables as u32) == Some(0);
    if !rows.is_power_of_two()
        || rows.trailing_zeros() as usize + term.columns.len() != log_bits
        || log_bits > variables
        || !aligned
        || !inside
    {
        return Err(AuxError::Term);
    }
    Ok(table)
}

/// `W_T(q) = rows~(q[..r]) eq(columns, q[r..L]) prod_{k >= L} eq(q_k, offset_k)`, the term's
/// weight at a payload point.
pub fn term_weight(table: AuxTable, term: &TensorTerm, q: &[F128]) -> Result<F128, AuxError> {
    term_weight_with_scratch(table, term, q, &mut Vec::new())
}

fn term_weight_with_scratch(
    table: AuxTable,
    term: &TensorTerm,
    q: &[F128],
    scratch: &mut Vec<F128>,
) -> Result<F128, AuxError> {
    let row_log = term.rows.len().trailing_zeros() as usize;
    let log_bits = usize::from(table.log_bits());
    let (row_point, rest) = q.split_at_checked(row_log).ok_or(AuxError::Term)?;
    let (column_point, high) = log_bits
        .checked_sub(row_log)
        .and_then(|columns| rest.split_at_checked(columns))
        .ok_or(AuxError::Term)?;
    let maximum = usize::BITS as usize - 1;
    if row_log > maximum {
        return Err(PointsError::Dimension {
            expected: maximum,
            actual: row_log,
        }
        .into());
    }
    let rows = term.rows.get(..1 << row_log).ok_or(AuxError::Term)?;
    scratch.clear();
    scratch
        .try_reserve_exact(rows.len() / 2)
        .map_err(|_| PointsError::Allocation { variables: row_log })?;
    let rows = fold_high(rows, row_point.iter(), scratch)
        .first()
        .copied()
        .ok_or(AuxError::Term)?;
    let position = high
        .iter()
        .enumerate()
        .map(|(k, &coordinate)| {
            let shift = u32::try_from(log_bits + k).unwrap_or(u32::MAX);
            if table.offset().checked_shr(shift).unwrap_or(0) & 1 == 1 {
                coordinate
            } else {
                F128::one() + coordinate
            }
        })
        .product::<F128>();
    Ok(rows * eq(&term.columns, column_point)? * position)
}

pub struct AuxDraw<'a> {
    claims: &'a [AuxiliaryEndpoint],
    degrees: Vec<usize>,
    tables: Vec<Vec<AuxTable>>,
    gammas: Vec<F128>,
}

pub struct AuxMember<'a> {
    draw: AuxDraw<'a>,
    partials: &'a [F128; PARTIALS],
}

impl<'a> AuxMember<'a> {
    pub fn draw<T: FieldTranscript<F128>>(
        source: &AuxSource,
        claims: &'a [AuxiliaryEndpoint],
        partials: &'a [F128; PARTIALS],
        transcript: &mut T,
    ) -> Result<Self, AuxError> {
        Ok(AuxDraw::new(source, claims, transcript)?.bind(partials))
    }
}

impl<'a> AuxDraw<'a> {
    pub fn new<T: FieldTranscript<F128>>(
        source: &AuxSource,
        claims: &'a [AuxiliaryEndpoint],
        transcript: &mut T,
    ) -> Result<Self, AuxError> {
        let variables = source.variables();
        let tables = claims
            .iter()
            .map(|claim| {
                claim
                    .terms
                    .iter()
                    .map(|term| term_table(&source.layout, term, variables))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let gammas = transcript.challenge_vector(claims.len())?;
        Ok(Self {
            claims,
            degrees: vec![DEGREE; variables],
            tables,
            gammas,
        })
    }

    pub fn bind(self, partials: &'a [F128; PARTIALS]) -> AuxMember<'a> {
        AuxMember {
            draw: self,
            partials,
        }
    }

    fn terminal(&self, point: &[F128], partials: &[F128; PARTIALS]) -> Result<F128, AuxError> {
        let mut weight = F128::zero();
        let mut scratch = Vec::new();
        for ((&gamma, claim), tables) in self.gammas.iter().zip(self.claims).zip(&self.tables) {
            for (term, &table) in claim.terms.iter().zip(tables) {
                weight += gamma * term_weight_with_scratch(table, term, point, &mut scratch)?;
            }
        }
        let bits = bits_at(point, partials).map_err(|_| AuxError::Term)?;
        Ok(weight * bits)
    }
    pub fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    pub fn input_claim(&self) -> F128 {
        self.gammas
            .iter()
            .zip(self.claims)
            .map(|(&gamma, claim)| gamma * claim.value)
            .sum()
    }
}

impl HostedMember for AuxMember<'_> {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        self.draw.degrees()
    }

    fn input_claim(&self) -> F128 {
        self.draw.input_claim()
    }

    fn output_claims(&self) -> &[F128] {
        self.partials
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        self.draw.terminal(point, self.partials).map_err(|error| {
            VerifierError::StageClaimSumcheckFailed {
                stage: "spartan.outer".to_owned(),
                reason: error.to_string(),
            }
        })
    }
}

impl AuxCommitted {
    pub fn into_pending(
        self,
        point: &[F128],
        partials: [F128; PARTIALS],
    ) -> Result<AuxPending, AuxError> {
        let (column, row) = point
            .split_at_checked(LOG_SHEET_COLUMNS)
            .ok_or(AuxError::Term)?;
        let claim = ColumnsClaim::new(column.to_vec(), row.to_vec(), partials);
        Ok(AuxPending {
            state: self.state,
            claim,
        })
    }
}
