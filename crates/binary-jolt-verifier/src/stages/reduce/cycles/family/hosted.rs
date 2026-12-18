use super::terminal::{TerminalOutput, TerminalPlan};
use super::{failure, TensorClaim, FAMILY_DEGREE};
use super::{FamilyClaims, FamilyTerminalPlan};
use crate::error::BinaryJoltVerifierError;
use crate::stages::hosted::{HostedEndpoint, HostedMember};
use crate::stages::reduce::ports::DeferredPortFamily;
use binary_jolt_arith::family::segments::has_growth;
use binary_jolt_arith::SHEET_COLUMNS;
use jolt_field::{Zero, F128};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

/// The family member of `reduce.cycles`: the claims and their coefficients `γ_i`
/// over a table of `2^log T` cycles and `2^log P_C` committed sheets, of which the
/// first `2^log_trace_sheets` hold the trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyMember {
    pub(super) claims: Vec<TensorClaim>,
    pub(super) gammas: Vec<F128>,
    pub(super) deferred_keccak: Vec<DeferredPortFamily>,
    pub(super) deferred_gammas: Vec<F128>,
    pub(super) log_t: usize,
    pub(super) log_committed_sheets: usize,
    pub(super) log_trace_sheets: usize,
    pub(super) terminal: TerminalPlan,
}

/// What the family member leaves after its host batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Closure {
    /// T: the member's terminal was checked from `C` with the native terminals.
    Checked,
    /// Growth: `open.columns` at the member's endpoint `r_6` with weight `c_F·λ`, the
    /// member's coefficient times its idle factor, and the residual
    /// `u = c_end + F_native(C) = c_F·λ·Σ_z Ω(r_6, z) Bits(r_6, z)`.
    Columns {
        point: Vec<F128>,
        weight: F128,
        residual: F128,
    },
}

/// The family member hosted by `reduce.cycles`, with the trace column vector `C`
/// the batch's native outputs carry.
pub struct HostedFamily<'a> {
    member: &'a FamilyMember,
    columns: &'a [F128],
    degrees: Vec<usize>,
}

impl HostedMember for HostedFamily<'_> {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.member.input_claim()
    }

    /// The member sends nothing: its terminal reads `C`.
    fn output_claims(&self) -> &[F128] {
        &[]
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        self.member
            .trace_terminal(point, self.columns)
            .map_err(|error| VerifierError::StageClaimSumcheckFailed {
                stage: "reduce.cycles".to_owned(),
                reason: error.to_string(),
            })
    }

    /// Growth closes the residual in `open.columns`.
    fn defers(&self) -> bool {
        self.member.defers_columns()
    }
}

impl FamilyMember {
    #[cfg(test)]
    pub(crate) fn same_terminal_plan(
        left: &[TensorClaim],
        right: &[TensorClaim],
        (log_t, log_sheets): (usize, usize),
    ) -> Result<bool, BinaryJoltVerifierError> {
        Ok(TerminalPlan::new(left, log_t, log_sheets)?
            == TerminalPlan::new(right, log_t, log_sheets)?)
    }

    /// Checks the claims and draws one `γ_i` per claim, in claim order. Every claim
    /// value was absorbed by its family before `reduce.cycles`.
    pub fn draw<T: FieldTranscript<F128>>(
        claims: Vec<TensorClaim>,
        log_t: usize,
        log_committed_sheets: usize,
        log_trace_sheets: usize,
        transcript: &mut T,
    ) -> Result<Self, BinaryJoltVerifierError> {
        if log_trace_sheets > log_committed_sheets {
            return Err(failure(
                "the trace has more sheets than the committed table",
            ));
        }
        let terminal = TerminalPlan::new(&claims, log_t, log_committed_sheets)?;
        let count = claims.len();
        Self::bind(
            claims,
            terminal,
            Vec::new(),
            &[(count, 0)],
            (log_t, log_committed_sheets, log_trace_sheets),
            transcript,
        )
    }

    pub(crate) fn draw_admitted<T: FieldTranscript<F128>>(
        claims: FamilyClaims,
        plan: Option<&FamilyTerminalPlan>,
        dimensions: (usize, usize, usize),
        transcript: &mut T,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let (log_t, log_committed_sheets, log_trace_sheets) = dimensions;
        if log_trace_sheets > log_committed_sheets {
            return Err(failure(
                "the trace has more sheets than the committed table",
            ));
        }
        let Some(plan) = plan else {
            let (ordered, deferred_keccak, draw_schedule) = claims.split_ordered();
            let terminal = TerminalPlan::new(&ordered, log_t, log_committed_sheets)?;
            return Self::bind(
                ordered,
                terminal,
                deferred_keccak,
                &draw_schedule,
                dimensions,
                transcript,
            );
        };
        let (claims, terminal, deferred_keccak, draw_schedule) = plan.bind(claims)?;
        Self::bind(
            claims,
            terminal,
            deferred_keccak,
            &draw_schedule,
            dimensions,
            transcript,
        )
    }

    fn bind<T: FieldTranscript<F128>>(
        claims: Vec<TensorClaim>,
        terminal: TerminalPlan,
        deferred_keccak: Vec<DeferredPortFamily>,
        draw_schedule: &[(usize, usize)],
        (log_t, log_committed_sheets, log_trace_sheets): (usize, usize, usize),
        transcript: &mut T,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let deferred_count: usize = deferred_keccak
            .iter()
            .map(DeferredPortFamily::claim_count)
            .sum();
        let mut gammas = Vec::with_capacity(claims.len());
        let mut deferred_gammas = Vec::with_capacity(deferred_count);
        for &(t_len, d_len) in draw_schedule {
            for _ in 0..t_len {
                gammas.push(transcript.challenge()?);
            }
            for _ in 0..d_len {
                deferred_gammas.push(transcript.challenge()?);
            }
        }
        Ok(Self {
            claims,
            gammas,
            deferred_keccak,
            deferred_gammas,
            log_t,
            log_committed_sheets,
            log_trace_sheets,
            terminal,
        })
    }

    pub fn claims(&self) -> &[TensorClaim] {
        &self.claims
    }

    pub fn gammas(&self) -> &[F128] {
        &self.gammas
    }

    pub fn log_t(&self) -> usize {
        self.log_t
    }

    pub fn log_committed_sheets(&self) -> usize {
        self.log_committed_sheets
    }

    /// `W_C = 256·P_C`, the entries of `Ω(r_6, ·)`.
    pub fn committed_columns(&self) -> usize {
        SHEET_COLUMNS << self.log_committed_sheets
    }

    /// Trace columns `C[y]`, `256·P_T`.
    pub fn trace_columns(&self) -> usize {
        SHEET_COLUMNS << self.log_trace_sheets
    }

    /// Whether some segment lies in a committed growth sheet, so the closure needs `open.columns`.
    pub fn grows(&self) -> bool {
        has_growth(self.log_committed_sheets, self.log_trace_sheets)
    }

    /// Whether the hosted endpoint leaves a residual for the column reduction.
    pub fn defers_columns(&self) -> bool {
        self.grows()
    }

    /// The member's degree in each of its `log T` rounds.
    pub fn degrees(&self) -> Vec<usize> {
        vec![FAMILY_DEGREE; self.log_t]
    }

    /// `v = Σ_i γ_i v_i`.
    pub fn input_claim(&self) -> F128 {
        let mut sum: F128 = self
            .claims
            .iter()
            .zip(&self.gammas)
            .map(|(claim, &gamma)| gamma * claim.value)
            .sum();
        let mut offset = 0usize;
        for fam in &self.deferred_keccak {
            let values = fam.values();
            if let Some(slice) = self.deferred_gammas.get(offset..offset + values.len()) {
                sum += crate::field::dot(values, slice);
            }
            offset += values.len();
        }
        sum
    }

    /// `Ω` at a table cell, `Σ_i γ_i ω̂_i`.
    pub fn weight_at_cell(&self, column: usize, row: u64) -> F128 {
        let mut sum: F128 = self
            .claims
            .iter()
            .zip(&self.gammas)
            .map(|(claim, &gamma)| gamma * claim.lifted_at_cell(column, row))
            .sum();
        let mut offset = 0usize;
        for fam in &self.deferred_keccak {
            let count = fam.claim_count();
            if let Some(gammas) = self.deferred_gammas.get(offset..offset + count) {
                if let Ok(claims) = fam.materialize_claims() {
                    for (claim, &gamma) in claims.iter().zip(gammas) {
                        sum += gamma * claim.lifted_at_cell(column, row);
                    }
                }
            }
            offset += count;
        }
        sum
    }

    /// `Ω(cycle, z)` for every committed column `z = sheet·256 + column`.
    pub fn column_weights(&self, cycle: &[F128]) -> Result<Vec<F128>, BinaryJoltVerifierError> {
        self.check_cycle_point(cycle)?;
        let mut weights = vec![F128::zero(); self.committed_columns()];
        self.terminal
            .evaluate(self, cycle, TerminalOutput::Weights(&mut weights))
            .map(|_| weights)
    }

    pub(in super::super) fn evaluate_column_weights(
        &self,
        cycle: &[F128],
        columns: &[F128],
        sheets: &[F128],
    ) -> Result<F128, BinaryJoltVerifierError> {
        self.check_cycle_point(cycle)?;
        self.terminal
            .evaluate(self, cycle, TerminalOutput::Growth { columns, sheets })
    }

    fn check_cycle_point(&self, cycle: &[F128]) -> Result<(), BinaryJoltVerifierError> {
        if cycle.len() != self.log_t {
            return Err(failure(format!(
                "cycle point has {} coordinates, expected {}",
                cycle.len(),
                self.log_t
            )));
        }
        Ok(())
    }

    /// The member's terminal from the trace column vector: `Σ_y Ω(r_6, y) C[y]`. Only under T,
    /// where every weight vanishes off the trace sheets.
    pub fn trace_terminal(
        &self,
        point: &[F128],
        columns: &[F128],
    ) -> Result<F128, BinaryJoltVerifierError> {
        if self.grows() {
            return Err(failure(
                "a growth sheet holds a segment; close through open.columns",
            ));
        }
        if columns.len() != self.trace_columns() {
            return Err(failure(format!(
                "column vector has {} values, expected {}",
                columns.len(),
                self.trace_columns()
            )));
        }
        self.check_cycle_point(point)?;
        self.terminal
            .evaluate(self, point, TerminalOutput::Trace(columns))
    }

    /// The member as `reduce.cycles` hosts it, over the trace column vector `columns`.
    pub fn hosted<'a>(&'a self, columns: &'a [F128]) -> HostedFamily<'a> {
        HostedFamily {
            member: self,
            columns,
            degrees: self.degrees(),
        }
    }

    /// Reads the member's endpoint after the host batch. Under T the terminal was checked
    /// with the native terminals; under growth the endpoint carries the residual.
    pub fn closure(&self, endpoint: &HostedEndpoint) -> Result<Closure, BinaryJoltVerifierError> {
        if endpoint.point.len() != self.log_t {
            return Err(failure("the family endpoint is not a cycle point"));
        }
        match (self.defers_columns(), endpoint.residual) {
            (false, None) => Ok(Closure::Checked),
            (true, Some(residual)) => Ok(Closure::Columns {
                point: endpoint.point.clone(),
                weight: endpoint.coefficient * endpoint.scale,
                residual,
            }),
            _ => Err(failure(
                "the family endpoint does not match the member's closure",
            )),
        }
    }
}
