//! Numerical evaluator contract for the device batch-five shared group.

use super::{
    bind_value, check_round, native_claim, selected_members, value_error, weighted_value_nodes,
    Progress, ValEvaluationError, ValEvaluationMember, ValEvaluationSlot, ValueFinished,
    ValueTerminal, ONE, ZERO,
};
use crate::error::BinaryJoltKernelError;
use crate::par::CycleChunks;
use crate::round::eq::{eq_table, split_lt};
use crate::round::{coefficients_from_nodes, RoundError};
use binary_jolt_arith::Configuration;
use jolt_field::F128;
use jolt_poly::{LtPolynomial, UnivariatePoly};
use jolt_sumcheck::{GroupMemberInput, RoundGroupKey, SumcheckError};
use std::error::Error as StdError;
use std::sync::{Arc, OnceLock};

#[cfg(all(test, feature = "test-utils"))]
mod tests;

/// Selected native relations. A selected zero outer coefficient still needs
/// its terminal factor and native claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueGroupPlan {
    pub registers: bool,
    pub ram: bool,
}

/// The fourth selector bind changes the lazy family to dense storage.
pub const VALUE_MATERIALISE_ROUND: usize = 4;
/// Original cycles gathered by each row at that transition.
pub const VALUE_BRANCH_WIDTH: usize = 1 << VALUE_MATERIALISE_ROUND;

impl ValueGroupPlan {
    /// Maximum selector-control fields over a file of `2^log_registers`
    /// registers, including all branches. D is omitted when registers are
    /// unselected; S is shared by both relations.
    pub fn selector_fields(self, log_registers: usize) -> usize {
        VALUE_BRANCH_WIDTH
            * (1 + if self.registers {
                1 << log_registers
            } else {
                0
            })
    }
}

/// Term sums at nodes `[0,2,3,leading]`; register sums include the recipe's
/// endpoint coefficients, while RAM-final is cubic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ValueSums {
    pub registers: [F128; 4],
    pub ram_value: [F128; 4],
    pub ram_final: [F128; 3],
}

/// Current Lt entries. Split entry `j` is
/// `high[j / low.len()] + equality[j / low.len()] * low[j % low.len()]`.
/// Both representations already include all previous cycle challenges.
#[derive(Clone, Copy, Debug)]
pub enum ValueLt<'a> {
    Split {
        low: &'a [F128],
        high: &'a [F128],
        equality: &'a [F128],
    },
    Dense(&'a [F128]),
    /// Compact low-first point and the already bound low coordinates.
    Point {
        point: &'a [F128],
        bound: &'a [F128],
    },
}

/// D and S share the same branch width. A lazy entry at current row `j`
/// gathers branch `b` from original cycle `j * width + b`, adding
/// `registers[b * R + rd]`, `R` the configuration's register count, and
/// `store[b]` for a store cycle.
/// `Materialise` writes these gathers once; later rounds bind those dense
/// columns. BK owns the fourth-bind transition and every branch coefficient.
#[derive(Clone, Copy, Debug)]
pub enum ValueSelectors<'a> {
    Lazy {
        width: usize,
        registers: &'a [F128],
        store: &'a [F128],
    },
    Materialise {
        width: usize,
        registers: &'a [F128],
        store: &'a [F128],
    },
    Dense,
}

/// Numerical work of one shared group round. Bind U/A by `bind` when present,
/// evaluate D/S according to `selectors`, and sum both selected relations in
/// one reduction. The caller's device U/A must be the original unbound
/// producer outputs, rather than either batch-four working bank.
#[derive(Clone, Copy, Debug)]
pub struct ValueRoundRecipe<'a> {
    pub round: usize,
    pub bind: Option<F128>,
    pub pairs: usize,
    pub members: ValueGroupPlan,
    pub lt: ValueLt<'a>,
    pub selectors: ValueSelectors<'a>,
    pub register_coefficients: [F128; 2],
    /// The weight `w` of RAM's protected term `c_val * w * eq(r_cycle, j) *
    /// S(j) * U(j)`, linear in the equality; the evaluator takes the equality
    /// from the Lt point. `None` without protection.
    pub protection: Option<F128>,
}

enum LtState {
    Split {
        low: Vec<F128>,
        high: Vec<F128>,
        equality: Vec<F128>,
    },
    Dense(Vec<F128>),
    Point {
        point: Vec<F128>,
        bound: Vec<F128>,
    },
}

impl LtState {
    /// The Lt tables, then the protected term's equality table: at most
    /// `2^(log_t - log_t / 2)` entries, the low table or the dense one.
    fn control_fields(log_t: usize) -> usize {
        let high = 1 << (log_t - log_t / 2);
        if log_t == 1 {
            2 + high
        } else {
            (1 << (log_t / 2)) + 3 * high
        }
    }

    fn new(point: &[F128]) -> Result<Self, ValEvaluationError> {
        if point.is_empty() {
            return Err(RoundError::EmptyPoint.into());
        }
        let _ = CycleChunks::new(point.len(), 0)?;
        let low_bits = point.len() / 2;
        if low_bits == 0 {
            return Ok(Self::Dense(Self::table(point)?));
        }
        Ok(Self::Split {
            low: Self::table(&point[..low_bits])?,
            high: Self::table(&point[low_bits..])?,
            equality: eq_table(&point[low_bits..], None),
        })
    }

    fn table(point: &[F128]) -> Result<Vec<F128>, ValEvaluationError> {
        let lt = split_lt(point)?;
        let mut table = Vec::new();
        for pair in 0..(1usize << (point.len() - 1)) {
            let (lo, hi) = lt.pair(pair).map_err(RoundError::from)?;
            table.extend([lo, hi]);
        }
        Ok(table)
    }

    fn bind(&mut self, challenge: F128) {
        match self {
            Self::Split {
                low,
                high,
                equality,
            } => {
                Self::bind_table(low, challenge);
                if low.len() == 1 {
                    *self = Self::Dense(
                        high.iter()
                            .zip(equality.iter())
                            .map(|(&base, &scale)| base + scale * low[0])
                            .collect(),
                    );
                }
            }
            Self::Dense(values) => Self::bind_table(values, challenge),
            Self::Point { bound, .. } => bound.push(challenge),
        }
    }

    fn bind_table(values: &mut Vec<F128>, challenge: F128) {
        for row in 0..values.len() / 2 {
            values[row] = bind_value((values[2 * row], values[2 * row + 1]), challenge);
        }
        values.truncate(values.len() / 2);
    }

    fn recipe(&self) -> ValueLt<'_> {
        match self {
            Self::Split {
                low,
                high,
                equality,
            } => ValueLt::Split {
                low,
                high,
                equality,
            },
            Self::Dense(values) => ValueLt::Dense(values),
            Self::Point { point, bound } => ValueLt::Point { point, bound },
        }
    }

    /// `weight * eq(point, bound ++ [bind])` at the last round of a compact
    /// point, with `eq(r, x) = 1 + r + x` per coordinate.
    fn equality(&self, weight: F128, bind: F128) -> Result<F128, ValEvaluationError> {
        match self {
            Self::Point { point, bound } if bound.len() + 1 == point.len() => Ok(point
                .iter()
                .zip(bound.iter().chain([&bind]))
                .fold(weight, |scale, (&r, &x)| scale * (ONE + r + x))),
            Self::Dense(_) | Self::Split { .. } | Self::Point { .. } => {
                Err(ValEvaluationError::Unfinished)
            }
        }
    }

    fn terminal(&self, bind: F128) -> Result<F128, ValEvaluationError> {
        match self {
            Self::Point { point, bound } if bound.len() + 1 == point.len() => {
                let x: Vec<_> = std::iter::once(bind)
                    .chain(bound.iter().rev().copied())
                    .collect();
                let r: Vec<_> = point.iter().rev().copied().collect();
                Ok(LtPolynomial::evaluate(&x, &r))
            }
            Self::Dense(values) if values.len() == 2 => {
                Ok(bind_value((values[0], values[1]), bind))
            }
            Self::Dense(_) | Self::Split { .. } | Self::Point { .. } => {
                Err(ValEvaluationError::Unfinished)
            }
        }
    }
}

struct Selection {
    registers: Option<F128>,
    ram: Option<F128>,
}

impl Selection {
    fn plan(&self) -> ValueGroupPlan {
        ValueGroupPlan {
            registers: self.registers.is_some(),
            ram: self.ram.is_some(),
        }
    }

    fn nodes(&self, sums: ValueSums, coefficients: [F128; 2]) -> [F128; 4] {
        weighted_value_nodes(
            sums.registers,
            sums.ram_value,
            sums.ram_final,
            self.registers,
            self.ram.map(|outer| (outer, coefficients)),
        )
    }
}

/// Host authority for one device ValueGroup. Registration, configuration,
/// message interpolation and member publication follow the CPU group's
/// contracts. The evaluator owns numerical U/A/D/S storage and returns sums;
/// these sums are trusted to the same extent as other numerical backends.
pub struct ValueGroupEngine {
    key: RoundGroupKey,
    terminal: Arc<OnceLock<ValueFinished>>,
    log_t: usize,
    configuration: Configuration,
    next: Option<usize>,
    lt: LtState,
    registers: Option<(Vec<F128>, [F128; 2])>,
    coefficients: Option<[F128; 2]>,
    /// The weight of RAM's protected term, whose equality the evaluator
    /// takes from the compact Lt point.
    protection: Option<F128>,
    selection: Option<Selection>,
    branches: Option<[Vec<F128>; 2]>,
}

impl ValueGroupEngine {
    /// Retains only the compact point for an evaluator that constructs its own
    /// Lt tables. Final claims still use the shared polynomial evaluator. The
    /// register relation reads `configuration`'s register file.
    pub fn with_device_lt(
        r_cycle: &[F128],
        configuration: Configuration,
    ) -> Result<Self, ValEvaluationError> {
        let _ = Self::lt_control_fields_for(r_cycle.len())?;
        Ok(Self::with_lt(
            r_cycle,
            configuration,
            LtState::Point {
                point: r_cycle.to_vec(),
                bound: Vec::with_capacity(r_cycle.len()),
            },
        ))
    }

    pub fn new(r_cycle: &[F128], configuration: Configuration) -> Result<Self, ValEvaluationError> {
        Ok(Self::with_lt(
            r_cycle,
            configuration,
            LtState::new(r_cycle)?,
        ))
    }

    fn with_lt(r_cycle: &[F128], configuration: Configuration, lt: LtState) -> Self {
        Self {
            key: RoundGroupKey::default(),
            terminal: Arc::new(OnceLock::new()),
            log_t: r_cycle.len(),
            configuration,
            next: Some(0),
            lt,
            registers: None,
            coefficients: None,
            protection: None,
            selection: None,
            branches: None,
        }
    }

    pub fn key(&self) -> &RoundGroupKey {
        &self.key
    }

    pub fn num_rounds(&self) -> usize {
        self.log_t
    }

    pub fn cycles(&self) -> usize {
        1 << self.log_t
    }

    /// Maximum Lt control payload, in F128 fields. The low table shrinks
    /// before the single dense high-table transition; no full trace table is
    /// needed by the evaluator.
    pub fn lt_control_fields(&self) -> usize {
        LtState::control_fields(self.log_t)
    }

    /// The same control capacity before the transcript supplies r_4. This
    /// supports admission of the future value phase on the proof's one account.
    pub fn lt_control_fields_for(log_t: usize) -> Result<usize, ValEvaluationError> {
        if log_t == 0 {
            return Err(RoundError::EmptyPoint.into());
        }
        let _ = CycleChunks::new(log_t, 0)?;
        Ok(LtState::control_fields(log_t))
    }

    /// Registers the register relation with the verifier's `[c_val, c_final]`.
    pub fn registers(
        &mut self,
        a_reg: &[F128],
        coefficients: [F128; 2],
    ) -> Result<ValEvaluationMember, ValEvaluationError> {
        if self.selection.is_some() || self.registers.is_some() {
            return Err(ValEvaluationError::Registration);
        }
        let expected = self.configuration.log_register_count();
        if a_reg.len() != expected {
            return Err(ValEvaluationError::PointLength {
                expected,
                actual: a_reg.len(),
            });
        }
        self.registers = Some((eq_table(a_reg, None), coefficients));
        Ok(self.member(ValEvaluationSlot::Registers))
    }

    /// Registers the RAM relation with `[c_val, c_final]`. A protection weight
    /// adds `c_val*weight*eq(r_cycle,j)*S(j)*U(j)`, as
    /// [`super::ValEvaluationCore::ram`] does; the evaluator builds that
    /// equality from the compact point, so it needs [`Self::with_device_lt`].
    pub fn ram(
        &mut self,
        coefficients: [F128; 2],
        protection_weight: Option<F128>,
    ) -> Result<ValEvaluationMember, ValEvaluationError> {
        if self.selection.is_some()
            || self.coefficients.is_some()
            || (protection_weight.is_some() && !matches!(self.lt, LtState::Point { .. }))
        {
            return Err(ValEvaluationError::Registration);
        }
        self.coefficients = Some(coefficients);
        self.protection = protection_weight;
        Ok(self.member(ValEvaluationSlot::Ram))
    }

    fn member(&self, slot: ValEvaluationSlot) -> ValEvaluationMember {
        ValEvaluationMember {
            terminal: Arc::clone(&self.terminal),
            key: self.key.clone(),
            slot,
            log_t: self.log_t,
            progress: Progress::Round(0),
        }
    }

    /// Validates the complete selection before releasing unused registrations.
    pub fn configure(
        &mut self,
        members: &[GroupMemberInput<F128>],
    ) -> Result<ValueGroupPlan, ValEvaluationError> {
        if self.selection.is_some() {
            return Err(ValEvaluationError::AlreadyConfigured);
        }
        let [registers, ram] = selected_members(members)?;
        if registers.is_some() && self.registers.is_none() {
            return Err(ValEvaluationError::UnregisteredGroupSlot { slot: 0 });
        }
        if ram.is_some() && self.coefficients.is_none() {
            return Err(ValEvaluationError::UnregisteredGroupSlot { slot: 1 });
        }
        let selection = Selection { registers, ram };
        let plan = selection.plan();
        let registers = if plan.registers {
            self.registers
                .as_mut()
                .map(|(weights, _)| std::mem::take(weights))
                .unwrap_or_default()
        } else {
            self.registers = None;
            Vec::new()
        };
        if !plan.ram {
            self.coefficients = None;
            self.protection = None;
        }
        self.branches = Some([registers, vec![ONE]]);
        self.selection = Some(selection);
        Ok(plan)
    }

    /// Invalid requests do not call the evaluator. Once admitted, an evaluator
    /// or interpolation error consumes the transition and fails the group.
    pub fn prove_round<E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
        evaluate: impl FnOnce(&ValueRoundRecipe<'_>) -> Result<ValueSums, E>,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let selection = self
            .selection
            .as_ref()
            .ok_or_else(|| value_error(ValEvaluationError::NotConfigured))?;
        check_round(self.next.unwrap_or(self.log_t), self.log_t, bind, round)?;
        self.next = None;
        if let Some(challenge) = bind {
            self.lt.bind(challenge);
            if let Some(branches) = &mut self.branches {
                for table in branches {
                    let next = table
                        .iter()
                        .map(|&value| (ONE + challenge) * value)
                        .chain(table.iter().map(|&value| challenge * value))
                        .collect();
                    *table = next;
                }
            }
        }
        let selectors = match &self.branches {
            Some([registers, store]) if round < VALUE_MATERIALISE_ROUND => ValueSelectors::Lazy {
                width: 1 << round,
                registers,
                store,
            },
            Some([registers, store]) => ValueSelectors::Materialise {
                width: 1 << round,
                registers,
                store,
            },
            None => ValueSelectors::Dense,
        };
        let recipe = ValueRoundRecipe {
            round,
            bind,
            pairs: 1 << (self.log_t - round - 1),
            members: selection.plan(),
            lt: self.lt.recipe(),
            selectors,
            register_coefficients: self.registers.as_ref().map_or([ONE, ZERO], |(_, c)| *c),
            protection: self.protection,
        };
        let sums = evaluate(&recipe).map_err(SumcheckError::backend)?;
        if round == VALUE_MATERIALISE_ROUND {
            self.branches = None;
        }
        let nodes = selection.nodes(sums, self.coefficients.unwrap_or([ZERO; 2]));
        let coefficients =
            coefficients_from_nodes(4, nodes[0], nodes[3], claim + nodes[0], &nodes[1..3])
                .map_err(BinaryJoltKernelError::from)?;
        self.next = Some(round + 1);
        Ok(UnivariatePoly::new(coefficients))
    }

    /// The evaluator binds the last challenge and returns the fixed quartet
    /// `[D,S,U,A]`. Unselected D or A is ignored. Publish only after the
    /// evaluator's complete stage work and host checks succeed.
    pub fn finish_rounds<T, E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: F128,
        evaluate: impl FnOnce() -> Result<([F128; 4], T), E>,
    ) -> Result<T, SumcheckError<F128>> {
        let selection = self
            .selection
            .as_ref()
            .ok_or_else(|| value_error(ValEvaluationError::NotConfigured))?;
        if self.next != Some(self.log_t) {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.log_t,
                got: self.next.unwrap_or(0),
            });
        }
        self.next = None;
        let ([d, store, inc, a], output) = evaluate().map_err(SumcheckError::backend)?;
        let lt = self.lt.terminal(bind).map_err(value_error)?;
        let register_coefficients = self.registers.as_ref().map_or([ONE, ZERO], |(_, c)| *c);
        let registers = ValueTerminal::registers(lt, d, store, inc, register_coefficients);
        let coefficients = self.coefficients.unwrap_or([ZERO; 2]);
        let mut ram = ValueTerminal::ram(lt, a, store, inc, coefficients);
        if let Some(weight) = self.protection {
            let equality = self.lt.equality(weight, bind).map_err(value_error)?;
            ram.native_claim += coefficients[0] * equality * store * inc;
        }
        let _ = self.terminal.set(ValueFinished {
            bind,
            store,
            inc,
            pair: None,
            terminals: [
                selection.registers.map(|_| registers),
                selection.ram.map(|_| ram),
            ],
        });
        self.branches = None;
        Ok(output)
    }

    pub fn final_native_claim(&self, slot: usize) -> Result<F128, SumcheckError<F128>> {
        native_claim(&self.terminal, slot)
    }
}
