//! Value evaluations for the experiment in RV64I hash-based Jolt over binary fields.
//! The register relation proves `sum_j (c_val*lt(j,r_cycle)+c_final)*Rd[j]*(1+S[j])*U[j]`;
//! the RAM relation proves `sum_j (c_val*lt(j,r_cycle)+c_final)*(Ra[j]*S[j]*U[j]+W[j])`,
//! where the sparse `W` sums the scoped read's port write columns.
//! One registered round group owns both relations and sends the outer-weighted
//! sum of the selected relations' quartics. Factors extend independently, with
//! cycle variables bound low to high.
//! A zero store factor reduces a pair to the register cubic; its native RAM
//! nodes and both quartic leading terms vanish. Other pairs use three
//! quadratics. The at most quadratic `W` legs are summed over occupied entries.

mod columns;
pub mod engine;
mod products;

use columns::{bind_value, DenseBind, DenseColumn, Selectors};
use products::{write_sums, FactoredLt, Products, ProtectionRound};

use crate::error::BinaryJoltKernelError;
use crate::memory::{MemoryTrace, RegisterStore};
use crate::par::{CycleChunks, ParError};
use crate::ram::ports::Sparse;
use crate::ram::RamPortWriteColumn;
use crate::round::eq::{bind_eq, eq_round, eq_table, split_eq};
use crate::round::{coefficients_from_nodes, linear_at_nodes, RoundError};
#[cfg(feature = "allocative")]
use allocative::Allocative;
use jolt_field::F128;
use jolt_kernel_algorithms::lazy_ra::{LazyFoldedRa, LazyRaError, RetainedMemoryPolicy};
use jolt_kernel_algorithms::mem::drop_in_background_thread;
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{
    GroupMemberInput, GroupedRounds, ProveRounds, RoundGroupKey, RoundGroupMember, SumcheckError,
};
use std::sync::{Arc, OnceLock};
use thiserror::Error;

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

/// Invalid cycle tables, register/cycle points, shared machinery geometry, or
/// a group configuration, round, or acknowledgement out of order.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ValEvaluationError {
    #[error("increment table has {actual} elements, expected {expected}")]
    IncLength { expected: usize, actual: usize },
    #[error("RAM address table has {actual} elements, expected {expected}")]
    RaLength { expected: usize, actual: usize },
    #[error("each port write column must list strictly increasing cycles below the trace length")]
    WriteColumns,
    #[error("point has {actual} coordinates, expected {expected}")]
    PointLength { expected: usize, actual: usize },
    #[error("each relation must be registered once, before configuration")]
    Registration,
    #[error(transparent)]
    Round(#[from] RoundError),
    #[error(transparent)]
    Lazy(#[from] LazyRaError),
    #[error(transparent)]
    Geometry(#[from] ParError),
    #[error("value members run only through their registered round group")]
    GroupExecutionRequired,
    #[error("value group configured without members")]
    EmptyGroup,
    #[error("value group is already configured")]
    AlreadyConfigured,
    #[error("value group is not configured")]
    NotConfigured,
    #[error("value group slot {slot} is neither registers (0) nor RAM (1)")]
    InvalidGroupSlot { slot: usize },
    /// The slot was never registered, or configuration released its
    /// registration by not selecting it.
    #[error("value group slot {slot} has no selected registration")]
    UnregisteredGroupSlot { slot: usize },
    #[error("value group slot {slot} is selected twice")]
    DuplicateGroupSlot { slot: usize },
    #[error("round {round} received a previous challenge on the first round")]
    UnexpectedPreviousChallenge { round: usize },
    #[error("round {round} requires the previous round's challenge")]
    MissingPreviousChallenge { round: usize },
    #[error("value group has not finished")]
    Unfinished,
    #[error("value member has not acknowledged its group's finish")]
    MemberUnfinished,
    #[error("final challenge differs from the one the group finished with")]
    FinalChallengeMismatch,
}

fn value_error(error: ValEvaluationError) -> SumcheckError<F128> {
    BinaryJoltKernelError::from(error).into()
}

/// Quartic node sums `[at 0, at 2, at 3, leading]` of each relation's terms.
/// The RAM-final term is cubic, so it has no leading entry.
#[derive(Clone, Copy, Default)]
struct Sums<T> {
    registers: [T; 4],
    ram_value: [T; 4],
    ram_final: [T; 3],
}

#[derive(Clone, Copy)]
enum ValEvaluationSlot {
    Registers,
    Ram,
}
impl ValEvaluationSlot {
    fn from_index(slot: usize) -> Result<Self, ValEvaluationError> {
        match slot {
            0 => Ok(Self::Registers),
            1 => Ok(Self::Ram),
            _ => Err(ValEvaluationError::InvalidGroupSlot { slot }),
        }
    }
    fn index(self) -> usize {
        match self {
            Self::Registers => 0,
            Self::Ram => 1,
        }
    }
}

fn selected_members(
    members: &[GroupMemberInput<F128>],
) -> Result<[Option<F128>; 2], ValEvaluationError> {
    let mut selected = [None; 2];
    for member in members {
        let slot = ValEvaluationSlot::from_index(member.slot)?.index();
        if selected[slot].replace(member.coefficient).is_some() {
            return Err(ValEvaluationError::DuplicateGroupSlot { slot });
        }
    }
    if selected == [None; 2] {
        return Err(ValEvaluationError::EmptyGroup);
    }
    Ok(selected)
}

fn weighted_value_nodes(
    registers: [F128; 4],
    ram_value: [F128; 4],
    ram_final: [F128; 3],
    register_outer: Option<F128>,
    ram: Option<(F128, [F128; 2])>,
) -> [F128; 4] {
    std::array::from_fn(|i| {
        let registers = register_outer.map_or(ZERO, |outer| outer * registers[i]);
        let ram = ram.map_or(ZERO, |(outer, [c_val, c_final])| {
            let ram_final = if i == 3 { ZERO } else { ram_final[i] };
            outer * (c_val * ram_value[i] + c_final * ram_final)
        });
        registers + ram
    })
}

struct ValueTerminal {
    factor: F128,
    native_claim: F128,
}
impl ValueTerminal {
    fn registers(lt: F128, rd: F128, store: F128, inc: F128, [c_val, c_final]: [F128; 2]) -> Self {
        Self {
            factor: rd,
            native_claim: (c_val * lt + c_final) * rd * (ONE + store) * inc,
        }
    }

    fn ram(lt: F128, ra: F128, store: F128, inc: F128, [c_val, c_final]: [F128; 2]) -> Self {
        Self {
            factor: ra,
            native_claim: (c_val * lt + c_final) * ra * store * inc,
        }
    }
}
/// Published once, by the group's finish; members read it at acknowledgement.
/// `terminals` holds each selected relation's terminal at its slot index.
struct ValueFinished {
    bind: F128,
    store: F128,
    inc: F128,
    terminals: [Option<ValueTerminal>; 2],
    pair: Option<[F128; 2]>,
}
impl ValueFinished {
    fn published(cell: &OnceLock<Self>) -> Result<&Self, SumcheckError<F128>> {
        cell.get()
            .ok_or_else(|| value_error(ValEvaluationError::Unfinished))
    }

    fn terminal(&self, slot: ValEvaluationSlot) -> Result<&ValueTerminal, SumcheckError<F128>> {
        self.terminals[slot.index()].as_ref().ok_or_else(|| {
            value_error(ValEvaluationError::UnregisteredGroupSlot { slot: slot.index() })
        })
    }
}

fn native_claim(cell: &OnceLock<ValueFinished>, slot: usize) -> Result<F128, SumcheckError<F128>> {
    let slot = ValEvaluationSlot::from_index(slot).map_err(value_error)?;
    Ok(ValueFinished::published(cell)?.terminal(slot)?.native_claim)
}

struct RegisterRegistration {
    pair: Option<PairWrites>,
    columns: LazyFoldedRa<F128, Selectors>,
    coefficients: [F128; 2],
}

/// Registration state. `store` is the store-only selector column, used unless
/// registers are selected; `registers` is the two-column `Rd`, `S` selector.
struct Registrations {
    source: Arc<RegisterStore>,
    store: LazyFoldedRa<F128, Selectors>,
    registers: Option<RegisterRegistration>,
    lt: FactoredLt,
    inc: Arc<Vec<F128>>,
    ram: Option<RamRelation>,
    r_cycle: Vec<F128>,
}
impl Registrations {
    /// Checks every selected slot, then builds the configured relations and
    /// releases the rest: an unselected `Rd` column or RAM table. On error the
    /// registrations come back unchanged.
    fn select(
        self: Box<Self>,
        members: &[GroupMemberInput<F128>],
    ) -> Result<Running, (Box<Self>, ValEvaluationError)> {
        let [registers, ram] = match selected_members(members) {
            Ok(selected) => selected,
            Err(error) => return Err((self, error)),
        };
        let missing = [
            registers.is_some() && self.registers.is_none(),
            ram.is_some() && self.ram.is_none(),
        ];
        if let Some(slot) = missing.iter().position(|&missing| missing) {
            return Err((self, ValEvaluationError::UnregisteredGroupSlot { slot }));
        }
        let (selectors, registers) = match registers.zip(self.registers) {
            Some((outer, registration)) => (
                registration.columns,
                Some(RegisterRelation {
                    outer,
                    coefficients: registration.coefficients,
                    pair: registration.pair,
                }),
            ),
            None => (self.store, None),
        };
        Ok(Running {
            selectors,
            registers,
            ram: ram.zip(self.ram),
            lt: self.lt,
            inc: DenseColumn::Unbound(self.inc),
            next: 0,
        })
    }
}

/// The register relation's outer batching coefficient and `[c_val, c_final]`.
struct RegisterRelation {
    outer: F128,
    coefficients: [F128; 2],
    pair: Option<PairWrites>,
}

struct PairWrites {
    destination: LazyFoldedRa<F128, Selectors>,
    increments: Sparse,
}

impl PairWrites {
    fn bind(&mut self, challenge: F128) -> Result<(), ValEvaluationError> {
        self.destination
            .bind_with_memory_policy(challenge, RetainedMemoryPolicy::Retain)?;
        self.increments.bind(challenge);
        Ok(())
    }

    fn sums(
        &self,
        lt: &FactoredLt,
        [c_val, c_final]: [F128; 2],
    ) -> Result<[F128; 3], SumcheckError<F128>> {
        let mut sums = [ZERO; 3];
        for (index, [inc_lo, inc_hi]) in self.increments.pairs() {
            let (rd_lo, rd_hi) = self.destination_pair(index)?;
            let (lt_lo, lt_hi) = lt.pair(index).map_err(RoundError::from)?;
            let weight = [c_val * lt_lo + c_final, c_val * (lt_lo + lt_hi)];
            sums[0] += weight[0] * rd_lo * inc_lo;
            let weights = linear_at_nodes(weight);
            let dest = linear_at_nodes([rd_lo, rd_lo + rd_hi]);
            let delta = linear_at_nodes([inc_lo, inc_lo + inc_hi]);
            sums[1] += weights[0] * dest[0] * delta[0];
            sums[2] += weights[1] * dest[1] * delta[1];
        }
        Ok(sums)
    }

    fn destination_pair(&self, index: usize) -> Result<(F128, F128), SumcheckError<F128>> {
        let mut pair = [(ZERO, ZERO); 1];
        self.destination
            .lo_hi_all(index, &mut pair)
            .map_err(ValEvaluationError::from)
            .map_err(value_error)?;
        Ok(pair[0])
    }

    fn finish(&self, bind: F128) -> Result<[F128; 2], SumcheckError<F128>> {
        Ok([
            bind_value(self.destination_pair(0)?, bind),
            self.increments.finish(bind),
        ])
    }
}
/// RAM's internal `[c_val, c_final]`, native table and sparse write column
/// `W`, both bound low to high.
struct RamRelation {
    coefficients: [F128; 2],
    column: DenseColumn<Vec<F128>>,
    protection: Option<GruenSplitEqPolynomial<F128>>,
    writes: Sparse,
}
impl RamRelation {
    fn bind(&mut self, challenge: F128) -> Result<(), SumcheckError<F128>> {
        self.writes.bind(challenge);
        if let Some(eq) = &mut self.protection {
            bind_eq(eq, challenge).map_err(BinaryJoltKernelError::from)?;
        }
        Ok(())
    }

    /// The native terminal plus `(c_val*lt+c_final)*W` and, on the history
    /// leg alone, the protection term.
    fn terminal(
        &self,
        lt: F128,
        store: F128,
        inc: F128,
        bind: F128,
    ) -> Result<ValueTerminal, SumcheckError<F128>> {
        let [c_val, c_final] = self.coefficients;
        let ra = self.column.at_last_challenge(bind);
        let mut terminal = ValueTerminal::ram(lt, ra, store, inc, self.coefficients);
        terminal.native_claim += (c_val * lt + c_final) * self.writes.finish(bind);
        if let Some(eq) = &self.protection {
            let endpoints = eq_round(eq)
                .map_err(BinaryJoltKernelError::from)?
                .linear_evals();
            terminal.native_claim += c_val * bind_value(endpoints, bind) * store * inc;
        }
        Ok(terminal)
    }
}

/// Selector values at the final challenge, evaluated from the last pairs
/// without binding; a store-only family leaves the second at zero.
fn last_selectors(
    columns: &LazyFoldedRa<F128, Selectors>,
    bind: F128,
) -> Result<[F128; 2], LazyRaError> {
    let mut pairs = [(ZERO, ZERO); 2];
    columns.lo_hi_all(0, &mut pairs[..columns.num_polys()])?;
    Ok(pairs.map(|pair| bind_value(pair, bind)))
}

/// The selected relations, at least one. `selectors` carry `Rd` before `S`
/// when registers are selected, else `S` alone.
struct Running {
    selectors: LazyFoldedRa<F128, Selectors>,
    registers: Option<RegisterRelation>,
    /// RAM's outer batching coefficient and relation.
    ram: Option<(F128, RamRelation)>,
    lt: FactoredLt,
    inc: DenseColumn<Arc<Vec<F128>>>,
    next: usize,
}
impl Running {
    /// One pass of round sums, fused from round one with the binds of `U` and
    /// `Ra` at `bind`, then the sparse `W` legs.
    fn sums(
        &mut self,
        bind: Option<F128>,
        chunk_len: usize,
    ) -> Result<Sums<F128>, SumcheckError<F128>> {
        let (column, protection, writes) = match &mut self.ram {
            Some((_, ram)) => (
                Some(&mut ram.column),
                ram.protection.as_ref(),
                Some(&ram.writes),
            ),
            None => (None, None, None),
        };
        let protection = protection
            .map(|eq| {
                let (zero, one) = eq_round(eq)
                    .map_err(BinaryJoltKernelError::from)?
                    .linear_evals();
                Ok::<_, SumcheckError<F128>>(ProtectionRound {
                    linear: [zero, zero + one],
                    inner: eq.e_in_current(),
                    outer: eq.e_out_current(),
                })
            })
            .transpose()?;
        let registers = self.registers.is_some();
        let cycles = self.inc.values().len() >> usize::from(bind.is_some());
        let columns = self
            .selectors
            .round_reader(cycles, 1 + usize::from(registers))
            .map_err(ValEvaluationError::from)
            .map_err(value_error)?;
        let register_coefficients = self
            .registers
            .as_ref()
            .map_or([ONE, ZERO], |relation| relation.coefficients);
        let products = Products {
            columns,
            lt: &self.lt,
            registers,
            protection,
        };
        let mut sums = match bind {
            None => products.accumulate(
                self.inc.values(),
                column.as_ref().map(|column| column.values()),
                chunk_len,
            ),
            Some(challenge) => self.inc.bind_with(|inc, next_inc| {
                let mut accumulate = |ra: Option<(&[F128], &mut [F128])>| {
                    products.bind_accumulate(DenseBind { inc, next_inc, ra }, challenge, chunk_len)
                };
                match column {
                    Some(column) => column.bind_with(|ra, next_ra| accumulate(Some((ra, next_ra)))),
                    None => accumulate(None),
                }
            }),
        }
        .map_err(RoundError::from)?
        .into_sums(register_coefficients);
        if let Some((coefficients, pair)) = self
            .registers
            .as_ref()
            .and_then(|reg| reg.pair.as_ref().map(|pair| (reg.coefficients, pair)))
        {
            for (native, high) in sums
                .registers
                .iter_mut()
                .zip(pair.sums(&self.lt, coefficients)?)
            {
                *native += high;
            }
        }
        if let Some(writes) = writes {
            write_sums(writes, &self.lt, &mut sums).map_err(RoundError::from)?;
        }
        Ok(sums)
    }

    /// Nodes of the weighted quartic; an unselected relation contributes zero.
    fn nodes(&self, sums: &Sums<F128>) -> [F128; 4] {
        weighted_value_nodes(
            sums.registers,
            sums.ram_value,
            sums.ram_final,
            self.registers.as_ref().map(|registers| registers.outer),
            self.ram
                .as_ref()
                .map(|(outer, ram)| (*outer, ram.coefficients)),
        )
    }

    /// Terminal factors and unweighted native claims at the final challenge,
    /// evaluated from the last pairs without binding.
    fn finish(&self, bind: F128) -> Result<ValueFinished, SumcheckError<F128>> {
        let lt = bind_value(self.lt.pair(0).map_err(RoundError::from)?, bind);
        let inc = self.inc.at_last_challenge(bind);
        let selectors = last_selectors(&self.selectors, bind)
            .map_err(ValEvaluationError::from)
            .map_err(value_error)?;
        let store = selectors[usize::from(self.registers.is_some())];
        let pair = self
            .registers
            .as_ref()
            .and_then(|reg| reg.pair.as_ref())
            .map(|pair| pair.finish(bind))
            .transpose()?;
        let registers = self.registers.as_ref().map(|relation| {
            let mut terminal =
                ValueTerminal::registers(lt, selectors[0], store, inc, relation.coefficients);
            if let Some([rd, hi]) = pair {
                let [c_val, c_final] = relation.coefficients;
                terminal.native_claim += (c_val * lt + c_final) * rd * hi;
            }
            terminal
        });
        let ram = self
            .ram
            .as_ref()
            .map(|(_, relation)| relation.terminal(lt, store, inc, bind))
            .transpose()?;
        Ok(ValueFinished {
            bind,
            store,
            inc,
            terminals: [registers, ram],
            pair,
        })
    }
}

enum State {
    Registering(Box<Registrations>),
    Running(Box<Running>),
    Finished,
}

/// One round-order rule for the group's rounds and each member's acknowledgement.
fn check_round(
    next: usize,
    log_t: usize,
    bind: Option<F128>,
    round: usize,
) -> Result<(), SumcheckError<F128>> {
    if round != next || round >= log_t {
        return Err(SumcheckError::WrongNumberOfRounds {
            expected: next,
            got: round,
        });
    }
    match (round, bind) {
        (0, Some(_)) => Err(value_error(
            ValEvaluationError::UnexpectedPreviousChallenge { round },
        )),
        (1.., None) => Err(value_error(ValEvaluationError::MissingPreviousChallenge {
            round,
        })),
        (0, None) | (1.., Some(_)) => Ok(()),
    }
}

/// The registered round group of both value relations: one pass and one bind
/// per cycle round for the selected relations, and one weighted quartic.
/// Register either or both relations, then let the sum-check engine configure
/// the group from the members that advertise its key.
/// Tables and groups must belong to one trace; construction checks geometry,
/// not that association or the protocol meaning of the supplied lifted words.
/// Correct input claims are the caller's; the verifier's final check detects
/// a wrong claim with the sum-check's soundness error.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct ValEvaluationCore {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    state: State,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    key: RoundGroupKey,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    terminal: Arc<OnceLock<ValueFinished>>,
    log_t: usize,
}
impl ValEvaluationCore {
    /// Prepares Store, Lt and the lifted Inc table, retained through round zero.
    /// Releases the full `memory` handle on return, retaining register/store
    /// bytes for lazy factors and registration. `r_cycle` has `log2(T)`
    /// low-first coordinates and is nonempty; Inc has the trace's `T` entries.
    pub fn new(
        memory: Arc<MemoryTrace>,
        inc: Arc<Vec<F128>>,
        r_cycle: &[F128],
    ) -> Result<Self, ValEvaluationError> {
        let cycles = memory.cycles();
        if inc.len() != cycles {
            return Err(ValEvaluationError::IncLength {
                expected: cycles,
                actual: inc.len(),
            });
        }
        let log_t = cycles.ilog2() as usize;
        if r_cycle.len() != log_t {
            return Err(ValEvaluationError::PointLength {
                expected: log_t,
                actual: r_cycle.len(),
            });
        }
        let _ = CycleChunks::new(log_t, 0)?;
        let lt = FactoredLt::new(r_cycle)?;
        let source = Arc::clone(&memory.register_store);
        let store = LazyFoldedRa::try_new(vec![vec![ONE]], Selectors::Store(Arc::clone(&source)))?;
        Ok(Self {
            state: State::Registering(Box::new(Registrations {
                source,
                store,
                registers: None,
                lt,
                inc,
                ram: None,
                r_cycle: r_cycle.to_vec(),
            })),
            key: RoundGroupKey::default(),
            terminal: Arc::new(OnceLock::new()),
            log_t,
        })
    }

    /// Registers the register relation at the configuration's low-first
    /// address coordinates, with the verifier's `[c_val, c_final]`. Each
    /// relation registers once, before configuration.
    pub fn registers(
        &mut self,
        a_reg: &[F128],
        coefficients: [F128; 2],
    ) -> Result<ValEvaluationMember, ValEvaluationError> {
        self.registers_with_pair(a_reg, coefficients, None)
    }

    pub fn registers_with_pair(
        &mut self,
        a_reg: &[F128],
        coefficients: [F128; 2],
        high: Option<Vec<(usize, F128)>>,
    ) -> Result<ValEvaluationMember, ValEvaluationError> {
        let State::Registering(registrations) = &mut self.state else {
            return Err(ValEvaluationError::Registration);
        };
        if registrations.registers.is_some() {
            return Err(ValEvaluationError::Registration);
        }
        if a_reg.len() != registrations.source.configuration().log_register_count() {
            return Err(ValEvaluationError::PointLength {
                expected: registrations.source.configuration().log_register_count(),
                actual: a_reg.len(),
            });
        }
        let weights = eq_table(a_reg, None);
        let pair = high
            .map(|increments| {
                let increments = Sparse::from_ordered(increments, registrations.source.cycles())
                    .ok_or(ValEvaluationError::WriteColumns)?;
                let reflected = weights
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|pair| pair.iter().rev().copied())
                    .collect();
                let destination = LazyFoldedRa::try_new(
                    vec![reflected],
                    Selectors::Destination(Arc::clone(&registrations.source)),
                )?;
                Ok::<_, ValEvaluationError>(PairWrites {
                    destination,
                    increments,
                })
            })
            .transpose()?;
        registrations.registers = Some(RegisterRegistration {
            pair,
            columns: LazyFoldedRa::try_new(
                vec![weights, vec![ONE]],
                Selectors::Registers(Arc::clone(&registrations.source)),
            )?,
            coefficients,
        });
        Ok(self.member(ValEvaluationSlot::Registers))
    }

    /// Registers the RAM relation with its owned unbound `T`-entry address
    /// table, the scoped read's write columns at the same address and bit
    /// points, and `[c_val, c_final]`. A column lists one family's increasing
    /// cycles `j` with `sum eq(a_ram,k)*lift(delta)` over its writes at `j`;
    /// the relation adds `(c_val*lt(j,r_cycle)+c_final)*sum_P W_P(j)`. A
    /// protection weight adds `c_val*weight*eq(r_cycle,j)*S(j)*U(j)`.
    pub fn ram(
        &mut self,
        ram_ra: Vec<F128>,
        writes: impl AsRef<[RamPortWriteColumn]>,
        coefficients: [F128; 2],
        protection_weight: Option<F128>,
    ) -> Result<ValEvaluationMember, ValEvaluationError> {
        let State::Registering(registrations) = &mut self.state else {
            return Err(ValEvaluationError::Registration);
        };
        if registrations.ram.is_some() {
            return Err(ValEvaluationError::Registration);
        }
        if ram_ra.len() != registrations.inc.len() {
            return Err(ValEvaluationError::RaLength {
                expected: registrations.inc.len(),
                actual: ram_ra.len(),
            });
        }
        let writes = Sparse::sum_columns(writes.as_ref(), ram_ra.len())
            .ok_or(ValEvaluationError::WriteColumns)?;
        registrations.ram = Some(RamRelation {
            column: DenseColumn::Unbound(ram_ra),
            coefficients,
            protection: protection_weight
                .map(|weight| split_eq(&registrations.r_cycle, Some(weight)))
                .transpose()?,
            writes,
        });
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
}

impl GroupedRounds<F128> for ValEvaluationCore {
    fn key(&self) -> &RoundGroupKey {
        &self.key
    }

    /// Validates the whole selection before releasing unselected registrations.
    /// Input claims are unused: claims are never cached.
    fn configure(&mut self, members: &[GroupMemberInput<F128>]) -> Result<(), SumcheckError<F128>> {
        match std::mem::replace(&mut self.state, State::Finished) {
            State::Registering(registrations) => match registrations.select(members) {
                Ok(running) => {
                    self.state = State::Running(Box::new(running));
                    Ok(())
                }
                Err((registrations, error)) => {
                    self.state = State::Registering(registrations);
                    Err(value_error(error))
                }
            },
            state @ (State::Running(_) | State::Finished) => {
                self.state = state;
                Err(value_error(ValEvaluationError::AlreadyConfigured))
            }
        }
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let running = match &mut self.state {
            State::Registering(_) => return Err(value_error(ValEvaluationError::NotConfigured)),
            State::Running(running) => &mut **running,
            State::Finished => {
                return Err(SumcheckError::WrongNumberOfRounds {
                    expected: self.log_t,
                    got: round,
                })
            }
        };
        check_round(running.next, self.log_t, bind, round)?;
        let geometry =
            CycleChunks::new(self.log_t, round + 1).map_err(BinaryJoltKernelError::from)?;
        if let Some(challenge) = bind {
            // The selectors' index source is the shared register store, so
            // their switch to dense frees no allocator pages worth purging.
            running
                .selectors
                .bind_with_memory_policy(challenge, RetainedMemoryPolicy::Retain)
                .map_err(ValEvaluationError::from)
                .map_err(value_error)?;
            running.lt.bind(challenge).map_err(RoundError::from)?;
            if let Some(pair) = running.registers.as_mut().and_then(|reg| reg.pair.as_mut()) {
                pair.bind(challenge).map_err(value_error)?;
            }
            if let Some((_, ram)) = &mut running.ram {
                ram.bind(challenge)?;
            }
        }
        let sums = running.sums(bind, geometry.chunk_len())?;
        running.next = round + 1;
        let nodes = running.nodes(&sums);
        let coefficients = coefficients_from_nodes(
            4,
            nodes[0],
            nodes[3],
            previous_claim + nodes[0],
            &nodes[1..3],
        )
        .map_err(BinaryJoltKernelError::from)?;
        Ok(UnivariatePoly::new(coefficients))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        let running = match &self.state {
            State::Registering(_) => return Err(value_error(ValEvaluationError::NotConfigured)),
            State::Running(running) => running,
            State::Finished => {
                return Err(SumcheckError::WrongNumberOfRounds {
                    expected: self.log_t,
                    got: self.log_t + 1,
                })
            }
        };
        if running.next != self.log_t {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.log_t,
                got: running.next,
            });
        }
        let finished = running.finish(bind)?;
        drop_in_background_thread(std::mem::replace(&mut self.state, State::Finished));
        // Only this Running-to-Finished transition publishes, so the cell is
        // empty here and `set` cannot fail.
        let _ = self.terminal.set(finished);
        Ok(())
    }

    fn final_native_claim(&self, slot: usize) -> Result<F128, SumcheckError<F128>> {
        native_claim(&self.terminal, slot)
    }
}

enum Progress {
    Round(usize),
    /// `[factor, Store, Inc]`, read from the published terminal at this
    /// member's own finish acknowledgement.
    Finished([F128; 3]),
}

/// One relation of the value group. It never runs rounds itself: it advertises
/// the group and tracks its own acknowledgements; claims are never cached.
pub struct ValEvaluationMember {
    terminal: Arc<OnceLock<ValueFinished>>,
    key: RoundGroupKey,
    slot: ValEvaluationSlot,
    log_t: usize,
    progress: Progress,
}
impl ValEvaluationMember {
    pub fn final_pair(&self) -> Result<Option<[F128; 2]>, ValEvaluationError> {
        let _ = self.final_values()?;
        Ok(self
            .terminal
            .get()
            .ok_or(ValEvaluationError::Unfinished)?
            .pair)
    }

    /// Registers return `[Rd, S, U]`, RAM returns `[Ra, S, U]` at the common
    /// cycle point, once this member acknowledged its group's finish.
    pub fn final_values(&self) -> Result<[F128; 3], ValEvaluationError> {
        match self.progress {
            Progress::Finished(values) => Ok(values),
            Progress::Round(_) => Err(ValEvaluationError::MemberUnfinished),
        }
    }
}

impl ProveRounds<F128> for ValEvaluationMember {
    fn num_rounds(&self) -> usize {
        self.log_t
    }
    fn prove_round(
        &mut self,
        _bind: Option<F128>,
        _round: usize,
        _claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Err(value_error(ValEvaluationError::GroupExecutionRequired))
    }
    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        Err(value_error(ValEvaluationError::GroupExecutionRequired))
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        Some(RoundGroupMember {
            key: self.key.clone(),
            slot: self.slot.index(),
        })
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        let next = match self.progress {
            Progress::Round(next) => next,
            Progress::Finished(_) => self.log_t,
        };
        check_round(next, self.log_t, bind, round)?;
        self.progress = Progress::Round(round + 1);
        Ok(())
    }
    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match self.progress {
            Progress::Round(next) if next == self.log_t => {}
            Progress::Round(next) => {
                return Err(SumcheckError::WrongNumberOfRounds {
                    expected: self.log_t,
                    got: next,
                })
            }
            Progress::Finished(_) => {
                return Err(SumcheckError::WrongNumberOfRounds {
                    expected: self.log_t,
                    got: self.log_t + 1,
                })
            }
        }
        let finished = ValueFinished::published(&self.terminal)?;
        if finished.bind != bind {
            return Err(value_error(ValEvaluationError::FinalChallengeMismatch));
        }
        let terminal = finished.terminal(self.slot)?;
        self.progress = Progress::Finished([terminal.factor, finished.store, finished.inc]);
        Ok(())
    }
}
