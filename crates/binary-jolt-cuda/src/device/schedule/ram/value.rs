//! The folded RAM relation of `ram_val_evaluation`:
//! `Σ_j (c_val lt(j, r) + c_final) Ra(j) S(j) U(j) + c_val pw eq(r, j) S(j) U(j)`
//! over the cycle bits, low first, where `Ra(j) = eq(a_ram, addr_j)`, `S` is the
//! store flag and `U` the lifted increment.
//!
//! Round `m` splits `lt` and `eq` at the bound prefix: with `E(y) = eq(y, r_{>m})`
//! and `L(y) = lt(y, r_{>m})` over the unbound suffix `y`,
//! `lt = L(y) + E(y) ((1 + X) r_m + α eq(X, r_m))` and `eq = β eq(X, r_m) E(y)`,
//! where `α = lt(ρ, r_{<m})` and `β = eq(ρ, r_{<m})` at the bound prefix `ρ`.
//! The suffix tables split `y` into halves as the two-column rounds do; the
//! device keeps `α` and `β` in the scratch. Each round sends the quartic's
//! `[c0, c2, c3, c4]` times the batching coefficient, and the outputs are
//! `[Ra, S, U]` at the bound point.

use std::ffi::c_void;
use std::ptr;

use binary_jolt_transcript::schedule::Failure;
use jolt_field::{One, F128};

use super::ports::Projected;
use super::{
    bank_fields, disjoint, launch_all, point_fields, point_lo_bits, producer, reset, writes_a,
    Kernels, Kind, Launch, Member, Mode, RamPlan, RamStep, RamTrace, TerminalArgs, ValueArgs,
    MAX_POINT_BITS, SCRATCH_FIELDS,
};
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status};
use crate::device::schedule::outer::{equality, Slots, Table};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ProofContext};

/// The RAM value relation over `log_t` cycle variables, alone in a schedule
/// that draws the batching coefficient first.
pub fn value_member(log_t: usize) -> Member {
    Member {
        kind: Kind::Value,
        coefficient: 0,
        point: 0,
        address_bits: 0,
        first: 0,
        rounds: log_t,
    }
}

/// `lt(y, point)` for every `y`, coordinate `k` paired with bit `k` of `y` and
/// the highest bit most significant.
pub fn less_than(point: &[F128]) -> Vec<F128> {
    let one = F128::one();
    let mut table = vec![F128::from_raw(0)];
    for &r in point {
        let low: Vec<_> = table.iter().map(|&lt| r + (one + r) * lt).collect();
        let high: Vec<_> = table.iter().map(|&lt| r * lt).collect();
        table = low;
        table.extend(high);
    }
    table
}

/// Each round's suffix tables at `r`, concatenated: for round `m` the suffix
/// `r_{>m}` splits into a low half of `la` and a high half of `lb` coordinates,
/// and the table holds `eq` then `lt` over each half. Returns the table and each
/// round's `(ea, la, eb, lb)`, which are [`value_windows`].
pub fn value_suffix(r: &[F128]) -> (Vec<F128>, Vec<[usize; 4]>) {
    let mut table = Vec::new();
    for round in 0..r.len() {
        let suffix = &r[round + 1..];
        let (low, high) = suffix.split_at(suffix.len() / 2);
        for half in [low, high] {
            table.extend(equality(half));
            table.extend(less_than(half));
        }
    }
    (table, value_windows(r.len()))
}

/// The value-independent windows of [`value_suffix`] for `rounds` rounds.
pub fn value_windows(rounds: usize) -> Vec<[usize; 4]> {
    super::suffix_windows(rounds)
        .into_iter()
        .map(|[lo, a, hi, b]| [2 * lo, a, 2 * hi, b])
        .collect()
}

/// The same affine table is read in two layouts: RAM uses separate equality
/// and less-than runs and the register engine uses adjacent (lt, eq) pairs.
pub(crate) struct ValueSetup<'a> {
    pub cycle: &'a DeviceTable<F128>,
    pub address: &'a DeviceTable<F128>,
    pub suffix: &'a DeviceTable<F128>,
    pub register_lt: &'a DeviceTable<F128>,
    pub weights: &'a DeviceTable<F128>,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct Half {
    offset: u32,
    start: u32,
    bits: u32,
}

#[repr(C)]
struct SetupArgs {
    cycle: *const c_void,
    address: *const c_void,
    suffix: Handle,
    register_lt: Handle,
    weights: Handle,
    halves: ValueHalves,
    rounds: u32,
    address_bits: u32,
}

fn halves(start: usize, [lo, a, hi, b]: [usize; 4]) -> [Half; 2] {
    [
        Half {
            offset: lo as u32,
            start: start as u32,
            bits: a as u32,
        },
        Half {
            offset: hi as u32,
            start: (start + a) as u32,
            bits: b as u32,
        },
    ]
}

pub(super) type ValueHalves = [[Half; 2]; MAX_POINT_BITS + 1];

pub(super) fn setup_halves(windows: &[[usize; 4]], address_bits: usize) -> ValueHalves {
    let mut table = [[Half::default(); 2]; MAX_POINT_BITS + 1];
    for (round, &window) in windows.iter().enumerate() {
        table[round] = halves(round + 1, window);
    }
    let lo = point_lo_bits(address_bits);
    table[windows.len()] = halves(0, [0, lo, 1 << lo, address_bits - lo]);
    table
}

pub(crate) fn suffix_fields(rounds: usize) -> Result<usize, ScheduleError> {
    Ok(2 * super::suffix_fields(rounds)?)
}

impl ValueSetup<'_> {
    pub(crate) fn launch(
        &self,
        ctx: &ProofContext,
        address_bits: usize,
    ) -> Result<Vec<[usize; 4]>, ScheduleError> {
        let rounds = self.cycle.len();
        let fields = suffix_fields(rounds)?;
        let inputs = [
            self.cycle,
            self.address,
            self.suffix,
            self.register_lt,
            self.weights,
        ];
        if !(1..=MAX_POINT_BITS).contains(&address_bits)
            || self.address.len() < address_bits
            || self.weights.len() < point_fields(address_bits)
            || self.suffix.len() < fields
            || self.register_lt.len() < fields
            || self.suffix.is_read_only()
            || self.register_lt.is_read_only()
            || self.weights.is_read_only()
            || !disjoint(inputs.into_iter().map(Table::region))
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let windows = value_windows(rounds);
        let args = SetupArgs {
            cycle: self.cycle.device(),
            address: self.address.device(),
            suffix: self.suffix.device_mut(),
            register_lt: self.register_lt.device_mut(),
            weights: self.weights.device_mut(),
            halves: setup_halves(&windows, address_bits),
            rounds: rounds as u32,
            address_bits: address_bits as u32,
        };
        ctx.launch("bjg_ram_value_setup", inputs.into_iter(), |stream| {
            // SAFETY: each CTA owns one checked half of the leased output tables.
            unsafe { bjg_ram_value_setup(&raw const args, stream) }
        })?;
        Ok(windows)
    }
}

#[cfg(feature = "cuda")]
extern "C" {
    fn bjg_ram_value_setup(args: *const SetupArgs, stream: Handle) -> Status;
}

#[cfg(not(feature = "cuda"))]
unsafe fn bjg_ram_value_setup(_: *const SetupArgs, _: Handle) -> Status {
    ERROR_NO_DEVICE
}

/// The relation's constants as [`ValueTables::params`] holds them.
pub fn value_params(c_val: F128, c_final: F128, protection_weight: F128) -> [F128; 3] {
    [c_val, c_final, c_val * protection_weight]
}

/// Device storage of the folded value relation.
#[derive(Clone, Copy)]
pub struct ValueTables<'a> {
    /// Bank `a`, `[Ra, S, U]`, with the first of [`super::bank_fields`] fields per column.
    pub a: [&'a DeviceTable<F128>; 3],
    /// Bank `b`, with the second of [`super::bank_fields`] fields per column.
    pub b: [&'a DeviceTable<F128>; 3],
    /// `r_cycle`, one field per cycle bit.
    pub r_cycle: &'a DeviceTable<F128>,
    /// The table of [`value_suffix`] at `r_cycle`.
    pub suffix: &'a DeviceTable<F128>,
    /// The three fields of [`value_params`].
    pub params: &'a DeviceTable<F128>,
    /// The checked trace over the plan's rounds; its address bits are those
    /// of `a_ram`.
    pub trace: &'a RamTrace,
    /// The lifted increment per cycle.
    pub inc: &'a DeviceTable<F128>,
    /// The point table of [`super::point_table`] at `a_ram`.
    pub weights: &'a DeviceTable<F128>,
    /// [`SCRATCH_FIELDS`] fields this run owns.
    pub scratch: &'a DeviceTable<F128>,
}

/// The regions of [`ValueTables`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueRegions<T> {
    pub(crate) a: [T; 3],
    pub(crate) b: [T; 3],
    pub(crate) r_cycle: T,
    pub(crate) suffix: T,
    pub(crate) params: T,
    pub(crate) trace: T,
    pub(crate) inc: T,
    pub(crate) weights: T,
    pub(crate) scratch: T,
    pub(crate) address_bits: usize,
}

impl<T: Table> ValueRegions<T> {
    fn all(&self) -> impl Iterator<Item = T> + '_ {
        let banks = self.a.iter().chain(&self.b).copied();
        banks.chain([
            self.r_cycle,
            self.suffix,
            self.params,
            self.trace,
            self.inc,
            self.weights,
            self.scratch,
        ])
    }

    fn bank(&self, step: &impl Slots<T>, a: bool) -> Result<[*const c_void; 3], Failure> {
        let [x, y, z] = if a { self.a } else { self.b };
        Ok([step.input(x)?, step.input(y)?, step.input(z)?])
    }

    fn valid(&self, rounds: usize, windows: &[[usize; 4]]) -> bool {
        let fields = |table: T| table.region().fields;
        let Some(cycles) = u32::try_from(rounds)
            .ok()
            .and_then(|bits| 1usize.checked_shl(bits))
        else {
            return false;
        };
        let sized = bank_fields(rounds).is_some_and(|[a, b]| {
            self.a.iter().all(|&t| fields(t) >= a) && self.b.iter().all(|&t| fields(t) >= b)
        });
        let written = self.a.iter().chain(&self.b).chain([&self.scratch]);
        let inside = |offset: usize, bits: usize| {
            u32::try_from(bits + 1)
                .ok()
                .and_then(|bits| 1usize.checked_shl(bits))
                .and_then(|len| offset.checked_add(len))
                .is_some_and(|end| end <= fields(self.suffix))
        };
        let fit = windows.len() == rounds
            && windows
                .iter()
                .enumerate()
                .all(|(round, &[ea, la, eb, lb])| {
                    la.checked_add(lb) == Some(rounds - round - 1)
                        && inside(ea, la)
                        && inside(eb, lb)
                });
        sized
            && written.into_iter().all(|t| !t.region().read_only)
            && fields(self.scratch) >= SCRATCH_FIELDS
            && fields(self.r_cycle) == rounds
            && windows == value_windows(rounds)
            && fit
            && fields(self.params) >= 3
            && fields(self.trace)
                .checked_mul(2)
                .is_some_and(|n| n >= cycles)
            && fields(self.inc) >= cycles
            && (1..=MAX_POINT_BITS).contains(&self.address_bits)
            && fields(self.weights) >= point_fields(self.address_bits)
            && disjoint(self.all().map(Table::region))
    }
}

/// The checked launches of a value plan over fixed tables.
pub(crate) struct ValueCore<'a, T> {
    pub(super) plan: &'a RamPlan,
    tables: ValueRegions<T>,
    windows: Vec<[usize; 4]>,
    shared_su: Option<([T; 2], [T; 2])>,
}

impl<'a, T: Table> ValueCore<'a, T> {
    /// Refuses a plan of another kind, whose arity and point the plan fixed,
    /// and tables or windows that [`ValueRegions::valid`] refuses.
    pub(crate) fn new(
        plan: &'a RamPlan,
        tables: ValueRegions<T>,
        windows: Vec<[usize; 4]>,
    ) -> Result<Self, ScheduleError> {
        let member = plan.member();
        let valid = member.kind == Kind::Value && tables.valid(member.rounds, &windows);
        valid
            .then_some(Self {
                plan,
                tables,
                windows,
                shared_su: None,
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// Reuses already-bound `[Store, Inc]` banks from the register value member on
    /// rounds `>= 2` when the batch runs Registers before RAM on the same stream.
    pub(crate) fn with_shared_su(
        plan: &'a RamPlan,
        tables: ValueRegions<T>,
        windows: Vec<[usize; 4]>,
        shared_su: ([T; 2], [T; 2]),
    ) -> Result<Self, ScheduleError> {
        let mut core = Self::new(plan, tables, windows)?;
        let rounds = plan.member().rounds;
        let cycles = 1usize << rounds;
        let (reg_a, reg_b) = shared_su;
        let sized = rounds > 3
            && reg_a.iter().all(|t| t.region().fields >= cycles / 4)
            && reg_b.iter().all(|t| t.region().fields >= cycles / 8)
            && disjoint(tables.all().chain(reg_a).chain(reg_b).map(Table::region));
        if !sized {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        core.shared_su = Some(shared_su);
        Ok(core)
    }

    pub(crate) fn regions(&self) -> Vec<T> {
        let shared = self
            .shared_su
            .into_iter()
            .flat_map(|(a, b)| a.into_iter().chain(b));
        self.tables.all().chain(shared).collect()
    }

    /// Matches the step's op against the plan and enqueues its launches:
    /// round 0 first clears the reduction counter.
    pub(crate) fn enqueue(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
    ) -> Result<(i32, u8), Failure> {
        self.emit(step, kernels, self.plan.step_for(step.index(), step.op())?)
    }

    pub(crate) fn emit(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        local: RamStep,
    ) -> Result<(i32, u8), Failure> {
        let (launches, width) = match local {
            RamStep::Round { round, bind } => {
                let launch = self.round(step, round, bind)?;
                let launches = if round == 0 {
                    vec![reset(step.input(self.tables.scratch)?), launch]
                } else {
                    vec![launch]
                };
                (launches, 4)
            }
            RamStep::Terminal {
                first, len, bind, ..
            } => (vec![self.terminal(step, first, len, bind)?], 0),
        };
        let (_, stream) = step.destination();
        // SAFETY: every address is a leased input, a draw slot or this step's
        // destination, sized and disjoint as `new` checked.
        Ok((unsafe { launch_all(kernels, stream, &launches) }, width))
    }

    fn round(
        &self,
        step: &impl Slots<T>,
        round: usize,
        bind: Option<usize>,
    ) -> Result<Launch, Failure> {
        let tables = &self.tables;
        let member = self.plan.member();
        let rounds = member.rounds;
        let [ea, la, eb, lb] = *self.windows.get(round).ok_or(Failure::TableShape)?;
        let value_mode = match round {
            0 => Mode::Decode,
            1 => Mode::DecodeBind,
            2 => Mode::DecodeBind2,
            _ => Mode::Fused,
        };
        let (from, to) = match value_mode {
            Mode::Fused => {
                let from_a = writes_a(round - 1);
                (tables.bank(step, from_a)?, tables.bank(step, !from_a)?)
            }
            Mode::Decode | Mode::DecodeBind | Mode::DecodeBind2 => {
                (tables.bank(step, true)?, tables.bank(step, false)?)
            }
        };
        let challenge0 = if value_mode == Mode::DecodeBind2 {
            let draw0 = *self.plan.challenges().first().ok_or(Failure::TableShape)?;
            step.draw(draw0)?
        } else {
            ptr::null()
        };
        let shared_su = match (self.shared_su, value_mode) {
            (Some((reg_a, reg_b)), Mode::DecodeBind2 | Mode::Fused) => {
                let [s, u] = if round.is_multiple_of(2) {
                    reg_a
                } else {
                    reg_b
                };
                [step.input(s)?, step.input(u)?]
            }
            _ => [ptr::null(); 2],
        };
        let write = match value_mode {
            Mode::Decode => rounds == 1,
            Mode::DecodeBind => rounds == 2,
            Mode::DecodeBind2 | Mode::Fused => true,
        };
        let (out, _) = step.destination();
        Ok(Launch::Value(ValueArgs {
            a: from,
            b: to,
            suffix: step.input(tables.suffix)?,
            scratch: step.input(tables.scratch)?,
            challenge: bind.map_or(Ok(ptr::null()), |bind| step.draw(bind))?,
            coefficient: step.draw(member.coefficient)?,
            point: step.input(tables.r_cycle)?,
            out: out.cast_const(),
            params: step.input(tables.params)?,
            trace: step.input(tables.trace)?,
            inc: step.input(tables.inc)?,
            weights: step.input(tables.weights)?,
            challenge0,
            shared_su,
            entries: 1 << rounds,
            pairs: 1 << (rounds - round - 1),
            ea: ea as u64,
            eb: eb as u64,
            la: la as u32,
            lb: lb as u32,
            point_lo: point_lo_bits(tables.address_bits) as u32,
            point_bits: tables.address_bits as u32,
            round: round as u32,
            mode: value_mode as u32,
            write: u32::from(write),
            pad: 0,
        }))
    }

    fn terminal(
        &self,
        step: &impl Slots<T>,
        first: usize,
        len: usize,
        bind: usize,
    ) -> Result<Launch, Failure> {
        let last = self.plan.member().rounds - 1;
        let bank = self.tables.bank(step, writes_a(last))?;
        let bank = if let Some((reg_a, reg_b)) = self.shared_su {
            let [s, u] = if last.is_multiple_of(2) { reg_a } else { reg_b };
            [bank[0], step.input(s)?, step.input(u)?]
        } else {
            bank
        };
        let mut tables = [ptr::null(); 3];
        let columns = bank.get(first..first + len).ok_or(Failure::TableShape)?;
        for (slot, column) in tables.iter_mut().zip(columns) {
            *slot = *column;
        }
        let (out, _) = step.destination();
        Ok(Launch::Terminal(TerminalArgs {
            tables,
            challenge: step.draw(bind)?,
            out: out.cast_const(),
            extra: ptr::null(),
            lanes: len as u32,
            pad: 0,
        }))
    }
}

/// The folded RAM value relation.
pub struct FoldedValue<'a> {
    core: ValueCore<'a, &'a DeviceTable<F128>>,
    inputs: Vec<&'a DeviceTable<F128>>,
}

impl<'a> FoldedValue<'a> {
    pub(crate) fn emit_ports(
        &self,
        step: &impl Slots<&'a DeviceTable<F128>>,
        local: RamStep,
        ports: &'a Projected,
    ) -> Result<(i32, u8), Failure> {
        let kernels = ports.kernels(step, local, None, self.core.plan.member().rounds)?;
        self.core.emit(step, &kernels, local)
    }

    /// `windows` are [`value_windows`] of the plan's rounds, and the trace
    /// must be checked over them. Every table must occupy its own device
    /// range; the banks and scratch must be writable.
    pub fn new(
        plan: &'a RamPlan,
        tables: ValueTables<'a>,
        windows: Vec<[usize; 4]>,
    ) -> Result<Self, ScheduleError> {
        if tables.trace.log_t() != plan.member().rounds {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let regions = ValueRegions {
            a: tables.a,
            b: tables.b,
            r_cycle: tables.r_cycle,
            suffix: tables.suffix,
            params: tables.params,
            trace: tables.trace.table(),
            inc: tables.inc,
            weights: tables.weights,
            scratch: tables.scratch,
            address_bits: tables.trace.address_bits(),
        };
        let core = ValueCore::new(plan, regions, windows)?;
        let inputs = core.regions();
        Ok(Self { core, inputs })
    }

    pub(crate) fn with_shared_su(
        plan: &'a RamPlan,
        tables: ValueTables<'a>,
        windows: Vec<[usize; 4]>,
        shared_su: ([&'a DeviceTable<F128>; 2], [&'a DeviceTable<F128>; 2]),
    ) -> Result<Self, ScheduleError> {
        if tables.trace.log_t() != plan.member().rounds {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let regions = ValueRegions {
            a: tables.a,
            b: tables.b,
            r_cycle: tables.r_cycle,
            suffix: tables.suffix,
            params: tables.params,
            trace: tables.trace.table(),
            inc: tables.inc,
            weights: tables.weights,
            scratch: tables.scratch,
            address_bits: tables.trace.address_bits(),
        };
        let core = ValueCore::with_shared_su(plan, regions, windows, shared_su)?;
        let inputs = core.regions();
        Ok(Self { core, inputs })
    }
}

producer!(FoldedValue);

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the oracle uses valid fixed-size field points"
)]
mod tests {
    use super::*;
    use binary_jolt_verifier::points::{eq, eq_index, lt};

    const ZERO: F128 = F128::from_raw(0);
    const ONE: F128 = F128::from_raw(1);

    fn lookup(table: &[F128], [a, l, b, h]: [usize; 4], key: usize) -> (F128, F128) {
        let lo = a + (key & ((1 << l) - 1));
        let hi = b + (key >> l);
        (
            table[lo] * table[hi],
            table[hi + (1 << h)] + table[hi] * table[lo + (1 << l)],
        )
    }

    // keep: (b) equal suffix weights need distinct less-than values at boundary crossings
    #[test]
    fn value_suffix_distinguishes_unequal_keys_with_zero_equality() {
        let (table, windows) = value_suffix(&[ZERO, ONE, ZERO]);
        assert_eq!(lookup(&table, windows[0], 0), (ZERO, ONE));
        assert_eq!(lookup(&table, windows[0], 2), (ZERO, ZERO));
        assert_eq!(lookup(&table, windows[2], 0), (ONE, ZERO));
        assert!(suffix_fields(0).is_err());
        assert!(suffix_fields(33).is_err());
    }

    // keep: (c) Check every T26 suffix split against verifier equality and ordering.
    #[test]
    fn value_suffix_matches_verifier_at_all_rounds() {
        let r: Vec<_> = (0..26).map(|i| F128::from_raw(13 + 71 * i)).collect();
        let (table, windows) = value_suffix(&r);
        assert_eq!(suffix_fields(r.len()).unwrap(), table.len());
        assert_eq!(windows.len(), r.len());
        for (m, window) in windows.into_iter().enumerate() {
            let suffix = &r[m + 1..];
            for cycle in [0_usize, 1, 7, 8, 8191, 8192, 8193, (1 << 26) - 1] {
                let key = cycle >> (m + 1);
                let point: Vec<_> = (0..suffix.len())
                    .map(|i| F128::from_raw(((key >> i) & 1) as u128))
                    .collect();
                let expected = eq_index(suffix, key).unwrap();
                assert_eq!(eq(&point, suffix).unwrap(), expected);
                assert_eq!(
                    lookup(&table, window, key),
                    (expected, lt(&point, suffix).unwrap())
                );
            }
        }
    }

    // keep: (c) the same device grid builds all RAM and register suffix windows on successive points
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn device_value_setup_matches_both_split_layouts() {
        use crate::device::schedule::ram::point_table;
        use crate::device::schedule::registers::value_less_than;
        use crate::device::{Device, Shape};
        let mut shape = Shape::new(0, 1, Vec::new());
        let fields = suffix_fields(26).unwrap();
        let [cycle_id, address_id, suffix_id, lt_id, weights_id] =
            [26, 25, fields, fields, point_fields(25)]
                .map(|n| shape.table::<F128>(n, 0..=0).unwrap());
        let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
        let suffix = ctx.reserve(suffix_id, fields).unwrap();
        let register_lt = ctx.reserve(lt_id, fields).unwrap();
        let weights = ctx.reserve(weights_id, point_fields(25)).unwrap();
        for seed in [5, 11] {
            let point: Vec<_> = (0..26).map(|i| F128::from_raw(i * 17 + seed)).collect();
            let cycle = DeviceTable::from_host(&ctx, cycle_id, &point).unwrap();
            let address = DeviceTable::from_host(&ctx, address_id, &point[1..]).unwrap();
            let setup = ValueSetup {
                cycle: &cycle,
                address: &address,
                suffix: &suffix,
                register_lt: &register_lt,
                weights: &weights,
            };
            assert!(setup.launch(&ctx, 26).is_err());
            let windows = setup.launch(&ctx, 25).unwrap();
            assert_eq!((suffix.to_host().unwrap(), windows), value_suffix(&point));
            assert_eq!(register_lt.to_host().unwrap(), value_less_than(&point));
            assert_eq!(weights.to_host().unwrap(), point_table(&point[1..]));
        }
    }
}
