//! The register value evaluation: `sum_j (c_val lt(j, r_cycle) + c_final) Rd(j)
//! (1 + S(j)) U(j)` with `Rd(j) = eq(a_reg, rd_j)`, the store flag `S` and the lifted
//! increment `U`, over `log T` cycle rounds of degree 4.
//!
//! Cycle rounds 0 to 2 decode the three factors from the operands and increments,
//! round 2 writing bank `a` at a quarter of the cycles; the later rounds fold the banks.
//! At `log T <= 3` the last decoded round writes its two-entry level into the scratch
//! instead, and no bank exists.

use std::ffi::c_void;
use std::ptr;

use binary_jolt_transcript::schedule::{EndState, Failure, Run, Values};
use jolt_field::{One, F128};

use super::launch::{
    launch_all, Cuda, Kernels, Launch, PairedValueDecodeArgs, PairedValueRoundArgs,
    PairedValueTerminalArgs, ValueDecodeArgs, ValueMessageArgs, ValueRoundArgs, ValueTerminalArgs,
};
use super::{
    admit, draws, equality, field, grid, round_windows, validate_directory_live_gf, windows_end,
    writes_a, Adapter, Member, MemberPlan, MemberStep, PreparedMember, Slots, Table,
    INC_MAP_FIELDS, MAX_BLOCKS,
};
use crate::device::schedule::{ProducerStep, ScheduleError, TailMode};
use crate::device::DeviceTable;

const DEGREE: u8 = 4;
/// Cycle rounds that decode the operands rather than read a bank.
const DECODED: usize = 3;
/// Block partials: `G_A` and `G_B`, four coefficients each.
const PARTIALS: usize = 8;
/// The running `lt` prefix's field in the scratch, after the block partials.
const LESS: usize = PARTIALS * MAX_BLOCKS;
/// The scratch's three two-entry columns of the last decoded level, on a shape with
/// no fused round.
const TAIL: usize = LESS + 1;
/// Leading fields of the constants: `[c_val, c_final]`.
const COEFFICIENTS: usize = 2;

/// Fields of each table of a value evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueSizes {
    /// `pack_operands`: four cycles a field.
    pub operands: usize,
    /// The lifted increments, one a cycle.
    pub inc: usize,
    /// [`value_constants`].
    pub constants: usize,
    /// [`value_less_than`].
    pub lt: usize,
    /// Block partials, the running `lt` prefix, then the last decoded level of a
    /// shape with no fused round.
    pub scratch: usize,
    /// Each column of bank `a`: zero on a shape with no fused round.
    pub a: usize,
    /// Each column of bank `b`: zero on a shape with no fused round.
    pub b: usize,
}

impl ValueSizes {
    pub fn new(log_t: usize, bits: usize) -> Self {
        let (cycles, banked) = (1usize << log_t, banked(log_t));
        Self {
            operands: cycles.div_ceil(4),
            inc: cycles,
            constants: COEFFICIENTS + (1 << bits) + log_t,
            lt: windows_end(&windows(log_t), 2),
            scratch: TAIL + 3 * 2,
            a: if banked { cycles / 4 } else { 0 },
            b: if banked { cycles / 8 } else { 0 },
        }
    }
}

/// Whether a value evaluation at `log_t` has a fused round, and so its banks.
fn banked(log_t: usize) -> bool {
    log_t > DECODED
}

fn windows(log_t: usize) -> Vec<[usize; 4]> {
    round_windows(log_t, 2, 0)
}

/// `[c_val, c_final]`, `eq(a_reg, k)` for every register `k`, then `r_cycle`.
pub fn value_constants(coefficients: [F128; 2], a_reg: &[F128], r_cycle: &[F128]) -> Vec<F128> {
    [&coefficients[..], &equality(a_reg), r_cycle].concat()
}

/// Each cycle round `c`'s split `lt` steps over the bits above it: for the low half
/// of `r_cycle[c + 1..]` and then the high half, entry `x` is the pair `(A, B)` with
/// `lt(x', y) = A + B lt(x'', y'')` over those bits, `x''` the bits below.
pub fn value_less_than(r_cycle: &[F128]) -> Vec<F128> {
    let steps = |point: &[F128]| -> Vec<F128> {
        (0..1usize << point.len())
            .flat_map(|x| {
                let (mut a, mut b) = (F128::default(), F128::one());
                for (k, &y) in point.iter().enumerate() {
                    let bit = (x >> k) & 1 == 1;
                    let (shift, scale) = if bit {
                        (F128::default(), y)
                    } else {
                        (y, F128::one() + y)
                    };
                    (a, b) = (shift + scale * a, scale * b);
                }
                [a, b]
            })
            .collect()
    };
    let mut table = Vec::new();
    for cycle in 0..r_cycle.len() {
        let suffix = &r_cycle[cycle + 1..];
        let (lo, hi) = suffix.split_at(suffix.len() / 2);
        table.extend(steps(lo));
        table.extend(steps(hi));
    }
    table
}

/// The tables of a value evaluation, each of at least its [`ValueSizes`] fields and
/// all pairwise disjoint. The run writes the scratch and the banks. A shape with no
/// fused round neither checks, leases nor touches the banks.
#[derive(Clone, Copy, Debug)]
pub struct ValueTables<T> {
    pub operands: T,
    pub inc: T,
    pub constants: T,
    pub lt: T,
    pub scratch: T,
    pub a: [T; 3],
    pub b: [T; 3],
}

impl<T: Copy> ValueTables<T> {
    /// The tables a run uses: the banks only when `banked`.
    fn used(&self, banked: bool) -> Vec<T> {
        let banks = [self.a, self.b].into_iter().flatten();
        [
            self.operands,
            self.inc,
            self.constants,
            self.lt,
            self.scratch,
        ]
        .into_iter()
        .chain(banks.filter(|_| banked))
        .collect()
    }

    fn bank(&self, step: &impl Slots<T>, a: bool) -> Result<[*mut c_void; 3], Failure> {
        let [x, y, z] = if a { self.a } else { self.b };
        Ok([
            step.input(x)?.cast_mut(),
            step.input(y)?.cast_mut(),
            step.input(z)?.cast_mut(),
        ])
    }
}

/// The checked launches of a value plan over fixed tables.
pub(crate) struct ValueCore<'a, T> {
    plan: &'a MemberPlan,
    tables: ValueTables<T>,
    windows: Vec<[usize; 4]>,
}

impl<'a, T: Table> ValueCore<'a, T> {
    /// Refuses a read plan, short or read-only written tables, and overlaps.
    pub(crate) fn new(plan: &'a MemberPlan, tables: ValueTables<T>) -> Result<Self, ScheduleError> {
        let s = ValueSizes::new(plan.log_t(), plan.bits());
        let t = &tables;
        let mut checked = vec![
            (t.operands, s.operands, false),
            (t.inc, s.inc, false),
            (t.constants, s.constants, false),
            (t.lt, s.lt, false),
            (t.scratch, s.scratch, true),
        ];
        if banked(plan.log_t()) {
            checked.extend(t.a.iter().map(|&a| (a, s.a, true)));
            checked.extend(t.b.iter().map(|&b| (b, s.b, true)));
        }
        admit(&checked)?;
        (plan.member() == Member::Value)
            .then(|| Self {
                plan,
                tables,
                windows: windows(plan.log_t()),
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// Matches the step's op against the plan and enqueues its launches.
    pub(crate) fn enqueue(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
    ) -> Result<(i32, u8), Failure> {
        self.emit(step, kernels, self.plan.step_for(step)?)
    }

    fn emit(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        local: MemberStep,
    ) -> Result<(i32, u8), Failure> {
        match local {
            MemberStep::Round { round } => self.round(step, kernels, round),
            MemberStep::Terminal { first, len, .. } => self.terminal(step, kernels, first, len),
        }
    }

    /// The three columns of the last decoded level: bank `a`, or the scratch's tail
    /// on a shape with no fused round.
    fn decoded_level(
        &self,
        step: &impl Slots<T>,
        scratch: *const c_void,
    ) -> Result<[*mut c_void; 3], Failure> {
        if banked(self.plan.log_t()) {
            self.tables.bank(step, true)
        } else {
            Ok([0, 2, 4].map(|k| field(scratch, TAIL + k).cast_mut()))
        }
    }

    fn round(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        cycle: usize,
    ) -> Result<(i32, u8), Failure> {
        let t = &self.tables;
        let (operands, inc) = (step.input(t.operands)?, step.input(t.inc)?);
        let (constants, lt) = (step.input(t.constants)?, step.input(t.lt)?);
        let scratch = step.input(t.scratch)?;
        let decoded = DECODED.min(self.plan.log_t());
        let [lo, lo_bits, hi, _] = *self.windows.get(cycle).ok_or(Failure::TableShape)?;
        let pairs = self.plan.cycles() >> (cycle + 1);
        let blocks = grid(pairs);
        let (out, stream) = step.destination();
        let message = ValueMessageArgs {
            partials: scratch,
            coefficient: step.draw(0)?,
            constants,
            point: field(constants, COEFFICIENTS + self.plan.registers()),
            less: field(scratch, LESS).cast_mut(),
            out,
            bound: if cycle == 0 {
                ptr::null()
            } else {
                step.draw(cycle)?
            },
            blocks: blocks as u64,
            coordinate: cycle as u32,
            reset: u32::from(cycle == 0),
        };
        let (decode, fused);
        let first = if cycle < DECODED {
            decode = ValueDecodeArgs {
                operands,
                inc,
                constants,
                lt,
                partials: scratch.cast_mut(),
                out: if cycle + 1 == decoded {
                    self.decoded_level(step, scratch)?
                } else {
                    [ptr::null_mut(); 3]
                },
                bound: draws(step, 1, cycle)?,
                pairs: pairs as u64,
                lo_offset: lo as u64,
                hi_offset: hi as u64,
                lo_bits: lo_bits as u32,
                cycle: cycle as u32,
                bits: self.plan.bits() as u32,
                blocks: blocks as u32,
            };
            Launch::ValueDecode(&decode)
        } else {
            let from_a = writes_a(cycle - 1, decoded);
            fused = ValueRoundArgs {
                from: t.bank(step, from_a)?.map(<*mut c_void>::cast_const),
                to: t.bank(step, !from_a)?,
                constants,
                lt,
                partials: scratch.cast_mut(),
                challenge: step.draw(cycle)?,
                pairs: pairs as u64,
                lo_offset: lo as u64,
                hi_offset: hi as u64,
                lo_bits: lo_bits as u32,
                blocks: blocks as u32,
            };
            Launch::ValueRound(&fused)
        };
        // SAFETY: every address is a leased input, this step's destination or a draw
        // slot, sized and disjoint as `new` checked; a fused round reads one bank and
        // writes the other.
        let status =
            unsafe { launch_all(kernels, stream, &[first, Launch::ValueMessage(&message)]) };
        Ok((status, DEGREE))
    }

    fn terminal(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        first: usize,
        len: usize,
    ) -> Result<(i32, u8), Failure> {
        let log_t = self.plan.log_t();
        let bank = if banked(log_t) {
            self.tables.bank(step, writes_a(log_t - 1, DECODED))?
        } else {
            self.decoded_level(step, step.input(self.tables.scratch)?)?
        };
        let (out, stream) = step.destination();
        let args = ValueTerminalArgs {
            tables: bank.map(<*mut c_void>::cast_const),
            out,
            challenge: step.draw(log_t)?,
            first: first as u32,
            len: len as u32,
        };
        // SAFETY: the tables are leased banks or scratch holding two bound fields each, and
        // `enqueue` matched the op, whose destination holds its `len` slots.
        let status = unsafe { launch_all(kernels, stream, &[Launch::ValueTerminal(&args)]) };
        Ok((status, 0))
    }
}

/// The register value evaluation's device producer, run on a [`PreparedMember`].
pub struct RegistersValue<'a> {
    core: ValueCore<'a, &'a DeviceTable<F128>>,
    inputs: Vec<&'a DeviceTable<F128>>,
}

impl<'a> RegistersValue<'a> {
    pub(crate) fn batch_inputs(&self) -> &[&'a DeviceTable<F128>] {
        &self.inputs
    }

    pub(crate) fn emit_batch(
        &self,
        step: &impl Slots<&'a DeviceTable<F128>>,
        local: MemberStep,
    ) -> Result<(i32, u8), Failure> {
        self.core.emit(step, &Cuda, local)
    }

    /// A value evaluation of `plan` ([`Member::Value`]) over `tables`.
    pub fn new(
        plan: &'a MemberPlan,
        tables: ValueTables<&'a DeviceTable<F128>>,
    ) -> Result<Self, ScheduleError> {
        let core = ValueCore::new(plan, tables)?;
        let inputs = tables.used(banked(plan.log_t()));
        Ok(Self { core, inputs })
    }

    /// Runs the value evaluation on `schedule` from `start` and `values`. The schedule
    /// need not carry the plan this producer was built from: an independently admitted
    /// schedule whose plan equals it runs ([`MemberPlan`] equality is structural).
    /// Refuses, before any launch, a schedule whose plan differs.
    pub fn run(
        &self,
        schedule: &PreparedMember<'_>,
        start: &EndState,
        values: &Values,
        mode: TailMode,
    ) -> Result<Run, ScheduleError> {
        let producer = Adapter {
            inputs: &self.inputs,
            enqueue: |step: ProducerStep<'_>| self.core.enqueue(&step, &Cuda),
        };
        schedule.run(self.core.plan, &producer, start, values, mode)
    }
}

const PAIRED_DECODED: usize = 4;
const PAIRED_PACKET: usize = TAIL + 5 * 2;

/// Fields of each table of a paired register value evaluation (`Member::ValuePaired`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairedValueSizes {
    pub operands: usize,
    pub inc: usize,
    pub directory: usize,
    pub inc_hi: usize,
    pub inc_map: usize,
    pub constants: usize,
    pub lt: usize,
    pub scratch: usize,
    pub a: usize,
    pub b: usize,
}

impl PairedValueSizes {
    pub fn new(log_t: usize, bits: usize, live_gf: usize) -> Self {
        let (cycles, banked) = (1usize << log_t, paired_banked(log_t));
        Self {
            operands: cycles.div_ceil(4),
            inc: cycles,
            directory: cycles.div_ceil(32),
            inc_hi: live_gf.div_ceil(2).max(1),
            inc_map: INC_MAP_FIELDS,
            constants: COEFFICIENTS + (1 << bits) + log_t,
            lt: windows_end(&windows(log_t), 2),
            scratch: PAIRED_PACKET + Member::ValuePaired.outputs(),
            a: if banked { cycles / 8 } else { 0 },
            b: if banked { cycles / 16 } else { 0 },
        }
    }
}

fn paired_banked(log_t: usize) -> bool {
    log_t > PAIRED_DECODED
}

/// Tables of a paired value evaluation; five columns `[Rd, Store, Inc, Rd_r, IncHi]` at `T/8`, `T/16`.
#[derive(Clone, Copy, Debug)]
pub struct PairedValueTables<T> {
    pub operands: T,
    pub inc: T,
    pub directory: T,
    pub inc_hi: T,
    pub inc_map: T,
    pub constants: T,
    pub lt: T,
    pub scratch: T,
    pub a: [T; 5],
    pub b: [T; 5],
}

impl<T: Copy> PairedValueTables<T> {
    fn used(&self, banked: bool) -> Vec<T> {
        let banks = [self.a, self.b].into_iter().flatten();
        [
            self.operands,
            self.inc,
            self.directory,
            self.inc_hi,
            self.inc_map,
            self.constants,
            self.lt,
            self.scratch,
        ]
        .into_iter()
        .chain(banks.filter(|_| banked))
        .collect()
    }

    fn bank(&self, step: &impl Slots<T>, a: bool) -> Result<[*mut c_void; 5], Failure> {
        let cols = if a { self.a } else { self.b };
        Ok([
            step.input(cols[0])?.cast_mut(),
            step.input(cols[1])?.cast_mut(),
            step.input(cols[2])?.cast_mut(),
            step.input(cols[3])?.cast_mut(),
            step.input(cols[4])?.cast_mut(),
        ])
    }
}

/// Checked launches of a paired value plan over fixed tables.
pub(crate) struct PairedValueCore<'a, T> {
    plan: &'a MemberPlan,
    tables: PairedValueTables<T>,
    windows: Vec<[usize; 4]>,
    live_gf: u32,
}

impl<'a, T: Table> PairedValueCore<'a, T> {
    pub(crate) fn new(
        plan: &'a MemberPlan,
        tables: PairedValueTables<T>,
        directory: &[F128],
        live_gf: usize,
    ) -> Result<Self, ScheduleError> {
        let invalid = || ScheduleError::at(0, Failure::TableShape);
        let live_gf_u32 = u32::try_from(live_gf).map_err(|_| invalid())?;
        validate_directory_live_gf(directory, plan.cycles(), live_gf)?;
        let s = PairedValueSizes::new(plan.log_t(), plan.bits(), live_gf);
        if tables.directory.region().fields != s.directory
            || tables.inc_hi.region().fields != s.inc_hi
        {
            return Err(invalid());
        }
        let t = &tables;
        let mut checked = vec![
            (t.operands, s.operands, false),
            (t.inc, s.inc, false),
            (t.directory, s.directory, false),
            (t.inc_hi, s.inc_hi, false),
            (t.inc_map, s.inc_map, false),
            (t.constants, s.constants, false),
            (t.lt, s.lt, false),
            (t.scratch, s.scratch, true),
        ];
        if paired_banked(plan.log_t()) {
            checked.extend(t.a.iter().map(|&a| (a, s.a, true)));
            checked.extend(t.b.iter().map(|&b| (b, s.b, true)));
        }
        admit(&checked)?;
        if plan.member() != Member::ValuePaired {
            return Err(invalid());
        }
        if !plan.steps().is_empty() {
            let mut next = 0;
            for &(index, local) in plan.steps().iter().skip(plan.rounds()) {
                let MemberStep::Terminal { first, len, .. } = local else {
                    return Err(ScheduleError::at(index, Failure::TableShape));
                };
                if first != next || len == 0 || first + len > Member::ValuePaired.outputs() {
                    return Err(ScheduleError::at(index, Failure::TableShape));
                }
                next += len;
            }
            if next != Member::ValuePaired.outputs() {
                return Err(ScheduleError::at(plan.ops.len(), Failure::TableShape));
            }
        }
        Ok(Self {
            plan,
            tables,
            windows: windows(plan.log_t()),
            live_gf: live_gf_u32,
        })
    }

    pub(crate) fn enqueue(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
    ) -> Result<(i32, u8), Failure> {
        self.emit(step, kernels, self.plan.step_for(step)?)
    }

    fn emit(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        local: MemberStep,
    ) -> Result<(i32, u8), Failure> {
        match local {
            MemberStep::Round { round } => self.round(step, kernels, round),
            MemberStep::Terminal { first, len, .. } => self.terminal(step, kernels, first, len),
        }
    }

    fn decoded_level(
        &self,
        step: &impl Slots<T>,
        scratch: *const c_void,
    ) -> Result<[*mut c_void; 5], Failure> {
        if paired_banked(self.plan.log_t()) {
            self.tables.bank(step, true)
        } else {
            Ok([0, 2, 4, 6, 8].map(|k| field(scratch, TAIL + k).cast_mut()))
        }
    }

    fn round(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        cycle: usize,
    ) -> Result<(i32, u8), Failure> {
        let t = &self.tables;
        let (operands, inc) = (step.input(t.operands)?, step.input(t.inc)?);
        let (directory, inc_hi, inc_map) = (
            step.input(t.directory)?,
            step.input(t.inc_hi)?,
            step.input(t.inc_map)?,
        );
        let (constants, lt) = (step.input(t.constants)?, step.input(t.lt)?);
        let scratch = step.input(t.scratch)?;
        let decoded = PAIRED_DECODED.min(self.plan.log_t());
        let [lo, lo_bits, hi, _] = *self.windows.get(cycle).ok_or(Failure::TableShape)?;
        let pairs = self.plan.cycles() >> (cycle + 1);
        let blocks = grid(pairs);
        let (out, stream) = step.destination();
        let message = ValueMessageArgs {
            partials: scratch,
            coefficient: step.draw(0)?,
            constants,
            point: field(constants, COEFFICIENTS + self.plan.registers()),
            less: field(scratch, LESS).cast_mut(),
            out,
            bound: if cycle == 0 {
                ptr::null()
            } else {
                step.draw(cycle)?
            },
            blocks: blocks as u64,
            coordinate: cycle as u32,
            reset: u32::from(cycle == 0),
        };
        let (decode, fused);
        let first = if cycle < PAIRED_DECODED {
            decode = PairedValueDecodeArgs {
                operands,
                inc,
                directory,
                inc_hi,
                inc_map,
                constants,
                lt,
                partials: scratch.cast_mut(),
                out: if cycle + 1 == decoded {
                    self.decoded_level(step, scratch)?
                } else {
                    [ptr::null_mut(); 5]
                },
                bound: draws(step, 1, cycle)?,
                pairs: pairs as u64,
                lo_offset: lo as u64,
                hi_offset: hi as u64,
                lo_bits: lo_bits as u32,
                cycle: cycle as u32,
                bits: self.plan.bits() as u32,
                blocks: blocks as u32,
                live_gf: self.live_gf,
                reserved: 0,
            };
            Launch::PairedValueDecode(&decode)
        } else {
            let from_a = writes_a(cycle - 1, decoded);
            fused = PairedValueRoundArgs {
                from: t.bank(step, from_a)?.map(<*mut c_void>::cast_const),
                to: t.bank(step, !from_a)?,
                constants,
                lt,
                partials: scratch.cast_mut(),
                challenge: step.draw(cycle)?,
                pairs: pairs as u64,
                lo_offset: lo as u64,
                hi_offset: hi as u64,
                lo_bits: lo_bits as u32,
                blocks: blocks as u32,
            };
            Launch::PairedValueRound(&fused)
        };
        // SAFETY: leased and disjoint as checked in `new`; fused rounds alternate banks.
        let status =
            unsafe { launch_all(kernels, stream, &[first, Launch::ValueMessage(&message)]) };
        Ok((status, DEGREE))
    }

    fn terminal(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        first: usize,
        len: usize,
    ) -> Result<(i32, u8), Failure> {
        let available = Member::ValuePaired
            .outputs()
            .checked_sub(first)
            .ok_or(Failure::TableShape)?;
        if len == 0 || len > available {
            return Err(Failure::TableShape);
        }
        let log_t = self.plan.log_t();
        if step.draw(log_t).is_err() || step.draw(log_t + 1).is_ok() {
            return Err(Failure::RoundChallenge);
        }
        let scratch = step.input(self.tables.scratch)?;
        let bank = if paired_banked(log_t) {
            self.tables
                .bank(step, writes_a(log_t - 1, PAIRED_DECODED))?
        } else {
            self.decoded_level(step, scratch)?
        };
        let (out, stream) = step.destination();
        let args = PairedValueTerminalArgs {
            tables: bank.map(<*mut c_void>::cast_const),
            packet: field(scratch, PAIRED_PACKET).cast_mut(),
            out,
            challenge: step.draw(log_t)?,
            first: first as u32,
            len: len as u32,
        };
        // SAFETY: banks/scratch hold two bound fields per column and packet holds five fields.
        let status = unsafe { launch_all(kernels, stream, &[Launch::PairedValueTerminal(&args)]) };
        Ok((status, 0))
    }
}

/// Paired register value-evaluation device producer, run on a [`PreparedMember`].
pub struct PairedRegistersValue<'a> {
    core: PairedValueCore<'a, &'a DeviceTable<F128>>,
    inputs: Vec<&'a DeviceTable<F128>>,
}

impl<'a> PairedRegistersValue<'a> {
    pub fn batch_inputs(&self) -> &[&'a DeviceTable<F128>] {
        &self.inputs
    }

    pub fn new(
        plan: &'a MemberPlan,
        tables: PairedValueTables<&'a DeviceTable<F128>>,
        live_gf: usize,
    ) -> Result<Self, ScheduleError> {
        let directory = tables
            .directory
            .to_host()
            .map_err(|_| ScheduleError::at(0, Failure::TableShape))?;
        Self::from_upload(plan, tables, &directory, live_gf)
    }

    pub(crate) fn emit_batch(
        &self,
        step: &impl Slots<&'a DeviceTable<F128>>,
        local: MemberStep,
    ) -> Result<(i32, u8), Failure> {
        self.core.emit(step, &Cuda, local)
    }

    /// The caller must supply the exact contents uploaded to `tables.directory`.
    pub(crate) fn from_upload(
        plan: &'a MemberPlan,
        tables: PairedValueTables<&'a DeviceTable<F128>>,
        directory: &[F128],
        live_gf: usize,
    ) -> Result<Self, ScheduleError> {
        let core = PairedValueCore::new(plan, tables, directory, live_gf)?;
        let inputs = tables.used(paired_banked(plan.log_t()));
        Ok(Self { core, inputs })
    }

    pub fn run(
        &self,
        schedule: &PreparedMember<'_>,
        start: &EndState,
        values: &Values,
        mode: TailMode,
    ) -> Result<Run, ScheduleError> {
        let producer = Adapter {
            inputs: &self.inputs,
            enqueue: |step: ProducerStep<'_>| self.core.enqueue(&step, &Cuda),
        };
        schedule.run(self.core.plan, &producer, start, values, mode)
    }
}
