//! The job program of a family reduction: every launch's work, lowered once
//! from the bank geometry before the first round. Nothing here depends on a
//! transcript draw, so one upload serves every round.
//!
//! A bank `b` on sheet word `(sheet, word)` proves, over the sheet's rows
//! `x ∈ {0,1}^L`, the product `eq(pf_b, x_{≥s}) · Σ_k φ_b(x_{<s})[k] · Bits_k(x)`,
//! where `s` is the bank's slot bits, `φ_b` the multilinear slot coefficients
//! and `pf_b` its row point followed by the rectangle's Boolean row bits. A
//! round then runs at most four launches:
//!
//! - `Bind` extends the prefix equality table by the previous draw, folds the
//!   slot coefficients, the contracted bank values `G` and the source basis,
//!   and advances each bank's scale and collapsed centre.
//! - `Rows` reads the committed words: slot rounds (`j < s`), the one pass
//!   that contracts a bank to `G` (`j = s`), short sibling blocks, and the one
//!   source-basis pass at the source's cut.
//! - `Tables` reads `G` pairs and the folded basis.
//! - `Finish` combines each bank's partial sums into the round polynomial and
//!   writes the scaled message.

use super::recipes::RecipeLayout;
use std::sync::Arc;

use binary_jolt_arith::family::segments::Rect;
use binary_jolt_prover::stages::hosted::device::{FamilyBankSpec, FamilyReductionSpec};
use jolt_field::{One, Zero, F128};

/// Items in one block's share of a job.
pub const CHUNK: usize = 1024;
/// `u64` words per job record.
pub const JOB_WORDS: usize = 16;
/// Low prefix coordinates in the first equality table.
pub const EQ_LO_BITS: usize = 12;
/// The smallest round at which a source's 64-wide basis replaces direct sibling reads.
pub const MIN_CUT: usize = 12;
/// `u64` words per committed row.
pub const ROW_WORDS: usize = 4;
/// Fields of one bank's state: scale, centre, sibling, `c0..c2`, `S0, S1`.
pub const STATE_FIELDS: usize = 8;
pub const SCALE: usize = 0;
pub const CENTER: usize = 1;
pub const SIBLING: usize = 2;
pub const SLOT_SUMS: usize = 3;
pub const PAIR_SUMS: usize = 6;

/// The largest `log T` a program accepts; larger shapes exceed every device.
const MAX_LOG_T: usize = 40;
// Contract groups up to one warp wide have a single writer in the CUDA kernel.
const CONTRACT_WARP_BITS: usize = 5;

/// Job kinds, shared with `cuda/device/reduce_family.cu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Kind {
    Fill = 1,
    EqExtend = 2,
    Fold = 3,
    BankState = 4,
    Slots = 5,
    Contract = 6,
    Sibling = 7,
    Basis = 8,
    Pairs = 9,
    Dot = 10,
    FinishSlots = 11,
    FinishPairs = 12,
    FinishCollapsed = 13,
    EqWindow = 14,
}

impl Kind {
    pub fn from_word(word: u64) -> Option<Self> {
        Some(match word & 0xff {
            1 => Self::Fill,
            2 => Self::EqExtend,
            3 => Self::Fold,
            4 => Self::BankState,
            5 => Self::Slots,
            6 => Self::Contract,
            7 => Self::Sibling,
            8 => Self::Basis,
            9 => Self::Pairs,
            10 => Self::Dot,
            11 => Self::FinishSlots,
            12 => Self::FinishPairs,
            13 => Self::FinishCollapsed,
            14 => Self::EqWindow,
            _ => return None,
        })
    }
}

/// Flag bits above the kind byte of a job head.
pub const IN_CONSTS: u64 = 1 << 8;
pub const ONE: u64 = 1 << 9;
pub const SCALE_STEP: u64 = 1 << 10;
pub const CENTER_STEP: u64 = 1 << 11;
pub const ODD: u64 = 1 << 12;
pub const INIT: u64 = 1 << 13;
pub const CONTRACT_ADD: u64 = 1 << 14;

/// The four launches of a round, in stream order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Bind = 0,
    Rows = 1,
    Tables = 2,
    Finish = 3,
    Prepare = 4,
}

pub const KERNELS: [Kernel; 4] = [Kernel::Bind, Kernel::Rows, Kernel::Tables, Kernel::Finish];

/// One launch's jobs `first..end` and their total chunk count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JobRange {
    pub first: u64,
    pub end: u64,
    pub chunks: u64,
}

impl JobRange {
    pub fn is_empty(&self) -> bool {
        self.first == self.end
    }
}

/// One job record: head (kind and flags), item count, first chunk and operands.
#[derive(Clone, Copy, Debug, Default)]
pub struct Job {
    pub head: u64,
    pub count: u64,
    pub op: [u64; JOB_WORDS - 3],
}

impl Job {
    fn new(kind: Kind, flags: u64, count: usize) -> Self {
        Self {
            head: kind as u64 | flags,
            count: count as u64,
            op: [0; JOB_WORDS - 3],
        }
    }

    fn with(mut self, operands: &[(usize, usize)]) -> Self {
        for &(index, value) in operands {
            self.op[index] = value as u64;
        }
        self
    }
}

/// Why a bank cannot be lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ProgramError {
    #[error("family program: log T {0} is out of range")]
    LogT(usize),
    #[error("family program: bank {0} has an unsupported geometry")]
    Geometry(usize),
    #[error("family program: bank {0} has {1} slot tables or a {2}-coordinate point")]
    Shape(usize, usize, usize),
    #[error("family program: the layout overflows")]
    Overflow,
}

/// A bank's inputs in the device view.
#[derive(Clone, Copy)]
pub struct BankInput<'a> {
    pub rect: Rect,
    pub slot_bits: usize,
    pub sheet_start: usize,
    pub word: usize,
    pub phi: &'a [[F128; 64]],
    pub point: &'a [F128],
}

impl<'a> From<FamilyBankSpec<'a>> for BankInput<'a> {
    fn from(spec: FamilyBankSpec<'a>) -> Self {
        Self {
            rect: spec.rect,
            slot_bits: spec.slot_bits,
            sheet_start: spec.sheet_start,
            word: spec.word,
            phi: spec.phi,
            point: spec.point,
        }
    }
}

/// A lowered bank: where its rows sit and how many rounds each phase takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bank {
    pub sheet_start: usize,
    pub word: usize,
    /// Sheet-local first row.
    pub local: usize,
    pub log_rows: usize,
    pub slot_bits: usize,
    pub source: usize,
}

/// A sheet word that banks read, with the round of its basis pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub sheet_start: usize,
    pub word: usize,
    pub cut: usize,
    /// Whether some bank reads a sibling from the basis.
    pub basis: bool,
}

/// Device memory and traffic estimates for the report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    /// Fields of the mutable work table.
    pub work_fields: usize,
    /// Fields of the immutable coefficient and window table.
    pub const_fields: usize,
    /// Committed words the row launches read, summed over rounds.
    pub row_reads: usize,
    /// Kernel launches over all rounds.
    pub launches: usize,
}

/// The job program of a family reduction at `log T`.
#[derive(Clone, Debug)]
pub struct FamilyProgram {
    log_t: usize,
    banks: Vec<Bank>,
    sources: Vec<Source>,
    pub(super) jobs: Arc<[u64]>,
    pub(super) offsets: Vec<usize>,
    pub(super) dense_fields: usize,
    pub(super) generated_end: Option<usize>,
    pub(super) consts: Vec<F128>,
    work_fields: usize,
    rounds: Vec<[JobRange; 4]>,
    row_fields: usize,
    row_reads: usize,
}

/// Per-bank offsets the job builder threads through the rounds.
struct Layout {
    state: usize,
    phi: usize,
    folds: [usize; 2],
    pf: usize,
    slot_window: Window,
    pair_windows: Vec<Window>,
    g: [usize; 2],
}

#[derive(Clone, Copy, Default)]
struct Window {
    lo: usize,
    lo_bits: usize,
    hi: usize,
}

struct Builder {
    work: usize,
    prepare: Vec<Job>,
}

impl Builder {
    fn reserve(&mut self, fields: usize) -> Result<usize, ProgramError> {
        let at = self.work;
        self.work = self
            .work
            .checked_add(fields)
            .ok_or(ProgramError::Overflow)?;
        Ok(at)
    }

    /// `eq(point, y)` split into a low and a high table.
    fn window(&mut self, point: usize, bits: usize) -> Result<Window, ProgramError> {
        let lo_bits = bits / 2;
        let [lo, hi] = [
            self.window_half(point, lo_bits)?,
            self.window_half(point + lo_bits, bits - lo_bits)?,
        ];
        Ok(Window { lo, lo_bits, hi })
    }

    fn window_half(&mut self, point: usize, bits: usize) -> Result<usize, ProgramError> {
        let count = 1 << bits;
        let at = self.reserve(count)?;
        self.prepare.push(Job::new(Kind::EqWindow, 0, count).with(&[
            (0, at),
            (1, point),
            (2, bits),
        ]));
        Ok(at)
    }
}

fn boolean(bit: bool) -> F128 {
    if bit {
        F128::one()
    } else {
        F128::zero()
    }
}

impl FamilyProgram {
    /// Lowers the banks of a hosted family member at `log T`.
    pub fn new(spec: &FamilyReductionSpec<'_>, log_t: usize) -> Result<Self, ProgramError> {
        if let Some((member, recipes)) = spec.recipes() {
            if member.log_t() != log_t {
                return Err(ProgramError::LogT(log_t));
            }
            let layout = RecipeLayout::new(member, recipes)?;
            return Self::plan(member, recipes)?.bind_recipes(member, recipes, layout);
        }
        Self::from_banks(log_t, spec.banks().map(BankInput::from))
    }

    /// Lowers `banks` at `log T`. Each bank must be a 64-column rectangle of one
    /// sheet, aligned to its height, with `2^s` slot tables and a point on the
    /// remaining row coordinates.
    pub fn from_banks<'a>(
        log_t: usize,
        banks: impl IntoIterator<Item = BankInput<'a>>,
    ) -> Result<Self, ProgramError> {
        let inputs: Vec<_> = banks.into_iter().collect();
        let mut program = Self::geometry(
            log_t,
            inputs
                .iter()
                .map(|b| (b.rect, b.slot_bits, b.sheet_start, b.word)),
        )?;
        for (index, (bank, input)) in program.banks.iter().zip(inputs).enumerate() {
            if input.phi.len() != 1 << bank.slot_bits
                || input.point.len() != bank.log_rows - bank.slot_bits
            {
                return Err(ProgramError::Shape(
                    index,
                    input.phi.len(),
                    input.point.len(),
                ));
            }
            program.consts.extend(input.phi.iter().flatten().copied());
            program.consts.extend_from_slice(input.point);
            program
                .consts
                .extend((bank.log_rows..log_t).map(|bit| boolean(bank.local >> bit & 1 == 1)));
        }
        Ok(program)
    }

    pub(super) fn geometry(
        log_t: usize,
        banks: impl Iterator<Item = (Rect, usize, usize, usize)>,
    ) -> Result<Self, ProgramError> {
        if log_t == 0 || log_t > MAX_LOG_T {
            return Err(ProgramError::LogT(log_t));
        }
        let mut lowered: Vec<Bank> = Vec::new();
        let mut sources: Vec<Source> = Vec::new();
        let mut row_end = 0usize;
        for (index, (rect, slot_bits, sheet_start, word)) in banks.enumerate() {
            let log_rows = rect.log_rows as usize;
            let local = usize::try_from(rect.row)
                .ok()
                .and_then(|row| row.checked_sub(sheet_start))
                .ok_or(ProgramError::Geometry(index))?;
            // The word bound comes first: it keeps `64 * word` from overflowing.
            let valid = word < ROW_WORDS
                && rect.log_columns == 6
                && rect.column == 64 * word
                && log_rows <= log_t
                && slot_bits <= log_rows
                && sheet_start.is_multiple_of(1 << log_t)
                && local < 1 << log_t
                && local.is_multiple_of(1 << log_rows);
            if !valid {
                return Err(ProgramError::Geometry(index));
            }
            let end = sheet_start
                .checked_add(1 << log_t)
                .ok_or(ProgramError::Overflow)?;
            row_end = row_end.max(end);
            let key = (sheet_start, word);
            let source = sources
                .iter()
                .position(|s| (s.sheet_start, s.word) == key)
                .unwrap_or_else(|| {
                    sources.push(Source {
                        sheet_start: key.0,
                        word: key.1,
                        cut: log_t,
                        basis: false,
                    });
                    sources.len() - 1
                });
            lowered.push(Bank {
                sheet_start,
                word,
                local,
                log_rows,
                slot_bits,
                source,
            });
        }
        for (index, source) in sources.iter_mut().enumerate() {
            let heights = lowered
                .iter()
                .filter(|b| b.source == index)
                .map(|b| b.log_rows);
            let first_collapse = heights.clone().min().unwrap_or(log_t);
            source.cut = MIN_CUT.max(first_collapse).min(log_t);
            source.basis = source.cut < log_t && heights.clone().any(|h| h < log_t);
        }
        let mut program = Self {
            log_t,
            banks: lowered,
            sources,
            jobs: Arc::default(),
            offsets: Vec::new(),
            dense_fields: 0,
            generated_end: None,
            consts: Vec::new(),
            work_fields: 0,
            rounds: Vec::new(),
            row_fields: row_end
                .checked_mul(ROW_WORDS / 2)
                .ok_or(ProgramError::Overflow)?,
            row_reads: 0,
        };
        program.build()?;
        Ok(program)
    }

    fn build(&mut self) -> Result<(), ProgramError> {
        let log_t = self.log_t;
        let mut builder = Builder {
            work: 0,
            prepare: Vec::new(),
        };
        let eq_lo = builder.reserve(1 << log_t.min(EQ_LO_BITS))?;
        let eq_hi = builder.reserve(1 << log_t.saturating_sub(EQ_LO_BITS))?;
        let mut layouts = Vec::with_capacity(self.banks.len());
        for bank in &self.banks {
            let s = bank.slot_bits;
            let n = bank.log_rows - s;
            let state = builder.reserve(STATE_FIELDS)?;
            let phi = self.dense_fields;
            self.offsets.push(phi);
            let pf = phi.checked_add(64 << s).ok_or(ProgramError::Overflow)?;
            self.dense_fields = pf.checked_add(log_t - s).ok_or(ProgramError::Overflow)?;
            let folds = [
                builder.reserve(if s >= 1 { 64 << (s - 1) } else { 0 })?,
                builder.reserve(if s >= 2 { 64 << (s - 2) } else { 0 })?,
            ];
            let slot_window = if s == 0 {
                Window::default()
            } else {
                builder.window(pf, n)?
            };
            let pair_windows = (0..n)
                .map(|k| builder.window(pf + k + 1, n - k - 1))
                .collect::<Result<_, _>>()?;
            let g = if s < log_t {
                [
                    builder.reserve(1 << n)?,
                    builder.reserve(if n >= 1 { 1 << (n - 1) } else { 0 })?,
                ]
            } else {
                [0, 0]
            };
            layouts.push(Layout {
                state,
                phi,
                folds,
                pf,
                slot_window,
                pair_windows,
                g,
            });
        }
        let mut bases = Vec::with_capacity(self.sources.len());
        for source in &self.sources {
            bases.push(if source.basis {
                let blocks = 1usize << (log_t - source.cut);
                [
                    builder.reserve(64 * blocks)?,
                    builder.reserve(64 * (blocks / 2))?,
                ]
            } else {
                [0, 0]
            });
        }
        let mut jobs = Vec::new();
        for round in 0..log_t {
            let mut lists = self.round_jobs(round, eq_lo, eq_hi, &layouts, &bases);
            if round == 0 {
                lists[Kernel::Bind as usize].append(&mut builder.prepare);
            }
            let mut ranges = [JobRange::default(); 4];
            for (range, list) in ranges.iter_mut().zip(lists) {
                let first = jobs.len() / JOB_WORDS;
                let mut chunks = 0u64;
                for job in list {
                    jobs.push(job.head);
                    jobs.push(job.count);
                    jobs.push(chunks);
                    jobs.extend_from_slice(&job.op);
                    chunks = chunks
                        .checked_add(job.count.div_ceil(CHUNK as u64))
                        .ok_or(ProgramError::Overflow)?;
                }
                *range = JobRange {
                    first: first as u64,
                    end: (jobs.len() / JOB_WORDS) as u64,
                    chunks,
                };
            }
            self.rounds.push(ranges);
        }
        self.jobs = jobs.into();
        self.work_fields = builder.work;
        Ok(())
    }

    /// The jobs of round `j` for each kernel.
    fn round_jobs(
        &mut self,
        j: usize,
        eq_lo: usize,
        eq_hi: usize,
        layouts: &[Layout],
        bases: &[[usize; 2]],
    ) -> [Vec<Job>; 4] {
        let log_t = self.log_t;
        let mut lists: [Vec<Job>; 4] = Default::default();
        let [bind, rows, tables, finish] = &mut lists;
        // The prefix equality table over r_{<j}.
        if j == 0 {
            for at in [eq_lo, eq_hi] {
                bind.push(Job::new(Kind::Fill, ONE, 1).with(&[(0, at)]));
            }
        } else if j - 1 < EQ_LO_BITS {
            bind.push(Job::new(Kind::EqExtend, 0, 1 << (j - 1)).with(&[(0, eq_lo)]));
        } else {
            let half = 1 << (j - 1 - EQ_LO_BITS);
            bind.push(Job::new(Kind::EqExtend, 0, half).with(&[(0, eq_hi)]));
        }
        for (bank, layout) in self.banks.iter().zip(layouts) {
            let (s, lr) = (bank.slot_bits, bank.log_rows);
            let n = lr - s;
            let row_start = bank.sheet_start + bank.local;
            // The slot table bound by r_{<j}, and the fully bound one.
            let phi_at = |round: usize| -> (usize, u64) {
                match round {
                    0 => (layout.phi, IN_CONSTS),
                    r => (layout.folds[(r - 1) % 2], 0),
                }
            };
            let (phi_s, phi_s_flags) = phi_at(s);
            // `G` bound by r_{s..j}: round s materializes it into the first region.
            let g_at = |round: usize| layout.g[usize::from(round > s && (round - s) % 2 == 1)];
            // State: scale and centre steps, then cleared partial sums.
            let mut flags = if j == 0 { INIT } else { 0 };
            let mut center_prev = 0;
            if j > s {
                flags |= SCALE_STEP;
            }
            if j > lr {
                flags |= CENTER_STEP;
                if bank.local >> (j - 1) & 1 == 1 {
                    flags |= ODD;
                }
                center_prev = if j - 1 == lr {
                    g_at(lr)
                } else {
                    layout.state + CENTER
                };
            }
            let p_prev = if flags & SCALE_STEP != 0 {
                layout.pf + (j - 1 - s)
            } else {
                0
            };
            bind.push(Job::new(Kind::BankState, flags, 1).with(&[
                (0, layout.state),
                (1, center_prev),
                (3, p_prev),
            ]));
            if j >= 1 && j <= s {
                let (src, src_flags) = phi_at(j - 1);
                let (dst, _) = phi_at(j);
                bind.push(Job::new(Kind::Fold, src_flags, 64 << (s - j)).with(&[
                    (0, src),
                    (1, dst),
                    (2, 64),
                ]));
            }
            if j == s {
                let accumulation = if s > CONTRACT_WARP_BITS {
                    bind.push(Job::new(Kind::Fill, 0, 1 << n).with(&[(0, layout.g[0])]));
                    CONTRACT_ADD
                } else {
                    0
                };
                rows.push(
                    Job::new(Kind::Contract, phi_s_flags | accumulation, 1 << lr).with(&[
                        (0, row_start),
                        (1, bank.word),
                        (2, s),
                        (4, phi_s),
                        (8, layout.g[0]),
                    ]),
                );
                self.row_reads += 1 << lr;
            }
            if j > s && j <= lr {
                bind.push(Job::new(Kind::Fold, 0, 1 << (lr - j)).with(&[
                    (0, g_at(j - 1)),
                    (1, g_at(j)),
                    (2, 1),
                ]));
            }
            let source = self.sources[bank.source];
            if j < s {
                let (phi, phi_flags) = phi_at(j);
                let window = layout.slot_window;
                rows.push(Job::new(Kind::Slots, phi_flags, 1 << lr).with(&[
                    (0, row_start),
                    (1, bank.word),
                    (2, j),
                    (3, s),
                    (4, phi),
                    (5, window.lo),
                    (6, window.lo_bits),
                    (7, window.hi),
                    (8, layout.state + SLOT_SUMS),
                ]));
                self.row_reads += 1 << lr;
                finish
                    .push(Job::new(Kind::FinishSlots, 0, 1).with(&[(8, layout.state + SLOT_SUMS)]));
            } else if j < lr {
                let window = layout.pair_windows[j - s];
                tables.push(Job::new(Kind::Pairs, 0, 1 << (lr - j - 1)).with(&[
                    (0, g_at(j)),
                    (5, window.lo),
                    (6, window.lo_bits),
                    (7, window.hi),
                    (8, layout.state + PAIR_SUMS),
                ]));
                finish.push(Job::new(Kind::FinishPairs, 0, 1).with(&[
                    (0, layout.state + SCALE),
                    (3, layout.pf + (j - s)),
                    (8, layout.state + PAIR_SUMS),
                ]));
            } else {
                let sibling = (bank.local >> j) ^ 1;
                if j < source.cut {
                    rows.push(Job::new(Kind::Sibling, phi_s_flags, 1 << j).with(&[
                        (0, bank.sheet_start + (sibling << j)),
                        (1, bank.word),
                        (2, j),
                        (4, phi_s),
                        (8, layout.state + SIBLING),
                    ]));
                    self.row_reads += 1 << j;
                } else {
                    let basis = bases[bank.source][(j - source.cut) % 2];
                    tables.push(Job::new(Kind::Dot, phi_s_flags, 64).with(&[
                        (0, basis),
                        (1, sibling),
                        (4, phi_s),
                        (8, layout.state + SIBLING),
                    ]));
                }
                let center = if j == lr {
                    g_at(lr)
                } else {
                    layout.state + CENTER
                };
                let odd = if bank.local >> j & 1 == 1 { ODD } else { 0 };
                finish.push(Job::new(Kind::FinishCollapsed, odd, 1).with(&[
                    (0, layout.state + SCALE),
                    (1, center),
                    (2, layout.state + SIBLING),
                ]));
            }
        }
        for (source, basis) in self.sources.iter().zip(bases) {
            if !source.basis {
                continue;
            }
            let blocks = 1usize << (log_t - source.cut);
            if j == source.cut {
                bind.push(Job::new(Kind::Fill, 0, 64 * blocks).with(&[(0, basis[0])]));
                rows.push(Job::new(Kind::Basis, 0, 1 << log_t).with(&[
                    (0, source.sheet_start),
                    (1, source.word),
                    (2, source.cut),
                    (8, basis[0]),
                ]));
                self.row_reads += 1 << log_t;
            } else if j > source.cut {
                let src = basis[(j - 1 - source.cut) % 2];
                let dst = basis[(j - source.cut) % 2];
                bind.push(
                    Job::new(Kind::Fold, 0, 64 * (blocks >> (j - source.cut))).with(&[
                        (0, src),
                        (1, dst),
                        (2, 64),
                    ]),
                );
            }
        }
        lists
    }

    pub fn log_t(&self) -> usize {
        self.log_t
    }

    pub fn banks(&self) -> &[Bank] {
        &self.banks
    }

    pub fn sources(&self) -> &[Source] {
        &self.sources
    }

    /// The job table, packed two words per field. Only
    /// [`PreparedFamily`](super::PreparedFamily) uploads it, so a device job
    /// table always belongs to its program.
    pub(crate) fn job_fields(&self) -> Vec<F128> {
        self.jobs
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| pack(pair))
            .collect()
    }

    pub fn jobs(&self) -> &[u64] {
        &self.jobs
    }

    /// The upload, either compact reads or reference slot coefficients and row points.
    pub fn consts(&self) -> &[F128] {
        &self.consts
    }

    /// Dense slot-coefficient and row-point fields expanded from recipes on device.
    pub fn dense_fields(&self) -> usize {
        self.dense_fields
    }

    /// Fields of the work table. The program initializes every field it reads.
    pub fn work_fields(&self) -> usize {
        self.generated_end.unwrap_or(self.work_fields)
    }

    pub(crate) fn generated_at(&self) -> Option<usize> {
        self.generated_end.map(|_| self.work_fields)
    }

    /// Fields of the committed row table the banks reach, two per row.
    pub fn row_fields(&self) -> usize {
        self.row_fields
    }

    /// The launches of round `round`, in stream order.
    pub fn round(&self, round: usize) -> Option<&[JobRange; 4]> {
        self.rounds.get(round)
    }

    /// Whether `kernel` runs in a round with `range`: every round finishes.
    pub fn launches(kernel: Kernel, range: &JobRange) -> bool {
        matches!(kernel, Kernel::Finish) || !range.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn footprint(&self) -> Footprint {
        let launches = self
            .rounds
            .iter()
            .flat_map(|ranges| KERNELS.iter().zip(ranges))
            .filter(|(kernel, range)| Self::launches(**kernel, range))
            .count();
        Footprint {
            work_fields: self.work_fields(),
            const_fields: self.consts.len(),
            row_reads: self.row_reads,
            launches: launches + usize::from(self.generated_end.is_some()),
        }
    }
}

/// The committed rows packed two words per field, as the device row table holds them.
pub fn row_fields(rows: &[[u64; ROW_WORDS]]) -> Vec<F128> {
    rows.iter()
        .flat_map(|&[a, b, c, d]| [pack([a, b]), pack([c, d])])
        .collect()
}

/// Two words as one field, the first in the low half.
fn pack([low, high]: [u64; 2]) -> F128 {
    F128::from_raw(u128::from(low) | u128::from(high) << 64)
}
