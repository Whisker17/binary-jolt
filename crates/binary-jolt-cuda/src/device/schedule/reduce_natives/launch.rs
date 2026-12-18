use super::super::outer::{disjoint, Table};
use super::{
    c_void, ptr, split, Failure, Handle, NativesLayout, NativesPlan, NativesStep, Offsets, Region,
    ScheduleError, Slots, MAX_BLOCKS, MAX_ROUNDS, MEMBERS, MIRROR_CHUNKS, SHEET_COLUMNS, SUCCESS,
    THREADS,
};
use crate::device::ffi::Status;
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;

/// `NativesArgs` in `cuda/device/reduce_natives.cu`: 42 addresses, three
/// lengths, thirteen counts, the constant offsets and the chunk descriptors.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativesArgs {
    pub(crate) rows: *const c_void,
    pub(crate) consts: *const c_void,
    pub(crate) scratch: *const c_void,
    pub(crate) src: *const c_void,
    pub(crate) dst: *const c_void,
    pub(crate) out: *const c_void,
    pub(crate) betas: [*const c_void; MEMBERS],
    pub(crate) draws: [*const c_void; MAX_ROUNDS],
    pub(crate) pairs: u64,
    pub(crate) src_stride: u64,
    pub(crate) dst_stride: u64,
    pub(crate) log_t: u32,
    pub(crate) round: u32,
    pub(crate) degree: u32,
    pub(crate) blocks: u32,
    pub(crate) decoded: u32,
    pub(crate) write: u32,
    pub(crate) first: u32,
    pub(crate) len: u32,
    pub(crate) bytecode: u32,
    pub(crate) ram: u32,
    pub(crate) chunks: u32,
    pub(crate) certified: u32,
    pub(crate) lo_bits: u32,
    pub(crate) offsets: Offsets,
    pub(crate) starts: [u16; MIRROR_CHUNKS],
    pub(crate) widths: [u8; MIRROR_CHUNKS],
    pub(crate) pad: [u8; 2],
}

const _: () = assert!(size_of::<Offsets>() == 9 * 4);
const _: () = assert!(size_of::<NativesArgs>() == 528);

/// One kernel of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    /// Scales the constants by the batching coefficients and clears the counter.
    Setup,
    /// Preweights the projection tables by the bound low-cycle challenges.
    Decode,
    /// Prepares the split equality factors for the current round.
    Equality,
    /// One round: decode or bind each pair, then reduce the coefficients.
    Round,
    /// The split equality table of `r_6`, and cleared column sums.
    Point,
    /// The 256 column sums at `r_6`.
    Columns,
    /// Copies columns `first..first + len` to the step's destination.
    Copy,
}

/// The only device calls a step makes: kernel launches. None waits.
pub trait Kernels {
    /// Enqueues `launch` on `stream` and returns its launch status.
    ///
    /// # Safety
    /// Every address in `args` is live device memory of the length the kernel
    /// reads or writes, and stays so until the kernel completes.
    unsafe fn launch(&self, launch: Launch, args: &NativesArgs, stream: Handle) -> Status;
}

/// The CUDA launchers of `cuda/device/reduce_natives.cu`.
pub(crate) struct Cuda;

#[cfg(feature = "cuda")]
mod raw {
    use super::{Handle, NativesArgs, Status};
    extern "C" {
        #[link_name = "bjg_natives_setup"]
        pub(super) fn setup(args: *const NativesArgs, stream: Handle) -> Status;
        #[link_name = "bjg_natives_decode"]
        pub(super) fn decode(args: *const NativesArgs, stream: Handle) -> Status;
        #[link_name = "bjg_natives_equality"]
        pub(super) fn equality(args: *const NativesArgs, stream: Handle) -> Status;
        #[link_name = "bjg_natives_round"]
        pub(super) fn round(args: *const NativesArgs, stream: Handle) -> Status;
        #[link_name = "bjg_natives_point"]
        pub(super) fn point(args: *const NativesArgs, stream: Handle) -> Status;
        #[link_name = "bjg_natives_columns"]
        pub(super) fn columns(args: *const NativesArgs, stream: Handle) -> Status;
        #[link_name = "bjg_natives_copy"]
        pub(super) fn copy(args: *const NativesArgs, stream: Handle) -> Status;
    }
}

impl Kernels for Cuda {
    #[cfg(feature = "cuda")]
    unsafe fn launch(&self, launch: Launch, args: &NativesArgs, stream: Handle) -> Status {
        let (symbol, kernel): (
            _,
            unsafe extern "C" fn(*const NativesArgs, Handle) -> Status,
        ) = match launch {
            Launch::Setup => ("bjg_natives_setup", raw::setup),
            Launch::Decode => ("bjg_natives_decode", raw::decode),
            Launch::Equality => ("bjg_natives_equality", raw::equality),
            Launch::Round => ("bjg_natives_round", raw::round),
            Launch::Point => ("bjg_natives_point", raw::point),
            Launch::Columns => ("bjg_natives_columns", raw::columns),
            Launch::Copy => ("bjg_natives_copy", raw::copy),
        };
        crate::device::telemetry::called(symbol);
        // SAFETY: forwarded from this function's contract; the launcher copies
        // the arguments by value.
        unsafe { kernel(args, stream) }
    }

    #[cfg(not(feature = "cuda"))]
    unsafe fn launch(&self, _: Launch, _: &NativesArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
}

/// The five tables of one run, as device handles or, in the fake-driver
/// tests, as host regions: the rows, the constants, both banks and the
/// scratch. The runs write the banks and the scratch, so those must not be
/// read-only ([`super::DeviceTable::is_read_only`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct NativesRegions<T = Region> {
    /// [`super::row_fields`] of the committed rows, with the native sheet first.
    pub(crate) rows: T,
    /// The [`super::constants`] of the run.
    pub(crate) consts: T,
    /// Bank `a`: [`NativesLayout::bank_fields`], factor-major.
    pub(crate) a: T,
    /// Bank `b`, factor-major.
    pub(crate) b: T,
    /// [`NativesLayout::scratch_fields`] fields this run owns.
    pub(crate) scratch: T,
}

impl<T: Table> NativesRegions<T> {
    pub(crate) fn all(&self) -> [T; 5] {
        [self.rows, self.consts, self.a, self.b, self.scratch]
    }

    /// Whether the banks and the scratch, which the launches write, allow it,
    /// each table holds what `layout` needs, and no two overlap.
    fn fit(&self, layout: &NativesLayout) -> bool {
        let fields = |table: T| table.region().fields;
        let [a, b] = layout.bank_fields();
        let written = [self.a, self.b, self.scratch];
        written.iter().all(|table| !table.region().read_only)
            && layout.rows_fit(fields(self.rows))
            && fields(self.consts) == layout.fields
            && fields(self.a) >= a
            && fields(self.b) >= b
            && fields(self.scratch) >= layout.scratch_fields()
            && disjoint(self.all().map(Table::region))
    }
}

/// The checked launches of a plan over fixed tables.
pub(crate) struct NativesCore<'a, T> {
    plan: &'a NativesPlan,
    tables: NativesRegions<T>,
}

impl<'a, T: Table> NativesCore<'a, T> {
    /// Refuses read-only, short and overlapping tables. The plan carries its
    /// own layout, so the launches always use the layout its schedule was
    /// checked against.
    pub(crate) fn new(
        plan: &'a NativesPlan,
        tables: NativesRegions<T>,
    ) -> Result<Self, ScheduleError> {
        tables
            .fit(&plan.layout)
            .then_some(Self { plan, tables })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    pub(crate) fn scratch(&self) -> T {
        self.tables.scratch
    }

    /// Matches the step's op against the plan and enqueues its launches.
    pub(crate) fn enqueue(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
    ) -> Result<(i32, u8), Failure> {
        self.emit(step, kernels, self.plan.step_for(step.index(), step.op())?)
    }

    /// Enqueues a member step selected by a composite plan. The enclosing
    /// plan must supply the native coefficients, round draws and destination.
    pub(crate) fn emit(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        planned: NativesStep,
    ) -> Result<(i32, u8), Failure> {
        let mut args = self.args(step)?;
        let (_, stream) = step.destination();
        let width = match planned {
            NativesStep::Round { round, degree } => {
                if round >= self.plan.log_t() || degree != self.plan.layout.degree() {
                    return Err(Failure::TableShape);
                }
                self.round(step, &mut args, round, degree)?;
                degree
            }
            NativesStep::Terminal { first, len, .. } => {
                if len == 0 || first.checked_add(len).is_none_or(|end| end > SHEET_COLUMNS) {
                    return Err(Failure::TableShape);
                }
                let log_t = self.plan.layout.log_t;
                for (k, pointer) in args.draws.iter_mut().take(log_t).enumerate() {
                    *pointer = step.draw(MEMBERS + k)?;
                }
                (args.first, args.len) = (first as u32, len as u32);
                0
            }
        };
        for &launch in self.plan.kernels(planned) {
            args.blocks = self.blocks(launch, &args);
            // SAFETY: every address is a leased input, this step's destination
            // or one of its challenge slots, sized and disjoint as `new` checked.
            let status = unsafe { kernels.launch(launch, &args, stream) };
            if status != SUCCESS {
                return Ok((status, width as u8));
            }
        }
        Ok((SUCCESS, width as u8))
    }

    /// The arguments every launch of `step` shares.
    fn args(&self, step: &impl Slots<T>) -> Result<NativesArgs, Failure> {
        let layout = &self.plan.layout;
        let (out, _) = step.destination();
        let mut starts = [0; MIRROR_CHUNKS];
        let mut widths = [0; MIRROR_CHUNKS];
        for (k, chunk) in layout.chunks.iter().enumerate() {
            (starts[k], widths[k]) = (chunk.start(), chunk.bits());
        }
        Ok(NativesArgs {
            rows: step.input(self.tables.rows)?,
            consts: step.input(self.tables.consts)?,
            scratch: step.input(self.tables.scratch)?,
            src: ptr::null(),
            dst: ptr::null(),
            out: out.cast_const(),
            betas: [ptr::null(); MEMBERS],
            draws: [ptr::null(); MAX_ROUNDS],
            pairs: 0,
            src_stride: 0,
            dst_stride: 0,
            log_t: layout.log_t as u32,
            round: 0,
            degree: 0,
            blocks: 1,
            decoded: 0,
            write: 0,
            first: 0,
            len: 0,
            bytecode: layout.bytecode as u32,
            ram: layout.ram as u32,
            chunks: layout.chunks.len() as u32,
            certified: layout.certified,
            lo_bits: split(layout.log_t).0 as u32,
            offsets: layout.offsets,
            starts,
            widths,
            pad: [0; 2],
        })
    }

    /// Binds the round to the row source or the folding banks.
    fn round(
        &self,
        step: &impl Slots<T>,
        args: &mut NativesArgs,
        round: usize,
        degree: usize,
    ) -> Result<(), Failure> {
        let layout = &self.plan.layout;
        let log_t = layout.log_t;
        let decode_limit = layout.decoded_rounds();
        let decoded = decode_limit.min(log_t);
        let [a_len, b_len] = layout.bank_columns(log_t);
        let (a, b) = (step.input(self.tables.a)?, step.input(self.tables.b)?);
        if round == 0 {
            for (k, beta) in args.betas.iter_mut().enumerate() {
                *beta = step.draw(k)?;
            }
        }
        for (k, pointer) in args.draws.iter_mut().take(round).enumerate() {
            *pointer = step.draw(MEMBERS + k)?;
        }
        args.pairs = 1 << (log_t - round - 1);
        (args.round, args.degree) = (round as u32, degree as u32);
        if round < decoded {
            args.decoded = decode_limit as u32;
            args.write = u32::from(round + 1 == decoded && log_t > decoded);
            args.src = b;
            (args.dst, args.dst_stride) = (a, a_len as u64);
        } else {
            args.write = 1;
            let from_a = (round - decoded).is_multiple_of(2);
            let ((src, src_len), (dst, dst_len)) = if from_a {
                ((a, a_len), (b, b_len))
            } else {
                ((b, b_len), (a, a_len))
            };
            (args.src, args.src_stride) = (src, src_len as u64);
            (args.dst, args.dst_stride) = (dst, dst_len as u64);
        }
        Ok(())
    }

    /// The grid of `launch`: one thread per pair in a round, one warp per 32
    /// rows for the columns, and one block otherwise.
    fn blocks(&self, launch: Launch, args: &NativesArgs) -> u32 {
        let work = match launch {
            Launch::Round => args.pairs,
            Launch::Columns => 1 << self.plan.layout.log_t,
            Launch::Point => 1 << split(self.plan.layout.log_t).1,
            Launch::Setup | Launch::Decode | Launch::Equality | Launch::Copy => 1,
        };
        work.div_ceil(THREADS).clamp(1, MAX_BLOCKS as u64) as u32
    }
}
