//! Batch `memory.image` on the arena: the tables its device run reads, the
//! descriptors of the image kernels in `cuda/image/image.cu`, and
//! [`DeviceImage`], which enqueues them on a proof context.
//!
//! The run uses three of the five kernels. The prepare kernel (kind 0) reads
//! the image words once and writes the address table `h` and the lifted word
//! table `r`, with one partial sum of `h * r` per block. The packed-column
//! kernel (kind 3) evaluates the 256 static columns at the row point, with
//! one partial sum per block and lane, and the reduce kernel (kind 4) sums
//! them. The rounds run the shared dense round kernel (see [`ImageRounds`]).

use std::ops::RangeInclusive;
use std::ptr;

use binary_jolt_transcript::schedule::{Failure, FieldSource, Op};
use jolt_field::F128;

use crate::device::ffi::{bjg_f128_sum, bjg_image, bjg_round, Handle, ImageArgs, RoundBind};
use crate::device::plan::SCRATCH_PARTIALS;
use crate::device::schedule::{Producer, ProducerStep};
use crate::device::whir::ImageFace;
use crate::device::{DeviceTable, GpuError, OpError, PlanError, ProofContext, Shape, TableId};

/// Static columns, one per bit of a four-word row.
pub(crate) const LANES: usize = 256;
/// Words in a static row; the two lowest sumcheck variables select one.
const ROW_WORDS: usize = 4;
/// The boundary weights and the eight byte tables after the split equality
/// halves in a prepare factor table.
const WEIGHT_FIELDS: usize = 2;
const LIFT_FIELDS: usize = 8 * 256;
/// Partial sums per block of the prepare kernel; only the first is nonzero.
const PREPARE_SUMS: usize = 3;
const BLOCK_THREADS: usize = 256;
const MAX_BLOCKS: usize = 4096;
/// Cap column partials at 2 MiB (512 * 256 * 16 B) while keeping full SM wave saturation.
const MAX_COLUMN_BLOCKS: usize = 512;
/// The image kernels' bound on their entries.
const MAX_LOG_ENTRIES: usize = 26;

const PREPARE: u32 = 0;
const COLUMNS: u32 = 3;
const REDUCE: u32 = 4;

/// The sizes that follow from an image of `2^m` words, `2 <= m <= 26`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImageGeometry {
    log_words: usize,
}

impl ImageGeometry {
    /// The geometry of `2^log_words` words, or `None` outside `2..=26`.
    pub(crate) fn new(log_words: usize) -> Option<Self> {
        (2..=MAX_LOG_ENTRIES)
            .contains(&log_words)
            .then_some(Self { log_words })
    }

    pub(crate) fn log_words(self) -> usize {
        self.log_words
    }

    /// `words` as the source table, refused unless it fills it.
    fn checked_source(self, words: &[F128]) -> Result<&[F128], OpError> {
        exact(words, self.source_fields())
    }

    /// `factors` as a prepare factor table, refused unless it fills it.
    fn checked_factors(self, factors: &[F128]) -> Result<&[F128], OpError> {
        exact(factors, self.factor_fields())
    }

    /// `factors` as the column factor table, refused unless it fills it.
    fn checked_column_factors(self, factors: &[F128]) -> Result<&[F128], OpError> {
        exact(factors, self.column_factor_fields())
    }

    pub(crate) fn words(self) -> usize {
        1 << self.log_words
    }

    /// The source table's fields, which pack two words each.
    pub(crate) fn source_fields(self) -> usize {
        self.words() / 2
    }

    /// The low variables of the address equality table's first factor.
    pub(crate) fn split(self) -> usize {
        self.log_words.div_ceil(2)
    }

    /// The fields of a prepare factor table:
    /// `[eq(low) | eq(high) | first, last | 8 x 256 byte lifts]`.
    pub(crate) fn factor_fields(self) -> usize {
        (1 << self.split()) + (1 << (self.log_words - self.split())) + WEIGHT_FIELDS + LIFT_FIELDS
    }

    /// The index of the first block's weight in a prepare factor table; the
    /// last block's weight follows it.
    #[cfg(test)]
    pub(crate) fn weight_index(self) -> usize {
        (1 << self.split()) + (1 << (self.log_words - self.split()))
    }

    pub(crate) fn rows(self) -> usize {
        self.words() / ROW_WORDS
    }

    /// The row point's variables: the sumcheck point without its two word selectors.
    pub(crate) fn row_vars(self) -> usize {
        self.log_words - 2
    }

    pub(crate) fn column_split(self) -> usize {
        self.row_vars().div_ceil(2)
    }

    /// The fields of the row point's split equality table.
    pub(crate) fn column_factor_fields(self) -> usize {
        (1 << self.column_split()) + (1 << (self.row_vars() - self.column_split()))
    }

    fn blocks(entries: usize) -> usize {
        entries.div_ceil(BLOCK_THREADS).clamp(1, MAX_BLOCKS)
    }

    pub(crate) fn prepare_blocks(self) -> usize {
        Self::blocks(self.words())
    }

    pub(crate) fn column_blocks(self) -> usize {
        Self::blocks(self.rows()).min(MAX_COLUMN_BLOCKS)
    }

    /// Partials for either kernel: three per prepare block or one per lane
    /// and column block.
    pub(crate) fn partial_fields(self) -> usize {
        (PREPARE_SUMS * self.prepare_blocks()).max(LANES * self.column_blocks())
    }

    /// [`Dense`]'s bound halves: two of half the words, two of a quarter.
    pub(crate) fn halves(self) -> [usize; 4] {
        let half = self.words() / 2;
        [half, half, half / 2, half / 2]
    }

    /// The prepare descriptor over `source`, writing `h`, `r` and `partials`.
    pub(crate) fn prepare(self, at: Addresses, offset: u64) -> ImageArgs {
        ImageArgs {
            source: at.source,
            source_len: self.words() as u64,
            factors: at.factors,
            factors_len: self.factor_fields() as u64,
            h: at.h,
            r: at.r,
            bank_len: self.words() as u64,
            partials: at.partials,
            partials_len: self.partial_fields() as u64,
            entries: self.words() as u64,
            offset,
            split: self.split() as u32,
            blocks: self.prepare_blocks() as u32,
            kind: PREPARE,
            ..ImageArgs::default()
        }
    }

    /// The packed-column descriptor over `source`, writing `partials`.
    pub(crate) fn columns(self, at: Addresses) -> ImageArgs {
        ImageArgs {
            source: at.source,
            source_len: self.words() as u64,
            factors: at.factors,
            factors_len: self.column_factor_fields() as u64,
            partials: at.partials,
            partials_len: self.partial_fields() as u64,
            entries: self.rows() as u64,
            split: self.column_split() as u32,
            blocks: self.column_blocks() as u32,
            kind: COLUMNS,
            ..ImageArgs::default()
        }
    }

    /// The descriptor that sums `lanes` partials per block of `blocks` into `out`.
    pub(crate) fn reduce(self, at: Addresses, blocks: usize, lanes: usize) -> ImageArgs {
        ImageArgs {
            partials: at.partials,
            partials_len: self.partial_fields() as u64,
            out: at.out,
            out_len: lanes as u64,
            // The launcher checks `entries` for every kind.
            entries: self.words() as u64,
            blocks: blocks as u32,
            lanes: lanes as u32,
            kind: REDUCE,
            ..ImageArgs::default()
        }
    }
}

/// `values` when it holds exactly the `expected` fields the descriptors declare
/// for its table. [`DeviceTable::from_host`] initializes only the slice it is
/// given and accepts any length up to the table's, so a short slice would leave
/// declared input uninitialized and still pass the launcher's checks.
fn exact(values: &[F128], expected: usize) -> Result<&[F128], OpError> {
    if values.len() == expected {
        Ok(values)
    } else {
        Err(OpError::LengthMismatch {
            left: values.len(),
            right: expected,
        })
    }
}

/// Device addresses of one launch's tables; a kernel ignores those it does not read.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Addresses {
    pub source: u64,
    pub factors: u64,
    pub h: u64,
    pub r: u64,
    pub partials: u64,
    pub out: u64,
}

/// Whether `binary_jolt_launch_image` accepts `args`: its checks for kinds 0,
/// 3, 4 and 5, which the device run uses.
#[cfg(test)]
fn admits(args: &ImageArgs) -> bool {
    let entries = args.entries;
    if entries == 0
        || !entries.is_power_of_two()
        || entries > 1 << MAX_LOG_ENTRIES
        || args.blocks == 0
        || args.blocks as usize > MAX_BLOCKS
    {
        return false;
    }
    let blocks = u64::from(args.blocks);
    match args.kind {
        PREPARE => {
            [args.source, args.factors, args.h, args.r, args.partials]
                .iter()
                .all(|&at| at != 0)
                && entries <= args.source_len
                && entries <= args.bank_len
                && args.offset < entries
                && args.split <= 13
                && (1_u64 << args.split) + (entries >> args.split) + 2050 <= args.factors_len
                && 3 * blocks <= args.partials_len
        }
        COLUMNS => {
            [args.source, args.factors, args.partials]
                .iter()
                .all(|&at| at != 0)
                && 4 * entries <= args.source_len
                && entries <= 1 << 24
                && args.split <= 12
                && (1_u64 << args.split) <= entries
                && (1_u64 << args.split) + (entries >> args.split) <= args.factors_len
                && u64::from(LANES as u32) * blocks <= args.partials_len
        }
        REDUCE => {
            args.partials != 0
                && args.out != 0
                && args.lanes > 0
                && args.lanes as usize <= LANES
                && u64::from(args.lanes) <= args.out_len
                && u64::from(args.lanes) * blocks <= args.partials_len
        }
        _ => false,
    }
}

/// The batch's tables, all live at one stage.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImageTables {
    geometry: ImageGeometry,
    /// Standalone batches have no immutable WHIR table to borrow.
    source: Option<TableId<F128>>,
    /// The prepare factors.
    factors: TableId<F128>,
    left: TableId<F128>,
    right: TableId<F128>,
    /// The rounds' bound tables: a pair of half length, then one of quarter length.
    halves: [TableId<F128>; 4],
    partials: TableId<F128>,
    column_factors: TableId<F128>,
    columns: TableId<F128>,
    #[cfg(any(test, feature = "test-utils"))]
    fields: usize,
}

impl ImageTables {
    /// Declares every table of `geometry`, live over `live`.
    pub(crate) fn declare(
        shape: &mut Shape,
        geometry: ImageGeometry,
        live: RangeInclusive<u32>,
    ) -> Result<Self, PlanError> {
        let [a, b, c, d] = geometry.halves();
        let source = (!shape.has_static_rows())
            .then(|| shape.table::<F128>(geometry.source_fields(), live.clone()))
            .transpose()?;
        let lens = [
            geometry.factor_fields(),
            geometry.words(),
            geometry.words(),
            a,
            b,
            c,
            d,
            geometry.partial_fields(),
            geometry.column_factor_fields(),
            LANES,
        ];
        let _fields = lens
            .iter()
            .try_fold(
                source.map_or(0, |_| geometry.source_fields()),
                |sum, &len| sum.checked_add(len),
            )
            .ok_or(PlanError::Overflow)?;
        let mut ids = Vec::with_capacity(lens.len());
        for len in lens {
            ids.push(shape.table::<F128>(len, live.clone())?);
        }
        let [factors, left, right, h0, h1, h2, h3, partials, column_factors, columns] = ids[..]
        else {
            return Err(PlanError::Overflow);
        };
        Ok(Self {
            geometry,
            source,
            factors,
            left,
            right,
            halves: [h0, h1, h2, h3],
            partials,
            column_factors,
            columns,
            #[cfg(any(test, feature = "test-utils"))]
            fields: _fields,
        })
    }

    pub(crate) fn geometry(&self) -> ImageGeometry {
        self.geometry
    }

    /// The bytes of every table, which are live together.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn bytes(&self) -> u64 {
        (self.fields as u64).saturating_mul(size_of::<F128>() as u64)
    }
}

enum Source {
    Standalone(DeviceTable<F128>),
    Static(u64),
}

impl Source {
    fn address(&self) -> u64 {
        match self {
            Self::Standalone(table) => table.device().addr() as u64,
            Self::Static(address) => *address,
        }
    }
}

/// The batch's resident tables on one proof context. Each method enqueues its
/// kernels on the compute stream; only [`Self::columns`] reads back.
pub(crate) struct DeviceImage<'a> {
    ctx: &'a ProofContext,
    tables: &'a ImageTables,
    offset: u64,
    source: Source,
    left: DeviceTable<F128>,
    right: DeviceTable<F128>,
    halves: [DeviceTable<F128>; 4],
    partials: DeviceTable<F128>,
    /// The prepare factors, held until the context drains.
    factors: Option<DeviceTable<F128>>,
}

impl<'a> DeviceImage<'a> {
    /// Uploads the image `words` (two per field) and reserves the tables the
    /// kernels write. `offset` is the image start within its address block.
    /// Refuses `words` of any length but [`ImageGeometry::source_fields`].
    pub(crate) fn upload(
        ctx: &'a ProofContext,
        tables: &'a ImageTables,
        words: &[F128],
        offset: u64,
    ) -> Result<Self, GpuError> {
        let geometry = tables.geometry;
        let words = geometry.checked_source(words)?;
        let source = tables.source.ok_or(OpError::ForeignTable)?;
        let table = DeviceTable::from_host(ctx, source, words)?;
        Self::new(ctx, tables, offset, Source::Standalone(table))
    }

    pub(crate) fn borrow(
        ctx: &'a ProofContext,
        tables: &'a ImageTables,
        face: &ImageFace<'_>,
        offset: u64,
    ) -> Result<Self, GpuError> {
        let address = face
            .address(ctx, tables.geometry.words())
            .ok_or(OpError::ForeignTable)?;
        Self::new(ctx, tables, offset, Source::Static(address))
    }

    fn new(
        ctx: &'a ProofContext,
        tables: &'a ImageTables,
        offset: u64,
        source: Source,
    ) -> Result<Self, GpuError> {
        let geometry = tables.geometry;
        let [a, b, c, d] = tables.halves;
        let [half, _, quarter, _] = geometry.halves();
        Ok(Self {
            ctx,
            tables,
            offset,
            source,
            left: ctx.reserve(tables.left, geometry.words())?,
            right: ctx.reserve(tables.right, geometry.words())?,
            halves: [
                ctx.reserve(a, half)?,
                ctx.reserve(b, half)?,
                ctx.reserve(c, quarter)?,
                ctx.reserve(d, quarter)?,
            ],
            partials: ctx.reserve(tables.partials, geometry.partial_fields())?,
            factors: None,
        })
    }

    fn launch(&self, args: &ImageArgs, tables: &[&DeviceTable<F128>]) -> Result<(), GpuError> {
        let standalone = match &self.source {
            Source::Standalone(table) => Some(table),
            Source::Static(_) => None,
        };
        self.ctx.launch(
            "binary_jolt_launch_image",
            tables.iter().copied().chain(standalone),
            |stream| {
                // SAFETY: the leases cover each declared range. The static face,
                // when present, occupies the context's permanent WHIR row region.
                // Its upload precedes these reads on the same compute stream.
                unsafe { bjg_image(stream, args) }
            },
        )
    }

    /// Writes `h` and `r` from `factors` into the left and right tables, and
    /// the partial sums of `h * r` that [`ImageRounds`] reduces to the claim.
    /// The batch prepares once. Refuses `factors` of any length but
    /// [`ImageGeometry::factor_fields`].
    pub(crate) fn prepare(&mut self, factors: &[F128]) -> Result<(), GpuError> {
        let geometry = self.tables.geometry;
        let factors = geometry.checked_factors(factors)?;
        let table = DeviceTable::from_host(self.ctx, self.tables.factors, factors)?;
        let args = geometry.prepare(
            Addresses {
                source: self.source.address(),
                factors: table.device().addr() as u64,
                h: self.left.device().addr() as u64,
                r: self.right.device().addr() as u64,
                partials: self.partials.device().addr() as u64,
                out: 0,
            },
            self.offset,
        );
        self.launch(&args, &[&table, &self.left, &self.right, &self.partials])?;
        self.factors = Some(table);
        Ok(())
    }

    /// The producer of the batch's device schedule over the prepared tables.
    pub(crate) fn rounds(&self) -> ImageRounds<'_> {
        let [a, b, c, d] = &self.halves;
        ImageRounds {
            geometry: self.tables.geometry,
            scratch: self.ctx.scratch(),
            tables: [&self.left, &self.right, a, b, c, d, &self.partials],
        }
    }

    /// Evaluates the 256 columns at the row point whose split equality table
    /// is `factors`, and reads them back. Refuses `factors` of any length but
    /// [`ImageGeometry::column_factor_fields`].
    pub(crate) fn columns(&self, factors: &[F128]) -> Result<[F128; LANES], GpuError> {
        let geometry = self.tables.geometry;
        let factors = geometry.checked_column_factors(factors)?;
        let table = DeviceTable::from_host(self.ctx, self.tables.column_factors, factors)?;
        let out = self.ctx.reserve(self.tables.columns, LANES)?;
        let at = Addresses {
            source: self.source.address(),
            factors: table.device().addr() as u64,
            partials: self.partials.device().addr() as u64,
            out: out.device().addr() as u64,
            ..Addresses::default()
        };
        self.launch(&geometry.columns(at), &[&table, &self.partials])?;
        let reduce = geometry.reduce(at, geometry.column_blocks(), LANES);
        self.launch(&reduce, &[&self.partials, &out])?;
        let columns = out.to_host()?;
        let capacity = columns.len();
        columns.try_into().map_err(|_| {
            OpError::Capacity {
                needed: LANES,
                capacity,
            }
            .into()
        })
    }
}

/// The producer of the batch's device schedule: the claim `sum h * r` that
/// the schedule absorbs, and each round of `c * h * r`, where `c` is the
/// schedule's first draw.
///
/// A round is one dense round kernel on `h` and `r`, which round `k > 0`
/// binds at the challenge of round `k - 1` into the halves (pair 0 for odd
/// `k`, pair 1 for even `k`). The kernel multiplies the message by `c` as it
/// stages it. The tables stay unscaled, so the one prepare pass serves the
/// claim and every round.
pub(crate) struct ImageRounds<'a> {
    geometry: ImageGeometry,
    scratch: Handle,
    /// `h`, `r`, the two pairs of halves, then the prepare partials.
    tables: [&'a DeviceTable<F128>; 7],
}

impl ImageRounds<'_> {
    /// Sums every prepare partial into the claim slot `out`. The prepare
    /// kernel leaves its second and third partial of each block zero, so the
    /// sum is the claim.
    fn claim(&self, step: &ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        let (out, stream) = step.destination();
        let partials = step.input(self.tables[6])?;
        let count = (PREPARE_SUMS * self.geometry.prepare_blocks()) as u64;
        // SAFETY: the partials lease holds `count` fields, the claim slot one,
        // and the scratch partials region is this stream's.
        let status =
            unsafe { bjg_f128_sum(partials, count, self.scratch, SCRATCH_PARTIALS, out, stream) };
        Ok((status, 0))
    }

    /// Stages round `round` of `c * h * r`.
    fn round(&self, step: &ProducerStep<'_>, round: usize) -> Result<(i32, u8), Failure> {
        if round >= self.geometry.log_words() {
            return Err(Failure::Sink);
        }
        let (out, stream) = step.destination();
        let [left, right, a0, a1, b0, b1, _] = self.tables;
        let pairs = [(a0, a1), (b0, b1)];
        let coefficient = step
            .scalar(step.challenge(0).ok_or(Failure::UnsetValue)?)?
            .0;
        let (input, n, bind) = if round == 0 {
            ((left, right), self.geometry.words(), None)
        } else {
            let input = if round == 1 {
                (left, right)
            } else {
                pairs[round % 2]
            };
            let output = pairs[(round - 1) % 2];
            let challenge = step.challenge(round).ok_or(Failure::UnsetValue)?;
            let bind = RoundBind {
                challenge: step.scalar(challenge)?.0,
                challenge_lo: 0,
                challenge_hi: 0,
                left: step.input(output.0)?.cast_mut(),
                right: step.input(output.1)?.cast_mut(),
            };
            (input, self.geometry.words() >> (round - 1), Some(bind))
        };
        // SAFETY: the input pair holds `n` fields and the output pair `n / 2`;
        // the challenge and `c` are draws that earlier stream work wrote;
        // staging holds the message; the scratch partials region is this
        // stream's.
        let status = unsafe {
            bjg_round(
                step.input(input.0)?,
                step.input(input.1)?,
                n as u64,
                bind.as_ref().map_or(ptr::null(), ptr::from_ref),
                self.scratch,
                SCRATCH_PARTIALS,
                out,
                stream,
                true,
                coefficient,
            )
        };
        Ok((status, 2))
    }
}

impl Producer for ImageRounds<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.tables
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        match step.op() {
            Op::Absorb {
                values,
                source: FieldSource::Computed,
                ..
            } if values.len == 1 => self.claim(&step),
            Op::AbsorbRound { .. } => {
                // Round `k` follows `c` and the `k` earlier round challenges.
                let draws = (0..=self.geometry.log_words())
                    .take_while(|&draw| step.challenge(draw).is_some())
                    .count();
                self.round(&step, draws.checked_sub(1).ok_or(Failure::UnsetValue)?)
            }
            _ => Err(Failure::Sink),
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "admitted geometries")]
mod tests {
    use jolt_field::{Zero, F128};

    use super::{admits, Addresses, ImageGeometry, LANES, MAX_LOG_ENTRIES};
    use crate::device::OpError;

    fn at() -> Addresses {
        Addresses {
            source: 1,
            factors: 2,
            h: 3,
            r: 4,
            partials: 5,
            out: 6,
        }
    }

    // keep: (a) every image size's prepare, column and reduce descriptors pass the kernel's launch checks
    #[test]
    fn descriptors_pass_the_launch_checks() {
        assert!(ImageGeometry::new(1).is_none());
        assert!(ImageGeometry::new(MAX_LOG_ENTRIES + 1).is_none());
        for m in 2..=MAX_LOG_ENTRIES {
            let geometry = ImageGeometry::new(m).unwrap();
            let words = geometry.words() as u64;
            for offset in [0, 1, words - 1] {
                assert!(
                    admits(&geometry.prepare(at(), offset)),
                    "m {m} offset {offset}"
                );
            }
            assert!(!admits(&geometry.prepare(at(), words)), "m {m}");
            assert!(admits(&geometry.columns(at())), "m {m}");
            assert!(admits(&geometry.reduce(at(), geometry.prepare_blocks(), 3)));
            assert!(admits(&geometry.reduce(
                at(),
                geometry.column_blocks(),
                LANES
            )));
            assert_eq!(
                geometry.weight_index() + 2 + 8 * 256,
                geometry.factor_fields(),
                "m {m}"
            );
            let [a, b, c, d] = geometry.halves();
            assert_eq!(
                [a, b, c, d],
                [1 << (m - 1), 1 << (m - 1), 1 << (m - 2), 1 << (m - 2)]
            );
        }
        let geometry = ImageGeometry::new(4).unwrap();
        let mut missing = geometry.columns(at());
        missing.factors = 0;
        assert!(!admits(&missing));
        let mut wide = geometry.reduce(at(), 1, LANES);
        wide.lanes = LANES as u32 + 1;
        assert!(!admits(&wide));
    }

    // keep: (e) a source, prepare factor or column factor slice of any length but its table's is refused before the upload
    #[test]
    fn short_or_long_host_slices_are_refused() {
        type Check = fn(ImageGeometry, &[F128]) -> Result<&[F128], OpError>;
        for m in [2, 3, 10, 11] {
            let geometry = ImageGeometry::new(m).unwrap();
            let checks: [(Check, usize); 3] = [
                (ImageGeometry::checked_source, geometry.source_fields()),
                (ImageGeometry::checked_factors, geometry.factor_fields()),
                (
                    ImageGeometry::checked_column_factors,
                    geometry.column_factor_fields(),
                ),
            ];
            for (check, expected) in checks {
                let values = vec![F128::zero(); expected + 1];
                let filled = check(geometry, &values[..expected]).map(<[F128]>::len);
                assert_eq!(filled, Ok(expected), "m {m}");
                for len in [0, expected - 1, expected + 1] {
                    let refusal = OpError::LengthMismatch {
                        left: len,
                        right: expected,
                    };
                    assert_eq!(check(geometry, &values[..len]), Err(refusal), "m {m}");
                }
            }
        }
    }

    // keep: (e) on a device, upload, prepare and columns each refuse a short host slice and leave its table free for a full one
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_wrapper_refuses_short_host_slices() {
        use super::{DeviceImage, ImageTables};
        use crate::device::{Device, GpuError, Shape};

        let geometry = ImageGeometry::new(4).unwrap();
        let mut shape = Shape::new(0, 1, Vec::new());
        let tables = ImageTables::declare(&mut shape, geometry, 0..=0).unwrap();
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        let zeros = vec![F128::zero(); geometry.factor_fields()];
        let short = |full: usize| {
            Some(GpuError::Op(OpError::LengthMismatch {
                left: full - 1,
                right: full,
            }))
        };
        let words = geometry.source_fields();
        let refused = DeviceImage::upload(&ctx, &tables, &zeros[..words - 1], 0);
        assert_eq!(refused.err(), short(words));
        let mut image = DeviceImage::upload(&ctx, &tables, &zeros[..words], 0).unwrap();
        let fields = geometry.factor_fields();
        assert_eq!(image.prepare(&zeros[..fields - 1]).err(), short(fields));
        image.prepare(&zeros).unwrap();
        let fields = geometry.column_factor_fields();
        assert_eq!(image.columns(&zeros[..fields - 1]).err(), short(fields));
        let _ = image.columns(&zeros[..fields]).unwrap();
    }
}
