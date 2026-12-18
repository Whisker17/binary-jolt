//! Split projections over resident M records.

use crate::device::whir::{rows_offset, RowsClaim};
use crate::device::{DeviceTable, ExpandedTrace, ProofContext};
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::{MOpcode, RecordFlag, RecordWord, ViewKind};
use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor};
use binary_jolt_verifier::bitz::leaves::{rectangle_bits, BigintChunk, LeafSource, PieceClass};
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::bitz::plan::BitzPlan;
use binary_jolt_verifier::bitz::prepared::PinnedArithmetic;
use jolt_field::F128;
#[cfg(all(test, feature = "test-utils"))]
use std::error::Error as TestError;
use thiserror::Error;

use super::plan::extend_split;
use crate::bitz::certificate::RecordWindow;
use crate::bitz::compact::folded::RecordTables;
use crate::bitz::compact::{CompactError, CompactLayout, CompactSource, FoldedRecordLayout};
use crate::bitz::launch::BitzBitViewArgs;
use crate::device::encoding::limbs;
use crate::error::CudaError;

pub(crate) fn folded_view<'a>(
    records: RecordTables<'a>,
    native: Option<&DeviceTable<F128>>,
    has_native: bool,
    rectangles: usize,
) -> Result<(BitzBitViewArgs, Vec<&'a DeviceTable<F128>>), CompactError> {
    let [payload, classes, _, _, runs] = records.primary();
    if has_native != native.is_some()
        || native.is_some_and(|m| !m.lease.same_claim(&payload.lease))
        || (records.secondary().is_some() && !has_native)
    {
        return Err(CompactError::Binding);
    }
    let mut tables = vec![payload, classes, runs];
    tables.extend(records.secondary());
    let mut p = [0; 4];
    for (address, table) in p.iter_mut().zip(&tables) {
        *address = table.device().addr() as u64;
    }
    Ok((
        BitzBitViewArgs {
            p,
            rectangles: rectangles as u64,
            bit_offset: 0,
            compact: 1,
        },
        tables,
    ))
}

// Shape-only ABI of bjc_bitz::SplitWindow. A piece index names the exact
// verifier class, including the opcode or bigint ordinal and source offset.
// A repeated sign bit has step zero, while a word has step one.
type SplitWindow = [u64; 10];

fn native_windows(
    compact: &CompactLayout,
    class: PieceClass,
    piece: u64,
    out: &mut Vec<SplitWindow>,
) -> Result<(), CompactError> {
    let (opcode, source) = LeafSource::of_class(class).ok_or(CompactError::Shape)?;
    let destination = match class {
        PieceClass::Native { .. } => 0,
        PieceClass::Advice(_) => 1,
        PieceClass::Quotient(_) | PieceClass::Gap(_) => 5,
        _ => return Err(CompactError::Shape),
    };
    let [read, shift, mask] = split_read(source, opcode).map_err(|_| CompactError::Shape)?;
    let width = opcode.width();
    for (r, rect) in compact.rectangles.iter().enumerate() {
        if compact.block(rect.block).and_then(|b| b.opcode()) != Some(opcode) {
            continue;
        }
        for view in opcode.class().views() {
            // Keep the two sides of a complemented view separate even if
            // both sides read the same source word.
            let mut runs = [None::<usize>; 2];
            for bit in rectangle_bits(rect, view, width) {
                let logical = u64::from(view.offset + bit);
                let expression = view.kind.read(width, bit).ok_or(CompactError::Shape)?;
                for (side, (key, position)) in LeafSource::reads(expression).enumerate() {
                    if source != key {
                        continue;
                    }
                    let at = position as u64;
                    if let Some(row) = runs[side].and_then(|index| out.get_mut(index)) {
                        let step = u64::from(at > row[7]);
                        if row[6] + row[8] == logical
                            && row[7] + row[8] * step == at
                            && (row[8] == 1 || row[9] == step)
                        {
                            row[8] += 1;
                            row[9] = step;
                            continue;
                        }
                    }
                    runs[side] = Some(out.len());
                    out.push([
                        piece,
                        destination,
                        r as u64,
                        read,
                        shift,
                        mask,
                        logical,
                        at,
                        1,
                        1,
                    ]);
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn split_catalogue(
    layout: &IntegerLayout,
    plan: &BitzPlan,
) -> Result<(Vec<SplitWindow>, usize), CompactError> {
    let compact = CompactLayout::new(layout)?;
    let pinned = PinnedArithmetic::from_layout(layout.clone(), plan.clone())
        .map_err(|_| CompactError::Shape)?;
    let mut out = Vec::new();
    let pieces = pinned.leaves.combined_classes.len();
    for (index, class) in pinned.leaves.combined_classes.into_iter().enumerate() {
        let piece = index as u64;
        let before = out.len();
        match class {
            PieceClass::Auxiliary(table) => {
                out.push([piece, 4, table as u64, 6, 0, u64::MAX, 0, 0, 64, 1]);
            }
            PieceClass::BigintNative { ordinal, .. } | PieceClass::BigintAdvice { ordinal, .. } => {
                for (r, rect) in compact.rectangles.iter().enumerate() {
                    let Some(big) = compact
                        .block(rect.block)
                        .and_then(|b| b.bigint())
                        .filter(|big| big.ordinal() == ordinal)
                    else {
                        continue;
                    };
                    for chunk in BigintChunk::for_rectangle(big, rect) {
                        let chunk = chunk.map_err(|_| CompactError::Shape)?;
                        if chunk.class(ordinal) != class {
                            continue;
                        }
                        let width = chunk.bits().width() as u64;
                        let dest = if matches!(chunk, BigintChunk::Ram { .. }) {
                            3
                        } else {
                            2
                        };
                        out.push([
                            piece,
                            dest,
                            r as u64,
                            6,
                            0,
                            u64::MAX >> (64 - width),
                            u64::from(chunk.first_bit()),
                            0,
                            width,
                            1,
                        ]);
                    }
                }
            }
            _ => native_windows(&compact, class, piece, &mut out)?,
        }
        if out.len() == before {
            return Err(CompactError::Shape);
        }
    }
    Ok((out, pieces))
}

// keep: (e) A permuted pair of nonzero advice jobs must fail even when its sum is unchanged.
#[cfg(all(test, feature = "test-utils"))]
#[test]
#[expect(
    unsafe_code,
    reason = "the synchronous host oracle borrows the complete checked catalogue and row tensors"
)]
fn mixed_splits_match_compiled_verifier_pieces() -> Result<(), Box<dyn TestError>> {
    use crate::bitz::compact::folded::RecordMetadata;
    use binary_jolt_integer::Modulus;
    use binary_jolt_verifier::bitz::exponent::claims::{BitClaim, ClaimKind, TensorTerm};
    use binary_jolt_verifier::bitz::leaves::{compile, PieceWeight};
    use binary_jolt_verifier::bitz::piop::{BigintCounts, RecordCounts};
    use binary_jolt_verifier::bitz::plan::plan_bigint_records;

    unsafe extern "C" {
        fn binary_jolt_bitz_catalogue_host(
            geometry: *const [u64; 4],
            classes: *const u64,
            rectangles: *const u64,
            windows: *const SplitWindow,
            rows: *const u128,
            columns: *const u128,
            expected: *const u128,
        ) -> u32;
    }

    for opcode in MOpcode::ALL {
        let mut m = RecordCounts::default();
        m[opcode as usize] = 1;
        let mut wide = BigintCounts::default();
        wide[0] = 1;
        let plan = plan_bigint_records(&m, &wide, 16)?.ok_or(CompactError::Shape)?;
        let layout = IntegerLayout::from_bigint_plan(&m, &wide, &plan.layout)?;
        let (mut windows, _) = split_catalogue(&layout, &plan)?;
        windows.retain(|w| w[1] != 4);
        let meta = Modulus::new((1 << 118) - 5)?
            .with_proof_prime(|fq| RecordMetadata::new(&fq, &layout))?;
        let [classes, _, _, rectangles] = meta.descriptors();
        let rows: Vec<_> = (0..256u128).map(|i| (i + 1).pow(3)).collect();
        let columns: Vec<_> = (8..layout.log_bits()).map(|i| 3 * i as u128 + 5).collect();
        let claim = BitClaim {
            kind: ClaimKind::LeftLeaf,
            level: 0,
            terms: vec![TensorTerm {
                table: 0,
                rows: rows.iter().copied().map(F128::from_raw).collect(),
                columns: columns.iter().copied().map(F128::from_raw).collect(),
            }],
            value: F128::default(),
        };
        let oracle = compile(&layout, &plan.schedule.levels, &[claim])?;
        let mut values = Vec::new();
        let bit_zero = |weight: &Omega| weight.evaluate(&[], &[F128::default(); 6]);
        for piece in oracle.claims()[0].pieces() {
            let value = match &piece.weight {
                PieceWeight::Original(w) => bit_zero(w)?,
                PieceWeight::Offsets(words) => {
                    let mut total = F128::default();
                    for (_, w) in words {
                        total += bit_zero(w)?;
                    }
                    total
                }
                PieceWeight::Auxiliary(_) => return Err(CompactError::Shape.into()),
            };
            values.push(value.to_raw());
        }
        let geometry = [
            layout.log_bits() as u64,
            (rectangles.len() / 5) as u64,
            windows.len() as u64,
            values.len() as u64,
        ];
        assert_eq!(layout.blocks().len(), 2);
        // SAFETY: both singleton classes, every rectangle, window, tensor and
        // result stay live for the synchronous call. Geometry describes these slices.
        let status = unsafe {
            binary_jolt_bitz_catalogue_host(
                &raw const geometry,
                classes.as_ptr(),
                rectangles.as_ptr(),
                windows.as_ptr(),
                rows.as_ptr(),
                columns.as_ptr(),
                values.as_ptr(),
            )
        };
        assert_eq!(status, 0, "{opcode:?}");
    }
    Ok(())
}

const FIELD_WORDS: usize = 2;
const WORD_BYTES: usize = size_of::<u64>();
pub(crate) const SPLIT_TERM_WORDS: usize = 18;
const THREADS: usize = 256;
pub(crate) const MAX_TILES: usize = 64;

#[derive(Debug, Error)]
pub enum RecordProjectionError {
    #[error("BitZ resident record projection has inconsistent geometry")]
    Shape,
    #[error(transparent)]
    Compact(#[from] CompactError),
    #[error(transparent)]
    Device(#[from] CudaError),
}

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
enum Slot {
    Slab,
    Packed = 6,
    Descriptors,
    Factors,
    Scratch,
    Reply,
}

const SLOTS: usize = Slot::Reply as usize + 1;

#[derive(Clone, Copy)]
#[repr(u64)]
enum Read {
    Rs1,
    Rs2,
    Rd,
    Advice,
    Flag,
    Logical,
    Raw = 7,
}

impl From<RecordWord> for Read {
    fn from(word: RecordWord) -> Self {
        match word {
            RecordWord::Rs1 => Self::Rs1,
            RecordWord::Rs2 => Self::Rs2,
            RecordWord::Rd => Self::Rd,
            RecordWord::Advice => Self::Advice,
        }
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct NativeSheet {
    pub(crate) rows: u64,
    pub(crate) trace: [u64; 4],
    pub(crate) columns: [u64; 5],
}

impl NativeSheet {
    pub(crate) fn resident(
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        placement: &RecordPlacement,
        active: usize,
    ) -> Result<Self, CompactError> {
        let cycles = 1usize
            .checked_shl(placement.log_t())
            .ok_or(CompactError::Shape)?;
        let rows = trace
            .rows()
            .filter(|r| {
                !r.claim.retired()
                    && r.claim.belongs_to(ctx.whir_workspace())
                    && r.native >= cycles
                    && r.claim.rows() == 1usize << placement.geometry().log_rows()
            })
            .ok_or(CompactError::Shape)?;
        let offset =
            rows_offset(&ctx.device().plan, rows.claim.rows()).ok_or(CompactError::Shape)?;
        let layout = &rows.origin.layout;
        let [low, high] = layout.pos_ra();
        if active == 0
            || active > cycles
            || low.bits() != 3
            || high.bits() != 3
            || trace.words().len() < 6
            || trace
                .words()
                .iter()
                .any(|word| word.len() < active || !ctx.same_context(&word.ctx))
        {
            return Err(CompactError::Shape);
        }
        Ok(Self {
            rows: (ctx.device().arena.addr() as u64)
                .checked_add(offset)
                .ok_or(CompactError::Overflow)?,
            trace: [0, 1, 2, 5].map(|i| trace.words()[i].device().addr() as u64),
            columns: [
                u64::from(low.start()),
                u64::from(high.start()),
                layout.should_branch() as u64,
                layout.jalr_low_bit() as u64,
                layout.keys_differ() as u64,
            ],
        })
    }
}

/// This receipt pins the scatter outputs and the native sheet until the last sparse operation.
#[derive(Debug)]
pub(crate) struct PlacedRows {
    proof: ProofScope,
    source: CompactSource,
    placement: RecordPlacement,
    reader: PlacedM,
    pub(crate) rows: RowsClaim,
    pub(crate) slab: DeviceTable<F128>,
    inputs: [DeviceTable<F128>; 4],
    fault: DeviceTable<F128>,
    classes: Vec<(MOpcode, usize, usize)>,
}

pub(crate) struct ScatterRows<'a> {
    pub(crate) trace: &'a ExpandedTrace,
    pub(crate) proof: ProofScope,
    pub(crate) placement: &'a RecordPlacement,
    pub(crate) source: CompactSource,
    pub(crate) active: usize,
    pub(crate) fault: &'a DeviceTable<F128>,
}

impl PlacedRows {
    pub(crate) fn reader(&self) -> &PlacedM {
        &self.reader
    }

    pub(crate) fn source(&self) -> CompactSource {
        self.source
    }

    pub(crate) fn fault(&self) -> &DeviceTable<F128> {
        &self.fault
    }

    pub(crate) fn proof(&self) -> ProofScope {
        self.proof
    }

    pub(crate) fn bind(
        ctx: &ProofContext,
        replay: ScatterRows<'_>,
        layout: &FoldedRecordLayout,
        slab: &DeviceTable<F128>,
    ) -> Result<Self, RecordProjectionError> {
        let ScatterRows {
            trace,
            proof,
            placement,
            source,
            active,
            fault,
        } = replay;
        if slab.len() != layout.placed_slab_fields(source.trace_rows)? {
            return Err(RecordProjectionError::Shape);
        }
        let sheet = NativeSheet::resident(ctx, trace, placement, active)?;
        let (advice, classes) = layout.placed_classes(placement)?;
        let reader = PlacedM::new(
            slab.device().addr() as u64,
            advice,
            sheet.rows,
            sheet.trace,
            sheet.columns,
            active,
            fault.device().addr() as u64,
        )?;
        let this = Self {
            proof,
            source,
            placement: placement.clone(),
            reader,
            rows: trace.rows().ok_or(CompactError::Shape)?.claim.share(),
            slab: slab.clone(),
            inputs: [0, 1, 2, 5].map(|i| trace.words()[i].ordered_fields()),
            fault: fault.clone(),
            classes,
        };
        let mut first = 0;
        for &(_, live, pointers) in &this.classes {
            if !reader.contains_class(reader.slab, slab.len(), first, pointers as u64, live as u64)
            {
                return Err(RecordProjectionError::Shape);
            }
            first += live as u64;
        }
        if !this.matches(ctx, trace, placement, proof) {
            return Err(CompactError::Identity.into());
        }
        Ok(this)
    }

    pub(crate) fn leases(&self) -> impl Iterator<Item = &DeviceTable<F128>> + Clone {
        [&self.slab, &self.fault].into_iter().chain(&self.inputs)
    }

    pub(crate) fn matches(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        placement: &RecordPlacement,
        proof: ProofScope,
    ) -> bool {
        let reader = &self.reader;
        let Ok(sheet) = NativeSheet::resident(ctx, trace, placement, reader.active as usize) else {
            return false;
        };
        self.proof == proof
            && trace.belongs_to_proof(proof)
            && trace.integer_records.is_none()
            && self.source.epoch != 0
            && self.source.trace_rows == 1u64 << placement.log_t()
            && self.placement == *placement
            && !self.fault.is_empty()
            && !self.fault.is_read_only()
            && ctx.same_context(&self.fault.ctx)
            && !self.slab.lease.same_claim(&self.fault.lease)
            && reader.rows == sheet.rows
            && reader.columns == sheet.columns
            && reader.trace == sheet.trace
            && reader.slab == self.slab.device().addr() as u64
            && reader.fault == self.fault.device().addr() as u64
            && self.rows.belongs_to(ctx.whir_workspace())
            && !self.rows.retired()
            && self.slab.is_read_only()
            && ctx.same_context(&self.slab.ctx)
            && [0, 1, 2, 5]
                .into_iter()
                .zip(&self.inputs)
                .all(|(index, input)| {
                    trace.words().get(index).is_some_and(|word| {
                        word.lease.same_claim(&input.lease)
                            && !word.lease.same_claim(&self.fault.lease)
                            && !word.lease.same_claim(&self.slab.lease)
                    })
                })
    }

    pub(crate) fn span(&self, opcode: MOpcode, live: u64) -> Option<(u64, u64)> {
        let mut first = 0;
        for &(op, count, pointers) in &self.classes {
            if op == opcode {
                return (count as u64 == live).then_some((first, pointers as u64));
            }
            first += count as u64;
        }
        None
    }
}

/// Bound by the caller to a single proof generation. Each native column is
/// relative to the first 256-bit sheet, including the two seven-bit Pos chunks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct PlacedM {
    slab: u64,
    advice: u64,
    rows: u64,
    trace: [u64; 4],
    columns: [u64; 5],
    active: u64,
    fault: u64,
}

impl PlacedM {
    pub(crate) fn contains_class(
        &self,
        slab: u64,
        fields: usize,
        first: u64,
        pointers: u64,
        live: u64,
    ) -> bool {
        let end = first.checked_add(live);
        slab == self.slab
            && live != 0
            && pointers.is_multiple_of(size_of::<u32>() as u64)
            && live
                .checked_mul(size_of::<u32>() as u64)
                .and_then(|bytes| pointers.checked_add(bytes))
                .is_some_and(|limit| limit <= self.advice)
            && end.is_some_and(|n| n <= self.active)
            && end
                .and_then(|n| n.checked_mul(WORD_BYTES as u64))
                .and_then(|bytes| self.advice.checked_add(bytes))
                .zip(fields.checked_mul(size_of::<F128>()))
                .is_some_and(|(limit, capacity)| limit <= capacity as u64)
    }

    pub(crate) fn new(
        slab: u64,
        advice: usize,
        rows: u64,
        trace: [u64; 4],
        columns: [u64; 5],
        active: usize,
        fault: u64,
    ) -> Result<Self, RecordProjectionError> {
        if active == 0
            || active as u64 > 1_u64 << u32::BITS
            || !advice.is_multiple_of(WORD_BYTES)
            || [slab, rows]
                .into_iter()
                .chain(trace)
                .any(|address| address == 0 || !address.is_multiple_of(WORD_BYTES as u64))
            || fault == 0
            || !fault.is_multiple_of(size_of::<u32>() as u64)
        {
            return Err(RecordProjectionError::Shape);
        }
        let mut used = 0;
        for (column, width) in columns.into_iter().zip([7, 7, 1, 1, 1]) {
            let shift = column % 64;
            if column >= SHEET_COLUMNS as u64
                || column / 64 != columns[0] / 64
                || shift + width > 64
            {
                return Err(RecordProjectionError::Shape);
            }
            let mask = ((1_u64 << width) - 1) << shift;
            if used & mask != 0 {
                return Err(RecordProjectionError::Shape);
            }
            used |= mask;
        }
        Ok(Self {
            slab,
            advice: advice as u64,
            rows,
            trace,
            columns,
            active: active as u64,
            fault,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct ProjectionArgs {
    pub p: [u64; SLOTS],
    offsets: [u64; 4],
    shifts: [u64; 4],
    masks: [u64; 4],
    advice: u64,
    count: u64,
    jobs: u64,
    tiles: u64,
    source: u64,
    placed: PlacedM,
}

const _: () = assert!(size_of::<ProjectionArgs>() == 336);

impl ProjectionArgs {
    pub(crate) fn scratch_fields(&self) -> usize {
        (self.count * self.tiles) as usize
    }

    pub(crate) fn bind_native(&mut self, addresses: [u64; 6]) {
        let slots = [
            Slot::Slab,
            Slot::Packed,
            Slot::Descriptors,
            Slot::Factors,
            Slot::Scratch,
            Slot::Reply,
        ];
        for (slot, address) in slots.into_iter().zip(addresses) {
            self.p[slot as usize] = address;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Span {
    pointers: usize,
    logical: usize,
    stride: usize,
    first: usize,
}

impl Span {
    fn words(self) -> [u64; 4] {
        [
            self.pointers as u64,
            self.logical as u64,
            self.stride as u64,
            self.first as u64,
        ]
    }
}

#[derive(Clone, Copy)]
struct Selection {
    read: Read,
    shift: u64,
    mask: u64,
}

impl Selection {
    fn leaf(read: LeafSource, opcode: MOpcode, span: Span) -> Result<Self, RecordProjectionError> {
        match read {
            LeafSource::Word(word) => Ok(Self {
                read: word.into(),
                shift: 0,
                mask: u64::MAX,
            }),
            LeafSource::Flag(flag) => Ok(Self {
                read: Read::Flag,
                shift: match flag {
                    RecordFlag::KeysDiffer => 1,
                    RecordFlag::ZeroDivisor => 2,
                    RecordFlag::Overflow => 3,
                },
                mask: 1,
            }),
            LeafSource::Quotient | LeafSource::Gap => {
                let width = opcode.width();
                let class = opcode.class();
                let kind = match read {
                    LeafSource::Quotient => ViewKind::Quotient,
                    _ => ViewKind::GapWithZero,
                };
                let view = class
                    .views()
                    .iter()
                    .find(|view| view.kind == kind)
                    .ok_or(RecordProjectionError::Shape)?;
                let end = view.offset as usize + width.bits() as usize;
                if end.div_ceil(8) > span.stride {
                    return Err(RecordProjectionError::Shape);
                }
                Ok(Self {
                    read: Read::Logical,
                    shift: u64::from(view.offset),
                    mask: match read {
                        LeafSource::Quotient => width.mask(),
                        _ => width.mask() >> 1,
                    },
                })
            }
        }
    }
}

pub(crate) fn split_read(
    read: LeafSource,
    opcode: MOpcode,
) -> Result<[u64; 3], RecordProjectionError> {
    let span = Span {
        stride: opcode.class().logical_bits().div_ceil(8) as usize,
        ..Span::default()
    };
    let s = Selection::leaf(read, opcode, span)?;
    Ok([s.read as u64, s.shift, s.mask])
}

struct SplitTerm<'a> {
    span: Span,
    select: Selection,
    records: RecordWindow,
    width: usize,
    point: &'a [F128],
    table: &'a [F128],
    coefficient: F128,
}

impl<'a> SplitTerm<'a> {
    fn original(
        span: Span,
        select: Selection,
        live: usize,
        tensor: &'a OmegaTensor,
    ) -> Result<Self, RecordProjectionError> {
        let first = tensor.start();
        let end = first
            .checked_add(domain(tensor.local_log())?)
            .ok_or(RecordProjectionError::Shape)?;
        Ok(Self {
            span,
            select,
            records: RecordWindow {
                first,
                end: end.min(live),
                low_records: tensor.low_records(),
                high_shift: tensor.low_log(),
            },
            width: tensor.bits().width(),
            point: tensor.point(),
            table: tensor.table(),
            coefficient: tensor.coefficient,
        })
    }
}

#[derive(Default)]
pub(crate) struct SplitPlan {
    descriptors: Vec<u64>,
    factors: Vec<u64>,
    ends: Vec<u64>,
    largest: usize,
}

impl SplitPlan {
    /// Selects full native words and flags from the five-word record, and
    /// signed remainder views from the device-packed payload.
    pub(crate) fn add_native(
        &mut self,
        opcode: MOpcode,
        read: LeafSource,
        weight: &Omega,
        [first, live, logical, stride]: [usize; 4],
    ) -> Result<(), RecordProjectionError> {
        let span = Span {
            logical,
            stride,
            first,
            pointers: 0,
        };
        let raw = |shift, mask| Selection {
            read: Read::Raw,
            shift,
            mask,
        };
        let select = match read {
            LeafSource::Word(word) => raw(64 * Read::from(word) as u64, u64::MAX),
            LeafSource::Flag(flag) => raw(
                4 * 64
                    + match flag {
                        RecordFlag::ZeroDivisor => 8,
                        RecordFlag::Overflow => 9,
                        RecordFlag::KeysDiffer => 10,
                    },
                1,
            ),
            LeafSource::Quotient | LeafSource::Gap => Selection::leaf(read, opcode, span)?,
        };
        self.add_leaf(span, select, read, live, weight)
    }

    fn add_leaf(
        &mut self,
        span: Span,
        select: Selection,
        read: LeafSource,
        live: usize,
        weight: &Omega,
    ) -> Result<(), RecordProjectionError> {
        for tensor in weight.table_tensors() {
            if tensor.bits() != read.bits() {
                return Err(RecordProjectionError::Shape);
            }
            self.add(SplitTerm::original(span, select, live, tensor)?)?;
        }
        self.end_job();
        Ok(())
    }

    pub(crate) fn packet(mut self) -> (ProjectionArgs, Vec<u64>, Vec<u64>) {
        let args = ProjectionArgs {
            count: (self.descriptors.len() / SPLIT_TERM_WORDS) as u64,
            jobs: self.ends.len() as u64,
            tiles: self.largest.div_ceil(THREADS).clamp(1, MAX_TILES) as u64,
            ..ProjectionArgs::default()
        };
        self.descriptors.append(&mut self.ends);
        (args, self.descriptors, self.factors)
    }

    fn add(&mut self, term: SplitTerm<'_>) -> Result<(), RecordProjectionError> {
        let records = term.records;
        let count = records.end.saturating_sub(records.first);
        if count == 0 {
            return Ok(());
        }
        let eq_base = self.factors.len() / FIELD_WORDS;
        let eq_low = extend_split(&mut self.factors, term.point)?;
        let table_base = self.factors.len() / FIELD_WORDS;
        self.factors
            .extend(term.table.iter().copied().flat_map(limbs));
        self.descriptors.extend(term.span.words());
        self.descriptors.extend([
            term.select.read as u64,
            term.select.shift,
            term.select.mask,
            records.first as u64,
            count as u64,
            records.low_records as u64,
            term.width as u64,
            eq_base as u64,
            eq_low as u64,
            table_base as u64,
            // The kernel's high-row offset slot; aligned windows start at row 0.
            0,
            records.high_shift as u64,
        ]);
        self.descriptors.extend(limbs(term.coefficient));
        self.largest = self.largest.max(count);
        Ok(())
    }

    fn end_job(&mut self) {
        self.ends
            .push((self.descriptors.len() / SPLIT_TERM_WORDS) as u64);
    }
}
fn domain(bits: usize) -> Result<usize, RecordProjectionError> {
    u32::try_from(bits)
        .ok()
        .and_then(|bits| 1usize.checked_shl(bits))
        .ok_or(RecordProjectionError::Shape)
}

#[cfg(all(test, feature = "test-utils"))]
// keep: (c) compact sparse inputs preserve native position, signed keys, old rd and the live bound.
#[test]
#[expect(
    unsafe_code,
    reason = "the host sparse reader borrows fixed arrays synchronously"
)]
fn placed_sparse_rows_match_native() -> Result<(), RecordProjectionError> {
    unsafe extern "C" {
        fn binary_jolt_bitz_sparse_placed_row_host(
            placed: *const PlacedM,
            first: u64,
            pointers: u64,
            member: *const [u64; 7],
            index: u64,
            output: *mut [u64; 3],
        );
    }
    let mut rows = [[0u64; 4]; 65];
    let mut slab = [u64::MAX; 100];
    let mut trace = [[0u64; 65]; 4];
    for rank in 0..64 {
        let cycle = rank + 1;
        let digit = |v: usize| (1_u64 << v) >> 1;
        rows[cycle][1] = (digit(rank & 7) << 2)
            | (digit(rank >> 3) << 9)
            | ((rank & 3) as u64)
            | (((rank >> 2) as u64 & 1) << 16);
        trace[1][cycle] = !((rank as u64) << 13);
        trace[2][cycle] = 0x0123_4567_89ab_cdef;
        trace[3][cycle] = cycle as u64;
        let shift = 32 * (rank % 2);
        let packed = &mut slab[1 + rank / 2];
        *packed = (*packed & !(u64::from(u32::MAX) << shift)) | ((cycle as u64) << shift);
        slab[36 + rank] = u64::MAX - 2 * rank as u64;
    }
    let mut fault = 0u32;
    let placed = PlacedM::new(
        slab.as_ptr().addr() as u64,
        34 * WORD_BYTES,
        rows.as_ptr().addr() as u64,
        trace.each_ref().map(|column| column.as_ptr().addr() as u64),
        [66, 73, 64, 65, 80],
        65,
        (&raw mut fault).addr() as u64,
    )?;
    let address = slab.as_ptr().addr() as u64;
    let fields = slab.len() / FIELD_WORDS;
    assert!(placed.contains_class(address, fields, 1, 8, 64));
    assert!(!placed.contains_class(address, fields - 2, 1, 8, 64));
    assert!(!placed.contains_class(address, fields, 1, 20, 64));
    assert!(!placed.contains_class(address, fields, u64::MAX, 8, 64));
    assert!(!placed.contains_class(address + 8, fields, 1, 8, 64));
    let read = |kind, width: u64, left, right, index| {
        let member = [kind, 6, 7, 65, width, left, right];
        let mut out = [u64::MAX; 3];
        // SAFETY: the 65th pointer is poison. The device checks it before accessing any row.
        unsafe {
            binary_jolt_bitz_sparse_placed_row_host(
                &raw const placed,
                2,
                8,
                &raw const member,
                index,
                &raw mut out,
            );
        }
        out
    };
    for rank in 0_u64..64 {
        let cycle = rank as usize + 1;
        let meta = rank | ((rank & 4) << 4) | ((rank & 1) << 7) | (1 << 8);
        let advice = slab[36 + rank as usize];
        for width in [32, 64] {
            let mask = u64::MAX >> (64 - width);
            let divisor = trace[1][cycle] & mask;
            let rd = (trace[2][cycle] ^ trace[3][cycle]) & mask;
            assert_eq!(read(0, width, 2, 1, rank), [rd, divisor, meta]);
            assert_eq!(
                read(1, width, 3, 21, rank),
                [advice & mask, !divisor & mask, meta]
            );
            assert_eq!(read(2, width, 0, 0, rank), [advice & mask, 0, rank]);
        }
    }
    assert_eq!(fault, 0);
    assert_eq!(read(0, 64, 2, 1, 64), [0; 3]);
    assert_eq!(fault, 1);
    Ok(())
}
