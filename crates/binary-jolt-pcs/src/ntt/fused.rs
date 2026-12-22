//! Cache-blocked multi-layer top passes and fused coset-replication pass for [`Encoder`].

use super::{Encoder, APPLE_ARM64, STRIDED_TILE_BYTES};
#[cfg(feature = "arch")]
use crate::arch::ntt::{FullTwiddle, PreparedTwiddle};
use crate::parallel::par_init_coset_tiles_reuse;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::field::{pack, OpeningField};
use jolt_field::F128;
use rayon::prelude::*;
#[cfg(feature = "arch")]
use std::any::TypeId;
use std::ops::Range;

#[cfg(all(
    feature = "arch",
    any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "aes",
            target_endian = "little"
        )
    )
))]
use crate::arch::ntt::butterfly_radix8_origin;

// Layers above the cache windows: at most 6 per pass so typical 2^22 commits
// fuse all top layers into a single DRAM pass.
pub(crate) const FUSED_LAYERS: usize = 6;
pub(super) const FUSED_ROWS: usize = 1 << FUSED_LAYERS;
// Smaller tiles bound scratch space when the first pass needs a coset copy.
pub(crate) const FUSED_TILE_BYTES: usize = 1 << 16;

// At most this many pieces per thread in one fused pass. Every split spends
// part of this budget, so a pass makes fewer joins than pieces under any
// scheduler.
pub(super) const FUSED_PIECES_PER_THREAD: usize = 32;

/// The row and tile sizes of one fused pass.
#[derive(Clone, Copy)]
pub(super) struct FusedShape {
    pub(super) rows: usize,
    pub(super) row_len: usize,
    pub(super) tile: usize,
}

/// Part of a fused pass, starting at run `run`, that may still split into
/// `pieces` pieces.
pub(super) struct FusedPart<'a, F> {
    pub(super) span: FusedSpan<'a, F>,
    pub(super) run: usize,
    pub(super) pieces: usize,
}

#[expect(
    clippy::large_enum_variant,
    reason = "parts move by value through the splitter; boxing would allocate"
)]
pub(super) enum FusedSpan<'a, F> {
    /// Whole runs.
    Runs(&'a mut [F]),
    /// The same column range of every row of one run.
    Columns([&'a mut [F]; FUSED_ROWS]),
}

impl FusedShape {
    pub(super) fn rows_of<F>(self, run: &mut [F]) -> [&mut [F]; FUSED_ROWS] {
        let mut rows: [&mut [F]; FUSED_ROWS] = std::array::from_fn(|_| &mut [][..]);
        for (row, chunk) in rows.iter_mut().zip(run.chunks_mut(self.row_len)) {
            *row = chunk;
        }
        rows
    }

    /// Halves `part` and its piece budget: across runs while it has several,
    /// then across the tiles of its one run.
    pub(super) fn split<F>(
        self,
        part: FusedPart<'_, F>,
    ) -> (FusedPart<'_, F>, Option<FusedPart<'_, F>>) {
        let FusedPart { span, run, pieces } = part;
        let (low, high) = (pieces / 2, pieces - pieces / 2);
        match span {
            FusedSpan::Runs(data) if pieces >= 2 && data.len() >= 2 * self.rows * self.row_len => {
                let runs = data.len() / (self.rows * self.row_len);
                let (head, tail) = data.split_at_mut(runs / 2 * self.rows * self.row_len);
                let head = FusedPart {
                    span: FusedSpan::Runs(head),
                    run,
                    pieces: low,
                };
                let tail = FusedPart {
                    span: FusedSpan::Runs(tail),
                    run: run + runs / 2,
                    pieces: high,
                };
                (head, Some(tail))
            }
            FusedSpan::Runs(data) if pieces >= 2 => self.split(FusedPart {
                span: FusedSpan::Columns(self.rows_of(data)),
                run,
                pieces,
            }),
            FusedSpan::Columns(mut rows) if pieces >= 2 && rows[0].len() > self.tile => {
                let mid = rows[0].len().div_ceil(self.tile) / 2 * self.tile;
                let mut upper: [&mut [F]; FUSED_ROWS] = std::array::from_fn(|_| &mut [][..]);
                for (row, upper) in rows[..self.rows].iter_mut().zip(&mut upper) {
                    let (head, tail) = std::mem::take(row).split_at_mut(mid);
                    *row = head;
                    *upper = tail;
                }
                let head = FusedPart {
                    span: FusedSpan::Columns(rows),
                    run,
                    pieces: low,
                };
                let tail = FusedPart {
                    span: FusedSpan::Columns(upper),
                    run,
                    pieces: high,
                };
                (head, Some(tail))
            }
            span => (FusedPart { span, run, pieces }, None),
        }
    }
}

impl<F: OpeningField> Encoder<'_, F> {
    /// Splits `layers` into passes of at most `FUSED_LAYERS`, highest first.
    pub(super) fn fused_passes(layers: Range<usize>) -> impl Iterator<Item = Range<usize>> {
        let passes = layers.len().div_ceil(FUSED_LAYERS);
        let mut high = layers.end;
        (0..passes).map(move |pass| {
            let low = high - (high - layers.start).div_ceil(passes - pass);
            let pass = low..high;
            high = low;
            pass
        })
    }

    /// Applies `layers` in one parallel pass. A tile is one column range of a
    /// run's rows of `2^layers.start` positions; all these layers' butterflies
    /// stay within a tile, so each tile is loaded once.
    pub(super) fn fused_layers(&self, data: &mut [F], lanes: usize, layers: Range<usize>) {
        self.fused_layers_at(data, lanes, layers, 0);
    }

    pub(super) fn fused_layers_at(
        &self,
        data: &mut [F],
        lanes: usize,
        layers: Range<usize>,
        base_offset: usize,
    ) {
        let rows = 1usize << layers.len();
        let row_len = lanes << layers.start;
        let tile = (STRIDED_TILE_BYTES / (rows * std::mem::size_of::<F>())).clamp(1, row_len);
        let shape = FusedShape {
            rows,
            row_len,
            tile,
        };
        self.fused_pass_at(data, shape, layers, base_offset);
    }

    /// Applies `layers` to `data` in tiles of `shape`. Rayon's adaptive
    /// splitter halves the pass across runs, then across one run's tiles,
    /// within a fixed piece budget; each piece's tiles run in order.
    #[cfg(test)]
    pub(super) fn fused_pass(&self, data: &mut [F], shape: FusedShape, layers: Range<usize>) {
        self.fused_pass_at(data, shape, layers, 0);
    }

    pub(super) fn fused_pass_at(
        &self,
        data: &mut [F],
        shape: FusedShape,
        layers: Range<usize>,
        base_offset: usize,
    ) {
        let pieces = FUSED_PIECES_PER_THREAD.saturating_mul(rayon::current_num_threads());
        let pass = FusedPart {
            span: FusedSpan::Runs(data),
            run: 0,
            pieces,
        };
        let use_scratch = shape.rows >= 32 && shape.row_len * std::mem::size_of::<F>() >= 4096;
        rayon::iter::split(pass, |part| shape.split(part)).for_each_init(
            || {
                if use_scratch {
                    vec![F::zero(); shape.rows * shape.tile]
                } else {
                    Vec::new()
                }
            },
            |scratch, part| self.fused_part_at(shape, &layers, part, base_offset, scratch),
        );
    }

    /// Applies `layers` to every tile of `part`, in order.
    #[cfg(test)]
    pub(super) fn fused_part(
        &self,
        shape: FusedShape,
        layers: &Range<usize>,
        part: FusedPart<'_, F>,
    ) {
        let mut scratch = Vec::new();
        self.fused_part_at(shape, layers, part, 0, &mut scratch);
    }

    fn fused_part_at(
        &self,
        shape: FusedShape,
        layers: &Range<usize>,
        part: FusedPart<'_, F>,
        base_offset: usize,
        scratch: &mut Vec<F>,
    ) {
        match part.span {
            FusedSpan::Runs(data) => {
                for (offset, run) in data.chunks_mut(shape.rows * shape.row_len).enumerate() {
                    let base = base_offset + ((part.run + offset) << layers.end);
                    self.fused_tiles(shape, layers, base, shape.rows_of(run), scratch);
                }
            }
            FusedSpan::Columns(rows) => {
                self.fused_tiles(
                    shape,
                    layers,
                    base_offset + (part.run << layers.end),
                    rows,
                    scratch,
                );
            }
        }
    }

    fn fused_twiddles(&self, rows: usize, layers: &Range<usize>, base: usize) -> [F; FUSED_ROWS] {
        let mut twiddles = [F::zero(); FUSED_ROWS];
        for l in layers.clone().rev() {
            let half = 1usize << (l - layers.start);
            let groups = rows / (2 * half);
            for group in 0..groups {
                twiddles[groups + group] = self.table.w_hat(l, (base + (group << (l + 1))) as u32);
            }
        }
        twiddles
    }

    /// Applies `layers` to each tile of these equal rows of the run at `base`.
    fn fused_tiles(
        &self,
        shape: FusedShape,
        layers: &Range<usize>,
        base: usize,
        mut rows: [&mut [F]; FUSED_ROWS],
        scratch: &mut Vec<F>,
    ) {
        let twiddles = self.fused_twiddles(shape.rows, layers, base);
        #[cfg(feature = "arch")]
        let prepared = (TypeId::of::<F>() == TypeId::of::<F128>())
            .then(|| twiddles.map(|t| PreparedTwiddle::new(F128::from_raw(t.raw_bits()))));
        let len = rows[0].len();
        // Only copy into a contiguous scratch tile when the row count would
        // exceed typical L1D set associativity (>= 32 power-of-two-strided rows).
        let use_scratch = shape.rows >= 32 && shape.row_len * std::mem::size_of::<F>() >= 4096;
        if use_scratch {
            let need = shape.rows * shape.tile.min(len);
            if scratch.len() < need {
                scratch.resize(need, F::zero());
            }
            for start in (0..len).step_by(shape.tile) {
                let width = shape.tile.min(len - start);
                let tile_buf = &mut scratch[..shape.rows * width];
                for (r, row) in rows[..shape.rows].iter().enumerate() {
                    tile_buf[r * width..(r + 1) * width]
                        .copy_from_slice(&row[start..start + width]);
                }
                #[cfg(feature = "arch")]
                if let Some(prepared) = prepared.as_ref() {
                    if let Some(f128_buf) = Self::as_f128_mut(tile_buf) {
                        Self::fused_tile_contiguous_f128(
                            f128_buf,
                            shape.rows,
                            width,
                            layers.clone(),
                            prepared,
                        );
                        for (r, row) in rows[..shape.rows].iter_mut().enumerate() {
                            row[start..start + width]
                                .copy_from_slice(&tile_buf[r * width..(r + 1) * width]);
                        }
                        continue;
                    }
                }
                Self::fused_tile_contiguous(tile_buf, shape.rows, width, layers.clone(), &twiddles);
                for (r, row) in rows[..shape.rows].iter_mut().enumerate() {
                    row[start..start + width]
                        .copy_from_slice(&tile_buf[r * width..(r + 1) * width]);
                }
            }
            return;
        }
        for start in (0..len).step_by(shape.tile) {
            let width = shape.tile.min(len - start);
            let mut head: [&mut [F]; FUSED_ROWS] = std::array::from_fn(|_| &mut [][..]);
            for (row, head) in rows[..shape.rows].iter_mut().zip(&mut head) {
                let (columns, tail) = std::mem::take(row).split_at_mut(width);
                *head = columns;
                *row = tail;
            }
            #[cfg(feature = "arch")]
            if let Some(prepared) = prepared.as_ref() {
                Self::fused_tile_with_prepared(&mut head[..shape.rows], layers.clone(), prepared);
                continue;
            }
            Self::fused_tile_with_twiddles(&mut head[..shape.rows], layers.clone(), &twiddles);
        }
    }

    /// Fuses coset replication of `message` with the first top pass (`layers.end == self.c`),
    /// writing `coset_count` cosets starting at `coset_start` directly into `out`.
    pub(super) fn fused_first_pass_from_slice(
        &self,
        message: &[F],
        out: Option<Vec<F>>,
        coset_start: usize,
        coset_count: usize,
        layers: Range<usize>,
    ) -> Result<Vec<F>, WhirError> {
        let num_rows = 1usize << layers.len();
        let row_len = self.lanes << layers.start;
        let tile = (FUSED_TILE_BYTES / (num_rows * std::mem::size_of::<F>())).clamp(1, row_len);

        let twiddles: Vec<[F; FUSED_ROWS]> = (0..coset_count)
            .map(|q| self.fused_twiddles(num_rows, &layers, (coset_start + q) << self.c))
            .collect();
        #[cfg(feature = "arch")]
        let prepared: Option<Vec<[PreparedTwiddle; FUSED_ROWS]>> =
            (TypeId::of::<F>() == TypeId::of::<F128>()).then(|| {
                twiddles
                    .iter()
                    .map(|tw| tw.map(|t| PreparedTwiddle::new(F128::from_raw(t.raw_bits()))))
                    .collect()
            });

        let target_pieces = FUSED_PIECES_PER_THREAD
            .saturating_mul(rayon::current_num_threads())
            .max(1);
        let tiles_total = row_len.div_ceil(tile);
        let chunk_cols = tiles_total.div_ceil(target_pieces).max(1) * tile;

        par_init_coset_tiles_reuse(
            WhirPart::Leaves,
            coset_count,
            num_rows,
            row_len,
            chunk_cols,
            out,
            || {
                (
                    vec![F::zero(); num_rows * tile],
                    if coset_count > 1 {
                        vec![F::zero(); num_rows * tile]
                    } else {
                        Vec::new()
                    },
                )
            },
            |(src_buf, work_buf), col_base, chunk_len, coset_rows| {
                for off in (0..chunk_len).step_by(tile) {
                    let width = tile.min(chunk_len - off);
                    let src_tile = &mut src_buf[..num_rows * width];
                    for r in 0..num_rows {
                        let m_off = r * row_len + col_base + off;
                        src_tile[r * width..(r + 1) * width]
                            .copy_from_slice(&message[m_off..m_off + width]);
                    }
                    for q in 0..coset_count {
                        let buf: &mut [F] = if q + 1 < coset_count {
                            let w = &mut work_buf[..num_rows * width];
                            w.copy_from_slice(src_tile);
                            w
                        } else {
                            &mut *src_tile
                        };
                        #[cfg(feature = "arch")]
                        let handled = if let Some(prepared) = prepared.as_ref() {
                            if let Some(f128_buf) = Self::as_f128_mut(buf) {
                                Self::fused_tile_contiguous_f128(
                                    f128_buf,
                                    num_rows,
                                    width,
                                    layers.clone(),
                                    &prepared[q],
                                );
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        #[cfg(not(feature = "arch"))]
                        let handled = false;
                        if !handled {
                            Self::fused_tile_contiguous(
                                buf,
                                num_rows,
                                width,
                                layers.clone(),
                                &twiddles[q],
                            );
                        }
                        for (r, dst_row) in coset_rows[q].iter_mut().enumerate() {
                            dst_row.extend_from_slice(&buf[r * width..(r + 1) * width])?;
                        }
                    }
                }
                Ok(())
            },
        )
    }

    #[cfg(feature = "arch")]
    #[inline(always)]
    pub(super) fn as_f128_mut(data: &mut [F]) -> Option<&mut [F128]> {
        crate::arch::as_f128_pair_mut(data, &mut []).map(|(a, _)| a)
    }

    /// Applies `layers` to `rows` contiguous rows of `width` elements in L1D scratch.
    fn fused_tile_contiguous(
        buf: &mut [F],
        rows: usize,
        width: usize,
        layers: Range<usize>,
        twiddles: &[F; FUSED_ROWS],
    ) {
        for l in layers.clone().rev() {
            let half = 1usize << (l - layers.start);
            let groups = rows / (2 * half);
            let group_stride = 2 * half * width;
            let half_stride = half * width;
            for (group, chunk) in buf.chunks_exact_mut(group_stride).enumerate() {
                let twiddle = twiddles[groups + group];
                let (top, bot) = chunk.split_at_mut(half_stride);
                Self::butterfly(top, bot, twiddle);
            }
        }
    }

    #[cfg(all(
        feature = "arch",
        any(
            target_arch = "x86_64",
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_feature = "aes",
                target_endian = "little"
            )
        )
    ))]
    fn radix8_origin(
        buf: &mut [F128],
        stride: usize,
        twiddles: &[PreparedTwiddle; FUSED_ROWS],
    ) -> bool {
        if let [PreparedTwiddle::Zero, PreparedTwiddle::Zero, PreparedTwiddle::Full(b), PreparedTwiddle::Zero, PreparedTwiddle::Full(c), PreparedTwiddle::Full(d), PreparedTwiddle::Full(e)] =
            &twiddles[1..8]
        {
            butterfly_radix8_origin(buf, stride, &[*b, *c, *d, *e]);
            true
        } else {
            false
        }
    }

    /// Applies `layers` to `rows` contiguous `F128` rows using hoisted `PreparedTwiddle`s,
    /// keeping up to three layers in registers per load.
    #[cfg(feature = "arch")]
    fn fused_tile_contiguous_f128(
        buf: &mut [F128],
        rows: usize,
        width: usize,
        layers: Range<usize>,
        twiddles: &[PreparedTwiddle; FUSED_ROWS],
    ) {
        let mut l = layers.end;
        #[cfg(any(
            target_arch = "x86_64",
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_feature = "aes",
                target_endian = "little"
            )
        ))]
        if layers.len() >= 3
            && layers.len() != 4
            && Self::radix8_origin(buf, rows / 8 * width, twiddles)
        {
            l -= 3;
        }
        while l >= layers.start + 2 {
            let l_lo = l - 2;
            let quarter = 1usize << (l_lo - layers.start);
            let groups = rows / (4 * quarter);
            let group_stride = 4 * quarter * width;
            let q_stride = quarter * width;
            for (group, chunk) in buf.chunks_exact_mut(group_stride).enumerate() {
                let t1 = twiddles[groups + group];
                let t0a = twiddles[2 * groups + 2 * group];
                let t0b = twiddles[2 * groups + 2 * group + 1];
                PreparedTwiddle::butterfly_radix4(chunk, q_stride, t1, t0a, t0b);
            }
            l = l_lo;
        }
        if l > layers.start {
            let half = 1usize << (l - 1 - layers.start);
            let groups = rows / (2 * half);
            let group_stride = 2 * half * width;
            let half_stride = half * width;
            for (group, chunk) in buf.chunks_exact_mut(group_stride).enumerate() {
                let twiddle = twiddles[groups + group];
                let (top, bot) = chunk.split_at_mut(half_stride);
                twiddle.butterfly(top, bot);
            }
        }
    }

    /// Fuse local layers, deriving sibling twiddles from their position-bit deltas.
    #[cfg(feature = "arch")]
    pub(super) fn local_prefix_f128(
        &self,
        data: &mut [F128],
        lanes: usize,
        base: usize,
        layers: Range<usize>,
    ) {
        let mut high = layers.end;
        while high >= layers.start + 2 {
            let l0 = high - 2;
            let l1 = high - 1;
            let half_pos = 1usize << l0;
            let block_pos = 4 * half_pos;
            let block_elems = block_pos * lanes;
            let runs = data.len() / block_elems;
            let stride = half_pos * lanes;
            let delta0 = FullTwiddle::from_f128(F128::from_raw(
                self.table.w_hat(l0, (2 * half_pos) as u32).raw_bits(),
            ));
            let bits = if runs > 1 { runs.ilog2() as usize } else { 0 };
            if runs > 1
                && runs.is_power_of_two()
                && bits <= 24
                && (base & (runs * block_pos - 1)) == 0
            {
                let mut step0 = [FullTwiddle::from_f128(F128::from_raw(0)); 24];
                let mut step1 = [FullTwiddle::from_f128(F128::from_raw(0)); 24];
                for k in 0..bits {
                    let mask = ((1u32 << (k + 1)) - 1) << (l0 + 2);
                    step0[k] = FullTwiddle::from_f128(F128::from_raw(
                        self.table.w_hat(l0, mask).raw_bits(),
                    ));
                    step1[k] = FullTwiddle::from_f128(F128::from_raw(
                        self.table.w_hat(l1, mask).raw_bits(),
                    ));
                }
                let mut t0 = FullTwiddle::from_f128(F128::from_raw(
                    self.table.w_hat(l0, base as u32).raw_bits(),
                ));
                let mut t1 = FullTwiddle::from_f128(F128::from_raw(
                    self.table.w_hat(l1, base as u32).raw_bits(),
                ));
                for (run, block) in data.chunks_exact_mut(block_elems).enumerate() {
                    if run > 0 {
                        let k = run.trailing_zeros() as usize;
                        t0 = t0.xor(step0[k]);
                        t1 = t1.xor(step1[k]);
                    }
                    PreparedTwiddle::butterfly_radix4(
                        block,
                        stride,
                        PreparedTwiddle::Full(t1),
                        PreparedTwiddle::Full(t0),
                        PreparedTwiddle::Full(t0.xor(delta0)),
                    );
                }
            } else {
                for (run, block) in data.chunks_exact_mut(block_elems).enumerate() {
                    let pos = (base + run * block_pos) as u32;
                    let t0 = FullTwiddle::from_f128(F128::from_raw(
                        self.table.w_hat(l0, pos).raw_bits(),
                    ));
                    let t1 = FullTwiddle::from_f128(F128::from_raw(
                        self.table.w_hat(l1, pos).raw_bits(),
                    ));
                    PreparedTwiddle::butterfly_radix4(
                        block,
                        stride,
                        PreparedTwiddle::Full(t1),
                        PreparedTwiddle::Full(t0),
                        PreparedTwiddle::Full(t0.xor(delta0)),
                    );
                }
            }
            high = l0;
        }
        if high > layers.start {
            let l = layers.start;
            let run_positions = 1usize << (l + 1);
            let run_elems = run_positions * lanes;
            let runs = data.len() / run_elems;
            let bits = if runs > 1 { runs.ilog2() as usize } else { 0 };
            if runs > 1
                && runs.is_power_of_two()
                && bits <= 24
                && (base & (runs * run_positions - 1)) == 0
            {
                let mut steps = [FullTwiddle::from_f128(F128::from_raw(0)); 24];
                for (k, slot) in steps.iter_mut().take(bits).enumerate() {
                    let mask = ((1u32 << (k + 1)) - 1) << (l + 1);
                    *slot = FullTwiddle::from_f128(F128::from_raw(
                        self.table.w_hat(l, mask).raw_bits(),
                    ));
                }
                let mut twiddle = FullTwiddle::from_f128(F128::from_raw(
                    self.table.w_hat(l, base as u32).raw_bits(),
                ));
                for (run, block) in data.chunks_exact_mut(run_elems).enumerate() {
                    if run > 0 {
                        twiddle = twiddle.xor(steps[run.trailing_zeros() as usize]);
                    }
                    let (top, bot) = block.split_at_mut(block.len() / 2);
                    PreparedTwiddle::Full(twiddle).butterfly(top, bot);
                }
            } else {
                for (run, block) in data.chunks_exact_mut(run_elems).enumerate() {
                    let pos = (base + run * run_positions) as u32;
                    let twiddle =
                        PreparedTwiddle::new(F128::from_raw(self.table.w_hat(l, pos).raw_bits()));
                    let (top, bot) = block.split_at_mut(block.len() / 2);
                    twiddle.butterfly(top, bot);
                }
            }
        }
    }

    /// Applies `layers` to in-place `F128` row slices using hoisted `PreparedTwiddle`s.
    #[cfg(feature = "arch")]
    fn fused_tile_with_prepared(
        rows: &mut [&mut [F]],
        layers: Range<usize>,
        twiddles: &[PreparedTwiddle; FUSED_ROWS],
    ) {
        let total = rows.len();
        for l in layers.clone().rev() {
            let half = 1usize << (l - layers.start);
            let groups = total / (2 * half);
            for (group, rows) in rows.chunks_mut(2 * half).enumerate() {
                let twiddle = twiddles[groups + group];
                let (top, bot) = rows.split_at_mut(half);
                for (top, bot) in top.iter_mut().zip(bot) {
                    if let Some((top_f, bot_f)) = crate::arch::as_f128_pair_mut(top, bot) {
                        twiddle.butterfly(top_f, bot_f);
                    }
                }
            }
        }
    }

    /// Applies `layers` to the rows of one tile of the run at position `base`.
    #[cfg(test)]
    pub(super) fn fused_tile(&self, rows: &mut [&mut [F]], layers: Range<usize>, base: usize) {
        let twiddles = self.fused_twiddles(rows.len(), &layers, base);
        Self::fused_tile_with_twiddles(rows, layers, &twiddles);
    }

    /// Applies `layers` to the rows of one tile using hoisted twiddles.
    fn fused_tile_with_twiddles(
        rows: &mut [&mut [F]],
        layers: Range<usize>,
        twiddles: &[F; FUSED_ROWS],
    ) {
        let total = rows.len();
        for l in layers.clone().rev() {
            let half = 1usize << (l - layers.start);
            let groups = total / (2 * half);
            for (group, rows) in rows.chunks_mut(2 * half).enumerate() {
                let twiddle = twiddles[groups + group];
                let (top, bot) = rows.split_at_mut(half);
                for (top, bot) in top.iter_mut().zip(bot) {
                    Self::butterfly(top, bot, twiddle);
                }
            }
        }
    }
}

impl Encoder<'_, F128> {
    /// Fuses row unpacking, coset replication, and the first top pass (`layers.end == self.c`),
    /// reading `rows` once for all `coset_count` cosets starting at `coset_start`.
    pub(super) fn fused_first_pass_from_rows(
        &self,
        rows: &[[u64; 4]],
        out: Option<Vec<F128>>,
        coset_start: usize,
        coset_count: usize,
        layers: Range<usize>,
    ) -> Result<Vec<F128>, WhirError> {
        let num_rows = 1usize << layers.len();
        let row_len = self.lanes << layers.start;
        debug_assert!(row_len.is_multiple_of(2));
        // A streaming commit has no second coset tile. Use that space to
        // double the contiguous read from each of the power-of-two-strided rows.
        let tile_bytes = if coset_count == 1 && APPLE_ARM64 {
            2 * STRIDED_TILE_BYTES
        } else {
            FUSED_TILE_BYTES
        };
        let raw_tile = (tile_bytes / (num_rows * size_of::<F128>())).clamp(2, row_len);
        let tile = (raw_tile & !1).max(2).min(row_len);

        let twiddles: Vec<[F128; FUSED_ROWS]> = (0..coset_count)
            .map(|q| self.fused_twiddles(num_rows, &layers, (coset_start + q) << self.c))
            .collect();
        #[cfg(feature = "arch")]
        let prepared: Vec<[PreparedTwiddle; FUSED_ROWS]> = twiddles
            .iter()
            .map(|tw| tw.map(PreparedTwiddle::new))
            .collect();

        let target_pieces = FUSED_PIECES_PER_THREAD
            .saturating_mul(rayon::current_num_threads())
            .max(1);
        let tiles_total = row_len.div_ceil(tile);
        let chunk_cols = tiles_total.div_ceil(target_pieces).max(1) * tile;
        let row_stride_rows = row_len / 2;

        par_init_coset_tiles_reuse(
            WhirPart::Leaves,
            coset_count,
            num_rows,
            row_len,
            chunk_cols,
            out,
            || {
                (
                    vec![F128::from_raw(0); num_rows * tile],
                    if coset_count > 1 {
                        vec![F128::from_raw(0); num_rows * tile]
                    } else {
                        Vec::new()
                    },
                )
            },
            |(src_buf, work_buf), col_base, chunk_len, coset_rows| {
                for off in (0..chunk_len).step_by(tile) {
                    let width = tile.min(chunk_len - off);
                    let src_tile = &mut src_buf[..num_rows * width];
                    let row_col_start = usize::midpoint(col_base, off);
                    let row_width = width / 2;
                    for r in 0..num_rows {
                        let src_rows = &rows[r * row_stride_rows + row_col_start
                            ..r * row_stride_rows + row_col_start + row_width];
                        let dst_slice = &mut src_tile[r * width..(r + 1) * width];
                        for (pair, row) in dst_slice.as_chunks_mut::<2>().0.iter_mut().zip(src_rows)
                        {
                            pair[0] = pack(row[0], row[1]);
                            pair[1] = pack(row[2], row[3]);
                        }
                    }
                    for q in 0..coset_count {
                        let buf: &mut [F128] = if q + 1 < coset_count {
                            let w = &mut work_buf[..num_rows * width];
                            w.copy_from_slice(src_tile);
                            w
                        } else {
                            &mut *src_tile
                        };
                        #[cfg(feature = "arch")]
                        Self::fused_tile_contiguous_f128(
                            buf,
                            num_rows,
                            width,
                            layers.clone(),
                            &prepared[q],
                        );
                        #[cfg(not(feature = "arch"))]
                        Self::fused_tile_contiguous(
                            buf,
                            num_rows,
                            width,
                            layers.clone(),
                            &twiddles[q],
                        );
                        for (r, dst_row) in coset_rows[q].iter_mut().enumerate() {
                            dst_row.extend_from_slice(&buf[r * width..(r + 1) * width])?;
                        }
                    }
                }
                Ok(())
            },
        )
    }

    /// Precomputes hoisted twiddles for applying `layers` on a contiguous tile at `base`.
    pub(crate) fn prepare_top_layers(&self, layers: Range<usize>, base: usize) -> TopLayerTwiddles {
        let rows = 1usize << layers.len();
        let twiddles = self.fused_twiddles(rows, &layers, base);
        #[cfg(feature = "arch")]
        let prepared = twiddles.map(PreparedTwiddle::new);
        TopLayerTwiddles {
            #[cfg(feature = "arch")]
            prepared,
            #[cfg(not(feature = "arch"))]
            twiddles,
            layers,
        }
    }
}

/// Precomputed twiddles for applying a contiguous top-layer tile transform.
pub(crate) struct TopLayerTwiddles {
    #[cfg(feature = "arch")]
    prepared: [PreparedTwiddle; FUSED_ROWS],
    #[cfg(not(feature = "arch"))]
    twiddles: [F128; FUSED_ROWS],
    layers: Range<usize>,
}

impl TopLayerTwiddles {
    #[inline]
    pub(crate) fn apply_tile_masked(
        &self,
        buf: &mut [F128],
        rows: usize,
        width: usize,
        active_mask: u64,
    ) {
        #[cfg(feature = "arch")]
        {
            let has_range = |start: usize, len: usize| -> bool {
                let bits = if len >= 64 {
                    u64::MAX
                } else {
                    ((1u64 << len) - 1) << start
                };
                (active_mask & bits) != 0
            };
            let mut l = self.layers.end;
            #[cfg(any(
                target_arch = "x86_64",
                all(
                    target_arch = "aarch64",
                    target_feature = "neon",
                    target_feature = "aes",
                    target_endian = "little"
                )
            ))]
            if self.layers.len() >= 5
                && (0..8).all(|i| has_range(i * (rows / 8), rows / 8))
                && Encoder::<F128>::radix8_origin(buf, rows / 8 * width, &self.prepared)
            {
                l -= 3;
            }
            while l >= self.layers.start + 2 {
                let l_lo = l - 2;
                let quarter = 1usize << (l_lo - self.layers.start);
                let groups = rows / (4 * quarter);
                let q_stride = quarter * width;
                for (group, chunk) in buf.chunks_exact_mut(4 * q_stride).enumerate() {
                    let row_start = group * 4 * quarter;
                    let (need_top, need_bot) = (
                        has_range(row_start, 2 * quarter),
                        has_range(row_start + 2 * quarter, 2 * quarter),
                    );
                    if !need_top && !need_bot {
                        continue;
                    }
                    let (t1, t0a, t0b) = (
                        self.prepared[groups + group],
                        self.prepared[2 * groups + 2 * group],
                        self.prepared[2 * groups + 2 * group + 1],
                    );
                    if need_top && need_bot {
                        PreparedTwiddle::butterfly_radix4(chunk, q_stride, t1, t0a, t0b);
                    } else {
                        let (top, bot) = chunk.split_at_mut(2 * q_stride);
                        t1.butterfly(top, bot);
                        let (half, t0) = if need_top { (top, t0a) } else { (bot, t0b) };
                        let (a, b) = half.split_at_mut(q_stride);
                        t0.butterfly(a, b);
                    }
                }
                l = l_lo;
            }
            if l > self.layers.start {
                let half = 1usize << (l - 1 - self.layers.start);
                let groups = rows / (2 * half);
                for (group, chunk) in buf.chunks_exact_mut(2 * half * width).enumerate() {
                    if !has_range(group * 2 * half, 2 * half) {
                        continue;
                    }
                    let (top, bot) = chunk.split_at_mut(half * width);
                    self.prepared[groups + group].butterfly(top, bot);
                }
            }
        }
        #[cfg(not(feature = "arch"))]
        {
            let _ = active_mask;
            Encoder::<F128>::fused_tile_contiguous(
                buf,
                rows,
                width,
                self.layers.clone(),
                &self.twiddles,
            );
        }
    }
}
