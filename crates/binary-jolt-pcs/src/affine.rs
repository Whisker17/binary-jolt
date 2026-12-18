//! Affine fold rounds of a Johnson level (`docs/book/src/02-commitment.md`).
//! The message index is `w·L + u` for `L` lanes, so `N` of
//! [`Projection`] acts on rows `w` of `L` contiguous lanes and a fold pairs the
//! adjacent lanes `2u', 2u' + 1` of one row.

use super::{FoldBuffers, ProductAccumulator, RoundState};
use binary_jolt_verifier::whir::error::{try_vec, WhirError, WhirPart};
use binary_jolt_verifier::whir::field::OpeningField;
use binary_jolt_verifier::whir::projection::{Gather, Projection};
use jolt_field::Accumulator;
#[cfg(feature = "test-utils")]
use jolt_field::F128;
use rayon::prelude::*;

/// The challenges `a`, `b` of an affine round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineResponse<F> {
    pub a: F,
    pub b: F,
}

/// One host Johnson level: each round's record `u_0, u_2, e_0, e_1`, the
/// folded message and weight, and the overflow.
#[cfg(feature = "test-utils")]
#[derive(Debug)]
pub struct AffineFolds {
    pub records: Vec<[F128; 4]>,
    pub message: Vec<F128>,
    pub weight: Vec<F128>,
    pub overflow: Vec<F128>,
}

/// Runs the affine rounds of a Johnson level with `K = 2^c` message rows,
/// answering round `j` with `rounds[j]`, for device conformance tests.
#[cfg(feature = "test-utils")]
pub fn affine_level(
    message: Vec<F128>,
    weight: Vec<F128>,
    c: usize,
    rounds: &[AffineResponse<F128>],
) -> Result<AffineFolds, WhirError> {
    let mut state = RoundState::new(message, weight)?;
    let mut records = Vec::with_capacity(rounds.len());
    let mut responses = rounds.iter().copied();
    let (overflow, _) = state.run_affine_level(c, rounds.len(), false, &mut |record| {
        records.push(record);
        responses.next().ok_or(WhirError::Shape {
            part: WhirPart::Rounds,
            expected: rounds.len(),
            actual: records.len(),
        })
    })?;
    Ok(AffineFolds {
        records,
        message: state.message,
        weight: state.weight,
        overflow,
    })
}

/// Largest values per block of the parallel passes at a level's first round.
/// A block stays in the fast caches from its fold to the next round's sums
/// over it; larger blocks spend less per row.
const BLOCK_LEN: usize = 1 << 15;
/// Smallest values per block when [`BLOCKS_PER_THREAD`] shrinks the blocks.
const MIN_BLOCK_LEN: usize = 1 << 12;
/// Blocks per thread that a level aims for, so short levels stay parallel.
/// A level of at most [`BLOCK_LEN`] values runs as one block, since waking
/// the pool costs more than the work it would share.
const BLOCKS_PER_THREAD: usize = 4;

/// `K = 2^c` message rows of `L` lanes, in blocks of `B` rows. Block `β`
/// keeps its rows in place at `β·B·L`: after `j` rounds they are its first
/// `B·L_j` values, with `L_j = L/2^j` lanes per row, so no round moves a
/// block and the level gathers the blocks once at its end.
///
/// A row `w` reads its previous row and its partner. Within a block, both are
/// at or after the row, except for the block's first row, whose previous and
/// partner are the last rows of other blocks: `B` divides `w` and
/// `w − 1 + 2^tz(w)`. Row `w`'s scale is `κ̄_tz(w)`, `scales[tz(w)]`.
struct Blocks<F: OpeningField> {
    projection: Projection<F>,
    scales: Vec<F>,
    rows: usize,
    lanes: usize,
    block_rows: usize,
}

/// One Johnson level's affine folds. Round `j`'s fold and round `j + 1`'s
/// sums run in one pass over each block. `edges` holds the odd lanes `m_o`
/// of every block's last row in the current round, which the pass reads
/// across blocks, and `next_edges` the same for the next round; `first`
/// holds `m_o` of each block's first row, which the row's own output
/// overwrites before the block's second row reads it. From round 1 on, the
/// fold reads `N(m_o)`, which the previous pass stored after the block's
/// rows. `scaled[z]` holds `b·κ̄_z` of the current round. The overflow
/// `h[s][u]` holds `j` rows of the current lanes after round `j`, and `spare`
/// receives the next overflow. Buffers keep their storage across rounds,
/// whose sizes do not grow after round 0.
pub(crate) struct AffineLevel<F: OpeningField> {
    blocks: Blocks<F>,
    msg_stride: usize,
    wt_stride: usize,
    folded: usize,
    count: usize,
    buffers: Option<FoldBuffers<F>>,
    scaled: Vec<F>,
    overflow: Vec<F>,
    spare: Vec<F>,
    edges: Vec<F>,
    next_edges: Vec<F>,
    first: Vec<F>,
}

/// Empties `buffer` with room for `len` elements, allocating only when its
/// storage is too small.
fn reuse<F>(buffer: &mut Vec<F>, part: WhirPart, len: usize) -> Result<(), WhirError> {
    buffer.clear();
    if buffer.capacity() < len {
        *buffer = try_vec(part, len)?;
    }
    Ok(())
}

/// The odd lanes `m_o` of one row's lane pairs.
fn odd_lanes<F: OpeningField>(row: &[F]) -> impl Iterator<Item = F> + '_ {
    row.as_chunks::<2>().0.iter().map(|&[_, odd]| odd)
}

/// `base + Σ x·y` over `terms`, with one reduction of the summed products.
#[inline]
fn add_products<F: OpeningField, const N: usize>(base: F, terms: [[F; 2]; N]) -> F {
    let mut sum = ProductAccumulator::<F>::default();
    for [x, y] in terms {
        sum.fmadd(x, y);
    }
    base + sum.reduce()
}

fn merge_sums<F: OpeningField>(
    mut a: [ProductAccumulator<F>; 4],
    b: [ProductAccumulator<F>; 4],
) -> [ProductAccumulator<F>; 4] {
    for (a, b) in a.iter_mut().zip(b) {
        a.merge(b);
    }
    a
}

impl<F: OpeningField> RoundState<F> {
    /// Runs `count` affine rounds and returns the overflow
    /// `h_K, …, h_(K+count−1)`. `respond` receives each record
    /// `u_0, u_2, e_0, e_1`. A level boundary returns the previous
    /// allocations. After an error the message and weight hold the rounds
    /// folded so far, contiguously.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn run_affine_level(
        &mut self,
        c: usize,
        count: usize,
        release: bool,
        respond: &mut impl FnMut([F; 4]) -> Result<AffineResponse<F>, WhirError>,
    ) -> Result<(Vec<F>, Option<FoldBuffers<F>>), WhirError> {
        let block_len = level_block_len(self.message.len());
        self.run_affine_blocks(c, count, release, block_len, respond)
    }

    /// [`RoundState::run_affine_level`] in blocks of about `block_len` values.
    #[cfg(any(test, feature = "test-utils"))]
    fn run_affine_blocks(
        &mut self,
        c: usize,
        count: usize,
        release: bool,
        block_len: usize,
        respond: &mut impl FnMut([F; 4]) -> Result<AffineResponse<F>, WhirError>,
    ) -> Result<(Vec<F>, Option<FoldBuffers<F>>), WhirError> {
        if count == 0 {
            let _ = level_rows(c, count, self.message.len())?;
            return Ok((Vec::new(), None));
        }
        let (mut level, first) = self.start_affine_blocks(c, count, release, block_len)?;
        let mut record = Some(first);
        while let Some(current) = record {
            match respond(current).and_then(|challenge| level.bind_round(self, challenge)) {
                Ok(next) => record = next,
                Err(error) => {
                    drop(level.finish(self));
                    return Err(error);
                }
            }
        }
        Ok(level.finish(self))
    }

    pub(crate) fn start_affine_level(
        &self,
        c: usize,
        count: usize,
        release: bool,
    ) -> Result<(AffineLevel<F>, [F; 4]), WhirError> {
        self.start_affine_blocks(c, count, release, level_block_len(self.message.len()))
    }

    fn start_affine_blocks(
        &self,
        c: usize,
        count: usize,
        release: bool,
        block_len: usize,
    ) -> Result<(AffineLevel<F>, [F; 4]), WhirError> {
        let rows = level_rows(c, count, self.message.len())?;
        self.validate_round()?;
        let buffers = self.level_buffers(release, count)?;
        let mut level = AffineLevel::new(
            c,
            rows,
            self.message.len() / rows,
            block_len,
            count,
            buffers,
        )?;
        let record = level.first_record(self)?;
        Ok((level, record))
    }

    /// Exact-size buffers for the message and weight after `count` more
    /// rounds, at a level boundary.
    fn level_buffers(
        &self,
        release: bool,
        count: usize,
    ) -> Result<Option<FoldBuffers<F>>, WhirError> {
        if !release {
            return Ok(None);
        }
        let len = self.message.len() >> count;
        Ok(Some((
            try_vec(WhirPart::FinalValues, len)?,
            try_vec(WhirPart::FinalValues, len)?,
        )))
    }
}

/// Values per block of a level of `len` values.
pub(crate) fn level_block_len(len: usize) -> usize {
    if len <= BLOCK_LEN {
        len
    } else {
        (len / (BLOCKS_PER_THREAD * rayon::current_num_threads())).clamp(MIN_BLOCK_LEN, BLOCK_LEN)
    }
}

/// `K = 2^c` for a level of `len` values that `count` rounds fold to `K`.
fn level_rows(c: usize, count: usize, len: usize) -> Result<usize, WhirError> {
    let rows = u32::try_from(c)
        .ok()
        .and_then(|c| 1usize.checked_shl(c))
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::Overflow,
        })?;
    let available = len.trailing_zeros() as usize;
    if !len.is_power_of_two() || count.checked_add(c) != Some(available) {
        return Err(WhirError::Shape {
            part: WhirPart::Rounds,
            expected: available.saturating_sub(c),
            actual: count,
        });
    }
    Ok(rows)
}

impl<F: OpeningField> Blocks<F> {
    fn block_len(&self) -> usize {
        self.block_rows * self.lanes
    }

    fn count(&self) -> usize {
        self.rows / self.block_rows
    }

    /// The last row of `block` with `lanes` lanes.
    fn last_row<'a>(&self, message: &'a [F], block: usize, stride: usize, lanes: usize) -> &'a [F] {
        let start = block * stride + (self.block_rows - 1) * lanes;
        &message[start..start + lanes]
    }

    /// `m_o` of the last row of `row`'s block, from `edges` of `half` lanes.
    fn edge<'a>(&self, edges: &'a [F], row: usize, half: usize) -> &'a [F] {
        let start = row / self.block_rows * half;
        &edges[start..start + half]
    }

    /// `κ̄` of `block`'s last row, which has a gather unless it is row 0.
    fn last_scale(&self, block: usize) -> Option<F> {
        let w = (block + 1) * self.block_rows - 1;
        self.projection.gather(w).map(|gather| gather.scale)
    }

    /// The odd lanes of every block's last row after this round's fold,
    /// which folds those lanes of that row a second time, ahead of the
    /// block's pass. Every block has at least two rows here, so its last row
    /// is odd and its own partner.
    fn fold_last_rows(
        &self,
        message: &[F],
        stride: usize,
        lanes: usize,
        [a, b]: [F; 2],
        stored: bool,
        edges: &mut [F],
    ) {
        let quarter = lanes / 4;
        edges
            .par_chunks_mut(quarter)
            .enumerate()
            .for_each(|(block, edge)| {
                let Some(scale) = self.last_scale(block) else {
                    return;
                };
                let (bs, row) = (b * scale, self.last_row(message, block, stride, lanes));
                if !stored {
                    let start = block * stride + (self.block_rows - 2) * lanes;
                    let previous = &message[start..start + lanes];
                    Self::fold_last_row([previous, row], [a, bs], edge);
                    return;
                }
                let start =
                    block * stride + self.block_rows * lanes + (self.block_rows - 1) * (lanes / 2);
                let n = message[start..start + lanes / 2].as_chunks::<2>().0;
                for (slot, (&[_, _, e1, o1], &[_, n1])) in
                    edge.iter_mut().zip(row.as_chunks::<4>().0.iter().zip(n))
                {
                    *slot = add_products(e1, [[a, e1 + o1], [bs, n1]]);
                }
            });
    }

    /// [`Blocks::fold_last_rows`] for one block's last row in the level's
    /// first round, from that row and its previous row, with `bs = b·κ̄` of
    /// the row.
    fn fold_last_row([previous, row]: [&[F]; 2], [a, bs]: [F; 2], edge: &mut [F]) {
        for (slot, (&[_, _, e1, o1], &[_, _, _, po1])) in edge.iter_mut().zip(
            row.as_chunks::<4>()
                .0
                .iter()
                .zip(previous.as_chunks::<4>().0),
        ) {
            *slot = add_products(e1, [[a, e1 + o1], [bs, po1 + o1]]);
        }
    }

    /// Adds `block`'s terms of `u_0, u_2, e_0, e_1`, for rows of `lanes`
    /// lanes, in one walk of each row's lane pairs. An odd
    /// row is its own partner, with `κ̄_0 = 1`; the even rows with one
    /// `z = tz(w)` share a sum of `e_0, e_1` terms, which the block scales
    /// by `κ̄_z` once. With `STORE`, `stored` receives each row's
    /// `n = m_o[previous] + m_o[partner]`, which the round's fold scales by
    /// `b·κ̄`, at `l·L_j/2` for row `l`.
    fn sums<const STORE: bool>(
        &self,
        message: &[F],
        weight: &[F],
        stored: &mut [F],
        block: usize,
        lanes: usize,
        edges: &[F],
    ) -> [ProductAccumulator<F>; 4] {
        let half = lanes / 2;
        let row = |l: usize| message[l * lanes..(l + 1) * lanes].as_chunks::<2>().0;
        let mut sums = [ProductAccumulator::<F>::default(); 4];
        // Even rows' `e_0, e_1` terms by `z = tz(w)`, scaled once by `κ̄_z`.
        // Row indices are `usize`, so `z < usize::BITS`.
        let mut scaled = [[ProductAccumulator::<F>::default(); 2]; usize::BITS as usize];
        let mut touched = 0usize;
        for l in 0..self.block_rows {
            let w = block * self.block_rows + l;
            let out = l * half;
            let pairs = row(l)
                .iter()
                .zip(weight[l * lanes..(l + 1) * lanes].as_chunks::<2>().0);
            let Some(Gather {
                previous, partner, ..
            }) = self.projection.gather(w)
            else {
                for (&[f0, f1], &[w0, w1]) in pairs {
                    sums[0].fmadd(f0, w0);
                    sums[1].fmadd(f0 + f1, w0 + w1);
                }
                continue;
            };
            let z = w.trailing_zeros();
            let row_sums = &mut scaled[z as usize];
            if l == 0 {
                touched |= 1 << z;
                let p = self.edge(edges, previous, half);
                let q = self.edge(edges, partner, half);
                for (u, (((&[f0, f1], &[w0, w1]), p), q)) in pairs.zip(p).zip(q).enumerate() {
                    sums[0].fmadd(f0, w0);
                    sums[1].fmadd(f0 + f1, w0 + w1);
                    let n = *p + *q;
                    if STORE {
                        stored[out + u] = n;
                    }
                    row_sums[0].fmadd(n, w0);
                    row_sums[1].fmadd(n, w1);
                }
            } else if partner == w {
                for (u, ((&[f0, f1], &[w0, w1]), &[_, po])) in pairs.zip(row(l - 1)).enumerate() {
                    sums[0].fmadd(f0, w0);
                    sums[1].fmadd(f0 + f1, w0 + w1);
                    let n = po + f1;
                    if STORE {
                        stored[out + u] = n;
                    }
                    sums[2].fmadd(n, w0);
                    sums[3].fmadd(n, w1);
                }
            } else {
                touched |= 1 << z;
                let q = row(partner - block * self.block_rows);
                for (u, (((&[f0, f1], &[w0, w1]), &[_, po]), &[_, qo])) in
                    pairs.zip(row(l - 1)).zip(q).enumerate()
                {
                    sums[0].fmadd(f0, w0);
                    sums[1].fmadd(f0 + f1, w0 + w1);
                    let n = po + qo;
                    if STORE {
                        stored[out + u] = n;
                    }
                    row_sums[0].fmadd(n, w0);
                    row_sums[1].fmadd(n, w1);
                }
            }
        }
        while touched != 0 {
            let z = touched.trailing_zeros() as usize;
            touched &= touched - 1;
            for (sum, row_sum) in sums[2..].iter_mut().zip(scaled[z]) {
                sum.fmadd(self.scales[z], row_sum.reduce());
            }
        }
        sums
    }

    /// Folds `block`'s rows of `lanes` lanes in place into its first half:
    /// the message to `(1+a)·m_e + a·m_o + b·N(m_o)` and the weight
    /// to `(1+a)·ω_e + a·ω_o`. Rows fold in ascending order, so row `l`'s
    /// output, ending at `(l+1)·L_j/2`, overwrites only rows already read,
    /// except row 0's input, which `first` keeps for row 1.
    #[expect(
        clippy::too_many_arguments,
        reason = "one block's slices, its index and lane count, the round's challenges and the cross-block rows"
    )]
    fn fold_block(
        &self,
        message: &mut [F],
        weight: &mut [F],
        first: &mut [F],
        block: usize,
        lanes: usize,
        a: F,
        scaled: &[F],
        edges: &[F],
    ) {
        let half = lanes / 2;
        for (slot, v) in first.iter_mut().zip(odd_lanes(&message[..lanes])) {
            *slot = v;
        }
        for l in 0..self.block_rows {
            let w = block * self.block_rows + l;
            // Row 0 has no gather and no `b` term.
            let bs = if w == 0 {
                F::zero()
            } else {
                scaled[w.trailing_zeros() as usize]
            };
            match self.projection.gather(w).map(|g| (g.previous, g.partner)) {
                Some((previous, partner)) if l == 0 => {
                    let p = self.edge(edges, previous, half);
                    let q = self.edge(edges, partner, half);
                    for u in 0..half {
                        let (e, o) = (message[2 * u], message[2 * u + 1]);
                        message[u] = add_products(e, [[a, e + o], [bs, p[u] + q[u]]]);
                    }
                }
                Some((_, partner)) if l == 1 => {
                    let (front, back) = message.split_at_mut(lanes);
                    let q = &back[(partner - w) * lanes..][..lanes];
                    let (row, out) = (&back[..lanes], &mut front[half..]);
                    for (((out, &[e, o]), &[_, qo]), &p) in out
                        .iter_mut()
                        .zip(row.as_chunks::<2>().0)
                        .zip(q.as_chunks::<2>().0)
                        .zip(&*first)
                    {
                        *out = add_products(e, [[a, e + o], [bs, p + qo]]);
                    }
                }
                Some((previous, partner)) if l == 2 => {
                    let p = (previous - block * self.block_rows) * lanes;
                    let q = (partner - block * self.block_rows) * lanes;
                    for u in 0..half {
                        let (po, qo) = (message[p + 2 * u + 1], message[q + 2 * u + 1]);
                        let (e, o) = (message[2 * lanes + 2 * u], message[2 * lanes + 2 * u + 1]);
                        message[lanes + u] = add_products(e, [[a, e + o], [bs, po + qo]]);
                    }
                }
                Some((_, partner)) => {
                    // From row 3 on, the output ends before the previous row.
                    let (front, back) = message.split_at_mut((l - 1) * lanes);
                    let (previous, row) = (&back[..lanes], &back[lanes..2 * lanes]);
                    let q = &back[(partner - w + 1) * lanes..][..lanes];
                    let out = &mut front[l * half..(l + 1) * half];
                    for (((out, &[e, o]), &[_, po]), &[_, qo]) in out
                        .iter_mut()
                        .zip(row.as_chunks::<2>().0)
                        .zip(previous.as_chunks::<2>().0)
                        .zip(q.as_chunks::<2>().0)
                    {
                        *out = add_products(e, [[a, e + o], [bs, po + qo]]);
                    }
                }
                None => {
                    for u in 0..half {
                        let (e, o) = (message[2 * u], message[2 * u + 1]);
                        message[u] = e + a * (e + o);
                    }
                }
            }
        }
        F::fold_adjacent(&mut weight[..self.block_rows * lanes], a);
    }

    /// [`Blocks::fold_block`] after the level's first round, from the `n` of
    /// each row that the previous pass stored after the block's rows. Row `l`'s
    /// output, ending at `(l+1)·L_j/2`, overwrites only rows already read.
    fn fold_block_stored(
        &self,
        message: &mut [F],
        weight: &mut [F],
        block: usize,
        lanes: usize,
        a: F,
        scaled: &[F],
    ) {
        let half = lanes / 2;
        let (message, stored) = message.split_at_mut(self.block_rows * lanes);
        for l in 0..self.block_rows {
            let w = block * self.block_rows + l;
            if w == 0 {
                for u in 0..half {
                    let (e, o) = (message[2 * u], message[2 * u + 1]);
                    message[u] = e + a * (e + o);
                }
                continue;
            }
            let bs = scaled[w.trailing_zeros() as usize];
            let n = &stored[l * half..(l + 1) * half];
            if l == 0 {
                for u in 0..half {
                    let (e, o) = (message[2 * u], message[2 * u + 1]);
                    message[u] = add_products(e, [[a, e + o], [bs, n[u]]]);
                }
                continue;
            }
            let (front, back) = message.split_at_mut(l * lanes);
            let out = &mut front[l * half..(l + 1) * half];
            for ((out, &[e, o]), &n) in out.iter_mut().zip(back[..lanes].as_chunks::<2>().0).zip(n)
            {
                *out = add_products(e, [[a, e + o], [bs, n]]);
            }
        }
        F::fold_adjacent(&mut weight[..self.block_rows * lanes], a);
    }
}

impl<F: OpeningField> AffineLevel<F> {
    /// Constructs a level whose first-round record and cross-block `edges` are
    /// computed alongside the caller's fused bridge fold, with strided `weight`.
    pub(crate) fn new_strided_first(
        c: usize,
        rows: usize,
        lanes: usize,
        count: usize,
        release: bool,
        wt_stride_factor: usize,
    ) -> Result<Self, WhirError> {
        let len = rows * lanes;
        let buffers = if release {
            let out_len = len >> count;
            Some((
                try_vec(WhirPart::FinalValues, out_len)?,
                try_vec(WhirPart::FinalValues, out_len)?,
            ))
        } else {
            None
        };
        let mut level = Self::new(c, rows, lanes, level_block_len(len), count, buffers)?;
        level.wt_stride = level.blocks.block_len() * wt_stride_factor;
        Ok(level)
    }

    pub(crate) fn block_rows(&self) -> usize {
        self.blocks.block_rows
    }

    pub(crate) fn block_count(&self) -> usize {
        self.blocks.count()
    }

    pub(crate) fn set_edges(&mut self, edges: Vec<F>) {
        self.edges = edges;
    }

    pub(crate) fn block_sums_first(
        &self,
        message: &[F],
        weight: &[F],
        block: usize,
    ) -> [ProductAccumulator<F>; 4] {
        self.blocks
            .sums::<false>(message, weight, &mut [], block, self.lanes(), &self.edges)
    }

    fn new(
        c: usize,
        rows: usize,
        lanes: usize,
        block_len: usize,
        count: usize,
        buffers: Option<FoldBuffers<F>>,
    ) -> Result<Self, WhirError> {
        if lanes < 2 {
            return Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: 2,
                actual: lanes,
            });
        }
        let target = (block_len / lanes).max(1);
        let block_rows = (1usize << target.ilog2()).clamp(rows.min(2), rows);
        let projection = Projection::new(c)?;
        let scales = (0..=c)
            .map(|z| projection.gather(1 << z).map(|g| g.scale))
            .collect::<Option<Vec<F>>>()
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Overflow,
            })?;
        let blocks = Blocks {
            projection,
            scales,
            rows,
            lanes,
            block_rows,
        };
        let half = rows / block_rows * (lanes / 2);
        let mut first = try_vec(WhirPart::Overflow, half)?;
        first.resize(half, F::zero());
        let stride = blocks.block_len();
        Ok(Self {
            blocks,
            msg_stride: stride,
            wt_stride: stride,
            folded: 0,
            count,
            buffers,
            scaled: Vec::new(),
            overflow: Vec::new(),
            spare: Vec::new(),
            edges: Vec::new(),
            next_edges: Vec::new(),
            first,
        })
    }

    /// Lanes per row in the current round.
    fn lanes(&self) -> usize {
        self.blocks.lanes >> self.folded
    }

    /// `u_0, u_2, e_0, e_1` of the level's first round.
    fn first_record(&mut self, state: &RoundState<F>) -> Result<[F; 4], WhirError> {
        let (blocks, msg_stride, wt_stride, lanes) =
            (&self.blocks, self.msg_stride, self.wt_stride, self.lanes());
        let half = lanes / 2;
        // One block reads no other block's rows.
        if blocks.count() > 1 {
            let len = blocks.count() * half;
            reuse(&mut self.edges, WhirPart::Overflow, len)?;
            self.edges.resize(len, F::zero());
            self.edges
                .par_chunks_mut(half)
                .enumerate()
                .for_each(|(block, edge)| {
                    let row = blocks.last_row(&state.message, block, msg_stride, lanes);
                    for (slot, v) in edge.iter_mut().zip(odd_lanes(row)) {
                        *slot = v;
                    }
                });
        }
        let edges = &self.edges;
        let sums = state
            .message
            .par_chunks(msg_stride)
            .zip(state.weight.par_chunks(wt_stride))
            .enumerate()
            .map(|(block, (message, weight))| {
                blocks.sums::<false>(message, weight, &mut [], block, lanes, edges)
            })
            .reduce(|| [ProductAccumulator::<F>::default(); 4], merge_sums::<F>);
        Ok(sums.map(Accumulator::reduce))
    }

    /// Folds the current round with `a, b` and, when another round follows,
    /// returns its `u_0, u_2, e_0, e_1`.
    pub(crate) fn bind_round(
        &mut self,
        state: &mut RoundState<F>,
        AffineResponse { a, b }: AffineResponse<F>,
    ) -> Result<Option<[F; 4]>, WhirError> {
        if self.folded == self.count {
            return Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: 1,
                actual: 0,
            });
        }
        let more = self.folded + 1 < self.count;
        let msg_stride = self.msg_stride;
        let wt_stride = self.wt_stride;
        let lanes = self.lanes();
        let half = lanes / 2;
        let count = self.blocks.count();
        let last = self
            .blocks
            .last_row(&state.message, count - 1, msg_stride, lanes);
        self.fold_overflow(last, [a, b])?;
        if more && count > 1 {
            let len = count * (half / 2);
            reuse(&mut self.next_edges, WhirPart::Overflow, len)?;
            self.next_edges.resize(len, F::zero());
            self.blocks.fold_last_rows(
                &state.message,
                msg_stride,
                lanes,
                [a, b],
                self.folded > 0,
                &mut self.next_edges,
            );
        }
        self.scale_challenges(b);
        let Self {
            blocks,
            scaled,
            edges,
            next_edges,
            first,
            ..
        } = self;
        let (blocks, scaled, edges, next_edges) = (&*blocks, &*scaled, &*edges, &*next_edges);
        let stored = self.folded > 0;
        let sums = state
            .message
            .par_chunks_mut(msg_stride)
            .zip(state.weight.par_chunks_mut(wt_stride))
            .zip(first[..count * half].par_chunks_mut(half))
            .enumerate()
            .map(|(block, ((message, weight), first))| {
                if stored {
                    blocks.fold_block_stored(message, weight, block, lanes, a, scaled);
                } else {
                    blocks.fold_block(message, weight, first, block, lanes, a, scaled, edges);
                }
                more.then(|| {
                    let (message, stored) = message.split_at_mut(blocks.block_rows * half);
                    blocks.sums::<true>(message, weight, stored, block, half, next_edges)
                })
            })
            .reduce(
                || more.then(|| [ProductAccumulator::<F>::default(); 4]),
                |a, b| a.zip(b).map(|(a, b)| merge_sums::<F>(a, b)),
            );
        self.folded += 1;
        std::mem::swap(&mut self.edges, &mut self.next_edges);
        Ok(sums.map(|sums| sums.map(Accumulator::reduce)))
    }

    pub(crate) fn finish(self, state: &mut RoundState<F>) -> (Vec<F>, Option<FoldBuffers<F>>) {
        let msg_stride = self.msg_stride;
        let wt_stride = self.wt_stride;
        let active = self.blocks.block_rows * self.lanes();
        let buffers = if let Some(buffers) = self.buffers.filter(|_| self.folded == self.count) {
            Some(state.gather_prefixes_strided(buffers, msg_stride, wt_stride, active))
        } else {
            state.compact_prefixes_strided(msg_stride, wt_stride, active);
            None
        };
        (self.overflow, buffers)
    }

    /// `scaled[z] = b·κ̄_z` for the round's `b`.
    fn scale_challenges(&mut self, b: F) {
        self.scaled.clear();
        self.scaled
            .extend(self.blocks.scales.iter().map(|&scale| b * scale));
    }

    /// `h' = (1+a)·h_e + a·h_o + b·(N(h_o) + κ̄_c·m_o[K−1]·[s = 0])`,
    /// with `N` untruncated: `X_{K+s} = Ŵ_c·X_s` for `s < K`, so `Y` acts on
    /// the overflow by the message rule, and `X_K` gains the term `N` drops.
    /// `last` is the message row `K − 1` before this round's fold.
    fn fold_overflow(&mut self, last: &[F], [a, b]: [F; 2]) -> Result<(), WhirError> {
        let lanes = last.len();
        let half = lanes / 2;
        let held = self.overflow.len() / lanes;
        reuse(&mut self.spare, WhirPart::Overflow, (held + 1) * half)?;
        let h = |s: usize| self.overflow[s * lanes..(s + 1) * lanes].as_chunks::<2>().0;
        let last = last.as_chunks::<2>().0;
        let projection = &self.blocks.projection;
        for s in 0..=held {
            let (scale, p, q) = match projection.gather(s) {
                None => (projection.carry(), last, None),
                Some(Gather {
                    scale,
                    previous,
                    partner,
                }) => (scale, h(previous), (partner < held).then(|| h(partner))),
            };
            let (bs, base) = (b * scale, (s < held).then(|| h(s)));
            for u in 0..half {
                let mut o = p[u][1];
                if let Some(q) = q {
                    o += q[u][1];
                }
                let mut next = bs * o;
                if let Some(base) = base {
                    let [e, o] = base[u];
                    next += e + a * (e + o);
                }
                self.spare.push(next);
            }
        }
        std::mem::swap(&mut self.overflow, &mut self.spare);
        Ok(())
    }
}

#[cfg(test)]
#[path = "affine_tests.rs"]
mod tests;
