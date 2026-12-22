use super::{CanonicalBytes, CommitPlan, Leaves, MerkleTree, QueryPlan, WhirError, WhirPart};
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
use crate::arch::PreparedFactor as ScaleFactor;
use crate::merkle::MerkleBuilder;
use crate::ntt::{Encoder, FUSED_LAYERS, STRIDED_TILE_BYTES};
use crate::parallel::UninitTreeBuf;
use crate::sample::basis;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::whir::code::DomainTable;
use binary_jolt_verifier::whir::error::{checked_product, try_vec};
use binary_jolt_verifier::whir::field::pack;
use binary_jolt_verifier::whir::merkle::{Digest, DigestLanes};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::whir::work;
use jolt_field::{Accumulator, One, WithAccumulator, Zero, F128};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::Arc;

type ProductAccumulator = <F128 as WithAccumulator>::Accumulator;

const TILE_BITS_MAX: usize = 3;
const FAST_LANES: usize = 32;

pub(super) enum DeferredBacking<'a> {
    Owned(Arc<[[u64; 4]]>),
    Borrowed(&'a [[u64; 4]]),
}

impl DeferredBacking<'_> {
    #[inline]
    fn as_slice(&self) -> &[[u64; 4]] {
        match self {
            Self::Owned(rows) => rows,
            Self::Borrowed(rows) => rows,
        }
    }
}

pub(super) struct DeferredRows<'a> {
    rows: DeferredBacking<'a>,
    commit: CommitPlan,
}

#[cfg(not(all(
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
)))]
#[derive(Clone, Copy)]
struct ScaleFactor(F128);

#[cfg(not(all(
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
)))]
impl ScaleFactor {
    #[inline(always)]
    fn new(v: F128) -> Self {
        Self(v)
    }
    #[inline(always)]
    fn mul_add_slice(self, out: &mut [F128], vals: &[F128]) {
        for (dst, &v) in out.iter_mut().zip(vals) {
            *dst += v * self.0;
        }
    }
}

#[inline]
fn add_scaled_slice(out: &mut [F128], vals: &[F128], scale: F128) {
    ScaleFactor::new(scale).mul_add_slice(out, vals);
}

#[inline]
fn contract_tile_fast32(block_slice: &[F128], low: &[F128], w_hi: F128, out: &mut [F128]) {
    let mut acc = [ProductAccumulator::default(); FAST_LANES];
    for (du, &w_lo) in low.iter().enumerate().skip(1) {
        let pos_slice = &block_slice[du * FAST_LANES..(du + 1) * FAST_LANES];
        for (a, &val) in acc.iter_mut().zip(pos_slice) {
            a.fmadd(val, w_lo);
        }
    }
    let mut reduced = [F128::zero(); FAST_LANES];
    for j in 0..FAST_LANES {
        reduced[j] = block_slice[j] + acc[j].reduce();
    }
    add_scaled_slice(out, &reduced, w_hi);
}

/// Builds layers `0..skip` (`2 * (1 << skip) - 2` digests) of one aligned
/// `2^skip`-leaf subtree from its `F128` leaf elements.
pub(super) fn build_pruned_group_digests(
    suite: HashSuite,
    group_values: &[F128],
    lanes: usize,
    skip: usize,
) -> Result<Vec<Digest>, WhirError> {
    let group_size = 1usize << skip;
    let total_nodes = 2 * group_size - 2;
    let mut buf = UninitTreeBuf::new(total_nodes)?;
    buf.fill_next(group_size, |_, out| {
        #[cfg(feature = "arch")]
        {
            crate::arch::hash_f128_leaves(suite, group_values, lanes, out)
        }
        #[cfg(not(feature = "arch"))]
        {
            MerkleTree::hash_canonical_window(suite, group_values, lanes, out)
        }
    })?;
    let mut start = 0usize;
    let mut width = group_size;
    for _ in 1..skip {
        let parents = width / 2;
        buf.fill_next(parents, |read, out| {
            MerkleBuilder::hash_parent_slice(suite, &read[start..start + width], out)
        })?;
        start += width;
        width = parents;
    }
    buf.into_vec()
}

impl<'a> DeferredRows<'a> {
    pub(super) fn new(rows: Arc<[[u64; 4]]>, commit: CommitPlan) -> Self {
        Self {
            rows: DeferredBacking::Owned(rows),
            commit,
        }
    }

    pub(super) fn borrowed(rows: &'a [[u64; 4]], commit: CommitPlan) -> Self {
        Self {
            rows: DeferredBacking::Borrowed(rows),
            commit,
        }
    }

    /// Evaluates queried leaves and assembles the full Merkle multiproof,
    /// handling both full (`skip_layers == 0`) and pruned (`skip_layers > 0`) trees.
    pub(super) fn leaves_and_digests(
        &self,
        plan: &QueryPlan,
        tree: &MerkleTree,
    ) -> Result<(Leaves, Vec<DigestLanes>), WhirError> {
        let skip = tree.skip_layers();
        if skip == 0 {
            let leaves = self.leaves(plan)?;
            let digests = plan.digests(tree)?;
            return Ok((leaves, digests));
        }
        let domain = self.commit.domain()?;
        let encoder = self.commit.encoder(&domain)?;
        let rows = self.rows.as_slice();
        encoder.check_packed_rows(rows)?;
        let lanes = encoder.lanes();
        let leaf_bytes = lanes * F128::NUM_BYTES;
        if plan.leaf_bytes() != leaf_bytes {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: leaf_bytes,
                actual: plan.leaf_bytes(),
            });
        }
        let leaf_words = leaf_bytes / 8;
        let positions: Vec<usize> = plan.positions().collect();
        let query_count = positions.len();
        let code_positions = encoder.code_positions();
        for &position in &positions {
            if position >= code_positions {
                return Err(WhirError::Shape {
                    part: WhirPart::Leaves,
                    expected: code_positions,
                    actual: position,
                });
            }
        }
        if query_count == 0 {
            let leaves = Leaves::new(Vec::new(), leaf_words).ok_or(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 8,
                actual: leaf_bytes,
            })?;
            return Ok((leaves, Vec::new()));
        }

        let c = encoder.message_log();
        if skip > c {
            return Err(WhirError::Shape {
                part: WhirPart::Levels,
                expected: skip,
                actual: c,
            });
        }
        let group_size = 1usize << skip;
        let mut groups: Vec<usize> = positions.iter().map(|&p| p >> skip).collect();
        groups.dedup();
        let group_count = groups.len();
        let total_groups = code_positions >> skip;
        let group_elems = group_size * lanes;
        let suite = self.commit.hash_suite();
        if group_count * 4 >= total_groups || group_count > 512 {
            let codeword = encoder.encode_rows(rows)?;
            #[cfg(feature = "test-utils")]
            let hash_work = work::capture();
            let group_digests: Vec<Vec<Digest>> = groups
                .par_iter()
                .map(|&group| {
                    #[cfg(feature = "test-utils")]
                    let _hash_work = hash_work.enter();
                    let start = group * group_elems;
                    build_pruned_group_digests(
                        suite,
                        &codeword[start..start + group_elems],
                        lanes,
                        skip,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let words = checked_product(WhirPart::Leaves, &[query_count, leaf_words])?;
            let mut leaves = try_vec(WhirPart::Leaves, words)?;
            for &pos in &positions {
                let start = pos * lanes;
                for &value in &codeword[start..start + lanes] {
                    let raw = value.to_raw();
                    leaves.push(raw as u64);
                    leaves.push((raw >> 64) as u64);
                }
            }
            let leaves = Leaves::new(leaves, leaf_words).ok_or(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 8,
                actual: leaf_bytes,
            })?;
            let digests = plan.digests_with_pruned(tree, &groups, &group_digests)?;
            return Ok((leaves, digests));
        }

        let mut group_totals = Self::group_totals(&encoder, &domain, rows, &groups, skip)?;
        let low_delta = domain.w_hat(0, 2);
        #[cfg(feature = "test-utils")]
        let hash_work = work::capture();
        let group_digests: Vec<Vec<Digest>> = group_totals
            .par_chunks_exact_mut(group_elems)
            .enumerate()
            .map(|(gi, group_buf)| {
                #[cfg(feature = "test-utils")]
                let _hash_work = hash_work.enter();
                let p_base = groups[gi] << skip;
                encoder.local_layers(group_buf, lanes, p_base, skip, low_delta);
                build_pruned_group_digests(suite, group_buf, lanes, skip)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let words = checked_product(WhirPart::Leaves, &[query_count, leaf_words])?;
        let mut leaves = try_vec(WhirPart::Leaves, words)?;
        let mut gi = 0usize;
        let local_mask_group = group_size - 1;
        for &pos in &positions {
            let group = pos >> skip;
            while groups[gi] < group {
                gi += 1;
            }
            let local = pos & local_mask_group;
            let start = gi * group_elems + local * lanes;
            for &value in &group_totals[start..start + lanes] {
                let raw = value.to_raw();
                leaves.push(raw as u64);
                leaves.push((raw >> 64) as u64);
            }
        }
        let leaves = Leaves::new(leaves, leaf_words).ok_or(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: 8,
            actual: leaf_bytes,
        })?;
        let digests = plan.digests_with_pruned(tree, &groups, &group_digests)?;
        Ok((leaves, digests))
    }

    fn group_totals(
        encoder: &Encoder<'_, F128>,
        domain: &DomainTable,
        rows: &[[u64; 4]],
        groups: &[usize],
        skip: usize,
    ) -> Result<Vec<F128>, WhirError> {
        let c = encoder.message_log();
        let d = encoder.code_log();
        let lanes = encoder.lanes();
        let group_count = groups.len();
        let group_elems = lanes << skip;
        // Reconstruct one window per group only if their combined size
        // is at most one full pass over the message.
        if let Some(repeated) = encoder
            .repeated_rows(rows)
            .filter(|r| r.layers >= skip && group_count <= 1 << (c - r.layers))
        {
            let mut totals = try_vec(WhirPart::Leaves, group_count * group_elems)?;
            totals.resize(group_count * group_elems, F128::zero());
            totals
                .par_chunks_exact_mut(group_elems)
                .zip(groups)
                .for_each_init(
                    || vec![F128::zero(); lanes << repeated.layers],
                    |buf, (out, &group)| {
                        let base = group << skip;
                        let pack_row = encoder.window_packer(&repeated, base);
                        for (pair, row) in buf.as_chunks_mut::<2>().0.iter_mut().zip(repeated.head)
                        {
                            *pair = pack_row(row);
                        }
                        // Only the branch containing this group is needed. Ŵ at the
                        // group base already includes the branch bit at each layer.
                        for layer in (skip..repeated.layers).rev() {
                            let half = lanes << layer;
                            let (left, right) = buf[..2 * half].split_at_mut(half);
                            add_scaled_slice(left, right, domain.w_hat(layer, base as u32));
                        }
                        out.copy_from_slice(&buf[..group_elems]);
                    },
                );
            return Ok(totals);
        }

        let num_cosets = 1usize << (d - c);
        let q_per_coset = group_count.div_ceil(num_cosets);
        let t = if q_per_coset <= 1 || c == skip {
            0
        } else {
            (q_per_coset.next_power_of_two().ilog2() as usize)
                .min(c - skip)
                .min(FUSED_LAYERS)
        };
        let s = c - t;
        let num_rows = 1usize << t;
        let rem_bits = s - skip;
        let mid_bits = (rem_bits / 2).min(8);
        let mid_len = 1usize << mid_bits;
        let top_len = 1usize << (rem_bits - mid_bits);
        let local_mask = (1usize << c) - 1;

        let mut group_mids: Vec<Vec<F128>> = Vec::with_capacity(group_count);
        let mut group_tops: Vec<Vec<F128>> = Vec::with_capacity(group_count);
        let mut coset_map: BTreeMap<usize, BTreeMap<usize, Vec<usize>>> = BTreeMap::new();
        let mut w_coords = [F128::zero(); 32];
        for (gi, &group) in groups.iter().enumerate() {
            let p_base = group << skip;
            for (i, slot) in w_coords.iter_mut().take(rem_bits).enumerate() {
                *slot = domain.w_hat(skip + i, p_base as u32);
            }
            group_mids.push(basis(&w_coords[..mid_bits], F128::one())?);
            group_tops.push(basis(&w_coords[mid_bits..rem_bits], F128::one())?);
            let coset = p_base >> c;
            let block = (p_base & local_mask) >> s;
            coset_map
                .entry(coset)
                .or_default()
                .entry(block)
                .or_default()
                .push(gi);
        }

        let active_cosets: Vec<_> = coset_map
            .into_iter()
            .map(|(coset, blocks)| {
                let twiddles = (t > 0).then(|| encoder.prepare_top_layers(s..c, coset << c));
                let blocks: Vec<(usize, Vec<usize>)> = blocks.into_iter().collect();
                let mask = blocks.iter().fold(0u64, |acc, &(b, _)| acc | (1u64 << b));
                (twiddles, mask, blocks)
            })
            .collect();

        // Budget for both coset tiles, leaving L2 space for the group accumulators.
        let tile_bytes = if cfg!(all(feature = "arch", target_arch = "x86_64")) {
            256 << 10
        } else {
            STRIDED_TILE_BYTES
        };
        let max_pos = (tile_bytes / 2 / (num_rows * lanes * size_of::<F128>())).max(1);
        let tile_bits = (max_pos.ilog2() as usize).min(skip);
        let tile_pos = 1usize << tile_bits;
        let sub_count = 1usize << (skip - tile_bits);
        let width = tile_pos * lanes;
        let tile_elems = num_rows * width;
        let out_elems = group_count * group_elems;
        let top_acc_elems = group_count * width;
        let multi_coset = active_cosets.len() > 1;
        let mid_factors: Vec<Vec<ScaleFactor>> = (0..mid_len)
            .map(|u_mid| {
                group_mids
                    .iter()
                    .map(|mids| ScaleFactor::new(mids[u_mid]))
                    .collect()
            })
            .collect();
        // Each task writes one tile per group. Reduce only matching tiles,
        // then restore group-major order for the bottom butterflies.
        let workers = rayon::current_num_threads();
        let grain = (sub_count * top_len / (4 * workers)).max(1);

        let process_task = |(src_tile, work_tile, top_acc, thread_out): &mut (
            Vec<F128>,
            Vec<F128>,
            Vec<F128>,
            Vec<F128>,
        ),
                            sub: usize,
                            u_top: usize| {
            let du_base = sub << tile_bits;
            for (u_mid, factors) in mid_factors.iter().enumerate() {
                let high_u = (u_top << mid_bits) | u_mid;
                let u_pos = (high_u << skip) + du_base;
                for r in 0..num_rows {
                    let start_elem = ((r << s) + u_pos) * lanes;
                    let dst = &mut src_tile[r * width..(r + 1) * width];
                    if lanes >= 2 {
                        let src_rows = &rows[start_elem / 2..start_elem / 2 + width / 2];
                        for (pair, row) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src_rows) {
                            pair[0] = pack(row[0], row[1]);
                            pair[1] = pack(row[2], row[3]);
                        }
                    } else {
                        for (i, slot) in dst.iter_mut().enumerate() {
                            *slot = Encoder::packed_symbol(rows, start_elem + i);
                        }
                    }
                }
                for (ci, (twiddles, mask, blocks)) in active_cosets.iter().enumerate() {
                    let buf: &mut [F128] = if ci + 1 < active_cosets.len() {
                        work_tile.copy_from_slice(src_tile);
                        work_tile
                    } else {
                        src_tile
                    };
                    if let Some(twiddles) = twiddles {
                        twiddles.apply_tile_masked(buf, num_rows, width, *mask);
                    }
                    for &(block_idx, ref gis) in blocks {
                        let block_slice = &buf[block_idx * width..(block_idx + 1) * width];
                        for &gi in gis {
                            let acc = &mut top_acc[gi * width..(gi + 1) * width];
                            if u_mid == 0 {
                                acc.copy_from_slice(block_slice);
                            } else {
                                factors[gi].mul_add_slice(acc, block_slice);
                            }
                        }
                    }
                }
            }
            for gi in 0..group_count {
                let dst_off = gi * width;
                let src = &top_acc[gi * width..(gi + 1) * width];
                ScaleFactor::new(group_tops[gi][u_top])
                    .mul_add_slice(&mut thread_out[dst_off..dst_off + width], src);
            }
        };

        let init_worker = || {
            (
                vec![F128::zero(); tile_elems],
                if multi_coset {
                    vec![F128::zero(); tile_elems]
                } else {
                    Vec::new()
                },
                vec![F128::zero(); top_acc_elems],
                vec![F128::zero(); top_acc_elems],
            )
        };

        let mut tiles: Vec<_> = (0..sub_count)
            .into_par_iter()
            .map(|sub| {
                (0..top_len)
                    .into_par_iter()
                    .with_min_len(grain)
                    .fold(init_worker, |mut state, u_top| {
                        process_task(&mut state, sub, u_top);
                        state
                    })
                    .map(|(_, _, _, out)| out)
                    .reduce(Vec::new, |mut lhs, rhs| {
                        if lhs.is_empty() {
                            return rhs;
                        }
                        for (a, b) in lhs.iter_mut().zip(rhs) {
                            *a += b;
                        }
                        lhs
                    })
            })
            .collect();
        Ok(if sub_count == 1 {
            tiles.swap_remove(0)
        } else {
            let mut totals = try_vec(WhirPart::Leaves, out_elems)?;
            for gi in 0..group_count {
                for tile in &tiles {
                    totals.extend_from_slice(&tile[gi * width..(gi + 1) * width]);
                }
            }
            totals
        })
    }

    /// Evaluates the queried level-0 leaves in a single streaming pass over
    /// `self.rows` without allocating a codeword buffer: applies the top `t`
    /// additive-NTT layers per tile and contracts the remaining `s = c - t`
    /// layers directly against each queried position's split basis tables.
    pub(super) fn leaves(&self, plan: &QueryPlan) -> Result<Leaves, WhirError> {
        let domain = self.commit.domain()?;
        let encoder = self.commit.encoder(&domain)?;
        let rows = self.rows.as_slice();
        encoder.check_packed_rows(rows)?;
        let lanes = encoder.lanes();
        let leaf_bytes = lanes * F128::NUM_BYTES;
        if plan.leaf_bytes() != leaf_bytes {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: leaf_bytes,
                actual: plan.leaf_bytes(),
            });
        }

        let leaf_words = leaf_bytes / 8;
        let positions: Vec<usize> = plan.positions().collect();
        let query_count = positions.len();
        let code_positions = encoder.code_positions();
        for &position in &positions {
            if position >= code_positions {
                return Err(WhirError::Shape {
                    part: WhirPart::Leaves,
                    expected: code_positions,
                    actual: position,
                });
            }
        }
        if query_count == 0 {
            return Leaves::new(Vec::new(), leaf_words).ok_or(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 8,
                actual: leaf_bytes,
            });
        }
        if query_count * 4 >= code_positions || query_count > 512 {
            let codeword = encoder.encode_rows(rows)?;
            let words = checked_product(WhirPart::Leaves, &[query_count, leaf_words])?;
            let mut leaves = try_vec(WhirPart::Leaves, words)?;
            for &pos in &positions {
                let start = pos * lanes;
                for &value in &codeword[start..start + lanes] {
                    let raw = value.to_raw();
                    leaves.push(raw as u64);
                    leaves.push((raw >> 64) as u64);
                }
            }
            return Leaves::new(leaves, leaf_words).ok_or(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 8,
                actual: leaf_bytes,
            });
        }

        let c = encoder.message_log();
        let d = encoder.code_log();
        let num_cosets = 1usize << (d - c);
        let q_per_coset = query_count.div_ceil(num_cosets);
        let t = if q_per_coset <= 1 || c == 0 {
            0
        } else {
            (q_per_coset.next_power_of_two().ilog2() as usize)
                .min(c)
                .min(FUSED_LAYERS)
        };
        let s = c - t;
        let num_rows = 1usize << t;
        let tile_bits = s.min(TILE_BITS_MAX);
        let tile_pos = 1usize << tile_bits;
        let rem_bits = s - tile_bits;
        let mid_bits = (rem_bits / 2).min(8);
        let mid_mask = (1usize << mid_bits) - 1;
        let high_len = 1usize << rem_bits;
        let local_mask = (1usize << c) - 1;

        let mut query_lows: Vec<Vec<F128>> = Vec::with_capacity(query_count);
        let mut query_mids: Vec<Vec<F128>> = Vec::with_capacity(query_count);
        let mut query_tops: Vec<Vec<F128>> = Vec::with_capacity(query_count);
        let mut coset_map: BTreeMap<usize, BTreeMap<usize, Vec<usize>>> = BTreeMap::new();
        let mut w_coords = [F128::zero(); 32];
        for (qi, &pos) in positions.iter().enumerate() {
            for (l, slot) in w_coords.iter_mut().take(s).enumerate() {
                *slot = domain.w_hat(l, pos as u32);
            }
            query_lows.push(basis(&w_coords[..tile_bits], F128::one())?);
            query_mids.push(basis(
                &w_coords[tile_bits..tile_bits + mid_bits],
                F128::one(),
            )?);
            query_tops.push(basis(&w_coords[tile_bits + mid_bits..s], F128::one())?);
            let coset = pos >> c;
            let block = (pos & local_mask) >> s;
            coset_map
                .entry(coset)
                .or_default()
                .entry(block)
                .or_default()
                .push(qi);
        }

        let active_cosets: Vec<_> = coset_map
            .into_iter()
            .map(|(coset, blocks)| {
                let twiddles = (t > 0).then(|| encoder.prepare_top_layers(s..c, coset << c));
                let blocks: Vec<(usize, Vec<usize>)> = blocks.into_iter().collect();
                let mask = blocks.iter().fold(0u64, |acc, &(b, _)| acc | (1u64 << b));
                (twiddles, mask, blocks)
            })
            .collect();

        let width = tile_pos * lanes;
        let tile_elems = num_rows * width;
        let out_elems = query_count * lanes;
        let multi_coset = active_cosets.len() > 1;

        let process_u_block = |(src_tile, work_tile, generic_acc, thread_out): &mut (
            Vec<F128>,
            Vec<F128>,
            Vec<ProductAccumulator>,
            Vec<F128>,
        ),
                               u_block: usize| {
            let u_pos = u_block << tile_bits;
            let u_mid = u_block & mid_mask;
            let u_top = u_block >> mid_bits;
            for r in 0..num_rows {
                let start_elem = ((r << s) + u_pos) * lanes;
                let dst = &mut src_tile[r * width..(r + 1) * width];
                if lanes >= 2 {
                    let src_rows = &rows[start_elem / 2..start_elem / 2 + width / 2];
                    for (pair, row) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src_rows) {
                        pair[0] = pack(row[0], row[1]);
                        pair[1] = pack(row[2], row[3]);
                    }
                } else {
                    for (i, slot) in dst.iter_mut().enumerate() {
                        *slot = Encoder::packed_symbol(rows, start_elem + i);
                    }
                }
            }
            for (ci, (twiddles, mask, blocks)) in active_cosets.iter().enumerate() {
                let buf: &mut [F128] = if ci + 1 < active_cosets.len() {
                    work_tile.copy_from_slice(src_tile);
                    work_tile
                } else {
                    src_tile
                };
                if let Some(twiddles) = twiddles {
                    twiddles.apply_tile_masked(buf, num_rows, width, *mask);
                }
                for &(block_idx, ref qis) in blocks {
                    let block_slice = &buf[block_idx * width..(block_idx + 1) * width];
                    for &qi in qis {
                        let w_hi = query_mids[qi][u_mid] * query_tops[qi][u_top];
                        let low = &query_lows[qi];
                        let out = &mut thread_out[qi * lanes..(qi + 1) * lanes];
                        if lanes == FAST_LANES {
                            contract_tile_fast32(block_slice, low, w_hi, out);
                        } else {
                            generic_acc.fill(ProductAccumulator::default());
                            for (du, &w_lo) in low.iter().enumerate().skip(1) {
                                let pos_slice = &block_slice[du * lanes..(du + 1) * lanes];
                                for (a, &val) in generic_acc.iter_mut().zip(pos_slice) {
                                    a.fmadd(val, w_lo);
                                }
                            }
                            for j in 0..lanes {
                                out[j] += (block_slice[j] + generic_acc[j].reduce()) * w_hi;
                            }
                        }
                    }
                }
            }
        };

        let init_worker = || {
            (
                vec![F128::zero(); tile_elems],
                if multi_coset {
                    vec![F128::zero(); tile_elems]
                } else {
                    Vec::new()
                },
                if lanes == FAST_LANES {
                    Vec::new()
                } else {
                    vec![ProductAccumulator::default(); lanes]
                },
                vec![F128::zero(); out_elems],
            )
        };

        let totals = if high_len > 1 && encoder.message_len() >= 4096 {
            (0..high_len)
                .into_par_iter()
                .fold(init_worker, |mut state, u_block| {
                    process_u_block(&mut state, u_block);
                    state
                })
                .map(|(_, _, _, out)| out)
                .reduce(
                    || vec![F128::zero(); out_elems],
                    |mut lhs, rhs| {
                        for (a, b) in lhs.iter_mut().zip(rhs) {
                            *a += b;
                        }
                        lhs
                    },
                )
        } else {
            let mut state = init_worker();
            for u_block in 0..high_len {
                process_u_block(&mut state, u_block);
            }
            state.3
        };

        let words = checked_product(WhirPart::Leaves, &[query_count, leaf_words])?;
        let mut leaves = try_vec(WhirPart::Leaves, words)?;
        for value in totals {
            let raw = value.to_raw();
            leaves.push(raw as u64);
            leaves.push((raw >> 64) as u64);
        }
        Leaves::new(leaves, leaf_words).ok_or(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: 8,
            actual: leaf_bytes,
        })
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "algebraic parity test")]
mod tests {
    use crate::backend::CommitPlan;
    use crate::commit::{commit_with_plan, commit_with_plan_deferred_skip};
    use crate::open::open_with_schedule;
    use crate::open::test_support::{on_threads, Claim, Recorded, RecordedExt, Words};
    use binary_jolt_verifier::commitment::BitsGeometry;
    use binary_jolt_verifier::hash_suite::HashSuite;
    use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
    use binary_jolt_verifier::whir::merkle::verify_multiproof;
    use binary_jolt_verifier::whir::params::{OracleContext, Schedule};
    use jolt_field::{CanonicalBytes, F128};
    use std::sync::Arc;

    // keep: (c) streaming deferred commit (full and pruned) + leaf opening matches eager commit bit-for-bit
    #[test]
    fn deferred_commit_and_streaming_leaves_match_eager_opening() {
        let mut rng = Words(0x9a21_44f0_7c3d_1185);
        for suite in [HashSuite::Sha3_256, HashSuite::Keccak256] {
            for log_rows in [11usize, 14] {
                let geometry = BitsGeometry { log_rows };
                let schedule = Schedule::new(geometry).unwrap();
                let plan = CommitPlan::new(geometry, OracleContext::Geometry(schedule.clone()))
                    .unwrap()
                    .with_hash_suite(suite);
                let rows = rng.rows(log_rows);
                let claim = Claim::new(&rows, rng.elements(log_rows), rng.elements(8));

                let mut t_eager = Recorded::new(b"deferred_parity");
                let (c_eager, s_eager) =
                    commit_with_plan(plan.clone(), &rows, &mut t_eager).unwrap();
                let symbols = s_eager.codeword.clone().unwrap();
                let p_eager =
                    open_with_schedule(schedule.clone(), s_eager, &claim.opening(), &mut t_eager)
                        .unwrap();

                for skip in 0..=6 {
                    for (threads, retain) in [(1usize, false), (4, false), (4, true)] {
                        on_threads(threads, || {
                            let mut t_def = Recorded::new(b"deferred_parity");
                            let (c_def, mut s_def) = commit_with_plan_deferred_skip(
                                plan.clone(),
                                &rows,
                                Some(skip),
                                &mut t_def,
                            )
                            .unwrap();
                            assert!(s_def.codeword.is_none());
                            if retain {
                                s_def.codeword = Some(symbols.clone());
                            }
                            let p_def = open_with_schedule(
                                schedule.clone(),
                                s_def,
                                &claim.opening(),
                                &mut t_def,
                            )
                            .unwrap();
                            assert_eq!(c_def, c_eager);
                            assert_eq!(p_def, p_eager);
                        });
                    }
                }
            }
        }
    }

    // keep: (c) windowed commitments and queried subtrees match a full encoding across a constant suffix
    #[test]
    fn repeated_suffix_matches_eager_tree_and_queries() {
        let mut rng = Words(0x1375_a38c_c427_8277);
        let geometry = BitsGeometry { log_rows: 16 };
        let plan = CommitPlan::with_schedule(geometry, Schedule::new(geometry).unwrap()).unwrap();
        let positions = [0, 31, 256, 511, 513, (1 << plan.code_log()) - 1];
        for prefix in [0, 37, 8192, 8193] {
            let mut rows = rng.rows(geometry.log_rows);
            Arc::make_mut(&mut rows)[prefix..].fill([11, 13, 17, 19]);
            let mut eager = Recorded::new(b"suffix");
            let mut streamed = Recorded::new(b"suffix");
            let (expected, full) = commit_with_plan(plan.clone(), &rows, &mut eager).unwrap();
            let (actual, pruned) =
                commit_with_plan_deferred_skip(plan.clone(), &rows, Some(4), &mut streamed)
                    .unwrap();
            assert_eq!(actual, expected);
            assert_eq!(
                pruned.multiproof(&positions, 0).unwrap(),
                full.multiproof(&positions, 0).unwrap()
            );
        }
    }

    // keep: (b) pruned MerkleTree::multiproof rejects without panicking and ProverState::multiproof matches eager tree for &[N - 1] and 1..N
    #[test]
    fn pruned_tree_multiproof_rejects_and_state_multiproof_matches_eager() {
        let mut rng = Words(0x51c3_8b02_d749_6e11);
        let log_rows = 11usize;
        let geometry = BitsGeometry { log_rows };
        let schedule = Schedule::new(geometry).unwrap();
        let rows = rng.rows(log_rows);
        for suite in [HashSuite::Sha3_256, HashSuite::Keccak256] {
            let plan = CommitPlan::new(geometry, OracleContext::Geometry(schedule.clone()))
                .unwrap()
                .with_hash_suite(suite);
            let n = 1usize << plan.code_log();
            let last_only = [n - 1];
            let all_but_zero: Vec<usize> = (1..n).collect();

            let mut t_eager = Recorded::new(b"pruned_multiproof");
            let (_, s_eager) = commit_with_plan(plan.clone(), &rows, &mut t_eager).unwrap();
            let root = *s_eager.tree().root();
            let eager_last_digests = s_eager.tree().multiproof(&last_only, 0).unwrap();
            let (eager_last_leaves, eager_last_state_digests) =
                s_eager.multiproof(&last_only, 0).unwrap();
            assert_eq!(eager_last_state_digests, eager_last_digests);
            let eager_rest_digests = s_eager.tree().multiproof(&all_but_zero, 0).unwrap();
            let (eager_rest_leaves, eager_rest_state_digests) =
                s_eager.multiproof(&all_but_zero, 0).unwrap();
            assert_eq!(eager_rest_state_digests, eager_rest_digests);

            for skip in 1..=6 {
                let mut t_pruned = Recorded::new(b"pruned_multiproof");
                let (_, s_pruned) =
                    commit_with_plan_deferred_skip(plan.clone(), &rows, Some(skip), &mut t_pruned)
                        .unwrap();
                assert_eq!(*s_pruned.tree().root(), root);

                for positions in [&last_only[..], &all_but_zero[..]] {
                    assert!(matches!(
                        s_pruned.tree().multiproof(positions, 0),
                        Err(WhirError::Shape {
                            part: WhirPart::Digests,
                            ..
                        })
                    ));
                }

                let depth = plan.code_log();
                let leaf_bytes = plan.lanes() * F128::NUM_BYTES;
                let (leaves_last, digests_last) = s_pruned.multiproof(&last_only, 0).unwrap();
                assert_eq!(leaves_last, eager_last_leaves);
                assert_eq!(digests_last, eager_last_digests);
                verify_multiproof(
                    suite,
                    &root,
                    depth,
                    leaf_bytes,
                    &last_only,
                    &leaves_last,
                    &digests_last,
                    0,
                )
                .unwrap();

                let (leaves_rest, digests_rest) = s_pruned.multiproof(&all_but_zero, 0).unwrap();
                assert_eq!(leaves_rest, eager_rest_leaves);
                assert_eq!(digests_rest, eager_rest_digests);
                verify_multiproof(
                    suite,
                    &root,
                    depth,
                    leaf_bytes,
                    &all_but_zero,
                    &leaves_rest,
                    &digests_rest,
                    0,
                )
                .unwrap();
            }
        }
    }
}
