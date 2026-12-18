// CREDIT: https://github.com/succinctlabs/flock (flock-core), MIT OR Apache-2.0.
// Modified from leanVM crates/fiat_shamir/src/merkle.rs at
// 48a904208d682848dac0e18ef8b01ebfc40df9ad.
// Notices: crates/binary-jolt-pcs/THIRD_PARTY_NOTICES.md.
//! Selected 256-bit digest authentication and canonical multiproofs
//! (`docs/book/src/02-commitment.md`, "The Merkle layer").
//! Hashing runs on the Keccak lane state; lanes are little-endian 64-bit words.

use super::{
    error::{try_vec, WhirError, WhirPart},
    join_schedule::JoinSchedule,
    params::{Level, Schedule},
};
use crate::hash_suite::HashSuite;
#[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
use crate::node_row_profile::{RowPhase, Span};
#[cfg(not(feature = "keccak-precompile"))]
use crate::sponge::{le_lane, permute, zero_state, RATE};
#[cfg(feature = "keccak-precompile")]
use crate::stages::link::keccak::hash;
use std::slice::ChunksExact;

/// The complete 256-bit selected digest output, in the hash's byte order.
pub type Digest = [u8; 32];
/// A digest as its four little-endian lanes.
pub type DigestLanes = [u64; 4];
const ZERO_DIGEST: DigestLanes = [0; 4];

const FINAL_PAD: u64 = 1 << 63;
/// The SHA3-256 domain pad byte, the `DOMAIN` of the SHA3 fast path.
pub const SHA3_DOMAIN: u8 = HashSuite::Sha3_256.domain_pad();
/// The Keccak-256 domain pad byte, the `DOMAIN` of the Keccak fast path.
pub const KECCAK_DOMAIN: u8 = HashSuite::Keccak256.domain_pad();

/// The suite whose pad byte is `DOMAIN`. Monomorphized callers fold it to a constant.
#[cfg(feature = "keccak-precompile")]
#[inline(always)]
const fn domain_suite<const DOMAIN: u8>() -> HashSuite {
    if DOMAIN == KECCAK_DOMAIN {
        HashSuite::Keccak256
    } else {
        HashSuite::Sha3_256
    }
}

/// The selected digest of a whole number of lanes.
#[cfg(not(feature = "keccak-precompile"))]
pub(crate) fn hash_lanes<const DOMAIN: u8>(lanes: &[u64]) -> DigestLanes {
    #[cfg(feature = "test-utils")]
    super::work::leaf(lanes.len() * 8);
    let mut state = zero_state();
    hash_aligned_words(&mut state, lanes, DOMAIN, |state, block| {
        for (lane, &word) in state.iter_mut().zip(block) {
            *lane ^= word;
        }
        #[cfg(feature = "test-utils")]
        super::work::permutations(1);
        permute(state);
    })
}

/// Borrows complete rate blocks and absorbs exactly one padded final block
/// with the domain pad byte `pad`. The caller supplies a zero state and the
/// backend's absorb-and-permute call.
#[inline]
#[expect(
    clippy::indexing_slicing,
    reason = "the remainder of a 17-word block has at most 16 words"
)]
pub(crate) fn hash_aligned_words(
    state: &mut [u64; 25],
    words: &[u64],
    pad: u8,
    mut absorb: impl FnMut(&mut [u64; 25], &[u64; 17]),
) -> DigestLanes {
    let (blocks, rest) = words.as_chunks::<17>();
    for block in blocks {
        absorb(state, block);
    }
    let mut tail = [std::hint::black_box(0); 17];
    // Whole lanes let the guest use aligned loads even for a short final block.
    for (dest, &word) in tail.iter_mut().zip(rest) {
        *dest = word;
    }
    tail[rest.len()] = u64::from(pad);
    tail[16] ^= FINAL_PAD;
    absorb(state, &tail);
    let [a, b, c, d, ..] = *state;
    [a, b, c, d]
}

/// The selected digest of the 64-byte concatenation of two digests: one permutation of a
/// state written once, with both pad bits and the zero lanes in place.
#[cfg(not(feature = "keccak-precompile"))]
#[inline(always)]
pub(crate) fn hash_node_lanes<const DOMAIN: u8>(
    left: &DigestLanes,
    right: &DigestLanes,
) -> DigestLanes {
    #[cfg(feature = "test-utils")]
    super::work::node();
    let [l0, l1, l2, l3] = *left;
    let [r0, r1, r2, r3] = *right;
    let z = std::hint::black_box(0);
    let pad = u64::from(DOMAIN);
    let mut state = [
        l0, l1, l2, l3, r0, r1, r2, r3, pad, z, z, z, z, z, z, z, FINAL_PAD, z, z, z, z, z, z, z, z,
    ];
    #[cfg(feature = "test-utils")]
    super::work::permutations(1);
    permute(&mut state);
    let [a, b, c, d, ..] = state;
    [a, b, c, d]
}

/// The selected digest of arbitrary bytes.
#[cfg(not(feature = "keccak-precompile"))]
fn hash_bytes<const DOMAIN: u8>(bytes: &[u8]) -> DigestLanes {
    #[cfg(feature = "test-utils")]
    super::work::leaf(bytes.len());
    let mut state = [0; 25];
    let (blocks, tail) = bytes.as_chunks::<{ 8 * RATE }>();
    for block in blocks {
        for (lane, word) in state.iter_mut().zip(block.as_chunks::<8>().0) {
            *lane ^= u64::from_le_bytes(*word);
        }
        #[cfg(feature = "test-utils")]
        super::work::permutations(1);
        permute(&mut state);
    }
    let (words, rest) = tail.as_chunks::<8>();
    for (lane, word) in state.iter_mut().zip(words) {
        *lane ^= u64::from_le_bytes(*word);
    }
    if let Some(lane) = state.get_mut(words.len()) {
        *lane ^= le_lane(rest) ^ (u64::from(DOMAIN) << (8 * rest.len()));
    }
    if let Some(lane) = state.get_mut(RATE - 1) {
        *lane ^= FINAL_PAD;
    }
    #[cfg(feature = "test-utils")]
    super::work::permutations(1);
    permute(&mut state);
    let [a, b, c, d, ..] = state;
    [a, b, c, d]
}

#[cfg(feature = "keccak-precompile")]
pub(crate) fn hash_lanes<const DOMAIN: u8>(lanes: &[u64]) -> DigestLanes {
    hash::hash_lanes(domain_suite::<DOMAIN>(), lanes)
}

#[cfg(feature = "keccak-precompile")]
#[inline(always)]
pub(crate) fn hash_node_lanes<const DOMAIN: u8>(
    left: &DigestLanes,
    right: &DigestLanes,
) -> DigestLanes {
    hash::hash_node(domain_suite::<DOMAIN>(), left, right)
}

#[cfg(feature = "keccak-precompile")]
fn hash_bytes<const DOMAIN: u8>(bytes: &[u8]) -> DigestLanes {
    hash::hash_bytes(domain_suite::<DOMAIN>(), bytes)
}

/// The lanes of a digest in hash byte order.
pub fn digest_lanes(digest: &Digest) -> DigestLanes {
    let (words, _) = digest.as_chunks::<8>();
    std::array::from_fn(|i| words.get(i).map_or(0, |word| u64::from_le_bytes(*word)))
}

fn digest_bytes(lanes: &DigestLanes) -> Digest {
    let mut digest = [0; 32];
    for (bytes, lane) in digest.as_chunks_mut::<8>().0.iter_mut().zip(lanes) {
        *bytes = lane.to_le_bytes();
    }
    digest
}

/// Hash the canonical leaf bytes under `suite`, with no prefix, key, or personalization.
pub fn hash_leaf(suite: HashSuite, bytes: &[u8]) -> Digest {
    match suite {
        HashSuite::Sha3_256 => hash_leaf_in::<SHA3_DOMAIN>(bytes),
        HashSuite::Keccak256 => hash_leaf_in::<KECCAK_DOMAIN>(bytes),
    }
}

/// Fails to compile unless `DOMAIN` is the pad byte of a [`HashSuite`].
macro_rules! check_domain {
    ($domain:ident) => {
        const {
            assert!(
                $domain == SHA3_DOMAIN || $domain == KECCAK_DOMAIN,
                "unsupported WHIR domain pad"
            )
        }
    };
}

/// [`hash_leaf`] for the suite whose pad byte is `DOMAIN`, for loops that
/// select the suite once. Any other `DOMAIN` fails to compile:
///
/// ```compile_fail
/// binary_jolt_verifier::whir::merkle::hash_leaf_in::<0x02>(&[]);
/// ```
#[inline]
pub fn hash_leaf_in<const DOMAIN: u8>(bytes: &[u8]) -> Digest {
    check_domain!(DOMAIN);
    digest_bytes(&hash_bytes::<DOMAIN>(bytes))
}

/// Hash the left digest followed by the right digest under `suite`, with no prefix.
pub fn hash_node(suite: HashSuite, left: &Digest, right: &Digest) -> Digest {
    match suite {
        HashSuite::Sha3_256 => hash_node_in::<SHA3_DOMAIN>(left, right),
        HashSuite::Keccak256 => hash_node_in::<KECCAK_DOMAIN>(left, right),
    }
}

/// [`hash_node`] for the suite whose pad byte is `DOMAIN`. Any other `DOMAIN`
/// fails to compile:
///
/// ```compile_fail
/// binary_jolt_verifier::whir::merkle::hash_node_in::<0x02>(&[0; 32], &[0; 32]);
/// ```
#[inline]
pub fn hash_node_in<const DOMAIN: u8>(left: &Digest, right: &Digest) -> Digest {
    check_domain!(DOMAIN);
    digest_bytes(&hash_node_lanes::<DOMAIN>(
        &digest_lanes(left),
        &digest_lanes(right),
    ))
}

/// Positions must be nonempty, sorted, distinct, and below `2^depth`.
fn check_positions(depth: usize, positions: &[usize], level: usize) -> Result<(), WhirError> {
    let width = u32::try_from(depth)
        .ok()
        .and_then(|shift| 1usize.checked_shl(shift))
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::Leaves,
        })?;
    if positions.is_empty()
        || positions.last().is_some_and(|&p| p >= width)
        || positions.windows(2).any(|pair| pair.first() >= pair.get(1))
    {
        return Err(WhirError::MerkleAuthentication { level });
    }
    Ok(())
}

/// Missing siblings as `(height above leaves, index within layer)`, in wire
/// order. Positions must be nonempty, sorted, distinct, and below `2^depth`.
/// The prover's multiproof order; [`verify_multiproof`] consumes digests in the same walk.
pub fn sibling_indices(
    depth: usize,
    positions: &[usize],
    level: usize,
) -> Result<Vec<(usize, usize)>, WhirError> {
    check_positions(depth, positions, level)?;
    let mut active = try_vec(WhirPart::Leaves, positions.len())?;
    active.extend_from_slice(positions);
    let bound = sibling_bound(depth, positions.len()).ok_or(WhirError::LengthOverflow {
        part: WhirPart::Digests,
    })?;
    let mut siblings = try_vec(WhirPart::Digests, bound)?;
    for height in 0..depth {
        let mut read = 0;
        let mut write = 0;
        while let Some(&p) = active.get(read) {
            if active.get(read + 1) == Some(&(p ^ 1)) {
                read += 2;
            } else {
                siblings.push((height, p ^ 1));
                read += 1;
            }
            if let Some(slot) = active.get_mut(write) {
                *slot = p >> 1;
            }
            write += 1;
        }
        active.truncate(write);
    }
    Ok(siblings)
}

/// Number of missing branches for ascending, distinct query positions.
/// Each successive leaf splits off at the highest differing bit. Below
/// that split it adds one path, and at the split it replaces one sibling.
pub fn sibling_count(depth: usize, positions: &[usize]) -> Option<usize> {
    let (&first, rest) = positions.split_first()?;
    let width = 1usize.checked_shl(u32::try_from(depth).ok()?)?;
    if *positions.last()? >= width {
        return None;
    }
    let mut previous = first;
    let mut count = depth;
    for &position in rest {
        if position <= previous {
            return None;
        }
        let height = (previous ^ position).bit_width() as usize;
        count = count.checked_add(height)?.checked_sub(2)?;
        previous = position;
    }
    Some(count)
}

/// Maximum sibling digests over sets of exactly `queries` distinct leaves.
pub fn sibling_bound(depth: usize, queries: usize) -> Option<usize> {
    if queries == 0 {
        return Some(0);
    }
    let ceil_log_q = (queries - 1).bit_width();
    let balanced_width = 1usize.checked_shl(ceil_log_q)?;
    queries
        .checked_mul(depth.checked_sub(ceil_log_q as usize)?)?
        .checked_add(balanced_width - queries)
}

/// One level's opened leaves: [`Leaves::len`] leaves of [`Leaves::width`] lanes
/// each, stored contiguously in leaf order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Leaves {
    lanes: Vec<u64>,
    width: usize,
    count: usize,
}

impl Leaves {
    /// `None` unless `width` is nonzero and divides the number of lanes.
    pub fn new(lanes: Vec<u64>, width: usize) -> Option<Self> {
        let count = lanes.len().checked_div(width)?;
        Self::with_count(lanes, width, count)
    }

    pub(super) fn with_count(lanes: Vec<u64>, width: usize, count: usize) -> Option<Self> {
        let _ = LeafView::new(&lanes, width, count)?;
        Some(Self {
            lanes,
            width,
            count,
        })
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Lanes per leaf.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Every lane, in leaf order.
    pub fn lanes(&self) -> &[u64] {
        &self.lanes
    }

    pub fn iter(&self) -> ChunksExact<'_, u64> {
        self.lanes.chunks_exact(self.width)
    }

    pub(super) fn view(&self) -> LeafView<'_> {
        LeafView {
            lanes: &self.lanes,
            width: self.width,
            count: self.count,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct LeafView<'a> {
    lanes: &'a [u64],
    pub(super) width: usize,
    pub(super) count: usize,
}

impl<'a> LeafView<'a> {
    pub(super) fn new(lanes: &'a [u64], width: usize, count: usize) -> Option<Self> {
        (width != 0 && width.checked_mul(count) == Some(lanes.len())).then_some(Self {
            lanes,
            width,
            count,
        })
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &'a [u64]> + use<'a> {
        let mut lanes = self.lanes;
        let width = self.width;
        std::iter::from_fn(move || {
            let (next, rest) = lanes.split_at_checked(width)?;
            lanes = rest;
            Some(next)
        })
    }
}

pub(super) type SiblingView<'a> = &'a [DigestLanes];

impl<'a> IntoIterator for &'a Leaves {
    type Item = &'a [u64];
    type IntoIter = ChunksExact<'a, u64>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Authenticate one leaf per sorted distinct position. Leaf widths are checked
/// first, then the leaf count and positions, then (after one walk that consumes
/// supplied siblings in [`sibling_indices`] order) the digest count and the root.
/// Opening every position (including a depth-zero tree) requires no sibling digest.
#[expect(
    clippy::too_many_arguments,
    reason = "the hash suite joins the tree shape, opened leaves and sibling digests"
)]
pub fn verify_multiproof(
    suite: HashSuite,
    root: &Digest,
    depth: usize,
    leaf_bytes: usize,
    positions: &[usize],
    leaves: &Leaves,
    digests: &[DigestLanes],
    level: usize,
) -> Result<(), WhirError> {
    MerkleScratch::default().verify_multiproof_view(
        suite,
        root,
        depth,
        leaf_bytes,
        positions,
        (leaves.view(), digests),
        level,
    )
}

/// Two Merkle frontiers reused by the openings of one verification.
#[derive(Default)]
pub struct MerkleScratch {
    frontier: Vec<(usize, DigestLanes)>,
    pub(super) hints: HintScratch,
}

#[derive(Default)]
pub(super) struct HintScratch {
    pub(super) leaves: Vec<u64>,
    pub(super) siblings: Vec<DigestLanes>,
}

impl MerkleScratch {
    pub(super) fn reserve_join<'a>(
        &mut self,
        trace: &'a Schedule,
        statics: &'a Schedule,
        schedule: &JoinSchedule,
    ) -> Result<[&'a Level; 2], WhirError> {
        fn split_entrance(
            schedule: &Schedule,
            count: usize,
        ) -> Result<(&Level, &[Level]), WhirError> {
            schedule
                .levels()
                .get(..count)
                .and_then(<[Level]>::split_last)
                .ok_or(WhirError::JoinFormatMismatch)
        }

        let (trace, trace_prefix) = split_entrance(trace, schedule.trace_count)?;
        let (statics, static_prefix) = split_entrance(statics, schedule.static_count)?;
        let levels = [trace, statics];
        let queries = levels
            .into_iter()
            .try_fold(0, |max: usize, level| {
                Some(max.max(level.query_capacity_with(Some(schedule.query_count))?))
            })
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Leaves,
            })?;
        self.reserve_for(
            trace_prefix
                .iter()
                .chain(static_prefix)
                .chain(schedule.tail.levels()),
            queries,
        )?;
        Ok(levels)
    }

    pub(super) fn reserve_for<'a>(
        &mut self,
        levels: impl IntoIterator<Item = &'a Level>,
        join_queries: usize,
    ) -> Result<(), WhirError> {
        let capacity = levels
            .into_iter()
            .try_fold(join_queries, |max, level| {
                Some(max.max(level.query_capacity()?))
            })
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Leaves,
            })?;
        self.reserve(capacity)
    }

    fn reserve(&mut self, queries: usize) -> Result<(), WhirError> {
        let len = queries.checked_mul(2).ok_or(WhirError::LengthOverflow {
            part: WhirPart::Leaves,
        })?;
        if len > self.frontier.len() {
            self.frontier
                .try_reserve_exact(len - self.frontier.len())
                .map_err(|_| WhirError::Allocation {
                    part: WhirPart::Leaves,
                })?;
            self.frontier.resize(len, (0, ZERO_DIGEST));
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Merkle geometry and its evidence"
    )]
    pub(super) fn verify_multiproof_view(
        &mut self,
        suite: HashSuite,
        root: &Digest,
        depth: usize,
        leaf_bytes: usize,
        positions: &[usize],
        hints: (LeafView<'_>, SiblingView<'_>),
        level: usize,
    ) -> Result<(), WhirError> {
        #[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
        let _phase = Span::enter(RowPhase::Merkle);
        match suite {
            HashSuite::Sha3_256 => verify_multiproof_in::<SHA3_DOMAIN>(
                self, root, depth, leaf_bytes, positions, hints, level,
            ),
            HashSuite::Keccak256 => verify_multiproof_in::<KECCAK_DOMAIN>(
                self, root, depth, leaf_bytes, positions, hints, level,
            ),
        }
    }
}

fn verify_multiproof_in<const DOMAIN: u8>(
    scratch: &mut MerkleScratch,
    root: &Digest,
    depth: usize,
    leaf_bytes: usize,
    positions: &[usize],
    (leaves, digests): (LeafView<'_>, SiblingView<'_>),
    level: usize,
) -> Result<(), WhirError> {
    let actual = leaves.width.saturating_mul(8);
    if leaves.count != 0 && actual != leaf_bytes {
        return Err(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: leaf_bytes,
            actual,
        });
    }
    if leaves.count != positions.len() {
        return Err(WhirError::CountMismatch {
            level,
            part: WhirPart::Leaves,
            expected: positions.len(),
            actual: leaves.count,
        });
    }
    check_positions(depth, positions, level)?;
    // Separate frontier slices let the digest precompile write parents directly.
    let capacity = positions.len();
    scratch.reserve(capacity)?;
    let frontier = scratch
        .frontier
        .get_mut(..2 * capacity)
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::Leaves,
        })?;
    let (mut known, mut parents) = frontier.split_at_mut(capacity);
    if leaves.width == 8 {
        for (((index, digest), &position), leaf) in
            known.iter_mut().zip(positions).zip(leaves.iter())
        {
            *index = position;
            #[cfg(feature = "keccak-precompile")]
            if let [left, right] = leaf.as_chunks::<4>().0 {
                hash::hash_leaf64_into(domain_suite::<DOMAIN>(), left, right, digest);
            } else {
                *digest = hash_lanes::<DOMAIN>(leaf);
            }
            #[cfg(not(feature = "keccak-precompile"))]
            {
                *digest = hash_lanes::<DOMAIN>(leaf);
            }
        }
    } else {
        for (((index, digest), &position), leaf) in
            known.iter_mut().zip(positions).zip(leaves.iter())
        {
            *index = position;
            *digest = hash_lanes::<DOMAIN>(leaf);
        }
    }
    let mut active = capacity;
    let mut supplied = digests.iter();
    let mut missing = 0;
    for _ in 0..depth {
        let mut write = 0;
        let mut current = known.get(..active).unwrap_or_default();
        for (parent_index, parent_digest) in &mut *parents {
            let Some(((index, digest), rest)) = current.split_first() else {
                break;
            };
            let index = *index;
            let sibling = match rest.split_first() {
                Some(((next, sibling), remaining)) if *next == index ^ 1 => {
                    current = remaining;
                    sibling
                }
                _ => {
                    current = rest;
                    supplied.next().unwrap_or_else(|| {
                        missing += 1;
                        &ZERO_DIGEST
                    })
                }
            };
            let (left, right) = if index & 1 == 0 {
                (digest, sibling)
            } else {
                (sibling, digest)
            };
            #[cfg(feature = "keccak-precompile")]
            hash::hash_node_into(domain_suite::<DOMAIN>(), left, right, parent_digest);
            #[cfg(not(feature = "keccak-precompile"))]
            {
                *parent_digest = hash_node_lanes::<DOMAIN>(left, right);
            }
            *parent_index = index >> 1;
            write += 1;
        }
        active = write;
        std::mem::swap(&mut known, &mut parents);
    }
    if missing != 0 || supplied.len() != 0 {
        return Err(WhirError::CountMismatch {
            level,
            part: WhirPart::Digests,
            expected: digests.len() - supplied.len() + missing,
            actual: digests.len(),
        });
    }
    if known.first() != Some(&(0, digest_lanes(root))) {
        return Err(WhirError::MerkleAuthentication { level });
    }
    Ok(())
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "fixed reference arrays and test assertions"
)]
mod tests;
