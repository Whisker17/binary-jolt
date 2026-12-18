// CREDIT: https://github.com/succinctlabs/flock (flock-core), MIT OR Apache-2.0.
// Modified from leanVM crates/pcs/src/merkle.rs and
// crates/fiat_shamir/src/merkle.rs at 48a904208d682848dac0e18ef8b01ebfc40df9ad.
// Notices: crates/binary-jolt-pcs/THIRD_PARTY_NOTICES.md.
//! Contiguous Merkle trees: leaf hashes first, then successive parent layers.

use crate::{
    parallel::{self, fill_stack_slice, SliceWriter, TreeSubtrees, UninitTreeBuf, MAX_SUBTREE_LOG},
    query::sibling_nodes,
};
use binary_jolt_verifier::hash_suite::HashSuite;
#[cfg(not(feature = "arch"))]
use binary_jolt_verifier::whir::merkle::{hash_leaf, hash_node};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::whir::work;
use binary_jolt_verifier::whir::{
    error::{checked_product, try_vec, WhirError, WhirPart},
    merkle::{digest_lanes, Digest, DigestLanes},
};
use jolt_field::CanonicalBytes;
use std::mem::MaybeUninit;

/// Retained by the commitment prover until its oracle's multiproof is written.
/// Full trees (`skip_layers == 0`) own `2 * num_leaves - 1` digests; pruned trees
/// omit the bottom `skip_layers` layers and retain `2 * (num_leaves >> skip_layers) - 1`.
#[derive(Debug)]
pub struct MerkleTree {
    nodes: Vec<Digest>,
    num_leaves: usize,
    skip_layers: usize,
}

/// Incremental uninitialized Merkle tree builder.
/// Allocates `2 * top_leaves - 1` `MaybeUninit<Digest>` slots without zero-fill
/// and only exposes a [`MerkleTree`] once every retained layer is written.
pub(crate) struct MerkleBuilder {
    nodes: UninitTreeBuf,
    full_leaves: usize,
    num_leaves: usize,
    skip_layers: usize,
    built_layer: usize,
}

pub(crate) const HASH_WINDOW_LOG: usize = 8;
const WINDOW: usize = 1 << HASH_WINDOW_LOG;

impl MerkleBuilder {
    pub(crate) fn new(num_leaves: usize) -> Result<Self, WhirError> {
        Self::new_pruned(num_leaves, 0)
    }

    pub(crate) fn new_pruned(full_leaves: usize, skip_layers: usize) -> Result<Self, WhirError> {
        let _ = MerkleTree::node_count(full_leaves)?;
        if skip_layers > full_leaves.trailing_zeros() as usize {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: full_leaves.trailing_zeros() as usize,
                actual: skip_layers,
            });
        }
        let num_leaves = full_leaves >> skip_layers;
        let len = MerkleTree::node_count(num_leaves)?;
        Ok(Self {
            nodes: UninitTreeBuf::new(len)?,
            full_leaves,
            num_leaves,
            skip_layers,
            built_layer: 0,
        })
    }

    pub(crate) fn skip_layers(&self) -> usize {
        self.skip_layers
    }

    /// Hashes one NTT tile into stack buffers, folding
    /// `skip_layers` bottom Merkle layers in L1 cache before writing `out`.
    pub(crate) fn fold_pruned_leaves(
        suite: HashSuite,
        skip_layers: usize,
        out: &mut SliceWriter<'_, Digest>,
        fill_leaves: impl FnOnce(&mut SliceWriter<'_, Digest>) -> Result<(), WhirError>,
    ) -> Result<(), WhirError> {
        if skip_layers == 0 {
            return fill_leaves(out);
        }
        let full_leaves = out
            .len()
            .checked_shl(skip_layers as u32)
            .unwrap_or(usize::MAX);
        if skip_layers > 6 || full_leaves > WINDOW {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: WINDOW,
                actual: full_leaves,
            });
        }
        macro_rules! step {
            ($prev:ident, $next:ident, $cap:expr, $target:expr) => {
                if skip_layers == $target {
                    return Self::hash_parent_slice(suite, $prev, out);
                }
                let mut buf = [MaybeUninit::<Digest>::uninit(); $cap];
                let $next =
                    fill_stack_slice(&mut buf, full_leaves >> $target, WhirPart::Digests, |w| {
                        Self::hash_parent_slice(suite, $prev, w)
                    })?;
            };
        }
        let mut b0 = [MaybeUninit::<Digest>::uninit(); WINDOW];
        let l0 = fill_stack_slice(&mut b0, full_leaves, WhirPart::Digests, fill_leaves)?;
        step!(l0, l1, WINDOW >> 1, 1);
        step!(l1, l2, WINDOW >> 2, 2);
        step!(l2, l3, WINDOW >> 3, 3);
        step!(l3, l4, WINDOW >> 4, 4);
        step!(l4, l5, WINDOW >> 5, 5);
        Self::hash_parent_slice(suite, l5, out)
    }

    pub(crate) fn fill_leaves<R>(
        &mut self,
        f: impl FnOnce(&mut SliceWriter<'_, Digest>) -> Result<R, WhirError>,
    ) -> Result<R, WhirError> {
        self.nodes.fill_next(self.num_leaves, |_, out| f(out))
    }

    pub(crate) fn fill_subtrees<R>(
        &mut self,
        subtree_log: usize,
        f: impl FnOnce(&mut TreeSubtrees<'_>) -> Result<R, WhirError>,
    ) -> Result<R, WhirError> {
        let mut subtrees = self.nodes.begin_subtrees(self.num_leaves, subtree_log)?;
        let result = f(&mut subtrees)?;
        subtrees.finish()?;
        self.built_layer = subtree_log;
        Ok(result)
    }

    pub(crate) fn hash_parent_slice(
        suite: HashSuite,
        layer: &[Digest],
        out: &mut SliceWriter<'_, Digest>,
    ) -> Result<(), WhirError> {
        #[cfg(feature = "arch")]
        {
            crate::arch::hash_pairs(suite, layer, out)
        }
        #[cfg(not(feature = "arch"))]
        {
            out.write_all_with(|i| hash_node(suite, &layer[2 * i], &layer[2 * i + 1]));
            Ok(())
        }
    }

    pub(crate) fn finish(mut self, suite: HashSuite) -> Result<MerkleTree, WhirError> {
        #[cfg(feature = "test-utils")]
        let work_capture = work::capture();
        let mut start = if self.built_layer == 0 {
            0
        } else {
            2 * self.num_leaves - (self.num_leaves >> (self.built_layer - 1))
        };
        let mut width = self.num_leaves >> self.built_layer;
        while width > 1 {
            let parents = width / 2;
            self.nodes.fill_next(parents, |read, out| {
                let layer = &read[start..start + width];
                #[cfg(feature = "arch")]
                if rayon::current_num_threads() > 1 && parents >= 2048 {
                    let grain = if cfg!(all(
                        target_arch = "aarch64",
                        target_feature = "sha3",
                        target_endian = "little"
                    )) {
                        128
                    } else if parallel::enabled(parents) {
                        1024
                    } else {
                        256
                    };
                    out.par_chunks(grain, |group, outputs| {
                        #[cfg(feature = "test-utils")]
                        let _work_guard = work_capture.enter();
                        let first = group * 2 * grain;
                        crate::arch::hash_pairs(
                            suite,
                            &layer[first..first + outputs.len() * 2],
                            outputs,
                        )
                    })
                } else {
                    crate::arch::hash_pairs(suite, layer, out)
                }
                #[cfg(not(feature = "arch"))]
                if parallel::enabled(parents) {
                    out.par_write_all(|i| {
                        #[cfg(feature = "test-utils")]
                        let _work_guard = work_capture.enter();
                        hash_node(suite, &layer[2 * i], &layer[2 * i + 1])
                    })
                } else {
                    out.write_all_with(|i| {
                        #[cfg(feature = "test-utils")]
                        let _work_guard = work_capture.enter();
                        hash_node(suite, &layer[2 * i], &layer[2 * i + 1])
                    });
                    Ok(())
                }
            })?;
            start += width;
            width = parents;
        }
        Ok(MerkleTree {
            nodes: self.nodes.into_vec()?,
            num_leaves: self.full_leaves,
            skip_layers: self.skip_layers,
        })
    }
}

impl MerkleTree {
    /// Hashes a position-major typed codeword with canonical serialization
    /// bounded to one batch per worker. Leaves are at most 512 bytes.
    pub fn build_canonical<F: CanonicalBytes + Sync>(
        suite: HashSuite,
        data: &[F],
        entries_per_leaf: usize,
    ) -> Result<Self, WhirError> {
        let leaf_bytes = checked_product(WhirPart::Leaves, &[entries_per_leaf, F::NUM_BYTES])?;
        if leaf_bytes == 0 || leaf_bytes > 512 {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 512,
                actual: leaf_bytes,
            });
        }
        if !data.len().is_multiple_of(entries_per_leaf) {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: entries_per_leaf,
                actual: data.len(),
            });
        }
        let num_leaves = data.len() / entries_per_leaf;
        let mut builder = MerkleBuilder::new(num_leaves)?;
        #[cfg(feature = "test-utils")]
        let work_capture = work::capture();
        let fill = |first_leaf: usize, outputs: &mut SliceWriter<'_, Digest>| {
            #[cfg(feature = "test-utils")]
            let _work_guard = work_capture.enter();
            let first = first_leaf * entries_per_leaf;
            Self::hash_canonical_window(
                suite,
                &data[first..first + outputs.len() * entries_per_leaf],
                entries_per_leaf,
                outputs,
            )
        };
        if parallel::enabled(num_leaves) {
            let subtree_log = (num_leaves.trailing_zeros() as usize)
                .min(MAX_SUBTREE_LOG)
                .min(if num_leaves / 4096 >= 4 * rayon::current_num_threads() {
                    12
                } else {
                    10
                });
            let group = 1usize << subtree_log;
            let count = num_leaves >> subtree_log;
            builder.fill_subtrees(subtree_log, |subtrees| {
                subtrees.fill_next_par_with_init(
                    count,
                    || (),
                    |(), group_index, outputs| fill(group_index * group, outputs),
                    |layer, out| {
                        #[cfg(feature = "test-utils")]
                        let _work_guard = work_capture.enter();
                        MerkleBuilder::hash_parent_slice(suite, layer, out)
                    },
                )
            })?;
        } else {
            builder.fill_leaves(|leaves| fill(0, leaves))?;
        }
        builder.finish(suite)
    }

    pub(crate) fn hash_canonical_window<F: CanonicalBytes>(
        suite: HashSuite,
        data: &[F],
        entries_per_leaf: usize,
        outputs: &mut SliceWriter<'_, Digest>,
    ) -> Result<(), WhirError> {
        let leaf_bytes = checked_product(WhirPart::Leaves, &[entries_per_leaf, F::NUM_BYTES])?;
        let bytes_len = checked_product(WhirPart::Leaves, &[outputs.len().min(16), leaf_bytes])?;
        let mut bytes = try_vec(WhirPart::Leaves, bytes_len)?;
        bytes.resize(bytes_len, 0);
        Self::hash_canonical_into(suite, data, entries_per_leaf, outputs, &mut bytes)
    }

    pub(crate) fn hash_canonical_into<F: CanonicalBytes>(
        suite: HashSuite,
        data: &[F],
        entries_per_leaf: usize,
        outputs: &mut SliceWriter<'_, Digest>,
        bytes: &mut [u8],
    ) -> Result<(), WhirError> {
        let leaf_bytes = checked_product(WhirPart::Leaves, &[entries_per_leaf, F::NUM_BYTES])?;
        outputs.chunks(16, |batch, outputs| {
            let used = outputs.len() * leaf_bytes;
            let bytes = &mut bytes[..used];
            let first = batch * 16 * entries_per_leaf;
            let values = &data[first..first + outputs.len() * entries_per_leaf];
            for (value, encoding) in values.iter().zip(bytes.chunks_exact_mut(F::NUM_BYTES)) {
                value.to_bytes_le(encoding);
            }
            #[cfg(feature = "arch")]
            {
                crate::arch::hash_many(suite, bytes, leaf_bytes, outputs)
            }
            #[cfg(not(feature = "arch"))]
            {
                outputs.write_all_with(|i| {
                    hash_leaf(suite, &bytes[i * leaf_bytes..(i + 1) * leaf_bytes])
                });
                Ok(())
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn leaves(&self) -> &[Digest] {
        &self.nodes[..self.num_leaves]
    }

    /// Build from equal-width canonical byte leaves. The input must contain a
    /// positive power of two leaves of nonzero width, including 512 and 384.
    pub fn build(suite: HashSuite, data: &[u8], leaf_bytes: usize) -> Result<Self, WhirError> {
        if leaf_bytes == 0 || !data.len().is_multiple_of(leaf_bytes) {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: leaf_bytes.max(1),
                actual: data.len(),
            });
        }
        #[cfg(feature = "arch")]
        {
            let num_leaves = data.len() / leaf_bytes;
            let mut builder = MerkleBuilder::new(num_leaves)?;
            #[cfg(feature = "test-utils")]
            let work_capture = work::capture();
            if parallel::enabled(num_leaves) {
                let subtree_log = (num_leaves.trailing_zeros() as usize).min(10);
                let group = 1usize << subtree_log;
                let count = num_leaves >> subtree_log;
                builder.fill_subtrees(subtree_log, |subtrees| {
                    subtrees.fill_next_par_with_init(
                        count,
                        || (),
                        |(), group_index, outputs| {
                            #[cfg(feature = "test-utils")]
                            let _work_guard = work_capture.enter();
                            let start = group_index * group * leaf_bytes;
                            let input = &data[start..start + outputs.len() * leaf_bytes];
                            crate::arch::hash_many(suite, input, leaf_bytes, outputs)
                        },
                        |layer, out| {
                            #[cfg(feature = "test-utils")]
                            let _work_guard = work_capture.enter();
                            MerkleBuilder::hash_parent_slice(suite, layer, out)
                        },
                    )
                })?;
            } else {
                builder.fill_leaves(|leaves| {
                    leaves.par_chunks(1024, |group, outputs| {
                        #[cfg(feature = "test-utils")]
                        let _work_guard = work_capture.enter();
                        let start = group * 1024 * leaf_bytes;
                        let input = &data[start..start + outputs.len() * leaf_bytes];
                        crate::arch::hash_many(suite, input, leaf_bytes, outputs)
                    })
                })?;
            }
            builder.finish(suite)
        }
        #[cfg(not(feature = "arch"))]
        Self::from_leaves(suite, data.len() / leaf_bytes, |index| {
            hash_leaf(suite, &data[index * leaf_bytes..(index + 1) * leaf_bytes])
        })
    }

    /// Build from a leaf hasher, called once per index in parallel. The caller
    /// can serialize field words little-endian on its stack without allocating
    /// another codeword. `num_leaves` must be a positive power of two. Parents
    /// hash under `suite`.
    pub fn from_leaves(
        suite: HashSuite,
        num_leaves: usize,
        leaf: impl Fn(usize) -> Digest + Sync,
    ) -> Result<Self, WhirError> {
        let mut builder = MerkleBuilder::new(num_leaves)?;
        #[cfg(feature = "test-utils")]
        let work_capture = work::capture();
        builder.fill_leaves(|leaves| {
            leaves.par_write_all(|index| {
                #[cfg(feature = "test-utils")]
                let _work_guard = work_capture.enter();
                leaf(index)
            })
        })?;
        builder.finish(suite)
    }

    /// The `2 * num_leaves - 1` digests of a tree over a positive
    /// power-of-two leaf count.
    pub(crate) fn node_count(num_leaves: usize) -> Result<usize, WhirError> {
        if !num_leaves.is_power_of_two() {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 1,
                actual: num_leaves,
            });
        }
        Ok(checked_product(WhirPart::Digests, &[num_leaves, 2])? - 1)
    }

    /// Checked reconstruction from a backend's retained digests, leaf layer
    /// first and root last. Lengths are checked; digests are not rehashed.
    pub(crate) fn from_nodes(nodes: Vec<Digest>, num_leaves: usize) -> Result<Self, WhirError> {
        let len = Self::node_count(num_leaves)?;
        if nodes.len() != len {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: len,
                actual: nodes.len(),
            });
        }
        Ok(Self {
            nodes,
            num_leaves,
            skip_layers: 0,
        })
    }

    pub(crate) fn into_nodes(self) -> Vec<Digest> {
        self.nodes
    }

    pub(crate) fn skip_layers(&self) -> usize {
        self.skip_layers
    }

    pub(crate) fn num_leaves(&self) -> usize {
        self.num_leaves
    }

    pub(crate) fn skipped_node_offset(&self) -> usize {
        2 * (self.num_leaves - (self.num_leaves >> self.skip_layers))
    }

    #[cfg(test)]
    pub(crate) fn empty(num_leaves: usize) -> Result<Self, WhirError> {
        let len = Self::node_count(num_leaves)?;
        let mut nodes = try_vec(WhirPart::Digests, len)?;
        nodes.resize(len, [0; 32]);
        Ok(Self {
            nodes,
            num_leaves,
            skip_layers: 0,
        })
    }

    /// The root authenticates the exact byte leaves supplied to the builder.
    pub fn root(&self) -> &Digest {
        &self.nodes[self.nodes.len() - 1]
    }

    pub(crate) fn stored_nodes(&self) -> &[Digest] {
        &self.nodes
    }

    /// Stored digests, bottom retained layer first and the root last.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn nodes(&self) -> &[Digest] {
        &self.nodes
    }

    /// Extract only sibling digests from a complete (unpruned) tree; callers
    /// retain the leaves from the oracle. Positions are nonempty, sorted,
    /// distinct and in range, and returned digests follow bottom-up wire order.
    pub fn multiproof(
        &self,
        positions: &[usize],
        level: usize,
    ) -> Result<Vec<DigestLanes>, WhirError> {
        if self.skip_layers != 0 {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: Self::node_count(self.num_leaves)?,
                actual: self.nodes.len(),
            });
        }
        let siblings = sibling_nodes(self.num_leaves, positions, level)?;
        let mut digests = try_vec(WhirPart::Digests, siblings.len())?;
        digests.extend(siblings.map(|node| digest_lanes(&self.nodes[node])));
        Ok(digests)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests assert valid trees and proofs")]
mod tests {
    use super::{MerkleBuilder, MerkleTree};
    use crate::ntt::Encoder;
    use crate::open::test_support::{on_threads, packed_rows};
    use crate::parallel::UninitTreeBuf;
    use binary_jolt_verifier::hash_suite::HashSuite;
    use binary_jolt_verifier::whir::{
        code::{encode_by_definition, DomainTable},
        error::{WhirError, WhirPart},
        merkle::{digest_lanes, sibling_indices, verify_multiproof, Digest, Leaves},
    };
    use jolt_field::{CanonicalBytes, Zero, F128, F64};
    use std::collections::BTreeSet;

    fn lanes(bytes: &[u8]) -> Vec<u64> {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u64::from_le_bytes(*word))
            .collect()
    }

    fn definition_tree(suite: HashSuite, leaves: &[Vec<u8>]) -> Vec<Vec<Digest>> {
        let mut layers = vec![leaves
            .iter()
            .map(|l| suite.digest(l))
            .collect::<Vec<Digest>>()];
        while layers.last().unwrap().len() > 1 {
            let parents = layers
                .last()
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| suite.digest(&[pair[0], pair[1]].concat()))
                .collect();
            layers.push(parents);
        }
        layers
    }

    /// The definition tree whose leaves are `entries` consecutive values.
    fn codeword_tree<F: CanonicalBytes>(
        suite: HashSuite,
        values: &[F],
        entries: usize,
    ) -> Vec<Vec<Digest>> {
        let leaves: Vec<Vec<u8>> = values
            .chunks_exact(entries)
            .map(|leaf| {
                leaf.iter()
                    .flat_map(CanonicalBytes::to_bytes_le_vec)
                    .collect()
            })
            .collect();
        definition_tree(suite, &leaves)
    }

    fn canonical_root<F: CanonicalBytes + Sync>(suite: HashSuite, values: &[F], entries: usize) {
        let definition = codeword_tree(suite, values, entries);
        assert_eq!(
            MerkleTree::build_canonical(suite, values, entries)
                .unwrap()
                .root(),
            &definition.last().unwrap()[0]
        );
    }

    // keep: (c) encoded windows against independent leaf and node hashes
    #[test]
    fn encoded_windows_match_independent_leaf_and_tree_hashes() {
        for threads in [1, 12] {
            on_threads(threads, || {
                for (suite, (c, d, lanes)) in HashSuite::ALL.into_iter().flat_map(|suite| {
                    [
                        (0, 3, 2),
                        (2, 8, 16),
                        (7, 8, 16),
                        (10, 14, 16),
                        (14, 15, 16),
                    ]
                    .map(|shape| (suite, shape))
                }) {
                    let table = DomainTable::new(c, d).unwrap();
                    let encoder = Encoder::new(&table, c, d, lanes)
                        .unwrap()
                        .with_hash_suite(suite);
                    let message: Vec<_> = (0..(1 << c) * lanes)
                        .map(|i| F128::from_raw((i * 31 + 7) as u128))
                        .collect();
                    let mut builder = MerkleBuilder::new(1 << d).unwrap();
                    let values = builder
                        .fill_leaves(|leaves| {
                            encoder.encode_extension_with_leaves(&message, leaves)
                        })
                        .unwrap();
                    if c == 7 {
                        assert_eq!(values, encode_by_definition(&message, c, d, lanes).unwrap());
                    }
                    check_encoded_tree(suite, &values, lanes, builder);
                    let rows: Vec<_> = (0..(1 << c) * lanes / 2)
                        .map(|i| std::array::from_fn(|j| (i * 17 + j + 3) as u64))
                        .collect();
                    let mut builder = MerkleBuilder::new(1 << d).unwrap();
                    let words = builder
                        .fill_leaves(|leaves| encoder.encode_rows_with_leaves(&rows, leaves))
                        .unwrap();
                    if c == 7 {
                        let message = packed_rows(&rows);
                        let expected = encode_by_definition(&message, c, d, lanes).unwrap();
                        assert_eq!(words, expected);
                    }
                    check_encoded_tree(suite, &words, lanes, builder);
                }
                let table = DomainTable::new(0, 3).unwrap();
                let mut empty = UninitTreeBuf::new(0).unwrap();
                assert!(matches!(
                    empty.fill_next(0, |_, leaves| {
                        Encoder::new(&table, 0, 3, 1)
                            .unwrap()
                            .encode_extension_with_leaves(&[F128::zero()], leaves)
                    }),
                    Err(WhirError::Shape {
                        part: WhirPart::Digests,
                        expected: 8,
                        actual: 0,
                    })
                ));
            });
        }
    }

    fn check_encoded_tree<F: CanonicalBytes>(
        suite: HashSuite,
        values: &[F],
        entries: usize,
        builder: MerkleBuilder,
    ) {
        let definition = codeword_tree(suite, values, entries);
        let tree = builder.finish(suite).unwrap();
        assert_eq!(tree.leaves(), definition[0]);
        assert_eq!(tree.root(), &definition.last().unwrap()[0]);
    }

    // keep: (c) typed codeword commitments against independent hashing
    #[test]
    fn canonical_typed_codewords_match_independent_hash_definition() {
        for (suite, leaves) in HashSuite::ALL
            .into_iter()
            .flat_map(|suite| [1, 2, 8, 1024, 2048].map(|leaves| (suite, leaves)))
        {
            for width in [1, 2, 64] {
                let values: Vec<_> = (0..leaves * width)
                    .map(|i| F64::from_raw(i as u64 * 0x19a7))
                    .collect();
                canonical_root(suite, &values, width);
            }
            for width in [1, 8, 16] {
                let values: Vec<_> = (0..leaves * width)
                    .map(|i| F128::from_raw(i as u128 * 0x19a7))
                    .collect();
                canonical_root(suite, &values, width);
            }
        }
    }

    // keep: (c) reused group serialization against independent hashing
    #[test]
    fn grouped_serialization_reuse_matches_independent_hash_definition() {
        let values: Vec<_> = (0..32768 * 16)
            .map(|i| F128::from_raw(i as u128 * 0x19a7))
            .collect();
        for threads in [1, 2] {
            on_threads(threads, || canonical_root(HashSuite::Sha3_256, &values, 16));
        }
    }

    // keep: (e) canonical codeword commitment rejects malformed buffers
    #[test]
    fn canonical_typed_codeword_shapes_fail_before_hashing() {
        for (words, width, expected, actual) in [
            (1, 0, 512, 0),
            (65, 65, 512, 520),
            (3, 2, 2, 3),
            (0, 1, 1, 0),
            (3, 1, 1, 3),
        ] {
            let values = vec![F64::from_raw(1); words];
            assert!(
                matches!(MerkleTree::build_canonical(HashSuite::Sha3_256, &values, width), Err(WhirError::Shape { part: WhirPart::Leaves, expected: e, actual: a }) if e == expected && a == actual)
            );
        }
    }

    // keep: (c) Merkle roots against the direct tree definition
    #[test]
    fn roots_match_definition_all_depths_and_leaf_widths() {
        for threads in [1, 12] {
            on_threads(threads, || {
                for (suite, depth) in HashSuite::ALL
                    .into_iter()
                    .flat_map(|suite| (0..=12).map(move |depth| (suite, depth)))
                {
                    for width in [16, 64, 192, 384, 512] {
                        let leaves: Vec<Vec<u8>> = (0..1usize << depth)
                            .map(|p| {
                                (0..width)
                                    .map(|i| (p * 37 + i * 131 + (p >> 8)) as u8)
                                    .collect()
                            })
                            .collect();
                        let expected = definition_tree(suite, &leaves);
                        let tree = MerkleTree::build(suite, &leaves.concat(), width).unwrap();
                        assert_eq!(tree.root(), &expected.last().unwrap()[0]);
                        assert_eq!(tree.nodes, expected.concat());
                    }
                }
            });
        }
        let leaves = [b"a".to_vec(), b"b".to_vec(), b"c".to_vec(), b"d".to_vec()];
        for suite in HashSuite::ALL {
            let h = |data: &[u8]| -> Digest { suite.digest(data) };
            let left = h(&[h(b"a"), h(b"b")].concat());
            let right = h(&[h(b"c"), h(b"d")].concat());
            assert_eq!(
                MerkleTree::build(suite, &leaves.concat(), 1)
                    .unwrap()
                    .root(),
                &h(&[left, right].concat())
            );
        }
    }

    // keep: (e) multiproof verifier rejects tampered authentication
    #[test]
    fn every_small_multiproof_matches_paths_and_rejects_tampering() {
        for depth in 0..=4 {
            let width = 16;
            let n = 1usize << depth;
            let leaves: Vec<Vec<u8>> = (0..n).map(|p| vec![p as u8; width]).collect();
            let suite = HashSuite::Sha3_256;
            let layers = definition_tree(suite, &leaves);
            let tree = on_threads(1, || MerkleTree::build(suite, &leaves.concat(), width)).unwrap();
            for mask in 1u32..1 << n {
                let positions: Vec<usize> = (0..n).filter(|p| mask & (1 << p) != 0).collect();
                let opened = Leaves::new(
                    positions.iter().flat_map(|&p| lanes(&leaves[p])).collect(),
                    width / 8,
                )
                .unwrap();
                let proof = tree.multiproof(&positions, 3).unwrap();
                let root = tree.root();
                let verify = |opened: &Leaves, proof: &[[u64; 4]]| {
                    verify_multiproof(suite, root, depth, width, &positions, opened, proof, 3)
                };
                let unauthenticated = Err(WhirError::MerkleAuthentication { level: 3 });
                let miscounted = |actual| {
                    Err(WhirError::CountMismatch {
                        level: 3,
                        part: WhirPart::Digests,
                        expected: proof.len(),
                        actual,
                    })
                };
                // Independent per-leaf paths: retain a sibling only when no
                // queried leaf lies in its subtree, then sort by wire order.
                let mut missing = BTreeSet::new();
                for &position in &positions {
                    let mut path_root: Digest = suite.digest(&leaves[position]);
                    for (height, layer) in layers.iter().take(depth).enumerate() {
                        let sibling = (position >> height) ^ 1;
                        if !positions.iter().any(|&p| p >> height == sibling) {
                            let _inserted = missing.insert((height, sibling));
                        }
                        let pair = if position >> height & 1 == 0 {
                            [path_root, layer[sibling]]
                        } else {
                            [layer[sibling], path_root]
                        };
                        path_root = suite.digest(&pair.concat());
                    }
                    assert_eq!(&path_root, tree.root());
                }
                let expected: Vec<_> = missing
                    .iter()
                    .map(|&(h, p)| digest_lanes(&layers[h][p]))
                    .collect();
                assert_eq!(proof, expected);
                assert_eq!(
                    proof.len(),
                    sibling_indices(depth, &positions, 3).unwrap().len()
                );
                assert_eq!(verify(&opened, &proof), Ok(()));
                for i in 0..proof.len() {
                    let mut changed = proof.clone();
                    changed[i][0] ^= 1;
                    assert_eq!(verify(&opened, &changed), unauthenticated);
                }
                for i in 0..opened.len() {
                    let mut changed = opened.lanes().to_vec();
                    changed[i * opened.width()] ^= 1;
                    let changed = Leaves::new(changed, opened.width()).unwrap();
                    assert_eq!(verify(&changed, &proof), unauthenticated);
                }
                if let Some((_, short)) = proof.split_last() {
                    assert_eq!(verify(&opened, short), miscounted(short.len()));
                }
                let mut extra = proof.clone();
                extra.push([0; 4]);
                assert_eq!(verify(&opened, &extra), miscounted(extra.len()));
            }
        }
    }

    // keep: (c) Merkle sibling capacity bounds and attains the maximum
    #[test]
    fn tight_maximum_sibling_count_is_attained() {
        for depth in 0..=4 {
            let n = 1usize << depth;
            let mut maxima = vec![0; n + 1];
            for mask in 1u32..1 << n {
                let positions: Vec<usize> = (0..n).filter(|p| mask & (1 << p) != 0).collect();
                maxima[positions.len()] = maxima[positions.len()]
                    .max(sibling_indices(depth, &positions, 0).unwrap().len());
            }
            for (q, &maximum) in maxima.iter().enumerate().skip(1) {
                let ceil_log = (q - 1).bit_width();
                assert_eq!(
                    maximum,
                    q * (depth - ceil_log as usize) + (1 << ceil_log) - q
                );
            }
        }
        for (depth, q, expected) in [
            (19, 260, 2852),
            (18, 65, 778),
            (17, 37, 434),
            (16, 26, 292),
            (15, 20, 212),
        ] {
            let mut positions: Vec<usize> = (0..q)
                .map(|p: usize| p.reverse_bits() >> (usize::BITS as usize - depth))
                .collect();
            positions.sort_unstable();
            assert_eq!(
                sibling_indices(depth, &positions, 0).unwrap().len(),
                expected
            );
        }
    }

    // keep: (e) multiproof rejects invalid leaves, positions and roots
    #[test]
    fn leaf_counts_positions_and_root_faults_are_typed() {
        let suite = HashSuite::Sha3_256;
        let data: Vec<u8> = (0..64).collect();
        let tree = MerkleTree::build(suite, &data, 16).unwrap();
        let positions = [0, 2];
        let leaves = Leaves::new([lanes(&data[..16]), lanes(&data[32..48])].concat(), 2).unwrap();
        let proof = tree.multiproof(&positions, 9).unwrap();
        for actual in [1, 3] {
            let malformed = Leaves::new(leaves.lanes()[..2].repeat(actual), 2).unwrap();
            assert_eq!(
                verify_multiproof(suite, tree.root(), 2, 16, &positions, &malformed, &proof, 9),
                Err(WhirError::CountMismatch {
                    level: 9,
                    part: WhirPart::Leaves,
                    expected: 2,
                    actual
                })
            );
        }
        for malformed in [[1, 2], [0, 3], [0, 0], [2, 0], [0, 4]] {
            assert_eq!(
                verify_multiproof(suite, tree.root(), 2, 16, &malformed, &leaves, &proof, 9),
                Err(WhirError::MerkleAuthentication { level: 9 })
            );
        }
        let mut root = *tree.root();
        root[31] ^= 1;
        assert_eq!(
            verify_multiproof(suite, &root, 2, 16, &positions, &leaves, &proof, 9),
            Err(WhirError::MerkleAuthentication { level: 9 })
        );
        let keccak = MerkleTree::build(HashSuite::Keccak256, &data, 16).unwrap();
        let keccak_proof = keccak.multiproof(&positions, 9).unwrap();
        let mismatch = Err(WhirError::MerkleAuthentication { level: 9 });
        for (s, root, p, want) in [
            (HashSuite::Keccak256, keccak.root(), &keccak_proof, Ok(())),
            (
                HashSuite::Sha3_256,
                keccak.root(),
                &keccak_proof,
                mismatch.clone(),
            ),
            (HashSuite::Keccak256, tree.root(), &proof, mismatch),
        ] {
            assert_eq!(
                verify_multiproof(s, root, 2, 16, &positions, &leaves, p, 9),
                want
            );
        }
        assert!(MerkleTree::build(suite, &[], 16).is_err());
        assert!(MerkleTree::build(suite, &data, 0).is_err());
        assert!(MerkleTree::build(suite, &data, 15).is_err());
        assert!(MerkleTree::build(suite, &data[..48], 16).is_err());
        assert!(matches!(
            MerkleTree::from_leaves(suite, 1usize << (usize::BITS - 1), |_| [0; 32]),
            Err(WhirError::LengthOverflow {
                part: WhirPart::Digests
            })
        ));
    }

    // keep: (d) Merkle proof reproducibility across thread counts
    #[test]
    fn tree_and_proof_are_identical_on_one_and_twelve_threads() {
        let data: Vec<u8> = (0..512 * 1024).map(|i| (i * 31) as u8).collect();
        let build = |threads| {
            on_threads(threads, || {
                MerkleTree::build(HashSuite::Sha3_256, &data, 512)
            })
            .unwrap()
        };
        let one = build(1);
        let twelve = build(12);
        assert_eq!(one.nodes, twelve.nodes);
        assert_eq!(
            one.multiproof(&[0, 3, 127, 1023], 0).unwrap(),
            twelve.multiproof(&[0, 3, 127, 1023], 0).unwrap()
        );
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    reason = "tests require valid scoped Merkle construction"
)]
mod work_tests {
    use super::MerkleTree;
    use crate::open::test_support::on_threads;
    use binary_jolt_verifier::hash_suite::HashSuite;
    use binary_jolt_verifier::whir::work::WorkScope;
    use jolt_field::{CanonicalBytes, F128};

    // keep: (c) Merkle work totals include all workers and isolate nested scopes
    #[test]
    fn tree_owners_count_all_workers_without_cross_scope_contamination() {
        for threads in [1, 2] {
            on_threads(threads, || {
                for bytes in [64, 136, 384, 512] {
                    let scope = WorkScope::new();
                    let _tree =
                        MerkleTree::build(HashSuite::Sha3_256, &vec![0; 8192 * bytes], bytes)
                            .unwrap();
                    let counts = scope.counts().unwrap();
                    assert_eq!(counts.leaf_hashes, 8192);
                    assert_eq!(counts.node_hashes, 8191);
                    assert_eq!(counts.leaf_bytes, (8192 * bytes) as u64);
                    assert_eq!(
                        counts.permutations,
                        (8192 * (bytes / 136 + 1) + 8191) as u64
                    );
                }
                let scope = WorkScope::new();
                let _tree = MerkleTree::build_canonical(
                    HashSuite::Sha3_256,
                    &vec![F128::from_raw(0); 8192 * 8],
                    8,
                )
                .unwrap();
                let counts = scope.counts().unwrap();
                assert_eq!(counts.leaf_hashes, 8192);
                assert_eq!(counts.leaf_bytes, (8192 * 8 * F128::NUM_BYTES) as u64);
                assert_eq!(counts.node_hashes, 8191);
                assert_eq!(counts.permutations, 16383);
            });
        }
        let scope = WorkScope::new();
        let nested = WorkScope::new();
        let _tree = MerkleTree::build(HashSuite::Sha3_256, &[0; 128], 64).unwrap();
        assert_eq!(scope.counts(), None);
        assert_eq!(nested.counts().unwrap().leaf_hashes, 2);
    }
}
