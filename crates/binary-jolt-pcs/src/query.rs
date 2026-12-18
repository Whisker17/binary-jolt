//! The query plan: which leaves and sibling digests an opening reads
//! from a committed oracle, in wire order, and the bound on any such read.

use crate::backend::OracleBinding;
use crate::{commit::power, merkle::MerkleTree};
use binary_jolt_verifier::whir::{
    error::{checked_product, try_vec, WhirError, WhirPart},
    merkle::{digest_lanes, sibling_bound, sibling_indices, Digest, DigestLanes, Leaves},
    params::{Level, Queries},
};

/// Bounds on one query of a schedule level. All opens every leaf. Count
/// opens up to its cap, with exact counts from [`sibling_indices`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelZeroQueryCapacity {
    queries: usize,
    siblings: usize,
    leaf_bytes: usize,
    depth: usize,
    all: bool,
}

impl LevelZeroQueryCapacity {
    /// The canonical query allocation bound of any validated schedule level.
    pub fn new(level: &Level) -> Result<Self, WhirError> {
        let leaves = power(WhirPart::Leaves, level.d)?;
        let (queries, siblings) = match level.queries {
            Queries::All => (leaves, 0),
            Queries::Count(count) => {
                let queries = usize::try_from(count).map_or(leaves, |n| n.min(leaves));
                let siblings = sibling_bound(level.d, queries.min(leaves.div_ceil(2))).ok_or(
                    WhirError::LengthOverflow {
                        part: WhirPart::Digests,
                    },
                )?;
                (queries, siblings)
            }
        };
        Ok(Self {
            queries,
            siblings,
            leaf_bytes: level.leaf_bytes,
            depth: level.d,
            all: level.queries == Queries::All,
        })
    }

    /// Allocation bound for an entrance authenticated at the shared Join positions.
    pub fn selected(level: &Level, query_count: usize) -> Result<Self, WhirError> {
        let mut selected = level.clone();
        if matches!(selected.queries, Queries::Count(_)) {
            selected.queries = Queries::Count(u32::try_from(query_count).map_err(|_| {
                WhirError::LengthOverflow {
                    part: WhirPart::Leaves,
                }
            })?);
        }
        Self::new(&selected)
    }

    pub fn queries(&self) -> usize {
        self.queries
    }

    pub fn siblings(&self) -> usize {
        self.siblings
    }

    /// Peak index bytes at eight bytes per leaf or sibling index.
    pub fn index_bytes(&self) -> Result<u64, WhirError> {
        self.peak_bytes(WhirPart::Digests, 8, 8)
    }

    /// Peak output bytes at `leaf_bytes` per leaf and 32 per sibling.
    pub fn output_bytes(&self) -> Result<u64, WhirError> {
        self.peak_bytes(WhirPart::Leaves, self.leaf_bytes, 32)
    }

    /// Peak simultaneous index and output bytes for a single gather.
    pub fn gather_bytes(&self) -> Result<u64, WhirError> {
        let leaf = self
            .leaf_bytes
            .checked_add(8)
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Leaves,
            })?;
        self.peak_bytes(WhirPart::Digests, leaf, 40)
    }

    fn peak_bytes(&self, part: WhirPart, leaf: usize, sibling: usize) -> Result<u64, WhirError> {
        // The sibling bound grows through half the tree. Past that point each
        // additional leaf removes one sibling, so the larger item sets the peak.
        let queries = if self.all || leaf >= sibling {
            self.queries
        } else {
            self.queries.min(1usize << self.depth.saturating_sub(1))
        };
        let siblings = sibling_bound(self.depth, queries).ok_or(WhirError::LengthOverflow {
            part: WhirPart::Digests,
        })?;
        bytes(part, &[(queries, leaf), (siblings, sibling)])
    }
}

fn bytes(part: WhirPart, terms: &[(usize, usize)]) -> Result<u64, WhirError> {
    let overflow = WhirError::LengthOverflow { part };
    terms.iter().try_fold(0u64, |sum, &(count, width)| {
        let count = u64::try_from(count).map_err(|_| overflow.clone())?;
        let width = u64::try_from(width).map_err(|_| overflow.clone())?;
        count
            .checked_mul(width)
            .and_then(|term| term.checked_add(sum))
            .ok_or(overflow.clone())
    })
}

/// Flat node indices of the sibling digests authenticating `positions` in a
/// tree of `leaves` leaves, in the verifier's wire order. Nodes are stored
/// leaf layer first: the layer at height `h` starts at `2 (L - L / 2^h)`.
pub(crate) fn sibling_nodes(
    leaves: usize,
    positions: &[usize],
    level: usize,
) -> Result<impl ExactSizeIterator<Item = usize>, WhirError> {
    let siblings = sibling_indices(leaves.trailing_zeros() as usize, positions, level)?;
    Ok(siblings
        .into_iter()
        .map(move |(height, index)| 2 * (leaves - (leaves >> height)) + index))
}

/// The output shape of one request, kept by PCS to check the reply.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QueryShape {
    queries: usize,
    siblings: usize,
    leaf_words: usize,
    output_words: usize,
}

/// Exact leaf and sibling output shape issued from the validated level and
/// the verifier's canonical sibling walk. Both host gathers and gathers from backend oracles use
/// these indices; no backend derives a second authentication path.
pub(crate) struct QueryPlan {
    level: usize,
    leaves: usize,
    capacity: LevelZeroQueryCapacity,
    indices: Vec<u64>,
    shape: QueryShape,
}

impl QueryPlan {
    #[cfg(test)]
    pub(crate) fn new(level: &Level, index: usize, positions: &[usize]) -> Result<Self, WhirError> {
        Self::from_geometry(
            power(WhirPart::Leaves, level.d)?,
            LevelZeroQueryCapacity::new(level)?,
            positions,
            index,
        )
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn for_positions(
        leaves: usize,
        leaf_bytes: usize,
        positions: &[usize],
        level: usize,
    ) -> Result<Self, WhirError> {
        if !leaves.is_power_of_two() {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 1,
                actual: leaves,
            });
        }
        Self::from_geometry(
            leaves,
            LevelZeroQueryCapacity {
                queries: leaves,
                siblings: leaves,
                leaf_bytes,
                depth: leaves.trailing_zeros() as usize,
                all: positions.len() == leaves,
            },
            positions,
            level,
        )
    }

    pub(crate) fn with_capacity(
        level: &Level,
        index: usize,
        positions: &[usize],
        capacity: LevelZeroQueryCapacity,
    ) -> Result<Self, WhirError> {
        Self::from_geometry(
            power(WhirPart::Leaves, level.d)?,
            capacity,
            positions,
            index,
        )
    }

    fn from_geometry(
        leaves: usize,
        capacity: LevelZeroQueryCapacity,
        positions: &[usize],
        level: usize,
    ) -> Result<Self, WhirError> {
        let siblings = sibling_nodes(leaves, positions, level)?;
        let (queries, sibling_count) = (positions.len(), siblings.len());
        for (part, bound, actual) in [
            (WhirPart::Leaves, capacity.queries, queries),
            (WhirPart::Digests, capacity.siblings, sibling_count),
        ] {
            if actual > bound {
                return Err(WhirError::Shape {
                    part,
                    expected: bound,
                    actual,
                });
            }
        }
        let leaf_bytes = capacity.leaf_bytes;
        if leaf_bytes == 0 || !leaf_bytes.is_multiple_of(8) {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: leaf_bytes.next_multiple_of(8).max(8),
                actual: leaf_bytes,
            });
        }
        let leaf_words = leaf_bytes / 8;
        let output_words = checked_product(WhirPart::Leaves, &[queries, leaf_words])?
            .checked_add(checked_product(WhirPart::Digests, &[sibling_count, 4])?)
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Digests,
            })?;
        let overflow = WhirError::LengthOverflow {
            part: WhirPart::Digests,
        };
        let mut indices = try_vec(
            WhirPart::Digests,
            queries.checked_add(sibling_count).ok_or(overflow.clone())?,
        )?;
        for index in positions.iter().copied().chain(siblings) {
            indices.push(u64::try_from(index).map_err(|_| overflow.clone())?);
        }
        Ok(Self {
            level,
            leaves,
            capacity,
            indices,
            shape: QueryShape {
                queries,
                siblings: sibling_count,
                leaf_words,
                output_words,
            },
        })
    }

    pub(crate) fn level_index(&self) -> usize {
        self.level
    }

    pub(crate) fn positions(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        // from_geometry converts usize indices to u64 and retains them unchanged.
        self.indices[..self.shape.queries]
            .iter()
            .map(|&p| p as usize)
    }

    pub(crate) fn leaf_bytes(&self) -> usize {
        self.shape.leaf_words * 8
    }

    pub(crate) fn queries(&self) -> usize {
        self.shape.queries
    }

    pub(crate) fn sibling_flat_indices(&self) -> &[u64] {
        &self.indices[self.shape.queries..]
    }

    pub(crate) fn digests(&self, tree: &MerkleTree) -> Result<Vec<DigestLanes>, WhirError> {
        let nodes = tree.stored_nodes();
        let expected = MerkleTree::node_count(self.leaves)?;
        if tree.skip_layers() != 0 || nodes.len() != expected {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected,
                actual: nodes.len(),
            });
        }
        let mut digests = try_vec(WhirPart::Digests, self.shape.siblings)?;
        for &node in &self.indices[self.shape.queries..] {
            let digest = nodes
                .get(node as usize)
                .ok_or(WhirError::MerkleAuthentication { level: self.level })?;
            digests.push(digest_lanes(digest));
        }
        Ok(digests)
    }

    /// Assembles full-tree sibling digests when `tree` omits its bottom
    /// `skip_layers` layers, using `bottom_groups` (sorted by group index) to
    /// supply layers `0..skip_layers`.
    pub(crate) fn digests_with_pruned(
        &self,
        tree: &MerkleTree,
        groups: &[usize],
        group_digests: &[Vec<Digest>],
    ) -> Result<Vec<DigestLanes>, WhirError> {
        let skip = tree.skip_layers();
        if skip == 0 {
            return self.digests(tree);
        }
        if tree.num_leaves() != self.leaves {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: self.leaves,
                actual: tree.num_leaves(),
            });
        }
        let nodes = tree.stored_nodes();
        let top_leaves = self.leaves >> skip;
        let expected_top = MerkleTree::node_count(top_leaves)?;
        if nodes.len() != expected_top {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: expected_top,
                actual: nodes.len(),
            });
        }
        let skipped_nodes = tree.skipped_node_offset();
        let group_size = 1usize << skip;
        let mut digests = try_vec(WhirPart::Digests, self.shape.siblings)?;
        let mut h = 0usize;
        let mut layer_start = 0usize;
        let mut layer_width = self.leaves;
        for &raw_node in self.sibling_flat_indices() {
            let node = raw_node as usize;
            if node >= skipped_nodes {
                let digest = nodes
                    .get(node - skipped_nodes)
                    .ok_or(WhirError::MerkleAuthentication { level: self.level })?;
                digests.push(digest_lanes(digest));
            } else {
                while node >= layer_start + layer_width {
                    layer_start += layer_width;
                    layer_width >>= 1;
                    h += 1;
                }
                let idx = node - layer_start;
                let group = idx >> (skip - h);
                let local_idx = idx & ((1usize << (skip - h)) - 1);
                let gi = groups
                    .binary_search(&group)
                    .map_err(|_| WhirError::MerkleAuthentication { level: self.level })?;
                let local_off = 2 * (group_size - (group_size >> h)) + local_idx;
                let digest = group_digests[gi]
                    .get(local_off)
                    .ok_or(WhirError::MerkleAuthentication { level: self.level })?;
                digests.push(digest_lanes(digest));
            }
        }
        Ok(digests)
    }
}

/// A query of an opening level with a backend oracle, issued after the position
/// draw. The indices contain the canonical leaf positions followed by the flat
/// indices of their sibling digests in wire order.
pub struct LevelZeroQueryRequest {
    oracle_binding: OracleBinding,
    plan: QueryPlan,
}

impl LevelZeroQueryRequest {
    /// Positions must be nonempty, sorted, distinct and below the oracle's leaf
    /// count, as the position draw makes them; the counts must fit the
    /// oracle's capacity.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn new(
        oracle_binding: OracleBinding,
        positions: &[usize],
    ) -> Result<Self, WhirError> {
        let plan = QueryPlan::from_geometry(
            oracle_binding.leaves(),
            oracle_binding.capacity(),
            positions,
            0,
        )?;
        Self::from_plan(oracle_binding, plan)
    }

    pub(crate) fn from_plan(
        oracle_binding: OracleBinding,
        plan: QueryPlan,
    ) -> Result<Self, WhirError> {
        if plan.level != oracle_binding.level() {
            return Err(WhirError::InvalidSchedule { level: plan.level });
        }
        let capacity = oracle_binding.capacity();
        for (part, expected, actual) in [
            (WhirPart::Leaves, oracle_binding.leaves(), plan.leaves),
            (
                WhirPart::Leaves,
                capacity.leaf_bytes,
                plan.capacity.leaf_bytes,
            ),
            (WhirPart::Leaves, capacity.queries, plan.capacity.queries),
            (WhirPart::Digests, capacity.siblings, plan.capacity.siblings),
        ] {
            if actual != expected {
                return Err(WhirError::Shape {
                    part,
                    expected,
                    actual,
                });
            }
        }
        Ok(Self {
            oracle_binding,
            plan,
        })
    }

    /// [`Self::new`], for lifecycle tests of a backend's oracle query
    /// checks outside an opening.
    #[cfg(feature = "test-utils")]
    pub fn for_positions(
        oracle_binding: OracleBinding,
        positions: &[usize],
    ) -> Result<Self, WhirError> {
        Self::new(oracle_binding, positions)
    }

    pub fn is_for(&self, oracle_binding: &OracleBinding) -> bool {
        self.oracle_binding.is(oracle_binding)
    }

    /// [`Self::queries`] leaf positions, then [`Self::siblings`] flat node
    /// indices.
    pub fn indices(&self) -> &[u64] {
        &self.plan.indices
    }

    pub fn queries(&self) -> usize {
        self.plan.shape.queries
    }

    pub fn siblings(&self) -> usize {
        self.plan.shape.siblings
    }

    /// u64 words per leaf: its canonical bytes, little-endian.
    pub fn leaf_words(&self) -> usize {
        self.plan.shape.leaf_words
    }

    /// Words of the reply: every leaf, then four per sibling digest.
    pub fn output_words(&self) -> usize {
        self.plan.shape.output_words
    }

    pub(crate) fn shape(&self) -> QueryShape {
        self.plan.shape
    }
}

/// One query's reply: [`LevelZeroQueryRequest::leaf_words`] words
/// per leaf in request order, then each sibling digest's four little-endian
/// lanes in wire order.
pub struct QueryReadback {
    words: Vec<u64>,
}

/// The result of submitting an opening query.
pub enum QueryReply {
    Ready(QueryReadback),
    /// The index among deferred replies in the current batch.
    Deferred(usize),
}

impl QueryReadback {
    pub fn new(words: Vec<u64>) -> Self {
        Self { words }
    }

    /// The opened leaves and sibling digests, when the reply has exactly the
    /// request's shape.
    pub(crate) fn checked(
        self,
        shape: QueryShape,
    ) -> Result<(Leaves, Vec<DigestLanes>), WhirError> {
        let mut leaves = self.words;
        if leaves.len() != shape.output_words {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: shape.output_words,
                actual: leaves.len(),
            });
        }
        let leaf_words = shape.queries * shape.leaf_words;
        let mut digests = try_vec(WhirPart::Digests, shape.siblings)?;
        digests.extend(leaves[leaf_words..].as_chunks::<4>().0.iter().copied());
        leaves.truncate(leaf_words);
        let leaves = Leaves::new(leaves, shape.leaf_words).ok_or(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: 8,
            actual: shape.leaf_words * 8,
        })?;
        Ok((leaves, digests))
    }
}

#[cfg(test)]
#[path = "query_tests.rs"]
mod tests;
