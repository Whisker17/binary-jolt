use crate::device::{
    encoding::limbs,
    launch::{MAX_BLOCKS, THREADS},
};
use crate::error::CudaError;
use binary_jolt_pcs::backend::CommitPlan;
use binary_jolt_pcs::ntt::Encoder;
use binary_jolt_verifier::hash_suite::HashSuite;
use jolt_field::F128;

/// Adjoint layers the sparse scatter applies, matching `cuda/whir/ntt.cu`.
const SCATTER_LAYERS: u32 = 3;
/// Forward or adjoint layers one register launch applies, matching `cuda/whir/ntt.cu`.
const REGISTER_LAYERS: u32 = 4;
/// Forward transform layers in a commit's shared-memory tile. Passes of more than [`REGISTER_LAYERS`]
/// layers run as tiles, which need `lanes_log >= TILE_INNER_LOG`.
const MAX_TILE_LAYERS: u32 = 8;
/// A nine-layer opening tile uses four inner elements to fit within 48 KiB.
const MAX_OPEN_TILE_LAYERS: u32 = 9;
/// `cuda/whir/ntt.cu`'s `TILE_INNER_LOG`: a tile reads `2^3` consecutive elements per
/// position.
const TILE_INNER_LOG: u32 = 3;

pub(crate) fn merkle_bands(leaves: u64) -> impl Iterator<Item = u64> {
    std::iter::successors(Some(leaves / 2).filter(|&width| width > 1), |&children| {
        let next = children >> merkle_band_layers(children);
        (next > 1).then_some(next)
    })
}

/// Mirrors the tail cutoff in `cuda/whir/merkle.cu`. The bottom launch has already
/// computed the leaves and their first parents.
pub(crate) fn merkle_band_layers(children: u64) -> u32 {
    if children <= 64 {
        children.ilog2()
    } else {
        2
    }
}

/// `2^code_log` positions of `2^lanes_log` elements, whose first
/// `2^message_log` positions hold the message, with packed transform constants
/// and a retained tree of `nodes` digests. Every bank is `u64` words: two per
/// element and four per digest. Owns device sizing and the encode/hash schedule,
/// whose tree hashes with `suite`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OracleLayout {
    message_log: u32,
    code_log: u32,
    lanes_log: u32,
    nodes: u64,
    suite: HashSuite,
}

impl OracleLayout {
    /// The layout of `plan`, whose checked codeword has `codeword_len`
    /// elements and whose tree has `node_count` digests.
    pub(crate) fn new(
        plan: &CommitPlan,
        codeword_len: usize,
        node_count: usize,
    ) -> Result<Self, CudaError> {
        Self::checked(
            (plan.message_log(), plan.code_log(), plan.lanes()),
            (codeword_len, node_count),
            plan.hash_suite(),
        )
    }

    /// Checks positive message depth, a larger code domain and power-of-two
    /// lanes against the encoder's exact codeword and tree extents.
    pub fn from_encoder(encoder: &Encoder<'_, F128>) -> Result<Self, CudaError> {
        let nodes = encoder
            .code_positions()
            .checked_mul(2)
            .and_then(|count| count.checked_sub(1))
            .ok_or(CudaError::LaunchGeometry)?;
        Self::checked(
            (encoder.message_log(), encoder.code_log(), encoder.lanes()),
            (encoder.code_len(), nodes),
            encoder.hash_suite(),
        )
    }

    pub(super) fn checked(
        (message_log, code_log, lanes): (usize, usize, usize),
        (codeword_len, node_count): (usize, usize),
        suite: HashSuite,
    ) -> Result<Self, CudaError> {
        let small = |value: usize| u32::try_from(value).map_err(|_| CudaError::LaunchGeometry);
        let (message_log, code_log) = (small(message_log)?, small(code_log)?);
        if !lanes.is_power_of_two() || message_log == 0 || code_log <= message_log {
            return Err(CudaError::LaunchGeometry);
        }
        let layout = Self {
            message_log,
            code_log,
            lanes_log: lanes.trailing_zeros(),
            nodes: node_count as u64,
            suite,
        };
        let leaves = layout.leaves()?;
        if layout.code_len()? != codeword_len as u64
            || leaves.checked_mul(2) != layout.nodes.checked_add(1)
        {
            return Err(CudaError::LaunchGeometry);
        }
        Ok(layout)
    }

    /// The suite the tree hashes with.
    pub(crate) fn hash_suite(&self) -> HashSuite {
        self.suite
    }

    /// `(message_log, code_log, lanes_log)`, for banks a caller places itself.
    pub(crate) fn logs(&self) -> (u32, u32, u32) {
        (self.message_log, self.code_log, self.lanes_log)
    }

    fn shifted(&self, log: u32) -> Result<u64, CudaError> {
        let shift = log + self.lanes_log;
        if shift >= 63 {
            return Err(CudaError::LaunchGeometry);
        }
        Ok(1 << shift)
    }

    /// `(high, count)` of each forward pass, from the top layer down: the fewest
    /// passes the lanes allow, the layers spread evenly with the longer passes
    /// first. Every pass is a full codeword round trip.
    pub(crate) fn forward_passes(&self) -> impl Iterator<Item = (u32, u32)> {
        self.forward_passes_with_limit(MAX_TILE_LAYERS)
    }

    pub(crate) fn opening_forward_passes(&self) -> impl Iterator<Item = (u32, u32)> {
        let limit = if self.message_log.div_ceil(MAX_OPEN_TILE_LAYERS)
            < self.message_log.div_ceil(MAX_TILE_LAYERS)
        {
            MAX_OPEN_TILE_LAYERS
        } else {
            MAX_TILE_LAYERS
        };
        self.forward_passes_with_limit(limit)
    }

    fn forward_passes_with_limit(&self, tile_limit: u32) -> impl Iterator<Item = (u32, u32)> {
        let most = if self.lanes_log >= TILE_INNER_LOG {
            tile_limit
        } else {
            REGISTER_LAYERS
        };
        let layers = self.message_log;
        let passes = layers.div_ceil(most);
        let (short, long) = (layers / passes, layers % passes);
        (0..passes).scan(layers, move |top, pass| {
            let count = short + u32::from(pass < long);
            let high = *top - 1;
            *top -= count;
            Some((high, count))
        })
    }

    /// The one-lane adjoint passes over `message_log` layers, low to high, as
    /// `(high, count)`; the first pass is the scatter.
    pub(crate) fn transpose_passes(message_log: u32) -> impl Iterator<Item = (u32, u32)> {
        let scatter = (message_log > 0).then(|| {
            let count = SCATTER_LAYERS.min(message_log);
            (count - 1, count)
        });
        scatter.into_iter().chain(
            (SCATTER_LAYERS..message_log)
                .step_by(REGISTER_LAYERS as usize)
                .map(move |low| {
                    let count = REGISTER_LAYERS.min(message_log - low);
                    (low + count - 1, count)
                }),
        )
    }
    /// Elements of the message, including every lane.
    pub(crate) fn message_len(&self) -> Result<u64, CudaError> {
        self.shifted(self.message_log)
    }

    /// Elements of the codeword.
    pub(crate) fn code_len(&self) -> Result<u64, CudaError> {
        self.shifted(self.code_log)
    }

    /// Elements of the codeword, as a host length.
    pub(crate) fn codeword_len(&self) -> Result<usize, CudaError> {
        words(self.code_len()?, 1)
    }

    /// Digests of the tree, as a host length.
    pub(crate) fn node_count(&self) -> Result<usize, CudaError> {
        words(self.nodes, 1)
    }

    pub(crate) fn leaves(&self) -> Result<u64, CudaError> {
        Ok(self.code_len()? >> self.lanes_log)
    }

    pub(crate) fn basis_offset(code_log: u32, layer: u32) -> u64 {
        let (code_log, layer) = (u64::from(code_log), u64::from(layer));
        layer * (2 * code_log - 1 - layer) / 2
    }

    /// Elements of the transform constants.
    pub(crate) fn bases_len(&self) -> u64 {
        Self::basis_offset(self.code_log, self.message_log)
    }

    pub(crate) fn base_words(&self) -> Result<usize, CudaError> {
        words(self.bases_len(), 2)
    }

    /// The constants bank's words: PCS layer bases in order as limb pairs.
    pub(crate) fn base_limbs(&self, layers: &[Vec<F128>]) -> Result<Vec<u64>, CudaError> {
        if layers.len() != self.message_log as usize
            || layers
                .iter()
                .enumerate()
                .any(|(index, layer)| layer.len() != self.code_log as usize - 1 - index)
        {
            return Err(CudaError::LaunchGeometry);
        }
        let mut words = Vec::with_capacity(self.base_words()?);
        words.extend(layers.iter().flatten().flat_map(|&value| limbs(value)));
        Ok(words)
    }
}

fn words(len: u64, per: u64) -> Result<usize, CudaError> {
    len.checked_mul(per)
        .and_then(|words| usize::try_from(words).ok())
        .ok_or(CudaError::LaunchGeometry)
}

/// Items of one tile and lanes of its widest slice: `cuda/whir/open.cu`'s
/// `AFFINE_TILE` and `AFFINE_SLICE`.
const TILE_ITEMS: u64 = THREADS;
const TILE_LANES: u64 = 64;

/// `cuda/whir/open.cu`'s `AffineTiling` of a pass over items of `width` lanes:
/// `tiles` tiles of `rows` aligned message rows of a slice of `lanes` lanes,
/// `slices` per row. Block `b` visits tiles `b, b + blocks, …`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AffineTiling {
    pub tiles: u64,
}

impl AffineTiling {
    /// `affine_tiling` of `2^log_rows` rows, `log_rows < 32`, of `lanes ≥ width`
    /// lanes, both powers of two.
    pub(crate) fn new(lanes: u64, log_rows: u32, width: u64) -> Self {
        let lanes_per_tile = lanes.min(TILE_LANES);
        let rows = (TILE_ITEMS * width / lanes_per_tile).min(1 << log_rows);
        let slices = lanes / lanes_per_tile;
        Self {
            tiles: (1 << log_rows) / rows * slices,
        }
    }

    /// The launch's grid: one block per tile, at most [`MAX_BLOCKS`].
    pub(crate) fn blocks(&self) -> u64 {
        self.tiles.min(MAX_BLOCKS)
    }
}

// keep: (b) two or four committed sheets at T26 require wide codeword and tree extents.
#[test]
#[expect(clippy::unwrap_used, reason = "canonical trace parameters")]
fn large_canonical_layouts_keep_wide_extents() {
    use crate::device::Shape;
    use binary_jolt_pcs::backend::CheckedCommitShape;
    use binary_jolt_verifier::{
        commitment::BitsGeometry,
        whir::params::{ParameterSet, TraceOpening},
    };
    for (sheets, set, fields, nodes, gib) in [
        (2u32, 1, 1usize << 29, (1usize << 25) - 1, 9u64),
        (4, 1, 1 << 30, (1 << 26) - 1, 18),
        (2, 4, 1 << 32, (1 << 28) - 1, 72),
        (4, 4, 1 << 33, (1 << 29) - 1, 144),
    ] {
        let commit = CheckedCommitShape::trace(
            BitsGeometry {
                log_rows: 26 + sheets.ilog2() as usize,
            },
            ParameterSet::trace(set).unwrap(),
            TraceOpening::Public,
        )
        .unwrap();
        Shape::new(26, sheets, vec![]).commit(&commit).unwrap();
        let layout =
            OracleLayout::new(commit.plan(), commit.codeword_len(), commit.node_count()).unwrap();
        assert_eq!(layout.codeword_len().unwrap(), fields);
        assert_eq!(layout.node_count().unwrap(), nodes);
        assert_eq!(
            16 * layout.code_len().unwrap() + 32 * layout.nodes,
            (gib << 30) - 32
        );
    }
}
