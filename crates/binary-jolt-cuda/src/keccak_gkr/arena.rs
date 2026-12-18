//! One 16-byte aligned allocation. The first slice doubles as input staging.
//! Fold banks store pairs of rows until the segment variables remain.

use binary_jolt_keccak::Shape;

use super::launch::{Address, Extent};
use super::{u32_of, Buffers, Geometry, Groups, KeccakGkrBackend, KeccakGkrError};

impl Geometry {
    pub(super) fn new(shape: Shape, counts: [usize; 2]) -> Result<Self, KeccakGkrError> {
        let groups = Groups::for_counts(shape.n(), counts).ok_or(KeccakGkrError::InputLength(
            counts[0].saturating_add(counts[1]),
        ))?;
        Ok(Self {
            shape,
            extent: Extent {
                words: 0,
                groups,
                depth: u32_of(shape.depth())?,
                segments: u32_of(shape.segments())?,
            },
            y_vars: shape.y_vars(),
        })
    }

    pub(super) fn layout(&self, base: Address) -> Result<(Buffers, usize), KeccakGkrError> {
        self.extent
            .groups
            .layout(base, self.shape.n_log(), self.segments(), self.y_vars)
            .map_err(KeccakGkrError::Size)
    }
}

impl KeccakGkrBackend {
    /// Exact arena request for an admitted joint domain and the two live
    /// counts. Use `None` for an absent partition and `Some(0)` for a
    /// declared empty one. Includes staging and the shared opening buffer.
    ///
    /// # Errors
    /// Returns an error if the counts cannot fit their declared domains.
    pub fn arena_bytes(
        shape: Shape,
        short: Option<usize>,
        sponge: Option<usize>,
    ) -> Result<usize, KeccakGkrError> {
        let counts = super::partition_counts(shape, short, sponge)?;
        Ok(Geometry::new(shape, counts)?.layout(0)?.1)
    }
}
