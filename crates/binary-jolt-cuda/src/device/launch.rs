use crate::error::CudaError;

/// Threads per block of every grid launch.
pub(crate) const THREADS: u64 = 256;
/// The grid cap of a round launch, and so the number of partial triples a reduction
/// reads in production.
pub const MAX_BLOCKS: u64 = 4096;

/// `cuda/outer/outer.cu`'s grid for `pairs` work items: `ceil(pairs / 256)` blocks, at most
/// [`MAX_BLOCKS`]. `pairs` must be positive.
pub(crate) fn blocks_for(pairs: u64) -> Result<u32, CudaError> {
    if pairs == 0 {
        return Err(CudaError::LaunchGeometry);
    }
    let blocks = pairs.div_ceil(THREADS).min(MAX_BLOCKS);
    u32::try_from(blocks).map_err(|_| CudaError::LaunchGeometry)
}
