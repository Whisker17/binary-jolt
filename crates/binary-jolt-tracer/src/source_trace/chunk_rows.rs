//! Replay chunk lengths shorter than `CHUNK`, for tests.

use super::SourceTracerBackend;
#[cfg(feature = "test-utils")]
use std::num::NonZeroUsize;

impl SourceTracerBackend {
    #[cfg(test)]
    pub(crate) fn with_chunk_size(rows: usize, chunk_size: usize) -> Self {
        assert!(chunk_size > 0);
        Self {
            chunk_size: Some(chunk_size),
            ..Self::with_row_capacity(rows)
        }
    }

    /// Sets the rows per chunk of the parallel replay scheduler, which
    /// otherwise uses 2^18. Tests use it to place chunk boundaries, and so
    /// Keccak calls that extend a chunk, inside short executions.
    #[cfg(feature = "test-utils")]
    pub fn with_replay_chunk_rows(mut self, rows: NonZeroUsize) -> Self {
        self.chunk_size = Some(rows.get());
        self
    }
}
