//! Public rate positions for callers that precharge bounded duplex work.

use spongefish::{DuplexSpongeInit, ProverState, VerifierState};

use crate::{LaneKeccak, LANE_RATE_BYTES};
use jolt_transcript::Transcript;

/// A copy of both rate cursors, without any sponge contents.
#[derive(Clone, Copy)]
pub struct LaneCursor {
    absorbed: usize,
    squeezed: usize,
}

impl LaneCursor {
    pub(crate) fn from_sponge(sponge: &LaneKeccak) -> Self {
        let (absorbed, squeezed) = sponge.positions();
        Self { absorbed, squeezed }
    }

    /// Advance the copied cursor and return the permutations required to absorb the bytes.
    pub fn absorb(&mut self, bytes: usize) -> usize {
        if bytes == 0 {
            return 0;
        }
        let end = self.absorbed + (bytes - 1) % LANE_RATE_BYTES;
        self.absorbed = end % LANE_RATE_BYTES + 1;
        self.squeezed = LANE_RATE_BYTES;
        (bytes - 1) / LANE_RATE_BYTES + end / LANE_RATE_BYTES
    }

    /// Advance the copied cursor and return the permutations required to squeeze the bytes.
    pub fn squeeze(&mut self, bytes: usize) -> usize {
        if bytes == 0 {
            return 0;
        }
        let end = self.squeezed + (bytes - 1) % LANE_RATE_BYTES;
        self.squeezed = end % LANE_RATE_BYTES + 1;
        self.absorbed = 0;
        (bytes - 1) / LANE_RATE_BYTES + end / LANE_RATE_BYTES
    }
}

/// A transcript backed by the Keccak overwrite duplex.
pub trait LaneTranscript: Transcript {
    /// Snapshot the rate cursors without advancing the transcript.
    fn lane_cursor(&self) -> LaneCursor;
}

impl<R: DuplexSpongeInit<U = u8>> LaneTranscript for ProverState<LaneKeccak, R> {
    fn lane_cursor(&self) -> LaneCursor {
        LaneCursor::from_sponge(&self.duplex_sponge_state)
    }
}

impl LaneTranscript for VerifierState<'_, LaneKeccak> {
    fn lane_cursor(&self) -> LaneCursor {
        LaneCursor::from_sponge(&self.duplex_sponge_state)
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests {
    use spongefish::DuplexSpongeInterface;

    use super::*;

    #[test]
    fn copied_cursors_predict_live_permutations() {
        for prefix in 0..=LANE_RATE_BYTES {
            let mut sponge = LaneKeccak::default();
            let _ = sponge.absorb(&vec![0; prefix]);
            let mut cursor = LaneCursor::from_sponge(&sponge);
            let initial = sponge.work_counts().permutations;
            let mut permutations = 0;
            for (absorbed, squeezed) in [
                (32, 8),
                (0, 16),
                (0, LANE_RATE_BYTES),
                (LANE_RATE_BYTES, 0),
                (8, 16),
            ] {
                permutations += cursor.absorb(absorbed) + cursor.squeeze(squeezed);
                let _ = sponge.absorb(&vec![0; absorbed]);
                let _ = sponge.squeeze(&mut vec![0; squeezed]);
                assert_eq!(
                    permutations as u64,
                    sponge.work_counts().permutations - initial
                );
                assert_eq!((cursor.absorbed, cursor.squeezed), sponge.positions());
            }
        }
    }
}
