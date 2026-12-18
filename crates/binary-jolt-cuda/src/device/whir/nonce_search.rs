use crate::device::launch::THREADS;
use std::ops::Range;

/// The grid cap of a grinding search: enough 256-thread blocks to fill every SM.
pub(crate) const GRIND_BLOCKS: u32 = 1024;
/// Nonces per lane per claim of a production search.
pub(crate) const GRIND_BATCH: u32 = 8;
/// Lanes sharing a claim in `cuda/whir/grind.cu`.
const GRIND_WARP_THREADS: u64 = 32;

pub(crate) fn grind_cursor_bound(range: Range<u64>, blocks: u32, batch: u32) -> u64 {
    let span = u64::from(batch) * GRIND_WARP_THREADS;
    let warps = u64::from(blocks) * (THREADS / GRIND_WARP_THREADS);
    // The partial final claim advances by a full span. Each warp can make
    // one more claim before observing exhaustion.
    range.start + (range.end - range.start).next_multiple_of(span) + warps * span
}

#[cfg(any(test, feature = "cuda"))]
mod plan {
    use super::{grind_cursor_bound, Range, GRIND_BLOCKS};
    use crate::device::launch::blocks_for;
    use crate::error::CudaError;

    use binary_jolt_transcript::LANE_RATE_BYTES;
    pub(crate) struct GrindPlan {
        range: Range<u64>,
        batch: u32,
    }

    impl GrindPlan {
        pub(crate) const CONTROL_WORDS: usize = 3;
        pub(crate) fn new(
            range: Range<u64>,
            mask: u64,
            nonce_word: usize,
            batch: u32,
        ) -> Result<Self, CudaError> {
            if nonce_word >= LANE_RATE_BYTES / 8 {
                return Err(CudaError::LaunchGeometry);
            }
            if range.start >= range.end
                || range.end > 1 << 32
                || mask == 0
                || mask > (1 << 25) - 1
                || mask & (mask + 1) != 0
                || !(1..=256).contains(&batch)
            {
                return Err(CudaError::LaunchGeometry);
            }
            Ok(Self { range, batch })
        }

        #[cfg(feature = "cuda")]
        pub(crate) fn control_words(&self) -> [u64; 3] {
            [self.range.start, self.range.end, 0]
        }

        pub(crate) fn blocks(&self) -> Result<u32, CudaError> {
            Ok(blocks_for(self.range.end - self.range.start)?.min(GRIND_BLOCKS))
        }

        pub(crate) fn cursor_bound(&self) -> Result<u64, CudaError> {
            Ok(grind_cursor_bound(
                self.range.clone(),
                self.blocks()?,
                self.batch,
            ))
        }

        pub(crate) fn validate_reply(
            &self,
            [cursor, minimum, checks]: [u64; Self::CONTROL_WORDS],
        ) -> Result<(Option<u64>, u64), CudaError> {
            let Range { start, end } = self.range;
            if minimum < start
                || minimum > end
                || checks > end - start
                || cursor > self.cursor_bound()?
                || cursor < minimum
                || (minimum == end && checks != end - start)
                || (minimum < end && checks <= minimum - start)
            {
                return Err(CudaError::LaunchGeometry);
            }
            Ok(((minimum < end).then_some(minimum), checks))
        }
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(super) use plan::GrindPlan;

#[cfg(test)]
mod tests {
    use crate::error::CudaError;

    // keep: (a) invalid nonce range, mask, offset, and batch geometry fail before launch
    #[test]
    fn grind_plan_refuses_invalid_nonce_and_batch_geometry() {
        use super::GrindPlan;

        for (range, mask, offset, batch) in [
            (0..0, 1, 6, 1),
            (0..(1_u64 << 32) + 1, 1, 6, 1),
            (0..1, 0, 6, 1),
            (0..1, 5, 6, 1),
            (0..1, (1 << 26) - 1, 6, 1),
            (0..1, 1, 16, 1),
            (0..1, 1, 17, 1),
            (0..1, 1, usize::MAX, 1),
            (0..1, 1, 6, 0),
            (0..1, 1, 6, 257),
        ] {
            assert!(matches!(
                GrindPlan::new(range, mask, offset, batch),
                Err(CudaError::LaunchGeometry)
            ));
        }
        assert!(GrindPlan::new(u64::from(u32::MAX)..1_u64 << 32, 1, 15, 256).is_ok());
    }

    // keep: (c) cursor bound accounts for partial final batches and worker exit claims
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixed valid search geometry")]
    fn grind_cursor_bound_includes_partial_batch_and_worker_exit_claims() {
        use super::GrindPlan;

        let end = 1_u64 << 32;
        for (range, batch, exhausted_cursor) in [
            (0..1, 7, 2_016),
            (13..14, 7, 2_029),
            (0..256, 256, 73_728),
            (end - 1..end, 256, end + 73_727),
            (0..end, 1, end + (1 << 18)),
            (0..end, 256, end + (1 << 26)),
        ] {
            let plan = GrindPlan::new(range.clone(), 1, 12, batch).unwrap();
            let checks = range.end - range.start;
            assert_eq!(plan.cursor_bound().unwrap(), exhausted_cursor);
            assert_eq!(
                plan.validate_reply([exhausted_cursor, range.end, checks]),
                Ok((None, checks))
            );
            assert_eq!(
                plan.validate_reply([exhausted_cursor + 1, range.end, checks]),
                Err(CudaError::LaunchGeometry)
            );
        }
    }
}
