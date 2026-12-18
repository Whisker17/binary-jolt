//! Logical-bit sumcheck over the same resident records as the Fq zerocheck.

#[cfg(all(test, feature = "test-utils"))]
mod bigint;
#[cfg_attr(
    not(feature = "cuda"),
    expect(dead_code, reason = "host planning uses the table declarations")
)]
pub(crate) mod folded;
pub(crate) mod launch;

use crate::bitz::compact::{CompactError, CompactLayout};
use binary_jolt_kernels::round::query::QueryRectangle;
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use thiserror::Error;

const TILE_ROWS: u64 = 256;
const MAX_TILES: u64 = 32;
const MAX_ROUND_PACKETS: u64 = 4095;
const REPLY_WORDS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum QueryCapabilityError {
    #[error("the layout cannot be expressed by the compact rectangle descriptors")]
    Layout,
    #[error("the rectangle workspace or grid exceeds the device address space")]
    Workspace,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct QueryGeometry {
    classes: usize,
    rectangles: usize,
    log_slots: usize,
    log_bits: usize,
    pub(crate) tiles: usize,
    columns: usize,
    max_width: usize,
    coordinates: usize,
    class_weights: usize,
    bank: usize,
    workspace: usize,
    wide_metadata: usize,
}

impl QueryGeometry {
    pub(crate) fn plan(
        layout: &IntegerLayout,
        compact: &CompactLayout,
    ) -> Result<Self, QueryCapabilityError> {
        let bad = QueryCapabilityError::Workspace;
        let log_bits = layout.log_bits();
        let log_slots = layout.log_slots();
        let classes = compact.blocks().len();
        let rectangles = compact.rectangles.len();
        if classes == 0 || rectangles == 0 || log_bits >= 63 || log_slots > log_bits {
            return Err(QueryCapabilityError::Layout);
        }
        let mut columns = 0u64;
        let mut max_width = 0;
        let mut bank = 0u64;
        for rect in &compact.rectangles {
            let block = compact
                .block(rect.block)
                .ok_or(QueryCapabilityError::Layout)?;
            let piece =
                QueryRectangle::new(rect.log_width, rect.log_size, rect.offset, block.records)
                    .ok_or(QueryCapabilityError::Layout)?;
            max_width = max_width.max(piece.width());
            columns = columns.checked_add(piece.width()).ok_or(bad)?;
            bank = bank
                .checked_add(piece.bank_words().ok_or(bad)?)
                .ok_or(bad)?;
        }
        let mut class_weights = 0u64;
        let mut live_max = 0;
        for block in compact.blocks() {
            live_max = live_max.max(block.records);
            class_weights = class_weights
                .checked_add(block.records.checked_add(2).ok_or(bad)?)
                .ok_or(bad)?;
        }
        let max_tiles = MAX_TILES.min((MAX_ROUND_PACKETS / rectangles as u64).max(1));
        let max_pow2 = 1u64 << max_tiles.ilog2();
        let tiles = live_max
            .div_ceil(TILE_ROWS)
            .clamp(1, max_pow2)
            .next_power_of_two()
            .min(max_pow2);
        let column_tiles = columns
            .checked_mul(tiles)
            .filter(|&count| i32::try_from(count).is_ok())
            .ok_or(bad)?;
        let round_tiles = (rectangles as u64)
            .checked_mul(tiles)
            .and_then(|count| count.checked_add(1))
            .filter(|&count| i32::try_from(count).is_ok())
            .ok_or(bad)?;
        let words = |n| {
            let n = usize::try_from(n).map_err(|_| bad)?;
            let _ = n
                .checked_mul(size_of::<u128>())
                .filter(|&bytes| isize::try_from(bytes).is_ok())
                .ok_or(bad)?;
            Ok::<_, QueryCapabilityError>(n)
        };
        let wide_metadata = if layout.is_bigint() {
            words(columns.checked_add(classes as u64).ok_or(bad)?)?
        } else {
            0
        };
        Ok(Self {
            classes,
            rectangles,
            log_slots,
            log_bits,
            tiles: tiles as usize,
            columns: columns as usize,
            max_width: max_width as usize,
            coordinates: log_slots + 3 * layout.equation_slots(),
            class_weights: words(class_weights)?,
            bank: words(bank)?,
            workspace: words(
                (log_bits as u64)
                    .checked_add(max_width)
                    .and_then(|projection| {
                        projection.checked_add(column_tiles.max(2 * round_tiles))
                    })
                    .ok_or(bad)?,
            )?,
            wide_metadata,
        })
    }

    pub(crate) fn workspace_bytes(
        layout: &IntegerLayout,
        compact: &CompactLayout,
    ) -> Result<u64, CompactError> {
        let g = Self::plan(layout, compact).map_err(|_| CompactError::Shape)?;
        [
            g.coordinates,
            g.wide_metadata,
            g.class_weights,
            g.bank,
            g.workspace,
            REPLY_WORDS,
            1,
        ]
        .into_iter()
        .try_fold(0u64, |words, n| words.checked_add(n as u64))
        .and_then(|words| words.checked_mul(size_of::<u128>() as u64))
        .ok_or(CompactError::Overflow)
    }
}
