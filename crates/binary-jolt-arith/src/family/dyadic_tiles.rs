use super::capacity::{ranges, CapacityError};
use crate::integer::MOpcode;
use crate::TraceExponent;
use std::cmp::Reverse;
#[cfg(test)]
use std::ops::Range;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum TileError {
    #[error("{classes} classes for {counts} counts")]
    Shape { classes: usize, counts: usize },
    #[error("live counts exceed the trace capacity 2^{log_t}")]
    Capacity { log_t: u8 },
}

/// Maps an aligned run of class-local record ranks to shared record ranks:
/// local rank `local_start + j` is shared rank `global_start + j` for `j < 2^log_size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DyadicTile<Id> {
    pub class_id: Id,
    pub local_start: u64,
    pub global_start: u64,
    pub log_size: u32,
}

impl DyadicTile<MOpcode> {
    /// Canonical live M tiles inside the supplied row cube.
    pub fn rv64m(rows: TraceExponent, counts: &[u64; MOpcode::ALL.len()]) -> Option<Vec<Self>> {
        DyadicTiledTable::rv64m(rows, counts)
            .ok()
            .map(|table| table.tiles)
    }
}

/// Class-local record ranks tiled into one shared rank domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DyadicTiledTable<Id> {
    tiles: Vec<DyadicTile<Id>>,
    live: u64,
    log_capacity: u32,
}

impl<Id: Copy> DyadicTiledTable<Id> {
    /// Tiles class `order[i]`'s ranks `[0, counts[i])` by the binary digits of
    /// the count. Tiles sort by descending size, stably in `order`, and take
    /// consecutive global starts from zero, which keeps every start aligned.
    /// `order` names distinct classes.
    pub fn from_counts(order: &[Id], counts: &[u32]) -> Result<Self, TileError> {
        if order.len() != counts.len() {
            return Err(TileError::Shape {
                classes: order.len(),
                counts: counts.len(),
            });
        }
        Ok(Self::tile(order, counts, Vec::new()))
    }

    fn tile(order: &[Id], counts: &[u32], mut tiles: Vec<DyadicTile<Id>>) -> Self {
        tiles.clear();
        tiles.reserve(counts.iter().map(|c| c.count_ones() as usize).sum());
        for (&class_id, &count) in order.iter().zip(counts) {
            for (local_start, log_size) in ranges(u64::from(count)) {
                tiles.push(DyadicTile {
                    class_id,
                    local_start,
                    global_start: 0,
                    log_size,
                });
            }
        }
        tiles.sort_by_key(|tile| Reverse(tile.log_size));
        let mut live = 0;
        for tile in &mut tiles {
            tile.global_start = live;
            live += 1u64 << tile.log_size;
        }
        Self {
            tiles,
            live,
            log_capacity: live.max(1).next_power_of_two().ilog2(),
        }
    }

    pub fn tiles(&self) -> &[DyadicTile<Id>] {
        &self.tiles
    }

    /// The total count: the tiles cover the shared ranks `[0, live)`.
    pub fn live(&self) -> u64 {
        self.live
    }

    /// The record exponent for segment sizing, absent when the family is empty.
    pub fn active_log_capacity(&self) -> Option<u32> {
        (self.live != 0).then_some(self.log_capacity)
    }

    #[cfg(test)]
    fn inactive_tail(&self) -> Range<u64> {
        self.live..(1u64 << self.log_capacity)
    }
}

impl DyadicTiledTable<MOpcode> {
    /// The placement has checked the new counts against the original capacities.
    pub(crate) fn rebind(&mut self, counts: &[u32; MOpcode::ALL.len()]) {
        *self = Self::tile(&MOpcode::ALL, counts, std::mem::take(&mut self.tiles));
    }

    pub fn tiles_for(&self, op: MOpcode) -> impl Iterator<Item = &DyadicTile<MOpcode>> + Clone {
        self.tiles().iter().filter(move |t| t.class_id == op)
    }

    /// Intersect an aligned class-local P1 window with live tiles. Both operands
    /// are dyadic, so each nonempty intersection is the smaller operand.
    pub fn window(
        &self,
        op: MOpcode,
        start: u64,
        log_size: u32,
    ) -> Result<impl Iterator<Item = DyadicTile<MOpcode>> + '_, CapacityError> {
        let width = 1u64
            .checked_shl(log_size)
            .ok_or(CapacityError::InvalidGeometry)?;
        if start & (width - 1) != 0 {
            return Err(CapacityError::InvalidGeometry);
        }
        Ok(self.tiles_for(op).filter_map(move |tile| {
            let first = start.max(tile.local_start);
            let offset = first - tile.local_start;
            (first - start < width && offset < 1 << tile.log_size).then(|| DyadicTile {
                class_id: op,
                local_start: first,
                global_start: tile.global_start + offset,
                log_size: log_size.min(tile.log_size),
            })
        }))
    }

    /// The M tiles in opcode order, refused when the counts exceed `2^log_t`.
    pub fn rv64m(
        log_t: TraceExponent,
        counts: &[u64; MOpcode::ALL.len()],
    ) -> Result<Self, TileError> {
        let capacity = TileError::Capacity { log_t: log_t.get() };
        let mut narrow = [0; MOpcode::ALL.len()];
        for (narrow, &count) in narrow.iter_mut().zip(counts) {
            *narrow = u32::try_from(count).map_err(|_| capacity)?;
        }
        let table = Self::from_counts(&MOpcode::ALL, &narrow)?;
        if table.live > 1u64 << log_t.get() {
            return Err(capacity);
        }
        Ok(table)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests assert admitted tile tables")]
mod tests;
