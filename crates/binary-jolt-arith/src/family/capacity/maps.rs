//! Map S fixes storage at placement. Map L changes on every count rebind.

use super::{check_capacity, spans, CapacityError, RecordEntries, RecordTable, RecordType};
use crate::family::dyadic_tiles::{DyadicTile, DyadicTiledTable};
use crate::integer::{AdviceLayout, MOpcode, UpperCells, UpperTile};
use crate::TraceExponent;
use binary_jolt_isa::BigintFlavour;
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reserved {
    trace: TraceExponent,
    capacities: Vec<(RecordType, u32)>,
    advice: Option<AdviceLayout>,
}

impl Reserved {
    /// The unpadded placement candidate. Requesting InWord still requires
    /// equal strides and equal rounded shared and upper capacities.
    pub fn new(
        entries: &RecordEntries,
        trace: TraceExponent,
        preferred: UpperCells,
    ) -> Result<Self, CapacityError> {
        let mut capacities = Vec::with_capacity(entries.iter().len());
        let mut bounds = [0; MOpcode::ALL.len()];
        for entry in entries {
            capacities.push((entry.ty(), entry.capacity()));
            if let RecordType::M(op) = entry.ty() {
                *bounds
                    .get_mut(op as usize)
                    .ok_or(CapacityError::InvalidGeometry)? = u64::from(entry.capacity());
            }
        }
        let advice = AdviceLayout::new(&bounds, preferred == UpperCells::InWord);
        if advice
            .as_ref()
            .is_some_and(|a| a.ranks() > trace.cycles() as u64)
        {
            return Err(CapacityError::InvalidGeometry);
        }
        Ok(Self {
            trace,
            capacities,
            advice,
        })
    }

    /// Placement compares this candidate with the original on the same layout.
    pub fn padded(&self) -> Self {
        let mut padded = self.clone();
        padded.advice = padded.advice.map(AdviceLayout::padded);
        padded
    }

    /// Physical shared size R. The virtual suffix starts at R.
    pub fn ranks(&self) -> u64 {
        self.advice.as_ref().map_or(0, AdviceLayout::ranks)
    }

    pub fn shared_spans(&self) -> impl Iterator<Item = u32> {
        spans(self.ranks())
    }

    pub fn log_records(&self) -> Option<u32> {
        Some(self.advice.as_ref()?.ranks().next_power_of_two().ilog2())
    }

    pub fn upper_cells(&self) -> Option<UpperCells> {
        self.advice.as_ref()?.upper_cells()
    }

    pub fn upper_spans(&self) -> impl Iterator<Item = u32> {
        spans(self.advice.as_ref().map_or(0, AdviceLayout::upper_ranks))
    }

    pub fn capacity(&self, ty: RecordType) -> Option<u32> {
        self.capacities
            .iter()
            .find_map(|&(t, b)| (t == ty).then_some(b))
    }

    /// Physical spans and the suffix of a class, partition or flag table.
    pub fn table(&self, ty: RecordType) -> Option<RecordTable> {
        RecordTable::new(self.capacity(ty)?).ok()
    }

    /// Local rounds for a class or port, including a present singleton.
    pub fn local_log(&self, ty: RecordType) -> Option<u32> {
        Some(self.table(ty)?.log_records())
    }

    pub fn bigint_rows(&self, flavour: BigintFlavour) -> Range<u64> {
        0..u64::from(self.capacity(RecordType::Bigint(flavour)).unwrap_or(0))
    }

    pub fn bind(&self, entries: &RecordEntries) -> Result<Live, CapacityError> {
        if self.capacities.len() != entries.iter().len() {
            return Err(CapacityError::ShapeMismatch);
        }
        let mut bigint = Vec::new();
        let mut counts = [0; MOpcode::ALL.len()];
        for (&(ty, capacity), entry) in self.capacities.iter().zip(entries) {
            if (ty, capacity) != (entry.ty(), entry.capacity()) {
                return Err(CapacityError::ShapeMismatch);
            }
            let Some(count) = entry.count() else { continue };
            check_capacity(capacity, count)?;
            match ty {
                RecordType::M(op) => {
                    *counts
                        .get_mut(op as usize)
                        .ok_or(CapacityError::InvalidGeometry)? = u64::from(count);
                }
                RecordType::Bigint(flavour) => bigint.push((flavour, count)),
                RecordType::GfMultiply(_)
                | RecordType::CarrylessMultiply(_)
                | RecordType::StraddleLoad(_)
                | RecordType::StraddleStore(_) => {}
                RecordType::Keccak(_) => return Err(CapacityError::CountKind),
            }
        }
        let table = DyadicTiledTable::rv64m(self.trace, &counts)
            .map_err(|_| CapacityError::InvalidGeometry)?;
        let mut upper = Vec::new();
        if let Some(layout) = &self.advice {
            layout.upper_tiles_into(table.tiles(), &mut upper);
        }
        let live = Live {
            table,
            upper,
            bigint,
        };
        #[cfg(debug_assertions)]
        live.check(self, &counts);
        Ok(live)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Live {
    table: DyadicTiledTable<MOpcode>,
    upper: Vec<UpperTile>,
    bigint: Vec<(BigintFlavour, u32)>,
}

impl Live {
    pub fn live(&self) -> u64 {
        self.table.live()
    }

    pub fn tiles(&self) -> &[DyadicTile<MOpcode>] {
        self.table.tiles()
    }

    pub fn tiles_for(&self, op: MOpcode) -> impl Iterator<Item = &DyadicTile<MOpcode>> + Clone {
        self.table.tiles_for(op)
    }

    pub fn upper_tiles(&self) -> &[UpperTile] {
        &self.upper
    }

    /// Returns None on narrow tiles, including holes in the InWord upper set.
    pub fn upper_rank(&self, shared: u64) -> Option<u64> {
        UpperTile::rank(&self.upper, shared)
    }

    pub fn bigint_prefix(&self, flavour: BigintFlavour) -> Range<u64> {
        0..self
            .bigint
            .iter()
            .find_map(|&(f, c)| (f == flavour).then_some(u64::from(c)))
            .unwrap_or(0)
    }

    /// Intersect an aligned class-local P1 window with live tiles. Both operands
    /// are dyadic, so each nonempty intersection is the smaller operand.
    pub fn window(
        &self,
        op: MOpcode,
        start: u64,
        log_size: u32,
    ) -> Result<impl Iterator<Item = DyadicTile<MOpcode>> + '_, CapacityError> {
        self.table.window(op, start, log_size)
    }

    #[cfg(debug_assertions)]
    fn check(&self, reserved: &Reserved, counts: &[u64; MOpcode::ALL.len()]) {
        fn contained(n: u64, start: u64, log: u32) -> bool {
            let mut base = 0;
            spans(n).any(|l| {
                let end = base + (1 << l);
                let inside = base <= start && start + (1 << log) <= end;
                base = end;
                inside
            })
        }
        debug_assert!(self.live() <= reserved.ranks());
        let mut next = 0;
        for tile in self.tiles() {
            debug_assert_eq!(tile.global_start, next);
            debug_assert!(contained(reserved.ranks(), next, tile.log_size));
            next += 1 << tile.log_size;
        }
        debug_assert_eq!(next, self.live());
        let mut wide = 0;
        for (op, &count) in MOpcode::ALL.into_iter().zip(counts) {
            debug_assert!(count <= u64::from(reserved.capacity(RecordType::M(op)).unwrap_or(0)));
            if reserved
                .advice
                .as_ref()
                .is_some_and(|a| op.class().hint_bits() > 1 << a.shared_log_stride())
            {
                wide += count;
            }
        }
        let mut end = 0;
        let mut size = 0u64;
        let storage = match reserved.upper_cells() {
            Some(UpperCells::Segment) => reserved
                .advice
                .as_ref()
                .map_or(0, AdviceLayout::upper_ranks),
            _ => reserved.ranks(),
        };
        for tile in self.upper_tiles() {
            debug_assert!(tile.upper_start >= end);
            debug_assert!(contained(storage, tile.upper_start, tile.log_size));
            end = tile.upper_start + (1 << tile.log_size);
            size += 1 << tile.log_size;
        }
        debug_assert_eq!(size, wide);
        for flavour in BigintFlavour::all() {
            debug_assert!(self.bigint_prefix(flavour).end <= reserved.bigint_rows(flavour).end);
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the worked examples have valid record geometry"
)]
mod tests;
