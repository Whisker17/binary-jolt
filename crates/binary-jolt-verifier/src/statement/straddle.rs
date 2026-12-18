use super::FamilyDescriptor;
use crate::error::ProofDecodeError;
use crate::stages::link::pointer::PointerLayout;
use crate::stages::reduce::ports::{straddle_family, PortGeometry, TileTable};
use binary_jolt_arith::family::capacity::RecordTable;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::straddle::{Family, Segment};
use binary_jolt_arith::{balanced_widths, FamilyKind, Layout};

pub(super) struct StraddlePlacement<'a> {
    pub family: Family,
    pub table: RecordTable,
    pub rects: &'a [Rect],
}

pub(crate) fn segments(
    bits: (usize, usize),
    family: Family,
) -> Result<Vec<Segment>, ProofDecodeError> {
    let (cycle, base) = digit_widths(bits)?;
    Ok(family.segments(&cycle, &base).collect())
}

fn digit_widths(bits: (usize, usize)) -> Result<(Vec<u8>, Vec<u8>), ProofDecodeError> {
    let widths =
        |bits: usize| balanced_widths(bits, bits.div_ceil(4)).ok_or(ProofDecodeError::ProofShape);
    Ok((widths(bits.0)?, widths(bits.1)?))
}

impl FamilyDescriptor {
    pub fn has_straddle_load(&self) -> bool {
        let [load, _] = self.straddle_records();
        load.is_some()
    }

    pub(super) fn straddle_table(&self, family: Family) -> Option<RecordTable> {
        let kind = family.kind();
        let capacity = if let Some(flags) = &self.partial_flags {
            flags.capacity(kind, 0)
        } else if let Some(records) = self.declarations.as_deref() {
            records.family_capacity(FamilyKind::from_code(kind)?)
        } else {
            self.flags().ok()?.capacity(kind, 0)
        };
        RecordTable::new(u32::try_from(capacity).ok()?).ok()
    }

    pub fn straddle_tables(&self) -> [Option<RecordTable>; 2] {
        Family::ALL.map(|family| self.straddle_table(family))
    }

    /// The occupied Zicclsm domains in key order, as record exponents.
    pub fn straddle_records(&self) -> [Option<usize>; 2] {
        self.straddle_tables()
            .map(|table| table.map(|t| t.log_records() as usize))
    }

    pub(super) fn straddle_rectangles(
        &self,
    ) -> Result<Vec<StraddlePlacement<'_>>, ProofDecodeError> {
        let keccak = self
            .keccak
            .iter()
            .map(|family| family.rects.len())
            .sum::<usize>();
        let offset = keccak
            + self
                .binary
                .iter()
                .map(|family| family.rects.len())
                .sum::<usize>();
        placed_straddles(
            (self.log_T(), self.layout.log_K_ram()),
            self.straddle_tables(),
            self.placement
                .rects()
                .get(offset..)
                .ok_or(ProofDecodeError::ProofShape)?,
        )
    }

    pub fn straddle_geometries(
        &self,
        layout: &Layout,
    ) -> Result<Vec<PortGeometry>, ProofDecodeError> {
        self.straddle_rectangles()?
            .into_iter()
            .map(
                |StraddlePlacement {
                     family,
                     table,
                     rects,
                 }| {
                    straddle_geometry(
                        family,
                        table.log_records() as usize,
                        self.log_T(),
                        layout,
                        rects.to_vec(),
                        TileTable::straddle(self.records()?.as_ref(), family)
                            .map_err(|_| ProofDecodeError::ProofShape)?,
                    )
                },
            )
            .collect()
    }
}

fn placed_straddles(
    bits: (usize, usize),
    tables: [Option<RecordTable>; 2],
    mut rects: &[Rect],
) -> Result<Vec<StraddlePlacement<'_>>, ProofDecodeError> {
    let mut placed = Vec::new();
    if tables == [None, None] {
        return Ok(placed);
    }
    let (cycle, base) = digit_widths(bits)?;
    for (family, table) in Family::ALL.into_iter().zip(tables) {
        let Some(table) = table else { continue };
        let count = family.segments(&cycle, &base).count() * table.piece_count(1);
        let (pieces, rest) = rects
            .split_at_checked(count)
            .ok_or(ProofDecodeError::ProofShape)?;
        placed.push(StraddlePlacement {
            family,
            table,
            rects: pieces,
        });
        rects = rest;
    }
    Ok(placed)
}

pub(crate) fn straddle_geometry(
    family: Family,
    records: usize,
    log_trace: usize,
    layout: &Layout,
    rects: Vec<Rect>,
    tiles: TileTable,
) -> Result<PortGeometry, ProofDecodeError> {
    let affine = |bits: usize| {
        PointerLayout::affine(bits, bits.div_ceil(4)).map_err(|_| ProofDecodeError::ProofShape)
    };
    Ok(PortGeometry {
        id: family.ram_port_id(),
        family: straddle_family(
            family,
            records,
            affine(log_trace)?,
            affine(layout.log_K_ram())?,
            layout,
            tiles,
        )
        .map_err(|_| ProofDecodeError::ProofShape)?,
        rects,
    })
}

// keep: (c) load and store retain every rank span at the boundary between families
#[cfg(test)]
#[test]
#[expect(clippy::unwrap_used, reason = "fixed valid layout and record tables")]
fn straddle_rectangles_follow_rank_spans() {
    use binary_jolt_arith::family::segments::Placement;

    let layout = Layout::new(8, 12, 0).unwrap();
    let bits = (12, layout.log_K_ram());
    let tables = [13, 511].map(|b| RecordTable::new(b).unwrap());
    let mut exponents = Vec::new();
    for (family, table) in Family::ALL.into_iter().zip(tables) {
        for segment in segments(bits, family).unwrap() {
            exponents.extend(segment.pieces(table).map(|(_, exponent)| exponent));
        }
    }
    let placement = Placement::new(&layout, bits.0, &exponents).unwrap();
    let placed = placed_straddles(bits, tables.map(Some), placement.rects()).unwrap();
    assert_eq!(placed.len(), 2);
    for (placed, table) in placed.into_iter().zip(tables) {
        let geometry = straddle_geometry(
            placed.family,
            placed.table.log_records() as usize,
            bits.0,
            &layout,
            placed.rects.to_vec(),
            TileTable::scalar_fixture(placed.family, table.ranks(), table.ranks()),
        )
        .unwrap();
        assert_eq!(geometry.capacity().unwrap(), u64::from(table.ranks()));
    }
    let (_, short) = placement.rects().split_last().unwrap();
    assert!(placed_straddles(bits, tables.map(Some), short).is_err());
}
