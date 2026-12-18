//! The placed Keccak port record table.

use super::*;
use crate::chains::Chains;
use crate::stages::link::keccak_port::link::{EarlyLink, LinkGeometry};
use crate::stages::link::keccak_port::{KeccakPortShape, KeccakSegment};
use crate::stages::router::cycles::ports::{PortLinkDraws, PortLinkValues};
use binary_jolt_arith::family::capacity::RecordTable;
use binary_jolt_arith::integer::placement::{PrefixEntry, PrefixSegment};
use binary_jolt_keccak::Shape;
use jolt_field::F128;

/// The port record table's rectangles, in [`KeccakPortShape::exponents`] order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakPortFamily {
    pub shape: KeccakPortShape,
    pub rects: Vec<Rect>,
}

impl KeccakPortFamily {
    /// The allocator exponents, one per rectangle.
    pub(crate) fn exponents(&self) -> Vec<u32> {
        self.shape.exponents()
    }

    pub(super) fn rects(&self) -> &[Rect] {
        &self.rects
    }

    /// Appends the allocator entries, leaving RAM base spans to the candidate layout.
    pub(super) fn append_prefix(&self, entries: &mut Vec<PrefixEntry>) {
        for segment in self.shape.segments() {
            if matches!(segment, KeccakSegment::Base(_)) {
                let entry = u32::try_from(self.shape.capacity())
                    .ok()
                    .and_then(|ranks| RecordTable::new(ranks).ok())
                    .map_or_else(
                        || PrefixEntry::PackedRam {
                            capacity_log: self.shape.record_bits() as u32,
                        },
                        PrefixEntry::PackedRamTable,
                    );
                entries.push(entry);
            } else {
                entries.extend(
                    self.shape
                        .segment_exponents(segment)
                        .into_iter()
                        .map(|exponent| {
                            PrefixEntry::Segment(PrefixSegment {
                                exponent,
                                packed_read: segment.packed_read(),
                            })
                        }),
                );
            }
        }
    }

    pub(super) fn place_selected<'a>(
        &mut self,
        log_T: usize,
        layout: &Layout,
        rects: &'a [Rect],
    ) -> Result<&'a [Rect], ProofDecodeError> {
        self.shape = KeccakPortShape::for_height(
            self.shape.partition(),
            self.shape.capacity(),
            log_T,
            layout,
        )
        .map_err(|_| ProofDecodeError::ProofShape)?;
        let exponents = self.exponents();
        let (placed, rest) = rects
            .split_at_checked(exponents.len())
            .ok_or(ProofDecodeError::ProofShape)?;
        if placed
            .iter()
            .zip(exponents)
            .any(|(rect, exponent)| rect.log_columns.checked_add(rect.log_rows) != Some(exponent))
        {
            return Err(ProofDecodeError::ProofShape);
        }
        self.rects.clear();
        self.rects.extend_from_slice(placed);
        Ok(rest)
    }
}

impl FamilyDescriptor {
    /// Placed Keccak tables in partition order.
    pub fn keccak_ports(&self) -> &[KeccakPortFamily] {
        &self.keccak
    }

    pub(crate) fn keccak_native_shape(&self) -> Result<Option<Shape>, ProofDecodeError> {
        let mut logs = [None; 2];
        for table in &self.keccak {
            let log = logs
                .get_mut(table.shape.partition().index())
                .ok_or(ProofDecodeError::ProofShape)?;
            if log.replace(table.shape.record_bits() as u8).is_some() {
                return Err(ProofDecodeError::ProofShape);
            }
        }
        Ok(Chains::of_exponents(None, logs)?.keccak_shape())
    }
}

impl<S: BitsCommitmentScheme> CheckedInputs<'_, S> {
    pub fn keccak_link_geometry(&self) -> Result<Vec<LinkGeometry>, ProofDecodeError> {
        self.families()
            .keccak_ports()
            .iter()
            .map(|placed| {
                let id = RamPortPlan::keccak_family(placed.shape.partition());
                let geometry = self
                    .port_families()
                    .families()
                    .iter()
                    .find(|geometry| geometry.id == id)
                    .ok_or(ProofDecodeError::ProofShape)?;
                placed
                    .shape
                    .link_geometry(geometry)
                    .map_err(|_| ProofDecodeError::ProofShape)
            })
            .collect()
    }

    pub fn keccak_port_link<'a>(
        &self,
        (draws, values): (&'a PortLinkDraws, &'a PortLinkValues),
        (r_bit, r_3): (&'a [F128], &'a [F128]),
    ) -> Result<Vec<EarlyLink<'a>>, ProofDecodeError> {
        self.families()
            .keccak_ports()
            .iter()
            .map(|placed| {
                let id = RamPortPlan::keccak_family(placed.shape.partition());
                let index = self
                    .port_links()
                    .flags
                    .iter()
                    .position(|link| link.family == id)
                    .ok_or(ProofDecodeError::ProofShape)?;
                let draw = draws.flags.get(index).ok_or(ProofDecodeError::ProofShape)?;
                let value = values
                    .flags
                    .get(index)
                    .ok_or(ProofDecodeError::ProofShape)?;
                Ok(EarlyLink {
                    draw,
                    z_link: value.z_link,
                    weights: &value.weights,
                    count: value.count,
                    r_bit,
                    r_3,
                })
            })
            .collect()
    }
}
