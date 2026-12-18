//! The shape's PR14 port family and PR15 geometry.

use super::{KeccakPortError, KeccakPortShape, KeccakSegment};
use crate::bitz::bridge::ports::{PortGeometry as GatherGeometry, PortProvider};
use crate::stages::memory::read::RamPortPlan;
use crate::stages::reduce::ports::{
    FamilyLowering, PortError, PortFamily, PortGeometry, PortSegments, Selector, WordSource,
};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::Layout;

impl KeccakPortShape {
    pub fn gather_geometry(&self) -> GatherGeometry {
        let partition = self.partition();
        let ports = || partition.ports();
        let words = ports().map(|port| port.words).max().unwrap_or(1);
        GatherGeometry {
            provider: PortProvider::Keccak(partition),
            ports: ports().count(),
            words,
            lane_bits: words.next_power_of_two().ilog2() as usize,
            records: self.record_bits(),
        }
    }

    /// The family’s virtual port words, committed increment and pointers.
    pub fn port_family(
        &self,
        lowering: FamilyLowering,
        ram: Layout,
    ) -> Result<PortFamily, KeccakPortError> {
        let first = |segment| {
            self.first_segment(segment)
                .ok_or(PortError::Geometry("missing Keccak segment"))
        };
        let (writer, _) = self
            .partition()
            .writer()
            .ok_or(PortError::Geometry("Keccak partition needs a writer"))?;
        let segments = PortSegments {
            words: self
                .word_segments(KeccakSegment::Increment)
                .map(|piece| (WordSource::Increment(writer), piece))
                .collect(),
            flags: Some(first(KeccakSegment::Flags)?),
            cycle: self.cycle.segments(first(KeccakSegment::Cycle)?),
            bases: (0..lowering.ports())
                .map(|port| Ok(self.base.segments(first(KeccakSegment::Base(port))?)))
                .collect::<Result<_, PortError>>()?,
        };
        let ports = lowering.ports();
        Ok(PortFamily::new(
            lowering,
            self.record_bits(),
            Selector::Flags,
            self.cycle_layout().clone(),
            vec![self.base_layout().clone(); ports],
            ram,
            segments,
        )?)
    }

    /// `family` with one rectangle per allocator entry, each of its exponent's size.
    pub fn port_geometry(
        &self,
        family: PortFamily,
        rects: &[Rect],
    ) -> Result<PortGeometry, KeccakPortError> {
        let exponents = self.exponents();
        if rects.len() != exponents.len() {
            return Err(KeccakPortError::RectCount {
                expected: exponents.len(),
                actual: rects.len(),
            });
        }
        for (segment, (rect, &exponent)) in rects.iter().zip(&exponents).enumerate() {
            if rect.log_columns.checked_add(rect.log_rows) != Some(exponent) {
                return Err(KeccakPortError::RectSize { segment });
            }
        }
        Ok(PortGeometry {
            id: RamPortPlan::keccak_family(self.partition()),
            family,
            rects: rects.to_vec(),
        })
    }
}
