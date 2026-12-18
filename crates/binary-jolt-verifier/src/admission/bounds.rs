//! Allocation and work ceilings for the restricted Natural, balanced RV64IM
//! registration, including rejected encodings. Numeric caps also apply to
//! experimental plans; this module does not certify their other templates.
//!
//! These are resource bounds, not phase or hash-query certificates. Work is in
//! loop/operand visits (a field operation or inversion is one operand visit),
//! rather than CPU instructions. The owners named below determine the loops.

use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::Configuration;
use thiserror::Error;

use super::wire_bound::{FrontEndNonceInventory, WireBoundError};
use crate::grinding::PhaseTable;
use crate::stages::link::keccak_port::{KeccakPortShape, KeccakSegment};
use crate::stages::reduce::ports::FamilyLowering;
use crate::statement::FamilyDescriptor;

/// Member ceiling for a committed Single. Public scalar tiles leave four members spare.
pub const MAX_FRONTEND_MEMBERS: usize = 144;
pub const MAX_FRONTEND_ELEMENTS: usize = 1 << 16;
/// The staged schedule includes both the phase table and the native Keccak shard.
pub const MAX_FRONTEND_NONCE_BYTES: u64 = FrontEndNonceInventory::MAX_WIRE_BYTES;
pub const MAX_ROUTE_ENTRIES_PER_ROUTER: usize = 1 << 20;
pub const MAX_POINTER_READ_ENTRIES: u128 = 1 << 20;
pub const MAX_COMPILATION_TILES: u128 = 1 << 16;
pub const MAX_COMPILATION_COEFFICIENT_ENTRIES: u128 = 1 << 24;
pub const MAX_PUBLIC_IO_WORDS: u128 = 1 << 22;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ResourceError {
    #[error("planned proof resource arithmetic overflow")]
    Overflow,
    #[error("planned proof exceeds the {0} resource ceiling")]
    Cap(&'static str),
    #[error(transparent)]
    WireBound(#[from] WireBoundError),
}

fn add(a: u128, b: u128) -> Result<u128, ResourceError> {
    a.checked_add(b).ok_or(ResourceError::Overflow)
}

fn mul(a: u128, b: u128) -> Result<u128, ResourceError> {
    a.checked_mul(b).ok_or(ResourceError::Overflow)
}

fn cube(bits: usize) -> Result<u128, ResourceError> {
    1_u128
        .checked_shl(u32::try_from(bits).map_err(|_| ResourceError::Overflow)?)
        .ok_or(ResourceError::Overflow)
}

fn cap(value: u128, ceiling: u128, name: &'static str) -> Result<(), ResourceError> {
    if value > ceiling {
        Err(ResourceError::Cap(name))
    } else {
        Ok(())
    }
}

/// Field elements and interleaved nonce words in the admitted frontend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrontendWireBound {
    pub elements: usize,
    pub members: usize,
    pub member_round_slots: usize,
    pub nonce_bytes: u64,
    pub bytes: u64,
}

impl FrontendWireBound {
    pub(crate) fn new(
        elements: usize,
        members: usize,
        member_round_slots: usize,
        plan: &PhaseTable,
    ) -> Result<Self, ResourceError> {
        cap(
            elements as u128,
            MAX_FRONTEND_ELEMENTS as u128,
            "frontend elements",
        )?;
        let nonce_bytes = u64::try_from(FrontEndNonceInventory::from_plan(plan)?.wire_bytes)
            .map_err(|_| ResourceError::Overflow)?;
        cap(
            u128::from(nonce_bytes),
            u128::from(MAX_FRONTEND_NONCE_BYTES),
            "frontend nonces",
        )?;
        let bytes = u64::try_from(add(mul(elements as u128, 16)?, u128::from(nonce_bytes))?)
            .map_err(|_| ResourceError::Overflow)?;
        Ok(Self {
            elements,
            members,
            member_round_slots,
            nonce_bytes,
            bytes,
        })
    }

    /// Adds canonical native extension nonces after their field elements have been charged by `new`.
    pub(crate) fn with_native_nonce_bytes(mut self, extra: u64) -> Result<Self, ResourceError> {
        self.nonce_bytes = self
            .nonce_bytes
            .checked_add(extra)
            .ok_or(ResourceError::Overflow)?;
        cap(
            u128::from(self.nonce_bytes),
            u128::from(MAX_FRONTEND_NONCE_BYTES),
            "frontend nonces",
        )?;
        self.bytes = self
            .bytes
            .checked_add(extra)
            .ok_or(ResourceError::Overflow)?;
        Ok(self)
    }

    /// Used before a derived field-vector count reaches either multiplication
    /// or allocation, including Cursor::elements on an incomplete encoding.
    pub(crate) fn element_bytes(elements: usize) -> Result<usize, ResourceError> {
        cap(
            elements as u128,
            MAX_FRONTEND_ELEMENTS as u128,
            "frontend elements",
        )?;
        elements.checked_mul(16).ok_or(ResourceError::Overflow)
    }
}

/// Pre-expansion checks for pointer tables and reads. Plan::coefficient_entries
/// owns the full (including implicit zero) digit-table count. AffinePointer
/// constructs d digit reads and 2d+2 certificate reads, with full-table scratch
/// in `only`; doubling below covers both retained and temporary entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompilationBound {
    pub tiles: u128,
    pub coefficient_entries: u128,
    pub pointer_read_entries: u128,
}

impl CompilationBound {
    /// Bounds staged pointer compilation from the actual P7/native/binary geometry.
    /// Binary and Keccak counts come from their feature owners; P7 uses full
    /// affine indicator tables and retained plus scratch certificate arrays.
    pub(crate) fn staged(families: &FamilyDescriptor) -> Result<Self, ResourceError> {
        let mut bound = Self {
            tiles: families.placement().rects().len() as u128,
            coefficient_entries: 0,
            pointer_read_entries: 0,
        };
        for chunks in [families.layout().bytecode_ra(), families.layout().ram_ra()] {
            for chunk in chunks {
                bound.coefficient_entries =
                    add(bound.coefficient_entries, cube(usize::from(chunk.bits()))?)?;
            }
        }
        if let Some(pointer) = families
            .integer_placement()
            .and_then(RecordPlacement::pointer)
        {
            bound.add_pointer(pointer.widths().iter().map(|&width| width as usize), 1)?;
        }
        for shape in
            crate::stages::link::binary::shapes(families).map_err(|_| ResourceError::Overflow)?
        {
            let (coefficients, reads) = shape.pointer_expansion_entries();
            bound.coefficient_entries = add(bound.coefficient_entries, coefficients)?;
            bound.pointer_read_entries = add(bound.pointer_read_entries, reads)?;
        }
        bound.add_keccak_port(families)?;
        cap(bound.tiles, MAX_COMPILATION_TILES, "tiles")?;
        cap(
            bound.coefficient_entries,
            MAX_COMPILATION_COEFFICIENT_ENTRIES,
            "coefficient entries",
        )?;
        cap(
            bound.pointer_read_entries,
            MAX_POINTER_READ_ENTRIES,
            "pointer read entries",
        )?;
        Ok(bound)
    }

    fn add_keccak_port(&mut self, families: &FamilyDescriptor) -> Result<(), ResourceError> {
        use crate::stages::memory::read::ports::RamPortPlan;
        if families.keccak_ports().is_empty() {
            return Ok(());
        }
        let (plan, _, _) = families
            .key_port_plan(None)
            .map_err(|_| ResourceError::Overflow)?;
        for placed in families.keccak_ports() {
            let shape = &placed.shape;
            let id = RamPortPlan::keccak_family(shape.partition());
            let planned = plan
                .families()
                .iter()
                .find(|planned| planned.id == id)
                .ok_or(ResourceError::Overflow)?;
            self.add_keccak_partition(shape, &planned.lowering, families.layout().configuration())?;
        }
        Ok(())
    }

    fn add_keccak_partition(
        &mut self,
        shape: &KeccakPortShape,
        lowering: &FamilyLowering,
        configuration: Configuration,
    ) -> Result<(), ResourceError> {
        let cycle = shape.cycle_layout();
        let base = shape.base_layout();
        let cycle_columns = cycle.aux_columns() as u128;
        let cycle_chunks = cycle.chunks().len() as u128;
        let padding = shape.segment_exponents(KeccakSegment::Cycle).len() as u128;
        // The early link keeps the factor, its certificate copy and mirrors,
        // then copies direct and mirrored reads and compiles each padding block.
        let early = add(add(mul(5, cycle_chunks)?, padding)?, 3)?;
        // The late batch compiles read and value factors, and may also compile
        // the class-link point for a mixed key. Only read and value reach the endpoint.
        let late_cycle = if configuration.xbigint() { 5 } else { 4 };
        let mut reads = mul(
            add(early, add(mul(late_cycle, cycle_chunks)?, 2)?)?,
            cycle_columns,
        )?;
        let widths = cycle
            .chunks()
            .iter()
            .chain((0..lowering.ports()).flat_map(|_| base.chunks()));
        let coefficients = widths
            .map(|chunk| cube(chunk.bits.len()))
            .try_fold(0, |sum, entries| add(sum, entries?))?;
        for port in 0..lowering.ports() {
            let columns = base.aux_columns() as u128;
            let chunks = base.chunks().len() as u128;
            let lane_bits = lowering.capacity(port).trailing_zeros() as usize;
            // A shifted head keeps up to four reads per chunk. It has one
            // incoming state at the first chunk and one outgoing state at the last.
            let head = if lane_bits != 0 && chunks > 1 {
                mul(4, chunks - 1)?
            } else {
                chunks
            };
            let direct = (base.chunks().iter())
                .filter(|chunk| chunk.bits.start < lane_bits)
                .count() as u128;
            let words = lowering.port_words(port).len() as u128;
            let address = if words == 0 { 0 } else { 4 };
            let scalars = mul(add(mul(2, words)?, address)?, chunks)?;
            // Retain the head twice for the certificate, plus direct
            // replacements, mirrors and padding. Endpoint weights can copy
            // each read once, with three full vectors for construction scratch.
            let certificate = add(add(direct, chunks)?, 1)?;
            let port_reads = add(add(head, certificate)?, scalars)?;
            reads = add(
                reads,
                mul(add(add(head, mul(2, port_reads)?)?, 3)?, columns)?,
            )?;
        }
        self.coefficient_entries = add(self.coefficient_entries, coefficients)?;
        self.pointer_read_entries = add(self.pointer_read_entries, reads)?;
        Ok(())
    }

    fn add_pointer(
        &mut self,
        mut widths: impl Iterator<Item = usize> + Clone,
        copies: usize,
    ) -> Result<(), ResourceError> {
        let count = widths.clone().count() as u128;
        let entries = widths.try_fold(0, |sum, width| add(sum, cube(width)?))?;
        let entries = mul(entries, copies as u128)?;
        self.coefficient_entries = add(self.coefficient_entries, entries)?;
        self.pointer_read_entries = add(
            self.pointer_read_entries,
            mul(mul(2, add(mul(3, count)?, 2)?)?, entries)?,
        )?;
        Ok(())
    }
}

/// Trusted program and public input dimensions, checked before PublicIoMemory,
/// PublicInitialRam, descriptor expansion, or public equality-table allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextBound {
    pub bytecode_rows: u128,
    pub image_words: u128,
    pub io_words: u128,
    pub ram_words: u128,
}

impl ContextBound {
    /// Bounds the public input and output allocation, including its control words.
    pub fn io_words(inputs: usize, outputs: usize, ram_words: u128) -> Result<u128, ResourceError> {
        let io_words = add(
            add((inputs as u128).div_ceil(8), (outputs as u128).div_ceil(8))?,
            2,
        )?;
        cap(
            io_words,
            ram_words.min(MAX_PUBLIC_IO_WORDS),
            "public I/O words",
        )?;
        Ok(io_words)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "resource boundary fixtures have valid schedules"
)]
mod tests {
    use super::*;

    // keep: (e) rejects oversized frontend element and public I/O counts
    #[test]
    fn frontend_and_public_io_caps_reject_one_over() {
        let plan = PhaseTable::new(20, 20, 20, None).unwrap();
        assert!(FrontendWireBound::new(MAX_FRONTEND_ELEMENTS, 1, 64, &plan).is_ok());
        assert_eq!(
            FrontendWireBound::new(MAX_FRONTEND_ELEMENTS + 1, 1, 64, &plan),
            Err(ResourceError::Cap("frontend elements"))
        );
        let input_bytes = usize::try_from((MAX_PUBLIC_IO_WORDS - 2) * 8).unwrap();
        assert_eq!(
            ContextBound::io_words(input_bytes, 0, 1 << 32).unwrap(),
            MAX_PUBLIC_IO_WORDS
        );
        assert_eq!(
            ContextBound::io_words(input_bytes + 1, 0, 1 << 32),
            Err(ResourceError::Cap("public I/O words"))
        );
        assert_eq!(
            ContextBound::io_words(241, 0, 32),
            Err(ResourceError::Cap("public I/O words"))
        );
    }
}
