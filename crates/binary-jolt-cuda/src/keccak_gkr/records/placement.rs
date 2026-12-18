//! K's contribution to the placed trace. The compact headers, S12 and Z
//! increments stay authoritative for the later reduction.

use super::{Chain, KeccakGkrError, Plan, Records, Stage};
use binary_jolt_arith::{family::segments::Rect, keccak::KeccakPartition};
use binary_jolt_verifier::chains::Chains;
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortShape;
use binary_jolt_verifier::stages::reduce::ports::PortGeometry;
use binary_jolt_verifier::statement::FamilyDescriptor;
use std::rc::Rc;

#[cfg(all(test, feature = "test-utils"))]
mod tests;
#[cfg(all(test, feature = "test-utils"))]
pub(crate) use tests::{routes, Fixture};

const BAD: KeccakGkrError = KeccakGkrError::Order("invalid Keccak PR14 placement");
const SEGMENTS: usize = 128;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
struct Segment {
    row: u32,
    column: u32,
    first: u32,
    log_columns: u8,
    local_bits: u8,
    kind: u8,
    corner: u8,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Projection {
    records: Records,
    table: u64,
    status: u64,
    layout: Placement,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
struct Placement {
    count: u32,
    cycle: [u8; 32],
    base: [u8; 32],
    segments: [Segment; SEGMENTS],
}

const _: () = assert!(size_of::<Projection>() == 3632);

fn validate_rect(
    rect: Rect,
    exponent: u32,
    rows: u64,
    occupied: &[Rect],
) -> Result<(), KeccakGkrError> {
    if !PortGeometry::aligned(&rect)
        || rect.log_rows > 32
        || rect.log_columns + rect.log_rows != exponent
        || rect.checked_end().is_none_or(|(_, top)| top > rows)
        || occupied.iter().any(|r| rect.intersects(r) != Some(false))
    {
        return Err(BAD);
    }
    Ok(())
}

/// Only a verifier descriptor can fix the order of equal-sized PR14 spans.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Declaration {
    rects: [Vec<Rect>; 2],
    layout: Rc<Placement>,
    table: u64,
    rows: u64,
}

impl Declaration {
    pub(super) fn range(&self) -> (u64, usize) {
        (self.table, self.rows as usize * 32)
    }

    pub(super) fn matches(&self, part: usize, rects: &[Rect]) -> bool {
        self.rects[part] == rects
    }

    fn lower<'a>(
        ports: impl Iterator<Item = (&'a KeccakPortShape, &'a [Rect])>,
        bits: [u32; 2],
        table: u64,
        rows: u64,
    ) -> Result<Self, KeccakGkrError> {
        let mut job = Placement {
            count: 0,
            cycle: [0; 32],
            base: [0; 32],
            segments: [Segment::default(); SEGMENTS],
        };
        let mut rects = [Vec::new(), Vec::new()];
        let mut occupied = Vec::new();
        let mut ports = ports;
        for part in KeccakPartition::ALL {
            let p = part.index();
            let bits = bits[p];
            if bits == 0 {
                continue;
            }
            let (shape, spans) = ports.next().ok_or(BAD)?;
            // The record stage addresses each column with a single full rank span.
            if shape.partition() != part
                || shape.record_bits() != bits as usize
                || !shape.capacity().is_power_of_two()
            {
                return Err(BAD);
            }
            rects[p] = spans.to_vec();
            for (out, chunk) in job.cycle.iter_mut().zip(shape.cycle_layout().chunks()) {
                *out = chunk.bits.len() as u8;
            }
            for (out, &width) in job.base.iter_mut().zip(shape.base_widths()) {
                *out = width as u8;
            }
            let mut entries = spans.iter();
            for segment in shape.segments() {
                let mut first = 0;
                for exponent in shape.segment_exponents(segment) {
                    let &rect = entries.next().ok_or(BAD)?;
                    validate_rect(rect, exponent, rows, &occupied)?;
                    let local_bits = exponent - bits;
                    let slot = job.segments.get_mut(occupied.len()).ok_or(BAD)?;
                    *slot = Segment {
                        row: rect.row as u32,
                        column: rect.column as u32,
                        first,
                        log_columns: rect.log_columns as u8,
                        local_bits: local_bits as u8,
                        kind: segment.index().ok_or(BAD)? as u8,
                        corner: p as u8,
                    };
                    occupied.push(rect);
                    first += 1 << local_bits;
                }
            }
            if entries.next().is_some() {
                return Err(BAD);
            }
        }
        job.count = occupied.len() as u32;
        if ports.next().is_some() {
            return Err(BAD);
        }
        Ok(Self {
            layout: Rc::new(job),
            rects,
            table,
            rows,
        })
    }
}

impl Plan {
    /// Bind the exact verifier placement before the proof allocation is leased.
    pub fn with_placement(
        mut self,
        families: &FamilyDescriptor,
        table: u64,
    ) -> Result<Self, KeccakGkrError> {
        if families.has_bigint_records() {
            // Live X supplies the arithmetic in CheckedInputs::chains. A provisional
            // cut with no finalized schedule cannot authorize a standalone proof.
            let arithmetic = families
                .record_arithmetic(None)
                .ok_or(KeccakGkrError::BridgeUnavailable)?;
            let chains = Chains::of_families(Some(&arithmetic.plan().schedule.levels), families)
                .map_err(|_| BAD)?;
            if chains.has_shared_ticks() || self.native.ticked != 0 {
                return Err(KeccakGkrError::BridgeUnavailable);
            }
        }
        let history = self.expected_history.as_ref().ok_or(BAD)?;
        let rows = 1u64
            .checked_shl(families.placement().log_rows() as u32)
            .ok_or(BAD)?;
        if self.placement.is_some()
            || families.layout() != &self.layout
            || families.log_T() != history.log_t as usize
            || families.digest(history.suite) != history.descriptor
            || rows > 1u64 << 32
            || table == 0
            || !table.is_multiple_of(8)
            || table.checked_add(32 * rows).is_none()
        {
            return Err(BAD);
        }
        self.placement = Some(Declaration::lower(
            families
                .keccak_ports()
                .iter()
                .map(|f| (&f.shape, f.rects.as_slice())),
            self.bits,
            table,
            rows,
        )?);
        Ok(self)
    }
}

impl Chain<'_> {
    /// Capture the committed rows once, after projection and before seed.
    ///
    /// # Safety
    /// Retain the bound table and history on the original stream through the
    /// final read. Co-resident writers must preserve their neighbours' bits.
    pub unsafe fn place(&self, stream: u64) -> Result<(), KeccakGkrError> {
        self.require(Stage::Projected, stream)?;
        let d = self.plan.placement.as_ref().ok_or(BAD)?;
        let projection = Projection {
            records: self.records,
            status: self.status(),
            table: d.table,
            layout: *d.layout,
        };
        match stream {
            #[cfg(feature = "test-utils")]
            0 => {
                // SAFETY: project_host is the only producer of a projected chain on stream zero.
                unsafe { bjk_place_records_host(&raw const projection) };
                Ok(())
            }
            #[cfg(feature = "cuda")]
            1.. => {
                // SAFETY: the caller retains the checked ranges on the producing stream.
                unsafe { projection.enqueue(stream) }
            }
            #[cfg(not(all(feature = "cuda", feature = "test-utils")))]
            _ => Err(BAD),
        }
    }
}

impl Projection {
    /// # Safety
    /// Stage A must retain all source ranges and the checked placement through
    /// stream completion. Run after checkpoint validation and before seed,
    /// or after restoration. The table and status must be initialized.
    #[cfg(feature = "cuda")]
    unsafe fn enqueue(&self, stream: u64) -> Result<(), KeccakGkrError> {
        // SAFETY: the caller retains the device allocations through completion.
        // The launch copies the checked projection by value.
        let status = unsafe { bjk_place_records_cuda(stream, self) };
        if status == 0 {
            Ok(())
        } else {
            Err(KeccakGkrError::Driver {
                operation: "Keccak placement",
                status,
            })
        }
    }
}

// SAFETY: the C++ launch takes the repr(C) by pointer for the duration of the call.
unsafe extern "C" {
    #[cfg(feature = "test-utils")]
    fn bjk_place_records_host(job: *const Projection);
    #[cfg(feature = "cuda")]
    fn bjk_place_records_cuda(stream: u64, job: *const Projection) -> i32;
}
