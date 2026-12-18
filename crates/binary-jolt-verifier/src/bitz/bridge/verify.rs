//! Shared helpers for BitZ bridge verification.

use super::claims::{SourceGather, SourceId, VirtualBitClaim};
use super::gather::SourceIndex;
pub use super::weights::MAX_TERMS;
use super::weights::{Omega, TableBits, TermBudget, COMPACT_TENSOR_LOG_LIMIT};
use super::{draw, failure};
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

/// The compact tensor codec's field count and encoded length, before the
/// verifier allocates its point and table.
pub(crate) struct CompactTensorSize {
    pub entries: usize,
    pub bytes: usize,
}

impl CompactTensorSize {
    pub(crate) fn new(bits: TableBits, low_log: usize, point_len: usize) -> Option<Self> {
        let low_log = u32::try_from(low_log).ok()?;
        let entries = bits.width().checked_mul(1usize.checked_shl(low_log)?)?;
        if entries > 1 << COMPACT_TENSOR_LOG_LIMIT
            || point_len.checked_add(low_log as usize)? >= usize::BITS as usize
        {
            return None;
        }
        // Coefficient, start, point length, bit kind and table length.
        let header = size_of::<u128>() + 4 * size_of::<u64>();
        let bytes = point_len
            .checked_add(entries)?
            .checked_mul(size_of::<u128>())?
            .checked_add(header)?;
        Some(Self { entries, bytes })
    }
}

/// Each claim contributes its target once and its coefficient to every
/// source it reads. Only the sum of the hosted members is asserted.
#[track_caller]
pub(super) fn register_claim<'a>(
    gathers: &mut [SourceGather],
    slots: &SourceIndex,
    terms: impl Iterator<Item = (SourceId, &'a Omega)>,
    value: F128,
    tiles: Option<(MOpcode, &RecordPlacement)>,
    lambda: F128,
) -> Result<(), VerifierError> {
    for (index, (source, omega)) in terms.enumerate() {
        let gather = gathers
            .get_mut(slots.slot(source)?)
            .ok_or_else(|| failure("missing source gather"))?;
        if let Some((opcode, placement)) = tiles {
            omega.add_on_tiles(opcode, placement, lambda, &mut gather.omega)?;
        } else {
            gather.omega.add_scaled(lambda, omega);
        }
        if index == 0 {
            gather.value += lambda * value;
        }
    }
    Ok(())
}

pub(super) fn combine_gathers<'a, T: FieldTranscript<F128>>(
    endpoints: impl Iterator<Item = (Option<MOpcode>, &'a VirtualBitClaim)>,
    placement: &RecordPlacement,
    budgets: &[(SourceId, TermBudget)],
    transcript: &mut T,
) -> Result<Vec<SourceGather>, VerifierError> {
    let mut gathers = SourceGather::allocate(budgets)?;
    let index = SourceIndex::new(gathers.iter().map(|g| g.source))?;
    for (opcode, endpoint) in endpoints {
        register_claim(
            &mut gathers,
            &index,
            std::iter::once((endpoint.source, &endpoint.omega)),
            endpoint.value,
            opcode.map(|opcode| (opcode, placement)),
            draw(transcript)?,
        )?;
    }
    Ok(gathers)
}
