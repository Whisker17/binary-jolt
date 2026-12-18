//! Preflight of a selected chunk, run after its cut is chosen and before its
//! witness is built or its outgoing RAM snapshot is committed. It places every
//! family the chunk's records select, checks that geometry against the
//! registration, bounds the proof's frontend wire and checks the host buffers
//! against the builder's memory budget.

#[cfg(all(test, feature = "test-utils"))]
mod tests;

use binary_jolt_arith::{BitsRow, CycleFacts, Layout};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_verifier::{
    admission::descriptor::{DomainError, RegistrationDescriptor},
    bitz::bigint::BigintHeader,
    commitment::BitsCommitmentScheme,
    continuation::Role,
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    proof::check_staged_frontend,
    statement::{CheckedInputs, FamilyDescriptor},
};
use std::mem::size_of;

use super::{budget::ChunkCensus, ChunkingError};
use crate::error::CapacityError;

pub(super) fn checked_families<S: BitsCommitmentScheme>(
    chunk: usize,
    role: Role,
    row: Option<&RegistrationDescriptor>,
    checked: &CheckedInputs<'_, S>,
    census: Option<&ChunkCensus>,
) -> Result<FamilyDescriptor, ChunkingError> {
    let preprocessing = checked.preprocessing();
    let Some(census) = census else {
        if !preprocessing.program().metadata().families.is_empty() {
            return Err(ChunkingError::Dimension);
        }
        check_staged_frontend(checked.program_shape(), checked.families(), role)?;
        return Ok(checked.families().clone());
    };
    let configuration = checked.layout().configuration();
    let geometry = |error: BinaryJoltVerifierError| -> ChunkingError {
        match error {
            BinaryJoltVerifierError::Descriptor(DomainError::Resource(name))
            | BinaryJoltVerifierError::InvalidHeader(DomainError::Resource(name)) => {
                CapacityError::Resource(name).into()
            }
            _ => CapacityError::Geometry { chunk }.into(),
        }
    };
    let mut families = if let Some(row) = row.filter(|_| census.needs_entries()) {
        let placed = CheckedInputs::of_record_header(
            preprocessing,
            checked.statement(),
            checked.trace_exponent(),
            u8::try_from(checked.log_K_ram()).map_err(|_| ChunkingError::Dimension)?,
            census
                .geometry_records()
                .map_err(|_| CapacityError::Geometry { chunk })?,
            checked.final_pc(),
            row.requires_advice_envelope(),
        )
        .map_err(geometry)?;
        // Header admission uses preprocessing's row. The assembler can impose tighter caps.
        if row != preprocessing.admission().selected_row() {
            row.check_compiled_geometry(placed.families())
                .map_err(|error| geometry(BinaryJoltVerifierError::InvalidHeader(error)))?;
        }
        placed.families().clone()
    } else {
        place_families(
            preprocessing,
            checked.layout(),
            checked.log_T(),
            census,
            Some(role),
        )
        .map_err(geometry)?
    };
    if (configuration.m() || configuration.xbigint()) && families.registration_digest().is_none() {
        let row = row.ok_or(ChunkingError::Dimension)?;
        families
            .bind_registration(row)
            .map_err(|error| geometry(BinaryJoltVerifierError::InvalidHeader(error)))?;
    }
    check_staged_frontend(checked.program_shape(), &families, role)?;
    Ok(families)
}

/// Places the families, integer records and bigint records of `census` at
/// `layout` and `log_T`, as the chunk's admission does.
pub(super) fn place_families<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    layout: &Layout,
    log_T: usize,
    census: &ChunkCensus,
    final_role: Option<Role>,
) -> Result<FamilyDescriptor, BinaryJoltVerifierError> {
    let entries = &preprocessing.program().metadata().families;
    let configuration = layout.configuration();
    let exponents = census.exponents(entries);
    let families = FamilyDescriptor::new(layout, log_T, entries, &exponents)?;
    if configuration.xbigint() {
        let header = BigintHeader {
            counts: census.bigint,
            integer_counts: census.m,
        };
        families.with_bigint_counts(preprocessing, &header, final_role)
    } else if configuration.m() {
        families.with_integer_counts(&census.m)
    } else {
        Ok(families)
    }
}

/// The committed-row exponent of the retained family placement a chunk's
/// admission selects for `census` at `layout`. `None` when admission places
/// no geometry.
pub(super) fn family_log_rows<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    layout: &Layout,
    log_T: u8,
    census: &ChunkCensus,
) -> Option<usize> {
    let families = place_families(preprocessing, layout, usize::from(log_T), census, None).ok()?;
    Some(families.placement().log_rows())
}

/// Host bytes the build of a `cycles`-row chunk at `layout` allocates before
/// admission: the dense RAM image, the bit plane, the trace columns and, for a
/// nonterminal chunk, the outgoing snapshot's row image. The cycle facts stay
/// allocated while the witness is built: the chunk's facts padded to `cycles`
/// and the `held` facts the producer keeps meanwhile, which are the facts after
/// the cut or, when it cuts the next chunk during the build, a full buffer. The snapshot's WHIR encoding and the
/// admitted family tables are not priced here. `None` when the count overflows
/// `u64`.
pub(super) fn build_bytes(
    layout: &Layout,
    cycles: usize,
    held: usize,
    outgoing: bool,
) -> Option<u64> {
    let word = size_of::<u64>() as u64;
    let rows = u64::try_from(cycles).ok()?;
    let ram = 1_u64.checked_shl(u32::try_from(layout.log_K_ram()).ok()?)?;
    let ram_bytes = ram.checked_mul(word)?;
    let bit_rows = rows.checked_shl(u32::try_from(layout.log_sheets()).ok()?)?;
    let narrow = TraceLayout::new(layout).fields().packed::<u64>().is_ok();
    let digit = if narrow {
        size_of::<u64>() as u64
    } else {
        size_of::<u128>() as u64
    };
    let row_bytes = (TraceLayout::TRACE_WORDS as u64)
        .checked_mul(word)?
        .checked_add(digit)?;
    let snapshot = if outgoing { ram_bytes } else { 0 };
    ram_bytes
        .checked_add(bit_rows.checked_mul(size_of::<BitsRow>() as u64)?)?
        .checked_add(rows.checked_mul(row_bytes)?)?
        .checked_add(snapshot)?
        .checked_add(fact_bytes(cycles.checked_add(held)?)?)
}

/// Host bytes of a buffer of `facts` cycle facts.
pub(super) fn fact_bytes(facts: usize) -> Option<u64> {
    u64::try_from(facts)
        .ok()?
        .checked_mul(size_of::<CycleFacts>() as u64)
}

/// Refuses chunk `chunk` when its build needs more than `limit` host bytes.
pub(super) fn check_memory(
    chunk: usize,
    layout: &Layout,
    cycles: usize,
    held: usize,
    outgoing: bool,
    limit: u64,
) -> Result<(), ChunkingError> {
    let bytes = build_bytes(layout, cycles, held, outgoing).unwrap_or(u64::MAX);
    refuse_above(chunk, bytes, limit)
}

/// Refuses to grow chunk `chunk`'s fact buffer to `facts` entries when that
/// buffer alone needs more than the budget, before the allocator is asked.
pub(super) fn check_facts(
    chunk: usize,
    facts: usize,
    limit: Option<u64>,
) -> Result<(), ChunkingError> {
    let limit = limit.ok_or(ChunkingError::HostMemory)?;
    refuse_above(chunk, fact_bytes(facts).unwrap_or(u64::MAX), limit)
}

fn refuse_above(chunk: usize, bytes: u64, limit: u64) -> Result<(), ChunkingError> {
    if bytes > limit {
        return Err(CapacityError::Memory {
            chunk,
            bytes,
            limit,
        }
        .into());
    }
    Ok(())
}
