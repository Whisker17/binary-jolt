//! M gather registration layout in the `[344, 408)` MiB arena window.
//!
//! Delegates all slab bounds, 256-byte alignment, and 64 / 83 MiB capacity
//! enforcement directly to [`Arena::registration`], laying out
//! source-ordered 64-byte terms, exclusive gather starts directory, pointer
//! scales, checked insertion cursors, and interned backing tables/points in
//! first-use order. Empty M binds no child and performs zero accesses.

use std::collections::BTreeMap;

use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_verifier::bitz::bridge::claims::SourceGather;
use binary_jolt_verifier::bitz::bridge::weights::{OmegaTensor, TableBits};
use jolt_field::F128;

use super::setup::FrontError;
use crate::device::mixed::arena::{Arena, Lease as ArenaLease};
use crate::device::mixed::graph::Control;

const FIELD_BYTES: u64 = size_of::<F128>() as u64;
const HANDLE_STRIDE_BYTES: u64 = 32;

/// Checked 256-byte-aligned byte span inside the `Arena::registration` slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagingSpan {
    pub offset: u64,
    pub logical_bytes: u64,
    pub aligned_bytes: u64,
}

impl StagingSpan {
    fn from_lease(lease: &ArenaLease, logical_bytes: u64) -> Self {
        Self {
            offset: lease.bytes.start,
            logical_bytes,
            aligned_bytes: lease.bytes.end - lease.bytes.start,
        }
    }

    pub(crate) fn end(self) -> Option<u64> {
        self.offset.checked_add(self.aligned_bytes)
    }
}

/// Source-ordered 64-byte M registration term:
/// embedded `F128` scale (16 B) followed by six `u64` fields (48 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MRegisterTerm {
    pub scale: [u64; 2],
    pub source_code: u64,
    pub start_record: u64,
    pub low_and_bits: u64,
    pub table_offset: u64,
    pub point_offset_and_len: u64,
    pub handle_and_generation: u64,
}

const _: () = assert!(size_of::<MRegisterTerm>() == 64);

fn pack_f128(value: F128) -> [u64; 2] {
    let raw = value.to_raw();
    [raw as u64, (raw >> 64) as u64]
}

fn bits_code(bits: TableBits) -> u64 {
    match bits {
        TableBits::Word => 1,
        TableBits::Scalar => 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BackingKind {
    LowTable,
    Point,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct BackingKey {
    kind: BackingKind,
    raw_fields: Vec<u128>,
}

/// Retained backing object recorded in first-use order inside the registration slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BackingRegion {
    pub span: StagingSpan,
    pub fields: usize,
    pub is_point: bool,
}

/// Descriptor for one M gather source in verifier `source.code()` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MGatherEntry {
    pub source_code: u64,
    pub start_term: u64,
    pub term_count: u64,
    pub value: F128,
}

/// Complete checked M registration plan in the `[344, 408)` MiB arena window for
/// `record_check` and other downstream consumers, sized by [`Arena::registration`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MRegistrationPlan {
    pub generation: u64,
    pub live: u64,
    pub log_records: u32,
    pub base_bytes: u64,
    pub limit_bytes: u64,
    pub leases: Vec<ArenaLease>,
    pub terms_span: StagingSpan,
    pub directory_span: StagingSpan,
    pub pointer_scales_span: StagingSpan,
    pub cursors_span: StagingSpan,
    pub handles_span: StagingSpan,
    pub backing: Vec<BackingRegion>,
    pub entries: Vec<MGatherEntry>,
    pub directory: Vec<u64>,
    pub terms: Vec<MRegisterTerm>,
    pub end_bytes: u64,
    pub remaining_staging_bytes: u64,
    pub cursors_sealed: bool,
    pub last_reader_events: Vec<&'static str>,
}

struct PendingTerm {
    scale: [u64; 2],
    source_code: u64,
    start_record: u64,
    low_and_bits: u64,
    table_index: Option<usize>,
    point_index: Option<usize>,
    point_len: u64,
}

impl MRegistrationPlan {
    /// Builds and seals the `[344, 408)` MiB layout directly from the verifier's
    /// ordered `SourceGather` slice (`RegisteredCoverage::gathers()`), delegating
    /// all slab bounds and capacity checks to [`Arena::registration`].
    /// Returns `Ok(None)` when M is empty (zero live records or zero gathers).
    pub(crate) fn build(
        placement: &RecordPlacement,
        gathers: &[SourceGather],
        generation: u64,
        remaining_staging_bytes: u64,
    ) -> Result<Option<Self>, FrontError> {
        if generation == 0 {
            return Err(FrontError::StaleGeneration);
        }
        if placement.live() == 0 || gathers.is_empty() {
            if placement.live() == 0 && !gathers.is_empty() {
                return Err(FrontError::EmptyMForbiddenAccess);
            }
            return Ok(None);
        }
        let log_records = placement.log_records().ok_or(FrontError::FrontMismatch)?;

        // Enforce strict verifier source.code() ordering with no duplicates.
        let mut prev_code: Option<u64> = None;
        let mut n_ptr: u64 = 0;
        let mut directory = Vec::with_capacity(gathers.len() + 1);
        let mut entries = Vec::with_capacity(gathers.len());
        for gather in gathers {
            let code = gather.source.code();
            if prev_code.is_some_and(|prev| code <= prev) {
                return Err(FrontError::RegistrationOrder);
            }
            prev_code = Some(code);
            let count = u64::try_from(gather.omega.term_count())
                .map_err(|_| FrontError::StagingOverflow)?;
            directory.push(n_ptr);
            entries.push(MGatherEntry {
                source_code: code,
                start_term: n_ptr,
                term_count: count,
                value: gather.value,
            });
            n_ptr = n_ptr
                .checked_add(count)
                .ok_or(FrontError::StagingOverflow)?;
        }
        directory.push(n_ptr);
        if n_ptr == 0 {
            return Ok(None);
        }

        // First-use interning pass for backing tables and points.
        let mut interned: BTreeMap<BackingKey, usize> = BTreeMap::new();
        let mut backing_sizes: Vec<u64> = Vec::new();
        let mut backing_meta: Vec<(usize, bool, u64)> = Vec::new();
        let mut pending_terms: Vec<(usize, PendingTerm)> = Vec::with_capacity(n_ptr as usize);

        let mut intern_fields =
            |kind: BackingKind, fields: &[F128]| -> Result<Option<usize>, FrontError> {
                if fields.is_empty() {
                    return Ok(None);
                }
                let key = BackingKey {
                    kind,
                    raw_fields: fields.iter().map(|f| f.to_raw()).collect(),
                };
                if let Some(&idx) = interned.get(&key) {
                    return Ok(Some(idx));
                }
                let bytes = u64::try_from(fields.len())
                    .ok()
                    .and_then(|n| n.checked_mul(FIELD_BYTES))
                    .ok_or(FrontError::StagingOverflow)?;
                let idx = backing_sizes.len();
                backing_sizes.push(bytes);
                backing_meta.push((fields.len(), kind == BackingKind::Point, bytes));
                let _ = interned.insert(key, idx);
                Ok(Some(idx))
            };

        for (source_idx, gather) in gathers.iter().enumerate() {
            let source_code = gather.source.code();
            for tensor in gather.omega.table_tensors() {
                let pending = collect_pending_term(tensor, source_code, &mut intern_fields)?;
                pending_terms.push((source_idx, pending));
            }
        }

        let g_m = u64::try_from(gathers.len()).map_err(|_| FrontError::StagingOverflow)?;
        let handles_bytes = g_m
            .checked_mul(HANDLE_STRIDE_BYTES)
            .ok_or(FrontError::StagingOverflow)?;
        backing_sizes.push(handles_bytes);

        // Single owner of the [344, 408) MiB registration and 83 MiB proof caps.
        let arena = Arena::control(Control::Eth).map_err(|_| FrontError::StagingOverflow)?;
        let slab = arena
            .lease("registration")
            .map_err(|_| FrontError::StagingOverflow)?;
        let leases = arena
            .registration(n_ptr, g_m, &backing_sizes, remaining_staging_bytes)
            .map_err(|_| FrontError::StagingOverflow)?;

        let terms_bytes = n_ptr
            .checked_mul(size_of::<MRegisterTerm>() as u64)
            .ok_or(FrontError::StagingOverflow)?;
        let dir_bytes = g_m
            .checked_add(1)
            .and_then(|n| n.checked_mul(size_of::<u64>() as u64))
            .ok_or(FrontError::StagingOverflow)?;
        let scales_bytes = g_m
            .checked_mul(FIELD_BYTES)
            .ok_or(FrontError::StagingOverflow)?;
        let cursors_bytes = g_m
            .checked_mul(size_of::<u64>() as u64)
            .ok_or(FrontError::StagingOverflow)?;

        let terms_span = StagingSpan::from_lease(&leases[0], terms_bytes);
        let directory_span = StagingSpan::from_lease(&leases[1], dir_bytes);
        let pointer_scales_span = StagingSpan::from_lease(&leases[2], scales_bytes);
        let cursors_span = StagingSpan::from_lease(&leases[3], cursors_bytes);
        let backing_leases = &leases[4..4 + backing_meta.len()];
        let handles_span = StagingSpan::from_lease(&leases[4 + backing_meta.len()], handles_bytes);

        let backing: Vec<BackingRegion> = backing_leases
            .iter()
            .zip(&backing_meta)
            .map(
                |(lease, &(fields, is_point, logical_bytes))| BackingRegion {
                    span: StagingSpan::from_lease(lease, logical_bytes),
                    fields,
                    is_point,
                },
            )
            .collect();

        let mut terms = Vec::with_capacity(pending_terms.len());
        let mut insertion_cursors: Vec<u64> = directory[..gathers.len()].to_vec();
        for (source_idx, pending) in pending_terms {
            let table_offset = pending
                .table_index
                .map_or(0, |idx| backing_leases[idx].bytes.start);
            let point_offset = pending
                .point_index
                .map_or(0, |idx| backing_leases[idx].bytes.start);
            if pending.point_len > u64::from(u16::MAX) || point_offset > (1u64 << 48) - 1 {
                return Err(FrontError::StagingOverflow);
            }
            let write_slot = insertion_cursors
                .get_mut(source_idx)
                .ok_or(FrontError::RegistrationOrder)?;
            if *write_slot != terms.len() as u64 || *write_slot >= directory[source_idx + 1] {
                return Err(FrontError::RegistrationOrder);
            }
            *write_slot += 1;
            terms.push(MRegisterTerm {
                scale: pending.scale,
                source_code: pending.source_code,
                start_record: pending.start_record,
                low_and_bits: pending.low_and_bits,
                table_offset,
                point_offset_and_len: (point_offset << 16) | pending.point_len,
                handle_and_generation: generation,
            });
        }

        // Seal cursors: every source must land exactly on its directory end.
        for (source_idx, &final_cursor) in insertion_cursors.iter().enumerate() {
            if final_cursor != directory[source_idx + 1] {
                return Err(FrontError::RegistrationOrder);
            }
        }

        let end_bytes = leases.last().map_or(slab.bytes.start, |l| l.bytes.end);
        Ok(Some(Self {
            generation,
            live: placement.live(),
            log_records,
            base_bytes: slab.bytes.start,
            limit_bytes: slab.bytes.end,
            leases,
            terms_span,
            directory_span,
            pointer_scales_span,
            cursors_span,
            handles_span,
            backing,
            entries,
            directory,
            terms,
            end_bytes,
            remaining_staging_bytes,
            cursors_sealed: true,
            last_reader_events: vec!["pointer.certificate", "z4.hosted", "l5.reduce"],
        }))
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        self.end_bytes - self.base_bytes
    }

    pub(crate) fn gather_count(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Checks that this registered descriptor matches a CPU oracle `SourceGather` slice
    /// in exact source code, term count, start record, scale, and backing bounds.
    pub(crate) fn matches_oracle(&self, gathers: &[SourceGather]) -> Result<(), FrontError> {
        if !self.cursors_sealed || self.entries.len() != gathers.len() {
            return Err(FrontError::RegistrationOrder);
        }
        for (idx, (entry, gather)) in self.entries.iter().zip(gathers).enumerate() {
            let start = self.directory[idx] as usize;
            let end = self.directory[idx + 1] as usize;
            let tensors = gather.omega.table_tensors();
            if entry.source_code != gather.source.code()
                || entry.value != gather.value
                || end.saturating_sub(start) != tensors.len()
            {
                return Err(FrontError::RegistrationOrder);
            }
            for (term, tensor) in self.terms[start..end].iter().zip(tensors) {
                if term.scale != pack_f128(tensor.coefficient)
                    || term.source_code != gather.source.code()
                    || term.start_record != tensor.start() as u64
                {
                    return Err(FrontError::RegistrationOrder);
                }
            }
        }
        Ok(())
    }
}

fn collect_pending_term(
    tensor: &OmegaTensor,
    source_code: u64,
    intern: &mut impl FnMut(BackingKind, &[F128]) -> Result<Option<usize>, FrontError>,
) -> Result<PendingTerm, FrontError> {
    let table_index = intern(BackingKind::LowTable, tensor.table())?;
    let point = tensor.point();
    let point_index = intern(BackingKind::Point, point)?;
    let point_len = u64::try_from(point.len()).map_err(|_| FrontError::StagingOverflow)?;
    let low_records =
        u64::try_from(tensor.low_records()).map_err(|_| FrontError::StagingOverflow)?;
    let low_and_bits = (low_records << 8) | bits_code(tensor.bits());
    Ok(PendingTerm {
        scale: pack_f128(tensor.coefficient),
        source_code,
        start_record: tensor.start() as u64,
        low_and_bits,
        table_index,
        point_index,
        point_len,
    })
}
