//! Private resident trace commitment lease. Validates device workspace,
//! context, session owner, active arena/generation, ready-event
//! synchronization, committed row bounds, and live-range non-overlap against
//! WHIR output storage without comparing or borrowing any host `Arc<[BitsRow]>`.

use std::sync::{Arc, Weak};

use binary_jolt_prover::prover::ResidentRowHandle;
use jolt_program::preprocess::PublicIoMemory;

use crate::device::replay::session::{ResidentRowLease, ResidentRowRetention};
use crate::device::whir::{self, ClaimedRows, FoldedWhirError};
use crate::device::{ExpandedTrace, ProofContext, SCRATCH_PARTIALS};

const WHIR_COMMIT_OUTPUT_REGIONS: [&str; 3] = [
    "WHIR commit codeword",
    "level-0 Merkle tree",
    "WHIR commit samples",
];

/// Authoritative session and arena state against which [`ResidentTraceLease`]
/// validates owner, arena, active generation, poison status, and ready events.
#[derive(Clone, Debug)]
pub(crate) struct ResidentSessionBinding {
    pub(crate) owner_id: u64,
    pub(crate) arena_id: u64,
    pub(crate) active_generation: u64,
    pub(crate) poisoned: bool,
    pub(crate) ready_events: Vec<u64>,
}

impl ResidentSessionBinding {
    pub(crate) fn is_ready_event(&self, event: u64) -> bool {
        event != 0 && self.ready_events.contains(&event)
    }
}

/// Device-resident committed row lease carried inside [`ResidentRowHandle`].
pub(crate) struct ResidentTraceLease {
    pub(crate) claimed: ClaimedRows,
    pub(crate) context_id: usize,
    pub(crate) arena_id: u64,
    pub(crate) arena_offset: u64,
    pub(crate) row_count: usize,
    pub(crate) generation: u64,
    pub(crate) ready_event: u64,
    pub(crate) owner_id: u64,
    pub(crate) live_ranges: Vec<(u64, u64)>,
    pub(crate) program: Option<[u8; 32]>,
    pub(crate) admission: Option<Weak<PublicIoMemory>>,
    pub(crate) cut: Option<u32>,
    pub(crate) integer: bool,
    pub(crate) image: bool,
    pub(crate) expanded: Option<ExpandedTrace>,
    pub(crate) replay: Option<ResidentRowRetention>,
}

/// Validated identity extracted from either a [`ResidentTraceLease`] or a
/// [`ResidentRowLease`] carried inside a [`ResidentRowHandle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValidatedResidentRef {
    pub(crate) generation: u64,
    pub(crate) ready_event: u64,
    pub(crate) owner_id: u64,
    pub(crate) cut: Option<u32>,
}

impl ResidentTraceLease {
    pub(crate) fn new(
        ctx: &ProofContext,
        session: &ResidentSessionBinding,
        claimed: ClaimedRows,
        generation: u64,
        ready_event: u64,
        owner_id: u64,
        live_ranges: Vec<(u64, u64)>,
    ) -> Result<Self, FoldedWhirError> {
        let row_count = claimed.rows();
        let arena_offset =
            whir::rows_offset(&ctx.device().plan, row_count).ok_or(FoldedWhirError::Geometry)?;
        let lease = Self {
            claimed,
            context_id: ctx.device().compute.addr(),
            arena_id: Arc::as_ptr(ctx.whir_workspace()) as u64,
            arena_offset,
            row_count,
            generation,
            ready_event,
            owner_id,
            live_ranges,
            program: None,
            admission: None,
            cut: None,
            integer: false,
            image: false,
            expanded: None,
            replay: None,
        };
        lease.validate(ctx, session, row_count)?;
        Ok(lease)
    }

    /// Promotes a scoped [`ResidentRowLease`] produced by resident Stage A replay
    /// into a validated [`ResidentTraceLease`] while keeping its replay tables
    /// alive for the duration of WHIR commitment.
    pub(crate) fn from_row_lease(
        ctx: &ProofContext,
        session: &ResidentSessionBinding,
        row_lease: ResidentRowLease,
    ) -> Result<Self, FoldedWhirError> {
        row_lease.verify_context(ctx)?;
        let generation = row_lease.generation().0;
        let ready_event = session
            .ready_events
            .last()
            .copied()
            .ok_or(FoldedWhirError::Binding)?;
        let (claimed, retention) = row_lease.into_trace_parts();
        let row_count = claimed.rows();
        let arena_offset =
            whir::rows_offset(&ctx.device().plan, row_count).ok_or(FoldedWhirError::Geometry)?;
        let lease = Self {
            claimed,
            context_id: ctx.device().compute.addr(),
            arena_id: Arc::as_ptr(ctx.whir_workspace()) as u64,
            arena_offset,
            row_count,
            generation,
            ready_event,
            owner_id: session.owner_id,
            live_ranges: Vec::new(),
            program: None,
            admission: None,
            cut: None,
            integer: false,
            image: false,
            expanded: None,
            replay: Some(retention),
        };
        lease.validate(ctx, session, row_count)?;
        Ok(lease)
    }

    pub(crate) fn with_proof_metadata(
        mut self,
        program: [u8; 32],
        admission: Weak<PublicIoMemory>,
        cut: Option<u32>,
        integer: bool,
        image: bool,
    ) -> Self {
        self.program = Some(program);
        self.admission = Some(admission);
        self.cut = cut;
        self.integer = integer;
        self.image = image;
        self
    }

    /// Wraps this non-cloneable lease in an opaque [`ResidentRowHandle`].
    pub(crate) fn into_handle(self) -> ResidentRowHandle {
        ResidentRowHandle::new(self)
    }

    /// Extracts the device lease from an opaque handle, refusing foreign payloads.
    #[cfg(test)]
    pub(crate) fn from_handle(handle: ResidentRowHandle) -> Result<Self, FoldedWhirError> {
        handle
            .downcast::<Self>()
            .map(|boxed| *boxed)
            .map_err(|_| FoldedWhirError::Binding)
    }

    /// Extracts a validated device trace lease from either a [`ResidentTraceLease`]
    /// or a [`ResidentRowLease`] carried in `handle`, refusing foreign payloads.
    pub(crate) fn from_handle_for_session(
        ctx: &ProofContext,
        session: &ResidentSessionBinding,
        handle: ResidentRowHandle,
    ) -> Result<Self, FoldedWhirError> {
        match handle.downcast::<Self>() {
            Ok(boxed) => Ok(*boxed),
            Err(handle) => {
                let row_lease = handle
                    .downcast::<ResidentRowLease>()
                    .map_err(|_| FoldedWhirError::Binding)?;
                Self::from_row_lease(ctx, session, *row_lease)
            }
        }
    }

    /// Validates a borrowed [`ResidentRowHandle`] containing either a
    /// [`ResidentTraceLease`] or a [`ResidentRowLease`] against `ctx`,
    /// `session`, and `expected_rows`.
    pub(crate) fn validate_handle_ref(
        ctx: &ProofContext,
        session: &ResidentSessionBinding,
        handle: &ResidentRowHandle,
        expected_rows: usize,
    ) -> Result<ValidatedResidentRef, FoldedWhirError> {
        if let Some(lease) = handle.downcast_ref::<Self>() {
            lease.validate(ctx, session, expected_rows)?;
            return Ok(ValidatedResidentRef {
                generation: lease.generation,
                ready_event: lease.ready_event,
                owner_id: lease.owner_id,
                cut: lease.cut,
            });
        }
        let row_lease = handle
            .downcast_ref::<ResidentRowLease>()
            .ok_or(FoldedWhirError::Binding)?;
        row_lease.verify_context(ctx)?;
        let actual_arena = Arc::as_ptr(ctx.whir_workspace()) as u64;
        let generation = row_lease.generation().0;
        let ready_event = session
            .ready_events
            .last()
            .copied()
            .ok_or(FoldedWhirError::Binding)?;
        if session.owner_id == 0
            || session.arena_id == 0
            || session.active_generation == 0
            || session.poisoned
            || session.arena_id != actual_arena
            || generation != session.active_generation
            || !session.is_ready_event(ready_event)
        {
            return Err(FoldedWhirError::Binding);
        }
        if expected_rows == 0 || row_lease.claimed_rows() != expected_rows {
            return Err(FoldedWhirError::Geometry);
        }
        Ok(ValidatedResidentRef {
            generation,
            ready_event,
            owner_id: session.owner_id,
            cut: None,
        })
    }

    /// Verifies session owner, active non-poisoned generation, arena/workspace
    /// and context identity, enrolled ready event, committed row count/offset,
    /// pairwise live-range non-overlap, and non-overlap against WHIR commit
    /// output storage regions.
    pub(crate) fn validate(
        &self,
        ctx: &ProofContext,
        session: &ResidentSessionBinding,
        expected_rows: usize,
    ) -> Result<(), FoldedWhirError> {
        let actual_arena = Arc::as_ptr(ctx.whir_workspace()) as u64;
        if session.owner_id == 0
            || session.arena_id == 0
            || session.active_generation == 0
            || session.poisoned
            || self.owner_id != session.owner_id
            || self.arena_id != session.arena_id
            || self.arena_id != actual_arena
            || self.generation != session.active_generation
            || !session.is_ready_event(self.ready_event)
        {
            return Err(FoldedWhirError::Binding);
        }
        if !self.claimed.belongs_to(ctx.whir_workspace())
            || self.context_id != ctx.device().compute.addr()
        {
            return Err(FoldedWhirError::Binding);
        }
        if self.row_count != expected_rows || self.claimed.rows() != expected_rows {
            return Err(FoldedWhirError::Rows {
                rows: self.row_count,
                expected: expected_rows,
            });
        }
        let plan = &ctx.device().plan;
        if whir::rows_offset(plan, expected_rows) != Some(self.arena_offset) {
            return Err(FoldedWhirError::Binding);
        }
        let capacity = plan.bytes();
        let mut whir_outputs = Vec::with_capacity(WHIR_COMMIT_OUTPUT_REGIONS.len() + 1);
        let scratch_bytes = SCRATCH_PARTIALS * 16;
        if scratch_bytes > 0 {
            whir_outputs.push((0_u64, scratch_bytes));
        }
        for (region, offset) in plan.regions() {
            if WHIR_COMMIT_OUTPUT_REGIONS.contains(&region.name) && region.bytes > 0 {
                whir_outputs.push((*offset, region.bytes));
            }
        }
        for (idx, &(offset, bytes)) in self.live_ranges.iter().enumerate() {
            let end = offset
                .checked_add(bytes)
                .ok_or(FoldedWhirError::Outside { offset, bytes })?;
            if bytes == 0 || end > capacity {
                return Err(FoldedWhirError::Outside { offset, bytes });
            }
            for &(out_off, out_bytes) in &whir_outputs {
                let out_end = out_off
                    .checked_add(out_bytes)
                    .ok_or(FoldedWhirError::Outside {
                        offset: out_off,
                        bytes: out_bytes,
                    })?;
                if offset < out_end && out_off < end {
                    return Err(FoldedWhirError::Overlap {
                        offset: offset.max(out_off),
                    });
                }
            }
            for &(other_off, other_bytes) in &self.live_ranges[idx + 1..] {
                let other_end =
                    other_off
                        .checked_add(other_bytes)
                        .ok_or(FoldedWhirError::Outside {
                            offset: other_off,
                            bytes: other_bytes,
                        })?;
                if offset < other_end && other_off < end {
                    return Err(FoldedWhirError::Overlap {
                        offset: offset.max(other_off),
                    });
                }
            }
        }
        Ok(())
    }

    /// Enforces producer `ready_event` synchronization before WHIR commit reads
    /// the resident committed rows, ordering past any prior expansion reader
    /// and draining device streams to surface asynchronous faults.
    pub(crate) fn synchronize_ready(
        &self,
        ctx: &ProofContext,
        session: &ResidentSessionBinding,
    ) -> Result<(), FoldedWhirError> {
        if !session.is_ready_event(self.ready_event) {
            return Err(FoldedWhirError::Binding);
        }
        ctx.whir_workspace().overwriting_expansion(|| ());
        ctx.sync().map_err(FoldedWhirError::Gpu)?;
        Ok(())
    }
}
