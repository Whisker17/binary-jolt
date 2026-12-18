//! One owner per arena reservation. Captures hold references to its state,
//! including across a failed launch and subsequent generation change.
use crate::keccak_gkr::records::budget::RecordOffsets;
#[cfg(feature = "cuda")]
use crate::keccak_gkr::records::History;
use std::cell::Cell;
#[cfg(feature = "cuda")]
use std::cell::RefCell;
use std::rc::Rc;

use super::{KeccakGkrError, ResidentPlan, INVALID};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct GeometryKey {
    n_log: usize,
    corners: [Option<usize>; 2],
    blocks: u32,
    first: u32,
    second: u32,
    stored: u32,
    ticked: u32,
}

impl ResidentPlan {
    pub(super) fn key(&self) -> GeometryKey {
        let g = self.geometry.extent.groups;
        GeometryKey {
            n_log: self.geometry.shape.n_log(),
            corners: self.corners,
            blocks: g.blocks,
            first: g.first,
            second: g.second,
            stored: g.stored,
            ticked: self.ticked,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Ready,
    #[cfg(any(test, feature = "cuda"))]
    InFlight {
        id: u64,
        stream: u64,
    },
    #[cfg(any(test, feature = "cuda"))]
    Poisoned {
        stream: u64,
    },
    #[cfg(any(test, feature = "cuda"))]
    Initializing,
}

struct RecordReservation {
    layout_generation: u64,
    offsets: RecordOffsets,
}

struct Shared {
    state: Cell<State>,
    generation: Cell<u64>,
    records: Option<RecordReservation>,
    revision: Cell<u64>,
    #[cfg(feature = "cuda")]
    retained: RefCell<Option<History>>,
    captures: Cell<u64>,
    mismatches: Cell<u64>,
}

/// Owns the submission right for W, A, B, small tables, control and the
/// three session inputs. All variants of a reservation bind this same owner.
pub struct AllocationSet {
    pub(super) regions: [u64; 5],
    pub(super) inputs: [u64; 3],
    shared: Rc<Shared>,
}

impl Shared {
    fn advance(&self) -> Result<u64, KeccakGkrError> {
        let next = self.revision.get().checked_add(1).ok_or(INVALID)?;
        self.revision.set(next);
        Ok(next)
    }
}

impl AllocationSet {
    /// # Safety
    /// Claim exactly once, when the session acquires these exclusive ranges.
    /// Do not recreate this owner for another graph, geometry or generation.
    /// Hold the reservation until all captures have drained and been retired.
    pub unsafe fn claim(generation: u64, regions: [u64; 5], inputs: [u64; 3]) -> Self {
        Self::new(generation, regions, inputs, None)
    }

    /// Claim the packed arena for both the producing graph and hosted members.
    ///
    /// # Safety
    /// The caller must own the arena at `base` packed from the plan that
    /// produced `offsets`. Respect its peer lifetimes and retain this single
    /// reservation and its inputs until every capture has drained and retired.
    pub unsafe fn claim_records(
        generation: u64,
        layout_generation: u64,
        base: u64,
        offsets: &RecordOffsets,
        inputs: [u64; 3],
    ) -> Result<Self, KeccakGkrError> {
        let regions = offsets.regions(base).ok_or(INVALID)?;
        let records = RecordReservation {
            layout_generation,
            offsets: *offsets,
        };
        Ok(Self::new(generation, regions, inputs, Some(records)))
    }

    fn new(
        generation: u64,
        regions: [u64; 5],
        inputs: [u64; 3],
        records: Option<RecordReservation>,
    ) -> Self {
        Self {
            regions,
            inputs,
            shared: Rc::new(Shared {
                state: Cell::new(State::Ready),
                generation: Cell::new(generation),
                records,
                revision: Cell::new(0),
                #[cfg(feature = "cuda")]
                retained: RefCell::default(),
                captures: Cell::new(0),
                mismatches: Cell::new(0),
            }),
        }
    }

    pub fn generation(&self) -> u64 {
        self.shared.generation.get()
    }

    pub(in crate::keccak_gkr) fn check_record_ranges(
        &self,
        native_bytes: [usize; 5],
        header_bytes: usize,
        headers: u64,
    ) -> Result<(), KeccakGkrError> {
        if self.shared.records.as_ref().is_some_and(|records| {
            !records
                .offsets
                .matches_ranges(self.regions, native_bytes, header_bytes, headers)
        }) {
            return Err(INVALID);
        }
        Ok(())
    }

    pub(in crate::keccak_gkr) fn check_records(
        &self,
        generation: u64,
        layout_generation: u64,
        offsets: &RecordOffsets,
    ) -> Result<(), KeccakGkrError> {
        self.check(generation)?;
        let records = self.shared.records.as_ref().ok_or(INVALID)?;
        if records.layout_generation != layout_generation || records.offsets != *offsets {
            return Err(KeccakGkrError::Order("hosted record arena mismatch"));
        }
        Ok(())
    }

    /// A successful second proof can overwrite outputs without changing
    /// the allocation generation. Borrowers must check both counters.
    pub(in crate::keccak_gkr) fn revision(&self) -> u64 {
        self.shared.revision.get()
    }

    pub(in crate::keccak_gkr) fn begin_recording(&self) -> Result<u64, KeccakGkrError> {
        self.check(self.generation())?;
        self.shared.advance()
    }

    /// Actual graph constructions, including recaptures for changed placements.
    pub fn capture_misses(&self) -> u64 {
        self.shared.captures.get()
    }

    pub fn geometry_mismatches(&self) -> u64 {
        self.shared.mismatches.get()
    }

    pub(in crate::keccak_gkr) fn check(&self, generation: u64) -> Result<(), KeccakGkrError> {
        match self.shared.state.get() {
            State::Ready if self.generation() == generation => Ok(()),
            #[cfg(any(test, feature = "cuda"))]
            State::Poisoned { .. } => Err(KeccakGkrError::Poisoned),
            _ => Err(INVALID),
        }
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(super) fn captured(
        &self,
        generation: u64,
        key: GeometryKey,
        stream: u64,
    ) -> Result<Ticket, KeccakGkrError> {
        self.check(generation)?;
        let id = self.capture_misses().checked_add(1).ok_or(INVALID)?;
        self.shared.captures.set(id);
        Ok(Ticket {
            shared: Rc::clone(&self.shared),
            id,
            generation,
            key,
            stream,
        })
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(super) fn recover_after(
        &self,
        next: u64,
        mut drain: impl FnMut(u64) -> Result<(), KeccakGkrError>,
        initialize: impl FnOnce(u64) -> Result<(), KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        let State::Poisoned { stream } = self.shared.state.get() else {
            return Err(INVALID);
        };
        if next <= self.generation() {
            return Err(INVALID);
        }
        self.shared.state.set(State::Initializing);
        let result = drain(stream).and_then(|()| {
            let initialized = initialize(stream);
            let drained = drain(stream);
            initialized.and(drained)
        });
        if result.is_ok() {
            #[cfg(feature = "cuda")]
            let _retired = self.shared.retained.replace(None);
            self.shared.generation.set(next);
            self.shared.state.set(State::Ready);
        } else {
            self.shared.state.set(State::Poisoned { stream });
        }
        result
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(super) struct Ticket {
    shared: Rc<Shared>,
    id: u64,
    generation: u64,
    key: GeometryKey,
    stream: u64,
}

#[cfg(any(test, feature = "cuda"))]
impl Ticket {
    #[cfg(feature = "cuda")]
    pub(super) fn belongs_to(&self, allocation: &AllocationSet) -> bool {
        Rc::ptr_eq(&self.shared, &allocation.shared)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn retain(&self, history: History) {
        let _retired = self.shared.retained.replace(Some(history));
    }

    fn flight(&self) -> State {
        State::InFlight {
            id: self.id,
            stream: self.stream,
        }
    }

    pub(super) fn owns_flight(&self, generation: u64) -> bool {
        self.generation == generation
            && self.shared.generation.get() == generation
            && self.shared.state.get() == self.flight()
    }

    pub(super) fn submit(
        &self,
        generation: u64,
        plan: &ResidentPlan,
        pending: impl FnOnce() -> Result<(), KeccakGkrError>,
        launch: impl FnOnce() -> Result<(), KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        if self.generation != generation || self.shared.generation.get() != generation {
            return Err(INVALID);
        }
        match self.shared.state.get() {
            State::Ready => {}
            State::Poisoned { .. } => return Err(KeccakGkrError::Poisoned),
            _ => return Err(INVALID),
        }
        if plan.key() != self.key {
            self.shared
                .mismatches
                .set(self.shared.mismatches.get().saturating_add(1));
            return Err(KeccakGkrError::Order("captured geometry mismatch"));
        }
        pending()?;
        let _revision = self.shared.advance()?;
        self.shared.state.set(self.flight());
        launch().inspect_err(|_| self.poison())
    }

    fn poison(&self) {
        self.shared.state.set(State::Poisoned {
            stream: self.stream,
        });
    }

    pub(super) fn finish(
        &self,
        generation: u64,
        completion: Result<u32, KeccakGkrError>,
    ) -> Result<(), KeccakGkrError> {
        if self.shared.state.get() != self.flight() {
            return Err(INVALID);
        }
        self.poison();
        if generation != self.generation {
            return Err(INVALID);
        }
        let status = completion?;
        if status != 0 {
            return Err(KeccakGkrError::Driver {
                operation: "resident completion",
                status: status as i32,
            });
        }
        #[cfg(feature = "cuda")]
        let _retired = self.shared.retained.replace(None);
        self.shared.state.set(State::Ready);
        Ok(())
    }
}

#[cfg(any(test, feature = "cuda"))]
impl Drop for Ticket {
    fn drop(&mut self) {
        if self.owns_flight(self.generation) {
            self.poison();
        }
    }
}
