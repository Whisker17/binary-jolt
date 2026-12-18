//! Stable proof ranges after the Keccak native completion. Only the restored view, endpoint region
//! and Z payloads may be borrowed during Bytecode and Reduce.
use std::mem::offset_of;

use binary_jolt_verifier::stages::link::keccak_port::{link::LinkGeometry, KeccakPortShape};

use super::{
    budget::RecordOffsets, Identity, KeccakGkrError, Plan, Receipt, Routed, BAD, CURSOR,
    PROGRESS_OFFSET,
};
use crate::keccak_gkr::early::{
    Batch, Context, Endpoint, Error, Plan as EarlyPlan, WORKSPACE_BYTES,
};

impl From<Error> for KeccakGkrError {
    fn from(error: Error) -> Self {
        match error {
            Error::Launch(status) => Self::Driver {
                operation: "Keccak hosted batch",
                status,
            },
            other => Self::Early(other),
        }
    }
}

/// K-specific columns and hosted offset in the enclosing Bytecode batch.
pub struct Member<'a> {
    pub shape: &'a KeccakPortShape,
    pub geometry: &'a LinkGeometry,
    pub offset: u32,
    pub input: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EarlyView {
    pub identity: Identity,
    pub address: u64,
    pub point: u64,
    pub wire: u64,
    pub linear: u64,
    pub weights: u64,
    pub outputs: usize,
    pub degrees: [usize; 5],
}

pub struct Hosted<'a> {
    #[cfg(any(test, feature = "cuda"))]
    pub(super) batch: Batch,
    partitions: [Option<EarlyView>; 2],
    pub(super) routed: &'a Routed<'a>,
}

/// Evidence of a successful enqueue. The immutable borrow fixes the
/// exact callback, challenges, inputs and producing route until adoption.
pub struct Recording<'a>(&'a Hosted<'a>);

impl<'a> Recording<'a> {
    pub fn into_hosted(self) -> &'a Hosted<'a> {
        self.0
    }
}

impl Hosted<'_> {
    pub fn partitions(&self) -> Result<&[Option<EarlyView>; 2], KeccakGkrError> {
        self.routed.check()?;
        Ok(&self.partitions)
    }

    /// # Safety
    /// Retain the driver and the proof inputs through the enclosing drain.
    /// Keep the enclosing capture active throughout the single CUDA enqueue.
    /// Only synchronous fixture allocations may use the host test driver.
    pub unsafe fn enqueue(&self) -> Result<Recording<'_>, KeccakGkrError> {
        self.routed.check()?;
        match self.routed.writer.stream {
            #[cfg(all(test, feature = "test-utils"))]
            0 => {
                // SAFETY: only a synchronous host fixture can produce this route.
                unsafe { self.batch.host() };
                Ok(())
            }
            #[cfg(feature = "cuda")]
            s @ 1.. => {
                if !self.routed.recording.replace(false) {
                    return Err(KeccakGkrError::Order(
                        "Keccak hosted batch already recorded",
                    ));
                }
                // SAFETY: the route fixes the capture stream, lease and driver.
                unsafe { self.batch.enqueue(s) }.map_err(KeccakGkrError::from)
            }
            #[cfg(not(all(test, feature = "test-utils", feature = "cuda")))]
            _ => Err(BAD),
        }
        .map(|()| Recording(self))
    }
}

/// The source index is RamPre then RamPost. Each term indexes the shared
/// point and lane vectors in the receipt. No public scalar readback.
#[derive(Clone, Copy, Debug)]
pub struct Targets {
    pub identity: Identity,
    pub gather: u64,
    pub scaled: u64,
    pub terms: usize,
    pub tensor: u64,
    pub claims: usize,
    pub points: u64,
    pub lanes: u64,
}

impl Routed<'_> {
    // The planner checks K's own intervals. History can come from
    // another arena, whose leases are invisible to that planner.
    fn check_bank(&self, start: u64, len: usize) -> Result<(), KeccakGkrError> {
        if len == 0 {
            return Ok(());
        }
        let end = start.checked_add(len as u64).ok_or(BAD)?;
        // Plan::bind already checked each input's end for overflow.
        if self
            .history
            .ranges()
            .chain([(self.writer.duplex, 208)])
            .any(|(address, bytes)| bytes != 0 && address < end && start < address + bytes as u64)
        {
            return Err(KeccakGkrError::Order("Keccak bank overlaps a live input"));
        }
        Ok(())
    }

    fn bind_context(&self, mut context: Context) -> Result<Context, KeccakGkrError> {
        let address = self.receipt + PROGRESS_OFFSET;
        if (context.receipt != 0 && context.receipt != address)
            || (context.invocation != 0 && context.invocation != self.history.invocation)
        {
            return Err(KeccakGkrError::Order("foreign Keccak hosted context"));
        }
        context.receipt = address;
        context.invocation = self.history.invocation;
        Ok(context)
    }

    pub fn targets(&self) -> Result<Targets, KeccakGkrError> {
        self.check()?;
        let [terms, claims] = self.records.pad.counts(self.records.bits).map(usize::from);
        Ok(Targets {
            identity: self.writer.identity,
            gather: self.receipt + offset_of!(Receipt, gather) as u64,
            scaled: self.receipt + offset_of!(Receipt, scaled) as u64,
            terms,
            tensor: self.receipt + offset_of!(Receipt, tensor) as u64,
            claims,
            points: self.receipt + offset_of!(Receipt, point) as u64,
            lanes: self.receipt + offset_of!(Receipt, lanes) as u64,
        })
    }
}

impl Plan {
    /// Bind K's five members per declared partition to the actual proof
    /// arena after split and registration. Z supplies the resident inputs
    /// and callback table. Inputs may reference prior Z operations.
    ///
    /// # Errors
    /// Rejects stale or absent partitions, bank overflow, changed placement
    /// and a driver with an incompatible round schedule.
    pub fn hosted<'a>(
        &self,
        routed: &'a Routed<'a>,
        offsets: &RecordOffsets,
        members: [Option<Member<'_>>; 2],
        rounds: u32,
        context: Context,
    ) -> Result<Hosted<'a>, KeccakGkrError> {
        routed.check_binding()?;
        routed.lease.check_records(
            self.lease_generation,
            self.identity.layout_generation,
            offsets,
        )?;
        if !std::ptr::eq(self, routed.plan) {
            return Err(BAD);
        }
        let r = &routed.records;
        if routed.writer.identity != self.identity || r.bits != self.bits || r.live != self.live {
            return Err(BAD);
        }
        let control = routed.regions[4];
        let base = offsets
            .base(
                routed.regions,
                (self.header_bytes() != 0).then_some(r.headers),
            )
            .ok_or(BAD)?;
        let addr = |offset| base.checked_add(offset).ok_or(BAD);
        let end = addr(offsets.packed_end())?;
        let mut parts = Vec::with_capacity(2);
        let mut partitions = [None; 2];
        for (p, member) in members.into_iter().enumerate() {
            let Some(m) = member else {
                if self.bits[p] != 0 {
                    return Err(BAD);
                }
                continue;
            };
            if m.shape.partition().index() != p
                || m.shape.record_bits() != self.bits[p] as usize
                || m.shape.cycle_layout().bits() != r.trace_bits as usize
                || m.geometry.port().family.ram != self.layout
                || self
                    .placement
                    .as_ref()
                    .is_none_or(|d| !d.matches(p, &m.geometry.port().rects))
            {
                return Err(BAD);
            }
            let plan = EarlyPlan::new(m.shape, m.geometry, self.live[p] as usize, m.offset)?;
            let bytes = plan.bank_bytes()?;
            if bytes != offsets.bank_bytes[p] {
                return Err(BAD);
            }
            let work = control + (5 << 20) + (p * WORKSPACE_BYTES) as u64;
            let result = routed.receipt + 16384 + (p * size_of::<Endpoint>()) as u64;
            let mut banks = [0; 2];
            for (i, len) in bytes.into_iter().enumerate() {
                let start = addr(offsets.banks[p][i])?;
                if len != 0
                    && (start < base || start.checked_add(len as u64).is_none_or(|x| x > end))
                {
                    return Err(BAD);
                }
                routed.check_bank(start, len)?;
                banks[i] = start;
            }
            parts.push(plan.bind(r.headers, m.input, result, banks, work));
            partitions[p] = Some(EarlyView {
                identity: self.identity,
                address: result + offset_of!(Endpoint, address) as u64,
                point: result + offset_of!(Endpoint, point) as u64,
                wire: result + offset_of!(Endpoint, wire) as u64,
                linear: result + offset_of!(Endpoint, linear) as u64,
                weights: result + offset_of!(Endpoint, weights) as u64,
                outputs: plan.outputs(),
                degrees: plan.degrees(),
            });
        }
        let context = routed.bind_context(context)?;
        let batch = Batch::new(&parts, rounds, control + CURSOR, context)?;
        #[cfg(not(any(test, feature = "cuda")))]
        let _ = batch;
        Ok(Hosted {
            #[cfg(any(test, feature = "cuda"))]
            batch,
            partitions,
            routed,
        })
    }
}
