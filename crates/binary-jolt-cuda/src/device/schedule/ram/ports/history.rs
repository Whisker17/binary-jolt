//! Immutable family-ranked RAM inputs shared by replay, Keccak and Read.

use std::sync::Arc;

pub use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_isa::{KeccakCall, PortCall};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_verifier::HashSuite;

use super::indexed::replay::Receipt;
use super::{invalid, DeviceTable, ProofContext, ScheduleError, TableId};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HistoryIdentity {
    pub proof: ProofScope,
    pub cut: u64,
    pub generation: u64,
    pub statement: [u8; 32],
    pub program: [u8; 32],
    pub descriptor: [u8; 32],
    pub suite: HashSuite,
    pub incoming: [u8; 32],
    pub lowest_address: u64,
    pub address_bits: u32,
    pub log_t: u32,
}

impl HistoryIdentity {
    pub fn check(&self) -> Result<(), ScheduleError> {
        if !(1..=26).contains(&self.log_t)
            || !(1..=25).contains(&self.address_bits)
            || !self.lowest_address.is_multiple_of(8)
            || self
                .lowest_address
                .checked_add((8u64 << self.address_bits) - 1)
                .is_none()
        {
            return Err(invalid());
        }
        Ok(())
    }
}

/// Record offsets are in ISA port order. A KeccakF record reserves the
/// same message slots as KeccakFXor so both can share one ranked stream.
pub trait KeccakPartitionExt: Sized {
    fn old_words(self) -> usize;
    fn delta_words(self) -> usize;
    fn stride(self) -> usize;
    fn offsets(
        self,
        call: KeccakCall,
        port: usize,
        lane: usize,
    ) -> Result<(usize, Option<usize>), ScheduleError>;
}

impl KeccakPartitionExt for KeccakPartition {
    fn old_words(self) -> usize {
        self.ports().map(|p| p.words).sum()
    }

    fn delta_words(self) -> usize {
        self.writer().map_or(0, |(_, p)| p.words)
    }

    fn stride(self) -> usize {
        self.old_words() + self.delta_words()
    }

    fn offsets(
        self,
        call: KeccakCall,
        port: usize,
        lane: usize,
    ) -> Result<(usize, Option<usize>), ScheduleError> {
        if Self::of(call) != self {
            return Err(invalid());
        }
        let mut old = 0;
        let mut delta = self.old_words();
        for (p, spec) in PortCall::Keccak(call).ports().enumerate() {
            if p == port && lane < spec.words {
                return Ok((old + lane, spec.access.writes().then_some(delta + lane)));
            }
            old += spec.words;
            if spec.access.writes() {
                delta += spec.words;
            }
        }
        Err(invalid())
    }
}

/// Headers are four u32s per live record: cycle | (KeccakCall as u32)<<26,
/// then three remapped bases in ISA port order, zero for unused ports.
/// Payload is record-major u64s: all old words followed by all XOR deltas.
/// Ranks span all flavours in a partition. Neither table includes padding records.
#[derive(Clone, Debug)]
pub struct KeccakHistory {
    identity: Arc<HistoryIdentity>,
    partition: KeccakPartition,
    headers: DeviceTable<u32>,
    payload: DeviceTable<u64>,
    receipt: Receipt,
}

impl KeccakHistory {
    pub(super) fn reserve(
        ctx: &ProofContext,
        identity: HistoryIdentity,
        partition: KeccakPartition,
        headers: TableId<u32>,
        payload: TableId<u64>,
        live: usize,
        receipt: &Receipt,
    ) -> Result<Self, ScheduleError> {
        identity.check()?;
        if live == 0 || live > 1 << identity.log_t || !ctx.same_context(&receipt.completion().ctx) {
            return Err(invalid());
        }
        Ok(Self {
            identity: Arc::new(identity),
            partition,
            headers: ctx.reserve(headers, live * 4)?.into_read_only(),
            payload: ctx
                .reserve(payload, live * partition.stride())?
                .into_read_only(),
            receipt: receipt.reader(),
        })
    }

    pub(super) fn check(
        &self,
        receipt: &Receipt,
        headers: u64,
        payload: u64,
    ) -> Result<(), ScheduleError> {
        if self.invocation() != receipt.invocation()
            || !self
                .completion()
                .lease
                .same_claim(&receipt.completion().lease)
            || !self.failure().lease.same_claim(&receipt.failure().lease)
            || self.headers.device().addr() as u64 != headers
            || self.payload.device().addr() as u64 != payload
        {
            return Err(invalid());
        }
        Ok(())
    }

    /// The Keccak record stage orders its kernels after replay and retains both leases. Check
    /// [generation, 0, REPLAY_COMPLETE, invocation] and failure[0] on device
    /// before touching the family, including on a queued retry.
    pub fn completion(&self) -> &DeviceTable<u64> {
        self.receipt.completion()
    }
    pub fn failure(&self) -> &DeviceTable<u32> {
        self.receipt.failure()
    }
    pub fn invocation(&self) -> u64 {
        self.receipt.invocation()
    }
    pub fn identity(&self) -> HistoryIdentity {
        *self.identity
    }
    pub fn partition(&self) -> KeccakPartition {
        self.partition
    }
    pub fn live(&self) -> usize {
        self.headers.len() / 4
    }

    pub fn tables(
        &self,
        expected: HistoryIdentity,
    ) -> Result<(&DeviceTable<u32>, &DeviceTable<u64>), ScheduleError> {
        if expected != self.identity() {
            return Err(invalid());
        }
        Ok((&self.headers, &self.payload))
    }
}
