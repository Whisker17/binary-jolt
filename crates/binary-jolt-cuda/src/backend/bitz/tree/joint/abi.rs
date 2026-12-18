//! Device ABI structs matching `cuda/bitz/tree/ticks.cuh`, T's 1 MiB arena
//! subrange layout, structural capture key, invocation header, transfer/launch
//! counters, and first-error latch.

use std::mem::size_of;

use binary_jolt_verifier::hash_suite::HashSuite;
use thiserror::Error;

use super::super::ticks::{Command, Op, PlanError, Step, Writer, CAPACITY};

pub(crate) const MAX_FORESTS: usize = 16;
pub(crate) const MAX_BITZ_LAYERS: usize = 6;
pub(crate) const MAX_BITZ_ROUNDS: usize = 35;
pub(crate) const MAX_COMMANDS: usize = CAPACITY;
pub(crate) const ABSENT_LAYER: u8 = 0xff;

pub(crate) const ARENA_ALIGN: u64 = 256;
pub(crate) const PLAN_REGION_BYTES: u64 = 64 * 1024;
pub(crate) const CONTROL_REGION_BYTES: u64 = 16 * 1024;
pub(crate) const LEDGER_REGION_BYTES: u64 = 32 * 1024;
pub(crate) const DRAIN_REGION_BYTES: u64 = 64 * 1024;
pub(crate) const DIAGNOSTIC_REGION_BYTES: u64 = 128 * 1024;
pub(crate) const LEASE_LIMIT_BYTES: u64 = 1024 * 1024;

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(crate) const CONTROL_STATUS_OFFSET: u64 = 0;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(crate) const CONTROL_CONTEXT_OFFSET: u64 = 64;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(crate) const CONTROL_CURSORS_OFFSET: u64 = 256;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(crate) const CONTROL_STATE_OFFSET: u64 = 512;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(crate) const CONTROL_GRIND_OFFSET: u64 = 2048;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(crate) const CONTROL_CHALLENGES_OFFSET: u64 = 4096;

pub(crate) const TICK_OK: u32 = 0;
#[cfg(test)]
pub(crate) const TICK_ERR_ORDER: u32 = 0x5400_0001;
#[cfg(test)]
pub(crate) const TICK_ERR_CLAIM: u32 = 0x5400_0002;
#[cfg(test)]
pub(crate) const TICK_ERR_GRIND: u32 = 0x5400_0003;
#[cfg(test)]
pub(crate) const TICK_ERR_BOUNDS: u32 = 0x5400_0004;
#[cfg(test)]
pub(crate) const TICK_ERR_POLY: u32 = 0x5400_0005;
#[cfg(test)]
pub(crate) const TICK_ERR_GENERATION: u32 = 0x5400_0006;
#[cfg(test)]
pub(crate) const TICK_ERR_UPSTREAM: u32 = 0x5400_0007;

// Matches `bjc_ticks::TickOp` in `cuda/bitz/tree/ticks.cuh` one-to-one.
pub(crate) const OP_BITZ_HEAD: u32 = 0;
pub(crate) const OP_COLUMNS: u32 = 1;
pub(crate) const OP_ROOTS: u32 = 2;
pub(crate) const OP_SLOTS: u32 = 3;
pub(crate) const OP_KECCAK_HEAD: u32 = 4;
pub(crate) const OP_KECCAK_LAYER: u32 = 5;
pub(crate) const OP_BEGIN_LAYER: u32 = 6;
pub(crate) const OP_BIND_INPUT: u32 = 7;
pub(crate) const OP_PROLOGUE: u32 = 8;
pub(crate) const OP_ROUND: u32 = 9;
pub(crate) const OP_CHILDREN: u32 = 10;
pub(crate) const OP_TERMINALS: u32 = 11;
pub(crate) const OP_CHECK: u32 = 12;
pub(crate) const OP_SELECTOR: u32 = 13;
pub(crate) const OP_BETA: u32 = 14;
pub(crate) const OP_LEAVES: u32 = 15;
pub(crate) const OP_NORMALIZE: u32 = 16;
pub(crate) const OP_KECCAK_TAIL: u32 = 17;
pub(crate) const OP_SPLIT: u32 = 18;
pub(crate) const OP_BIGINT_REGISTRATION: u32 = 19;
pub(crate) const OP_REGISTER_RAM: u32 = 20;
pub(crate) const OP_OUTER: u32 = 21;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub(crate) enum JointError {
    #[error("invalid schedule or producer geometry")]
    Geometry,
    #[error("plan exceeds T26 capacity ceiling")]
    Capacity,
    #[error("arithmetic or cursor overflow")]
    Overflow,
    #[cfg(test)]
    #[error("bounded least-nonce search exhausted")]
    GrindExhausted,
    #[error("invalid PoW difficulty or out-of-range nonce")]
    Difficulty,
    #[cfg(test)]
    #[error("round polynomial degree, width, or claim mismatch")]
    Polynomial,
    #[cfg(test)]
    #[error("combined terminal or claim equality failed")]
    Claim,
    #[error("out-of-order phase, duplicate bind, or missing receipt")]
    Order,
    #[error("stale, zero, or mismatched proof/layout generation")]
    Generation,
    #[error("lease out of bounds, misaligned, or overlapping")]
    Lease,
    #[error("device failure latched with code 0x{0:08x}")]
    DeviceLatch(u32),
    #[error("upstream producer failed: {0}")]
    Producer(String),
}

impl From<PlanError> for JointError {
    fn from(error: PlanError) -> Self {
        match error {
            PlanError::Geometry => Self::Geometry,
            PlanError::Difficulty => Self::Difficulty,
            PlanError::Overflow => Self::Overflow,
            PlanError::Capacity => Self::Capacity,
            #[cfg(test)]
            PlanError::Exhausted => Self::GrindExhausted,
            #[cfg(test)]
            PlanError::Polynomial => Self::Polynomial,
            #[cfg(test)]
            PlanError::Claim => Self::Claim,
        }
    }
}

#[cfg(test)]
impl JointError {
    pub(crate) const fn latch_code(&self) -> u32 {
        match self {
            Self::Order => TICK_ERR_ORDER,
            Self::Claim => TICK_ERR_CLAIM,
            Self::GrindExhausted | Self::Difficulty => TICK_ERR_GRIND,
            Self::Capacity | Self::Overflow | Self::Lease | Self::Geometry => TICK_ERR_BOUNDS,
            Self::Polynomial => TICK_ERR_POLY,
            Self::Generation => TICK_ERR_GENERATION,
            Self::DeviceLatch(code) => *code,
            Self::Producer(_) => TICK_ERR_UPSTREAM,
        }
    }
}

/// First-error device latch mirroring `bjc_ticks::latch_error`. Once nonzero,
/// subsequent writes are suppressed and the active generation is poisoned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ErrorLatch {
    code: u32,
}

impl ErrorLatch {
    pub(crate) const fn new() -> Self {
        Self { code: TICK_OK }
    }

    pub(crate) const fn code(self) -> u32 {
        self.code
    }

    pub(crate) const fn is_failed(self) -> bool {
        self.code != TICK_OK
    }

    pub(crate) fn latch(&mut self, code: u32) {
        if self.code == TICK_OK && code != TICK_OK {
            self.code = code;
        }
    }

    #[cfg(test)]
    pub(crate) fn latch_error(&mut self, error: &JointError) {
        self.latch(error.latch_code());
    }
}

/// Matches `bjc_ticks::TickCommand` (`cuda/bitz/tree/ticks.cuh`, 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeviceCommand {
    pub op: u32,
    pub bitz_layer: u8,
    pub keccak_layer: u8,
    pub writer: u8,
    pub step_bits: u8,
    pub arg0: u32,
    pub arg1: u32,
    pub bits: u32,
    pub fields_start: u32,
    pub fields_len: u32,
    pub nonces_start: u32,
    pub nonces_len: u32,
    pub challenges_start: u32,
    pub challenges_len: u32,
    pub vectors_start: u32,
    pub vectors_len: u32,
    pub reserved: [u32; 3],
}

const _: () = assert!(size_of::<DeviceCommand>() == 64);

impl DeviceCommand {
    pub(crate) fn from_command(cmd: &Command) -> Self {
        let (op, arg0, arg1, bits, step_bits) = match cmd.op {
            Op::BitzHead => (OP_BITZ_HEAD, 0, 0, 0, 0),
            Op::Columns { bits } => (OP_COLUMNS, 0, 0, bits, 0),
            Op::Roots => (OP_ROOTS, 0, 0, 0, 0),
            Op::Slots { bits } => (OP_SLOTS, 0, 0, bits, 0),
            Op::KeccakHead => (OP_KECCAK_HEAD, 0, 0, 0, 0),
            Op::KeccakLayer { rounds } => (OP_KECCAK_LAYER, rounds, 0, 0, 0),
            Op::BeginLayer(range) => (OP_BEGIN_LAYER, range.start, range.len, 0, 0),
            Op::BindInput => (OP_BIND_INPUT, 0, 0, 0, 0),
            Op::Prologue => (OP_PROLOGUE, 0, 0, 0, 0),
            Op::Round(r) => (
                OP_ROUND,
                r.index,
                r.degree,
                r.bits,
                step_code(r.bitz) | (step_code(r.keccak) << 4),
            ),
            Op::Children => (OP_CHILDREN, 0, 0, 0, 0),
            Op::Terminals => (OP_TERMINALS, 0, 0, 0, 0),
            Op::Check => (OP_CHECK, 0, 0, 0, 0),
            Op::Selector { bits } => (OP_SELECTOR, 0, 0, bits, 0),
            Op::Beta => (OP_BETA, 0, 0, 0, 0),
            Op::Leaves => (OP_LEAVES, 0, 0, 0, 0),
            Op::Normalize => (OP_NORMALIZE, 0, 0, 0, 0),
            Op::KeccakTail => (OP_KECCAK_TAIL, 0, 0, 0, 0),
            Op::Split => (OP_SPLIT, 0, 0, 0, 0),
            Op::BigintRegistration => (OP_BIGINT_REGISTRATION, 0, 0, 0, 0),
            Op::RegisterRam => (OP_REGISTER_RAM, 0, 0, 0, 0),
            Op::Outer => (OP_OUTER, 0, 0, 0, 0),
        };
        Self {
            op,
            bitz_layer: cmd.bitz.unwrap_or(ABSENT_LAYER),
            keccak_layer: cmd.keccak.unwrap_or(ABSENT_LAYER),
            writer: match cmd.writer {
                Writer::Bitz => 0,
                Writer::Shared => 1,
            },
            step_bits,
            arg0,
            arg1,
            bits,
            fields_start: cmd.fields.start,
            fields_len: cmd.fields.end - cmd.fields.start,
            nonces_start: cmd.nonces.start,
            nonces_len: cmd.nonces.end - cmd.nonces.start,
            challenges_start: cmd.challenges.start,
            challenges_len: cmd.challenges.end - cmd.challenges.start,
            vectors_start: cmd.vectors.start,
            vectors_len: cmd.vectors.end - cmd.vectors.start,
            reserved: [0; 3],
        }
    }

    /// Canonical receipt layer matching `bjc_ticks::expected_receipt_layer`.
    pub(crate) const fn expected_receipt_layer(&self) -> u32 {
        match self.op {
            OP_KECCAK_LAYER | OP_PROLOGUE | OP_TERMINALS | OP_BETA => self.keccak_layer as u32,
            OP_ROUND if self.keccak_layer != ABSENT_LAYER => self.keccak_layer as u32,
            _ if self.bitz_layer != ABSENT_LAYER => self.bitz_layer as u32,
            _ => self.keccak_layer as u32,
        }
    }

    /// Canonical receipt round matching `bjc_ticks::expected_receipt_round`.
    pub(crate) const fn expected_receipt_round(&self) -> u32 {
        match self.op {
            OP_ROUND => self.arg0,
            _ => 0,
        }
    }

    pub(crate) fn to_le_bytes(self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..4].copy_from_slice(&self.op.to_le_bytes());
        out[4] = self.bitz_layer;
        out[5] = self.keccak_layer;
        out[6] = self.writer;
        out[7] = self.step_bits;
        let words = [
            self.arg0,
            self.arg1,
            self.bits,
            self.fields_start,
            self.fields_len,
            self.nonces_start,
            self.nonces_len,
            self.challenges_start,
            self.challenges_len,
            self.vectors_start,
            self.vectors_len,
            self.reserved[0],
            self.reserved[1],
            self.reserved[2],
        ];
        for (i, w) in words.into_iter().enumerate() {
            out[8 + 4 * i..12 + 4 * i].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

const fn step_code(step: Step) -> u8 {
    match step {
        Step::Active => 0,
        Step::Last => 1,
        Step::Pad => 2,
        Step::Absent => 3,
    }
}

/// Matches `bjc_ticks::TickReceipt` (`cuda/bitz/tree/ticks.cuh`, 32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeviceReceipt {
    pub generation: u64,
    pub command_index: u32,
    pub op: u32,
    pub layer: u32,
    pub round: u32,
    pub status: u32,
    pub count: u32,
}

const _: () = assert!(size_of::<DeviceReceipt>() == 32);

/// Matches `bjc_ticks::TickCursorCounts` (`cuda/bitz/tree/ticks.cuh`, 28 bytes).
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeviceCursorCounts {
    pub bitz_fields: u32,
    pub bitz_nonces: u32,
    pub shared_fields: u32,
    pub shared_nonces: u32,
    pub challenges: u32,
    pub vectors: u32,
    pub receipts: u32,
}

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
const _: () = assert!(size_of::<DeviceCursorCounts>() == 28);

/// Matches `bjc_ticks::TickHeader` (`cuda/bitz/tree/ticks.cuh`, 80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeviceHeader {
    pub proof_generation: u64,
    pub layout_generation: u64,
    pub cut_id: u64,
    pub invocation_id: u64,
    pub expected_commands: u32,
    pub expected_bitz_fields: u32,
    pub expected_bitz_nonces: u32,
    pub expected_shared_fields: u32,
    pub expected_shared_nonces: u32,
    pub expected_challenges: u32,
    pub expected_vectors: u32,
    pub expected_layers: u32,
    pub ticked_mask: u32,
    pub flags: u32,
    pub reserved: [u32; 2],
}

const _: () = assert!(size_of::<DeviceHeader>() == 80);

impl DeviceHeader {
    pub(crate) fn to_le_bytes(self) -> [u8; 80] {
        let mut out = [0u8; 80];
        let u64s = [
            self.proof_generation,
            self.layout_generation,
            self.cut_id,
            self.invocation_id,
        ];
        for (i, w) in u64s.into_iter().enumerate() {
            out[8 * i..8 * (i + 1)].copy_from_slice(&w.to_le_bytes());
        }
        let u32s = [
            self.expected_commands,
            self.expected_bitz_fields,
            self.expected_bitz_nonces,
            self.expected_shared_fields,
            self.expected_shared_nonces,
            self.expected_challenges,
            self.expected_vectors,
            self.expected_layers,
            self.ticked_mask,
            self.flags,
            self.reserved[0],
            self.reserved[1],
        ];
        for (i, w) in u32s.into_iter().enumerate() {
            out[32 + 4 * i..36 + 4 * i].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Checked 256-byte-aligned byte lease inside an arena allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LeaseRange {
    pub owner: &'static str,
    pub offset: u64,
    pub bytes: u64,
}

impl LeaseRange {
    pub(crate) fn new(owner: &'static str, offset: u64, bytes: u64) -> Result<Self, JointError> {
        if bytes == 0 || !offset.is_multiple_of(ARENA_ALIGN) || offset.checked_add(bytes).is_none()
        {
            return Err(JointError::Lease);
        }
        Ok(Self {
            owner,
            offset,
            bytes,
        })
    }

    pub(crate) fn end(self) -> Option<u64> {
        self.offset.checked_add(self.bytes)
    }

    pub(crate) fn overlaps(self, other: Self) -> bool {
        let (Some(a_end), Some(b_end)) = (self.end(), other.end()) else {
            return true;
        };
        self.offset < b_end && other.offset < a_end
    }
}

/// Checked 256-byte-aligned subranges within the 1 MiB joint schedule lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScheduleArenaLayout {
    pub plan: LeaseRange,
    pub control: LeaseRange,
    pub ledger: LeaseRange,
    pub drain: LeaseRange,
    pub diagnostics: Option<LeaseRange>,
    pub total_bytes: u64,
}

impl ScheduleArenaLayout {
    pub(crate) fn pack(base: u64, diagnostics: bool) -> Result<Self, JointError> {
        if !base.is_multiple_of(ARENA_ALIGN) {
            return Err(JointError::Lease);
        }
        let plan = LeaseRange::new("t.plan", base, PLAN_REGION_BYTES)?;
        let control_off = plan.end().ok_or(JointError::Overflow)?;
        let control = LeaseRange::new("t.control", control_off, CONTROL_REGION_BYTES)?;
        let ledger_off = control.end().ok_or(JointError::Overflow)?;
        let ledger = LeaseRange::new("t.ledger", ledger_off, LEDGER_REGION_BYTES)?;
        let drain_off = ledger.end().ok_or(JointError::Overflow)?;
        let drain = LeaseRange::new("t.drain", drain_off, DRAIN_REGION_BYTES)?;
        let mut end = drain.end().ok_or(JointError::Overflow)?;
        let diag = if diagnostics {
            let range = LeaseRange::new("t.diagnostics", end, DIAGNOSTIC_REGION_BYTES)?;
            end = range.end().ok_or(JointError::Overflow)?;
            Some(range)
        } else {
            None
        };
        let total_bytes = end.checked_sub(base).ok_or(JointError::Overflow)?;
        if total_bytes > LEASE_LIMIT_BYTES {
            return Err(JointError::Capacity);
        }
        Ok(Self {
            plan,
            control,
            ledger,
            drain,
            diagnostics: diag,
            total_bytes,
        })
    }
}

/// Structural capture identity aligned with Stage A's `CaptureKey` / `Manifest`.
/// Excludes per-invocation `proof_generation`, `cut_id`, `q`, live counts, and
/// coordinates so the captured graph is reused across proofs on the same
/// allocation binding and invalidated on `layout_generation` change.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct JointCaptureKey {
    pub device: u32,
    pub context: usize,
    pub program_digest: [u8; 32],
    pub key_digest: [u8; 32],
    pub suite: HashSuite,
    pub route: u32,
    pub version: u32,
    pub launch_abi: u32,
    pub layout_generation: u64,
    pub bindings: Vec<(u64, u64)>,
    pub device_bindings: Vec<u64>,
    pub presence_mask: u64,
    pub ticked_mask: u32,
    pub slot_log: u8,
    pub column_log: u8,
    pub forest_count: u8,
    pub degrees: Vec<u32>,
    pub keccak_layer_rounds: Vec<u32>,
    pub op_codes: Vec<u32>,
    pub active_grind_bits: Vec<u32>,
}

/// Fresh per-invocation metadata validated on every replay outside [`JointCaptureKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JointInvocation {
    pub proof_generation: u64,
    pub layout_generation: u64,
    pub cut_id: u64,
    pub invocation_id: u64,
    pub arena_capacity: u64,
}

impl JointInvocation {
    pub(crate) fn validate(
        self,
        expected_layout: u64,
        leases: &[LeaseRange],
    ) -> Result<(), JointError> {
        if self.proof_generation == 0
            || self.layout_generation == 0
            || self.layout_generation != expected_layout
        {
            return Err(JointError::Generation);
        }
        for &lease in leases {
            let end = lease.end().ok_or(JointError::Lease)?;
            if lease.owner.is_empty()
                || lease.bytes == 0
                || !lease.offset.is_multiple_of(ARENA_ALIGN)
                || end > self.arena_capacity
            {
                return Err(JointError::Lease);
            }
        }
        for (i, &first) in leases.iter().enumerate() {
            for &second in &leases[i + 1..] {
                if first.overlaps(second) {
                    return Err(JointError::Lease);
                }
            }
        }
        Ok(())
    }
}

/// Transfer byte accounting per chunk.
/// Joint ticks require warm H2D = 0, intermediate D2H = 0, non-proof D2H = 0.
#[expect(
    clippy::struct_field_names,
    reason = "explicit byte unit avoids confusion with command and field counts"
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TransferCounters {
    pub cold_h2d_bytes: u64,
    pub warm_h2d_bytes: u64,
    pub intermediate_d2h_bytes: u64,
    pub non_proof_d2h_bytes: u64,
    pub proof_drain_bytes: u64,
    pub receipt_drain_bytes: u64,
}

impl TransferCounters {
    /// Validate T's transfer invariants: warm H2D = 0, intermediate D2H = 0,
    /// non-proof D2H = 0, and proof drain matches the planned byte count.
    pub(crate) fn check_invariants(
        self,
        reused: bool,
        expected_drain_bytes: u64,
    ) -> Result<(), JointError> {
        if (reused && self.warm_h2d_bytes != 0)
            || self.intermediate_d2h_bytes != 0
            || self.non_proof_d2h_bytes != 0
            || self.proof_drain_bytes != expected_drain_bytes
        {
            return Err(JointError::Order);
        }
        Ok(())
    }
}

/// Physical graph launch counters after pre-capture pruning (Contract v4 Decision 4).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaunchCounters {
    pub submissions: usize,
    pub kernels: usize,
    pub pruned_sections: usize,
    pub pruned_jobs: usize,
}

/// Explicit absence receipt when no bigint bridge registration is scheduled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AbsenceReceipt {
    generation: u64,
}

impl AbsenceReceipt {
    pub(crate) fn new(generation: u64) -> Self {
        Self { generation }
    }

    pub(crate) fn generation(self) -> u64 {
        self.generation
    }
}

/// Proves Xbigint registration ran on the post-split (shared) or pre-K (unshared) cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RegistrationReceipt {
    generation: u64,
}

impl RegistrationReceipt {
    pub(crate) fn new(generation: u64) -> Self {
        Self { generation }
    }

    pub(crate) fn generation(self) -> u64 {
        self.generation
    }
}

/// Typed bridge handoff required by K RAM registration node 7.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BridgeExit {
    Absent(AbsenceReceipt),
    Registered(RegistrationReceipt),
}

impl BridgeExit {
    pub(crate) fn generation(self) -> u64 {
        match self {
            Self::Absent(r) => r.generation,
            Self::Registered(r) => r.generation,
        }
    }
}
