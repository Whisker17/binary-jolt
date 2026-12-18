//! Single proof drain verification and wire assembly.
//! Never reads back intermediate state, lengths, or challenges; only drains
//! fixed-size proof fields (16 B/field) and raw nonce slots (4 B/nonce for B
//! and shared ticks) after the single completion fence.

use binary_jolt_verifier::bitz::exponent::proof::ProofWriter;
#[cfg(test)]
use binary_jolt_verifier::grinding::GrindBits;
use jolt_field::F128;

use super::super::ticks::Writer;
#[cfg(feature = "cuda")]
use super::abi::DeviceCursorCounts;
use super::abi::{DeviceReceipt, ErrorLatch, JointError, TransferCounters, TICK_OK};
use super::plan::JointPlan;

/// Fixed-size resident proof drain buffer populated during one joint execution.
/// Fields are written directly into B and shared tick windows; positive-site
/// nonces occupy 4 bytes each (`u32` little-endian) until final host encoding.
#[derive(Clone, Debug)]
pub(crate) struct ResidentDrain {
    pub generation: u64,
    pub status: ErrorLatch,
    pub bitz_fields: Vec<F128>,
    pub bitz_nonces: Vec<u32>,
    pub shared_fields: Vec<F128>,
    pub shared_nonces: Vec<u32>,
    pub ledger: Vec<DeviceReceipt>,
    pub bitz_field_cursor: u32,
    pub bitz_nonce_cursor: u32,
    pub shared_field_cursor: u32,
    pub shared_nonce_cursor: u32,
    pub challenge_cursor: u32,
    pub vector_cursor: u32,
}

impl ResidentDrain {
    #[cfg(test)]
    pub(crate) fn new(plan: &JointPlan, generation: u64) -> Self {
        Self {
            generation,
            status: ErrorLatch::new(),
            bitz_fields: vec![F128::default(); plan.field_count(Writer::Bitz) as usize],
            bitz_nonces: vec![0u32; plan.nonce_count(Writer::Bitz) as usize],
            shared_fields: vec![F128::default(); plan.field_count(Writer::Shared) as usize],
            shared_nonces: vec![0u32; plan.nonce_count(Writer::Shared) as usize],
            ledger: vec![DeviceReceipt::default(); plan.device_commands().len()],
            bitz_field_cursor: 0,
            bitz_nonce_cursor: 0,
            shared_field_cursor: 0,
            shared_nonce_cursor: 0,
            challenge_cursor: 0,
            vector_cursor: 0,
        }
    }

    /// Decode a completed device proof drain, actual kernel-written cursor
    /// counters, and ledger buffer into [`ResidentDrain`].
    #[cfg(feature = "cuda")]
    pub(crate) fn from_device_bytes(
        plan: &JointPlan,
        generation: u64,
        status_code: u32,
        cursors: DeviceCursorCounts,
        bitz_wire: &[u8],
        shared_wire: &[u8],
        ledger_bytes: &[u8],
    ) -> Result<Self, JointError> {
        let mut status = ErrorLatch::new();
        status.latch(status_code);
        if status.is_failed() {
            return Err(JointError::DeviceLatch(status.code()));
        }
        let bf_count = plan.field_count(Writer::Bitz) as usize;
        let bn_count = plan.nonce_count(Writer::Bitz) as usize;
        let sf_count = plan.field_count(Writer::Shared) as usize;
        let sn_count = plan.nonce_count(Writer::Shared) as usize;
        let cmd_count = plan.device_commands().len();
        if cursors.receipts as usize != cmd_count
            || bitz_wire.len() != bf_count * 16 + bn_count * 4
            || shared_wire.len() != sf_count * 16 + sn_count * 4
            || ledger_bytes.len() != cmd_count * 32
        {
            return Err(JointError::Order);
        }
        let (bf_raw, bn_raw) = bitz_wire.split_at(bf_count * 16);
        let (sf_raw, sn_raw) = shared_wire.split_at(sf_count * 16);
        let decode_fields = |raw: &[u8]| -> Vec<F128> {
            raw.as_chunks::<16>()
                .0
                .iter()
                .map(|c| F128::from_raw(u128::from_le_bytes(*c)))
                .collect()
        };
        let decode_nonces = |raw: &[u8]| -> Vec<u32> {
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };
        let ledger = ledger_bytes
            .as_chunks::<32>()
            .0
            .iter()
            .map(|c| DeviceReceipt {
                generation: u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
                command_index: u32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                op: u32::from_le_bytes([c[12], c[13], c[14], c[15]]),
                layer: u32::from_le_bytes([c[16], c[17], c[18], c[19]]),
                round: u32::from_le_bytes([c[20], c[21], c[22], c[23]]),
                status: u32::from_le_bytes([c[24], c[25], c[26], c[27]]),
                count: u32::from_le_bytes([c[28], c[29], c[30], c[31]]),
            })
            .collect();
        Ok(Self {
            generation,
            status,
            bitz_fields: decode_fields(bf_raw),
            bitz_nonces: decode_nonces(bn_raw),
            shared_fields: decode_fields(sf_raw),
            shared_nonces: decode_nonces(sn_raw),
            ledger,
            bitz_field_cursor: cursors.bitz_fields,
            bitz_nonce_cursor: cursors.bitz_nonces,
            shared_field_cursor: cursors.shared_fields,
            shared_nonce_cursor: cursors.shared_nonces,
            challenge_cursor: cursors.challenges,
            vector_cursor: cursors.vectors,
        })
    }

    /// Poison scratch buffers in place so warm reuse tests can prove no stale
    /// bytes survive into a subsequent generation.
    #[cfg(test)]
    pub(crate) fn poison(&mut self) {
        for slot in &mut self.bitz_fields {
            *slot = F128::from_raw(u128::MAX);
        }
        for slot in &mut self.shared_fields {
            *slot = F128::from_raw(u128::MAX);
        }
        self.bitz_nonces.fill(u32::MAX);
        self.shared_nonces.fill(u32::MAX);
        self.ledger.fill(DeviceReceipt {
            generation: u64::MAX,
            command_index: u32::MAX,
            op: u32::MAX,
            layer: u32::MAX,
            round: u32::MAX,
            status: u32::MAX,
            count: u32::MAX,
        });
    }

    #[cfg(test)]
    pub(crate) fn reset_for_generation(&mut self, plan: &JointPlan, generation: u64) {
        self.generation = generation;
        self.status = ErrorLatch::new();
        self.bitz_fields
            .resize(plan.field_count(Writer::Bitz) as usize, F128::default());
        self.bitz_nonces
            .resize(plan.nonce_count(Writer::Bitz) as usize, 0);
        self.shared_fields
            .resize(plan.field_count(Writer::Shared) as usize, F128::default());
        self.shared_nonces
            .resize(plan.nonce_count(Writer::Shared) as usize, 0);
        self.ledger.clear();
        self.ledger
            .resize(plan.device_commands().len(), DeviceReceipt::default());
        self.bitz_field_cursor = 0;
        self.bitz_nonce_cursor = 0;
        self.shared_field_cursor = 0;
        self.shared_nonce_cursor = 0;
        self.challenge_cursor = 0;
        self.vector_cursor = 0;
    }

    #[cfg(test)]
    pub(crate) fn write_fields(
        &mut self,
        writer: Writer,
        start: u32,
        values: &[F128],
    ) -> Result<(), JointError> {
        if self.status.is_failed() {
            return Err(JointError::DeviceLatch(self.status.code()));
        }
        let end = start
            .checked_add(u32::try_from(values.len()).map_err(|_| JointError::Overflow)?)
            .ok_or(JointError::Overflow)?;
        let (buf, cursor) = match writer {
            Writer::Bitz => (&mut self.bitz_fields, &mut self.bitz_field_cursor),
            Writer::Shared => (&mut self.shared_fields, &mut self.shared_field_cursor),
        };
        if start != *cursor || end as usize > buf.len() {
            self.status.latch_error(&JointError::Order);
            return Err(JointError::Order);
        }
        buf[start as usize..end as usize].copy_from_slice(values);
        *cursor = end;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn write_nonce(
        &mut self,
        writer: Writer,
        start: u32,
        bits: u32,
        nonce: Option<u64>,
    ) -> Result<(), JointError> {
        if self.status.is_failed() {
            return Err(JointError::DeviceLatch(self.status.code()));
        }
        if bits == 0 {
            if nonce.is_some() {
                self.status.latch_error(&JointError::Difficulty);
                return Err(JointError::Difficulty);
            }
            return Ok(());
        }
        let bound = GrindBits::new(bits)
            .ok_or(JointError::Difficulty)?
            .nonce_bound();
        let value = nonce.ok_or(JointError::GrindExhausted)?;
        if value >= bound {
            self.status.latch_error(&JointError::Difficulty);
            return Err(JointError::Difficulty);
        }
        let raw = u32::try_from(value).map_err(|_| JointError::Difficulty)?;
        let (buf, cursor) = match writer {
            Writer::Bitz => (&mut self.bitz_nonces, &mut self.bitz_nonce_cursor),
            Writer::Shared => (&mut self.shared_nonces, &mut self.shared_nonce_cursor),
        };
        let end = start.checked_add(1).ok_or(JointError::Overflow)?;
        if start != *cursor || end as usize > buf.len() {
            self.status.latch_error(&JointError::Order);
            return Err(JointError::Order);
        }
        buf[start as usize] = raw;
        *cursor = end;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn record_receipt(
        &mut self,
        command_index: usize,
        op: u32,
        layer: u32,
        round: u32,
    ) -> Result<(), JointError> {
        if self.status.is_failed() {
            return Err(JointError::DeviceLatch(self.status.code()));
        }
        let entry = self
            .ledger
            .get_mut(command_index)
            .ok_or(JointError::Order)?;
        if entry.count != 0 {
            self.status.latch_error(&JointError::Order);
            return Err(JointError::Order);
        }
        *entry = DeviceReceipt {
            generation: self.generation,
            command_index: command_index as u32,
            op,
            layer,
            round,
            status: TICK_OK,
            count: 1,
        };
        Ok(())
    }
}

/// Verified and canonically encoded proof ranges emitted by the single drain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EncodedDrain {
    pub bitz_bytes: Vec<u8>,
    pub tick_bytes: Vec<u8>,
    pub transfers: TransferCounters,
}

/// Validate the completion status latch, proof generation, cursor endpoints,
/// and per-command completion ledger (exact multiplicity == 1), then encode
/// fields and inline little-endian nonces via [`ProofWriter`].
/// Publishes zero bytes on any error.
pub(crate) fn drain_and_encode(
    plan: &JointPlan,
    drain: &ResidentDrain,
    expected_generation: u64,
    reused: bool,
    mut transfers: TransferCounters,
) -> Result<EncodedDrain, JointError> {
    if drain.status.is_failed() {
        return Err(JointError::DeviceLatch(drain.status.code()));
    }
    if expected_generation == 0 || drain.generation != expected_generation {
        return Err(JointError::Generation);
    }
    if drain.bitz_field_cursor != plan.field_count(Writer::Bitz)
        || drain.bitz_nonce_cursor != plan.nonce_count(Writer::Bitz)
        || drain.shared_field_cursor != plan.field_count(Writer::Shared)
        || drain.shared_nonce_cursor != plan.nonce_count(Writer::Shared)
        || drain.challenge_cursor != plan.challenge_count()
        || drain.vector_cursor != plan.vector_count()
    {
        return Err(JointError::Order);
    }
    let expected_cmds = plan.device_commands();
    if drain.ledger.len() != expected_cmds.len() {
        return Err(JointError::Order);
    }
    for (index, (receipt, cmd)) in drain.ledger.iter().zip(expected_cmds).enumerate() {
        if receipt.generation != expected_generation
            || receipt.command_index != index as u32
            || receipt.op != cmd.op
            || receipt.layer != cmd.expected_receipt_layer()
            || receipt.round != cmd.expected_receipt_round()
            || receipt.status != TICK_OK
            || receipt.count != 1
        {
            return Err(JointError::Order);
        }
    }
    let bitz_bytes = encode_section(&drain.bitz_fields, &drain.bitz_nonces, plan, Writer::Bitz)?;
    let tick_bytes = encode_section(
        &drain.shared_fields,
        &drain.shared_nonces,
        plan,
        Writer::Shared,
    )?;
    let drained_bytes = plan.total_tick_and_bitz_drain_bytes();
    let actual_bytes = (drain.bitz_fields.len() + drain.shared_fields.len()) as u64 * 16
        + (drain.bitz_nonces.len() + drain.shared_nonces.len()) as u64 * 4;
    if actual_bytes != drained_bytes {
        return Err(JointError::Order);
    }
    transfers.proof_drain_bytes = drained_bytes;
    transfers.check_invariants(reused, drained_bytes)?;
    Ok(EncodedDrain {
        bitz_bytes,
        tick_bytes,
        transfers,
    })
}

fn encode_section(
    fields: &[F128],
    raw_nonces: &[u32],
    plan: &JointPlan,
    section: Writer,
) -> Result<Vec<u8>, JointError> {
    let mut writer = ProofWriter::default();
    let bits = plan.nonce_bits(section);
    if raw_nonces.len() != bits.len() || fields.len() != plan.field_count(section) as usize {
        return Err(JointError::Order);
    }
    for command in plan.commands().iter().filter(|c| c.writer == section) {
        let range = command.fields.start as usize..command.fields.end as usize;
        writer.values(fields.get(range).ok_or(JointError::Order)?);
        for i in command.nonces.clone() {
            let width = *bits.get(i as usize).ok_or(JointError::Order)?;
            let raw = *raw_nonces.get(i as usize).ok_or(JointError::Order)?;
            writer
                .nonce(width, Some(u64::from(raw)))
                .map_err(|_| JointError::Difficulty)?;
        }
    }
    Ok(writer.finish())
}
