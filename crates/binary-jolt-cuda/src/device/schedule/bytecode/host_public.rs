use std::ffi::c_void;
use std::sync::Arc;

use binary_jolt_arith::bytecode::{variant_code, Grid};
use binary_jolt_arith::Bytecode;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::claims::bytecode_read::BytecodeConsumer;
use binary_jolt_verifier::public::bytecode::HaltSuccessor;
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddress, BytecodeReadAddressChallenges,
};
use jolt_field::F128;
use rayon::prelude::*;

use super::super::ScheduleError;
use crate::device::expand::TraceOrigin;
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status};
use crate::device::StreamInputs;

pub(super) const COMPACT_THRESHOLD: usize = 1 << 14;

const WORD_LUT_ENTRIES: u64 = 2048;
const WORD_LUTS: u64 = 4;
const VARIANTS: usize = 128;
const REGISTERS: usize = 64;
const CONSUMERS: usize = 4;
const LUT_FIELDS: usize =
    (WORD_LUT_ENTRIES * WORD_LUTS) as usize + 2 * VARIANTS + 4 * REGISTERS + CONSUMERS + 1;

#[derive(Debug)]
pub(super) struct CompactRows {
    pub(super) fields: Vec<F128>,
    grid: Grid,
    consumers: Vec<BytecodeConsumer>,
}

#[derive(Debug)]
pub(super) struct CompactPublic {
    pub(super) rows: Arc<CompactRows>,
    pub(super) lut: Vec<F128>,
    halt: [u64; 3],
}

impl CompactPublic {
    pub(super) fn build(
        bytecode: &Bytecode,
        relation: &BytecodeReadAddress<F128>,
        challenges: &BytecodeReadAddressChallenges<F128>,
        cache: Option<(&StreamInputs, &TraceOrigin)>,
    ) -> Result<Option<Self>, ScheduleError> {
        let shape = || ScheduleError::at(0, Failure::TableShape);
        if bytecode.rows().len() < COMPACT_THRESHOLD {
            return Ok(None);
        }
        let weights = relation.public_weights(challenges).map_err(|_| shape())?;
        let parts = weights.numerical_parts();
        let consumers = challenges.consumers();
        if weights.configuration() != bytecode.configuration() {
            return Err(shape());
        }
        if consumers.len() > CONSUMERS.ilog2() as usize
            || parts.variants.len() >= VARIANTS
            || parts.registers.iter().any(|table| table.len() > REGISTERS)
        {
            return Ok(None);
        }

        let pack_rows = || {
            let _span = tracing::info_span!("cuda.memory.bytecode.pack_rows").entered();
            let mut fields = vec![F128::from_raw(0); 2 * bytecode.rows().len()];
            let packed = fields
                .par_chunks_exact_mut(2)
                .zip(bytecode.rows().par_iter())
                .enumerate()
                .try_for_each(|(index, (packed, row))| {
                    let variant = u64::from(variant_code(row.variant));
                    let pc = bytecode.pc_at_index(index)?;
                    let mut operands = variant;
                    if variant != 0 {
                        let _ = parts.variants.get(variant as usize - 1)?;
                        for (slot, (reg, table)) in [row.rs1, row.rs2, row.rd]
                            .into_iter()
                            .zip(parts.registers)
                            .enumerate()
                        {
                            // Rd indexes both the read and write maps.
                            let _ = table.get(usize::from(reg))?;
                            operands |= u64::from(reg) << (8 + 6 * slot);
                        }
                        let _ = parts.registers[3].get(usize::from(row.rd))?;
                        for (slot, (consumer, _)) in consumers.iter().enumerate() {
                            let bit = consumer.row_value(row);
                            if bit > 1 {
                                return None;
                            }
                            operands |= u64::from(bit) << (26 + slot);
                        }
                    }
                    let pack = |lo, hi| F128::from_raw(u128::from(lo) | (u128::from(hi) << 64));
                    packed.copy_from_slice(&[pack(pc, row.imm), pack(row.pc_plus_imm, operands)]);
                    Some(())
                });
            packed?;
            Some(CompactRows {
                fields,
                grid: *bytecode.grid(),
                consumers: consumers.iter().map(|&(claim, _)| claim).collect(),
            })
        };
        let rows = match cache {
            Some((cache, origin)) => {
                if origin.layout.configuration() != bytecode.configuration()
                    || &cache.origin(&origin.layout, bytecode.rows())? != origin
                {
                    return Err(shape());
                }
                cache.prepared(origin, pack_rows)
            }
            None => pack_rows().map(Arc::new),
        };
        let Some(rows) = rows else {
            return Ok(None);
        };
        if rows.grid != *bytecode.grid()
            || !rows
                .consumers
                .iter()
                .copied()
                .eq(consumers.iter().map(|&(claim, _)| claim))
        {
            return Err(shape());
        }

        let mut fields = Vec::with_capacity(LUT_FIELDS);
        for weights in parts.word_weights {
            for weights in weights.as_chunks::<8>().0 {
                let mut table = [F128::from_raw(0); 256];
                for (bit, &weight) in weights.iter().enumerate() {
                    let (prefix, suffix) = table.split_at_mut(1 << bit);
                    for (target, value) in suffix.iter_mut().zip(prefix) {
                        *target = *value + weight;
                    }
                }
                fields.extend(table);
            }
        }
        for column in 0..2 {
            fields.push(F128::from_raw(0));
            fields.extend(parts.variants.iter().map(|entry| entry[column]));
            fields.extend(std::iter::repeat_n(
                F128::from_raw(0),
                VARIANTS - 1 - parts.variants.len(),
            ));
        }
        for table in parts.registers {
            fields.extend_from_slice(table);
            fields.extend(std::iter::repeat_n(
                F128::from_raw(0),
                REGISTERS - table.len(),
            ));
        }
        fields.extend((0..CONSUMERS).map(|mask| {
            consumers
                .iter()
                .enumerate()
                .filter(|(bit, _)| mask & (1 << bit) != 0)
                .map(|(_, (_, coefficient))| *coefficient)
                .fold(F128::from_raw(0), |sum, coefficient| sum + coefficient)
        }));
        fields.push(parts.scalars[0]);
        Ok(Some(Self {
            rows,
            lut: fields,
            halt: relation.halt().map_or([0; 3], HaltSuccessor::recipe),
        }))
    }

    pub(super) fn fits(&self, rows: usize, capacity: usize) -> bool {
        self.rows.fields.len() == 2 * rows
            && self.lut.len() == LUT_FIELDS
            && self.lut.len() <= capacity
    }

    pub(super) fn args(
        &self,
        packed: *const c_void,
        lut: *const c_void,
        output: *const c_void,
        rows: usize,
    ) -> PublicArgs {
        PublicArgs {
            packed,
            lut,
            output,
            rows: rows as u64,
            halt: self.halt,
        }
    }
}

#[repr(C)]
pub(crate) struct PublicArgs {
    packed: *const c_void,
    lut: *const c_void,
    output: *const c_void,
    rows: u64,
    halt: [u64; 3],
}

const _: () = assert!(size_of::<PublicArgs>() == 56);

#[cfg(feature = "cuda")]
pub(super) unsafe fn launch_public(args: &PublicArgs, stream: Handle) -> Status {
    extern "C" {
        fn bjg_bytecode_public(args: *const PublicArgs, stream: Handle) -> Status;
    }
    crate::device::telemetry::called("bjg_bytecode_public");
    // SAFETY: the caller leases the input bank and public destination through the graph.
    unsafe { bjg_bytecode_public(args, stream) }
}

#[cfg(not(feature = "cuda"))]
pub(super) unsafe fn launch_public(_: &PublicArgs, _: Handle) -> Status {
    ERROR_NO_DEVICE
}
