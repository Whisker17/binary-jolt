use super::{BinaryJoltWitness, ReplayBits};
use crate::error::BinaryJoltProverError;
use crate::key::StaticBytecode;
use binary_jolt_arith::{BitsRow, Layout};
use binary_jolt_pcs::par_collect_arc;
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryLayout};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::Arc;

impl BinaryJoltWitness {
    /// Generates unconstrained seeded rows and replays their XOR updates for protocol fixtures.
    /// Geometry, an empty bytecode, inadmissible store addresses and RAM-allocation failures are
    /// typed errors.
    pub fn synthetic(
        seed: u64,
        layout: Layout,
        bytecode: StaticBytecode,
        memory_layout: &MemoryLayout,
        initial_ram: Vec<(u64, u64)>,
        log_T: usize,
    ) -> Result<Self, BinaryJoltProverError> {
        let count = 1_usize
            .checked_shl(u32::try_from(log_T).unwrap_or(u32::MAX))
            .ok_or(BinaryJoltProverError::TraceDimension { log_T })?;
        let valid: Vec<_> = bytecode
            .bytecode()
            .rows()
            .iter()
            .enumerate()
            .filter(|(_, r)| r.variant.is_some())
            .collect();
        if valid.is_empty() {
            return Err(BinaryJoltProverError::EmptyBytecode);
        }
        let io_start = memory_layout.remapped_word_address(memory_layout.input_start)?;
        let io_end = memory_layout.remapped_word_address(RAM_START_ADDRESS)?;
        let output_start = memory_layout.remapped_word_address(memory_layout.output_start)?;
        let output_end = memory_layout.remapped_word_address(memory_layout.output_end)?;
        let limit = 1_u64 << layout.log_K_ram();
        let ordinary = (0..io_start.min(limit))
            .chain(output_start..output_end.min(limit))
            .chain(io_end..limit)
            .next()
            .ok_or(BinaryJoltProverError::StoreAddress)?;
        let mut rng = StdRng::seed_from_u64(seed);
        let final_ram = Self::initial_state(&layout, &initial_ram)?;
        let mut bits = par_collect_arc(count << layout.log_sheets(), |_| [0; 4]);
        let rows = Arc::get_mut(&mut bits).ok_or(BinaryJoltProverError::SharedBuffer)?;
        for cycle in 0..count {
            let (index, row) = *valid
                .get(rng.gen_range(0..valid.len()))
                .ok_or(BinaryJoltProverError::EmptyBytecode)?;
            let mut committed = rng.gen::<BitsRow>();
            layout.write_bytecode_index(&mut committed, index as u64)?;
            let address = if row.variant.is_some_and(|v| v.is_store()) {
                ordinary
            } else if row.variant.is_some_and(|v| v.access().is_some()) {
                rng.gen_range(0..limit)
            } else {
                0
            };
            layout.write_ram_index(&mut committed, address)?;
            layout.write_pos(&mut committed, rng.gen_range(0..64))?;
            rows[cycle] = committed;
            for sheet in 1..1 << layout.log_sheets() {
                layout.write_bytecode_index_in_sheet(
                    &mut rows[sheet * count + cycle],
                    index as u64,
                    sheet,
                )?;
            }
        }
        let final_pc = valid
            .get(rng.gen_range(0..valid.len()))
            .ok_or(BinaryJoltProverError::EmptyBytecode)?
            .1
            .pc;
        Self::prepare_with_ram(
            layout,
            bytecode,
            ReplayBits::Retained(bits),
            initial_ram,
            final_ram,
            final_pc,
        )?
        .replay(None)?
        .rebuild_records()
    }
}
