use super::{ram::SourceMemory, MemoryAccess, SourceCpu, SourceProgram};
use binary_jolt_isa::SourceTraceError;
use common::constants::RAM_START_ADDRESS;
use jolt_riscv::{RamAccess, RamWrite};

#[derive(Clone, Copy)]
pub(in crate::source_trace) struct RamAccessBounds {
    pub(in crate::source_trace) bytes: u64,
    pub(in crate::source_trace) store_floor: u64,
    pub(in crate::source_trace) allow_misaligned: bool,
}

impl SourceProgram {
    pub(super) fn source_ram(&self, memory: &SourceMemory) -> Option<RamAccessBounds> {
        let layout = &memory.jolt_device.memory_layout;
        Some(RamAccessBounds {
            bytes: layout
                .heap_end
                .checked_sub(RAM_START_ADDRESS)?
                .min(memory.data.access_bytes()),
            store_floor: memory.store_floor(self.table.code_end())?,
            allow_misaligned: memory.source_misaligned_accesses,
        })
    }

    #[cold]
    #[inline(never)]
    pub(in crate::source_trace) fn checked_memory_access(
        &self,
        cpu: &mut SourceCpu,
        index: u32,
        base: u64,
        value: u64,
    ) -> Result<(RamAccess, Option<u64>, Option<RamWrite>), SourceTraceError> {
        self.memory_access_with_second_word(cpu, index, base, value)
    }

    #[cfg(all(test, feature = "transpile-experimental"))]
    #[inline(always)]
    pub(crate) fn memory_access(
        &self,
        cpu: &mut SourceCpu,
        index: u32,
        base: u64,
        value: u64,
    ) -> Result<(RamAccess, Option<u64>), SourceTraceError> {
        self.memory_access_with_second_word(cpu, index, base, value)
            .map(|(access, loaded, _)| (access, loaded))
    }

    #[inline(always)]
    pub(crate) fn memory_access_with_second_word(
        &self,
        cpu: &mut SourceCpu,
        index: u32,
        base: u64,
        value: u64,
    ) -> Result<(RamAccess, Option<u64>, Option<RamWrite>), SourceTraceError> {
        let instruction = &self.instructions[index as usize];
        let pc = instruction.instruction.address();
        let operands = &instruction.operands;
        let Some(access) = instruction.access() else {
            return Ok((RamAccess::NoOp, None, None));
        };
        Ok({
            let (width, store) = match access {
                MemoryAccess::Load { width, .. } => (width, false),
                MemoryAccess::Store { width } => (width, true),
            };
            let ea = base.wrapping_add(operands.imm as u64);
            if !cpu.ram.source_misaligned_accesses && !ea.is_multiple_of(u64::from(width.bytes())) {
                return Err(SourceTraceError::MisalignedAccess {
                    pc,
                    address: ea,
                    width: width.bytes(),
                });
            }
            let address = ea & !7;
            let straddles = (ea & 7) + u64::from(width.bytes()) > 8;
            let last_address = ea
                .checked_add(u64::from(width.bytes()) - 1)
                .ok_or(SourceTraceError::OutOfBounds { pc, address: ea })?;
            let admitted = if store {
                // The canary can start inside a word, even for an aligned store.
                (ea..=last_address).all(|byte| cpu.ram.is_observable(byte, true))
            } else {
                cpu.ram.is_observable(ea, false)
                    && (!straddles
                        || (cpu.ram.is_observable(address + 8, false)
                            && cpu.ram.is_observable(last_address, false)))
            };
            if !admitted {
                return Err(SourceTraceError::OutOfBounds { pc, address: ea });
            }
            let second = straddles.then(|| cpu.ram.load_doubleword_raw(address + 8));
            match access {
                MemoryAccess::Load { width, extend } => {
                    let (value, read) = cpu.ram.load_observed_with_second_word(ea, width, second);
                    (
                        RamAccess::Read(read),
                        Some(extend(value) as u64),
                        second.map(|value| RamWrite {
                            address: address + 8,
                            pre_value: value,
                            post_value: value,
                        }),
                    )
                }
                MemoryAccess::Store { width } => {
                    let (write, second) = cpu.ram.prepare_observed_store(ea, width, value, second);
                    self.check_store_word(&cpu.ram, pc, ea, write)?;
                    if let Some(second) = second {
                        self.check_store_word(&cpu.ram, pc, ea, second)?;
                    }
                    cpu.ram
                        .apply_observed_store(ea, width, value, write, second);
                    (RamAccess::Write(write), None, second)
                }
            }
        })
    }

    #[inline]
    pub(super) fn check_store_word(
        &self,
        memory: &SourceMemory,
        pc: u64,
        address: u64,
        write: RamWrite,
    ) -> Result<(), SourceTraceError> {
        if memory.source_value_change_is_protected(write.address, write.pre_value, write.post_value)
        {
            return Err(SourceTraceError::OutOfBounds { pc, address });
        }
        if self.table.changes_protected_code(write) {
            return Err(SourceTraceError::StoreToProgramText { pc, address });
        }
        Ok(())
    }
}
