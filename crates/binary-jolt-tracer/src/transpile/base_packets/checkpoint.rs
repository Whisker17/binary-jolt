use binary_jolt_arith::{Bytecode, BytecodeRow, WORD_BYTES};
use binary_jolt_isa::Stride;

use super::{
    cut::{invalid, CutData, INDEX_MASK},
    NativeBaseBoundary, NativeBaseCutCursor, NativeBasePacket, NativeBaseProgram, TranspileError,
};
use crate::source_trace::MemoryAccess;
use tracer::emulator::{cpu::Cpu, terminal::DummyTerminal};

/// Start of a proof chunk within a native packet.
/// The prover authenticates the RAM origin with the predecessor's snapshot.
#[derive(Debug, PartialEq, Eq)]
pub struct NativeBaseCheckpoint {
    pub cursor: NativeBaseCutCursor,
    pub pc: u64,
    pub registers: Vec<u64>,
    pub ram_zero: u64,
}

impl NativeBaseCheckpoint {
    pub(super) fn from_boundary(
        boundary: &NativeBaseBoundary,
        cursor: NativeBaseCutCursor,
    ) -> Self {
        Self {
            cursor,
            pc: boundary.pc,
            registers: boundary.registers.to_vec(),
            ram_zero: boundary.ram_zero,
        }
    }
}

impl NativeBaseProgram<'_> {
    /// Finds the exact transport prefix for an admitted adapted-row boundary.
    /// Only call this at selected cuts. The pricing loop needs no cursor per row.
    pub fn cut_cursor(
        &self,
        packet: &NativeBasePacket,
        adapted_row: usize,
    ) -> Result<Option<NativeBaseCutCursor>, TranspileError> {
        let mut found = None;
        self.visit_cut_facts(packet, |_, cursor| {
            if let Some(cursor) = cursor.filter(|cursor| cursor.adapted_row == adapted_row) {
                found = Some(cursor);
            }
            Ok(())
        })?;
        Ok(found)
    }

    /// Resolves a selected cut by replaying its packet prefix from the native
    /// start registers using the captured old words for memory reads.
    pub fn cut_checkpoint(
        &self,
        packet: &NativeBasePacket,
        cursor: NativeBaseCutCursor,
    ) -> Result<NativeBaseCheckpoint, TranspileError> {
        let bytecode = self.plan.registered()?;
        let cut = self.cut_data(packet)?;
        let mut replay = CheckpointReplay {
            producer: self,
            packet,
            cut,
            bytecode,
            cpu: Cpu::new(Box::new(DummyTerminal::default())),
            row: packet.start.source_row,
            ram: 0,
            old_words: 0,
            second_words: 0,
            ports: 0,
            ram_zero: packet.start.ram_zero,
        };
        replay.cpu.update_pc(packet.start.pc);
        for (x, value) in replay.cpu.x.iter_mut().zip(packet.start.registers) {
            *x = value as i64;
        }
        if !(packet.start.source_row..=packet.end.source_row).contains(&cursor.source_row) {
            return Err(invalid());
        }
        while replay.row < cursor.source_row {
            replay.step()?;
        }
        if replay.row != cursor.source_row
            || cursor.adapted_row
                != packet.start.adapted_row + (replay.row - packet.start.source_row)
            || (replay.old_words, replay.second_words) != (cursor.old_words, cursor.second_words)
            || !Stride::FULL.is_text_pc(replay.cpu.read_pc())
        {
            return Err(invalid());
        }
        Ok(NativeBaseCheckpoint::from_boundary(
            &NativeBaseBoundary {
                source_row: replay.row,
                adapted_row: cursor.adapted_row,
                pc: replay.cpu.read_pc(),
                registers: std::array::from_fn(|reg| replay.cpu.x[reg] as u64),
                ram_zero: replay.ram_zero,
            },
            cursor,
        ))
    }
}

struct CheckpointReplay<'a, 'b> {
    producer: &'a NativeBaseProgram<'b>,
    packet: &'a NativeBasePacket,
    cut: &'a CutData,
    bytecode: &'a Bytecode,
    cpu: Cpu,
    row: usize,
    ram: usize,
    old_words: usize,
    second_words: usize,
    ports: usize,
    ram_zero: u64,
}

impl CheckpointReplay<'_, '_> {
    fn step(&mut self) -> Result<(), TranspileError> {
        let index = self.cut.indices[self.row - self.packet.start.source_row] as usize;
        let row = self.bytecode.rows().get(index).ok_or_else(invalid)?;
        if row.pc != self.cpu.read_pc() {
            return Err(invalid());
        }
        if row.call.is_some() && self.producer.plan.is_fixture() {
            return self.port_call(row);
        }
        let program = &self.producer.native.program;
        let index = program.table.lookup(row.pc).ok_or_else(invalid)?;
        let instruction = &program.instructions[index as usize];
        let operands = instruction.operands;
        if let Some(access) = instruction.access() {
            let base = self.cpu.x[usize::from(operands.rs1.ok_or_else(invalid)?)] as u64;
            let ea = base.wrapping_add(operands.imm as u64);
            let offset = ea % WORD_BYTES;
            let old = *self
                .packet
                .old_words
                .get(self.old_words)
                .ok_or_else(invalid)?;
            let second = self
                .packet
                .second_words
                .get(self.second_words)
                .filter(|second| second.source_row == self.row);
            self.old_words += 1;
            self.second_words += usize::from(second.is_some());
            match access {
                MemoryAccess::Load { width, extend } => {
                    let value = width.extract(old, offset, second.map(|word| word.old));
                    self.cpu.write_register(
                        usize::from(operands.rd.ok_or_else(invalid)?),
                        extend(value),
                    );
                    self.access_word(old, old)?;
                }
                MemoryAccess::Store { width } => {
                    let source = self.cpu.x[usize::from(operands.rs2.ok_or_else(invalid)?)] as u64;
                    let new = width.merge(old, offset, source & width.mask());
                    self.access_word(old, new)?;
                }
            }
            self.cpu.update_pc(row.fall_through_pc);
        } else {
            program.execute_nonmemory(&mut self.cpu, index, row.pc)?;
        }
        self.row += 1;
        Ok(())
    }

    /// Applies the captured record of a one-row port call: its writes to RAM
    /// word zero, and the fall-through PC. A port call writes no register.
    fn port_call(&mut self, row: &BytecodeRow) -> Result<(), TranspileError> {
        let record = self
            .packet
            .port_calls
            .get(self.ports)
            .filter(|record| {
                record.cycle == self.row && u64::from(record.call.advice_code()) == row.imm
            })
            .ok_or_else(invalid)?;
        let lowest = self.producer.plan.lowest_address();
        for port in &record.ports {
            for (lane, &old) in port.pre_words.iter().enumerate() {
                let address = (lane as u64)
                    .checked_mul(WORD_BYTES)
                    .and_then(|offset| port.first_address.checked_add(offset))
                    .ok_or_else(invalid)?;
                if address != lowest {
                    continue;
                }
                if old != self.ram_zero {
                    return Err(invalid());
                }
                if let Some(deltas) = &port.xor_deltas {
                    self.ram_zero = old ^ deltas.get(lane).ok_or_else(invalid)?;
                }
            }
        }
        self.cpu.update_pc(row.fall_through_pc);
        self.ports += 1;
        self.row += 1;
        Ok(())
    }

    fn access_word(&mut self, old: u64, new: u64) -> Result<(), TranspileError> {
        let word = self.cut.ram.get(self.ram).ok_or_else(invalid)? & INDEX_MASK;
        self.ram += 1;
        if word == 0 {
            if old != self.ram_zero {
                return Err(invalid());
            }
            self.ram_zero = new;
        }
        Ok(())
    }
}
