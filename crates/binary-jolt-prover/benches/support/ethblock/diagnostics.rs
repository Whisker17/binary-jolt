//! Opt-in instruction inventory and simulated text-boundary cuts over observed rows.

use binary_jolt_arith::{integer::MOpcode, Bytecode, CycleFacts, MemoryCall};
use binary_jolt_isa::SourceTraceRow;
use binary_jolt_isa::Stride;
use jolt_riscv::{SourceInstruction, SourceInstructionKind};
use serde_json::{json, Value};
use std::{collections::BTreeMap, io::Error as IoError};

pub(super) struct SourceInventory {
    instructions: Vec<(u64, SourceInstructionKind)>,
    counts: Vec<u64>,
}

impl SourceInventory {
    pub(super) fn new(instructions: &[SourceInstruction]) -> Self {
        Self {
            instructions: instructions
                .iter()
                .map(|instruction| (instruction.row().address as u64, instruction.kind()))
                .collect(),
            counts: vec![0; instructions.len()],
        }
    }

    pub(super) fn observe(&mut self, row: &SourceTraceRow) -> Result<(), IoError> {
        let index = row.instruction_index() as usize;
        let (pc, _) = self
            .instructions
            .get(index)
            .ok_or_else(|| IoError::other("inventory instruction index outside ELF"))?;
        if *pc != row.pc() {
            return Err(IoError::other("inventory source PC and index differ"));
        }
        self.counts[index] += 1;
        Ok(())
    }

    pub(super) fn finish(self, source_cycles: u64) -> Result<Value, IoError> {
        if self.counts.iter().sum::<u64>() != source_cycles {
            return Err(IoError::other(
                "instruction inventory and source count differ",
            ));
        }
        let mut counts = BTreeMap::<_, u64>::new();
        for ((_, kind), count) in self.instructions.into_iter().zip(self.counts) {
            if count != 0 {
                *counts.entry(kind.name()).or_default() += count;
            }
        }
        Ok(json!(counts))
    }
}

#[derive(Clone, Copy, Default)]
struct Population {
    rows: usize,
    live_m: u64,
    keccak: u64,
    max_ram_word_index: u64,
}

impl Population {
    fn observe(&mut self, m: bool, keccak: bool, ram: u64) {
        self.rows += 1;
        self.live_m += u64::from(m);
        self.keccak += u64::from(keccak);
        self.max_ram_word_index = self.max_ram_word_index.max(ram);
    }
}

struct Cut {
    start: usize,
    population: Population,
    terminal: bool,
}

impl Cut {
    fn json(&self, index: usize) -> Value {
        json!({
            "index":index, "start":self.start,
            "end_exclusive":self.start + self.population.rows,
            "real_rows":self.population.rows, "live_m":self.population.live_m,
            "keccak":self.population.keccak,
            "max_ram_word_index":self.population.max_ram_word_index,
            "terminal":self.terminal,
        })
    }
}

pub(super) struct CutPlanner {
    row_populations: Vec<(bool, bool)>,
    capacity: usize,
    current: Population,
    safe: Option<Population>,
    tail: Population,
    start: usize,
    cuts: Vec<Cut>,
}

impl CutPlanner {
    pub(super) fn new(bytecode: &Bytecode) -> Self {
        Self {
            row_populations: bytecode
                .rows()
                .iter()
                .map(|row| {
                    (
                        row.mode.and_then(MOpcode::from_mode).is_some(),
                        matches!(row.call, Some(MemoryCall::Keccak(_))),
                    )
                })
                .collect(),
            capacity: 1 << 22,
            current: Population::default(),
            safe: None,
            tail: Population::default(),
            start: 0,
            cuts: Vec::new(),
        }
    }

    pub(super) fn observe(&mut self, facts: &[CycleFacts]) -> Result<(), IoError> {
        for fact in facts {
            if self.current.rows == self.capacity {
                let population = self
                    .safe
                    .take()
                    .ok_or_else(|| IoError::other("full chunk has no text boundary"))?;
                self.cuts.push(Cut {
                    start: self.start,
                    population,
                    terminal: false,
                });
                self.start += population.rows;
                self.current = self.tail;
                self.tail = Population::default();
            }
            let (m, keccak) = *self
                .row_populations
                .get(fact.bytecode_index as usize)
                .ok_or_else(|| IoError::other("cut inventory bytecode index outside table"))?;
            self.current.observe(m, keccak, fact.ram_word_index);
            // ChunkBuilder::build cuts at the final text boundary in its full buffer.
            // The scalar tail retains the overflow until the next boundary arrives.
            if Stride::FULL.is_text_pc(fact.next_pc) {
                self.safe = Some(self.current);
                self.tail = Population::default();
            } else {
                self.tail.observe(m, keccak, fact.ram_word_index);
            }
        }
        Ok(())
    }

    pub(super) fn finish(
        mut self,
        rows: usize,
        live_m: u64,
        keccak: usize,
    ) -> Result<Value, IoError> {
        if self.current.rows == 0 {
            return Err(IoError::other("cut inventory has no terminal rows"));
        }
        self.cuts.push(Cut {
            start: self.start,
            population: self.current,
            terminal: true,
        });
        let totals = self
            .cuts
            .iter()
            .fold(Population::default(), |mut sum, cut| {
                sum.rows += cut.population.rows;
                sum.live_m += cut.population.live_m;
                sum.keccak += cut.population.keccak;
                sum.max_ram_word_index = sum
                    .max_ram_word_index
                    .max(cut.population.max_ram_word_index);
                sum
            });
        if totals.rows != rows || totals.live_m != live_m || totals.keccak != keccak as u64 {
            return Err(IoError::other(
                "cut populations and execution census differ",
            ));
        }
        let mut classes = [0usize; 4];
        for cut in &self.cuts {
            classes[match (cut.population.live_m != 0, cut.population.keccak != 0) {
                (true, true) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 3,
            }] += 1;
        }
        let cuts: Vec<_> = self
            .cuts
            .iter()
            .enumerate()
            .map(|(i, cut)| cut.json(i))
            .collect();
        Ok(json!({
            "scope":"simulated text-boundary cuts over observed facts",
            "log_T":self.capacity.ilog2(), "true_chunk_count":self.cuts.len(),
            "both":classes[0], "m_only":classes[1],
            "keccak_only":classes[2], "neither":classes[3],
            "total_real_rows":totals.rows, "total_live_m":totals.live_m,
            "total_keccak":totals.keccak, "max_ram_word_index":totals.max_ram_word_index,
            "chunks":cuts,
        }))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[expect(clippy::unwrap_used, reason = "the bounded cut fixture must be valid")]
    fn cut_carries_the_expansion_tail_into_the_next_chunk() {
        use super::{CutPlanner, CycleFacts, Population};

        let mut planner = CutPlanner {
            row_populations: vec![(true, false), (false, true)],
            capacity: 4,
            current: Population::default(),
            safe: None,
            tail: Population::default(),
            start: 0,
            cuts: Vec::new(),
        };
        let facts: Vec<_> = [(0, 4), (0, 8), (1, 9), (1, 10), (1, 12)]
            .into_iter()
            .enumerate()
            .map(|(index, (bytecode_index, next_pc))| CycleFacts {
                bytecode_index,
                next_pc,
                ram_word_index: index as u64,
                ..CycleFacts::default()
            })
            .collect();
        planner.observe(&facts).unwrap();
        let summary = planner.finish(5, 2, 3).unwrap();
        assert_eq!(summary["true_chunk_count"], 2);
        assert_eq!(summary["chunks"][0]["real_rows"], 2);
        assert_eq!(summary["chunks"][0]["live_m"], 2);
        assert_eq!(summary["chunks"][0]["keccak"], 0);
        assert_eq!(summary["chunks"][1]["start"], 2);
        assert_eq!(summary["chunks"][1]["keccak"], 3);
        assert_eq!(summary["chunks"][1]["max_ram_word_index"], 4);
    }
}
