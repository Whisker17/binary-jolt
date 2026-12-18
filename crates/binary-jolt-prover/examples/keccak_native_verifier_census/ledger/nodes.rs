use super::ledger_stages::{Site, Stages};
use super::{Count, Guest, Kind, MemoryLedger, Opcode, Opcodes, Operation, PHASES};
use crate::{provenance::sha256, recursion_union::Phase};
use object::File as ObjectFile;
use serde_json::{json, Map, Value};
use std::{
    error::Error,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

struct Instruction {
    pc: u64,
    call: bool,
    opcode: Opcode,
    site: Option<Site>,
    counts: [Count; 4],
}

pub(crate) struct NodeProfile {
    instructions: Vec<Instruction>,
    stages: Option<Stages>,
    memory: MemoryLedger,
    elf_sha256: String,
    invalid: bool,
}

impl NodeProfile {
    pub(crate) fn new(
        guest: &Guest,
        elf: &[u8],
        sites: Option<&Path>,
    ) -> Result<Self, Box<dyn Error>> {
        let elf_sha256 = sha256(elf);
        let stages = sites
            .map(|path| Stages::read(path, &elf_sha256))
            .transpose()?;
        let opcodes = Opcodes::new();
        let instructions = guest
            .image
            .instructions
            .iter()
            .map(|instruction| {
                let row = instruction.row();
                let pc = row.address as u64;
                Instruction {
                    pc,
                    call: matches!(instruction.kind(), Kind::JAL | Kind::JALR)
                        && row.operands.rd == Some(1),
                    opcode: opcodes.opcode(
                        instruction.kind(),
                        Operation::decode(instruction.kind(), row.inline),
                    ),
                    site: stages.as_ref().and_then(|stages| stages.site(pc)),
                    counts: [Count::default(); 4],
                }
            })
            .collect();
        Ok(Self {
            instructions,
            stages,
            memory: MemoryLedger::new(&ObjectFile::parse(elf)?),
            elf_sha256,
            invalid: false,
        })
    }

    pub(crate) fn observe(
        &mut self,
        index: usize,
        pc: u64,
        phase: Option<Phase>,
        register: Option<(u8, u64)>,
    ) {
        let phase = match phase {
            None | Some(Phase::Setup | Phase::Prepare(_) | Phase::Between(_)) => 0,
            Some(Phase::Decode(_) | Phase::Admission(_)) => 1,
            Some(Phase::Verify(_)) => 2,
            Some(Phase::Export) => 3,
        };
        let Some(instruction) = self.instructions.get_mut(index) else {
            self.invalid = true;
            return;
        };
        let origin = pc == instruction.pc;
        instruction.counts[phase].observe(origin);
        if origin {
            self.memory.observe(pc, phase);
        }
        if let Some((register, value)) = register {
            self.memory.record_row(register, value);
        }
        if let Some(stages) = &mut self.stages {
            stages.observe(
                pc,
                origin,
                instruction.call,
                instruction.site,
                phase,
                instruction.opcode,
            );
        }
    }

    pub(crate) fn finish(&self, rows: u64, pc_counts: &Path) -> Result<Value, Box<dyn Error>> {
        let mut totals = [Count::default(); 4];
        for instruction in &self.instructions {
            for (total, count) in totals.iter_mut().zip(instruction.counts) {
                total.add(count);
            }
        }
        if self.invalid
            || totals.iter().map(|count| count.rows).sum::<u64>() != rows
            || self
                .stages
                .as_ref()
                .is_some_and(|stages| !stages.reconcile(totals))
        {
            return Err("node profile counts do not reconcile".into());
        }
        let mut out = BufWriter::new(File::create(pc_counts)?);
        writeln!(out, "pc\tphase\tinstructions\trows")?;
        for instruction in &self.instructions {
            for (phase, count) in PHASES.into_iter().zip(instruction.counts) {
                if count.rows > 0 {
                    writeln!(
                        out,
                        "{:#x}\t{phase}\t{}\t{}",
                        instruction.pc, count.instructions, count.rows
                    )?;
                }
            }
        }
        out.flush()?;
        let phases = PHASES
            .into_iter()
            .map(str::to_owned)
            .zip(totals.map(|count| json!({"total": count.json()})))
            .collect::<Map<_, _>>();
        Ok(json!({
            "elf_sha256": self.elf_sha256,
            "map_sha256": self.stages.as_ref().map(|stages| &stages.map_sha256),
            "phases": phases,
            "verifier_stages": self.stages.as_ref().map(Stages::verifier_stages),
            "memory_calls": self.memory.json(true),
            "opcode_histogram": {"verifier_stages": self.stages.as_ref().map(|stages| stages.opcodes(&Opcodes::new()))},
        }))
    }
}
