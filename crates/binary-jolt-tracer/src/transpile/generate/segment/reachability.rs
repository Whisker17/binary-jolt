use binary_jolt_isa::{Stride, INSTRUCTION_BYTES};
use jolt_riscv::SourceInstructionKind as Kind;
use tracer::instruction::Instruction;

/// Filters the address-ordered source decode without renumbering its rows.
pub(in crate::transpile::generate) fn reachable(
    instructions: &[Instruction],
    entry: u64,
) -> Option<Vec<bool>> {
    // An ELF entry may name a synthetic GF tail, whose label belongs to its origin.
    if !Stride::FULL.is_text_pc(entry) {
        return None;
    }
    let mut visited = vec![false; instructions.len()];
    let mut pending = vec![entry];
    while let Some(pc) = pending.pop() {
        let Ok(index) = instructions.binary_search_by_key(&pc, Instruction::address) else {
            continue;
        };
        let seen = visited.get_mut(index)?;
        if *seen {
            continue;
        }
        *seen = true;
        let source = instructions.get(index)?.source_instruction();
        let row = source.row();
        if row.is_compressed || !Stride::FULL.is_text_pc(pc) {
            return None;
        }
        let immediate = row.operands.imm as u64;
        match source.kind() {
            Kind::JoltSuccess | Kind::EBREAK => {}
            Kind::BEQ | Kind::BNE | Kind::BLT | Kind::BGE | Kind::BLTU | Kind::BGEU => {
                pending.push(pc.wrapping_add(immediate));
                pending.push(pc.wrapping_add(INSTRUCTION_BYTES));
            }
            Kind::JAL => pending.push(pc.wrapping_add(immediate)),
            Kind::JALR if row.operands.rs1 == Some(0) => pending.push(immediate & !1),
            Kind::JALR => return None,
            _ => pending.push(pc.wrapping_add(INSTRUCTION_BYTES)),
        }
    }
    Some(visited)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "invalid test instruction words fail the test"
)]
mod tests {
    use jolt_riscv::{EBREAK_WORD, JOLT_SUCCESS_WORD};
    use tracer::instruction::Instruction;

    use super::reachable;

    // keep: (c) both branch successors are retained and halt and jump dead rows are pruned
    #[test]
    fn direct_reachability_follows_branch_edges_and_stops_at_halts() {
        let instructions = [
            Instruction::decode(0x0000_9663, 0, false).unwrap(), // bne x1, x0, +12
            Instruction::decode(0x00c0_00ef, 4, false).unwrap(), // jal x1, +12
            Instruction::decode(0x0000_8067, 8, false).unwrap(), // jalr x0, 0(x1)
            Instruction::decode(EBREAK_WORD, 12, false).unwrap(),
            Instruction::decode(JOLT_SUCCESS_WORD, 16, false).unwrap(),
            Instruction::decode(0x0000_8067, 20, false).unwrap(),
        ];
        assert_eq!(
            reachable(&instructions, 0).as_deref(),
            Some(&[true, true, false, true, true, false][..])
        );
    }

    // keep: (c) a reachable register-based jump can target any decoded instruction
    #[test]
    fn indirect_reachability_retains_the_full_decode() {
        let instructions = [
            Instruction::decode(0x0000_8067, 0, false).unwrap(), // jalr x0, 0(x1)
            Instruction::decode(JOLT_SUCCESS_WORD, 4, false).unwrap(),
        ];
        assert_eq!(reachable(&instructions, 0), None);
    }
}
