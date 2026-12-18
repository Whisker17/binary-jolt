pub mod asm;
pub mod harness;
pub mod interp;
pub mod replay;

#[cfg(test)]
mod tests {
    use std::error::Error;

    use binary_jolt_arith::Layout;

    use super::{asm, harness, replay::State};

    // keep: (b) the standalone fixture harness decodes and executes an RV64I instruction
    #[test]
    fn addi_fixture_builds_bytecode_and_cycle_facts() -> Result<(), Box<dyn Error>> {
        let layout = Layout::new(1, 1, 0x1000)?;
        let program = [(0, asm::addi(1, 0, 7))];
        assert_eq!(harness::bytecode(&program, &layout).index_of_pc(0), Some(0));

        let mut machine = harness::machine(&program, &layout, &State::new(0));
        let facts = harness::facts(&machine.step()?, 0);
        assert_eq!((facts.rd_post_value, facts.next_pc), (7, 4));
        Ok(())
    }
}
