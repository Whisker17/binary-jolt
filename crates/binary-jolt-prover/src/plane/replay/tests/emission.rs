use super::*;

pub(super) struct EmittedRows {
    pub(super) cycles: usize,
    pub(super) capacity: usize,
    pub(super) rows: Vec<ReplayRow<u64, [BitsRow; 1]>>,
}

impl EmittedRows {
    pub(super) fn rows(&self) -> &[ReplayRow<u64, [BitsRow; 1]>] {
        &self.rows
    }
}

impl ReplayDestination<u64, [BitsRow; 1]> for EmittedRows {
    fn cycles(&self) -> usize {
        self.cycles
    }

    fn emit(
        &mut self,
        offset: usize,
        row: ReplayRow<u64, [BitsRow; 1]>,
    ) -> Result<(), BinaryJoltProverError> {
        assert_eq!(offset, self.rows.len());
        if offset >= self.capacity {
            return Err(BinaryJoltProverError::CycleIndex {
                cycle: offset,
                rows: self.capacity,
            });
        }
        self.rows.push(row);
        Ok(())
    }
}

pub(super) fn emission_fixture() -> (Layout, Bytecode, [CycleFacts; 4]) {
    let layout = Layout::new(2, 5, 0).unwrap();
    let instructions: Vec<_> = (0..4)
        .map(|index| decode_instruction(0x0000_006f, 4 * index, false, &Profile::RV64I).unwrap())
        .collect();
    let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
    let facts = std::array::from_fn(|index| CycleFacts {
        bytecode_index: u32::try_from(index).unwrap(),
        ..CycleFacts::default()
    });
    (layout, bytecode, facts)
}
