use super::*;

#[test]
fn wide_replay_writes_one_sheet_and_refuses_extra_sheet_buffers() {
    // RAM chunks fill columns 81..250; the bytecode chunk of width 2 starts at column 250.
    let layout = Layout::new(3, 32, 0).unwrap();
    assert_eq!(layout.log_sheets(), 0);
    assert_eq!(layout.bytecode_ra()[0].start(), 250);
    let instructions: Vec<_> = (0..4)
        .map(|index| decode_instruction(0x0000_006f, 4 * index, false, &Profile::RV64I).unwrap())
        .collect();
    let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
    let trace_layout = TraceLayout::new(&layout);
    let facts: [_; 4] = std::array::from_fn(|index| CycleFacts {
        bytecode_index: u32::try_from(index).unwrap(),
        ..CycleFacts::default()
    });
    let replay = |bits: Vec<&mut [BitsRow]>| {
        let mut columns = HostTraceColumns::<u128>::allocate(4).unwrap();
        let mut state = ReplayState::new(99, 0);
        let fields = trace_layout.fields().packed::<u128>().unwrap();
        let table = FactTable::new(&layout, &bytecode, fields).unwrap();
        ReplayContext::new(&layout, &bytecode, fields, &RamPortEvents::EMPTY, None)
            .run_facts(
                &table,
                &facts,
                bits,
                &mut columns.columns_mut().unwrap(),
                &mut state,
                &mut [0_u64][..],
            )
            .map(|()| state.counts[Variant::JAL_X0.index()])
    };
    let mut bits = [[u64::MAX; 4]; 4];
    assert_eq!(replay(vec![&mut bits]).unwrap(), 4);
    assert_eq!(
        bits,
        [
            [0, 0, 0, 0],
            [0, 0, 0, 1 << 58],
            [0, 0, 0, 1 << 59],
            [0, 0, 0, 1 << 60],
        ]
    );
    let mut bits = [[0; 4]; 8];
    let (first, second) = bits.split_at_mut(4);
    assert!(matches!(
        replay(vec![first, second]),
        Err(BinaryJoltProverError::UnsupportedTraceWidth { log_sheets: 1 })
    ));
}

#[test]
fn replay_emits_all_sheets_in_the_same_sealed_row() {
    let layout = Layout::new(3, 32, 0)
        .unwrap()
        .with_read_address_counts(1, 7)
        .unwrap();
    assert_eq!(layout.log_sheets(), 1);
    assert_eq!(layout.bytecode_ra()[0].start(), 256);
    let instructions: Vec<_> = (0..4)
        .map(|index| decode_instruction(0x0000_006f, 4 * index, false, &Profile::RV64I).unwrap())
        .collect();
    let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
    let trace_layout = TraceLayout::new(&layout);
    let facts: [_; 4] = std::array::from_fn(|index| CycleFacts {
        bytecode_index: u32::try_from(index).unwrap(),
        ..CycleFacts::default()
    });
    let replay = |bits: Vec<&mut [BitsRow]>| {
        let mut columns = HostTraceColumns::<u128>::allocate(4).unwrap();
        let mut state = ReplayState::new(99, 0);
        let fields = trace_layout.fields().packed::<u128>().unwrap();
        let table = FactTable::new(&layout, &bytecode, fields).unwrap();
        ReplayContext::new(&layout, &bytecode, fields, &RamPortEvents::EMPTY, None)
            .run_facts(
                &table,
                &facts,
                bits,
                &mut columns.columns_mut().unwrap(),
                &mut state,
                &mut [0_u64][..],
            )
            .map(|()| state.counts[Variant::JAL_X0.index()])
    };
    let mut incomplete = [[0; 4]; 4];
    assert!(matches!(
        replay(vec![&mut incomplete]),
        Err(BinaryJoltProverError::UnsupportedTraceWidth { log_sheets: 0 })
    ));
    let mut bits = [[u64::MAX; 4]; 8];
    let (first, second) = bits.split_at_mut(4);
    assert_eq!(replay(vec![first, second]).unwrap(), 4);
    assert_eq!(
        bits,
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [2, 0, 0, 0],
            [4, 0, 0, 0],
        ]
    );
}
