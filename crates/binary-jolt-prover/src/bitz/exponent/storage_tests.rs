#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "checked schedules and allocation contract assertions"
)]

use super::{PartialStore, StoreError};
use binary_jolt_verifier::bitz::{
    auxiliary::AuxSource,
    plan::{AuxRoot, BitzVersion, Levels},
};
use std::sync::Arc;

#[test]
fn partial_tables_share_zero_padded_rows_and_terminal_storage_moves() {
    for (n, row_logs) in [
        (18, &[9, 8, 7][..]),
        (9, &[8, 8][..]),
        (9, &[8][..]),
        (0, &[][..]),
    ] {
        let levels = Levels::checked(n, row_logs, &BitzVersion::DEFAULT).unwrap();
        let root = AuxRoot::planned(&levels, &BitzVersion::DEFAULT).unwrap();
        let source = AuxSource::new(&levels, root.as_ref()).unwrap();
        let mut store = PartialStore::new(&levels, source.as_ref()).unwrap();
        let input = levels.first().map_or_else(Vec::new, |level| {
            vec![0xa5; (1usize << level.n()).div_ceil(64)]
        });
        let base = store.rows.as_ref().map(|rows| rows.as_ptr().cast::<u64>());
        assert_eq!(store.rows.is_some(), source.is_some());
        for index in 0..store.tables.len() {
            let range = store.tables[index].clone();
            let (previous, output) = store.nonterminal_io(index, &input).unwrap();
            assert_eq!(output.as_ptr(), base.unwrap().wrapping_add(range.start));
            assert_eq!(output.len(), range.len());
            if index == 0 {
                assert_eq!(previous, input);
            } else {
                let expected = u64::try_from(index).unwrap();
                assert!(previous.iter().all(|&word| word == expected));
            }
            output.fill(u64::try_from(index + 1).unwrap());
        }
        let preceding = u64::try_from(store.tables.len()).unwrap();
        let (previous, terminal) = store.terminal_io(&input).unwrap();
        if preceding == 0 {
            assert_eq!(previous, input);
        } else {
            assert!(previous.iter().all(|&word| word == preceding));
        }
        const TERMINAL: u128 = (1 << 96) + 7;
        terminal.fill(TERMINAL);
        let terminal_pointer = terminal.as_ptr();
        let shared = store.rows().map(Arc::clone);
        if let Some(shared) = shared.as_ref() {
            assert!(Arc::ptr_eq(shared, store.rows.as_ref().unwrap()));
            let words = shared.as_flattened();
            let mut end = 0;
            for (index, range) in store.tables.iter().enumerate() {
                let table = store.table(index).unwrap();
                assert_eq!(table.as_ptr(), words[range.clone()].as_ptr());
                assert_eq!(table, &words[range.clone()]);
                end = range.end;
            }
            assert!(words[end..].iter().all(|&word| word == 0));
        }
        let terminal = store.into_terminal();
        assert_eq!(terminal.as_ptr(), terminal_pointer);
        assert!(terminal.iter().all(|&value| value == TERMINAL));
        if levels.is_empty() {
            assert_eq!(terminal.capacity(), 0);
            assert!(shared.is_none());
        }
    }
}

#[test]
fn supplied_partials_keep_arbitrary_values_and_reject_bad_shapes() {
    let levels = Levels::checked(9, &[8, 8], &BitzVersion::DEFAULT).unwrap();
    let root = AuxRoot::planned(&levels, &BitzVersion::DEFAULT).unwrap();
    let source = AuxSource::new(&levels, root.as_ref()).unwrap();
    let partials = levels
        .as_slice()
        .iter()
        .map(|level| vec![u128::MAX; level.columns()])
        .collect::<Vec<_>>();
    let store = PartialStore::supplied(&levels, source.as_ref(), partials.clone()).unwrap();
    assert!(store.table(0).unwrap().iter().all(|&word| word == u64::MAX));
    assert_eq!(store.terminal(), partials.last().unwrap());
    let mut missing = partials.clone();
    let _ = missing.pop();
    assert!(matches!(
        PartialStore::supplied(&levels, source.as_ref(), missing),
        Err(StoreError::Tables { .. })
    ));
    let mut short = partials;
    let _ = short[0].pop();
    assert!(matches!(
        PartialStore::supplied(&levels, source.as_ref(), short),
        Err(StoreError::Columns { level: 0, .. })
    ));
    assert!(matches!(
        PartialStore::new(&Levels::absent(), source.as_ref()),
        Err(StoreError::Source)
    ));
}
