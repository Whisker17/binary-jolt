#![expect(clippy::unwrap_used, reason = "fixed geometry and CUDA parity fixture")]

use binary_jolt_verifier::bitz::plan::{BitzVersion, Levels};

use super::*;
use crate::device::{schedule::submit_graph, Device, BITZ_FRONT};

// keep: (b) a folded leaf with a separate second bind bank preserves its stripes through materialization.
#[test]
#[ignore = "requires a CUDA device"]
fn folded_leaf_stripes_match_cpu_with_separate_second_bank() {
    const ROW_LOG: u8 = 8;
    const COLUMN_LOG: u8 = 16;
    const ROWS: usize = 1 << ROW_LOG;
    const ONE: F128 = F128::from_raw(1);
    let tree = Levels::checked(ROW_LOG + COLUMN_LOG, &[ROW_LOG], &BitzVersion::DEFAULT)
        .unwrap()
        .first()
        .unwrap()
        .left();
    let leaf = geometry(tree).unwrap().pop().unwrap();
    let sizes = leaf
        .resident(leaf.subset().2, leaf.packed_rounds(), true)
        .unwrap();
    assert!(!sizes.reuse && sizes.stripes.is_some());

    let mut words = vec![0; (ROWS << COLUMN_LOG) / 64];
    for column in 0..32 {
        words[column * (ROWS / 64)] = 0xa395_8df2_716e_c40b_u64.rotate_left(3 * column as u32) & 15;
    }
    let bases = (0..ROWS)
        .map(|row| F128::from_raw(17 * row as u128 + 3))
        .collect::<Vec<_>>();
    let challenges = [13, 29, 41, (1 << 99) | 7].map(F128::from_raw);

    let mut shape = Shape::new(8, 1, Vec::new());
    let layout = FoldedForestLayout::declare(&mut shape, tree, BITZ_FRONT).unwrap();
    let input = shape.table(words.len(), BITZ_FRONT..=BITZ_FRONT).unwrap();
    let roots = shape.table(1, BITZ_FRONT..=BITZ_FRONT).unwrap();
    let replies = [0, 1].map(|_| shape.table(4, BITZ_FRONT..=BITZ_FRONT).unwrap());
    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    let input = DeviceTable::from_host(&ctx, input, &words).unwrap();
    let borrowed = input.ordered_fields();
    let view = BitzBitViewArgs {
        p: [input.device().addr() as u64, 0, 0, 0],
        bit_offset: 0,
        rectangles: 0,
        compact: 0,
    };
    let roots = ctx.reserve(roots, 1).unwrap();
    let columns = [ZERO; COLUMN_LOG as usize];
    let pending = layout
        .stage(&ctx, view, &[&borrowed], &bases, &columns, (&roots, 0))
        .unwrap();
    let rows = [ZERO; ROW_LOG as usize - 2];
    let mut layer = pending
        .forest
        .layer(Some(tree.layer_count() as usize - 1), &columns, &rows)
        .unwrap();
    let replies = replies.map(|id| DeviceTable::from_host(&ctx, id, &[ZERO; 4]).unwrap());
    let steps = challenges.map(|rho| {
        let mut step = layer.step(true, false, 0).unwrap();
        let raw = rho.to_raw();
        step.rho = [raw as u64, (raw >> 64) as u64];
        step
    });
    assert_eq!(steps[3].bind, StepBind::Materialize);
    let materialized = layer.values;
    ctx.launch(
        "folded leaf stripe parity",
        layer.inputs().chain(&replies),
        |stream| {
            submit_graph(stream, || {
                let mut status = enqueue_setup(stream, layer.setup.iter());
                for (round, step) in steps.iter().enumerate() {
                    if status != 0 {
                        break;
                    }
                    status = enqueue(
                        stream,
                        std::slice::from_ref(step),
                        address(&replies[round % 2]),
                        address(&replies[1 - round % 2]),
                        4,
                    );
                }
                status
            })
        },
    )
    .unwrap();

    let weights = equality_table(&challenges).unwrap();
    let mut expected = vec![ONE; sizes.banks[1]];
    for (block, output) in expected[..8].as_chunks_mut::<4>().0.iter_mut().enumerate() {
        for (row, value) in output.iter_mut().enumerate() {
            *value = weights
                .iter()
                .enumerate()
                .map(|(column, &weight)| {
                    let bits = words[(16 * block + column) * (ROWS / 64)];
                    weight
                        * if (bits >> row) & 1 == 0 {
                            ONE
                        } else {
                            bases[row]
                        }
                })
                .sum();
        }
    }
    assert!(expected[..8].iter().any(|&value| value != ONE));
    assert_eq!(materialized.to_host().unwrap()[..expected.len()], expected);
}
