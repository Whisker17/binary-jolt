//! Differential test of the CPU lane member `OuterLaneRowsCore` against dense
//! summation of `eq(tau, x)·(A·B′ + C″)(x)` over the lane tables.

use crate::support::relation::Relation;
use crate::support::{equalities, point, rng, ZERO};
use binary_jolt_arith::column::{CONTROL_RESIDUAL, CONTROL_RESIDUAL_BITS, LESS_THAN};
use binary_jolt_arith::rows::{LaneValues, LANE_ROWS};
use binary_jolt_kernels::outer::f2::OuterError;
use binary_jolt_kernels::outer::lane_rows::{
    LaneSplit, LaneSplitError, OuterLaneRowsCore, LANE_ROW_VARIABLES,
};
use jolt_field::F128;
use rand_chacha::rand_core::RngCore;
use rand_chacha::ChaCha20Rng;
use std::convert::Infallible;

/// How the generated cycles may deviate from the honest form.
#[derive(Clone, Copy, Debug)]
enum Mix {
    /// Every cycle satisfies the relation and the lane-source contract.
    Honest,
    /// Every eighth cycle carries a residual, a control bit, a broken
    /// `C = A·B` row or a lane-source violation.
    Sparse,
    /// Arbitrary bits in every component.
    Random,
}

fn honest(rng: &mut ChaCha20Rng) -> LaneValues {
    if rng.next_u32().is_multiple_of(4) {
        // A comparison: `A` broadcast, `RightKeyBit` set, `LessThan = A[0]`.
        let a = if rng.next_u32() & 1 == 1 { u64::MAX } else { 0 };
        let b = rng.next_u64();
        LaneValues::new([a, b, a & b], [0; 3], 0, true, a & 1 == 1)
    } else {
        let (a, b) = (rng.next_u64(), rng.next_u64());
        LaneValues::new([a, b, a & b], [0; 3], 0, false, false)
    }
}

fn deviant(rng: &mut ChaCha20Rng) -> LaneValues {
    let mut values = honest(rng);
    match rng.next_u32() % 5 {
        0 => values.c[1] ^= 1 << (rng.next_u32() % 64),
        1 => {
            let row = CONTROL_RESIDUAL + rng.next_u32() as usize % CONTROL_RESIDUAL_BITS;
            values.c[4] ^= 1 << row;
        }
        2 => values.c[0] ^= 1 << (rng.next_u32() % 64),
        3 => {
            // `RightKeyBit` with a non-constant `A` that still meets row 0.
            let a = rng.next_u64() | 2;
            values = LaneValues::new([a & !1, 0, 0], [0; 3], 0, true, false);
        }
        _ => values.c[4] ^= 1 << LESS_THAN,
    }
    values
}

fn random(rng: &mut ChaCha20Rng) -> LaneValues {
    LaneValues::new(
        [rng.next_u64(), rng.next_u64(), rng.next_u64()],
        [rng.next_u64(), rng.next_u64(), rng.next_u64()],
        rng.next_u64(),
        rng.next_u32() & 1 == 1,
        rng.next_u32() & 1 == 1,
    )
}

fn cycles(log_t: usize, mix: Mix, seed: u64) -> Vec<LaneValues> {
    let mut rng = rng(seed);
    (0..1 << log_t)
        .map(|cycle| match mix {
            Mix::Honest => honest(&mut rng),
            Mix::Sparse if cycle % 8 == 3 => deviant(&mut rng),
            Mix::Sparse => honest(&mut rng),
            Mix::Random => random(&mut rng),
        })
        .collect()
}

fn collect(lanes: &[LaneValues]) -> LaneSplit {
    LaneSplit::collect(lanes.len(), |cycle| Ok::<_, Infallible>(lanes[cycle])).unwrap()
}

fn member(inputs: LaneSplit, tau: &[F128]) -> Result<OuterLaneRowsCore, OuterError> {
    let LaneSplit {
        words,
        flags,
        irregular,
    } = inputs;
    OuterLaneRowsCore::from_words(words, flags, irregular, tau)
}

/// `eq(tau, x)·(A·B′ + C″)(x)` over the leaves at `64 j + i`.
fn relation(lanes: &[LaneValues], tau: &[F128]) -> Relation {
    let mut leaves = vec![Vec::new(); 3];
    for lane in lanes {
        for i in 0..LANE_ROWS {
            for (leaf, value) in leaves.iter_mut().zip(lane.row(i).unwrap()) {
                leaf.push(value);
            }
        }
    }
    leaves.push(equalities(tau));
    Relation::new(leaves, 3, |v| v[3] * (v[0] * v[1] + v[2]))
}

/// A `singular` run zeroes the first row coordinate and the first two cycle
/// coordinates of `tau`, so those rounds sum `q(1)` instead of recovering it,
/// and the first row and first cycle challenges, so the packed first cycle
/// bind runs with `r = 0`.
fn run(log_t: usize, mix: Mix, singular: bool, seed: u64) {
    let lanes = cycles(log_t, mix, seed);
    let mut tau = point(LANE_ROW_VARIABLES + log_t, &mut rng(seed ^ 0x7a));
    let mut challenges = point(LANE_ROW_VARIABLES + log_t, &mut rng(seed ^ 0x9c));
    if singular {
        for coordinate in [0, LANE_ROW_VARIABLES, LANE_ROW_VARIABLES + 1] {
            if let Some(value) = tau.get_mut(coordinate) {
                *value = ZERO;
            }
        }
        for round in [0, LANE_ROW_VARIABLES] {
            challenges[round] = ZERO;
        }
    }
    let inputs = collect(&lanes);
    let irregular = inputs.irregular.len();
    match mix {
        Mix::Honest => assert_eq!(irregular, 0),
        Mix::Sparse => assert_eq!(
            irregular,
            (0..lanes.len()).filter(|cycle| cycle % 8 == 3).count()
        ),
        Mix::Random => assert!(irregular > 0),
    }
    let expected = relation(&lanes, &tau).run(&challenges);
    if matches!(mix, Mix::Honest) {
        assert_eq!(expected.claim, ZERO);
    }
    let mut core = member(inputs, &tau).unwrap();
    expected.check(&mut core);
    assert_eq!(
        core.final_values().unwrap().as_slice(),
        &expected.leaf_values[..3]
    );
}

// keep: (c) every message and terminal value equals the dense lane relation
#[test]
fn rounds_and_values_match_dense_summation() {
    for log_t in [1, 2, 3, 6, 9] {
        for (index, mix) in [Mix::Honest, Mix::Sparse, Mix::Random]
            .into_iter()
            .enumerate()
        {
            for singular in [false, true] {
                let seed = 0x1a7e_0000 + (log_t as u64) * 16 + index as u64;
                run(log_t, mix, singular, seed);
            }
        }
    }
}

// keep: (a) the CPU member refuses bad dimensions and irregular rows that disagree with the flags
#[test]
fn constructor_rejects_dimensions_and_inconsistent_irregular_cycles() {
    let lanes = cycles(3, Mix::Honest, 1);
    for (cycles, variables, accepted) in [(8, 8, false), (6, 8, false), (1, 6, false), (8, 9, true)]
    {
        let tau = point(variables, &mut rng(2));
        assert_eq!(member(collect(&lanes[..cycles]), &tau).is_ok(), accepted);
    }
    let mut split = collect(&cycles(3, Mix::Random, 3));
    let _dropped = split.irregular.pop().unwrap();
    assert!(member(split, &point(LANE_ROW_VARIABLES + 3, &mut rng(4))).is_err());
}

// keep: (a) splitting the cycles slot by slot, as the device staging does, gives the words, flags and irregular rows of one whole split, and a failing slot reports its lowest failing cycle, and a range past `usize::MAX` is refused before any read
#[test]
fn slot_splits_match_one_split() {
    let lanes = cycles(9, Mix::Sparse, 5);
    let whole = collect(&lanes);
    let mut words = vec![[u64::MAX; 3]; lanes.len()];
    let mut flags = vec![u8::MAX; lanes.len()];
    let mut irregular = Vec::new();
    let mut first = 0;
    for len in [13, 1, 200, 0, 298] {
        let end = first + len;
        irregular.extend(
            LaneSplit::split_into(
                first,
                &mut words[first..end],
                &mut flags[first..end],
                |cycle| Ok::<_, Infallible>(lanes[cycle]),
            )
            .unwrap(),
        );
        first = end;
    }
    assert_eq!(first, lanes.len());
    assert_eq!(words, whole.words);
    assert_eq!(flags, whole.flags);
    assert_eq!(irregular, whole.irregular);
    assert_ne!(irregular.len(), 0);

    let failing = |cycle: usize| {
        if cycle == 70 || cycle == 300 {
            Err(cycle)
        } else {
            Ok(lanes[cycle])
        }
    };
    let (mut words, mut flags) = (vec![[0; 3]; 400], vec![0; 400]);
    assert_eq!(
        LaneSplit::split_into(50, &mut words, &mut flags, failing),
        Err(LaneSplitError::Lane(70))
    );
    let (first, len) = (usize::MAX, words.len());
    assert_eq!(
        LaneSplit::split_into(first, &mut words, &mut flags, failing),
        Err(LaneSplitError::Range { first, len })
    );
}
