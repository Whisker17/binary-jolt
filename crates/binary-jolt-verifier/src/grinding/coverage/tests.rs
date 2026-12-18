#![expect(clippy::unwrap_used, reason = "admitted phase fixtures")]

use super::*;
use crate::{
    bitz::{
        piop::draw_bits,
        plan::{BitzVersion, Levels},
    },
    chains::Chains,
    stages::link::binary::descriptor::KeccakRecordShape,
    transcript::BinaryJoltTranscript,
};
use binary_jolt_integer::Modulus;
use binary_jolt_keccak::difficulty;
use jolt_transcript::{grind_bits_for_loss, SECURITY_BITS};

fn bits(applied_bits: u32, required_bits: u32, executions: usize) -> RealizedPrice {
    RealizedPrice {
        applied_bits,
        required_bits,
        executions,
    }
}

// keep: (c) the native Keccak schedule gets one row per site with the live difficulty and challenge set
#[test]
fn keccak_rows_price_the_protected_schedule() {
    for (record_bits, count) in [(9, 246), (14, 306), (18, 354), (19, 366), (32, 522)] {
        let shape = Shape::new(record_bits, KeccakRecordShape::GKR_DEPTH).unwrap();
        let rows = keccak_rows(shape, 0).unwrap();
        assert_eq!(rows.len(), count);
        for row in rows {
            let (
                RowSite::Keccak(phase),
                PhasePrice::Field {
                    loss, challenges, ..
                },
            ) = (row.site, row.price)
            else {
                unreachable!();
            };
            let (expected_loss, set) = match phase {
                Phase::InitialVector => (16, F128_SET),
                Phase::Product { .. } => (46, PRODUCT_CHALLENGE_SET),
                Phase::PackSegment { .. } | Phase::Position { .. } => (3, F128_SET),
                Phase::Beta { .. }
                | Phase::MiddleRound { .. }
                | Phase::InputPack { .. }
                | Phase::InputSlot { .. } => (2, F128_SET),
                Phase::SliceVector => (6, F128_SET),
                Phase::NativeLabel
                | Phase::NativeShape
                | Phase::OutputLanes
                | Phase::FirstScalar
                | Phase::Terminal { .. }
                | Phase::MiddleWord
                | Phase::Slices => unreachable!(),
            };
            assert_eq!((loss, challenges), (expected_loss, set));
            let required = grind_bits_for_loss(loss, set, SECURITY_BITS).unwrap();
            assert_eq!(
                row.realize(None).unwrap(),
                bits(difficulty(phase), required, 1)
            );
            if matches!(phase, Phase::Product { .. }) {
                for coordinates in 1..=MAX_PRODUCT_DRAWS {
                    assert_eq!(
                        row.coordinates.realize(Some(coordinates)).unwrap(),
                        coordinates
                    );
                }
                assert!(row.coordinates.realize(Some(0)).is_err());
                assert!(row
                    .coordinates
                    .realize(Some(1 + MAX_PRODUCT_DRAWS))
                    .is_err());
            }
        }
    }
}

// keep: (c) the shared Product draw precedes the tick's rounds and both exits
#[test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "the test compares the selected tick rows"
)]
fn shared_exponent_rows_follow_tick_order() -> Result<(), &'static str> {
    let levels = Levels::checked(3, &[2], &BitzVersion::DEFAULT).unwrap();
    let shape = Shape::new(9, KeccakRecordShape::GKR_DEPTH).unwrap();
    let mut rows = Vec::new();
    PhaseTable::append_exponent_rows(&mut rows, &levels, Chains::new(Some(&levels), Some(shape)))
        .unwrap();
    let layer = shape.depth() - 1;
    let product = rows
        .iter()
        .position(|row| row.site == RowSite::Keccak(Phase::Product { layer }))
        .unwrap();
    let offset = product + 1 + shape.layer_rounds();
    let [child, beta, combination, ..] = rows.get(offset..).ok_or("missing shared tick")? else {
        return Err("incomplete shared tick");
    };
    assert_eq!(
        rows.get(product).ok_or("missing Product row")?.coordinates,
        Coordinates::KeccakProduct { coefficients: 2 }
    );
    assert_eq!(
        child.site,
        RowSite::Bitz(BitzSite::ExponentChild { layer: 0 })
    );
    assert_eq!(beta.site, RowSite::Keccak(Phase::Beta { layer }));
    assert_eq!(
        combination.site,
        RowSite::Bitz(BitzSite::EquationCombination)
    );
    Ok(())
}

// keep: (c) Membership's work changes once per execution when its applied difficulty changes
#[test]
fn membership_grinds_once_per_execution_after_the_transition() {
    let mut row = PricedRow {
        site: RowSite::Bitz(BitzSite::Membership),
        price: PricedRow::field(6, 0),
        executions: 2,
        coordinates: Coordinates::Fixed(12),
        shared: Vec::new(),
    };
    let unground = row.realize(None).unwrap();
    assert_eq!(unground, bits(0, 3, 2));
    assert_eq!(
        (unground.positive_grinds(), unground.expected_hashes()),
        (0, 0)
    );
    row.price = PricedRow::field(6, 3);
    let ground = row.realize(None).unwrap();
    assert_eq!(ground, bits(3, 3, 2));
    assert_eq!(
        (ground.positive_grinds(), ground.expected_hashes()),
        (2, 16)
    );
}

// keep: (c) the four Fq sites price identically with or without an active lease
#[test]
fn prime_field_rows_realize_on_both_sides_of_the_threshold() {
    for (site, loss, b, below, above) in [
        (BitzSite::FqJoint, 0usize, 0, [137, 203], [7, 99]),
        (BitzSite::FqJoint, 3, 3, [29, 77], [7, 85]),
        (BitzSite::FqOuter, 2, 3, [137, 203], [7, 99]),
        (BitzSite::FqLambda, 1, 2, [137, 203], [7, 99]),
        (BitzSite::FqInner, 2, 3, [137, 203], [7, 99]),
    ] {
        let row = PricedRow {
            site: RowSite::Bitz(site),
            price: PhasePrice::PrimeField { loss },
            executions: usize::from(loss != 0),
            coordinates: Coordinates::Fixed(usize::from(loss != 0)),
            shared: Vec::new(),
        };
        let threshold = if loss == 0 {
            1u128 << 126
        } else {
            (loss as u128) << (128 - b)
        };
        assert!(row.realize(None).is_err());
        for (q, required) in below
            .map(|distance| (threshold - distance, b + u32::from(loss != 0)))
            .into_iter()
            .chain(above.map(|distance| (threshold + distance, b)))
        {
            let modulus = Modulus::new(q).unwrap();
            let (direct, leased) = modulus
                .with_lease(|_| {
                    (
                        draw_bits::<BinaryJoltTranscript>(loss).unwrap(),
                        row.realize(Some(q)).unwrap(),
                    )
                })
                .unwrap();
            assert_eq!(direct, required, "{site:?} at {q}");
            assert_eq!(leased, bits(direct, direct, row.executions));
            assert_eq!(row.realize(Some(q)).unwrap(), leased);
        }
    }
}
