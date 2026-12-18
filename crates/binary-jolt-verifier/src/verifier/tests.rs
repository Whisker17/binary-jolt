use super::SheetFold;
use crate::commitment::{BitsGeometry, BitsOpening, FaceClaim, StaticGeometry, StaticOpening};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_arith::Layout;
use jolt_field::{One, F128};
use jolt_transcript::{prover_transcript, FieldTranscript, Keccak};
use std::borrow::Cow;

// keep: (e) one-sheet fold rejects the wrong column width
#[test]
fn one_sheet_fold_keeps_the_columns_and_rejects_other_widths() {
    use crate::points::eq_index;
    use jolt_field::Zero;

    let layout = Layout::new(24, 24, 0).unwrap();
    let mut random = prover_transcript::<Keccak>(
        &jolt_transcript::protocol_tag(b"sheet-fold-table"),
        b"table",
    );
    let table: Vec<F128> = random.challenge_vector(256 * 4).unwrap();
    let cycle = random.challenge_vector(2).unwrap();
    let columns: Vec<_> = (0..256)
        .map(|y| {
            (0..4)
                .map(|j| table[y + 256 * j] * eq_index(&cycle, j).unwrap())
                .sum::<F128>()
        })
        .collect();
    let fold = |columns: &[F128]| {
        let mut transcript = prover_transcript::<Keccak>(
            &jolt_transcript::protocol_tag(b"sheet-fold-point"),
            b"point",
        );
        let folded = SheetFold::new(&layout, columns, &cycle, &mut transcript).unwrap();
        assert!(matches!(folded.columns, Cow::Borrowed(_)));
        let rho = transcript.challenge_vector(8).unwrap();
        let value = BitsOpening {
            geometry: BitsGeometry { log_rows: 2 },
            column_point: &rho,
            row_point: &folded.row_point,
            columns: &folded.columns,
        }
        .value();
        (value, rho, folded.row_point)
    };
    let (value, rho, row_point) = fold(&columns);
    assert_eq!(row_point, cycle);
    let point: Vec<_> = rho.iter().chain(&row_point).copied().collect();
    let expected: F128 = table
        .iter()
        .enumerate()
        .map(|(i, v)| *v * eq_index(&point, i).unwrap())
        .sum();
    assert_ne!(expected, F128::zero());
    assert_eq!(value, expected);
    let mut changed = columns.clone();
    changed[37] += F128::one();
    assert_ne!(fold(&changed).0, expected);
    let mut transcript = prover_transcript::<Keccak>(
        &jolt_transcript::protocol_tag(b"sheet-fold-point"),
        b"point",
    );
    let doubled: Vec<_> = columns.iter().chain(&columns).copied().collect();
    assert!(matches!(
        SheetFold::new(&layout, &doubled, &cycle, &mut transcript),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::ProofShape
        ))
    ));
}

// keep: (e) static faces must agree with the admitted opening geometry before any scheme reads
#[test]
fn main_opening_rejects_shape_before_scheme() {
    for committed in [true, false] {
        for bytecode in [true, false] {
            for image in [true, false] {
                let face = || FaceClaim {
                    row_point: &[],
                    column_point: &[],
                    columns: &[],
                };
                let result = StaticOpening::of_faces(
                    committed.then(|| StaticGeometry::new(1, 2).unwrap()),
                    bytecode.then(face),
                    image.then(face),
                );
                if committed != bytecode || (image && !committed) {
                    assert!(matches!(result, Err(ProofDecodeError::ProofShape)));
                } else {
                    assert_eq!(result.unwrap().is_some(), committed);
                }
            }
        }
    }
}
