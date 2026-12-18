use super::tests::{eq_index, point, run_member};
use binary_jolt_verifier::stages::link::record::{RecordCheck, RecordGeometry};
use jolt_field::{Zero, F128};

#[test]
#[expect(clippy::unwrap_used, reason = "test dimensions are fixed")]
fn nonzero_link_table_forms_match_defining_sum() {
    for calls in [0, 2] {
        for slots in [0, 1] {
            let geometry = RecordGeometry::new(calls, slots).unwrap();
            let rows = 1 << geometry.rounds();
            let alpha = [13, 29, 47, 71].map(F128::from_raw);
            let relation = RecordCheck::link_table(geometry, 3, alpha).unwrap();
            let link_point = point(geometry.rounds(), 83);
            let flags: Vec<Vec<_>> = (0..3)
                .map(|flavour| {
                    (0..rows)
                        .map(|row| {
                            F128::from_raw((17 + flavour * 23 + (row >> slots) * 31) as u128)
                        })
                        .collect()
                })
                .collect();
            let forms: Vec<Vec<_>> = (0..9)
                .map(|form| {
                    (0..rows)
                        .map(|row| F128::from_raw((53 + form * 37 + row * 19) as u128))
                        .collect()
                })
                .collect();
            let mut sum = F128::zero();
            for row in 0..rows {
                for (flavour, flag) in flags.iter().enumerate() {
                    let linear: F128 = alpha
                        .iter()
                        .take(3)
                        .zip(forms.iter().skip(3 * flavour))
                        .map(|(coefficient, form)| *coefficient * form.get(row).copied().unwrap())
                        .sum();
                    sum += eq_index(&link_point, row)
                        * flag.get(row).copied().unwrap()
                        * (linear + alpha.last().copied().unwrap());
                }
            }
            let mut tables = vec![(0..rows).map(|row| eq_index(&link_point, row)).collect()];
            tables.extend(flags);
            tables.extend(forms);
            run_member(&relation, tables, sum);
        }
    }
}
