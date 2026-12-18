use super::*;
use crate::bitz::bridge::weights::MAX_TERMS;

// keep: (e) Admission enforces the aggregate source term limit
#[test]
fn source_term_limit_precedes_weight_compilation() {
    let layout = layout(MOpcode::MUL, 1);
    let levels = Levels::checked(8, &[8], &BitzVersion::DEFAULT).unwrap();
    let terms = vec![
        TensorTerm {
            table: 0,
            rows: vec![element(1); 256],
            columns: Vec::new(),
        };
        MAX_TERMS + 1
    ];
    let mut claim = BitClaim {
        kind: ClaimKind::LeftLeaf,
        level: 0,
        terms,
        value: F128::default(),
    };
    // The geometry guard rejects the aggregate length before compilation
    // reaches the last term's incompatible column point.
    claim.terms.last_mut().unwrap().columns.push(element(2));
    assert_eq!(
        compile(&layout, &levels, &[claim]),
        Err(LeavesError::Weight)
    );
}
