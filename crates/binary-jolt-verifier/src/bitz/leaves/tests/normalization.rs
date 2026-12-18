use super::*;

// keep: (c) Signed-remainder parity separates the tagged gap bit
#[test]
fn signed_rem_parity_separates_the_tagged_gap_bit_before_decoder_coefficients() {
    for opcode in [MOpcode::REM, MOpcode::REMW] {
        let layout = layout(opcode, 3);
        let levels = levels(&layout);
        let records = records(opcode);
        let parities = vec![true; 1 << layout.log_bits().min(12)];
        let term = TensorTerm {
            table: 0,
            rows: parities
                .iter()
                .map(|&bit| F128::from_raw(u128::from(bit)))
                .collect(),
            columns: Vec::new(),
        };
        let value = term_value(&term, &logical_bits(&layout, &records));
        let claim = BitClaim {
            kind: ClaimKind::Parity,
            level: 0,
            terms: vec![term],
            value,
        };
        let compiled = compile(&layout, &levels, &[claim]).unwrap();
        let splits = split_values(&compiled, &records, &[]);
        let bound = compiled.bind(&splits, &mut session()).unwrap();
        assert_eq!(bound.decoder_inputs().count(), 2);
        let z = bound
            .pieces()
            .iter()
            .find(|piece| {
                piece.piece.class
                    == PieceClass::Native {
                        opcode,
                        source: SourceId::ShouldBranch,
                    }
            })
            .unwrap();
        assert_eq!(z.value, F128::one());
        let _ = bound
            .normalize(|decoder| {
                assert!(decoder
                    .iter()
                    .all(|piece| piece.value == piece_value(&piece.piece, &records, &[])));
                Ok(SparseEndpoints::default())
            })
            .unwrap();
    }
}

// keep: (c) Late digit reconstruction includes the implicit zero indicator
#[test]
fn late_digit_points_normalize_to_seven_indicators_and_affine_zero() {
    let record_point = vec![element(15), element(29)];
    let digit_point = [element(30), element(31), element(32)];
    let digit_weights = equality_table(&digit_point).unwrap();
    let records = equality_table(&record_point).unwrap();
    let positions = [0, 7, 3];
    let value = positions
        .iter()
        .zip(&records)
        .map(|(&position, &weight)| weight * digit_weights[position])
        .sum::<F128>();
    let endpoint = PositionDigitEndpoint {
        opcode: MOpcode::REM,
        digit: Below::new(1).unwrap(),
        record_point: record_point.clone(),
        digit_point,
        value,
    }
    .normalize()
    .unwrap();
    assert_eq!(
        endpoint.claim.source,
        SourceId::PositionOneHot(Below::new(1).unwrap())
    );
    let from_source = positions
        .iter()
        .enumerate()
        .map(|(record, &digit)| {
            endpoint
                .claim
                .omega
                .evaluate(&boolean(record, 2), &boolean(digit, 6))
                .unwrap()
        })
        .sum::<F128>();
    assert_eq!(from_source, value);
}

// keep: (c) Complement, sign, and gap bits agree with primitive sources
#[test]
fn complement_sign_and_tagged_gap_bits_normalize_to_their_primitive_sources() {
    let layout = layout(MOpcode::DIV, 1);
    let levels = levels(&layout);
    let record = Record {
        rs1: 1 << 63,
        ..Record::default()
    };
    let mut rows = vec![F128::from_raw(0); 1 << layout.log_bits()];
    rows[3 * 64 + 5] = F128::one();
    let claim = BitClaim {
        kind: ClaimKind::LeftLeaf,
        level: 0,
        terms: vec![TensorTerm {
            table: 0,
            rows,
            columns: vec![],
        }],
        value: F128::one(),
    };
    let compiled = compile(&layout, &levels, &[claim]).unwrap();
    let splits = split_values(&compiled, &[record], &[]);
    let normalized = compiled
        .bind(&splits, &mut session())
        .unwrap()
        .normalize(|_| Ok(SparseEndpoints::default()))
        .unwrap();
    let sign = normalized
        .native
        .iter()
        .find(|endpoint| endpoint.claim.source == SourceId::Rs1Value)
        .unwrap();
    assert_eq!(sign.claim.value, F128::one());
    assert_eq!(
        sign.claim.omega.evaluate(&[], &boolean(63, 6)).unwrap(),
        F128::one()
    );
    assert_eq!(
        sign.claim.omega.evaluate(&[], &boolean(5, 6)).unwrap(),
        F128::from_raw(0)
    );
    assert_eq!(
        normalized.advice[0]
            .omega
            .evaluate(&[], &boolean(5, 6))
            .unwrap(),
        F128::one()
    );

    let layout = self::layout(MOpcode::REM, 1);
    let levels = self::levels(&layout);
    let record = Record {
        zero_divisor: true,
        ..Record::default()
    };
    let mut rows = vec![F128::from_raw(0); 1 << layout.log_bits()];
    rows[319] = F128::one();
    let claim = BitClaim {
        kind: ClaimKind::Parity,
        level: 0,
        terms: vec![TensorTerm {
            table: 0,
            rows,
            columns: vec![],
        }],
        value: F128::one(),
    };
    let compiled = compile(&layout, &levels, &[claim]).unwrap();
    let splits = split_values(&compiled, &[record], &[]);
    let bound = compiled.bind(&splits, &mut session()).unwrap();
    assert!(bound
        .decoder_inputs()
        .all(|piece| piece.value == F128::from_raw(0)));
    let normalized = bound.normalize(|_| Ok(SparseEndpoints::default())).unwrap();
    let z = normalized
        .native
        .iter()
        .find(|endpoint| endpoint.claim.source == SourceId::ShouldBranch)
        .unwrap();
    assert_eq!(z.claim.value, F128::one());
    assert!(z.claim.omega.is_scalar());
}
