#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests assert successful setup"
)]

use super::*;

// keep: (c) Capacity charges cover every prefix and distinguish a list from a merge.
#[test]
fn capacity_and_merged_weights_have_different_limits() {
    let mut peak = 0;
    for capacity in 1u32..1 << 16 {
        peak = peak.max(capacity.count_ones() as usize);
        assert_eq!(term_charge(capacity, 1), Ok(peak));
    }
    assert_eq!(term_charge(1 << 22, 3), Err(TermLimit { terms: 66 }));
    let mut budget = TermBudget::default();
    assert_eq!(budget.add(MAX_TERMS + 1), None);
    budget.terms = usize::MAX;
    assert_eq!(budget.add(1), None);
    budget.lists = usize::MAX;
    assert_eq!(budget.total(), None);
}

// keep: (c) Rebinding changes the translated lists but leaves one draw per endpoint.
#[test]
fn repeated_endpoints_keep_their_own_translation_limits() {
    use crate::bitz::bridge::claims::{SourceComposition, SourceId, VirtualBitClaim};
    use crate::bitz::bridge::verify::combine_gathers;
    use crate::transcript::recorded_fixture;
    use binary_jolt_arith::{Addon, Configuration, Layout};
    use jolt_transcript::ScriptedTranscript;

    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let div = |n| MOpcode::ALL.map(|opcode| if opcode == MOpcode::DIV { n } else { 0 });
    let reserved = RecordPlacement::new(&layout, 25, &div(1 << 22), &[]).unwrap();
    let check = |placement: &RecordPlacement, ops: &[MOpcode], log, tiles| {
        let tensor = OmegaTensor::scalar_window(0, point(7, log)).unwrap();
        let weight = Omega::tensors(vec![tensor.clone()]).unwrap();
        let mut budget = TermBudget::default();
        let claims: Vec<_> = ops
            .iter()
            .map(|&opcode| {
                let terms = weight.translated_len(opcode, placement).unwrap();
                assert_eq!(terms, tiles);
                budget.add(terms).unwrap();
                VirtualBitClaim {
                    source: SourceId::Rs2Value,
                    omega: weight.clone(),
                    value: F128::one(),
                }
            })
            .collect();
        let draws = point(17, claims.len());
        let mut transcript =
            ScriptedTranscript::with_script(recorded_fixture(b"endpoint terms"), draws.clone());
        let composition = SourceComposition::of(claims.iter().map(|claim| claim.source));
        let gathers = combine_gathers(
            ops.iter().copied().map(Some).zip(&claims),
            placement,
            &[(SourceId::Rs2Value, budget)],
            &mut transcript,
        )
        .unwrap();
        assert_eq!(composition.gather_draws(), ops.len());
        assert_eq!(composition.record_draws(), 2);
        assert_eq!(gathers[0].value, draws.into_iter().sum::<F128>());
        assert_eq!(gathers[0].omega.term_count(), budget.total().unwrap());
        if tiles == 22 {
            assert!(Omega::tensors(vec![tensor; 3])
                .unwrap()
                .on_tiles(MOpcode::DIV, placement)
                .is_err());
        }
    };
    for (count, tiles) in [((1 << 22) - 1, 22), (1 << 22, 1)] {
        let bound = reserved.clone().with_live_counts(&div(count)).unwrap();
        check(&bound, &[MOpcode::DIV; 3], 22, tiles);
        check(&bound, &[MOpcode::DIV; 4], 22, tiles);
    }
    let cap = 1 << 23;
    let census = MOpcode::ALL.map(|op| match op {
        MOpcode::DIV | MOpcode::DIVW | MOpcode::REM | MOpcode::REMW | MOpcode::REMUW => cap,
        MOpcode::MUL
        | MOpcode::MULH
        | MOpcode::MULHSU
        | MOpcode::MULHU
        | MOpcode::MULW
        | MOpcode::DIVU
        | MOpcode::DIVUW
        | MOpcode::REMU => cap - 1,
    });
    let full = RecordPlacement::new(&layout, 27, &census, &[]).unwrap();
    check(&full, &[MOpcode::DIVU; 3], 23, 23);
    let all = RecordPlacement::new(&layout, 10, &[31; MOpcode::ALL.len()], &[]).unwrap();
    check(&all, &MOpcode::ALL, 5, 5);
}

// keep: (c) scaled lane weights contract their common tensor once at a point
#[test]
#[expect(clippy::unwrap_used, reason = "fixed compact tensor geometry")]
fn scaled_lane_weights_share_the_unscaled_contraction() {
    let point = [F128::from_raw(3)];
    let bits = [F128::from_raw(9); WORD_BITS];
    let tensor = OmegaTensor::word_window(0, point.to_vec(), &bits).unwrap();
    let mut contractions = WeightContractions::default();
    for scale in [4, 19] {
        let weight = Omega::tensors(vec![tensor.clone().scaled(F128::from_raw(scale))]).unwrap();
        assert_eq!(
            contractions.evaluate(&weight, &point, &bits).unwrap(),
            weight.evaluate(&point, &bits).unwrap()
        );
    }
    assert_eq!(contractions.values.len(), 1);
}

// keep: (c) neighboring lane terms can share the point, row, both, or neither
#[test]
fn adjacent_lane_contractions_match_fresh_evaluation() {
    let record = point(29, 5);
    let bits = point(7, WORD_BITS);
    let point = PointSlice::new(point(23, 3));
    let table = Arc::new((1..=256).map(F128::from_raw).collect::<Vec<_>>());
    let mut cache = WeightContractions::default();
    for (start, len, row, low_log) in [
        (0, 3, 0, 1),
        (0, 3, 2, 1),
        (16, 3, 2, 1),
        (16, 2, 2, 1),
        (16, 2, 2, 0),
        (16, 2, 2, 0),
    ] {
        let tensor = OmegaTensor::on_rows(
            start,
            point.prefix(len),
            TableBits::Word,
            Arc::clone(&table),
            row,
            low_log,
        )
        .unwrap();
        let weight = Omega::tensors(vec![tensor]).unwrap();
        assert_eq!(
            cache.evaluate(&weight, &record, &bits).unwrap(),
            weight.evaluate(&record, &bits).unwrap()
        );
    }
}

// keep: (c) a 64-row table window contracts its shared bit row once in the cache
#[test]
fn table_window_contracts_shared_bit_row_once_in_cache() {
    let record = point(29, 6);
    let r_bit = point(31, WORD_BITS);
    let table: Vec<F128> = (1..=MAX_TERMS as u128).map(F128::from_raw).collect();
    let row = equality_table(&point(37, WORD_BITS)).unwrap();
    let omega = Omega::table_window(0, &table, TableBits::Word, row).unwrap();
    let mut contractions = WeightContractions::default();
    let before = ROW_CONTRACTIONS.with(Cell::get);
    let cached = contractions.evaluate(&omega, &record, &r_bit).unwrap();
    assert_eq!(ROW_CONTRACTIONS.with(Cell::get) - before, 1);
    assert_eq!(cached, omega.evaluate(&record, &r_bit).unwrap());
}

use crate::points::equality_table;

fn point(seed: u128, len: usize) -> Vec<F128> {
    (0..len)
        .map(|k| F128::from_raw(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (k as u128 + 3) << 64))
        .collect()
}

// keep: (c) a short final tile contracts only the shared-table rows it reads
#[test]
fn shared_tables_contract_only_referenced_rows() {
    use binary_jolt_arith::{Addon, Configuration, Layout};
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = MOpcode::ALL
        .map(|op| u64::from(op == MOpcode::MUL) * 64 + u64::from(op == MOpcode::MULW) * 17);
    let placement = RecordPlacement::new(&layout, 10, &counts, &[]).unwrap();
    let table: Vec<F128> = (1..=32 << WORD_BITS).map(F128::from_raw).collect();
    let window = Omega::tensors(vec![OmegaTensor::new(
        0,
        Vec::new(),
        TableBits::Word,
        table,
    )
    .unwrap()])
    .unwrap();
    let omega = window.on_tiles(MOpcode::MULW, &placement).unwrap();
    assert_eq!(omega.table_tensors().len(), 2);
    let before = ROW_CONTRACTIONS.with(Cell::get);
    let record = point(5, placement.log_records().unwrap() as usize);
    let _ = omega.evaluate(&record, &point(11, WORD_BITS)).unwrap();
    assert_eq!(ROW_CONTRACTIONS.with(Cell::get) - before, 17);
}

// keep: (e) Prefix mass rejects an oversized live range
#[test]
fn prefix_mass_is_the_live_indicator_extension() {
    for len in 0..6 {
        let rho = point(len as u128 + 1, len);
        let table = equality_table(&rho).unwrap();
        for live in 0..=(1 << len) {
            let expected = table[..live].iter().copied().sum::<F128>();
            assert_eq!(
                prefix_mass(&rho, live).unwrap(),
                expected,
                "len {len} live {live}"
            );
            assert_eq!(
                dummy_mass(&rho, live).unwrap(),
                table[live..].iter().copied().sum::<F128>()
            );
        }
    }
    assert!(prefix_mass(&point(1, 2), 5).is_err());
}

// keep: (e) Record windows reject misaligned starts
#[test]
fn a_window_is_its_tensor_extension() {
    let (rho, r_bit) = (point(7, 5), point(3, WORD_BITS));
    let window = OmegaTensor::scalar_window(8, point(9, 2)).unwrap();
    let low = equality_table(window.point()).unwrap();
    let table = equality_table(&rho).unwrap();
    let expected = (0..4).map(|i| low[i] * table[8 + i]).sum::<F128>();
    let zero = equality_table(&r_bit).unwrap()[0];
    assert_eq!(window.evaluate(&rho, &r_bit).unwrap(), expected * zero);
    assert!(OmegaTensor::scalar_window(6, point(9, 2)).is_err());
}

/// A table window is the table on its rows and zero elsewhere, and a
/// rank-k weight is bounded by `MAX_TERMS`, not by the record space.
// keep: (e) Weight constructors enforce geometry and rank bounds
#[test]
fn bounded_weights_are_their_defining_tables() {
    let rho = point(17, 4);
    let r_bit = point(19, WORD_BITS);
    let table: Vec<F128> = (0..4).map(|row| F128::from_raw(row * 5)).collect();
    let bits = point(23, WORD_BITS);
    let row = equality_table(&bits).unwrap();
    let window =
        |start, table: &[F128]| Omega::table_window(start, table, TableBits::Word, row.clone());
    let omega = window(8, &table).unwrap();
    assert_eq!(omega.term_count(), 3, "the zero row adds no term");
    let records = equality_table(&rho).unwrap();
    let expected = (0..4)
        .map(|row| table[row] * records[8 + row])
        .sum::<F128>()
        * eq(&bits, &r_bit).unwrap();
    assert_eq!(omega.evaluate(&rho, &r_bit).unwrap(), expected);
    assert!(window(4, &table[..3]).is_err(), "length");
    assert!(window(2, &table).is_err(), "alignment");
    let wide = vec![F128::one(); 2 * MAX_TERMS];
    assert!(window(0, &wide).is_err(), "too many rows");
    assert!(
        Omega::table_window(8, &table, TableBits::Scalar, row).is_err(),
        "row width"
    );

    let term = |seed: u128| {
        let tensor = OmegaTensor::scalar_window(0, point(seed, 2)).unwrap();
        tensor.scaled(F128::from_raw(seed))
    };
    let terms: Vec<_> = (1..=MAX_TERMS as u128).map(term).collect();
    assert_eq!(
        Omega::tensors(terms.clone()).unwrap().term_count(),
        MAX_TERMS
    );
    let mut over = terms;
    over.push(term(999));
    assert!(Omega::tensors(over).is_err());
    assert!(OmegaTensor::new(0, vec![], TableBits::Word, vec![F128::zero(); 8192]).is_err());
}

// keep: (c) Scalar selection matches the bit-zero equality polynomial
#[test]
fn the_scalar_selector_is_the_bit_zero_vertex() {
    let r_bit = point(11, WORD_BITS);
    let zero = equality_table(&r_bit).unwrap()[0];
    let scalar = OmegaTensor::scalar_window(0, Vec::new()).unwrap();
    assert_eq!(scalar.evaluate(&[], &r_bit).unwrap(), zero);
    let p: [F128; WORD_BITS] = point(13, WORD_BITS).try_into().unwrap();
    let word = OmegaTensor::word_window(0, Vec::new(), &p).unwrap();
    assert_eq!(word.evaluate(&[], &r_bit).unwrap(), eq(&p, &r_bit).unwrap());
}
