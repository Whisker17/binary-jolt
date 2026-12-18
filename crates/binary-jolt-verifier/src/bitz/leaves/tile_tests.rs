use crate::bitz::front::advice_claims;
use crate::points::PAIR_FOLDS;
use crate::stages::reduce::cycles::family::{FamilyMember, Window};
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::UpperCells;
use binary_jolt_arith::{Addon, Configuration, Layout};
use jolt_field::Zero;
use std::cell::Cell;

use super::*;
use crate::bitz::piop::{last_live_fixture, last_live_reference};
use crate::bitz::plan::IntegerClass as CatalogClass;
use crate::key::FamilyEntry;
use crate::statement::FamilyDescriptor;

// keep: (c) Rectangle weights agree with the dense extension
#[test]
fn native_and_advice_weights_match_boolean_tables_and_off_cube_extensions() {
    let (counts, layout) = last_live_fixture();
    let row_log = 9;
    let levels =
        Levels::checked(layout.log_bits() as u8, &[row_log], &BitzVersion::DEFAULT).unwrap();
    let term = TensorTerm {
        table: 0,
        rows: (0..1u128 << row_log).map(|i| element(43 + i)).collect(),
        columns: (0..layout.log_bits() - usize::from(row_log))
            .map(|i| element(819 + i as u128))
            .collect(),
    };
    let columns = equality_table(&term.columns).unwrap();
    let compiled = compile(
        &layout,
        &levels,
        &[BitClaim {
            kind: ClaimKind::LeftLeaf,
            level: 0,
            terms: vec![term.clone()],
            value: F128::zero(),
        }],
    )
    .unwrap();

    let configuration = Configuration::RV64I.with(Addon::M);
    let native_layout = Layout::new_with_configuration(4, 5, 0, configuration).unwrap();
    let entries = FamilyEntry::of(configuration);
    let descriptor = FamilyDescriptor::new(&native_layout, 5, &entries, &vec![0; entries.len()])
        .unwrap()
        .with_integer_counts(&counts)
        .unwrap();
    let placement = descriptor.integer_placement().unwrap();
    let global_point = (0..placement.log_records().unwrap())
        .map(|i| element(295 + i as u128))
        .collect::<Vec<_>>();
    let global_eq = equality_table(&global_point).unwrap();
    let (advice_rect, _) = placement.record_rects().unwrap();
    let reference = last_live_reference();
    let opcode = MOpcode::MULHU;
    let block = layout.m_blocks().find(|(op, _)| *op == opcode).unwrap().1;
    let address = |record: usize, bit: usize| {
        let piece = reference.iter().find(|r| {
            r.cls == CatalogClass::Mulhu
                && (r.first..r.first + (1 << r.height)).contains(&(record as u64))
        })?;
        Some(piece.offset as usize + ((record - piece.first as usize) << piece.width) + bit)
    };
    let record_point: Vec<_> = (0..block.log_capacity)
        .map(|i| element(113 + i as u128))
        .collect();
    let bit_point: Vec<_> = (0..6).map(|i| element(151 + i)).collect();
    let record_eq = equality_table(&record_point).unwrap();
    let bit_eq = equality_table(&bit_point).unwrap();
    for (key, word) in [
        (
            PieceClass::Native {
                opcode,
                source: SourceId::Rs1Value,
            },
            RecordWord::Rs1,
        ),
        (PieceClass::Advice(opcode), RecordWord::Advice),
    ] {
        let view = opcode
            .class()
            .views()
            .iter()
            .find(|view| view.kind == ViewKind::Word(word))
            .unwrap();
        let piece = compiled.claims()[0]
            .pieces()
            .iter()
            .find(|piece| piece.class == key)
            .unwrap();
        let PieceWeight::Original(omega) = &piece.weight else {
            panic!("expected an original source weight");
        };
        assert!(omega.table_tensors().iter().all(|tensor| reference
            .iter()
            .any(|r| r.cls == CatalogClass::Mulhu && tensor.start() as u64 == r.first)));
        let mut full = F128::zero();
        for (record, &r_eq) in record_eq.iter().enumerate() {
            for (bit, &b_eq) in bit_eq.iter().enumerate() {
                let original =
                    address(record, view.offset as usize + bit).map_or(F128::zero(), |address| {
                        term.rows[address % term.rows.len()] * columns[address / term.rows.len()]
                    });
                assert_eq!(
                    omega
                        .evaluate(&boolean(record, block.log_capacity), &boolean(bit, 6))
                        .unwrap(),
                    original
                );
                full += r_eq * b_eq * original;
            }
        }
        assert_eq!(omega.evaluate(&record_point, &bit_point).unwrap(), full);
        let mut live = F128::zero();
        for tile in placement
            .tiles()
            .iter()
            .filter(|tile| tile.class_id == opcode)
        {
            for offset in 0..1 << tile.log_size {
                let record = (tile.local_start + offset) as usize;
                let global = (tile.global_start + offset) as usize;
                for (bit, &b_eq) in bit_eq.iter().enumerate() {
                    let address = address(record, view.offset as usize + bit).unwrap();
                    live += global_eq[global]
                        * b_eq
                        * term.rows[address % term.rows.len()]
                        * columns[address / term.rows.len()];
                }
            }
        }
        let global_omega = omega.on_tiles(opcode, placement).unwrap();
        assert_eq!(
            global_omega.evaluate(&global_point, &bit_point).unwrap(),
            live
        );
        if key == PieceClass::Advice(opcode) {
            let normalized = NormalizedLeaves {
                advice: vec![AdviceEndpoint {
                    kind: AdviceKind::M(opcode),
                    omega: omega.clone(),
                    value: live,
                }],
                ..NormalizedLeaves::default()
            };
            let claims = advice_claims(placement, &normalized).unwrap();
            let [claim] = claims.as_slice() else {
                panic!("all advice reads must remain one endpoint");
            };
            let upper = placement.upper_rects();
            assert!(claim.reads.iter().all(|read| upper
                .as_ref()
                .is_some_and(|rects| rects.spans().iter().any(|span| span.rect == read.rect))
                || advice_rect
                    .spans()
                    .iter()
                    .any(|span| span.rect == read.rect)));
            // The claim's extension at the logical point, expanded over the
            // cells of the live ranks' words and upper slots.
            let advice = placement.advice().unwrap();
            let half = 1u64 << advice.shared_log_stride();
            let mut opened = F128::zero();
            for record in 0..placement.live() {
                let at = |bit: u64, (column, row): (usize, u64)| {
                    claim.lifted_at_cell(column, row)
                        * global_eq[record as usize]
                        * bit_eq[bit as usize]
                };
                for bit in 0..1 << advice.word_log_stride() {
                    let cell = advice.word_cell(bit as u32);
                    opened += at(bit, advice_rect.cell(record, u64::from(cell)).unwrap());
                }
                if upper.is_some() && placement.upper_span(record).is_some() {
                    let log_stride = advice.upper_log_stride().unwrap();
                    for offset in 0..1 << log_stride {
                        opened += at(
                            half + offset,
                            placement.upper_cell(record, offset as u32).unwrap(),
                        );
                    }
                }
            }
            assert_eq!(opened, live);
            assert!(advice_rect.cell(advice.ranks(), 0).is_err());
        }
    }
}

// keep: (e) Leaf binding rejects mismatched endpoint values
#[test]
fn mismatched_endpoint_terms_are_rejected() {
    let (_, layout) = last_live_fixture();
    let row_log = 9;
    let levels =
        Levels::checked(layout.log_bits() as u8, &[row_log], &BitzVersion::DEFAULT).unwrap();
    let block = layout
        .m_blocks()
        .find(|&(opcode, _)| opcode == MOpcode::MULHU)
        .unwrap()
        .1;
    let last = block.records - 1;
    let reference = last_live_reference();
    let mulhu = reference
        .iter()
        .find(|rect| {
            rect.cls == CatalogClass::Mulhu
                && (rect.first..rect.first + (1 << rect.height)).contains(&last)
        })
        .unwrap();
    let view = MOpcode::MULHU
        .class()
        .views()
        .iter()
        .find(|view| view.kind == ViewKind::Word(RecordWord::Rs1))
        .unwrap();
    let address = mulhu.offset + ((last - mulhu.first) << mulhu.width) + u64::from(view.offset);
    let compiled = compile(
        &layout,
        &levels,
        &[BitClaim {
            kind: ClaimKind::LeftLeaf,
            level: 0,
            terms: vec![TensorTerm {
                table: 0,
                rows: vec![F128::one(); 1 << row_log],
                columns: boolean(
                    (address >> row_log) as usize,
                    layout.log_bits() - usize::from(row_log),
                ),
            }],
            value: F128::one(),
        }],
    )
    .unwrap();
    assert_eq!(compiled.claims()[0].constant(), F128::zero());
    let endpoint = compiled.claims()[0]
        .pieces()
        .iter()
        .position(|piece| {
            piece.class
                == PieceClass::Native {
                    opcode: MOpcode::MULHU,
                    source: SourceId::Rs1Value,
                }
        })
        .unwrap();
    let mut splits = vec![F128::zero(); compiled.split_count()];
    let PieceWeight::Original(omega) = &compiled.claims()[0].pieces()[endpoint].weight else {
        panic!("expected an original source weight");
    };
    splits[endpoint] = omega
        .evaluate(&boolean(last as usize, block.log_capacity), &boolean(0, 6))
        .unwrap();
    assert_eq!(splits[endpoint], F128::one());
    let _bound = compiled.clone().bind(&splits, &mut session()).unwrap();
    splits[endpoint] = F128::zero();
    assert_eq!(
        compiled.bind(&splits, &mut session()),
        Err(LeavesError::SplitSum { claim: 0 })
    );
}

// keep: (c) a narrow record's advice reads keep one coefficient per low cell, and the cycle restriction folds only those
#[test]
fn narrow_advice_reads_materialize_only_the_low_half() {
    let base =
        Layout::new_with_configuration(18, 18, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = MOpcode::ALL.map(|op| {
        u64::from(op == MOpcode::MUL) * 131_073 + u64::from(op == MOpcode::MULW) * 131_071
    });
    let (_, placement) = RecordPlacement::with_native_layout(&base, 19, &counts, &[]).unwrap();
    let advice = placement.advice().unwrap();
    assert_eq!(advice.upper_cells(), Some(UpperCells::InWord));
    // MULW's 2^17-record class window with 32 low rows, as at first row exponent 12.
    let table = (0..32 * 64).map(element).collect();
    let point = (0..12).map(|i| element(700 + i)).collect();
    let normalized = NormalizedLeaves {
        advice: vec![AdviceEndpoint {
            kind: AdviceKind::M(MOpcode::MULW),
            omega: Omega::tensors(vec![
                OmegaTensor::new(0, point, TableBits::Word, table).unwrap()
            ])
            .unwrap(),
            value: F128::zero(),
        }],
        ..NormalizedLeaves::default()
    };
    let claims = advice_claims(&placement, &normalized).unwrap();
    let [claim] = claims.as_slice() else {
        panic!("one advice endpoint");
    };
    let entries: usize = claim
        .reads
        .iter()
        .flat_map(|read| &read.windows)
        .filter_map(Window::table_entries)
        .map(<[F128]>::len)
        .sum();
    let geometry = placement.geometry();
    let member = FamilyMember::draw(
        claims,
        19,
        geometry.log_committed_sheets(),
        geometry.log_committed_sheets(),
        &mut session(),
    )
    .unwrap();
    let cycle: Vec<_> = (0..19).map(|i| element(900 + i)).collect();
    let before = PAIR_FOLDS.with(Cell::get);
    let _ = member.column_weights(&cycle).unwrap();
    // Seventeen tables keep their 32 table-column cells beside the half selector.
    assert_eq!(PAIR_FOLDS.with(Cell::get) - before, 415 * 32 - 17 * 32);
    assert_eq!(entries, 415 * 32);
}
