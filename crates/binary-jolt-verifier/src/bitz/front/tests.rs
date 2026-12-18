use super::{advice_claims, plan_records};
use crate::bitz::bridge::weights::{Omega, OmegaTensor, TableBits};
use crate::bitz::leaves::{AdviceEndpoint, AdviceKind, NormalizedLeaves};
use crate::bitz::plan::{IntegerClass, PlanError};
use crate::stages::reduce::cycles::family::{tests::check_producer_terminal, Window};
use binary_jolt_arith::integer::placement::{PrefixSegment, RecordPlacement};
use binary_jolt_arith::integer::{MOpcode, UpperCells};
use binary_jolt_arith::{Addon, Configuration, Layout};
use jolt_field::{Zero, F128};

// keep: (a) Empty opcode counts omit the Bitz section
#[test]
fn component_plan_empty_counts_have_no_section() {
    assert_eq!(plan_records(&[0; MOpcode::ALL.len()], 22), Ok(None));
}

// keep: (a) Public P1 planning preserves mixed opcode order, sizes and exponents
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "literal opcode counts and pinned P1 fixture"
)]
fn component_plan_uses_opcode_order_for_mixed_counts() {
    let mut counts = [0; MOpcode::ALL.len()];
    counts[MOpcode::MULHU as usize] = 3;
    counts[MOpcode::DIVU as usize] = 1;
    counts[MOpcode::MULW as usize] = 7;
    counts[MOpcode::DIV as usize] = 2;
    let selected = plan_records(&counts, 22).unwrap().unwrap();
    assert_eq!((selected.log_records, selected.layout.log_N), (4, 12));
    assert_eq!(
        selected
            .layout
            .rectangles
            .iter()
            .map(|rectangle| (rectangle.class, rectangle.size))
            .collect::<Vec<_>>(),
        [
            (IntegerClass::Div, 1024),
            (IntegerClass::Mulhu, 512),
            (IntegerClass::Divu, 512),
            (IntegerClass::Mulw, 512),
            (IntegerClass::Mulhu, 256),
            (IntegerClass::Mulw, 256),
            (IntegerClass::Mulw, 128),
        ]
    );
}

// keep: (e) Component planning rejects oversized layouts
#[test]
#[expect(clippy::indexing_slicing, reason = "literal boundary opcode counts")]
fn component_plan_preserves_layout_limit_error() {
    let mut counts = [0; MOpcode::ALL.len()];
    counts[MOpcode::MULHU as usize] = 1 << 28;
    counts[MOpcode::DIVU as usize] = 1;
    assert_eq!(
        plan_records(&counts, 30),
        Err(PlanError::LayoutTooLarge {
            needed: 37,
            limit: 36,
        })
    );
}

// keep: (c) advice tensors restrict each logical word row to its physical bits.
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "the two-record advice fixture is admitted"
)]
fn narrow_advice_projects_each_tensor_row() {
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let opcode = MOpcode::MULW;
    let counts = MOpcode::ALL.map(|op| if op == opcode { 2 } else { 0 });
    let placement = RecordPlacement::new(&layout, 6, &counts, &[]).unwrap();
    let omega = Omega::tensors(vec![OmegaTensor::new(
        0,
        Vec::new(),
        TableBits::Word,
        (1..=128).map(F128::from_raw).collect(),
    )
    .unwrap()])
    .unwrap();
    let leaves = NormalizedLeaves {
        advice: vec![AdviceEndpoint {
            kind: AdviceKind::M(opcode),
            omega,
            value: F128::zero(),
        }],
        ..NormalizedLeaves::default()
    };
    let claims = advice_claims(&placement, &leaves).unwrap();
    assert_eq!(claims.len(), 1);
    let reads = &claims.first().unwrap().reads;
    assert_eq!(reads.len(), 1);
    let read = reads.first().unwrap();
    read.check(placement.geometry().log_rows()).unwrap();
    assert_eq!(
        read.windows.first(),
        Some(&Window::Table(
            (1..=32).chain(65..=96).map(F128::from_raw).collect()
        ))
    );
}

// keep: (c) Narrow interleaved reads ignore every odd cell, including after a rebind.
#[test]
#[expect(clippy::unwrap_used, reason = "fixed mixed MUL and MULW placement")]
fn narrow_in_word_ignores_odd_cells() {
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = |wide| {
        MOpcode::ALL.map(|op| {
            if op == MOpcode::MUL {
                wide
            } else if op == MOpcode::MULW {
                3
            } else {
                0
            }
        })
    };
    let prefix = [PrefixSegment {
        exponent: 7,
        packed_read: true,
    }];
    let mixed = RecordPlacement::new(&layout, 12, &counts(5), &prefix).unwrap();
    let scale = F128::from_raw(7);
    let word = OmegaTensor::new(
        0,
        vec![],
        TableBits::Word,
        (1..=128).map(F128::from_raw).collect(),
    )
    .unwrap()
    .scaled(scale);
    let endpoint = |opcode, tensor| AdviceEndpoint {
        kind: AdviceKind::M(opcode),
        omega: Omega::tensors(vec![tensor]).unwrap(),
        value: F128::zero(),
    };
    let leaves = NormalizedLeaves {
        advice: vec![
            endpoint(MOpcode::MULW, word.clone()),
            endpoint(
                MOpcode::MULW,
                OmegaTensor::scalar_window(0, vec![]).unwrap().scaled(scale),
            ),
            endpoint(MOpcode::MUL, word),
        ],
        ..Default::default()
    };
    let rebound = mixed.clone().with_live_counts(&counts(0)).unwrap();
    for placement in [&mixed, &rebound] {
        assert_eq!(
            placement.advice().unwrap().upper_cells(),
            Some(UpperCells::InWord)
        );
        let (advice, _) = placement.record_rects().unwrap();
        let claims = advice_claims(placement, &leaves).unwrap();
        let [narrow, scalar, wide] = <&[_; 3]>::try_from(claims.as_slice()).unwrap();
        let mut even = Vec::new();
        let mut odd = Vec::new();
        for rank in 0..placement.ranks() {
            let local = |opcode| {
                placement.tiles_for(opcode).find_map(|tile| {
                    let offset = rank.checked_sub(tile.global_start)?;
                    (offset < 1 << tile.log_size).then_some(tile.local_start + offset)
                })
            };
            let narrow_row = local(MOpcode::MULW).filter(|&j| j < 2);
            let wide_row = local(MOpcode::MUL).filter(|&j| j < 2);
            for k in 0..64 {
                let (column, row) = advice.cell(rank, k).unwrap();
                let weight = |j: u64, b: u64| scale * F128::from_raw(u128::from(64 * j + b + 1));
                let expected = match narrow_row {
                    Some(j) if k % 2 == 0 => {
                        let w = weight(j, k / 2);
                        even.push((column, row, w));
                        w
                    }
                    Some(_) => {
                        odd.push((column, row));
                        F128::zero()
                    }
                    None => F128::zero(),
                };
                assert_eq!(narrow.lifted_at_cell(column, row), expected);
                assert_eq!(
                    scalar.lifted_at_cell(column, row),
                    if narrow_row == Some(0) && k == 0 {
                        scale
                    } else {
                        F128::zero()
                    }
                );
                assert_eq!(
                    wide.lifted_at_cell(column, row),
                    wide_row.map_or(F128::zero(), |j| weight(j, k / 2 + 32 * (k % 2)))
                );
            }
        }
        assert_eq!((even.len(), odd.len()), (64, 64));
        let dot = |extra: &[(usize, u64)]| {
            even.iter()
                .step_by(3)
                .map(|&(c, r, _)| (c, r))
                .chain(extra.iter().copied())
                .map(|(c, r)| narrow.lifted_at_cell(c, r))
                .sum::<F128>()
        };
        let honest = dot(&[]);
        for &cell in &odd {
            assert_eq!(dot(&[cell]), honest);
        }
        assert_eq!(dot(&odd), honest);
        let sheets = placement.geometry().log_committed_sheets();
        check_producer_terminal(vec![narrow.clone()], vec![even], (12, sheets, sheets), 13);
    }
}
