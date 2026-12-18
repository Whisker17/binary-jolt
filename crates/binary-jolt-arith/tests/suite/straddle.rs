#![expect(
    clippy::unwrap_used,
    reason = "literal contract assertions in test code"
)]

use super::common::{asm, interp::Machine};
use binary_jolt_arith::straddle::{
    can_straddle, kind_code, low_pos_mask, straddles, Family, Pair, WIDTHS,
};
use binary_jolt_arith::AccessKind;

/// One access of `kind` at `offset` bytes above x2. Loads write x1, or x0 for
/// the zero-destination kinds; stores take their data from x3.
pub(super) fn instruction(kind: AccessKind, offset: i32) -> Option<u32> {
    Some(match kind {
        AccessKind::LB => asm::lb(1, 2, offset),
        AccessKind::LH => asm::lh(1, 2, offset),
        AccessKind::LW => asm::lw(1, 2, offset),
        AccessKind::LD => asm::ld(1, 2, offset),
        AccessKind::LBU => asm::lbu(1, 2, offset),
        AccessKind::LHU => asm::lhu(1, 2, offset),
        AccessKind::LWU => asm::lwu(1, 2, offset),
        AccessKind::SB => asm::sb(2, 3, offset),
        AccessKind::SH => asm::sh(2, 3, offset),
        AccessKind::SW => asm::sw(2, 3, offset),
        AccessKind::SD => asm::sd(2, 3, offset),
        AccessKind::LOAD2_X0 => asm::lh(0, 2, offset),
        AccessKind::LOAD4_X0 => asm::lw(0, 2, offset),
        AccessKind::LOAD8_X0 => asm::ld(0, 2, offset),
    })
}

// keep: (c) straddle catalogue against the byte-level interpreter
#[test]
fn straddle_catalogue_matches_the_interpreter_on_every_kind_and_offset() {
    let mut observed = Vec::new();
    for kind in AccessKind::ALL {
        for offset in 0..8_u8 {
            let Some(word) = instruction(kind, i32::from(offset)) else {
                assert!(!straddles(kind, offset));
                continue;
            };
            let mut machine = Machine::new(&[(0x100, word)], 0x100, 0x1000, 1, 2)
                .unwrap()
                .with_misaligned_accesses();
            machine.set_register(2, 0x1000).unwrap();
            let (_, straddle) = machine.step_with_straddle().unwrap();
            assert_eq!(
                straddle.is_some(),
                straddles(kind, offset),
                "{kind:?} {offset}"
            );
            if straddle.is_some() {
                observed.push(Pair { kind, offset });
            }
        }
        let offsets = observed
            .iter()
            .filter(|pair| pair.kind == kind)
            .fold(0_u8, |mask, pair| mask | 1 << pair.offset);
        assert_eq!(can_straddle(kind), offsets != 0, "{kind:?}");
        if offsets != 0 {
            assert_eq!(offsets, low_pos_mask(kind.width()), "{kind:?}");
        }
    }
    let spec = [
        AccessKind::LH,
        AccessKind::LHU,
        AccessKind::LW,
        AccessKind::LWU,
        AccessKind::LD,
        AccessKind::LOAD2_X0,
        AccessKind::LOAD4_X0,
        AccessKind::LOAD8_X0,
        AccessKind::SH,
        AccessKind::SW,
        AccessKind::SD,
    ];
    let in_spec_order = |kinds: &[AccessKind]| -> Vec<Pair> {
        kinds
            .iter()
            .flat_map(|&kind| observed.iter().copied().filter(move |p| p.kind == kind))
            .collect()
    };
    let (loads, stores) = spec.split_at(8);
    assert_eq!(Family::StraddleLoad.kinds(), loads);
    assert_eq!(Family::StraddleStore.kinds(), stores);
    assert_eq!(Family::StraddleLoad.pairs(), in_spec_order(loads));
    assert_eq!(Family::StraddleStore.pairs(), in_spec_order(stores));
    assert_eq!(Family::StraddleLoad.pairs().len(), 26);
    assert_eq!(Family::StraddleStore.pairs().len(), 11);
    assert_eq!(observed.len(), 37);
    for kind in AccessKind::ALL {
        let code = spec.iter().position(|&k| k == kind).map(|i| i as u8 + 1);
        assert_eq!(kind_code(kind), code, "{kind:?}");
    }
    assert_eq!(WIDTHS, [2, 4, 8]);
    assert_eq!(WIDTHS.map(low_pos_mask), [0x80, 0xe0, 0xfe]);
}
