#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "acceptance fixtures use checked layouts and fixed-size rows"
)]

use binary_jolt_arith::{
    Addon, BaseWords, BitsRow, BytecodeRow, Configuration, LaneWitness, Layout, Variant, Words,
};

use super::common::{asm, harness};

pub const TEST_CONFIGURATIONS: [Configuration; 8] = [
    Configuration::RV64I,
    Configuration::RV64I.with(Addon::M),
    Configuration::RV64I.with(Addon::Zicclsm),
    Configuration::RV64I.with(Addon::Zbc),
    Configuration::RV64I.with(Addon::Xgf128),
    Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128),
    Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Zbc)
        .with(Addon::Xgf128),
    Configuration::ALL_ON,
];

fn bits(layout: &Layout, inc: u64, pos: u8) -> BitsRow {
    let mut bits = [inc, 0, 0, 0];
    layout.write_bytecode_index(&mut bits, 0).unwrap();
    layout.write_ram_index(&mut bits, 0).unwrap();
    layout.write_pos(&mut bits, pos).unwrap();
    bits
}

fn row(variant: Variant) -> BytecodeRow {
    BytecodeRow {
        variant: Some(variant),
        pc: 0x100,
        fall_through_pc: 0x104,
        pc_plus_imm: 0x200,
        rd: 3,
        ..BytecodeRow::default()
    }
}

fn holds(layout: &Layout, row: &BytecodeRow, base: &BaseWords, bits: &BitsRow) -> bool {
    let words = Words::compute(layout, row, base, bits);
    let lane = LaneWitness::assemble(&words);
    assert_eq!(lane.lane_source_violations(), 0);
    layout.check_one_hot(bits).is_ok() && lane.lane_values().holds()
}

// keep: (c) advice accepts the recorded destination value
#[test]
fn advice_accepts_the_recorded_destination_value() {
    for configuration in TEST_CONFIGURATIONS.into_iter().filter(|c| c.adv()) {
        let layout = Layout::new_with_configuration(4, 6, 0x1000, configuration).unwrap();
        let row = row(Variant::ADVICE);
        let base = BaseWords {
            next_pc: row.fall_through_pc,
            ..BaseWords::default()
        };
        for value in [0xab_cdef, 0, 1, 1 << 63, u64::MAX] {
            assert!(
                holds(
                    &layout,
                    &row,
                    &BaseWords {
                        rd_write_value: value,
                        ..base
                    },
                    &bits(&layout, value, 0)
                ),
                "{configuration} advice value {value}"
            );
        }
    }
}

// keep: (e) exit control rejects incorrect target selection
#[test]
fn exit_selects_target_instead_of_fallthrough_for_every_named_line() {
    for configuration in TEST_CONFIGURATIONS.into_iter().filter(|c| c.ap()) {
        let layout = Layout::new_with_configuration(4, 6, 0x1000, configuration).unwrap();
        for variant in [
            Variant::ADVICE,
            Variant::SLL,
            Variant::LB,
            Variant::LBU,
            Variant::OR,
            Variant::SB,
        ] {
            if configuration.selector(variant).is_none() {
                continue;
            }
            let mut row = row(variant);
            let mut base = BaseWords::default();
            let (inc, pos) = match variant {
                Variant::SLL => {
                    row.imm = 1;
                    row.rs1 = 0;
                    base.rs2_value = 3;
                    base.rd_write_value = 6;
                    (6, 1)
                }
                Variant::LB | Variant::LBU => {
                    base.ram_read_value = 7;
                    base.rd_write_value = 7;
                    (7, 0)
                }
                Variant::OR => {
                    base.rs1_value = 1;
                    base.rs2_value = 2;
                    base.rd_write_value = 3;
                    (3, 0)
                }
                Variant::SB => {
                    base.rd_write_value = 5;
                    base.rd_pre_value = 5;
                    (5, 0)
                }
                Variant::ADVICE => (0, 0),
                _ => unreachable!(),
            };
            let committed = bits(&layout, inc, pos);
            for exit in [false, true] {
                row.exit = exit;
                for target in [false, true] {
                    base.next_pc = if target {
                        row.pc_plus_imm
                    } else {
                        row.fall_through_pc
                    };
                    assert_eq!(
                        holds(&layout, &row, &base, &committed),
                        exit == target,
                        "{configuration} {variant:?} exit={exit} target={target}"
                    );
                }
            }
        }
    }
}

// keep: (d) LUI operand normalization and x0 encoding
#[test]
fn lui_normalizes_before_the_zero_destination_rewrite() {
    for configuration in TEST_CONFIGURATIONS {
        let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
        let bytecode = harness::bytecode(&[(0, asm::lui(5, 1)), (4, asm::lui(0, 1))], &layout);
        let [first, second, ..] = bytecode.rows() else {
            unreachable!()
        };
        assert_eq!(
            (first.variant, first.rs1, first.rs2, first.rd, first.imm),
            (Some(Variant::ADD), 0, 0, 5, 4096)
        );
        assert_eq!((second.variant, second.rd), (Some(Variant::NOOP), 0));
    }
}

// keep: (e) JALR control rejects the wrong expansion-row low bit
#[test]
fn jalr_low_bit_control_follows_expansion_membership() {
    for configuration in Configuration::ALL {
        let layout = Layout::new_with_configuration(1, 6, 0, configuration).unwrap();
        let row = BytecodeRow {
            variant: Some(Variant::JALR_X0),
            imm: 1,
            ..BytecodeRow::default()
        };
        for (next_pc, low) in [(0, true), (1, false)] {
            let mut committed = bits(&layout, 0, 0);
            let lane = layout.jalr_low_bit();
            committed[lane / 64] |= u64::from(low) << (lane % 64);
            let base = BaseWords {
                next_pc,
                ..BaseWords::default()
            };
            assert_eq!(
                holds(&layout, &row, &base, &committed),
                low || !configuration.ap(),
                "{configuration} next={next_pc}"
            );
        }
    }
}
