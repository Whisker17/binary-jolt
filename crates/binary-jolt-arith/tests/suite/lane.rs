//! The lane relation against word-level constraints and mutations.
#![expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "test fixtures require successful construction"
)]

use super::cells::set_bit;
use binary_jolt_arith::{
    BaseWords, BitsRow, BytecodeRow, Configuration, LaneBlock, LaneValues, LaneWitness, Layout,
    Variant, Words,
};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Operand pairs `(rs1, rs2)`. The immediate is zero, so a comparison's
/// right key is `rs2` (its form is `rs2 + imm`).
fn operand_patterns(rng: &mut ChaCha8Rng) -> Vec<(u64, u64)> {
    let x = rng.next_u64();
    vec![
        (0, 0),
        (x, x),
        (x, x ^ (1 << 63)),
        (x, x ^ 1),
        (x, x ^ (1 << 62)),
        (0, 1 << 63),
        (1 << 63, 0),
        (u64::MAX, 0),
        (0, u64::MAX),
        (rng.next_u64(), rng.next_u64()),
    ]
}

fn lane_holds(words: &Words) -> bool {
    LaneWitness::assemble(words).lane_values().holds()
}

/// Re-solves `RdWriteValue`, `NextPC` and `Inc` so the three residual words
/// vanish when they can, to make passing cases common.
fn settle(layout: &Layout, row: &BytecodeRow, base: &mut BaseWords, bits: &mut BitsRow) -> Words {
    let mut words = Words::compute(layout, row, base, bits);
    for _ in 0..6 {
        if words.rd_residual | words.next_pc_residual | words.ram_residual == 0 {
            break;
        }
        base.rd_write_value ^= words.rd_residual;
        base.next_pc ^= words.next_pc_residual;
        bits[0] ^= words.ram_residual;
        words = Words::compute(layout, row, base, bits);
    }
    words
}

struct Case {
    row: BytecodeRow,
    base: BaseWords,
    bits: BitsRow,
    pos: u8,
    keys_differ: bool,
}

/// Every configuration variant, every `Pos`, both `KeysDiffer`, both
/// `ShouldBranch` and `JalrLowBit`, and key patterns including equal keys,
/// keys differing only at bit 63, and signed corners.
fn sweep(configuration: Configuration, mut visit: impl FnMut(&Layout, &Case, &Words)) {
    let layout = Layout::new_with_configuration(6, 6, 0x1000, configuration).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(0x6c61_6e65_7377);
    for variant in configuration.variants() {
        for (rs1, rs2) in operand_patterns(&mut rng) {
            let row = BytecodeRow {
                variant: Some(variant),
                pc: 0x40,
                imm: 0,
                fall_through_pc: 0x44,
                pc_plus_imm: 0x80,
                rs1: 1,
                rs2: 2,
                rd: 3,
                ..BytecodeRow::default()
            };
            for pos in 0..64_u8 {
                for flags in 0..8_u8 {
                    let mut bits = [0; 4];
                    bits[0] = rng.next_u64();
                    layout.write_bytecode_index(&mut bits, 0).unwrap();
                    layout.write_pos(&mut bits, pos).unwrap();
                    set_bit(&mut bits, layout.keys_differ(), flags & 1 != 0);
                    set_bit(&mut bits, layout.should_branch(), flags & 2 != 0);
                    set_bit(&mut bits, layout.jalr_low_bit(), flags & 4 != 0);
                    let mut base = BaseWords {
                        rs1_value: rs1,
                        rs2_value: rs2,
                        rd_write_value: 0,
                        rd_pre_value: rng.next_u64(),
                        ram_read_value: rng.next_u64(),
                        next_pc: 0,
                        ..BaseWords::default()
                    };
                    let words = settle(&layout, &row, &mut base, &mut bits);
                    let case = Case {
                        row,
                        base,
                        bits,
                        pos,
                        keys_differ: flags & 1 != 0,
                    };
                    visit(&layout, &case, &words);
                }
            }
        }
    }
}

// keep: (e) lane rejection agrees with word-level constraints across variants
#[test]
fn lane_relation_matches_word_constraints_on_every_variant() {
    for configuration in [Configuration::ALL_ON, Configuration::RV64I] {
        let mut passing = vec![0_usize; 64];
        let mut cases = 0_usize;
        let mut agreements = [0_usize; 2];
        sweep(configuration, |layout, case, words| {
            let variant = case.row.variant.unwrap();
            let lane = LaneWitness::assemble(words);
            assert_eq!(
                LaneWitness::compute(layout, &case.row, &case.base, &case.bits),
                lane
            );
            assert_eq!(lane.lane_source_violations(), 0, "{variant:?}");
            layout.check_one_hot(&case.bits).unwrap();
            let lane_ok = lane.lane_values().holds();
            let rail_ok = if variant.key_kind().is_some() {
                let diff = words.left_key ^ words.right_key;
                case.keys_differ == (diff != 0)
                    && (diff == 0 || diff >> case.pos == 1)
                    && words.less_than == u64::from(words.left_key < words.right_key)
            } else {
                let mut cleared = case.bits;
                set_bit(&mut cleared, layout.keys_differ(), false);
                assert_eq!(
                    LaneWitness::compute(layout, &case.row, &case.base, &cleared),
                    lane
                );
                words.add_left.wrapping_add(words.add_right) == words.add_sum
                    && words.and_left & words.and_right == words.and_out
            };
            let residuals = words.rd_residual
                | words.ram_residual
                | words.next_pc_residual
                | words.control_residual;
            assert_eq!(
                lane_ok,
                rail_ok && residuals == 0,
                "{variant:?} pos={}",
                case.pos
            );
            if lane_ok {
                passing[variant.index()] += 1;
            }
            agreements[usize::from(lane_ok)] += 1;
            cases += 1;
        });
        // The adder sums of `CAPADDR` read `RdWriteValue` through
        // their own sources, which `settle` does not solve; their passing
        // cases are the addon fixtures of `configurations.rs`.
        let missing: Vec<Variant> = configuration
            .variants()
            .filter(|v| passing[v.index()] == 0 && *v != Variant::CAPADDR)
            .collect();
        assert_eq!(
            missing,
            [] as [Variant; 0],
            "{configuration:?} no passing case for {missing:?}"
        );
        assert!(agreements.iter().all(|&n| n > 0), "{agreements:?}");
        assert_eq!(cases, configuration.variants().count() * 10 * 64 * 8);
    }
    assert_eq!(Configuration::ALL_ON.variants().count(), 46);
}

/// Mutations of an honest-looking passing case: every control bit, every
/// residual bit and `LessThan` are rejected by the lane relation; a `LaneB` bit
/// (`KeyDiffBelow + e_Pos` on comparisons) is rejected exactly where `LaneA`
/// is one; `RightKeyBit` exactly when `LaneA[0]` is one.
// keep: (e) lane constraints reject control, residual and comparison mutations
#[test]
fn mutations_are_rejected() {
    let mut mutated = 0_usize;
    sweep(Configuration::ALL_ON, |_, case, words| {
        if !lane_holds(words) || (case.pos % 7 != 0 && case.pos != 63) {
            return;
        }
        let compare = case.row.variant.unwrap().key_kind().is_some();
        let reject = |words: &Words, what: &str| {
            assert!(!lane_holds(words), "lane accepts {what}");
        };
        for bit in 0..11 {
            let mut w = *words;
            w.control_residual ^= 1 << bit;
            reject(&w, &format!("control bit {bit}"));
        }
        for bit in 0..64 {
            for (name, field) in [
                (
                    "rd",
                    (|w: &mut Words| &mut w.rd_residual) as fn(&mut Words) -> &mut u64,
                ),
                ("ram", |w: &mut Words| &mut w.ram_residual),
                ("next_pc", |w: &mut Words| &mut w.next_pc_residual),
            ] {
                let mut w = *words;
                *field(&mut w) ^= 1 << bit;
                reject(&w, &format!("{name} residual bit {bit}"));
            }
            let mut w = *words;
            w.lane_b ^= 1 << bit;
            assert_eq!(
                lane_holds(&w),
                (words.lane_a >> bit) & 1 == 0,
                "LaneB bit {bit}"
            );
            if compare {
                let mut below = *words;
                below.key_diff_below ^= 1 << bit;
                below.lane_b ^= 1 << bit;
                assert_eq!(lane_holds(&below), !case.keys_differ, "KeyDiffBelow {bit}");
            }
        }
        let mut w = *words;
        w.less_than ^= 1;
        reject(&w, "LessThan");
        let mut w = *words;
        w.right_key_bit ^= 1;
        assert_eq!(lane_holds(&w), words.lane_a & 1 == 0, "RightKeyBit");
        mutated += 1;
    });
    assert!(mutated > 1000, "{mutated}");
}

/// The compare gate in a 6-bit model: every key pair, every `Pos < 6`, both
/// `KeysDiffer` and both `LessThan`. The lane rows hold exactly when
/// `KeysDiffer = [ℓ ≠ r]`, `Pos` is the top differing bit and `LessThan = [ℓ < r]`.
// keep: (e) reduced compare gate rejects forged comparison witnesses
#[test]
fn compare_gate_in_a_six_bit_model() {
    let mut accepted = 0;
    for left in 0..64_u64 {
        for right in 0..64_u64 {
            for pos in 0..6 {
                for keys_differ in [false, true] {
                    for less_than in [false, true] {
                        let key_diff = left ^ right;
                        let lane = LaneValues::new(
                            [
                                0_u64.wrapping_sub(keys_differ.into()),
                                (key_diff & ((1 << pos) - 1)) | (1 << pos),
                                key_diff,
                            ],
                            [0; 3],
                            0,
                            (right >> pos) & 1 == 1,
                            less_than,
                        )
                        .holds();
                        let expected = keys_differ == (left != right)
                            && (!keys_differ || pos == key_diff.ilog2())
                            && less_than == (left < right);
                        assert_eq!(
                            lane, expected,
                            "{left} {right} {pos} {keys_differ} {less_than}"
                        );
                        accepted += usize::from(lane);
                    }
                }
            }
        }
    }
    // Equal keys: six positions each; distinct keys: their top differing bit.
    assert_eq!(accepted, 64 * 6 + 64 * 63);
}

/// The comparison result bound by `RdWriteValue[0]` or `ShouldBranch`. Equality
/// branches bind `ShouldBranch` in the control residual, outside the gate.
fn comparison_result(variant: Variant, rs1: u64, rs2: u64) -> Option<bool> {
    let signed = rs1.cast_signed() < rs2.cast_signed();
    match variant {
        Variant::SLT | Variant::BLT => Some(signed),
        Variant::BGE => Some(!signed),
        Variant::SLTU | Variant::BLTU => Some(rs1 < rs2),
        Variant::BGEU => Some(rs1 >= rs2),
        Variant::BEQ | Variant::BNE => None,
        _ => panic!("{variant:?} does not compare"),
    }
}

/// The compare gate on the decode words of every compare variant. For each bit,
/// the operands are equal or have it as their top difference, alone and above
/// random lower differences, in both orders. Over every `Pos`, `KeysDiffer` and
/// result source, the gate accepts exactly the witnesses of the RV64 result.
// keep: (e) full-width compare gates reject forged results and misplaced key differences
#[test]
fn compare_gate_on_every_compare_variant() {
    let layout = Layout::new_with_configuration(6, 6, 0x1000, Configuration::ALL_ON).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(0x00c0_3a4e);
    let variants: Vec<Variant> = Configuration::ALL_ON
        .variants()
        .filter(|v| v.key_kind().is_some())
        .collect();
    assert_eq!(variants.len(), 8, "{variants:?}");
    let mut pairs = Vec::new();
    for top in 0..64 {
        let x = rng.next_u64();
        let single = x ^ (1 << top);
        let mixed = single ^ (rng.next_u64() & ((1 << top) - 1));
        pairs.extend([(x, x), (x, single), (single, x), (x, mixed), (mixed, x)]);
    }
    for variant in variants {
        let row = BytecodeRow {
            variant: Some(variant),
            imm: 0,
            rs1: 1,
            rs2: 2,
            rd: 3,
            ..BytecodeRow::default()
        };
        for &(rs1, rs2) in &pairs {
            let diff = rs1 ^ rs2;
            let expected_result = comparison_result(variant, rs1, rs2);
            let mut accepted = 0;
            for pos in 0..64_u8 {
                for (keys_differ, result) in
                    [(false, false), (false, true), (true, false), (true, true)]
                {
                    let base = BaseWords {
                        rs1_value: rs1,
                        rs2_value: rs2,
                        rd_write_value: result.into(),
                        ..BaseWords::default()
                    };
                    let mut bits = [0; 4];
                    layout.write_pos(&mut bits, pos).unwrap();
                    set_bit(&mut bits, layout.keys_differ(), keys_differ);
                    set_bit(&mut bits, layout.should_branch(), result);
                    let words = Words::compute(&layout, &row, &base, &bits);
                    let case =
                        format_args!("{variant:?} {rs1:#x} {rs2:#x} {pos} {keys_differ} {result}");
                    let below = diff & ((1 << pos) - 1);
                    assert_eq!(
                        words.lane_a,
                        0_u64.wrapping_sub(keys_differ.into()),
                        "{case}"
                    );
                    assert_eq!(words.key_diff_below, below, "{case}");
                    assert_eq!(words.lane_b, below | (1 << pos), "{case}");
                    assert_eq!(words.lane_c, diff, "{case}");
                    let gate = LaneValues::new(
                        [words.lane_a, words.lane_b, words.lane_c],
                        [0; 3],
                        0,
                        words.right_key_bit & 1 == 1,
                        words.less_than & 1 == 1,
                    )
                    .holds();
                    let located =
                        keys_differ == (diff != 0) && (diff == 0 || u32::from(pos) == diff.ilog2());
                    assert_eq!(
                        gate,
                        located && expected_result.is_none_or(|expected| result == expected),
                        "{case}"
                    );
                    accepted += usize::from(gate);
                }
            }
            // Equal keys pass at every `Pos`; a result outside the gate passes with both values.
            let positions = if diff == 0 { 64 } else { 1 };
            let results = if expected_result.is_some() { 1 } else { 2 };
            assert_eq!(
                accepted,
                positions * results,
                "{variant:?} {rs1:#x} {rs2:#x}"
            );
        }
    }
}

/// `LaneWitness` places the rail and residual words in their blocks.
// keep: (d) witness block order and reserved control bits
#[test]
fn lane_witness_blocks_follow_the_words() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0b10_c4e5);
    for _ in 0..1000 {
        let words = Words {
            lane_a: rng.next_u64(),
            lane_b: rng.next_u64(),
            lane_c: rng.next_u64(),
            rd_residual: rng.next_u64(),
            ram_residual: rng.next_u64(),
            next_pc_residual: rng.next_u64(),
            control_residual: rng.next_u64(),
            right_key_bit: rng.next_u64(),
            less_than: rng.next_u64(),
            ..Words::default()
        };
        let z = LaneWitness::assemble(&words);
        assert_eq!(z.block(LaneBlock::LaneA), words.lane_a);
        assert_eq!(z.block(LaneBlock::LaneB), words.lane_b);
        assert_eq!(z.block(LaneBlock::LaneC), words.lane_c);
        assert_eq!(z.block(LaneBlock::RdResidual), words.rd_residual);
        assert_eq!(z.block(LaneBlock::RamResidual), words.ram_residual);
        assert_eq!(z.block(LaneBlock::NextPCResidual), words.next_pc_residual);
        assert_eq!(z.control_residual(), words.control_residual & 0x7ff);
        assert_eq!(z.right_key_bit(), words.right_key_bit & 1 == 1);
        assert_eq!(z.less_than(), words.less_than & 1 == 1);
        assert_eq!(z.block(LaneBlock::Small) & !LaneWitness::SMALL_MASK, 0);
        assert_eq!(z.bit(LaneWitness::COLUMNS), None);
    }
}
