//! Decode words and RAM addresses against their arithmetic definitions.
#![expect(
    clippy::unwrap_used,
    reason = "invalid fixtures and unexpected lanes fail their enclosing tests"
)]

use binary_jolt_arith::decode::SourceParts;
use binary_jolt_arith::{
    eval, BaseWords, BytecodeRow, Configuration, Layout, Rails, Source, Sources, Words, WORD_BYTES,
};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;

const EDGES: [u64; 6] = [0, u64::MAX, 1, 1 << 63, u64::MAX >> 1, 0x8000_0000];

#[derive(Default)]
struct Expected {
    add: [u64; 3],
    and: [u64; 3],
    keys: [u64; 2],
    less_than: u64,
}

fn expected(rails: Option<&Rails>, src: &Sources) -> Expected {
    let mut out = Expected::default();
    match rails {
        None | Some(Rails::None) => {}
        Some(Rails::Adder { left, right, sum }) => {
            out.add = [eval(left, src), eval(right, src), eval(sum, src)];
        }
        Some(Rails::And {
            left,
            right,
            out: and,
        }) => {
            out.and = [eval(left, src), eval(right, src), eval(and, src)];
        }
        Some(Rails::Compare { keys, less_than }) => {
            let (left, right) = keys.keys();
            out.keys = [eval(left, src), eval(right, src)];
            out.less_than = eval(less_than, src) & 1;
        }
    }
    out
}

// keep: (c) binary witness words against direct arithmetic definitions
#[test]
fn f2_words_follow_their_definitions() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xf2_7ec1);
    for configuration in Configuration::ALL {
        let layout = Layout::new_with_configuration(20, 20, 0, configuration).unwrap();
        for variant in configuration.variants().map(Some).chain([None]) {
            for n in 0..128_u64 {
                let mut value = |slot: u64| {
                    let r = rng.next_u64();
                    if (n + slot).is_multiple_of(3) {
                        EDGES[(r % EDGES.len() as u64) as usize]
                    } else {
                        r
                    }
                };
                let pos = [0, 1, 7, 8, 62, 63][(n % 6) as usize] ^ ((value(0) % 64) as u8 & 0x38);
                let mut left = value(1);
                if n.is_multiple_of(5) {
                    left = value(2);
                }
                let row = BytecodeRow {
                    variant,
                    pc: value(3),
                    imm: if n.is_multiple_of(4) { left } else { value(4) },
                    fall_through_pc: value(5),
                    pc_plus_imm: value(6),
                    rs1: 1,
                    rs2: 2,
                    rd: 3,
                    ..BytecodeRow::default()
                };
                let base = BaseWords {
                    rs1_value: left,
                    rs2_value: if n.is_multiple_of(4) { left } else { value(7) },
                    rd_write_value: value(8),
                    ram_read_value: value(9),
                    next_pc: value(10),
                    ..BaseWords::default()
                };
                let parts = SourceParts {
                    inc: value(11),
                    ram_index: value(12),
                    pos,
                    keys_differ: value(13) & 1 == 1,
                    should_branch: value(14) & 1 == 1,
                    jalr_low_bit: value(15) & 1 == 1,
                };
                let src = Sources::from_parts(&row, &base, parts, 0);
                assert_eq!(
                    u128::from(src.get(Source::RamAddress)),
                    (u128::from(parts.ram_index) * u128::from(WORD_BYTES)
                        + u128::from(pos) % u128::from(WORD_BYTES))
                        % (1 << 64),
                );
                let mut bits = [parts.inc, 0, 0, 0];
                layout
                    .write_ram_index(&mut bits, parts.ram_index & ((1 << 20) - 1))
                    .unwrap();
                layout.write_pos(&mut bits, pos).unwrap();
                for (column, value) in [
                    (layout.keys_differ(), parts.keys_differ),
                    (layout.should_branch(), parts.should_branch),
                    (layout.jalr_low_bit(), parts.jalr_low_bit),
                ] {
                    bits[column / 64] |= u64::from(value) << (column % 64);
                }
                let src = Sources::new(&layout, &row, &base, &bits);
                let words = Words::compute(&layout, &row, &base, &bits);
                let line = variant.map(|v| v.line_for(configuration));
                let want = expected(line.as_ref().map(|line| &line.rails), &src);
                let [add_left, add_right, add_sum] = want.add;
                let [left_key, right_key] = want.keys;
                let carry = add_left ^ add_right ^ add_sum;
                let mut carry_step = 0;
                for bit in 0..63 {
                    carry_step |= (((carry >> bit) ^ (carry >> (bit + 1))) & 1) << bit;
                }
                carry_step |= (carry & 1) << 63;
                let key_diff = left_key ^ right_key;
                let context = format!("{variant:?} case {n} at {pos}");
                assert_eq!(words.carry, carry, "{context}");
                assert_eq!(words.less_than, want.less_than, "{context}");
                assert_eq!(words.key_diff, key_diff, "{context}");
                assert_eq!(words.right_key_bit, (right_key >> pos) & 1, "{context}");
                let below = key_diff & ((1 << pos) - 1);
                let lanes = match line.as_ref().map(|line| &line.rails) {
                    Some(Rails::Adder { .. }) => [
                        (add_right ^ add_sum) & (u64::MAX >> 1),
                        add_left ^ add_sum,
                        carry_step,
                    ],
                    Some(Rails::And { .. }) => want.and,
                    Some(Rails::Compare { .. }) => [
                        if parts.keys_differ { u64::MAX } else { 0 },
                        below | (1 << pos),
                        key_diff,
                    ],
                    None | Some(Rails::None) => [0; 3],
                };
                assert_eq!(words.key_diff_below, below, "{context}");
                assert_eq!(
                    [words.lane_a, words.lane_b, words.lane_c],
                    lanes,
                    "{context}"
                );
            }
        }
    }
}
