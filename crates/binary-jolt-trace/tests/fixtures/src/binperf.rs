#[cfg(target_arch = "riscv64")]
use core::arch::asm;

pub const CARRYLESS: u8 = 0;
pub const HORNER: u8 = 1;
pub const INNER: u8 = 2;
pub const MIXED: u8 = 3;
pub const PRECOMPILE: u8 = 0;
pub const SOFTWARE: u8 = 1;
pub const CONTROL: u8 = 2;

const H: u128 = 0x66e9_4bd4_ef8a_2c3b_884c_fa59_ca34_2b2e;

#[inline(never)]
fn software_multiply(mut left: u128, mut right: u128) -> u128 {
    let mut product = 0;
    for _ in 0..128 {
        product ^= left & 0_u128.wrapping_sub(right & 1);
        left = (left << 1) ^ (0x87 & 0_u128.wrapping_sub(left >> 127));
        right >>= 1;
    }
    product
}

#[cfg(target_arch = "riscv64")]
#[inline]
fn carryless_word<const REVERSE: bool>(left: u64, right: u64) -> u128 {
    let low: u64;
    let high: u64;
    // SAFETY: Zbc instructions operate on registers and have no memory effects.
    unsafe {
        if REVERSE {
            asm!(
                ".insn r 0x33, 1, 5, {low}, {left}, {right}",
                ".insn r 0x33, 2, 5, {high}, {left}, {right}",
                left = in(reg) left, right = in(reg) right,
                low = out(reg) low, high = out(reg) high,
                options(nomem, nostack),
            );
        } else {
            asm!(
                ".insn r 0x33, 1, 5, {low}, {left}, {right}",
                ".insn r 0x33, 3, 5, {high}, {left}, {right}",
                left = in(reg) left, right = in(reg) right,
                low = out(reg) low, high = out(reg) high,
                options(nomem, nostack),
            );
        }
    }
    u128::from(low) | (u128::from(if REVERSE { high >> 1 } else { high }) << 64)
}

#[cfg(target_arch = "riscv64")]
#[inline]
fn carryless_multiply(left: u128, right: u128) -> u128 {
    let low = carryless_word::<false>(left as u64, right as u64);
    let high = carryless_word::<false>((left >> 64) as u64, (right >> 64) as u64);
    let cross = carryless_word::<true>(
        left as u64 ^ (left >> 64) as u64,
        right as u64 ^ (right >> 64) as u64,
    ) ^ low
        ^ high;
    let bottom = low ^ (cross << 64);
    let top = high ^ (cross >> 64);
    let overflow = (top >> 127) ^ (top >> 126) ^ (top >> 121);
    bottom
        ^ top
        ^ (top << 1)
        ^ (top << 2)
        ^ (top << 7)
        ^ overflow
        ^ (overflow << 1)
        ^ (overflow << 2)
        ^ (overflow << 7)
}

#[inline]
fn multiply<const MODE: u8>(left: u128, right: u128) -> u128 {
    #[cfg(target_arch = "riscv64")]
    if MODE == PRECOMPILE {
        return carryless_multiply(left, right);
    }
    software_multiply(left, right)
}

#[inline]
fn pair<const HORNER_OP: bool, const MODE: u8>(accumulator: u128, left: u128, right: u128) -> u128 {
    #[cfg(target_arch = "riscv64")]
    if MODE == PRECOMPILE {
        let mut low = accumulator as u64;
        let mut high = (accumulator >> 64) as u64;
        // SAFETY: every custom instruction operand names a nonzero even register pair.
        unsafe {
            if HORNER_OP {
                asm!(
                    ".insn r 0x0b, 2, 0x60, a0, a2, a4",
                    inlateout("a0") low, inlateout("a1") high,
                    in("a2") left as u64, in("a3") (left >> 64) as u64,
                    in("a4") right as u64, in("a5") (right >> 64) as u64,
                    options(nomem, nostack),
                );
            } else {
                asm!(
                    ".insn r 0x0b, 1, 0x60, a0, a2, a4",
                    inlateout("a0") low, inlateout("a1") high,
                    in("a2") left as u64, in("a3") (left >> 64) as u64,
                    in("a4") right as u64, in("a5") (right >> 64) as u64,
                    options(nomem, nostack),
                );
            }
        }
        return u128::from(low) | (u128::from(high) << 64);
    }
    if HORNER_OP {
        software_multiply(accumulator, left) ^ right
    } else {
        accumulator ^ software_multiply(left, right)
    }
}

#[inline(never)]
fn software_integer_multiply(mut left: u64, mut right: u64) -> u64 {
    let mut product = 0_u64;
    for _ in 0..64 {
        product = product.wrapping_add(left & 0_u64.wrapping_sub(right & 1));
        left <<= 1;
        right >>= 1;
    }
    product
}

#[inline(never)]
fn software_integer_divide(dividend: u64, divisor: u64) -> u64 {
    let mut remainder = 0_u128;
    let mut quotient = 0_u64;
    for bit in (0..64).rev() {
        remainder = (remainder << 1) | u128::from((dividend >> bit) & 1);
        if remainder >= u128::from(divisor) {
            remainder -= u128::from(divisor);
            quotient |= 1_u64 << bit;
        }
    }
    quotient
}

#[inline]
fn integer_mix<const MODE: u8>(left: u64, right: u64) -> u64 {
    let divisor = (right >> 1) | 1;
    #[cfg(target_arch = "riscv64")]
    if MODE != SOFTWARE {
        let product: u64;
        let quotient: u64;
        // SAFETY: MUL and DIVU operate only on registers; divisor is nonzero.
        unsafe {
            asm!(
                ".insn r 0x33, 0, 1, {product}, {left}, {right}",
                ".insn r 0x33, 5, 1, {quotient}, {left}, {divisor}",
                left = in(reg) left, right = in(reg) right, divisor = in(reg) divisor,
                product = out(reg) product, quotient = out(reg) quotient,
                options(nomem, nostack),
            );
        }
        return product ^ quotient;
    }
    software_integer_multiply(left, right) ^ software_integer_divide(left, divisor)
}

#[inline]
pub fn run<const WORKLOAD: u8, const MODE: u8>(input: u64) -> u64 {
    let count = input & !(1_u64 << 63);
    let integer_rounds = if input >> 63 == 0 { 1 } else { 32 };
    let mut low = 0x243f_6a88_85a3_08d3_u64;
    let mut high = 0x1319_8a2e_0370_7344_u64;
    let mut checksum = 0_u64;
    let mut accumulator = 0_u128;
    for _ in 0..count {
        for _ in 0..integer_rounds {
            low ^= low << 13;
            low ^= low >> 7;
            low ^= low << 17;
            high = high.wrapping_add(low).rotate_left(23) ^ 0xa409_3822_299f_31d0;
        }
        checksum = checksum.rotate_left(9) ^ low ^ high;
        let message = u128::from(low) | (u128::from(high) << 64);
        let coefficient =
            u128::from(high.rotate_left(19)) | (u128::from(low.rotate_right(11)) << 64);
        if WORKLOAD == MIXED {
            checksum ^= integer_mix::<MODE>(low, high);
        }
        if MODE != CONTROL {
            if WORKLOAD == CARRYLESS {
                accumulator = multiply::<MODE>(accumulator ^ message, H);
            } else if WORKLOAD == HORNER {
                accumulator = pair::<true, MODE>(accumulator, H, message);
            } else if WORKLOAD == INNER {
                accumulator = pair::<false, MODE>(accumulator, message, coefficient);
            } else {
                accumulator = multiply::<MODE>(accumulator ^ message, H);
                accumulator = pair::<false, MODE>(accumulator, message, coefficient);
                accumulator = pair::<true, MODE>(accumulator, H, coefficient);
            }
        }
    }
    accumulator as u64 ^ (accumulator >> 64) as u64 ^ checksum
}

#[cfg(test)]
mod tests {
    use super::{run, CARRYLESS, CONTROL, HORNER, INNER, MIXED, SOFTWARE};

    #[test]
    fn software_guests_match_polynomial_long_division_vectors() {
        // Frozen vectors use unreduced polynomial convolution followed by long
        // division by x^128+x^7+x^2+x+1, independently of the shift/reduce loop.
        for (input, expected, expected_control) in [
            (
                7,
                [
                    0x9120_91b5_fb4b_0d2c,
                    0xd4cc_157a_c4c6_d281,
                    0x92e0_b922_139a_a129,
                    0xeecc_f3da_70d0_8dff,
                ],
                [0x9471_2742_ea7d_cbb6, 0x8710_e39d_80bf_9fff],
            ),
            (
                (1 << 63) | 7,
                [
                    0xd295_af0d_9ca9_99b6,
                    0x1996_abb9_7a31_f577,
                    0x7966_ecd1_3851_6ee3,
                    0xf8f8_73c8_ef25_7d4c,
                ],
                [0x8022_4282_c291_0573, 0x741e_5108_f235_81a2],
            ),
        ] {
            assert_eq!(
                [
                    run::<CARRYLESS, SOFTWARE>(input),
                    run::<HORNER, SOFTWARE>(input),
                    run::<INNER, SOFTWARE>(input),
                    run::<MIXED, SOFTWARE>(input),
                ],
                expected
            );
            assert_eq!(run::<CARRYLESS, CONTROL>(input), expected_control[0]);
            assert_eq!(run::<HORNER, CONTROL>(input), expected_control[0]);
            assert_eq!(run::<INNER, CONTROL>(input), expected_control[0]);
            assert_eq!(run::<MIXED, CONTROL>(input), expected_control[1]);
        }
    }
}
