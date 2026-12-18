//! Machine-word recipe shared by native evaluation and CUDA source generation.

use std::cell::RefCell;
use std::fmt::{Display, Formatter, Result};

use super::{MOpcode, Record, Shape, Width};

#[derive(Clone, Copy)]
enum Binary {
    Add,
    Sub,
    Mul,
    High(u32),
    Div,
    Rem,
    And,
    Xor,
    Shl,
    Shr,
    Equal,
}

trait Arithmetic {
    type Word: Copy;
    fn constant(&self, value: u64) -> Self::Word;
    fn binary(&self, op: Binary, left: Self::Word, right: Self::Word) -> Self::Word;
    fn bit_width(&self, value: Self::Word) -> Self::Word;
    fn select(&self, condition: Self::Word, yes: Self::Word, no: Self::Word) -> Self::Word;
}

struct Encoded<W> {
    rd: W,
    advice: W,
    position: W,
    zero_divisor: W,
    overflow: W,
    keys_differ: W,
}

struct Recipe<'a, A> {
    arithmetic: &'a A,
    width: Width,
}

impl<A: Arithmetic> Recipe<'_, A> {
    #[inline]
    fn truncate(&self, word: A::Word) -> A::Word {
        self.arithmetic.binary(
            Binary::And,
            word,
            self.arithmetic.constant(self.width.mask()),
        )
    }

    #[inline]
    fn sign(&self, word: A::Word) -> A::Word {
        self.arithmetic.binary(
            Binary::Shr,
            word,
            self.arithmetic.constant(u64::from(self.width.sign_bit())),
        )
    }

    #[inline]
    fn negate(&self, word: A::Word) -> A::Word {
        self.arithmetic
            .binary(Binary::Sub, self.arithmetic.constant(0), word)
    }

    #[inline]
    fn magnitude(&self, word: A::Word, sign: A::Word) -> A::Word {
        self.truncate(self.arithmetic.select(sign, self.negate(word), word))
    }

    #[inline]
    fn certificate(&self, left: A::Word, right: A::Word) -> (A::Word, A::Word) {
        let a = self.arithmetic;
        let zero = a.constant(0);
        let difference = a.binary(Binary::Xor, left, right);
        let equal = a.binary(Binary::Equal, difference, zero);
        let position = a.binary(Binary::Sub, a.bit_width(difference), a.constant(1));
        (
            a.binary(Binary::Xor, equal, a.constant(1)),
            a.select(equal, zero, position),
        )
    }

    #[inline]
    fn encode(&self, shape: Shape, rs1: A::Word, rs2: A::Word) -> Encoded<A::Word> {
        let a = self.arithmetic;
        let zero = a.constant(0);
        let one = a.constant(1);
        let left = self.truncate(rs1);
        let right = self.truncate(rs2);
        let left_sign = self.sign(left);
        let right_sign = self.sign(right);
        let mut record = Encoded {
            rd: zero,
            advice: zero,
            position: zero,
            zero_divisor: zero,
            overflow: zero,
            keys_differ: zero,
        };
        let output = match shape {
            Shape::Mul | Shape::Mulhu | Shape::Mulh | Shape::Mulhsu => {
                let low = self.truncate(a.binary(Binary::Mul, left, right));
                let mut high = a.binary(Binary::High(self.width.bits()), left, right);
                if matches!(shape, Shape::Mulh | Shape::Mulhsu) {
                    high = a.binary(Binary::Sub, high, a.select(left_sign, right, zero));
                }
                if shape == Shape::Mulh {
                    high = a.binary(Binary::Sub, high, a.select(right_sign, left, zero));
                }
                high = self.truncate(high);
                if shape == Shape::Mul {
                    record.advice = high;
                    low
                } else {
                    record.advice = low;
                    high
                }
            }
            Shape::Divu | Shape::Remu => {
                let quotient = self.truncate(a.binary(Binary::Div, left, right));
                let remainder = a.binary(Binary::Rem, left, right);
                record.zero_divisor = a.binary(Binary::Equal, right, zero);
                (record.keys_differ, record.position) = self.certificate(remainder, right);
                if shape == Shape::Divu {
                    record.advice = remainder;
                    quotient
                } else {
                    record.advice = quotient;
                    remainder
                }
            }
            Shape::Div | Shape::Rem => {
                let dividend = self.magnitude(left, left_sign);
                let divisor = self.magnitude(right, right_sign);
                let quotient = a.binary(Binary::Div, dividend, divisor);
                let remainder = a.binary(Binary::Rem, dividend, divisor);
                record.zero_divisor = a.binary(Binary::Equal, right, zero);
                if shape == Shape::Div {
                    let opposite = a.binary(Binary::Xor, left_sign, right_sign);
                    let signed = a.select(opposite, self.negate(quotient), quotient);
                    let minimum = a.binary(
                        Binary::Equal,
                        left,
                        a.constant(1u64 << self.width.sign_bit()),
                    );
                    let minus_one = a.binary(Binary::Equal, right, a.constant(self.width.mask()));
                    record.overflow = a.binary(Binary::And, minimum, minus_one);
                    record.advice = remainder;
                    let key = self.truncate(a.binary(Binary::Xor, right, self.negate(right_sign)));
                    (record.keys_differ, record.position) = self.certificate(remainder, key);
                    self.truncate(a.select(
                        record.zero_divisor,
                        a.constant(self.width.mask()),
                        signed,
                    ))
                } else {
                    let gap = a.binary(Binary::Sub, a.binary(Binary::Sub, divisor, remainder), one);
                    let split = a.bit_width(gap);
                    let packed = a.binary(Binary::Add, gap, a.binary(Binary::Shl, quotient, split));
                    record.advice = a.select(record.zero_divisor, zero, packed);
                    record.position = a.select(record.zero_divisor, zero, split);
                    self.truncate(a.select(left_sign, self.negate(remainder), remainder))
                }
            }
        };
        // Sign extension is an identity at width 64 and applies to every M shape.
        let sign_mask = a.constant(1u64 << self.width.sign_bit());
        record.rd = a.binary(
            Binary::Sub,
            a.binary(Binary::Xor, output, sign_mask),
            sign_mask,
        );
        record
    }
}

struct Native;

impl Arithmetic for Native {
    type Word = u64;

    #[inline]
    fn constant(&self, value: u64) -> u64 {
        value
    }

    #[inline]
    fn binary(&self, op: Binary, left: u64, right: u64) -> u64 {
        match op {
            Binary::Add => left.wrapping_add(right),
            Binary::Sub => left.wrapping_sub(right),
            Binary::Mul => left.wrapping_mul(right),
            Binary::High(width) => ((u128::from(left) * u128::from(right)) >> width) as u64,
            Binary::Div => left.checked_div(right).unwrap_or(u64::MAX),
            Binary::Rem => left.checked_rem(right).unwrap_or(left),
            Binary::And => left & right,
            Binary::Xor => left ^ right,
            Binary::Shl => left.checked_shl(right as u32).unwrap_or(0),
            Binary::Shr => left.checked_shr(right as u32).unwrap_or(0),
            Binary::Equal => u64::from(left == right),
        }
    }

    #[inline]
    fn bit_width(&self, value: u64) -> u64 {
        u64::from(value.bit_width())
    }

    #[inline]
    fn select(&self, condition: u64, yes: u64, no: u64) -> u64 {
        if condition != 0 {
            yes
        } else {
            no
        }
    }
}

#[inline]
pub(super) fn encode(shape: Shape, width: Width, rs1: u64, rs2: u64) -> Record {
    let value = Recipe {
        arithmetic: &Native,
        width,
    }
    .encode(shape, rs1, rs2);
    Record {
        rs1,
        rs2,
        rd: value.rd,
        advice: value.advice,
        position: value.position as u8,
        zero_divisor: value.zero_divisor != 0,
        overflow: value.overflow != 0,
        keys_differ: value.keys_differ != 0,
    }
}

#[derive(Clone, Copy)]
enum Symbol {
    Rs1,
    Rs2,
    Constant(u64),
    Local(usize),
}

impl Display for Symbol {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> Result {
        match self {
            Self::Rs1 => formatter.write_str("rs1"),
            Self::Rs2 => formatter.write_str("rs2"),
            Self::Constant(value) => write!(formatter, "0x{value:x}ull"),
            Self::Local(index) => write!(formatter, "v{index}"),
        }
    }
}

#[derive(Default)]
struct Cuda {
    statements: RefCell<Vec<String>>,
}

impl Cuda {
    fn emit(&self, expression: impl Display) -> Symbol {
        let mut statements = self.statements.borrow_mut();
        let index = statements.len();
        statements.push(format!("  const uint64_t v{index} = {expression};\n"));
        Symbol::Local(index)
    }
}

impl Arithmetic for Cuda {
    type Word = Symbol;

    fn constant(&self, value: u64) -> Symbol {
        Symbol::Constant(value)
    }

    fn binary(&self, op: Binary, left: Symbol, right: Symbol) -> Symbol {
        let expression = match op {
            Binary::Add => format!("{left} + {right}"),
            Binary::Sub => format!("{left} - {right}"),
            Binary::Mul => format!("{left} * {right}"),
            Binary::High(width) => format!("high({left}, {right}, {width})"),
            Binary::Div => format!("({right} == 0 ? UINT64_MAX : {left} / {right})"),
            Binary::Rem => format!("({right} == 0 ? {left} : {left} % {right})"),
            Binary::And => format!("{left} & {right}"),
            Binary::Xor => format!("{left} ^ {right}"),
            Binary::Shl => format!("({right} >= 64 ? 0 : {left} << {right})"),
            Binary::Shr => format!("({right} >= 64 ? 0 : {left} >> {right})"),
            Binary::Equal => format!("{left} == {right}"),
        };
        self.emit(expression)
    }

    fn bit_width(&self, value: Symbol) -> Symbol {
        self.emit(format_args!("bit_width({value})"))
    }

    fn select(&self, condition: Symbol, yes: Symbol, no: Symbol) -> Symbol {
        self.emit(format_args!("({condition} != 0 ? {yes} : {no})"))
    }
}

/// Emits the same M producer used by [`Shape::encode`] for CUDA and portable
/// C++ fixtures. Define `BITZ_M_FN` as the backend's function qualifier before
/// including the result. `encode` takes the ordinal in [`MOpcode::ALL`].
pub fn m_cuda_source() -> String {
    let mut output = vec![String::from(
        r"#pragma once
#include <cstdint>
namespace binary_jolt_m {
struct Record {
  uint64_t rd, advice, position, zero_divisor, overflow, keys_differ;
};
BITZ_M_FN uint64_t high(uint64_t a, uint64_t b, unsigned width) {
#ifdef __CUDA_ARCH__
  uint64_t upper = __umul64hi(a, b);
  return width == 64 ? upper : (upper << (64 - width)) | ((a * b) >> width);
#else
  return uint64_t((static_cast<unsigned __int128>(a) * b) >> width);
#endif
}
BITZ_M_FN uint64_t bit_width(uint64_t value) {
#ifdef __CUDA_ARCH__
  return value == 0 ? 0 : 64 - __clzll(value);
#else
  return value == 0 ? 0 : 64 - __builtin_clzll(value);
#endif
}
BITZ_M_FN Record encode(unsigned opcode, uint64_t rs1, uint64_t rs2) {
  switch (opcode) {
",
    )];
    for opcode in MOpcode::ALL {
        let cuda = Cuda::default();
        let value = Recipe {
            arithmetic: &cuda,
            width: opcode.width(),
        }
        .encode(opcode.shape(), Symbol::Rs1, Symbol::Rs2);
        output.push(format!("  case {}: {{\n", opcode as usize));
        output.extend(cuda.statements.into_inner());
        output.push(format!(
            "  return Record{{{}, {}, {}, {}, {}, {}}};\n  }}\n",
            value.rd,
            value.advice,
            value.position,
            value.zero_divisor,
            value.overflow,
            value.keys_differ
        ));
    }
    output.push("  default: return Record{};\n  }\n}\n}\n".to_owned());
    output.concat()
}
