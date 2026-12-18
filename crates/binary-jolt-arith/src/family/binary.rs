//! Replay data for binary multiplication instructions.

use super::FamilyError;
use crate::bytecode::Mode;
use binary_jolt_isa::GfPairWords;
use jolt_field::F128;

fn binary_class(mask: u8) -> Option<usize> {
    match mask {
        1 => Some(0),
        2 => Some(1),
        4 => Some(2),
        _ => None,
    }
}

/// Live Zbc metadata. Only the product bits missing from the register write remain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CarrylessRecord {
    pub cycle: u64,
    pub class_mask: u8,
    h: u64,
}

impl CarrylessRecord {
    pub fn new(cycle: u64, flavour: u8, left: u64, right: u64) -> Result<Self, FamilyError> {
        // A 64-by-64 polynomial product has degree at most 126, so field
        // multiplication performs no reduction modulo the degree-128 modulus.
        let product =
            (F128::from_raw(u128::from(left)) * F128::from_raw(u128::from(right))).to_raw();
        Self::from_product(cycle, flavour, product)
    }

    pub fn from_product(cycle: u64, flavour: u8, product: u128) -> Result<Self, FamilyError> {
        let h = match flavour {
            0 => (product >> 64) as u64,
            1 => product as u64,
            2 => product as u64 & (u64::MAX >> 1),
            _ => {
                return Err(FamilyError::Mode {
                    mode: Mode::Cl(flavour),
                })
            }
        };
        Ok(Self {
            cycle,
            class_mask: 1 << flavour,
            h,
        })
    }

    pub fn class(&self) -> Option<usize> {
        binary_class(self.class_mask)
    }

    pub const fn h(&self) -> u64 {
        self.h
    }

    pub fn result_from_product(flavour: u8, product: u128) -> Result<u64, FamilyError> {
        match flavour {
            0 => Ok(product as u64),
            1 => Ok((product >> 64) as u64),
            2 => Ok((product >> 63) as u64),
            _ => Err(FamilyError::Mode {
                mode: Mode::Cl(flavour),
            }),
        }
    }
}

/// Live Xgf128 metadata. Operand words stay in the execution trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GfRecord {
    pub cycle: u64,
    /// One bit for the replayed instruction class, in flavour order.
    pub class_mask: u8,
    high_increment: u64,
}

/// The three replay words that may supply a GF operand.
#[derive(Clone, Copy)]
pub enum GfOperand {
    Rs1,
    Rs2,
    RdPre,
}

impl GfRecord {
    pub const PADDING: Self = Self {
        cycle: 0,
        class_mask: 0,
        high_increment: 0,
    };

    pub fn operands(flavour: u8) -> Result<[GfOperand; 2], FamilyError> {
        match flavour {
            0 | 1 => Ok([GfOperand::Rs1, GfOperand::Rs2]),
            2 => Ok([GfOperand::RdPre, GfOperand::Rs1]),
            _ => Err(FamilyError::Mode {
                mode: Mode::Gf(flavour),
            }),
        }
    }

    /// Takes the low and high words of `rs1`, `rs2` and `rd` in pre-state order.
    pub fn from_registers(
        cycle: u64,
        flavour: u8,
        [rs1, rs2, rd]: [u64; 3],
        [rs1_hi, rs2_hi, rd_hi]: [u64; 3],
    ) -> Result<Self, FamilyError> {
        let join = |low, high| u128::from(low) | (u128::from(high) << 64);
        let pair = |operand| match operand {
            GfOperand::Rs1 => join(rs1, rs1_hi),
            GfOperand::Rs2 => join(rs2, rs2_hi),
            GfOperand::RdPre => join(rd, rd_hi),
        };
        let operands = Self::operands(flavour)?.map(pair);
        let extra = if flavour == 2 { rs2_hi } else { rd_hi };
        Self::new(cycle, flavour, operands, extra)
    }

    /// A replayed call must name exactly one public instruction class.
    pub fn class(&self) -> Option<usize> {
        binary_class(self.class_mask)
    }

    pub const fn high_increment(&self) -> u64 {
        self.high_increment
    }

    /// Reuse the high word written by the tracer or witness replay.
    pub fn from_pair(flavour: u8, pair: &GfPairWords) -> Result<Self, FamilyError> {
        Self::from_increment(pair.cycle, flavour, pair.high_increment())
    }

    fn from_increment(cycle: u64, flavour: u8, high_increment: u64) -> Result<Self, FamilyError> {
        if flavour > 2 {
            return Err(FamilyError::Mode {
                mode: Mode::Gf(flavour),
            });
        }
        Ok(Self {
            cycle,
            class_mask: 1 << flavour,
            high_increment,
        })
    }

    pub fn new(cycle: u64, flavour: u8, [a, b]: [u128; 2], e: u64) -> Result<Self, FamilyError> {
        let product = (F128::from_raw(a) * F128::from_raw(b)).to_raw();
        Self::from_product(cycle, flavour, [a, b], e, product)
    }

    pub fn from_product(
        cycle: u64,
        flavour: u8,
        [a, _]: [u128; 2],
        e: u64,
        product: u128,
    ) -> Result<Self, FamilyError> {
        let high = (product >> 64) as u64;
        let correction = match flavour {
            0 => e,
            2 => e ^ (a >> 64) as u64,
            _ => 0,
        };
        Self::from_increment(cycle, flavour, high ^ correction)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed valid flavours in test vectors")]
mod tests {
    use super::{CarrylessRecord, GfRecord};

    // keep: (d) family polynomials use the specified word order
    #[test]
    fn polynomial_boundary_vectors_have_the_specified_word_order() {
        for (flavour, h, result) in [(0, 1 << 62, 0), (1, 0, 1 << 62), (2, 0, 1 << 63)] {
            let record = CarrylessRecord::new(9, flavour, 1 << 63, 1 << 63).unwrap();
            assert_eq!(record.class(), Some(usize::from(flavour)));
            assert_eq!(record.h(), h);
            assert_eq!(
                CarrylessRecord::result_from_product(flavour, 1 << 126).unwrap(),
                result
            );
        }
        let reflected = CarrylessRecord::new(9, 2, u64::MAX, 1).unwrap();
        assert_eq!(reflected.h(), u64::MAX >> 1);

        // x^128 = x^7 + x^2 + x + 1 in the specified field.
        let pair = GfRecord::new(11, 1, [1 << 127, 2], 43).unwrap();
        assert_eq!(pair.class(), Some(1));
        assert_eq!(pair.high_increment(), 0);
        let shifted = GfRecord::new(11, 1, [1 << 127, 2 << 64], 43).unwrap();
        assert_eq!(shifted.high_increment(), 0x87);
    }
}
