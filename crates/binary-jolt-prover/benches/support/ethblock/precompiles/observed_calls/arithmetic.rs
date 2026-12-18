use serde::{Deserialize, Serialize};

use super::CallerError;

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Arithmetic {
    Mul,
    Square,
    SumOfProducts,
    Inverse,
    Scalar,
    GroupScalar,
    Validation,
    Hash,
    OtherField,
    ModexpMultiply,
    ModexpExponentiation,
    ModexpReduction,
}

impl Arithmetic {
    pub fn field(name: &str) -> Self {
        match name {
            "bls12_381.base.mul" => Self::Mul,
            "bls12_381.base.square" => Self::Square,
            "bls12_381.base.inverse" => Self::Inverse,
            name if name.contains(".scalar.") => Self::Scalar,
            _ => Self::OtherField,
        }
    }
}

#[derive(Default, Serialize)]
pub(super) struct FieldOps {
    mul: u64,
    square: u64,
    sum_of_products: u64,
    inverse: u64,
    scalar: u64,
    validation: u64,
    hash: u64,
}

impl FieldOps {
    pub fn enter(&mut self, arithmetic: Arithmetic) {
        let count = match arithmetic {
            Arithmetic::Mul => &mut self.mul,
            Arithmetic::Square => &mut self.square,
            Arithmetic::SumOfProducts => &mut self.sum_of_products,
            Arithmetic::Inverse => &mut self.inverse,
            Arithmetic::Scalar | Arithmetic::GroupScalar => &mut self.scalar,
            Arithmetic::Validation => &mut self.validation,
            Arithmetic::Hash => &mut self.hash,
            Arithmetic::OtherField
            | Arithmetic::ModexpMultiply
            | Arithmetic::ModexpExponentiation
            | Arithmetic::ModexpReduction => return,
        };
        *count += 1;
    }
}

#[derive(Default, Serialize)]
pub(super) struct Modexp {
    base_len: u64,
    exp_len: u64,
    mod_len: u64,
    significant_base_len: u64,
    significant_exp_len: u64,
    significant_mod_len: u64,
    modulus_odd: bool,
    modulus_zero_or_one: bool,
    exp_bits: u64,
    exp_popcount: u64,
    eligible_cycles: u64,
    wide_cycles: u64,
    reduction_cycles: u64,
}

impl Modexp {
    pub fn from_input(input: &[u8]) -> Result<Self, CallerError> {
        let base_len = length(input, 0)?;
        let exp_len = length(input, 32)?;
        let mod_len = length(input, 64)?;
        let base = operand(input, 96, base_len)?;
        let exp_start = 96u64.checked_add(base_len).ok_or(CallerError::Modexp)?;
        let exp = operand(input, exp_start, exp_len)?;
        let modulus = operand(
            input,
            exp_start.checked_add(exp_len).ok_or(CallerError::Modexp)?,
            mod_len,
        )?;
        let modulus_last = modulus.last.filter(|_| modulus.significant_len != 0);
        let exp_bits = exp
            .significant_len
            .checked_mul(8)
            .and_then(|bits| {
                bits.checked_sub(exp.first.map_or(0, |x| u64::from(x.leading_zeros())))
            })
            .ok_or(CallerError::Modexp)?;
        Ok(Self {
            base_len,
            exp_len,
            mod_len,
            significant_base_len: base.significant_len,
            significant_exp_len: exp.significant_len,
            significant_mod_len: modulus.significant_len,
            modulus_odd: modulus_last.is_some_and(|last| last & 1 == 1),
            modulus_zero_or_one: modulus.significant_len == 0
                || (modulus.significant_len == 1 && modulus_last == Some(1)),
            exp_bits,
            exp_popcount: exp.popcount,
            ..Self::default()
        })
    }

    pub fn observe(&mut self, arithmetic: Arithmetic) {
        let wide = self.significant_base_len > 32 || self.significant_mod_len > 32;
        let eligible = self.modulus_odd
            && self.significant_base_len <= 32
            && (9..=32).contains(&self.significant_mod_len);
        match arithmetic {
            Arithmetic::ModexpReduction => self.reduction_cycles += 1,
            Arithmetic::ModexpExponentiation | Arithmetic::ModexpMultiply if eligible => {
                self.eligible_cycles += 1;
            }
            Arithmetic::ModexpExponentiation | Arithmetic::ModexpMultiply if wide => {
                self.wide_cycles += 1;
            }
            _ => {}
        }
    }
}

fn length(input: &[u8], offset: usize) -> Result<u64, CallerError> {
    let mut word = [0u8; 32];
    if let Some(bytes) = input.get(offset..offset.saturating_add(32).min(input.len())) {
        for (output, byte) in word.iter_mut().zip(bytes) {
            *output = *byte;
        }
    }
    let (high, low) = word.split_at(24);
    if high.iter().any(|&byte| byte != 0) {
        return Err(CallerError::Modexp);
    }
    Ok(u64::from_be_bytes(
        low.try_into().map_err(|_| CallerError::Modexp)?,
    ))
}

struct Operand {
    significant_len: u64,
    first: Option<u8>,
    last: Option<u8>,
    popcount: u64,
}

fn operand(input: &[u8], start: u64, length: u64) -> Result<Operand, CallerError> {
    let end = start.checked_add(length).ok_or(CallerError::Modexp)?;
    let input_len = input.len() as u64;
    let bytes = input
        .get(start.min(input_len) as usize..end.min(input_len) as usize)
        .ok_or(CallerError::Modexp)?;
    let first = bytes.iter().position(|&byte| byte != 0);
    Ok(Operand {
        significant_len: first.map_or(0, |offset| length - offset as u64),
        first: first.and_then(|index| bytes.get(index).copied()),
        last: (end <= input_len).then(|| bytes.last().copied()).flatten(),
        popcount: bytes.iter().map(|byte| u64::from(byte.count_ones())).sum(),
    })
}
