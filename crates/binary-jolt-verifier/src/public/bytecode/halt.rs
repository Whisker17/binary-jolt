//! Canonical halt encodings for terminal bytecode successors.

use binary_jolt_arith::bytecode::variant_code;
use binary_jolt_arith::lanes::LaneLayout;
use binary_jolt_arith::{BitsRow, Bytecode, BytecodeRow, Configuration, Variant};

// The coefficient bits are disjoint so equality to one at a Boolean index
// enforces each part of the predicate without a separate random challenge.
const IMMEDIATE_SHIFT: u32 = 1;
const OPERANDS_SHIFT: u32 = IMMEDIATE_SHIFT + u32::BITS;
pub(crate) const HALT_COEFFICIENT_MAX: u64 = (OPERANDS_SHIFT + 62) as u64;

/// The static lane combination with value one at the halt the public panic bit
/// claims: `SUCCESS` when it is 0 and `EBREAK` when it is 1, with a zero low
/// immediate word and equal source register names. Both halts leave registers
/// and RAM unchanged. Typed lowering gives both zero operands, so the predicate
/// reads no `rd`; every former halt encoding (`jal x0, 0`, the zero-offset
/// branches and `ecall`) falls outside it.
pub struct HaltSuccessor;

impl HaltSuccessor {
    /// The halt variant that `panic` claims.
    pub const fn variant(panic: bool) -> Variant {
        if panic {
            Variant::EBREAK
        } else {
            Variant::SUCCESS
        }
    }

    /// Numerical recipe for a row producer using catalogue variant codes.
    pub const fn recipe(panic: bool) -> [u64; 3] {
        [
            1 << variant_code(Some(Self::variant(panic))),
            IMMEDIATE_SHIFT as u64,
            OPERANDS_SHIFT as u64,
        ]
    }

    /// Polynomial coefficients for the address membership table on this row.
    pub fn row_value(row: &BytecodeRow, panic: bool) -> u64 {
        let [variants, imm_shift, regs_shift] = Self::recipe(panic);
        if row.variant.is_none() {
            return 0;
        }
        ((variants >> variant_code(row.variant)) & 1)
            | (u64::from(row.imm as u32) << imm_shift)
            | (u64::from(row.rs1 ^ row.rs2) << regs_shift)
    }

    /// Whether the valid row at `pc` is the halt that `panic` claims.
    pub fn ends_at(bytecode: &Bytecode, pc: u64, panic: bool) -> bool {
        bytecode
            .index_of_pc(pc)
            .and_then(|index| bytecode.rows().get(index))
            .is_some_and(|row| Self::row_value(row, panic) == 1)
    }

    pub(crate) fn coefficient(code: u8) -> u64 {
        let code = u32::from(code);
        if code < OPERANDS_SHIFT {
            1 << code
        } else {
            u64::from(code - OPERANDS_SHIFT + 1) << OPERANDS_SHIFT
        }
    }

    pub(crate) fn columns(
        configuration: Configuration,
        panic: bool,
    ) -> impl Iterator<Item = (usize, u8)> {
        let layout = LaneLayout::new(configuration);
        let start = layout.variant.start;
        let variant = configuration
            .selector(Self::variant(panic))
            .map(move |offset| (start + offset, 0));
        let immediate = layout.imm_low.zip(1..);
        // Register selectors are one-hot by name, so each name contributes
        // all of its set bits to the XOR of the source register names.
        let register_column = |(lane, name): (usize, u8)| (lane, OPERANDS_SHIFT as u8 + name - 1);
        variant
            .into_iter()
            .chain(immediate)
            .chain(layout.rs1.zip(1..32).map(register_column))
            .chain(
                layout
                    .rs2
                    .zip(configuration.register_names().skip(1))
                    .map(register_column),
            )
    }

    pub(crate) fn matches_encoded(
        configuration: Configuration,
        panic: bool,
        row: &BitsRow,
    ) -> bool {
        let packed =
            Self::columns(configuration, panic).fold(0_u64, |value, (lane, coefficient)| {
                let set = row
                    .get(lane / 64)
                    .is_some_and(|word| word & (1 << (lane % 64)) != 0);
                if set {
                    value ^ Self::coefficient(coefficient)
                } else {
                    value
                }
            });
        packed == 1
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures fail by assertion"
)]
mod tests {
    use super::*;
    use crate::claims::bytecode_read::BytecodeReadAddressSymbolic;
    use binary_jolt_arith::{Codec, Layout, INSTRUCTION_BYTES};
    use binary_jolt_isa::decode_instruction;
    use jolt_field::{CanonicalEncoding, One, Zero, F128};
    use jolt_protocol_traits::expr::SymbolicSumcheck;
    use jolt_riscv::JOLT_SUCCESS_WORD;

    // keep: (e) non-halt instructions and wrong halt kinds fail the predicate
    #[test]
    fn halt_predicate_owners_accept_only_the_claimed_halt() {
        const EBREAK_WORD: u32 = 0x0010_0073;
        let words = [
            JOLT_SUCCESS_WORD,
            EBREAK_WORD,
            0x0000_006f, // jal x0, 0
            0x0010_8063, // beq x1, x1, 0
            0x0010_d063, // bge x1, x1, 0
            0x0000_7063, // bgeu x0, x0, 0
            0x0000_0073, // ecall
            0x0000_0013, // addi x0, x0, 0
        ];
        for configuration in Configuration::ALL {
            let layout = Layout::new_with_configuration(11, 5, 0, configuration).unwrap();
            let source = words
                .iter()
                .enumerate()
                .map(|(index, &word)| {
                    decode_instruction(
                        word,
                        index as u64 * INSTRUCTION_BYTES,
                        false,
                        &configuration.source_profile(),
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            let bytecode = Bytecode::preprocess(&source, &layout).unwrap();
            let codec = Codec::for_configuration(configuration, 0, bytecode.pc_base());
            let encoded = bytecode
                .rows()
                .iter()
                .map(|row| codec.encode(row).unwrap())
                .collect::<Vec<_>>();
            for panic in [false, true] {
                let mut relation =
                    BytecodeReadAddressSymbolic::new((layout.log_K_bytecode(), configuration));
                relation.halt = Some(panic);
                for (index, row) in bytecode.rows().iter().enumerate() {
                    let expected = index == usize::from(panic);
                    let bit = |lane: usize| {
                        if encoded[index][lane / 64] >> (lane % 64) & 1 == 1 {
                            F128::one()
                        } else {
                            F128::zero()
                        }
                    };
                    let committed = relation
                        .output_value(
                            (F128::zero(), F128::one(), F128::one()),
                            F128::zero(),
                            |lane| Ok::<_, ()>(bit(lane)),
                            |code| {
                                F128::from_bytes_le_reduced(
                                    &HaltSuccessor::coefficient(code).to_le_bytes(),
                                )
                            },
                        )
                        .unwrap();
                    assert_eq!(
                        committed == F128::one(),
                        expected,
                        "{configuration} {index}"
                    );
                    assert_eq!(
                        HaltSuccessor::matches_encoded(configuration, panic, &encoded[index]),
                        expected
                    );
                    assert_eq!(HaltSuccessor::row_value(row, panic) == 1, expected);
                    assert_eq!(
                        HaltSuccessor::ends_at(
                            &bytecode,
                            bytecode.grid().text_pc(index as u64).unwrap(),
                            panic
                        ),
                        expected
                    );
                }
            }
        }
    }
}
