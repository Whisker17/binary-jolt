//! RV64M advice rows checked against the catalog and the tracer.

use super::isa::{execute, instruction_word, operands};
use super::*;
use crate::decode::SourceParts;
use crate::layout::{bit, BitsRow};
use crate::{Addon, BitsBuilder, Bytecode, Configuration, CycleFacts, Layout};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;

const PC: u64 = 0x100;

/// RV64I rows whose `Pos` and flags keep their own roles: `ADD`, `SLTU`,
/// `SRL`, `SLLI`, `BEQ`, `BLT` and `JALR` on `x1`, `x2`.
const NATIVE: [u32; 7] = [
    0x0020_81b3,
    0x0020_b1b3,
    0x0020_d1b3,
    0x0010_9193,
    0x0020_8463,
    0x0020_c463,
    0x0010_8067,
];

/// The native fields of an M record read from a sheet-0 row.
#[derive(Debug, PartialEq, Eq)]
struct Fields {
    pos: u8,
    should_branch: bool,
    jalr_low_bit: bool,
    keys_differ: bool,
}

impl Fields {
    fn of(layout: &Layout, bits: &BitsRow) -> Self {
        Self {
            pos: layout.pos(bits),
            should_branch: bit(bits, layout.should_branch()),
            jalr_low_bit: bit(bits, layout.jalr_low_bit()),
            keys_differ: bit(bits, layout.keys_differ()),
        }
    }

    fn of_parts(parts: &SourceParts) -> Self {
        Self {
            pos: parts.pos,
            should_branch: parts.should_branch,
            jalr_low_bit: parts.jalr_low_bit,
            keys_differ: parts.keys_differ,
        }
    }

    /// The assignment of an M record's `k`, `z`, `o`, `K`.
    fn of_record(record: &Record) -> Self {
        Self {
            pos: record.position,
            should_branch: record.zero_divisor,
            jalr_low_bit: record.overflow,
            keys_differ: record.keys_differ,
        }
    }

    const ZERO: Self = Self {
        pos: 0,
        should_branch: false,
        jalr_low_bit: false,
        keys_differ: false,
    };
}

fn row_advice(
    layout: &Layout,
    builder: &BitsBuilder<'_>,
    facts: &CycleFacts,
) -> (Fields, Option<(MOpcode, u64)>) {
    let produced = builder.bits_row_with_advice(facts, 0).unwrap();
    let fields = Fields::of(layout, &produced.bits);
    assert_eq!(Fields::of_parts(&produced.parts), fields);
    assert_eq!(produced.parts.inc, layout.inc(&produced.bits));
    (fields, produced.integer_advice)
}

// keep: (a) cycle source parts and committed fields agree with each M record
#[test]
fn m_rows_carry_catalog_fields_and_advice() {
    let layout =
        Layout::new_with_configuration(6, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let words: Vec<u32> = MOpcode::ALL
        .iter()
        .flat_map(|&op| [instruction_word(op, 3), instruction_word(op, 0)])
        .chain(NATIVE)
        .collect();
    let sources: Vec<_> = (PC..)
        .step_by(4)
        .zip(&words)
        .map(|(pc, &word)| decode_instruction(word, pc, false, RV64IMAC_JOLT).unwrap())
        .collect();
    let bytecode = Bytecode::preprocess(&sources, &layout).unwrap();
    let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
    let index_of = |slot: usize| bytecode.index_of_pc(PC + 4 * slot as u64).unwrap();
    let facts = |index: usize, rs1: u64, rs2: u64, rd_post_value: u64| {
        let row = &bytecode.rows()[index];
        let register = |r: u8| match r {
            1 => rs1,
            2 => rs2,
            _ => 0,
        };
        CycleFacts {
            bytecode_index: index as u32,
            rs1_value: register(row.rs1),
            rs2_value: register(row.rs2),
            rd_post_value,
            ..CycleFacts::default()
        }
    };

    let mut moved = [false; 4];
    for (slot, &op) in MOpcode::ALL.iter().enumerate() {
        let relation = Relation::<BigInt>::new(op.class());
        let (live, discarded) = (index_of(2 * slot), index_of(2 * slot + 1));
        assert_eq!(
            bytecode.rows()[live].mode.and_then(MOpcode::from_mode),
            Some(op)
        );
        assert_eq!(bytecode.rows()[discarded].mode, None, "{op:?} rd = x0");
        for (rs1, rs2) in operands() {
            let rd = execute(op, 3, rs1, rs2);
            let catalog = op.encode(rs1, rs2);
            let (fields, advice) = row_advice(&layout, &builder, &facts(live, rs1, rs2, rd));
            let case = format!("{op:?} {rs1:#x} {rs2:#x}");
            assert_eq!(fields, Fields::of_record(&catalog), "{case}");
            let (opcode, advice) = advice.unwrap();
            assert_eq!((opcode, advice), (op, catalog.advice), "{case}");
            let from_row = Record {
                rs1,
                rs2,
                rd,
                advice,
                position: fields.pos,
                zero_divisor: fields.should_branch,
                overflow: fields.jalr_low_bit,
                keys_differ: fields.keys_differ,
            };
            assert!(relation.accepts(&from_row), "{case}");
            for (seen, value) in moved.iter_mut().zip([
                fields.pos != 0,
                fields.should_branch,
                fields.jalr_low_bit,
                fields.keys_differ,
            ]) {
                *seen |= value;
            }

            let discarded = row_advice(&layout, &builder, &facts(discarded, rs1, rs2, 0));
            assert_eq!(discarded, (Fields::ZERO, None), "{case} rd = x0");
        }
    }
    assert_eq!(moved, [true; 4], "every M record field is exercised");

    for slot in 2 * MOpcode::ALL.len()..words.len() {
        for (rs1, rs2) in operands() {
            let (_, advice) = row_advice(&layout, &builder, &facts(index_of(slot), rs1, rs2, 0));
            assert_eq!(advice, None, "native row {slot} {rs1:#x} {rs2:#x}");
        }
    }
}
