//! The integer class catalog: the thirteen M opcodes in `MOpcode::ALL` order, then one class
//! per Xbigint flavour in `BigintFlavour::all()` order. A class's discriminant is its dense
//! catalog position, which orders counts, transcript words and every planner tie (P1
//! placement and split masks). The wire ID a count header carries is assigned separately in
//! each family's class table ([`IntegerClass::M_WIRE`], [`IntegerClass::BIGINT_WIRE`]).

use serde::{Deserialize, Serialize};

#[cfg(test)]
use crate::proof::class_header::ClassFamily;
use binary_jolt_arith::integer::bigint::BigintClass;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_isa::BigintFlavour;
use std::sync::OnceLock;

/// One integer class, in catalog order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum IntegerClass {
    Mul,
    Mulh,
    Mulhsu,
    Mulhu,
    Div,
    Divu,
    Rem,
    Remu,
    Mulw,
    Divw,
    Divuw,
    Remw,
    Remuw,
    Secp256k1MulMod,
    Secp256k1InvMod,
    Secp256k1ScalarMulMod,
    Secp256k1ScalarInvMod,
    P256MulMod,
    P256InvMod,
    P256ScalarMulMod,
    P256ScalarInvMod,
    Bn254MulMod,
    Bn254InvMod,
}

/// One Xbigint class per catalogue flavour.
pub const BIGINT_CLASSES: usize = BigintFlavour::COUNT;

// Each discriminant is the class's dense position in `ALL`. `ALL` is the M table then the
// Xbigint table, so this also fixes the M prefix to `MOpcode::ALL` order and the Xbigint
// classes to the positions after it.
const _: () = {
    let mut id = 0;
    let mut rest: &[IntegerClass] = &IntegerClass::ALL;
    while let [class, tail @ ..] = rest {
        assert!(*class as usize == id);
        id += 1;
        rest = tail;
    }
};

/// The public descriptor of a class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassDescriptor {
    /// Word width `w` of the class's equations.
    pub word_bits: u32,
    /// Logical Fq bits b_c of one record.
    pub logical_bits: u32,
    /// Committed advice bits of one record.
    pub advice_bits: u32,
    /// Defect bound D_c (P2).
    pub defect_bits: u32,
    /// The class has sparse comparison checks (P8).
    pub comparison: bool,
    /// The class has packed-REM decoder checks (P8).
    pub decoder: bool,
    /// Fq rows per record.
    pub fq_rows: u32,
}

const fn class(
    word_bits: u32,
    logical_bits: u32,
    advice_bits: u32,
    defect_bits: u32,
    comparison: bool,
    decoder: bool,
    fq_rows: u32,
) -> ClassDescriptor {
    ClassDescriptor {
        word_bits,
        logical_bits,
        advice_bits,
        defect_bits,
        comparison,
        decoder,
        fq_rows,
    }
}

impl IntegerClass {
    pub const COUNT: usize = MOpcode::ALL.len() + BIGINT_CLASSES;

    /// Every class in dense order: the M class table, then the Xbigint class table.
    pub const ALL: [Self; Self::COUNT] = {
        let mut all = [Self::Mul; Self::COUNT];
        let (m, bigint) = all.split_at_mut(MOpcode::ALL.len());
        fill(m, &Self::M_WIRE);
        fill(bigint, &Self::BIGINT_WIRE);
        all
    };

    /// The Xbigint classes, in flavour index order.
    pub(in crate::bitz) const BIGINT: [Self; BIGINT_CLASSES] = classes(&Self::BIGINT_WIRE);

    /// The M classes in dense order, each with its wire ID: its index in `MOpcode::ALL`.
    pub(crate) const M_WIRE: [(Self, u8); MOpcode::ALL.len()] = m_wire();

    /// The Xbigint classes in dense order, each with its assigned wire ID. IDs 10, 11 and
    /// 12 are reserved so a later class can take one without renumbering: it is appended
    /// here with that ID and keeps the next dense position.
    pub(crate) const BIGINT_WIRE: [(Self, u8); BIGINT_CLASSES] = [
        (Self::Secp256k1MulMod, 0),
        (Self::Secp256k1InvMod, 1),
        (Self::Secp256k1ScalarMulMod, 2),
        (Self::Secp256k1ScalarInvMod, 3),
        (Self::P256MulMod, 4),
        (Self::P256InvMod, 5),
        (Self::P256ScalarMulMod, 6),
        (Self::P256ScalarInvMod, 7),
        (Self::Bn254MulMod, 8),
        (Self::Bn254InvMod, 9),
    ];

    /// The wire IDs of a family class table such as [`Self::BIGINT_WIRE`], in dense order.
    /// A table whose IDs do not strictly ascend fails to compile: the codec's membership
    /// check binary-searches them.
    #[cfg(test)]
    pub(crate) const fn wire_ids<C, const N: usize>(table: &[(C, u8); N]) -> [u8; N] {
        let mut ids = [0; N];
        let mut remaining = ids.as_mut_slice();
        let mut rows = table.as_slice();
        let mut previous = None;
        while let ([id, rest @ ..], [(_, wire), tail @ ..]) = (remaining, rows) {
            if let Some(previous) = previous {
                assert!(previous < *wire, "wire IDs must strictly ascend");
            }
            previous = Some(*wire);
            *id = *wire;
            remaining = rest;
            rows = tail;
        }
        ids
    }

    #[cfg(test)]
    pub(crate) fn registered_families() -> [ClassFamily; 2] {
        const M_IDS: [u8; MOpcode::ALL.len()] = IntegerClass::wire_ids(&IntegerClass::M_WIRE);
        const BIGINT_IDS: [u8; BIGINT_CLASSES] = IntegerClass::wire_ids(&IntegerClass::BIGINT_WIRE);
        [
            ClassFamily { wire_ids: &M_IDS },
            ClassFamily {
                wire_ids: &BIGINT_IDS,
            },
        ]
    }

    /// The arithmetic of the bigint class with flavour index `ordinal`.
    pub fn bigint_arithmetic(ordinal: usize) -> Option<&'static BigintClass> {
        static CLASSES: [OnceLock<BigintClass>; BIGINT_CLASSES] =
            [const { OnceLock::new() }; BIGINT_CLASSES];
        let slot = CLASSES.get(ordinal)?;
        let flavour = BigintFlavour::from_index(ordinal as u8)?;
        Some(slot.get_or_init(|| BigintClass::new(flavour)))
    }

    #[expect(clippy::expect_used, reason = "the fixture pins class zero")]
    pub fn secp256k1_mulmod() -> &'static BigintClass {
        Self::bigint_arithmetic(0).expect("assigned bigint class")
    }

    pub(super) fn bigint_descriptor(self) -> Option<ClassDescriptor> {
        Self::BIGINT.contains(&self).then(|| self.descriptor())
    }

    pub(in crate::bitz) fn bigint(self) -> Option<&'static BigintClass> {
        Self::BIGINT
            .iter()
            .position(|&class| class == self)
            .and_then(Self::bigint_arithmetic)
    }

    /// The pinned catalog values.
    pub fn descriptor(self) -> ClassDescriptor {
        match self {
            Self::Mul | Self::Mulh | Self::Mulhsu | Self::Mulhu => {
                class(64, 256, 64, 128, false, false, 1)
            }
            Self::Mulw => class(32, 128, 32, 64, false, false, 1),
            Self::Divu | Self::Remu => class(64, 257, 64, 128, true, false, 2),
            Self::Divuw | Self::Remuw => class(32, 129, 32, 64, true, false, 2),
            Self::Div => class(64, 258, 64, 128, true, false, 4),
            Self::Divw => class(32, 130, 32, 64, true, false, 4),
            Self::Rem => class(64, 320, 64, 128, false, true, 4),
            Self::Remw => class(32, 160, 32, 64, false, true, 4),
            // These widths are derived from the pinned moduli. The planner tests
            // recompute the residual intervals from the arithmetic catalogue.
            Self::Secp256k1MulMod
            | Self::Secp256k1ScalarMulMod
            | Self::P256MulMod
            | Self::P256ScalarMulMod
            | Self::Bn254MulMod => class(256, 3 * 256 + 513, 513, 513, false, false, 2),
            Self::Secp256k1InvMod
            | Self::Secp256k1ScalarInvMod
            | Self::P256InvMod
            | Self::P256ScalarInvMod
            | Self::Bn254InvMod => class(256, 4 * 256, 512, 512, false, false, 2),
        }
    }

    /// Whether the class is an M opcode (its records carry P7 pointers).
    pub const fn is_m(self) -> bool {
        (self as usize) < MOpcode::ALL.len()
    }

    /// The catalog class of an M opcode.
    pub const fn of_opcode(opcode: MOpcode) -> Self {
        match opcode {
            MOpcode::MUL => Self::Mul,
            MOpcode::MULH => Self::Mulh,
            MOpcode::MULHSU => Self::Mulhsu,
            MOpcode::MULHU => Self::Mulhu,
            MOpcode::DIV => Self::Div,
            MOpcode::DIVU => Self::Divu,
            MOpcode::REM => Self::Rem,
            MOpcode::REMU => Self::Remu,
            MOpcode::MULW => Self::Mulw,
            MOpcode::DIVW => Self::Divw,
            MOpcode::DIVUW => Self::Divuw,
            MOpcode::REMW => Self::Remw,
            MOpcode::REMUW => Self::Remuw,
        }
    }

    /// The M opcode of an M class; `None` for a bigint class.
    pub(crate) fn opcode(self) -> Option<MOpcode> {
        MOpcode::ALL.get(self as usize).copied()
    }
}

const fn classes<const N: usize>(table: &[(IntegerClass, u8); N]) -> [IntegerClass; N] {
    let mut classes = [IntegerClass::Mul; N];
    fill(&mut classes, table);
    classes
}

/// Copies the classes of a family class table into `classes`, which has its length.
const fn fill(classes: &mut [IntegerClass], table: &[(IntegerClass, u8)]) {
    assert!(classes.len() == table.len());
    let mut remaining = classes;
    let mut rows = table;
    while let ([class, rest @ ..], [(row, _), tail @ ..]) = (remaining, rows) {
        *class = *row;
        remaining = rest;
        rows = tail;
    }
}

const fn m_wire() -> [(IntegerClass, u8); MOpcode::ALL.len()] {
    let mut table = [(IntegerClass::Mul, 0); MOpcode::ALL.len()];
    let mut remaining = table.as_mut_slice();
    let mut opcodes = MOpcode::ALL.as_slice();
    let mut id = 0;
    while let ([row, rest @ ..], [opcode, tail @ ..]) = (remaining, opcodes) {
        *row = (IntegerClass::of_opcode(*opcode), id);
        id += 1;
        remaining = rest;
        opcodes = tail;
    }
    table
}
