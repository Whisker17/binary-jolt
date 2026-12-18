use binary_jolt_arith::integer::{BitRead, MOpcode, RecordFlag, RecordWord, SourceBit};

use super::PieceClass;
use crate::bitz::bridge::claims::SourceId;
use crate::bitz::bridge::weights::TableBits;

/// The catalogue record source behind an original leaf piece. The compiler and prover
/// use the same correspondence to native source identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafSource {
    Word(RecordWord),
    Flag(RecordFlag),
    Quotient,
    Gap,
}

macro_rules! source_correspondence {
    (words { $($word:ident => $word_id:ident),* $(,)? }
     flags { $($flag:ident => $flag_id:ident),* $(,)? }) => {
        /// The independently closed piece for this source and opcode.
        pub fn class(self, opcode: MOpcode) -> PieceClass {
            match self {
                $(Self::Word(RecordWord::$word) => PieceClass::Native {
                    opcode, source: SourceId::$word_id,
                },)*
                Self::Word(RecordWord::Advice) => PieceClass::Advice(opcode),
                $(Self::Flag(RecordFlag::$flag) => PieceClass::Native {
                    opcode, source: SourceId::$flag_id,
                },)*
                Self::Quotient => PieceClass::Quotient(opcode),
                Self::Gap => PieceClass::Gap(opcode),
            }
        }

        fn native(source: SourceId) -> Option<Self> {
            match source {
                $(SourceId::$word_id => Some(Self::Word(RecordWord::$word)),)*
                $(SourceId::$flag_id => Some(Self::Flag(RecordFlag::$flag)),)*
                SourceId::RdPreValue
                | SourceId::Rs1Hi
                | SourceId::Rs2Hi
                | SourceId::RdPreHi
                | SourceId::Branch
                | SourceId::Position(_)
                | SourceId::Advice
                | SourceId::Imm
                | SourceId::PositionOneHot(_)
                | SourceId::RamPre
                | SourceId::RamPost
                | SourceId::GlobalTag
                | SourceId::BigintLane => None,
            }
        }
    };
}

impl LeafSource {
    pub(super) const COUNT: usize = 9;

    pub(super) fn slot(self) -> usize {
        match self {
            Self::Word(RecordWord::Rs1) => 0,
            Self::Word(RecordWord::Rs2) => 1,
            Self::Word(RecordWord::Rd) => 2,
            Self::Word(RecordWord::Advice) => 3,
            Self::Flag(RecordFlag::ZeroDivisor) => 4,
            Self::Flag(RecordFlag::Overflow) => 5,
            Self::Flag(RecordFlag::KeysDiffer) => 6,
            Self::Quotient => 7,
            Self::Gap => 8,
        }
    }

    source_correspondence! {
        words { Rs1 => Rs1Value, Rs2 => Rs2Value, Rd => RdOut }
        flags { ZeroDivisor => ShouldBranch, Overflow => JalrLowBit, KeysDiffer => KeysDiffer }
    }

    /// Auxiliary pieces and native identities outside the record catalogue have no record source.
    pub fn of_class(class: PieceClass) -> Option<(MOpcode, Self)> {
        match class {
            PieceClass::Native { opcode, source } => {
                Self::native(source).map(|source| (opcode, source))
            }
            PieceClass::Advice(opcode) => Some((opcode, Self::Word(RecordWord::Advice))),
            PieceClass::Quotient(opcode) => Some((opcode, Self::Quotient)),
            PieceClass::Gap(opcode) => Some((opcode, Self::Gap)),
            PieceClass::Auxiliary(_)
            | PieceClass::BigintAdvice { .. }
            | PieceClass::BigintNative { .. } => None,
        }
    }

    pub fn bits(self) -> TableBits {
        match self {
            Self::Flag(_) => TableBits::Scalar,
            Self::Word(_) | Self::Quotient | Self::Gap => TableBits::Word,
        }
    }

    fn primitive(bit: SourceBit) -> (Self, usize) {
        match bit {
            SourceBit::Word { word, bit } => (Self::Word(word), bit as usize),
            SourceBit::Flag(flag) => (Self::Flag(flag), 0),
        }
    }

    pub fn reads(read: BitRead) -> impl Iterator<Item = (Self, usize)> {
        let (first, second) = match read {
            BitRead::Source(bit) => (Self::primitive(bit), None),
            BitRead::Sum(a, b) => (Self::primitive(a), Some(Self::primitive(b))),
            BitRead::Quotient { bit } => ((Self::Quotient, bit as usize), None),
            BitRead::Gap { bit } => ((Self::Gap, bit as usize), None),
        };
        std::iter::once(first).chain(second)
    }
}
