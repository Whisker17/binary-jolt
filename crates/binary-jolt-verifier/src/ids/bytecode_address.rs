use crate::public::bytecode::HALT_COEFFICIENT_MAX;
use serde::{Deserialize, Serialize};

/// Public terms in the bytecode address relation.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BytecodeAddressDerived {
    EntryPc,
    FinalPc,
    EqFinal,
    HaltCoefficient(u8),
    StraddleFold,
}

impl BytecodeAddressDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::EntryPc => (0, 0),
            Self::FinalPc => (1, 0),
            Self::EqFinal => (2, 0),
            Self::HaltCoefficient(coefficient) => (3, coefficient as u64),
            Self::StraddleFold => (4, 0),
        }
    }

    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::EntryPc),
            (1, 0) => Some(Self::FinalPc),
            (2, 0) => Some(Self::EqFinal),
            (3, 1..=HALT_COEFFICIENT_MAX) => Some(Self::HaltCoefficient(payload as u8)),
            (4, 0) => Some(Self::StraddleFold),
            _ => None,
        }
    }
}
