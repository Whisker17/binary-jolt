//! Guest words and record slices for the single-row port ABI.

use crate::{bigint_from_key, BigintFlavour, KeccakCall};
use jolt_riscv::SourceInlineKey;

/// An assigned port instruction with implicit x10, x11 and x12 operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortCall {
    Keccak(KeccakCall),
    Bigint(BigintFlavour),
}

impl PortCall {
    /// Lowered (rs1, rs2, rd), including unused operands.
    pub const ROW_OPERANDS: (u8, u8, u8) = (10, 11, 12);

    pub fn from_key(key: SourceInlineKey) -> Option<Self> {
        KeccakCall::from_key(key)
            .map(Self::Keccak)
            .or_else(|| bigint_from_key(key).map(Self::Bigint))
    }

    const KECCAK_BLOCK: u32 = 2;
    const BIGINT_BLOCK: u32 = 3;

    pub const fn advice_code(self) -> u32 {
        match self {
            Self::Keccak(call) => 256 * Self::KECCAK_BLOCK + call as u32,
            Self::Bigint(call) => 256 * Self::BIGINT_BLOCK + call.index() as u32,
        }
    }

    pub fn from_advice_code(code: u32) -> Option<Self> {
        match code / 256 {
            Self::KECCAK_BLOCK => KeccakCall::from_index((code % 256) as u8).map(Self::Keccak),
            Self::BIGINT_BLOCK => BigintFlavour::from_index((code % 256) as u8).map(Self::Bigint),
            _ => None,
        }
    }

    /// Active ports in rs1, rs2, rd order. Each address is relative to its own base.
    pub fn ports(self) -> impl Iterator<Item = CallPort> {
        let (rs1, rs2, rd) = Self::ROW_OPERANDS;
        (0..3).map_while(move |index| {
            let (base_register, access, record_first_word, words) = match self {
                Self::Keccak(call) => match (call, index) {
                    (KeccakCall::KeccakF | KeccakCall::KeccakFXor, 0) => {
                        let input = if call == KeccakCall::KeccakFXor {
                            RecordWords::StateXorMessage
                        } else {
                            RecordWords::State
                        };
                        (
                            rs1,
                            PortAccess::ReadWrite(input, RecordWords::KeccakOutput),
                            0,
                            25,
                        )
                    }
                    (KeccakCall::KeccakFXor, 1) => {
                        (rs2, PortAccess::Read(RecordWords::Message), 0, 17)
                    }
                    (KeccakCall::Sha3_256_64 | KeccakCall::Keccak256_64, 0) => {
                        (rs1, PortAccess::Read(RecordWords::Message), 0, 4)
                    }
                    (KeccakCall::Sha3_256_64 | KeccakCall::Keccak256_64, 1) => {
                        (rs2, PortAccess::Read(RecordWords::Message), 4, 4)
                    }
                    (KeccakCall::Sha3_256_64 | KeccakCall::Keccak256_64, 2) => {
                        (rd, PortAccess::Write(RecordWords::KeccakOutput), 0, 4)
                    }
                    _ => return None,
                },
                Self::Bigint(call) => {
                    let port = call.ports().get(index)?;
                    let access = if port.output {
                        PortAccess::Write(RecordWords::C)
                    } else if index == 0 && !call.is_inverse() {
                        PortAccess::Read(RecordWords::A)
                    } else {
                        PortAccess::Read(RecordWords::B)
                    };
                    (port.base_register, access, 0, BigintFlavour::WORDS)
                }
            };
            Some(CallPort {
                base_register,
                access,
                ram_first_word: 0,
                record_first_word,
                words,
            })
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallPort {
    pub base_register: u8,
    pub access: PortAccess,
    pub ram_first_word: usize,
    pub record_first_word: usize,
    pub words: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortAccess {
    Read(RecordWords),
    Write(RecordWords),
    /// Old state form followed by the permutation output.
    ReadWrite(RecordWords, RecordWords),
}

impl PortAccess {
    pub const fn writes(self) -> bool {
        matches!(self, Self::Write(_) | Self::ReadWrite(_, _))
    }
}

/// Pre-call words and write deltas in ascending address order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortWords {
    pub first_address: u64,
    pub pre_words: Vec<u64>,
    pub xor_deltas: Option<Vec<u64>>,
}

/// High-half register words at one Xgf128 cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GfPairWords {
    pub cycle: u64,
    pub rs1_hi: u64,
    pub rs2_hi: u64,
    pub rd_hi_pre: u64,
    pub rd_hi_post: u64,
}

impl GfPairWords {
    /// XOR increment at the register with bit zero of the destination address flipped.
    pub const fn high_increment(&self) -> u64 {
        self.rd_hi_pre ^ self.rd_hi_post
    }
}

/// Facts for one scalar source cycle, with ranges in the flavour's port order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortCycle {
    pub cycle: usize,
    pub call: PortCall,
    pub ports: Vec<PortWords>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PortCounts {
    pub rows: usize,
    pub words: usize,
    pub writes: usize,
}

impl PortCounts {
    pub fn checked_extend(self, rows: usize, calls: &[PortCycle]) -> Option<Self> {
        let mut counts = Self {
            rows: self.rows.checked_add(rows)?,
            ..self
        };
        for port in calls.iter().flat_map(|call| &call.ports) {
            counts.words = counts.words.checked_add(port.pre_words.len())?;
            if let Some(deltas) = &port.xor_deltas {
                counts.writes = counts.writes.checked_add(deltas.len())?;
            }
        }
        Some(counts)
    }
}

/// Arithmetic record words used by a port. StateXorMessage masks the message to its 17 words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RecordWords {
    State,
    StateXorMessage,
    KeccakOutput,
    Message,
    A,
    B,
    C,
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "the ABI assigns each literal call word")]
mod tests {
    use super::*;
    use crate::{BinaryJoltExtension, PortFixture, Profile};

    // keep: (d) the port ABI assigns ordered RAM ranges and separate record slices.
    #[test]
    fn call_ports_bind_registers_and_record_slices() {
        let state = PortAccess::ReadWrite(RecordWords::State, RecordWords::KeccakOutput);
        let xor_state =
            PortAccess::ReadWrite(RecordWords::StateXorMessage, RecordWords::KeccakOutput);
        let message = PortAccess::Read(RecordWords::Message);
        let digest = PortAccess::Write(RecordWords::KeccakOutput);
        let short_hash = [(10, message, 0, 4), (11, message, 4, 4), (12, digest, 0, 4)];
        let a = PortAccess::Read(RecordWords::A);
        let b = PortAccess::Read(RecordWords::B);
        let c = PortAccess::Write(RecordWords::C);
        let profile = Profile::RV64I
            .with(BinaryJoltExtension::Xkeccak)
            .with(BinaryJoltExtension::Xbigint);
        let fixture = PortFixture::new(profile).unwrap();
        for (word, expected) in [
            (0xc200_000b, &[(10, state, 0, 25)][..]),
            (0xc200_100b, &[(10, xor_state, 0, 25), (11, message, 0, 17)]),
            (0xc200_200b, short_hash.as_slice()),
            (0xc200_300b, short_hash.as_slice()),
            (0xc400_000b, &[(10, a, 0, 4), (11, b, 0, 4), (12, c, 0, 4)]),
            (0xc400_100b, &[(10, b, 0, 4), (11, c, 0, 4)]),
        ] {
            let source = fixture.decode_instruction(word, 0x100, false).unwrap();
            let call = PortCall::from_key(source.row().inline.unwrap()).unwrap();
            assert!(call.ports().eq(expected.iter().map(
                |&(base_register, access, record_first_word, words)| CallPort {
                    base_register,
                    access,
                    ram_first_word: 0,
                    record_first_word,
                    words,
                }
            )));
        }
    }
}
