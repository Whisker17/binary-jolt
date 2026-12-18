//! Live precompile records before placement in the proof domains.

use binary_jolt_isa::{BigintFlavour, PortAccess, PortCall, PortCycle, PortWords};

use std::convert::Infallible;
use thiserror::Error;

use crate::{
    family::binary::{CarrylessRecord, GfRecord},
    integer::bigint::{BigintInput, BigintOutputs},
    KeccakCall, KeccakCallExt,
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExecutionRecords {
    pub bigint: Vec<BigintCallRecord>,
    pub keccak: Vec<KeccakRecord>,
    pub gf: Vec<GfRecord>,
    pub carryless: Vec<CarrylessRecord>,
}

impl ExecutionRecords {
    pub fn append(&mut self, mut other: Self) {
        self.bigint.append(&mut other.bigint);
        self.keccak.append(&mut other.keccak);
        self.gf.append(&mut other.gf);
        self.carryless.append(&mut other.carryless);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintCallRecord {
    pub flavour: BigintFlavour,
    pub cycle: usize,
    pub outputs: BigintOutputs,
}

impl BigintCallRecord {
    /// Selects the call's fixed-width operands from its read ports.
    pub fn input(
        flavour: BigintFlavour,
        ports: &[PortWords],
    ) -> Option<BigintInput<'_, [u64; BigintFlavour::WORDS]>> {
        let mut reads = PortCall::Bigint(flavour)
            .ports()
            .zip(ports)
            .filter(|(abi, _)| !abi.access.writes())
            .map(|(_, port)| port.pre_words.as_slice().try_into().ok());
        let first = reads.next()??;
        if flavour.is_inverse() {
            Some(BigintInput::InvMod { b: first })
        } else {
            Some(BigintInput::MulMod {
                a: first,
                b: reads.next()??,
            })
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakRecord {
    pub s12: [u64; 32],
    pub flags: [bool; 4],
    pub cycle: usize,
    /// Byte addresses in ABI port order. Unused slots are zero.
    pub first_addresses: [u64; 3],
    /// The written port’s pre-call words XOR its post-call words.
    pub increment: [u64; 25],
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KeccakRecordError {
    #[error("a Keccak record needs a Keccak call")]
    NotKeccak,
    #[error("{actual} port ranges where the flavour has {expected}")]
    PortCount { expected: usize, actual: usize },
    #[error("port {port}'s word count differs from the flavour table")]
    WordCount { port: usize },
    #[error("read port {port} carries write deltas")]
    DeltaOnRead { port: usize },
    #[error("writing port {port} has no write deltas")]
    MissingDelta { port: usize },
    #[error("state word {word}'s delta is not In XOR O")]
    StateDelta { word: usize },
    #[error("digest word {word}'s delta is not pre XOR O")]
    DigestDelta { word: usize },
}

impl KeccakRecord {
    const ZERO_STATES: ([u64; 32], [u64; 32]) = Self::permutation([0; 32]);

    pub const DEAD_OUTPUT: [u64; 32] = Self::ZERO_STATES.1;

    pub const DEAD: Self = Self {
        s12: Self::ZERO_STATES.0,
        flags: [false; 4],
        cycle: 0,
        first_addresses: [0; 3],
        increment: [0; 25],
    };

    pub fn flavour(&self) -> Option<KeccakCall> {
        KeccakCall::ALL
            .into_iter()
            .find(|&call| self.flags == std::array::from_fn(|index| index == call.index()))
    }

    /// Validates supplied port facts and derives the execution record.
    pub fn from_cycle(facts: &PortCycle) -> Result<Self, KeccakRecordError> {
        let PortCall::Keccak(flavour) = facts.call else {
            return Err(KeccakRecordError::NotKeccak);
        };
        let expected = facts.call.ports().count();
        if expected != facts.ports.len() {
            return Err(KeccakRecordError::PortCount {
                expected,
                actual: facts.ports.len(),
            });
        }
        for (port, (abi, words)) in facts.call.ports().zip(&facts.ports).enumerate() {
            let deltas = words.xor_deltas.as_ref();
            if words.pre_words.len() != abi.words
                || deltas.is_some_and(|deltas| deltas.len() != abi.words)
            {
                return Err(KeccakRecordError::WordCount { port });
            }
            match (abi.access.writes(), deltas) {
                (false, Some(_)) => return Err(KeccakRecordError::DeltaOnRead { port }),
                (true, None) => return Err(KeccakRecordError::MissingDelta { port }),
                (false, None) | (true, Some(_)) => {}
            }
        }
        let record = Self::from_ports(flavour, facts.cycle, &facts.ports);
        for (abi, words) in facts.call.ports().zip(&facts.ports) {
            let Some(deltas) = &words.xor_deltas else {
                continue;
            };
            for (word, (&delta, expected)) in deltas.iter().zip(record.increment).enumerate() {
                if delta != expected {
                    return Err(if matches!(abi.access, PortAccess::Write(_)) {
                        KeccakRecordError::DigestDelta { word }
                    } else {
                        KeccakRecordError::StateDelta { word }
                    });
                }
            }
        }
        Ok(record)
    }

    /// Computes the permutation and captures its midpoint from pre-call words.
    /// The caller supplies the port ranges of the flavour's ABI.
    pub fn from_ports(flavour: KeccakCall, cycle: usize, ports: &[PortWords]) -> Self {
        Self::from_ports_with_output(flavour, cycle, ports, None).0
    }

    /// Captures the checkpoint and returns the words that execution writes.
    pub fn from_ports_with_output(
        flavour: KeccakCall,
        cycle: usize,
        ports: &[PortWords],
        post: Option<&[u64; 32]>,
    ) -> (Self, [u64; 32]) {
        let state = Self::input_from_ports(flavour, ports);
        let (first, _) = ROUND_CONSTANTS.split_at(12);
        let s12 = permutation(state, first);
        let output = post.copied().unwrap_or_else(|| Self::complete(s12));
        let mut first_addresses = [0; 3];
        let mut increment = [0; 25];
        for ((address, abi), port) in first_addresses
            .iter_mut()
            .zip(PortCall::Keccak(flavour).ports())
            .zip(ports)
        {
            *address = port.first_address;
            if abi.access.writes() {
                for ((slot, &pre), out) in increment.iter_mut().zip(&port.pre_words).zip(output) {
                    *slot = pre ^ out;
                }
            }
        }
        (
            Self {
                s12,
                flags: std::array::from_fn(|index| index == flavour.index()),
                cycle,
                first_addresses,
                increment,
            },
            output,
        )
    }

    /// The round-12 checkpoint and final state of the 25 active lanes.
    pub const fn permutation(state: [u64; 32]) -> ([u64; 32], [u64; 32]) {
        let (first, _) = ROUND_CONSTANTS.split_at(12);
        let middle = permutation(state, first);
        (middle, Self::complete(middle))
    }

    /// Completes the last twelve rounds from the recorded checkpoint.
    pub const fn complete(checkpoint: [u64; 32]) -> [u64; 32] {
        let (_, last) = ROUND_CONSTANTS.split_at(12);
        permutation(checkpoint, last)
    }

    /// Computes the post-state from the flavour's ABI without capturing round 12.
    pub fn port_output(flavour: KeccakCall, ports: &[PortWords]) -> [u64; 32] {
        permutation(Self::input_from_ports(flavour, ports), &ROUND_CONSTANTS)
    }

    pub fn input_from_ports(flavour: KeccakCall, ports: &[PortWords]) -> [u64; 32] {
        let input = Self::input(flavour, |port, lane| {
            let old = ports.get(port).and_then(|port| port.pre_words.get(lane));
            Ok::<_, Infallible>(old.copied().unwrap_or(0))
        });
        match input {
            Ok(input) => input,
            Err(error) => match error {},
        }
    }

    /// The virtual initial state from the ABI's pre-call words.
    pub fn input<E>(
        flavour: KeccakCall,
        mut read: impl FnMut(usize, usize) -> Result<u64, E>,
    ) -> Result<[u64; 32], E> {
        let mut state = std::array::from_fn(|lane| flavour.initialization_constant(lane));
        for (port, abi) in PortCall::Keccak(flavour).ports().enumerate() {
            if matches!(abi.access, PortAccess::Write(_)) {
                continue;
            }
            for (lane, slot) in state
                .iter_mut()
                .skip(abi.record_first_word)
                .take(abi.words)
                .enumerate()
            {
                *slot ^= read(port, lane)?;
            }
        }
        Ok(state)
    }
}

const ROUND_CONSTANTS: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// The ρ rotation of lane `x + 5y`.
const ROTATIONS: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

/// FIPS 202 Algorithm 7. Only the first 25 lanes participate.
#[expect(
    clippy::indexing_slicing,
    reason = "x, y < 5 and x + 5y < 25 index the fixed 25-lane state"
)]
const fn permutation(mut state: [u64; 32], constants: &[u64]) -> [u64; 32] {
    let mut round = 0;
    while round < constants.len() {
        let mut parity = [0; 5];
        let mut x = 0;
        while x < 5 {
            parity[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
            x += 1;
        }
        let mut rotated = [0; 25];
        x = 0;
        while x < 5 {
            let theta = parity[(x + 4) % 5] ^ parity[(x + 1) % 5].rotate_left(1);
            let mut y = 0;
            while y < 5 {
                let lane = state[x + 5 * y] ^ theta;
                rotated[y + 5 * ((2 * x + 3 * y) % 5)] = lane.rotate_left(ROTATIONS[x + 5 * y]);
                y += 1;
            }
            x += 1;
        }
        let mut y = 0;
        while y < 5 {
            x = 0;
            while x < 5 {
                let row = 5 * y;
                state[x + row] =
                    rotated[x + row] ^ (!rotated[(x + 1) % 5 + row] & rotated[(x + 2) % 5 + row]);
                x += 1;
            }
            y += 1;
        }
        state[0] ^= constants[round];
        round += 1;
    }
    state
}
