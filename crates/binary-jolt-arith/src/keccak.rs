//! Canonical Keccak memory-family descriptors and lane geometry.

use crate::family::capacity::{RecordEntries, RecordType};
use binary_jolt_isa::{CallPort, KeccakCall, PortCall};
use std::num::NonZeroU32;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum KeccakPartition {
    Short,
    Sponge,
}

impl KeccakPartition {
    pub const ALL: [Self; 2] = [Self::Short, Self::Sponge];

    pub const fn of(call: KeccakCall) -> Self {
        match call {
            KeccakCall::Keccak256_64 | KeccakCall::Sha3_256_64 => Self::Short,
            KeccakCall::KeccakF | KeccakCall::KeccakFXor => Self::Sponge,
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }

    /// Advice flavours in code order within the partition.
    pub const fn flavours(self) -> [KeccakCall; 2] {
        match self {
            Self::Short => [KeccakCall::Sha3_256_64, KeccakCall::Keccak256_64],
            Self::Sponge => [KeccakCall::KeccakF, KeccakCall::KeccakFXor],
        }
    }

    /// The flavour that occupies every port of the partition.
    pub const fn full_flavour(self) -> KeccakCall {
        let [_, full] = self.flavours();
        full
    }

    pub fn ports(self) -> impl Iterator<Item = CallPort> {
        PortCall::Keccak(self.full_flavour()).ports()
    }

    pub fn writer(self) -> Option<(usize, CallPort)> {
        self.ports()
            .enumerate()
            .find(|(_, port)| port.access.writes())
    }
}

/// The optional partition coordinate comes after the low instance coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeccakNative {
    local: [Option<u8>; 2],
    m: u8,
    n: u8,
}

impl KeccakNative {
    pub fn from_entries(entries: &RecordEntries) -> Option<Self> {
        Self::new(
            KeccakPartition::ALL
                .map(|p| NonZeroU32::new(entries.get(RecordType::Keccak(p))?.capacity())),
        )
    }

    /// Short, then sponge. A singleton has a local log of zero.
    pub fn new(capacities: [Option<NonZeroU32>; 2]) -> Option<Self> {
        let local = capacities.map(|b| b.map(|b| (b.get() - 1).bit_width() as u8));
        Self::from_local_logs(local)
    }

    /// Encoded slots store a present local exponent plus one.
    pub fn from_slots(slots: [u8; 2]) -> Option<Self> {
        Self::from_local_logs(slots.map(|slot| slot.checked_sub(1)))
    }

    /// Local record logs in partition order. Only absence omits a coordinate block.
    pub fn from_local_logs(local: [Option<u8>; 2]) -> Option<Self> {
        let largest = local.into_iter().flatten().max()?;
        if largest > u32::BITS as u8 {
            return None;
        }
        let m = u8::from(local.iter().all(Option::is_some));
        let n = 9.max(m + largest);
        Some(Self { local, m, n })
    }

    pub fn m(self) -> u8 {
        self.m
    }
    pub fn n(self) -> u8 {
        self.n
    }
    pub fn low(self) -> u8 {
        self.n - self.m
    }

    pub fn local_log(self, partition: KeccakPartition) -> Option<u8> {
        let [short, sponge] = self.local;
        match partition {
            KeccakPartition::Short => short,
            KeccakPartition::Sponge => sponge,
        }
    }
}

pub trait KeccakCallExt {
    fn call_opcode(self) -> u8;
    fn port(self, port: KeccakPort) -> Option<KeccakPortDescriptor>;
    fn message_slots(self) -> Range<usize>;
    fn initialization_constant(self, slot: usize) -> u64;
}

impl KeccakCallExt for KeccakCall {
    fn call_opcode(self) -> u8 {
        96 + self as u8
    }
    fn port(self, port: KeccakPort) -> Option<KeccakPortDescriptor> {
        let (slots, base_register, direction, input, output) = match (self, port) {
            (Self::KeccakF, KeccakPort::A) => (
                0..25,
                10,
                KeccakDirection::ReadWrite,
                Some(KeccakInputForm::State),
                true,
            ),
            (Self::KeccakFXor, KeccakPort::A) => (
                0..17,
                11,
                KeccakDirection::Read,
                Some(KeccakInputForm::Message),
                false,
            ),
            (Self::KeccakFXor, KeccakPort::B) => (
                0..25,
                10,
                KeccakDirection::ReadWrite,
                Some(KeccakInputForm::StateXorMessage),
                true,
            ),
            (Self::Sha3_256_64 | Self::Keccak256_64, KeccakPort::A) => (
                0..4,
                10,
                KeccakDirection::Read,
                Some(KeccakInputForm::Message),
                false,
            ),
            (Self::Sha3_256_64 | Self::Keccak256_64, KeccakPort::B) => (
                4..8,
                11,
                KeccakDirection::Read,
                Some(KeccakInputForm::Message),
                false,
            ),
            (Self::Sha3_256_64 | Self::Keccak256_64, KeccakPort::C) => {
                (0..4, 12, KeccakDirection::Write, None, true)
            }
            (Self::KeccakF, KeccakPort::B | KeccakPort::C) | (Self::KeccakFXor, KeccakPort::C) => {
                return None
            }
        };
        Some(KeccakPortDescriptor {
            flavour: self,
            port,
            slots,
            base_register,
            direction,
            input,
            output,
        })
    }
    fn message_slots(self) -> Range<usize> {
        match self {
            Self::KeccakF => 0..0,
            Self::KeccakFXor => 0..17,
            Self::Sha3_256_64 | Self::Keccak256_64 => 0..8,
        }
    }
    fn initialization_constant(self, slot: usize) -> u64 {
        match (self, slot) {
            (Self::Sha3_256_64, 8) => 6,
            (Self::Keccak256_64, 8) => 1,
            (Self::Sha3_256_64 | Self::Keccak256_64, 16) => 1 << 63,
            (Self::KeccakF | Self::KeccakFXor | Self::Sha3_256_64 | Self::Keccak256_64, _) => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum KeccakPort {
    A = 0,
    B = 1,
    C = 2,
}
impl KeccakPort {
    pub const ALL: [Self; 3] = [Self::A, Self::B, Self::C];
    pub fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeccakDirection {
    Read,
    Write,
    ReadWrite,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeccakInputForm {
    State,
    Message,
    StateXorMessage,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakPortDescriptor {
    pub flavour: KeccakCall,
    pub port: KeccakPort,
    pub slots: Range<usize>,
    pub base_register: usize,
    pub direction: KeccakDirection,
    pub input: Option<KeccakInputForm>,
    pub output: bool,
}
impl KeccakPortDescriptor {
    pub fn local_word(&self, slot: usize) -> Option<usize> {
        self.slots.contains(&slot).then(|| slot - self.slots.start)
    }
    pub fn tag(&self, slot: usize) -> Option<u16> {
        if !self.slots.contains(&slot) {
            return None;
        }
        let base = 1 + 32 * (self.port.index() + 4 * self.flavour.index() + 16);
        u16::try_from(base.checked_add(slot)?).ok()
    }
    /// At Boolean slots. Non-Boolean reads must extend these masked values,
    /// rather than multiplying independently extended masks and words.
    pub fn input_word(&self, slot: usize, state: u64, message: u64) -> Option<u64> {
        if !self.slots.contains(&slot) {
            return None;
        }
        self.input.map(|form| match form {
            KeccakInputForm::State => state,
            KeccakInputForm::Message => message,
            KeccakInputForm::StateXorMessage => state ^ if slot < 17 { message } else { 0 },
        })
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "fixed specification descriptors must exist"
)]
mod tests {
    use super::*;
    use crate::FamilyKind;

    // keep: (c) the native floor applies once, even with two singleton partitions
    #[test]
    fn native_batch_geometry() {
        assert_eq!(KeccakNative::new([None, None]), None);
        for (sizes, expected) in [
            ([1, 0], (0, 9, 9)),
            ([0, 1], (0, 9, 9)),
            ([1, 1], (1, 9, 8)),
            ([18, 18], (1, 9, 8)),
            ([1, 300], (1, 10, 9)),
            ([256, 256], (1, 9, 8)),
            ([257, 257], (1, 10, 9)),
            ([256, 257], (1, 10, 9)),
        ] {
            let batch = KeccakNative::new(sizes.map(NonZeroU32::new)).unwrap();
            assert_eq!((batch.m(), batch.n(), batch.low()), expected);
            let slots = KeccakPartition::ALL.map(|p| batch.local_log(p).map_or(0, |log| log + 1));
            let records = FamilyKind::Keccak.spec().records;
            assert_eq!(sizes.map(|b| records.size_byte(b as usize)), slots);
            assert_eq!(KeccakNative::from_slots(slots), Some(batch));
            for (p, b) in KeccakPartition::ALL.into_iter().zip(sizes) {
                assert_eq!(
                    batch.local_log(p),
                    (b != 0).then(|| b.next_power_of_two().ilog2() as u8)
                );
            }
        }
    }

    // keep: (d) Keccak descriptor port assignments from the protocol
    #[test]
    fn descriptor_ports_match_specification() {
        let expected = [
            (
                KeccakCall::KeccakF,
                vec![(KeccakPort::A, 0..25, 10, 513, KeccakDirection::ReadWrite)],
            ),
            (
                KeccakCall::KeccakFXor,
                vec![
                    (KeccakPort::A, 0..17, 11, 641, KeccakDirection::Read),
                    (KeccakPort::B, 0..25, 10, 673, KeccakDirection::ReadWrite),
                ],
            ),
            (
                KeccakCall::Sha3_256_64,
                vec![
                    (KeccakPort::A, 0..4, 10, 769, KeccakDirection::Read),
                    (KeccakPort::B, 4..8, 11, 805, KeccakDirection::Read),
                    (KeccakPort::C, 0..4, 12, 833, KeccakDirection::Write),
                ],
            ),
            (
                KeccakCall::Keccak256_64,
                vec![
                    (KeccakPort::A, 0..4, 10, 897, KeccakDirection::Read),
                    (KeccakPort::B, 4..8, 11, 933, KeccakDirection::Read),
                    (KeccakPort::C, 0..4, 12, 961, KeccakDirection::Write),
                ],
            ),
        ];
        for (flavour, ports) in expected {
            assert_eq!(
                KeccakPort::ALL
                    .into_iter()
                    .filter(|&p| flavour.port(p).is_some())
                    .count(),
                ports.len()
            );
            for (port, slots, base, first_tag, direction) in ports {
                let descriptor = flavour.port(port).unwrap();
                assert_eq!(descriptor.slots, slots);
                assert_eq!(descriptor.base_register, base);
                assert_eq!(descriptor.direction, direction);
                for (local, slot) in slots.enumerate() {
                    assert_eq!(descriptor.local_word(slot), Some(local));
                    assert_eq!(descriptor.tag(slot), Some(first_tag + local as u16));
                }
            }
        }
    }
}
