use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::records::KeccakRecord;
use binary_jolt_arith::{Addon, Configuration, KeccakCall, KeccakCallExt, Variant};
use binary_jolt_isa::PortAccess;
use binary_jolt_verifier::program::ProgramMode;
use sha3::{Digest, Keccak256, Sha3_256};

use super::fixture;
use super::fixture::Prepared;

const GUEST: &[u8] = include_bytes!("../../../../binary-jolt-trace/tests/fixtures/keccak-hash.elf");

#[derive(Clone, Copy, Debug)]
pub enum Input {
    Node,
    Leaf,
    Bytes(usize),
}

#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub selector: u64,
    pub legacy: bool,
    pub input: Input,
}

pub const CASES: [Case; 12] = [
    Case {
        selector: 0,
        legacy: false,
        input: Input::Node,
    },
    Case {
        selector: 1,
        legacy: true,
        input: Input::Node,
    },
    Case {
        selector: 2,
        legacy: false,
        input: Input::Leaf,
    },
    Case {
        selector: 3,
        legacy: true,
        input: Input::Leaf,
    },
    Case {
        selector: 4,
        legacy: false,
        input: Input::Bytes(135),
    },
    Case {
        selector: 5,
        legacy: false,
        input: Input::Bytes(136),
    },
    Case {
        selector: 6,
        legacy: false,
        input: Input::Bytes(137),
    },
    Case {
        selector: 7,
        legacy: false,
        input: Input::Bytes(0),
    },
    Case {
        selector: 8,
        legacy: false,
        input: Input::Bytes(272),
    },
    Case {
        selector: 9,
        legacy: true,
        input: Input::Bytes(135),
    },
    Case {
        selector: 10,
        legacy: true,
        input: Input::Bytes(136),
    },
    Case {
        selector: 11,
        legacy: true,
        input: Input::Bytes(137),
    },
];

impl Case {
    pub fn prepare(self, mode: ProgramMode) -> Prepared {
        fixture::prepare(
            GUEST,
            Configuration::RV64I.with(Addon::Xkeccak),
            mode,
            &self.selector.to_le_bytes(),
            None,
        )
    }

    fn source(self) -> Vec<u8> {
        let words = match self.input {
            Input::Node => 8,
            Input::Leaf => 64,
            Input::Bytes(_) => 35,
        };
        let source = (0..words)
            .flat_map(|index| {
                ((index as u64).rotate_left(17) ^ 0xa5a5_5a5a_1234_5678).to_le_bytes()
            })
            .collect::<Vec<_>>();
        match self.input {
            Input::Node | Input::Leaf => source,
            Input::Bytes(len) => source[3..3 + len].to_vec(),
        }
    }

    fn digest(self) -> [u64; 4] {
        let bytes: [u8; 32] = if self.legacy {
            Keccak256::digest(self.source()).into()
        } else {
            Sha3_256::digest(self.source()).into()
        };
        std::array::from_fn(|lane| {
            u64::from_le_bytes(bytes[8 * lane..8 * (lane + 1)].try_into().unwrap())
        })
    }

    fn flavour(self) -> KeccakCall {
        match (self.input, self.legacy) {
            (Input::Node, false) => KeccakCall::Sha3_256_64,
            (Input::Node, true) => KeccakCall::Keccak256_64,
            (Input::Leaf | Input::Bytes(_), _) => KeccakCall::KeccakFXor,
        }
    }

    /// Inspect actual adapter records, atomic port ranges and guest output.
    pub fn assert_execution(self, prepared: &Prepared) {
        let source = self.source();
        let flavour = self.flavour();
        let blocks = if matches!(self.input, Input::Node) {
            1
        } else {
            source.len() / 136 + 1
        };
        assert_eq!(prepared.flavours, vec![flavour; blocks]);
        let witness = &prepared.witness;
        let records = prepared.port_records();
        assert_eq!(records.len(), blocks);
        let digest = self.digest();
        assert_eq!(
            &KeccakRecord::complete(records.last().unwrap().s12)[..4],
            &digest
        );
        let [a, b, c, d] = digest;
        let checksum = a ^ b.rotate_left(13) ^ c.rotate_left(29) ^ d.rotate_left(47);
        assert_eq!(prepared.statement.device.outputs, checksum.to_le_bytes());

        // Independent byte-oriented padding also checks the guest's tail buffer,
        // whose authenticated memory contents must precede its final XOR call.
        let mut padded = source.clone();
        if !matches!(self.input, Input::Node) {
            padded.push(if self.legacy { 0x01 } else { 0x06 });
            padded.resize(blocks * 136, 0);
            *padded.last_mut().unwrap() |= 0x80;
        }
        let mut previous = [0; 25];
        for (index, (record, call)) in records.iter().zip(&prepared.ports).enumerate() {
            assert_eq!(record.cycle, call.cycle);
            assert_eq!(
                record.flags,
                KeccakPartition::of(flavour)
                    .flavours()
                    .map(|f| f == flavour)
            );
            let bytes = if matches!(self.input, Input::Node) {
                &padded[..]
            } else {
                &padded[136 * index..136 * (index + 1)]
            };
            let expected = bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|word| u64::from_le_bytes(*word))
                .collect::<Vec<_>>();
            let mut message = [0; 25];
            message[..expected.len()].copy_from_slice(&expected);
            let input = KeccakRecord::input_from_ports(flavour, &call.ports);
            let output = KeccakRecord::complete(record.s12);
            for (slot, &prior) in previous.iter().enumerate() {
                let expected_input = if matches!(self.input, Input::Node) {
                    message[slot] ^ flavour.initialization_constant(slot)
                } else {
                    prior ^ message[slot]
                };
                assert_eq!(
                    input[slot], expected_input,
                    "case {self:?}, call {index}, lane {slot}"
                );
            }
            for state in [&input, &record.s12, &output] {
                assert_eq!(&state[25..], &[0; 7]);
            }
            previous.copy_from_slice(&output[..25]);
            let words = witness.cycle_words(call.cycle).unwrap();
            let layout = witness.layout();
            assert_eq!(layout.log_sheets(), 0);
            let row = &witness.bytecode().rows()
                [layout.bytecode_index(&witness.bits()[call.cycle]) as usize];
            assert_eq!(row.variant, Some(Variant::ADVICE));
            assert_eq!(row.imm, u64::from(call.call.advice_code()));
            for (port, (abi, range)) in call.call.ports().zip(&call.ports).enumerate() {
                let base = [words.rs1_value, words.rs2_value, words.rd_pre_value][port];
                assert_eq!(range.first_address, base);
                assert_eq!(range.first_address % 8, 0);
                assert_eq!(
                    range.first_address,
                    layout.lowest_address() + 8 * record.bases[port] as u64
                );
                let slots = abi.record_first_word..abi.record_first_word + abi.words;
                match abi.access {
                    PortAccess::Read(_) => {
                        assert_eq!(range.pre_words, message[slots]);
                        assert_eq!(range.xor_deltas, None);
                    }
                    PortAccess::Write(_) | PortAccess::ReadWrite(_, _) => {
                        for ((&old, &delta), &output) in range
                            .pre_words
                            .iter()
                            .zip(range.xor_deltas.as_ref().unwrap())
                            .zip(&output[slots])
                        {
                            assert_eq!(old ^ delta, output);
                        }
                    }
                }
            }
        }
        let census = witness.variant_cycles();
        let configuration = witness.layout().configuration();
        let advice = configuration.selector(Variant::ADVICE).unwrap();
        assert_eq!(census[advice], blocks as u64);
        assert_eq!(census.iter().sum::<u64>(), witness.cycle_count() as u64);
        if matches!(self.input, Input::Leaf) {
            self.assert_zero_state_stores(prepared);
        }
    }

    fn assert_zero_state_stores(self, prepared: &Prepared) {
        let witness = &prepared.witness;
        let layout = witness.layout();
        assert_eq!(layout.log_sheets(), 0);
        let call = &prepared.ports[0];
        let state = call.ports[0].first_address;
        let first_lane = call.cycle;
        let mut initialized = [None; 25];
        for (cycle, bits) in witness.bits()[..first_lane].iter().enumerate() {
            let row = &witness.bytecode().rows()[layout.bytecode_index(bits) as usize];
            if row.variant != Some(Variant::SD) {
                continue;
            }
            let address = layout.lowest_address() + 8 * layout.ram_index(bits);
            if (state..state + 200).contains(&address) {
                let words = witness.cycle_words(cycle).unwrap();
                let slot = ((address - state) / 8) as usize;
                initialized[slot] = Some(words.ram_read_value ^ layout.inc(bits));
            }
        }
        assert!(
            initialized.into_iter().all(|stored| stored == Some(0)),
            "all 25 state words are explicitly zeroed: {self:?}"
        );
    }
}
