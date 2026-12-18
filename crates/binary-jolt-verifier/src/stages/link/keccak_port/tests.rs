use super::*;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{records::KeccakRecord as ExecutionKeccakRecord, Layout};
use binary_jolt_isa::{KeccakCall, PortCall, PortCycle, PortWords};
use keccak::Keccak;

mod cells;
mod geometry;
pub(crate) mod key;
mod records;
mod rejects;
mod shape;

/// `L` of the reference RAM.
const LOWEST: u64 = 0x8000_0000;

const KECCAK: [KeccakCall; 4] = [
    KeccakCall::KeccakF,
    KeccakCall::KeccakFXor,
    KeccakCall::Sha3_256_64,
    KeccakCall::Keccak256_64,
];

/// `log K_ram = 20` in five 4-bit read-address chunks.
fn reference_layout() -> Layout {
    let native = Layout::new(8, 20, LOWEST).unwrap();
    native
        .with_read_address_counts(native.bytecode_ra().len(), 5)
        .unwrap()
}

/// The shape of `calls` records at `log T = 22` over [`reference_layout`].
fn reference_shape(calls: usize) -> KeccakPortShape {
    KeccakPortShape::new(KeccakPartition::Sponge, calls, 22, &reference_layout())
        .unwrap()
        .unwrap()
}

/// Distinct nonzero words from `seed`.
fn words<const N: usize>(seed: u64) -> [u64; N] {
    std::array::from_fn(|i| (seed + i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5555)
}

/// The `keccak` crate's Keccak-f[1600], the independent permutation oracle.
fn oracle(state: &[u64; 25]) -> [u64; 25] {
    let mut state = *state;
    Keccak::new().with_f1600(|f| f(&mut state));
    state
}

/// A port range at RAM word `word`; a write's deltas lead to `after`.
fn port(word: u64, pre: &[u64], after: Option<&[u64]>) -> PortWords {
    PortWords {
        first_address: LOWEST + 8 * word,
        pre_words: pre.to_vec(),
        xor_deltas: after.map(|after| pre.iter().zip(after).map(|(pre, out)| pre ^ out).collect()),
    }
}

/// The 25 lanes of a 32-lane record view.
fn state_of(view: &[u64; 32]) -> [u64; 25] {
    std::array::from_fn(|lane| view[lane])
}

/// A `KECCAKF` call on the state at `word`.
fn keccak_f(cycle: usize, word: u64, state: [u64; 25]) -> PortCycle {
    let output = oracle(&state);
    PortCycle {
        cycle,
        call: PortCall::Keccak(KeccakCall::KeccakF),
        ports: vec![port(word, &state, Some(&output))],
    }
}

/// A `KECCAKF_XOR` call: `x10` holds the state, `x11` the 17-word message.
fn keccak_f_xor(
    cycle: usize,
    (x10, state): (u64, [u64; 25]),
    (x11, message): (u64, [u64; 17]),
) -> PortCycle {
    let mut input = state;
    input
        .iter_mut()
        .zip(message)
        .for_each(|(lane, word)| *lane ^= word);
    let output = oracle(&input);
    PortCycle {
        cycle,
        call: PortCall::Keccak(KeccakCall::KeccakFXor),
        ports: vec![port(x10, &state, Some(&output)), port(x11, &message, None)],
    }
}

/// The permutation input of a short hash: the message XOR the flavour's
/// padding, byte `0x06` for SHA3 and
/// `0x01` for Keccak-256 at lane 8, and the final bit of lane 16.
fn short_input(call: KeccakCall, message: &[u64; 8]) -> [u64; 25] {
    let mut input = [0; 25];
    input[..8].copy_from_slice(message);
    input[8] = if call == KeccakCall::Sha3_256_64 {
        6
    } else {
        1
    };
    input[16] = 1 << 63;
    input
}

/// A short hash of `x10`'s and `x11`'s four words into `x12`, whose pre-call words are `digest`.
fn short_hash(call: KeccakCall, cycle: usize, ranges: [(u64, [u64; 4]); 3]) -> PortCycle {
    let [(x10, low), (x11, high), (x12, digest)] = ranges;
    let message: [u64; 8] = std::array::from_fn(|i| if i < 4 { low[i] } else { high[i - 4] });
    let output = oracle(&short_input(call, &message));
    PortCycle {
        cycle,
        call: PortCall::Keccak(call),
        ports: vec![
            port(x10, &low, None),
            port(x11, &high, None),
            port(x12, &digest, Some(&output[..4])),
        ],
    }
}

fn record(facts: &PortCycle) -> Result<KeccakPortRecord, KeccakPortError> {
    let PortCall::Keccak(call) = facts.call else {
        return Err(KeccakPortError::Record(KeccakRecordError::NotKeccak));
    };
    let layout = reference_layout();
    let shape = KeccakPortShape::with_records(KeccakPartition::of(call), 9, 22, &layout)?;
    place(facts, &shape, &layout)
}

fn place(
    facts: &PortCycle,
    shape: &KeccakPortShape,
    layout: &Layout,
) -> Result<KeccakPortRecord, KeccakPortError> {
    shape.check_layout(layout)?;
    let record = ExecutionKeccakRecord::from_cycle(facts)?;
    KeccakPortRecord::place(&record, shape, layout)
}

/// The set cells of record `record` holding `data`.
fn cells(shape: &KeccakPortShape, record: u64, data: &KeccakPortRecord) -> Vec<(usize, u64)> {
    let mut cells = Vec::new();
    shape
        .visit_cells(record, data, |cell| {
            cells.push(cell);
            Ok(())
        })
        .unwrap();
    cells
}
