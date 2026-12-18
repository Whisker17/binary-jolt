//! Published numeric vectors; no Keccak implementation is duplicated here.

pub const INTERMEDIATE: &str = include_str!("KeccakF-1600-IntermediateValues.txt");
pub const HASH64: &str = include_str!("hash64-states.txt");

fn matrix(text: &str) -> [u64; 25] {
    text.split_whitespace()
        .take(25)
        .map(|word| u64::from_str_radix(word, 16).unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

/// S0 through S24 for zero and for the first permutation's output.
pub fn published_states() -> [[[u64; 25]; 25]; 2] {
    INTERMEDIATE
        .split("+++ Example")
        .skip(1)
        .map(|example| {
            let mut states = Vec::with_capacity(25);
            states.push(matrix(
                example
                    .split_once("Same, with lanes as 64-bit words:")
                    .unwrap()
                    .1,
            ));
            states.extend(example.split("After iota:").skip(1).map(matrix));
            states.try_into().unwrap()
        })
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

pub fn message(ramp: bool) -> [u8; 64] {
    std::array::from_fn(|byte| if ramp { byte as u8 } else { 0 })
}

/// Full 25-lane output of the specified padded 64-byte hash input.
pub fn hash_state(sha3: bool, ramp: bool) -> [u64; 25] {
    let domain = if sha3 { "sha3" } else { "keccak" };
    let input = if ramp { "ramp" } else { "zero" };
    let name = format!("{domain}-{input}");
    let encoded = HASH64
        .lines()
        .find_map(|line| {
            let (label, state) = line.split_once(' ')?;
            (label == name).then_some(state)
        })
        .unwrap();
    std::array::from_fn(|lane| {
        let bytes = std::array::from_fn(|byte| {
            let start = 2 * (8 * lane + byte);
            u8::from_str_radix(&encoded[start..start + 2], 16).unwrap()
        });
        u64::from_le_bytes(bytes)
    })
}
