//! Rejection checks independent of the proof's arithmetic and opening grammar.
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::error::BinaryJoltVerifierError;

pub(crate) fn tiles(items: &[Item], len: usize) {
    let mut at = 0;
    for item in items {
        assert_eq!(item.range.start, at, "{item:?}");
        assert!(!item.range.is_empty(), "{item:?}");
        at = item.range.end;
    }
    assert_eq!(at, len);
}

pub(crate) fn flip(
    bytes: &mut [u8],
    offset: usize,
    mask: u8,
    verify: &impl Fn(&[u8]) -> Result<(), BinaryJoltVerifierError>,
) {
    let byte = bytes.get_mut(offset).unwrap();
    *byte ^= mask;
    let result = verify(bytes);
    *bytes.get_mut(offset).unwrap() ^= mask;
    assert!(result.is_err(), "accepted mutation at {offset}");
}

pub(crate) fn endpoints(
    bytes: &mut [u8],
    items: &[Item],
    verify: &impl Fn(&[u8]) -> Result<(), BinaryJoltVerifierError>,
) {
    for offset in endpoint_offsets(items) {
        flip(bytes, offset, 1, verify);
    }
}

pub(crate) fn endpoint_offsets(items: &[Item]) -> impl Iterator<Item = usize> + '_ {
    items
        .iter()
        .flat_map(|item| [item.range.start, item.range.end - 1])
}

pub(crate) fn blind(
    bytes: &mut [u8],
    verify: &impl Fn(&[u8]) -> Result<(), BinaryJoltVerifierError>,
) {
    for offset in blind_offsets(bytes.len()) {
        flip(bytes, offset, 1, verify);
    }
}

pub(crate) fn blind_offsets(len: usize) -> impl Iterator<Item = usize> {
    // Xorshift visits nonzero words. Keep a whole number of periods modulo the proof length.
    let modulus = len as u64;
    let mut seed = 0x6ab4_092f_85ea_21d3_u64;
    (0..4096).map(move |_| loop {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        if seed <= u64::MAX - u64::MAX % modulus {
            break (seed % modulus) as usize;
        }
    })
}
