#![expect(
    clippy::unwrap_used,
    reason = "fixed widths and valid grinding difficulty"
)]

use super::*;

fn failed<T>(result: Read<T>, expected: usize, cause: ProofDecodeError) {
    assert!(
        matches!(result, Err(BinaryJoltVerifierError::Wire {at, error}) if at == expected && error == cause)
    );
}

// keep: (e) A short nonce reports its own offset even when the round is read as one span.
#[test]
fn round_cuts_preserve_absolute_offsets() {
    let bits = GrindBits::new(1);
    let bytes = [0; 41];
    for n in 0..40 {
        let mut stream = Stream::new(bytes.get(..n).unwrap(), 56);
        failed(
            stream.round(2, bits),
            if n < 32 { 56 } else { 88 },
            ProofDecodeError::Truncated,
        );
        assert_eq!(stream.position(), 56);
    }
    let mut stream = Stream::new(&bytes, 56);
    let (fields, nonce) = stream.round(2, bits).unwrap();
    assert_eq!((fields.bytes().len(), nonce), (32, Some(0)));
    failed(stream.finish(), 96, ProofDecodeError::TrailingBytes);
}

// keep: (e) No high word may alias a bounded nonce through truncation.
#[test]
fn nonce_checks_precede_narrowing() {
    for difficulty in 1..=25 {
        let bits = GrindBits::new(difficulty).unwrap();
        let bound = bits.nonce_bound();
        for bit in bound.trailing_zeros()..64 {
            let bytes = (1u64 << bit).to_le_bytes();
            failed(
                Stream::new(&bytes, 120).nonce(Some(bits)),
                120,
                ProofDecodeError::ProofShape,
            );
        }
        let bytes = (bound - 1).to_le_bytes();
        let mut stream = Stream::new(&bytes, 120);
        assert_eq!(stream.nonce(None).unwrap(), None);
        assert_eq!(stream.position(), 120);
        assert_eq!(
            stream.nonce(Some(bits)).unwrap().map(u64::from),
            Some(bound - 1)
        );
        stream.finish().unwrap();
    }
}

// keep: (c) An unaligned host span and a guest word span have identical lane order.
#[test]
fn sources_agree_on_lanes_and_overflow() {
    failed(Fields::read(&[0; 15], 88), 88, ProofDecodeError::Length);
    let words = [1u64.to_le(), 2u64.to_le(), 3u64.to_le()];
    let mut bytes = vec![0];
    bytes.extend_from_slice(bytemuck::cast_slice(&words));
    let mut host = Stream::new(bytes.split_at(1).1, 8);
    let mut guest = Stream {
        body: words.as_slice(),
        tail: &[],
        at: 8,
    };
    let bits = GrindBits::new(2);
    failed(host.round(usize::MAX, bits), 8, ProofDecodeError::Length);
    assert_eq!(host.round(1, bits).unwrap(), guest.round(1, bits).unwrap());
    host.finish().unwrap();
    guest.finish().unwrap();
    let mut stream = Stream::new(&bytes, usize::MAX - 3);
    failed(stream.word(), usize::MAX - 3, ProofDecodeError::Length);
}

// keep: (e) Even the last length must fit before an earlier child can be admitted.
#[test]
fn list_validates_before_descent_and_checks_item_padding() {
    use super::list::{encode, List};
    for len in 1..=8 {
        let first = vec![1; len];
        let mut bytes = encode(&[&first, &[2; 8]], 2, 40).unwrap();
        fn parse(bytes: &[u8]) -> Read<List<'_>> {
            List::read(bytes, 16, 2, 8)
        }
        let mut list = parse(&bytes).unwrap();
        assert_eq!(list.item().unwrap(), (40, first.as_slice()));
        assert_eq!(list.item().unwrap(), (48, &[2; 8][..]));
        list.finish().unwrap();
        for i in len..8 {
            *bytes.split_at_mut(24 + i).1.first_mut().unwrap() = 1;
            failed(
                parse(&bytes).unwrap().item(),
                40 + len,
                ProofDecodeError::ProofShape,
            );
            *bytes.split_at_mut(24 + i).1.first_mut().unwrap() = 0;
        }
        failed(List::read(&bytes, 16, 1, 8), 16, ProofDecodeError::Length);
        for cut in 0..8 {
            failed(
                parse(bytes.split_at(32 + cut).0),
                16,
                ProofDecodeError::Truncated,
            );
        }
        bytes.extend([0; 8]);
        failed(parse(&bytes), 56, ProofDecodeError::TrailingBytes);
        bytes
            .split_at_mut(16)
            .1
            .first_chunk_mut::<8>()
            .unwrap()
            .copy_from_slice(&9u64.to_le_bytes());
        failed(parse(&bytes), 32, ProofDecodeError::Length);
    }
}
