use lean_sphincs::{LeanSphincsPublicKey, LeanSphincsSignature};
use lean_xmss::{LeanXmssPublicKey, LeanXmssSignature};
use pq_sig_guest::keccak::{Input, padded_words};
use pq_sig_guest::lean::{sphincs, xmss};

fn check<const WORDS: usize>(
    fixtures: &str,
    expected: usize,
    lane_form: fn(&[u8]) -> Vec<u64>,
    verify: fn(&Input<'_>, usize, usize, &[u64; WORDS]) -> bool,
    upstream: impl Fn(&[u8; 40], &[u8; 40], &[u8]) -> bool,
) {
    let cases = fixtures
        .lines()
        .filter(|line| line.starts_with("digit_sum_"));
    assert_eq!(cases.clone().count(), expected);
    for line in cases {
        let (name, fields) = line.split_once(' ').unwrap();
        let hex = fields.replace(' ', "");
        let bytes: Vec<_> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let (pk, rest) = bytes.split_first_chunk().unwrap();
        let (message, signature) = rest.split_first_chunk().unwrap();
        assert!(!upstream(pk, message, signature), "upstream {name}");

        let claim = &bytes[..pk.len() + message.len()];
        let words = padded_words(claim);
        let input = Input::new(&words, claim.len()).unwrap();
        let lanes = lane_form(signature);
        assert!(
            !verify(&input, 0, pk.len(), lanes.as_slice().try_into().unwrap()),
            "guest {name}"
        );
    }
}

// keep: (e) these signatures reconstruct the correct root with a WOTS digit sum off by one
#[test]
fn rejects_wrong_target_sums() {
    const XMSS: &str = include_str!("fixtures/lean_xmss_target_sum.hex");
    const SPHINCS: &str = include_str!("fixtures/lean_sphincs_target_sum.hex");
    check(XMSS, 2, xmss::lane_form, xmss::verify, |pk, msg, sig| {
        let key = LeanXmssPublicKey::from_bytes(pk);
        let signature = LeanXmssSignature::from_bytes(sig.try_into().unwrap());
        lean_xmss::verify(&key, msg, &signature)
    });
    check(
        SPHINCS,
        6,
        sphincs::lane_form,
        sphincs::verify,
        |pk, msg, sig| {
            let key = LeanSphincsPublicKey::from_bytes(pk);
            let signature = LeanSphincsSignature::from_bytes(sig.try_into().unwrap());
            lean_sphincs::verify(&key, msg, &signature)
        },
    );
}
