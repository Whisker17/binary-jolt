//! The lane verifiers against the reference verifiers, on valid signatures and on one-bit mutations of every part of
//! the claim and signature.

use claims::{AggregateClaims, LeanXmssClaim};
use lean_sphincs::SECRET_KEY_LEN;
use lean_xmss::{LeanXmssExpandedSecretKey, SIG_SIZE};
use pq_sig_guest::keccak::{Input, padded_words};
use pq_sig_guest::lean::sphincs::MESSAGE as SPHINCS_MESSAGE;
use pq_sig_guest::lean::{sphincs, xmss};
use pq_sig_guest::slh::shake::PK;
use pq_sig_guest::slh::{MESSAGE_LEN, verify_batch_sha2_128s, verify_batch_shake_128s};
use pq_sig_guest::{END, aggregate, aggregate_inputs};
use rand::{Rng, SeedableRng, rngs::StdRng};
use slh_dsa::signature::{Keypair, Signer, Verifier};
use slh_dsa::{ParameterSet, Sha2_128s, Shake128s, Signature, SigningKey, VerifyingKey};

type Guest = fn(&Input<'_>, &Input<'_>) -> Option<[u8; 32]>;

fn run(claims: &[u8], advice: &[u8], guest: Guest) -> Option<[u8; 32]> {
    let claim_words = padded_words(claims);
    let advice_words = padded_words(advice);
    guest(
        &Input::new(&claim_words, claims.len()).unwrap(),
        &Input::new(&advice_words, advice.len()).unwrap(),
    )
}

/// Whether `aggregate` accepts one claim `pk | message | signature`, in the leanXMSS list or the leanSPHINCS one.
fn aggregates(bytes: &[u8], claim: usize, sphincs: bool) -> bool {
    let (claim, signature) = bytes.split_at(claim);
    let (one, none) = (
        [&1u64.to_le_bytes()[..], claim].concat(),
        0u64.to_le_bytes(),
    );
    let claims = if sphincs {
        [&none[..], &one, &[0]].concat()
    } else {
        [&one[..], &none, &[0]].concat()
    };
    let (xmss, sphincs) = if sphincs {
        (&[][..], &[signature][..])
    } else {
        (&[signature][..], &[][..])
    };
    let (public_input, advice) = aggregate_inputs(&claims, xmss, sphincs);
    run(&public_input, &advice, aggregate).is_some()
}

/// Checks `lane(bytes) == reference(bytes)` on `claim` and on `mutations` one-bit flips of it: one at every 64th
/// byte, the rest at random bytes.
fn differential(
    claim: &[u8],
    mutations: usize,
    seed: u64,
    lane: impl Fn(&[u8]) -> bool,
    reference: impl Fn(&[u8]) -> bool,
) {
    assert!(lane(claim) && reference(claim), "the valid claim");
    let mut rng = StdRng::seed_from_u64(seed);
    for m in 0..mutations {
        let mut bytes = claim.to_vec();
        let at = if m < claim.len() / 64 {
            64 * m
        } else {
            rng.random_range(0..claim.len())
        };
        bytes[at] ^= 1 << rng.random_range(0..8);
        assert_eq!(lane(&bytes), reference(&bytes), "flip at byte {at}");
    }
}

// keep: (c) the leanXMSS lane verifier is upstream's `verify` on valid and mutated signatures
#[test]
fn lean_xmss_matches_upstream() {
    use lean_xmss::{LeanXmssPublicKey, LeanXmssSignature};
    use xmss::{MESSAGE as XMSS_MESSAGE, PK as XMSS_PK};
    let signed = (0..4u8).map(|k| {
        let key = LeanXmssExpandedSecretKey::pruned(&[k; 32], 2).unwrap();
        let message = core::array::from_fn(|i| (i as u8).wrapping_mul(k + 3));
        let signature = lean_xmss::sign(&key, &message, k.into());
        [
            &key.public_key().to_bytes()[..],
            &message,
            &signature.to_bytes(),
        ]
        .concat()
    });
    // A pruned key has only small leaf indices. These need all four bytes of theirs.
    let records = include_str!("fixtures/lean_xmss_leaf_indices.hex").lines();
    let known = records.filter(|line| !line.starts_with('#')).map(|line| {
        let hex = line.split_once(' ').unwrap().1.replace(' ', "");
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    });
    for (seed, claim) in (0..).zip(signed.chain(known)) {
        let (pk, msg) = (XMSS_PK, XMSS_MESSAGE);
        differential(
            &claim,
            300,
            seed,
            |bytes| aggregates(bytes, pk + msg, false),
            |bytes| {
                let key = LeanXmssPublicKey::from_bytes(bytes[..pk].try_into().unwrap());
                let signature =
                    LeanXmssSignature::from_bytes(bytes[pk + msg..].try_into().unwrap());
                lean_xmss::verify(&key, bytes[pk..pk + msg].try_into().unwrap(), &signature)
            },
        );
    }
}

/// `differential` against upstream `verify` for one leanSPHINCS claim `pk | message | signature`.
fn sphincs_differential(claim: &[u8], seed: u64) {
    use lean_sphincs::{LeanSphincsPublicKey, LeanSphincsSignature};
    use sphincs::PK as SPHINCS_PK;
    let (pk, msg) = (SPHINCS_PK, SPHINCS_MESSAGE);
    differential(
        claim,
        300,
        seed,
        |bytes| aggregates(bytes, pk + msg, true),
        |bytes| {
            let key = LeanSphincsPublicKey::from_bytes(bytes[..pk].try_into().unwrap());
            let signature = LeanSphincsSignature::from_bytes(bytes[pk + msg..].try_into().unwrap());
            lean_sphincs::verify(&key, bytes[pk..pk + msg].try_into().unwrap(), &signature)
        },
    );
}

// keep: (c) the leanSPHINCS lane verifier is upstream's `verify` on valid and mutated signatures
#[test]
fn lean_sphincs_matches_upstream() {
    use lean_sphincs::MESSAGE_LEN as SPHINCS_MESSAGE_LEN;
    let secret = [7; SECRET_KEY_LEN];
    let pk = lean_sphincs::key_gen(&secret);
    for k in 0..2u8 {
        let message = [k; SPHINCS_MESSAGE_LEN];
        let signature = lean_sphincs::sign(&secret, &message);
        sphincs_differential(
            &[&pk.to_bytes()[..], &message, &signature.to_bytes()].concat(),
            k.into(),
        );
    }
}

/// A leanSPHINCS claim at top leaf `top`, built as leanVM's `lean_sphincs_signer_at_top_leaf` builds it. An honest
/// key keeps only the first `2^KEPT_HEIGHT` top leaves, so this key's top tree has a real one-time key at `top` and
/// made-up siblings, and the randomizer is searched until the digest picks that leaf.
fn sphincs_claim_at_top_leaf(top: u32) -> Vec<u8> {
    use lean_sphincs::internals::{
        CHAIN_LEN, Digest, LAYER_HEIGHTS, LAYERS, N, OtsKey, V, codeword, digest_fields, encoding,
        expand_key, fors_open, message_digest, pk_seed, tree_fold, tree_levels, wots_open, wots_pk,
    };
    let seed = [0x5A; SECRET_KEY_LEN];
    let sk = expand_key(&seed);
    let pk_seed = *pk_seed(&lean_sphincs::key_gen(&seed));
    let top_key = OtsKey {
        layer: LAYERS - 1,
        tree: 0,
        leaf: top,
    };
    let top_leaf = wots_pk(
        &pk_seed,
        &top_key,
        &wots_open(&sk, &top_key, &[CHAIN_LEN as u8 - 1; V]),
    );
    let top_path: [Digest; LAYER_HEIGHTS[LAYERS - 1]] = core::array::from_fn(|z| [z as u8 + 1; N]);
    let root = tree_fold(&pk_seed, &top_key, top_leaf, &top_path);
    let message = [0x3C; SPHINCS_MESSAGE];
    let (r, idx, leaves) = (0u64..)
        .find_map(|i| {
            let mut r = [0; N];
            r[..8].copy_from_slice(&i.to_le_bytes());
            let (idx, leaves) = digest_fields(&message_digest(&r, &pk_seed, &root, &message));
            (OtsKey::of_index(LAYERS - 1, idx).leaf == top).then_some((r, idx, leaves))
        })
        .unwrap();
    let (mut signed, fors) = fors_open(&sk, &OtsKey::of_index(0, idx), &leaves);
    let mut claim = [&pk_seed[..], &root, &message, &r].concat();
    for tree in &fors {
        claim.extend(tree.secret());
        claim.extend(tree.path().as_flattened());
    }
    for (layer, &height) in LAYER_HEIGHTS.iter().enumerate() {
        let key = OtsKey::of_index(layer, idx);
        let (counter, x) = (0..)
            .find_map(|c| codeword(&encoding(&pk_seed, &key, &signed, c)).map(|x| (c, x)))
            .unwrap();
        claim.extend(counter.to_be_bytes());
        claim.extend(wots_open(&sk, &key, &x).as_flattened());
        if layer + 1 < LAYERS {
            let levels = tree_levels(&sk, &key);
            claim.extend((0..height).flat_map(|z| levels[z][(key.leaf as usize >> z) ^ 1]));
            signed = levels[height][0];
        } else {
            claim.extend(top_path.as_flattened());
        }
    }
    claim
}

// keep: (c) signatures at top leaves `2^10` and above, which honest keys never use, exercise the high bits of the
// tree index
#[test]
fn lean_sphincs_unkept_top_leaves() {
    for top in [0xFFFFF, 0xAA555] {
        sphincs_differential(&sphincs_claim_at_top_leaf(top), top.into());
    }
}

// keep: (c) the SLH-DSA-SHAKE-128s and SLH-DSA-SHA2-128s lane verifiers match RustCrypto on valid and mutated signatures
#[test]
fn slh_dsa_128s_matches_rustcrypto() {
    fn check<P: ParameterSet>(guest: Guest) {
        let msg = MESSAGE_LEN;
        for k in 0..2u8 {
            let key = SigningKey::<P>::slh_keygen_internal(&[k; 16], &[k + 1; 16], &[k + 2; 16]);
            let message = [k ^ 0x5A; 32];
            let signature = key.sign(&message).to_vec();
            let claim = [&key.verifying_key().to_bytes()[..], &message, &signature].concat();
            differential(
                &claim,
                300,
                k.into(),
                |bytes| {
                    let (public_input, advice) = slh_inputs(bytes);
                    run(&public_input, &advice, guest).is_some()
                },
                |bytes| {
                    let key = VerifyingKey::<P>::try_from(&bytes[..PK]).unwrap();
                    let signature = Signature::<P>::try_from(&bytes[PK + msg..]).unwrap();
                    key.verify(&bytes[PK..PK + msg], &signature).is_ok()
                },
            );
        }
    }
    check::<Shake128s>(verify_batch_shake_128s);
    check::<Sha2_128s>(verify_batch_sha2_128s);
}

fn signed_xmss(count: u8) -> Vec<(LeanXmssClaim, [u8; SIG_SIZE])> {
    let mut signed: Vec<_> = (0..count)
        .map(|k| {
            let key = LeanXmssExpandedSecretKey::pruned(&[k; 32], 0).unwrap();
            let message = [k; 40];
            let signature = lean_xmss::sign(&key, &message, 0);
            ((key.public_key(), message), signature.to_bytes())
        })
        .collect();
    signed.sort_by_key(|pair| pair.0);
    signed
}

// keep: (e) a lane verifier rejects a claim that runs past the input instead of reading the missing bytes as zeros
#[test]
fn verify_rejects_claim_past_input() {
    use xmss::{PK as XMSS_PK, SIGNATURE_WORDS as XMSS_WORDS};
    let ((key, message), signature) = &signed_xmss(1)[0];
    let sig: [u64; XMSS_WORDS] = xmss::lane_form(signature).try_into().unwrap();
    let bytes = [&key.to_bytes()[..], message].concat();
    let verifies = |len| {
        let words = padded_words(&bytes[..len]);
        xmss::verify(&Input::new(&words, len).unwrap(), 0, XMSS_PK, &sig)
    };
    assert!(verifies(bytes.len()));
    assert!(!verifies(XMSS_PK));
}

// keep: (e) `aggregate` rejects a leanXMSS claim list that is not strictly sorted, and accepts it sorted
#[test]
fn aggregate_requires_strictly_sorted_claims() {
    let signed = signed_xmss(3);
    let list = |order: &[usize]| {
        let claims = AggregateClaims {
            lean_xmss: order.iter().map(|&k| signed[k].0).collect(),
            ..Default::default()
        }
        .to_bytes();
        let signatures: Vec<_> = order.iter().map(|&k| &signed[k].1[..]).collect();
        let (public_input, advice) = aggregate_inputs(&claims, &signatures, &[]);
        run(&public_input, &advice, aggregate)
    };
    assert!(list(&[0, 1, 2]).is_some());
    assert!(list(&[0, 2, 1]).is_none());
    assert!(list(&[0, 1, 1]).is_none());
}

fn check_framing(claims: &[u8], advice: &[u8], guest: Guest) {
    let count = u64::from_le_bytes(*claims.first_chunk().unwrap());
    for wrong in [count - 1, count + 1] {
        let mut bytes = claims.to_vec();
        bytes[..8].copy_from_slice(&wrong.to_le_bytes());
        assert_eq!(run(&bytes, advice, guest), None, "count {wrong}");
    }
    for (label, target_claims) in [("claims", true), ("advice", false)] {
        let buf = if target_claims { claims } else { advice };
        let end = buf.len() - 8;
        let mut wrong = buf.to_vec();
        wrong[end] ^= 1;
        let res = if target_claims {
            run(&wrong, advice, guest)
        } else {
            run(claims, &wrong, guest)
        };
        assert_eq!(res, None, "{label} wrong marker");
        for cut in [0, 16.min(end), end, buf.len() - 1] {
            let cut_res = if target_claims {
                run(&buf[..cut], advice, guest)
            } else {
                run(claims, &buf[..cut], guest)
            };
            assert_eq!(cut_res, None, "{label} cut at {cut}");
            let mut padded = buf.to_vec();
            padded[cut..].fill(0);
            let pad_res = if target_claims {
                run(&padded, advice, guest)
            } else {
                run(claims, &padded, guest)
            };
            assert_eq!(pad_res, None, "{label} zero-filled from {cut}");
        }
    }
}

// keep: (a) both single-scheme and mixed batches hash exactly the upstream claim bytes
#[test]
fn aggregate_claim_digests() {
    let xmss = signed_xmss(6);
    let secret = [7; SECRET_KEY_LEN];
    let message = [42; SPHINCS_MESSAGE];
    let pk = lean_sphincs::key_gen(&secret);
    let signature = lean_sphincs::sign(&secret, &message).to_bytes();
    for (n, m) in [(6, 0), (0, 1), (6, 1)] {
        let claims = AggregateClaims {
            lean_xmss: xmss[..n].iter().map(|pair| pair.0).collect(),
            lean_sphincs: vec![(pk, message); m],
            da_commitment: None,
        }
        .to_bytes();
        let signatures: Vec<_> = xmss[..n].iter().map(|pair| &pair.1[..]).collect();
        let (public_input, advice) = aggregate_inputs(&claims, &signatures, &[&signature[..]][..m]);
        assert_eq!(
            run(&public_input, &advice, aggregate),
            Some(keccak256::hash(&claims))
        );
    }
}

// keep: (e) only the low 20 bytes of a signature value count, and the DA flag and extent must match
#[test]
fn aggregate_framing_and_lane_padding() {
    let [(claim, signature)] = signed_xmss(1).try_into().unwrap();
    let claims = AggregateClaims {
        lean_xmss: vec![claim],
        ..Default::default()
    }
    .to_bytes();
    let (mut public_input, mut advice) = aggregate_inputs(&claims, &[&signature], &[]);
    let digest = Some(keccak256::hash(&claims));
    assert_eq!(run(&public_input, &advice, aggregate), digest);
    check_framing(&public_input, &advice, aggregate);
    advice[8 + 20] ^= 1;
    assert_eq!(run(&public_input, &advice, aggregate), digest);
    public_input[claims.len() - 1] ^= 1;
    assert_eq!(run(&public_input, &advice, aggregate), None);
}

fn slh_inputs(signed: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (claim, sig) = signed.split_at(PK + MESSAGE_LEN);
    let public_input = [&1u64.to_le_bytes()[..], claim, &END.to_le_bytes()].concat();
    let advice = [sig, &END.to_le_bytes()].concat();
    (public_input, advice)
}

// keep: (a) the SLH guests bind the full batch and hash just the count and claims
#[test]
fn slh_batch_digests_and_framing() {
    fn check<P: ParameterSet>(guest: Guest) {
        let key = SigningKey::<P>::slh_keygen_internal(&[1; 16], &[2; 16], &[3; 16]);
        let message = [4; MESSAGE_LEN];
        let signature = key.sign(&message).to_vec();
        let signed = [&key.verifying_key().to_bytes()[..], &message, &signature].concat();
        let (public_input, advice) = slh_inputs(&signed);
        assert_eq!(
            run(&public_input, &advice, guest),
            Some(keccak256::hash(&public_input[..8 + PK + MESSAGE_LEN]))
        );
        check_framing(&public_input, &advice, guest);
    }
    check::<Shake128s>(verify_batch_shake_128s);
    check::<Sha2_128s>(verify_batch_sha2_128s);
}
