//! Production-PCS Keccak proofs round-trip and verify for every flavour and mode.
use crate::asm;
use binary_jolt_verifier::proof::{inspect, inspect_checked, stream::ProofReads};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;

#[expect(
    dead_code,
    reason = "the shared fixtures also support mixed guests and other PCS backends"
)]
#[path = "../support/keccak.rs"]
mod fixture;

use binary_jolt_arith::{Addon, Configuration, KeccakCall};
use binary_jolt_verifier::{
    admission::Admission,
    program::ProgramMode,
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use rayon::ThreadPoolBuilder;

fn roundtrip(flavour: KeccakCall, mode: ProgramMode) {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let elf = fixture::literal_guest(configuration, flavour);
    let prepared = fixture::prepare_with_scheme::<WhirBits>(
        &elf,
        configuration,
        mode,
        &[],
        None,
        (),
        &Admission::fixture::<WhirBits>(configuration, mode),
    );
    assert_eq!(prepared.flavours, [flavour]);
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let proof = pool.install(|| prepared.prove()).unwrap();
    let key = prepared.preprocessing.verifier();
    let statement = &prepared.statement;
    let reads = ProofReads::capture(|| {
        verify(VerifyRequest::bytes(
            key,
            statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
    })
    .unwrap();
    assert!(reads.keccak_fields() > 0);
    let checked = inspect_checked(&proof, key, statement).unwrap();
    assert_ne!(checked.port_families().families().len(), 0);
    reads
        .replay(
            &proof,
            || Ok(inspect(&proof, key, statement)?.body_offset()),
        )
        .unwrap();
}

macro_rules! case {
    ($name:ident, $flavour:ident, $mode:ident) => {
        #[test]
        fn $name() {
            roundtrip(KeccakCall::$flavour, ProgramMode::$mode);
        }
    };
}
case!(keccakf_public, KeccakF, Public);
case!(keccakf_committed, KeccakF, Committed);
case!(keccakf_xor_public, KeccakFXor, Public);
case!(keccakf_xor_committed, KeccakFXor, Committed);
case!(sha3_256_64_public, Sha3_256_64, Public);
case!(sha3_256_64_committed, Sha3_256_64, Committed);
case!(keccak256_64_public, Keccak256_64, Public);
case!(keccak256_64_committed, Keccak256_64, Committed);
