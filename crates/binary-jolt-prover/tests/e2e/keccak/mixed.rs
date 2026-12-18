use std::cell::Cell;

use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, KeccakCall};
use binary_jolt_prover::stages::hosted::device::testing::inspect_hosted_members;
use binary_jolt_verifier::{
    error::{BinaryJoltVerifierError, ProofDecodeError},
    key::FamilyEntry,
    program::ProgramMode,
    proof::{inspect, inspect_checked},
    verifier::{replay_bytes, ByteAdmission, Single, VerifyRequest},
    whir::WhirBits,
};
use rayon::ThreadPoolBuilder;
use sha2::{Digest, Sha256};

use super::{check, check_roundtrip, fixture, messages, regrind, stream_roundtrip};
use crate::wire;

#[path = "../../support/keccak/mixed.rs"]
mod shared;
pub(super) use shared::fixture_admission;
pub(crate) use shared::{mixed_keccak_fixture, mixed_keccak_gate_fixture};

// keep: (a) Keccak, MUL and GF records share one proof in both program modes
#[test]
fn mixed_keccak_integer_and_gf_records_share_one_proof_in_both_modes() {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Xgf128)
        .with(Addon::Xkeccak);
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let prepared = fixture::prepare_with_scheme::<WhirBits>(
            &fixture::literal_guest_with_prelude(
                configuration,
                KeccakCall::KeccakF,
                &[
                    crate::fixture::binary_word(0xb, 0x60, 1, 4, 2, 2),
                    crate::fixture::binary_word(0xb, 0x60, 2, 4, 4, 2),
                ],
            ),
            configuration,
            mode,
            &[],
            Some(12),
            (),
            &fixture_admission(configuration, mode),
        );
        let (proof, observed) = inspect_hosted_members(|| prepared.prove().unwrap());
        assert_eq!(observed.cpu, [("GfProduct", false)]);
        assert_eq!(observed.missing, 0, "{observed:?}");
        let specs = observed.specs;
        assert!(!specs.contains("missing"));
        for expected in [
            "BinaryRecord",
            "BridgeGather",
            "BridgeCertificate",
            "NativeCycles",
            "KeccakLink",
        ] {
            assert!(
                specs.contains(expected),
                "missing {expected} in {mode:?}: {specs:?}"
            );
        }
        let key = prepared.preprocessing.verifier();
        let checked = inspect_checked(&proof, key, &prepared.statement).unwrap();
        assert!(
            !checked.families().keccak_ports().is_empty(),
            "Keccak tables"
        );
        assert!(!checked.families().binary().is_empty(), "GF records");
        assert!(checked.prepared_integer().unwrap().plan().is_some());
        let header = inspect(&proof, key, &prepared.statement).unwrap();
        let counts = &header.counts().unwrap().integer_counts;
        assert_eq!(counts[MOpcode::MUL as usize], 1);
        assert_eq!(counts.iter().sum::<u64>(), 1);
        let families = &prepared
            .preprocessing
            .verifier()
            .program()
            .metadata()
            .families;
        let slots = FamilyEntry::exponent_entries(families);
        assert_eq!(header.exponents().len(), slots.clone().count());
        let active: Vec<_> = slots
            .zip(header.exponents())
            .filter_map(|(entry, &exponent)| (exponent != 0).then_some(entry.kind))
            .collect();
        assert_eq!(active, [1, 2]);
        check_roundtrip(&prepared);
    }
}

// keep: (d) the mixed proof pins its bytes at 1 and 4 threads and preserves every native and shared read
#[test]
fn mixed_keccak_proof_is_frozen_across_thread_counts() {
    let prepared = mixed_keccak_gate_fixture();
    let prove = |threads: usize| {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| wire::capture(|| prepared.prove().unwrap()))
    };
    let (proof, items) = prove(1);
    assert_eq!(proof, prove(4).0);
    assert_eq!(
        hex::encode(Sha256::digest(&proof)),
        "54f595698802e7d2022e8ec6775c1447603a9fd52e4541f9ff296fcf035a0d18"
    );
    let reads = stream_roundtrip(
        &proof,
        prepared.preprocessing.verifier(),
        &prepared.statement,
    );
    assert_eq!(reads.keccak_fields(), messages(&items).count());
    let ticks = wire::ranges(&items, "bitz.keccak.round", "fields").collect::<Vec<_>>();
    assert!(ticks.iter().any(|r| !r.is_empty()));
    for round in ticks {
        assert!(reads.round_offsets().any(|at| at == round.start));
    }
    for item in items.iter().filter(|i| i.kind == "nonce") {
        assert!(
            reads.nonce_offsets().any(|(at, _)| at == item.range.start),
            "{item:?}"
        );
    }
}

// keep: (e) Both terminal values and the Keccak product are checked inside a shared tick.
#[test]
fn tampered_shared_tick_rejects_at_the_changed_relation() {
    use binary_jolt_keccak::{event_schedule_with_ticks, Action, Error, Phase, VerifierError};
    use binary_jolt_verifier::bitz::{
        exponent::{batch::Batch, BitzError},
        front::{plan, FrontError},
    };

    let prepared = mixed_keccak_gate_fixture();
    let (proof, items) = wire::capture(|| prepared.prove().unwrap());
    let verifier = prepared.preprocessing.verifier();
    let checked = inspect_checked(&proof, verifier, &prepared.statement).unwrap();
    let chains = checked.chains().unwrap();
    let shape = chains.keccak_shape().unwrap();
    let first = chains
        .ticks()
        .find_map(|tick| tick.bitz.and(tick.keccak))
        .unwrap();
    let index = |phase| {
        event_schedule_with_ticks(shape, chains.ticked_keccak())
            .unwrap()
            .into_iter()
            .filter(|event| {
                matches!(event.action, Action::Observe { .. })
                    && !matches!(event.phase, Phase::NativeShape | Phase::OutputLanes)
            })
            .position(|event| event.phase == phase)
            .unwrap()
    };
    let layout = plan(checked.families()).unwrap().unwrap();
    let batch = Batch::new(&layout.schedule.levels);
    assert!(chains
        .ticks()
        .all(|tick| tick.bitz.is_none() || tick.keccak.is_some()));
    let roots = wire::ranges(&items, "bitz.roots", "fields")
        .map(|r| r.len() / 16)
        .sum::<usize>();
    assert_eq!(roots, batch.asserted_root_count());
    let child = wire::ranges(&items, "bitz.children", "fields")
        .next()
        .unwrap()
        .start;
    for (message, is_product) in [
        (None, false),
        (Some(index(Phase::Terminal { layer: first })), false),
        (Some(index(Phase::Product { layer: first })), true),
    ] {
        let mut bad = proof.clone();
        let at = message.map_or(child, |i| messages(&items).nth(i).unwrap());
        bad[at] ^= 1;
        let error = regrind(&prepared, &bad).unwrap_err();
        let expected = if is_product {
            matches!(
                error,
                BinaryJoltVerifierError::Integer(FrontError::Exponent(BitzError::Keccak(
                    Error::Verify(VerifierError::KeccakProduct)
                )))
            )
        } else {
            matches!(
                error,
                BinaryJoltVerifierError::Integer(FrontError::Exponent(BitzError::TickProduct {
                    layer: 0
                }))
            )
        };
        assert!(expected, "{error:?}");
    }
}

// keep: (e) At the mixed tail, the saved scalar must pass the middle opening before any input draw.
#[test]
fn changed_saved_scalar_fails_at_the_mixed_middle_opening() {
    use binary_jolt_keccak::{Error, VerifierError};
    use binary_jolt_verifier::transcript::{with_keccak_middle_trial, RecordedTranscript};

    thread_local! { static OBSERVED: Cell<bool> = const { Cell::new(false) }; }

    let prepared = mixed_keccak_gate_fixture();
    let proof = prepared.prove().unwrap();
    let verifier = prepared.preprocessing.verifier();
    let checked = inspect_checked(&proof, verifier, &prepared.statement).unwrap();
    let chains = checked.chains().unwrap();
    assert!(chains.has_shared_ticks());
    assert_eq!(chains.keccak_shape().unwrap().segments(), 2);
    with_keccak_middle_trial(
        |result| {
            assert_eq!(
                result,
                Err(Error::Verify(VerifierError::KeccakMiddleOpening))
            );
            OBSERVED.with(|seen| assert!(!seen.replace(true)));
        },
        || {
            replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
                verifier,
                &prepared.statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .map(drop)
        },
    )
    .unwrap();
    OBSERVED.with(|seen| assert!(seen.get()));
}

// keep: (d) Each shared round ends at its scheduled span, even without a tick directory.
#[test]
fn mixed_proof_requires_the_exact_tick_section_length() {
    let prepared = mixed_keccak_gate_fixture();
    let (proof, items) = wire::capture(|| prepared.prove().unwrap());
    let round = wire::ranges(&items, "bitz.keccak.round", "fields")
        .next()
        .unwrap();
    check(&prepared, &proof).unwrap();
    assert!(
        matches!(check(&prepared, &proof[..round.end-1]),Err(BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::Truncated}) if at==round.start)
    );
    let mut long = proof.clone();
    long.insert(round.end, 0);
    assert!(check(&prepared, &long).is_err());
}
