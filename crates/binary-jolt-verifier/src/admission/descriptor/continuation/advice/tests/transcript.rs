use super::{counts, header_fixture, set_role};
use crate::{
    admission::descriptor::rows::{self, RV64IM_ZICCLSM_XKECCAK},
    advice::{AdviceIdentity, AdviceRegion, CheckedAdvisedExecution},
    bitz::{
        bigint::BigintHeader,
        plan::{BitzConfiguration, PrimeSource, MAX_PRIME_PHASE_BLOCKS},
        prime,
    },
    continuation::Role,
    statement::{tests::registration::assert_declarations_before_squeeze, CheckedInputs},
    transcript::BinaryJoltTranscript,
    verifier::fixture_trace_commitment,
    whir::{
        params::{Schedule, DEFAULT_SET_ID},
        wire::WhirCommitment,
        WhirBits,
    },
};
use binary_jolt_arith::{integer::MOpcode, TraceExponent};
use common::constants::RAM_START_ADDRESS;
use jolt_field::{Zero, F128};

fn trace_commit(
    checked: &CheckedInputs<'_, WhirBits>,
    common: &CheckedAdvisedExecution,
) -> (BinaryJoltTranscript, Vec<F128>) {
    let (transcript, state) = fixture_trace_commitment(checked, Some(common));
    (transcript, state.sample_point())
}

/// The first BitZ sub-batch on this admitted header samples q after its projection grind.
fn sampled_prime(checked: &CheckedInputs<'_, WhirBits>, common: &CheckedAdvisedExecution) -> u128 {
    let prepared = checked.prepared_integer().unwrap();
    let source = prepared.plan().unwrap().schedule.prime;
    assert!(matches!(source, PrimeSource::Sampled { .. }));
    let sampler = &prepared.version().sampler;
    assert_eq!(*sampler, BitzConfiguration::Default.parameters().sampler);
    assert_eq!(MAX_PRIME_PHASE_BLOCKS, 2_474);
    let (mut prover, _) = trace_commit(checked, common);
    let result = prime::prove(&mut prover, source, sampler).unwrap();
    let (mut verifier, _) = trace_commit(checked, common);
    let replay = prime::verify(&mut verifier, source, sampler, result.nonce).unwrap();
    assert_eq!(result.modulus.value(), replay.value());
    replay.value()
}

// keep: (c) caps and advice identity bind trace and integer challenges independently
#[test]
fn cap_and_advice_identity_bind_the_first_actual_trace_and_integer_challenges() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    {
        let (preprocessing, statement, ram) = header_fixture(true);
        let log_T = TraceExponent::literal::<23>();
        let records = counts(&[(MOpcode::MUL, 3)]);
        let exponents = vec![
            0;
            preprocessing
                .program()
                .metadata()
                .profile
                .configuration()
                .family_slots()
                .count()
        ];
        let genesis = CheckedInputs::of_integer_header(
            &preprocessing,
            &statement,
            log_T,
            ram,
            &exponents,
            RAM_START_ADDRESS,
            &records,
        )
        .unwrap();
        let region = AdviceRegion::new(&statement.device.memory_layout, 10_388_632).unwrap();
        // keep: (d) large advice metadata (log words, parameter set) stays pinned
        assert_eq!(region.log_words(), 21);
        assert_eq!(region.parameters().unwrap().id(), 3);
        let schedule =
            Schedule::public_trace(region.geometry(), region.parameters().unwrap()).unwrap();
        let commitment = WhirCommitment {
            parameters: region.parameters().unwrap(),
            root: [0x23; 32],
            samples: vec![F128::zero(); schedule.commit_samples()],
        };
        let identity = AdviceIdentity::new(region, commitment.clone()).unwrap();
        let mut changed = commitment;
        changed.root = [0x24; 32];
        let alternate = AdviceIdentity::new(region, changed).unwrap();
        let mut first = statement.clone();
        set_role(&mut first, log_T, ram, Role::First);
        let checked = CheckedInputs::of_integer_header(
            &preprocessing,
            &first,
            log_T,
            ram,
            &exponents,
            RAM_START_ADDRESS,
            &records,
        )
        .unwrap();
        let contexts = [(256, identity.clone()), (255, identity), (256, alternate)]
            .into_iter()
            .map(|(cap, identity)| {
                CheckedAdvisedExecution::continuation(&genesis, &row, cap, DEFAULT_SET_ID, identity)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_declarations_before_squeeze(
            &checked,
            &row,
            &exponents,
            BigintHeader {
                counts: Default::default(),
                integer_counts: records,
            },
            contexts.first(),
        );
        let mut fingerprints = contexts.iter().map(|common| {
            let (_, trace) = trace_commit(&checked, common);
            assert_eq!(trace.len(), 2);
            let integer = sampled_prime(&checked, common);
            (trace, integer)
        });
        let baseline = fingerprints.next().unwrap();
        for (trace, integer) in fingerprints {
            assert_ne!(trace, baseline.0);
            assert_ne!(integer, baseline.1);
        }
    };
}
