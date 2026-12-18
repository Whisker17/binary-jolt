use super::*;
use crate::admission::continuation_tests::{chunk_roles, public_fixture};
use crate::admission::descriptor::rows;
use crate::admission::{Admission, DescriptorPolicy};
use crate::advice::AdvicePolicy;
use crate::format::ProofKind;
use crate::grinding::{PhaseSite, RoundBatch};
use crate::hash_suite::{HashSuite, SuiteHasher};
use crate::key::ProgramKey;
use crate::proof::execution_header::RegisteredHeaderLayout;
use binary_jolt_arith::Addon;
use common::constants::RAM_START_ADDRESS as PC;

// keep: (d) both header admission routes agree on hosting and pin widths across roles and program geometry
#[test]
#[expect(
    clippy::print_stdout,
    reason = "opt-in capture of program mode digests"
)]
fn hosting_matches_feat() {
    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let t = TraceExponent::literal::<20>();
    let counts = BigintHeader {
        counts: std::array::from_fn(|i| u64::from(i == 0)),
        integer_counts: std::array::from_fn(|i| u64::from(i == 0)),
    };
    let exponents = [2, 11, 0, 0, 2, 0, 2, 2];
    let modes = HashSuite::ALL
        .into_iter()
        .flat_map(|suite| [(suite, 1), (suite, 2)]);
    let mut results = Vec::new();
    for (suite, mode) in modes {
        let row = rows::fixture_for(configuration, mode, suite).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let kind = ProofKind::Bigint;
        let mut wire = Vec::new();
        kind.write(&mut wire);
        wire.extend(row.digest().0);
        wire.push(t.get());
        RegisteredHeaderLayout::new(&row, t)
            .write(&mut wire, 5, &exponents, &counts, PC)
            .unwrap();
        wire.resize(wire.len().next_multiple_of(8), 0);
        let mut golden = SuiteHasher::new(HashSuite::Sha3_256);
        for b in [19, 20] {
            let (program, mut statement) = public_fixture(configuration, b);
            let prep = if mode == 1 {
                VerifierPreprocessing::public(program, (), &admission)
                    .with_descriptor(row.digest())
                    .unwrap()
            } else {
                let (digest, metadata) = (*program.program_digest(), program.metadata().clone());
                let key = ProgramKey::<FixtureScheme<true>>::new_descriptor(
                    &(),
                    row.digest(),
                    digest,
                    metadata,
                    EmptyWire,
                    &admission,
                )
                .unwrap();
                VerifierPreprocessing::committed(key, (), &admission)
            };
            let [first, middle, last] = chunk_roles(configuration.register_count(), 1 << t.get());
            let [_, first, _, last] =
                [None, Some(first), Some(middle), Some(last)].map(|continuation| {
                    statement.continuation = continuation;
                    let prover = CheckedInputs::of_header(&prep, &statement, t, 5, &exponents, PC)
                        .unwrap()
                        .with_key_bigint_counts(counts)
                        .unwrap();
                    let (_, verifier) =
                        admit(&wire, &prep, &statement, AdvicePolicy::Forbid, None).unwrap();
                    let hosting = verifier.hosting().unwrap();
                    assert_eq!(prover.layout(), verifier.layout());
                    assert_eq!(prover.hosting().unwrap(), hosting);
                    for batch in [RoundBatch::Read, RoundBatch::Value] {
                        assert_eq!(hosting.members(batch).count(), 0);
                    }
                    assert!(verifier.families().has_bigint_records());
                    let (t, layout) = (verifier.log_T(), verifier.layout());
                    let (image, role) =
                        (verifier.program_shape().log_image_words(), verifier.role());
                    let table = PhaseTable::hosted_role(t, layout, image, role, &hosting).unwrap();
                    let schedule =
                        geometry_for_role(t, layout, image, role, hosting.has_pair_reads())
                            .unwrap();
                    assert_eq!(
                        table.phase_sites().contains(&PhaseSite::Output),
                        matches!(role, Role::Single | Role::Last)
                    );
                    assert_eq!(
                        schedule
                            .memory_read
                            .members
                            .get(2)
                            .map(|member| member.windows.as_slice()),
                        matches!(role, Role::Single | Role::Last)
                            .then_some([(0, layout.log_K_ram())].as_slice())
                    );
                    assert_eq!(
                        schedule.memory_image.is_some(),
                        image.is_some() && matches!(role, Role::Single | Role::First)
                    );
                    golden.update(table.hosting_golden_text(&hosting, &schedule));
                    table
                });
            assert_ne!(first, last);
        }
        let digest = golden.finalize();
        let digest = format!("{digest:02x?}").replace(['[', ']', ',', ' '], "");
        results.push((suite, mode, digest));
    }
    // Capture the hosted round and phase digests:
    // PRINT_HOSTING_GOLDEN=1 cargo nextest run --no-capture -p binary-jolt-verifier
    //     --features test-utils --lib -E 'test(=proof::tests::hosting::hosting_matches_feat)'
    if std::env::var_os("PRINT_HOSTING_GOLDEN").is_some() {
        for (suite, mode, digest) in &results {
            println!("{suite:?} {mode} {digest}");
        }
    }
    for (suite, mode, digest) in results {
        let expected = if mode == 1 {
            "1b9fc52d6a841e14626add51e40eb23a1abd6d2e0f04e6ff720a6e4998febaba"
        } else {
            "0610a1ae741095b420a6fc0712b909744971451c11f0367062b235b090fec6a8"
        };
        assert_eq!(digest, expected, "{suite:?} program mode {mode}");
    }
}
