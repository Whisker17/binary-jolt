//! The public verifier's column values and weights against the committed verifier's
//! under the one-sheet test configurations.
use crate::support::{self, Program};
use binary_jolt_arith::{Addon, Codec, Configuration};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::claims::bytecode_read::{
    BytecodeConsumer, BytecodeReadAddressChallenges, FamilyOccupancy,
};
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::program::{MachineConfig, Program as VerifierProgram, ProgramMode};
use binary_jolt_verifier::public::bytecode::{packed_columns, BytecodeReadPoints, BytecodeWeights};
use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{Zero, F128};
use jolt_protocol_traits::claims::SumcheckChallenges;
use jolt_transcript::FieldTranscript;
use std::sync::Arc;

/// For the counting loop under each one-sheet test configuration, the 256 column
/// values that a public verifier evaluates from its rows at a seeded `a_bc` equal
/// those the committed prover sends from the key's static table (the values the
/// static opening binds), and `h_t` from either equals the direct sum
/// `Σ_k eq(a_bc, k)·H_t[k]` over the decoded rows with their geometric PCs.
#[test]
fn public_and_committed_verifiers_compute_one_h_t_at_one_point() {
    let mut draws = recorded_fixture(b"configured-public-h-t");
    let base = Configuration::RV64I;
    for configuration in [
        base.with(Addon::M),
        base.with(Addon::Zicclsm),
        base.with(Addon::Zbc),
        base.with(Addon::Xgf128),
        base.with(Addon::Zbc).with(Addon::Xgf128),
    ] {
        public_case(configuration, &mut draws);
    }
}

fn public_case(configuration: Configuration, draws: &mut impl FieldTranscript<F128>) {
    let (_, source, _) = support::program_scheme::program_fixture_under_with_scheme::<WhirBits>(
        Program::CountingLoop,
        6,
        ProgramMode::Public,
        configuration,
    );
    let bytecode = Arc::clone(source.shared_bytecode().bytecode());
    let prepare = |program| {
        let config = MachineConfig {
            program,
            ..MachineConfig::default()
        };
        ProverPreprocessing::<WhirBits>::new(
            Arc::clone(&bytecode),
            source.image(),
            config,
            (),
            source.program().metadata().entry_pc,
        )
        .unwrap()
    };
    let public = prepare(ProgramMode::Public);
    let committed = prepare(ProgramMode::Committed);
    let VerifierProgram::Public(program) = public.verifier().program() else {
        panic!("public preprocessing holds a public program");
    };
    assert!(committed.verifier().program().key().is_some());
    let rows = bytecode.rows();
    let log_k = rows.len().trailing_zeros() as usize;
    assert_eq!(program.rows().len(), rows.len(), "{configuration}");
    let a_bc = draws.challenge_vector(log_k).unwrap();
    let from_public = packed_columns(program.rows(), &a_bc).unwrap();
    let from_key = packed_columns(&committed.statics().rows[..rows.len()], &a_bc).unwrap();
    assert_eq!(from_public, from_key, "{configuration}");

    let points = BytecodeReadPoints::configured(
        configuration,
        &draws.challenge_vector(SHORT_VARIABLES).unwrap(),
        draws
            .challenge_vector(configuration.log_register_count())
            .unwrap(),
        draws.challenge_vector(6).unwrap(),
        draws.challenge_vector(6).unwrap(),
        draws.challenge_vector(6).unwrap(),
    )
    .unwrap();
    let c = BytecodeReadAddressChallenges::from_transcript_values(std::iter::from_fn(|| {
        Some(draws.challenge().unwrap())
    }))
    .unwrap();
    let consumers = BytecodeConsumer::present(configuration, FamilyOccupancy::EMPTY)
        .into_iter()
        .map(|(_, claim)| (claim, draws.challenge().unwrap()))
        .collect::<Vec<_>>();
    let weights =
        BytecodeWeights::configured(configuration, bytecode.extent(), &points, &c, consumers)
            .unwrap();
    let mut dense = [F128::zero(); 5];
    for (k, row) in rows.iter().enumerate() {
        let pc = bytecode.pc_at_index(k).unwrap();
        let eq = eq_index(&a_bc, k).unwrap();
        for (sum, value) in dense.iter_mut().zip(weights.row(row, pc).unwrap()) {
            *sum += eq * value;
        }
    }
    let codec =
        Codec::for_configuration(configuration, bytecode.lowest_address(), bytecode.pc_base());
    let h_public = weights.from_columns(&from_public, &codec, &a_bc).unwrap();
    let h_committed = weights.from_columns(&from_key, &codec, &a_bc).unwrap();
    assert_eq!(h_public, h_committed, "{configuration}");
    assert_eq!(h_public, dense, "{configuration}");
}
