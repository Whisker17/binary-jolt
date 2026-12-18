//! Known round messages and openings for the CPU proving stages.

use crate::{support, wire};

#[path = "known_answers/claim_flow.rs"]
mod claim_flow;
#[path = "known_answers/labels.rs"]
mod labels;

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    plane::BinaryJoltWitness,
    prover::{prove, ProverPreprocessing},
    test_programs::{
        asm, program_fixture, program_fixture_under, program_words_fixture_with_facts, Program,
    },
};
use binary_jolt_verifier::{
    program::ProgramMode,
    proof::{inspect, inspect_checked},
    stages::reduce::cycles::ReduceCyclesBatchSumchecks,
    statement::Statement,
    transcript::RecordedTranscript,
    verifier::read_router,
};
use jolt_field::{One, Zero, F128};
use jolt_kernels::ProverInputs;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use sha2::{Digest, Sha256};

/// Binds a batch's round messages and openings, each vector with its length.
#[derive(Default)]
struct Answer(Sha256);

impl Answer {
    fn absorb(&mut self, values: &[F128]) {
        self.0.update((values.len() as u64).to_le_bytes());
        for value in values {
            self.0.update(value.to_raw().to_le_bytes());
        }
    }

    fn hex(self) -> String {
        hex::encode(self.0.finalize())
    }
}

/// Each batch's digest in proof order. Reports every changed batch at once.
fn assert_stages(
    (statement, preprocessing, witness): &(
        Statement,
        ProverPreprocessing<TransparentBits>,
        BinaryJoltWitness,
    ),
    configured_families: usize,
    expected: [(&'static str, &str); 7],
) {
    let backend = BinaryJoltBackend::optimized();
    let (proof, items) =
        wire::capture(|| prove(preprocessing, statement, witness, &backend).unwrap());
    let key = preprocessing.verifier();
    let checked = inspect_checked(&proof, key, statement).unwrap();
    let header = inspect(&proof, key, statement).unwrap();
    let _ = wire::check(&proof, key, statement);
    assert_eq!(header.records().iter().len(), 0);
    let layout = witness.layout();
    assert_eq!(
        layout.configuration().families().count(),
        configured_families
    );
    let router = read_router::<_, RecordedTranscript>(&checked, &header, None, &[]).unwrap();
    assert!(router.products.is_empty());
    let mut router = router;
    let cycles = router.read_cycles(&checked).unwrap().values;
    assert_eq!(cycles.advice, None);
    assert_eq!(cycles.common_inc_link, None);
    let actual = expected.map(|(label, _)| {
        let mut answer = Answer::default();
        for range in wire::ranges(&items, label, "fields") {
            answer.absorb(&wire::values(&proof, range));
        }
        let openings = wire::outputs(&proof, &items, label);
        answer.absorb(&openings);
        match label {
            "router.cycles" => answer.absorb(&[
                cycles.rs1_value,
                cycles.rs2_value,
                cycles.rd_pre_value,
                cycles.imm,
                cycles.fall_through_pc,
                cycles.pc_plus_imm,
                cycles.pc,
                cycles.next_pc,
                cycles.variant_bits,
                cycles.variant,
                cycles.shift_kind,
                cycles.pos_ra_0,
                cycles.pos_ra_1,
                cycles.ram_read_value,
                cycles.access_kind,
                cycles.key_kind,
                cycles.branch,
                cycles.should_branch,
            ]),
            "reduce.cycles" => {
                let tail = ReduceCyclesBatchSumchecks::for_geometry(checked.log_T(), layout)
                    .unwrap()
                    .expand(&openings)
                    .unwrap();
                answer.absorb(&tail.bytecode_read_cycle.chunks);
                answer.absorb(&tail.ram_ra_product.chunks);
                answer.absorb(&tail.chunk_mirror.flips);
            }
            _ => {}
        }
        (label, answer.hex())
    });
    assert_eq!(
        actual.each_ref().map(|(label, hex)| (*label, hex.as_str())),
        expected
    );
}

// keep: (d) every round message and opening of each CPU batch of a committed program
#[test]
fn committed_stages_known_answer() {
    assert_stages(
        &program_fixture(Program::Separating, 6),
        0,
        [
            (
                "spartan.outer",
                "8aad770d61397edba30e4daf55afe1355afc98c3557a3cee095215086705865b",
            ),
            (
                "router.slots",
                "e4b99d1732c8bb735d83820985b2b0b71faa6776bb07351359587fface03634a",
            ),
            (
                "router.cycles",
                "d333779e8b7416777fbf1845a5753d36611997b48618d3ed1a57c1508e7edec5",
            ),
            (
                "memory.read",
                "5269625ac6ebebbbb9c13f16e87ac6c0248f35c20b682eadb6d331b44850961d",
            ),
            (
                "memory.value",
                "fad9b294197d98154f80c0e34f9020ad891c94879150e78b103ba1888e57a334",
            ),
            (
                "memory.bytecode",
                "1a0ac5b528daac3ba2275eccc27aaaad78b541c32e35893b617bad5177c33e8e",
            ),
            (
                "reduce.cycles",
                "b20ae75ad321a6d4e6fa4ccf8f682fa30c4afc660c7c7c4a02990e8d48b8825c",
            ),
        ],
    );
}

// keep: (d) the same batches of a public program whose configured binary families have no records
#[test]
fn public_stages_with_empty_families_known_answer() {
    let program = Program::CountingLoop;
    let mut words = program.words();
    let halt = words.pop().unwrap();
    // Widen RAM and split the bytecode address across two chunks.
    words.extend([asm::addi(0, 0, 0); 56]);
    words.push(halt);
    let configuration = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let (statement, preprocessing, witness, _) =
        program_words_fixture_with_facts(program, 8, words, 3, ProgramMode::Public, configuration);
    assert_stages(
        &(statement, preprocessing, witness),
        2,
        [
            (
                "spartan.outer",
                "b21af8c9ebf81b129620c463fcdf36c82ae11c87c867d3b489e74d270e1b7370",
            ),
            (
                "router.slots",
                "2f059c9947b76f2381cf8af76ee4068fd86350529bdba5f98c89f8268a54b919",
            ),
            (
                "router.cycles",
                "2411d182c4bb148193b12f274732cc0fa09f6def1d89695023fc232552330832",
            ),
            (
                "memory.read",
                "3a28fc77fe2f61895922c24dc0af12f0d36e3f71746b84cb622d42d14a032e61",
            ),
            (
                "memory.value",
                "4e56f60e3ed3cf4672237579ee139aa451fdea10124e9a1d9086552c22b3e4ce",
            ),
            (
                "memory.bytecode",
                "4f91b3916580049078d4f6e1cfa7ffe91ced3bb93dfc147173eb3db7a4cdacf7",
            ),
            (
                "reduce.cycles",
                "659477f3405e4522fc7be9dd98c3e68704eecb3213287c367c0b0a2a4e488449",
            ),
        ],
    );
}

/// The bytecode address member bound at `coordinate` in every round, or at the
/// sampled point, with the entry, next and kappa challenges optionally zero.
struct Binding {
    coordinate: Option<F128>,
    zero: [bool; 3],
    expected: &'static str,
}

// keep: (d) bytecode address messages and openings at field and Boolean points, including Zicclsm
#[test]
fn bytecode_address_bindings_known_answer() {
    let (zero, one) = (Some(F128::zero()), Some(F128::one()));
    let binding = |coordinate, zero, expected| Binding {
        coordinate,
        zero,
        expected,
    };
    assert_bindings(
        6,
        Configuration::RV64I,
        &[
            binding(
                zero,
                [true, false, false],
                "3f73a6fbc790b510159994ad627ac87c2172f50cc08bac6f2afa252ef7a1438d",
            ),
            binding(
                one,
                [false, true, false],
                "3450382a6b240ead584d24e4c950ecc1721f9f29d150b27f976a8aa4f446e6f9",
            ),
            binding(
                zero,
                [false, false, true],
                "d2df2c5d3620accf18ae9eb5c393ede11f324656baa84a797937df8e28dafa72",
            ),
            binding(
                one,
                [true; 3],
                "2f512e570eb0c96ba51d63ab97658cd69a930c01ad6440b1da95e9884357799e",
            ),
            binding(
                None,
                [true, true, false],
                "4eb6e619e15a8ae2a5d786c7dd92d7a14180363b3b745b6d5a9e9ed344280ea2",
            ),
        ],
    );
    assert_bindings(
        8,
        Configuration::RV64I.with(Addon::Zicclsm),
        &[binding(
            None,
            [false; 3],
            "64f963518b6c631fd022cbb3b94b8522e2bf011d3ac335621e0f6e15f8ff11c4",
        )],
    );
}

fn assert_bindings(cycle_variables: u8, configuration: Configuration, bindings: &[Binding]) {
    let (statement, preprocessing, witness) = program_fixture_under(
        Program::Separating,
        cycle_variables,
        ProgramMode::Committed,
        configuration,
    );
    let batches = support::reference_batches(&statement, &preprocessing, &witness);
    let batch = &batches.memory_bytecode;
    let inputs = &batch.inputs;
    let relation = &inputs.batch.bytecode_read_address;
    let claims = &inputs.claims.bytecode_read_address;
    let points = &inputs.points.bytecode_read_address;
    let original = inputs
        .batch
        .draw_challenges(&mut batch.transcript.fork())
        .unwrap()
        .bytecode_read_address;
    let sampled = &batch.output.points.bytecode_read_address.address_claim;
    let backend = BinaryJoltBackend::optimized();
    let mut actual = Vec::new();
    for &Binding {
        coordinate, zero, ..
    } in bindings
    {
        let address = coordinate.map_or_else(|| sampled.clone(), |c| vec![c; relation.rounds()]);
        let mut challenges = original.clone();
        let cells = [
            &mut challenges.entry,
            &mut challenges.next,
            &mut challenges.kappa,
        ];
        for (cell, zero) in cells.into_iter().zip(zero) {
            if zero {
                *cell = F128::zero();
            }
        }
        let mut kernel = backend
            .memory_bytecode
            .bytecode_read_address
            .prepare_with_plane(
                &mut support::proof_state(&preprocessing, &witness),
                support::narrow(&witness).plane_view(),
                ProverInputs {
                    relation,
                    claims,
                    points,
                    challenges: &challenges,
                },
            )
            .unwrap();
        let mut claim = relation.input_claim(claims, &challenges).unwrap();
        let mut answer = Answer::default();
        let mut bind = None;
        for (round, &coordinate) in address.iter().enumerate() {
            let message = kernel.prove_round(bind, round, claim).unwrap();
            answer.absorb(message.coefficients());
            claim = message.evaluate(coordinate);
            bind = Some(coordinate);
        }
        kernel.finish_rounds(bind.unwrap()).unwrap();
        let output = kernel.output_claims(claims).unwrap();
        let output_points = relation.derive_opening_points(&address, points).unwrap();
        assert_eq!(
            relation
                .expected_output(points, &output, &output_points, &challenges)
                .unwrap(),
            claim,
            "{configuration} coordinate={coordinate:?} zero={zero:?} terminal equation",
        );
        answer.absorb(&[output.address_claim]);
        answer.absorb(&output.columns);
        actual.push(answer.hex());
    }
    let expected: Vec<_> = bindings.iter().map(|binding| binding.expected).collect();
    assert_eq!(actual, expected, "{configuration} t={cycle_variables}");
}
