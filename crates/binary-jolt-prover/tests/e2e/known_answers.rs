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
                "fb898fde529ed33e9d26169ed262847ea08b038d9f7551eaa6098e86b143501b",
            ),
            (
                "router.slots",
                "5e380ad9b56639febe469dd02593e30e095be574cde0d023ccd8545d1a3e058f",
            ),
            (
                "router.cycles",
                "006a098054b80f4720c7eb3637b3d867b2fd109b58b3e8727da7405878b5a2fe",
            ),
            (
                "memory.read",
                "97a2b82ad85d112995d5bef1e6fc17e1371db8e358aae9d439e891e2032672ac",
            ),
            (
                "memory.value",
                "97219be4ae137d3bc8839072a6125bc9cfc14408f7a77ab7bdd2a4579b9a1d05",
            ),
            (
                "memory.bytecode",
                "f27f74f613490365218c2386fc241b342f508c7e7fc03716a62afe386d56b493",
            ),
            (
                "reduce.cycles",
                "b09dc683540fbd1b86d7e96f1dd3fdcbbfb69e7de40149acacaaf383996a69ef",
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
                "f83dcb0eeb28d2b0db4f5129ff1476d690a31043f6fa71f3fa1913adeaa3949b",
            ),
            (
                "router.slots",
                "db8ecc2ea0dfde927c91c3d597c264ec7f5967727ede6caeb634e1c7df89cdbf",
            ),
            (
                "router.cycles",
                "d1065c7eccbabe00df1eec16cd83cc851f659ad64101f57b8f39e67d80980b0e",
            ),
            (
                "memory.read",
                "8dc7780b81be85a86364e381eadde9dd182849d65cf28d50224331570a86e2d2",
            ),
            (
                "memory.value",
                "638e66e9aef551d6f6620d8c0558291d2a4b61c159098cb80975c4291fe1fec9",
            ),
            (
                "memory.bytecode",
                "c5c02d59815edf0d3d5905e93044e0d27753b12de3a56cc8137a95d622906ac1",
            ),
            (
                "reduce.cycles",
                "d7c58af3a64fe4651980d19fc08169cad01b28cef2823f7f5932184d2bdca23b",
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
                "5dc245ed53eb3fe560c21722f4f2ba9ea3bc156d2a4e4e1ed17d6035c8fd8d40",
            ),
            binding(
                one,
                [false, true, false],
                "f37a52f4c37e86a25a391d727eeb511c13128a6b5b767f367d7d92f6de978b97",
            ),
            binding(
                zero,
                [false, false, true],
                "0b487cc652351ff79fb513cab5124b98d5f7f53795ac6d42d85831bb4d945357",
            ),
            binding(
                one,
                [true; 3],
                "b16d0cbe3e8283fc0d23488699b8ed6545592a7e25517329cc7a9c33bce9f5fa",
            ),
            binding(
                None,
                [true, true, false],
                "7fa35ab3a3e18d244bd6567a3ef9c80bed5165f1866a95a79135ce701f15fa0b",
            ),
        ],
    );
    assert_bindings(
        8,
        Configuration::RV64I.with(Addon::Zicclsm),
        &[binding(
            None,
            [false; 3],
            "20d400067f1c264b36ff48814554d76fbcda8dc73f626f6f77ecba5ab4789927",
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
