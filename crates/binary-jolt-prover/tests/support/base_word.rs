use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_verifier::points::WordLift;
use jolt_field::F128;
use jolt_poly::Polynomial;

pub(super) enum BaseWord {
    RamReadValue,
}

pub(super) fn base_word_with_lift(
    witness: &BinaryJoltWitness,
    lift: &WordLift<F128>,
    word: BaseWord,
) -> Polynomial<F128> {
    Polynomial::new(
        (0..witness.cycle_count())
            .map(|cycle| {
                let words = witness.cycle_words(cycle).unwrap();
                lift.evaluate(match word {
                    BaseWord::RamReadValue => words.ram_read_value,
                })
            })
            .collect(),
    )
}
