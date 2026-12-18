use super::*;

pub fn program_fixture_under_with_scheme<
    S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>,
>(
    program: Program,
    log_T: u8,
    mode: ProgramMode,
    configuration: Configuration,
) -> (Statement, ProverPreprocessing<S>, BinaryJoltWitness) {
    let (statement, preprocessing, witness, _) = super::program_words_fixture_with_facts::<S>(
        program,
        log_T,
        program.words(),
        3,
        mode,
        configuration,
    );
    (statement, preprocessing, witness)
}
