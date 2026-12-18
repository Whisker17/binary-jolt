//! Keccak mutations in a mixed proof reach their relation after the integer prelude.
use binary_jolt_arith::Configuration;
use binary_jolt_keccak::{
    event_schedule_with_ticks, Action, Error, Phase, VerifierError as KeccakError,
};
use binary_jolt_transcript::{schedule::Item, RegrindingTranscript};
use binary_jolt_verifier::{
    bitz::{exponent::BitzError, front::FrontError},
    chains::Chains,
    error::BinaryJoltVerifierError,
    program::ProgramMode,
    transcript::BinaryJoltVerifierTranscript,
};
use jolt_verifier::VerifierError;

use super::support::{checked, population::Population, replay, roundtrip};

#[derive(Clone, Copy, Debug)]
enum Corruption {
    Boundary,
    HostedRecord,
    NativeMessage,
}

impl Corruption {
    fn mutate(
        self,
        proof: &mut [u8],
        log: &[Item],
        chains: Chains<'_>,
        partitions: usize,
        mode: ProgramMode,
    ) {
        match self {
            Self::Boundary => {
                // Moving both halves by one changes their interpolation by one at every t.
                let mut split = log.iter().filter(|item| item.label == "keccak.split");
                for _ in 0..=partitions {
                    proof[split.next().unwrap().range.start] ^= 1;
                }
            }
            Self::HostedRecord => {
                let columns = usize::from(mode == ProgramMode::Committed) * 256;
                let record = log
                    .iter()
                    .filter(|item| item.label == "memory.bytecode" && item.kind == "output")
                    .nth(1 + columns)
                    .unwrap();
                proof[record.range.start] ^= 1;
            }
            Self::NativeMessage => {
                let index = event_schedule_with_ticks(
                    chains.keccak_shape().unwrap(),
                    chains.ticked_keccak(),
                )
                .unwrap()
                .into_iter()
                .filter_map(|event| match event.action {
                    Action::Observe { message }
                        if !matches!(
                            event.phase,
                            Phase::NativeLabel | Phase::NativeShape | Phase::OutputLanes
                        ) =>
                    {
                        Some((event.phase, message))
                    }
                    _ => None,
                })
                .position(|(phase, message)| matches!(phase, Phase::Product { .. }) && message == 0)
                .unwrap();
                let at = log
                    .iter()
                    .skip_while(|item| item.label != "keccak.output_flags")
                    .filter(|item| matches!(item.label, "computed" | "round"))
                    .flat_map(|item| item.range.clone().step_by(16))
                    .nth(index)
                    .unwrap();
                proof[at] ^= 1;
            }
        }
    }

    fn assert_relation(self, error: &BinaryJoltVerifierError) {
        let matched = match self {
            Self::Boundary => matches!(error,
                BinaryJoltVerifierError::Verifier(
                        VerifierError::StageClaimSumcheckFailed { stage, reason }
                    ) if stage == "reduce.families:Keccak" && reason == "Keccak boundary split"
            ),
            Self::NativeMessage => matches!(
                error,
                BinaryJoltVerifierError::Integer(FrontError::Exponent(BitzError::Keccak(
                    Error::Verify(KeccakError::KeccakProduct)
                )))
            ),
            Self::HostedRecord => {
                let batch = "memory.bytecode";
                assert!(
                    matches!(error, BinaryJoltVerifierError::Batch { batch: actual, source }
                    if *actual == batch && matches!(source.as_ref(),
                        BinaryJoltVerifierError::TerminalMismatch { batch: rejected }
                            if *rejected == batch)),
                    "{self:?}: {error:?}"
                );
                return;
            }
        };
        assert!(matched, "{self:?}: {error:?}");
    }
}

fn check(mode: ProgramMode) {
    let prepared = Population::new(Configuration::ALL_ON, mode).prepare();
    let (native, log) = roundtrip(&prepared);
    let checked = checked(&prepared, &native);
    assert!(checked.prepared_integer().unwrap().plan().is_some());
    let _: BinaryJoltVerifierTranscript<'static> = replay(&prepared, &native).unwrap();
    let _: RegrindingTranscript = replay(&prepared, &native).unwrap();
    let ports = checked.families().keccak_ports().len();
    for corruption in [
        Corruption::Boundary,
        Corruption::HostedRecord,
        Corruption::NativeMessage,
    ] {
        let chains = checked.chains().unwrap();
        assert!(chains.has_shared_ticks());
        let mut changed = native.clone();
        corruption.mutate(&mut changed, &log, chains, ports, mode);
        let production = replay::<BinaryJoltVerifierTranscript<'static>>(&prepared, &changed)
            .err()
            .unwrap();
        if matches!(corruption, Corruption::Boundary) {
            corruption.assert_relation(&production);
        }
        // Regrinding changes only nonce searches. The untouched integer prelude must still
        // pass before these Keccak algebraic checks run.
        let error = replay::<RegrindingTranscript>(&prepared, &changed)
            .err()
            .unwrap();
        corruption.assert_relation(&error);
    }
}

#[test]
fn keccak_mutations_reach_their_relations_public() {
    check(ProgramMode::Public);
}

#[test]
fn keccak_mutations_reach_their_relations_committed() {
    check(ProgramMode::Committed);
}
