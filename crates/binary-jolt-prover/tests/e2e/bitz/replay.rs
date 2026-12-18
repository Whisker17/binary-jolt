//! Proof bytes and transcripts that do not depend on the thread count or the transcript type.
use std::sync::Arc;

use binary_jolt_arith::{integer::MOpcode, Configuration, KeccakCall};
use binary_jolt_prover::{
    backend::BinaryJoltBackend, plane::BinaryJoltWitness, prover::prove_with_transcript,
};
use binary_jolt_transcript::{
    inspect_prover_lane, inspect_verifier_lane, LaneInspection, ScriptedLaneInspection,
};
use binary_jolt_verifier::{
    admission::Admission,
    transcript::{BinaryJoltTranscript, BinaryJoltVerifierTranscript},
    verifier::{replay_bytes, ByteAdmission},
    whir::WhirBits,
};
use jolt_field::F128;
use jolt_transcript::TranscriptEvent;
use rayon::ThreadPoolBuilder;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::{
    fixture::{guest_words, prepare_with_scheme},
    masks::RootSheets,
    support::{
        checked, counts, fixture_admission, guest::multilevel, population::Population, recorded,
        replay, request, roundtrip_with_transcript, Prepared, MODES,
    },
};
use crate::keccak_fixture;

#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    native: Vec<u8>,
    state: LaneInspection,
    events: Vec<TranscriptEvent<F128>>,
}

fn run(threads: usize, prepare: impl Fn() -> Prepared + Sync, multiple: bool) -> Outcome {
    let pool = ThreadPoolBuilder::new().num_threads(threads).build();
    pool.unwrap().install(|| {
        let prepared = prepare();
        let (native, log, transcript) = roundtrip_with_transcript(&prepared);
        let verifier: BinaryJoltVerifierTranscript<'static> = replay(&prepared, &native).unwrap();
        assert_eq!(transcript.state(), inspect_verifier_lane(&verifier));
        let (query, _) = *transcript.script().integer_query.get().unwrap();
        let position = |label| {
            let items = log.iter().filter(|item| item.label == label);
            let payload = items.flat_map(|item| native[item.range.clone()].iter().copied());
            let payload = TranscriptEvent::Absorb(payload.collect());
            let events = transcript.events().iter().enumerate();
            let positions: Vec<_> = events
                .filter_map(|(at, event)| (*event == payload).then_some(at))
                .collect();
            let [at] = positions.as_slice() else {
                panic!("expected exactly one {label} message")
            };
            *at
        };
        let partials = position("bitz.partial");
        assert!(query <= partials && partials < position("bitz.leaves"));
        assert_eq!(
            log.iter().any(|item| item.label == "bitz.auxiliary"),
            multiple
        );
        if multiple {
            assert!((query..partials).contains(&position("bitz.auxiliary")));
        }
        if threads == 4 {
            let (plain, plain_transcript) = prove_with_transcript::<_, BinaryJoltTranscript>(
                &prepared.preprocessing,
                &prepared.statement,
                &prepared.witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap();
            assert_eq!(plain, native);
            assert_eq!(inspect_prover_lane(&plain_transcript), transcript.state());
        } else if prepared.witness.layout().configuration().xkeccak() {
            let checked = checked(&prepared, &native);
            assert_ne!(checked.families().keccak_ports().len(), 0);
            let counts = counts(&prepared, &native);
            assert_eq!(counts[MOpcode::MULW as usize], 1);
            assert_eq!(counts.iter().sum::<u64>(), 1);
            RootSheets::default().readback(&prepared, &native);
        }
        Outcome {
            native,
            state: transcript.state(),
            events: transcript.events().to_vec(),
        }
    })
}

fn integer_masks(xkeccak: bool) -> impl Iterator<Item = Configuration> {
    let masks = Configuration::ALL.into_iter();
    masks.filter(move |mask| mask.m() && mask.xkeccak() == xkeccak)
}

#[test]
fn every_non_keccak_mask_replays_identically_with_one_and_four_threads() {
    for configuration in integer_masks(false) {
        for mode in MODES {
            let admission = fixture_admission(configuration, mode);
            let prepare = || prepare_with_scheme(configuration, mode, (), &admission);
            assert_eq!(run(1, prepare, false), run(4, prepare, false));
        }
    }
}

#[test]
fn every_keccak_mask_replays_identically_with_one_and_four_threads() {
    for configuration in integer_masks(true) {
        for mode in MODES {
            let prepare = || Population::new(configuration, mode).prepare();
            assert_eq!(run(1, prepare, false), run(4, prepare, false));
        }
    }
}

#[test]
fn multilevel_transcripts_bind_terminal_partials_once_in_both_modes() {
    for mode in MODES {
        let prepare = || multilevel(mode);
        assert_eq!(run(1, prepare, true), run(4, prepare, true));
    }
}

#[test]
fn m_free_keccak_proofs_make_no_integer_query() {
    let masks = Configuration::ALL.into_iter();
    for configuration in masks.filter(|mask| !mask.m() && mask.xkeccak()) {
        let idle = build_elf64(&guest_words(Configuration::RV64I), &[], StrtabOrder::GnuLd);
        let populated = keccak_fixture::literal_guest(configuration, KeccakCall::KeccakF);
        for mode in MODES {
            for elf in [&idle, &populated] {
                let source = keccak_fixture::prepare_with_scheme::<WhirBits>(
                    elf,
                    configuration,
                    mode,
                    &[],
                    None,
                    (),
                    &Admission::fixture::<WhirBits>(configuration, mode),
                );
                let witness = if source.ports.is_empty() {
                    BinaryJoltWitness::from_bits(
                        source.witness.layout().clone(),
                        source.preprocessing.shared_bytecode().clone(),
                        Arc::clone(source.witness.bits()),
                        source.witness.initial_ram().to_vec(),
                        source.witness.final_pc(),
                    )
                    .unwrap()
                } else {
                    source.replay_ports(&source.ports).unwrap()
                };
                let prepared = Prepared {
                    preprocessing: source.preprocessing,
                    statement: source.statement,
                    witness,
                };
                assert!(prepared.witness.integer_records().is_none());
                let (proof, _, transcript) = recorded(&prepared);
                assert!(checked(&prepared, &proof)
                    .families()
                    .integer_placement()
                    .is_none());
                assert!(transcript.script().integer_query.get().is_none());
                assert!(!transcript.draws().iter().any(|draw| draw
                    .caller
                    .file()
                    .contains("/bitz/exponent/")
                    || draw.caller.file().contains("/bitz/auxiliary/")));
                let verifier: BinaryJoltVerifierTranscript<'static> =
                    replay_bytes(request(&prepared, &proof, ByteAdmission::Execution)).unwrap();
                assert_eq!(transcript.state(), inspect_verifier_lane(&verifier));
            }
        }
    }
}
