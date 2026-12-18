//! Live duplex work of a complete committed-program proof, against the Python
//! transcript-count model and the recorded squeeze phases.

use std::{
    collections::HashSet,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    plane::BinaryJoltWitness,
    prover::{prove, prove_with_transcript, ProverPreprocessing},
};
use binary_jolt_transcript::{
    inspect_prover_lane_work, trace_permutations, ScriptedLaneInspection, LANE_RATE_BYTES,
};
use binary_jolt_verifier::{
    program::ProgramMode,
    proof::stream::ProofReads,
    statement::Statement,
    test_utils::transcript_inventory::DuplexEventInventory,
    transcript::{recorded_fixture, RecordedTranscript},
    verifier::{replay_bytes, verify, ByteAdmission, Single, VerifyRequest},
    whir::WhirBits,
};
use jolt_field::F128;
use jolt_transcript::{record_digest_work, FieldTranscript, Transcript, TranscriptEvent};

use crate::support::{self, Program};

fn committed_counting_loop() -> (ProverPreprocessing<WhirBits>, Statement, BinaryJoltWitness) {
    let (statement, source, witness) = support::program_fixture(Program::CountingLoop, 6);
    let preprocessing = crate::prepare::preprocessing_in(&source, ProgramMode::Committed);
    (preprocessing, statement, witness)
}

/// The bytes a transcript event absorbs or squeezes, and whether it absorbs.
fn effect(event: &TranscriptEvent<F128>) -> (bool, usize) {
    match event {
        TranscriptEvent::Absorb(bytes) => (true, bytes.len()),
        TranscriptEvent::Squeeze(bytes) => (false, *bytes),
        TranscriptEvent::Challenges(values) => (false, 16 * values.len()),
    }
}

/// First and last events of each maximal nonempty squeeze run between nonempty absorbs.
fn squeeze_runs(events: &[TranscriptEvent<F128>]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut after_absorb = true;
    for (index, event) in events.iter().enumerate() {
        match effect(event) {
            (_, 0) => {}
            (true, _) => after_absorb = true,
            (false, _) if after_absorb => {
                runs.push((index, index));
                after_absorb = false;
            }
            (false, _) => runs.last_mut().unwrap().1 = index,
        }
    }
    runs
}

/// `Sponge.calls` of the Python model after the initial absorb and after each event.
fn python_counts(initialization: usize, events: &[TranscriptEvent<F128>]) -> Vec<u64> {
    let mut python = Command::new("python3")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args([
            "-c",
            r"
import sys
from scripts.binary_jolt_transcript_counts import Sponge
sp = Sponge()
for line in sys.stdin:
    op, size = line.split()
    getattr(sp, op)(int(size))
    print(sp.calls)
",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = python.stdin.take().unwrap();
    writeln!(input, "absorb {initialization}").unwrap();
    for event in events {
        let (absorbs, bytes) = effect(event);
        let operation = if absorbs { "absorb" } else { "squeeze" };
        writeln!(input, "{operation} {bytes}").unwrap();
    }
    drop(input);
    let output = python.wait_with_output().unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| line.parse().unwrap())
        .collect()
}

fn measured_inventory(
    transcript: &RecordedTranscript,
    events: &[TranscriptEvent<F128>],
) -> Option<DuplexEventInventory> {
    let lane = inspect_prover_lane_work(transcript.inner());
    let inventory = DuplexEventInventory::from_events(events).unwrap();
    let initialization = transcript.initialization_bytes()?;
    let fields = events
        .iter()
        .enumerate()
        .filter_map(|(index, event)| match event {
            TranscriptEvent::Challenges(values) => Some((index, values.len())),
            _ => None,
        });
    (lane.initializations == 1
        && lane.squeezed_bytes == inventory.squeeze_bytes as u64
        && lane.absorbed_bytes == (inventory.absorb_bytes + initialization) as u64
        && fields.eq(transcript
            .draws()
            .iter()
            .map(|draw| (draw.event, draw.fields))))
    .then_some(inventory)
}

// keep: (c) empty calls do not separate adjacent squeeze operations
#[test]
fn adjacent_draws_merge_and_empty_calls_have_no_phase_boundary() {
    let mut transcript = recorded_fixture(b"c3-execution");
    let _: Vec<F128> = transcript.challenge_vector(0).unwrap();
    let _: F128 = transcript.challenge().unwrap();
    transcript.append(&[0_u8; 0]);
    let _: Vec<F128> = transcript.challenge_vector(9).unwrap();
    transcript.append(&[0_u8; 8]);
    let _: F128 = transcript.challenge().unwrap();
    transcript.check_public_grind(0, None).unwrap();
    let observed = measured_inventory(&transcript, transcript.events()).unwrap();
    assert_eq!(
        transcript
            .draws()
            .iter()
            .filter(|draw| draw.fields == 0)
            .count(),
        1
    );
    assert_eq!(
        transcript
            .grinds()
            .iter()
            .filter(|site| site.bits == 0)
            .count(),
        1
    );
    assert_eq!(observed.phases.len(), 2);
    assert_eq!(observed.phases[0].field_draws, 10);
    assert_eq!(
        observed.phases[0].squeeze_bytes.div_ceil(LANE_RATE_BYTES),
        2
    );
    assert_eq!(observed.phases[1].field_draws, 1);
    assert_eq!(squeeze_runs(transcript.events()).len(), 2);
}

// keep: (c) the native sponge counters detect missing recorded effects
#[test]
fn native_initialization_and_actual_log_must_agree() {
    let mut transcript = recorded_fixture(b"c3-execution-rejection");
    let _: F128 = transcript.challenge().unwrap();
    assert!(transcript.initialization_bytes().unwrap() >= 32);
    assert!(measured_inventory(&transcript, transcript.events()).is_some());
    let mut no_draw = recorded_fixture(b"c3-missing-absorb");
    no_draw.append(&[0_u8; 8]);
    assert!(measured_inventory(&no_draw, &[]).is_none());
    assert!(measured_inventory(&transcript, &[]).is_none());
}

/// Digest separation AC2: `trace_permutations` fails unless every permutation of every
/// live duplex, clone and grinding candidate keeps lanes `16..25` of its instance's
/// preceding output.
// keep: (e) no production permutation overwrites the duplex capacity
#[test]
fn proof_and_verification_keep_every_duplex_capacity_suffix() {
    let (nonce_count, summary) = trace_permutations(|| {
        let (preprocessing, statement, witness) = committed_counting_loop();
        let proof = prove(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        let reads = ProofReads::capture(|| {
            verify(VerifyRequest::bytes(
                preprocessing.verifier(),
                &statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
        })
        .unwrap();
        reads.nonce_offsets().count()
    })
    .unwrap();
    assert!(summary.permutations > 0);
    assert!(summary.forks > 0);
    if nonce_count > 0 {
        assert!(summary.candidates > 0);
    }
}

/// AC4 measures native verification directly; prefix replay isolates each planner
/// squeeze phase without counting the prover's grinding clones as live work.
// keep: (c) measured permutations equal the Python model and the recorded phases
#[test]
fn transcript_planner_counts_match_complete_cpu_proof() {
    let ((preprocessing, statement, witness), setup_digests) =
        record_digest_work(committed_counting_loop).unwrap();
    let ((proof, prover), prover_trace) = trace_permutations(|| {
        prove_with_transcript::<WhirBits, RecordedTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    })
    .unwrap();
    let ((verifier, digests), verifier_trace) = trace_permutations(|| {
        record_digest_work(|| {
            replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
                preprocessing.verifier(),
                &statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .unwrap()
        })
        .unwrap()
    })
    .unwrap();
    let events = verifier.events();
    assert_eq!(prover.events(), events);
    assert_eq!(prover.state(), verifier.state());

    // The sponge's own counters detect an effect that the recorder missed.
    let lane = inspect_prover_lane_work(verifier.inner());
    assert_eq!(lane, inspect_prover_lane_work(prover.inner()));
    let inventory = measured_inventory(&verifier, events).unwrap();
    let initialization = verifier.initialization_bytes().unwrap();
    assert_eq!(
        prover.initialization_bytes(),
        verifier.initialization_bytes()
    );
    assert!(measured_inventory(&prover, prover.events()).is_some());
    let static_calls: u64 = digests
        .public_static_transcripts
        .iter()
        .map(|work| work.permutations)
        .sum();
    assert_eq!(
        verifier_trace.permutations,
        lane.permutations + static_calls
    );
    assert!(prover_trace.permutations >= lane.permutations);

    let predicted = python_counts(initialization, events);
    assert_eq!(predicted.len(), events.len() + 1);
    assert_eq!(predicted.last(), Some(&lane.permutations));
    let runs = squeeze_runs(events);
    assert_eq!(runs.len(), inventory.phases.len());
    for (&(first, last), phase) in runs.iter().zip(&inventory.phases) {
        let [before, after] = [first, last + 1].map(|event| {
            let (_, trace) = trace_permutations(|| verifier.inner_at(event)).unwrap();
            assert_eq!(trace.permutations, predicted[event]);
            trace.permutations
        });
        assert_eq!(
            after - before,
            phase.squeeze_bytes.div_ceil(LANE_RATE_BYTES) as u64
        );
    }
    // A nonce check squeezes one word, which starts a phase right after its nonce.
    let mut nonce_phases = HashSet::new();
    assert_eq!(prover.grinds().len(), verifier.grinds().len());
    for (sent, site) in prover.grinds().iter().zip(verifier.grinds()) {
        // Proving and verification record different caller locations for the same grind.
        assert_eq!(
            (sent.event, sent.bits, sent.nonce),
            (site.event, site.bits, site.nonce)
        );
        if site.bits == 0 {
            assert_eq!(site.nonce, None);
            continue;
        }
        assert_eq!(
            events[site.event],
            TranscriptEvent::Absorb(site.nonce.unwrap().to_le_bytes().to_vec())
        );
        assert_eq!(events[site.event + 1], TranscriptEvent::Squeeze(8));
        assert!(nonce_phases.insert(site.event + 1));
        assert!(runs.iter().any(|&(first, _)| first == site.event + 1));
    }
    for work in [&setup_digests, &digests] {
        assert_eq!(work.unfinished_hashes, 0);
        assert_eq!(work.imported_hashes, 0);
        let padded_blocks: u64 = work.input_lengths.iter().map(|bytes| 1 + bytes / 136).sum();
        assert_eq!(padded_blocks, work.permutations);
    }
}
