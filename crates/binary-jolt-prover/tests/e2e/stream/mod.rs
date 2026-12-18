//! Authentication of every transmitted byte, one matrix cell per proof grammar.

mod encoding;
mod framing;
use framing::{framing_faults, Emitted};
mod transparent;

use crate::{
    execute,
    matrix::{run_id, MatrixCell, StreamShape, Workload},
    prepare::{self, SingleFixture},
    stream_checks,
    support::RecordedTranscriptExt,
    wire,
};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    prover::{prove_with_transcript, ProverPreprocessing},
};
use binary_jolt_transcript::prepare_public_grind;
use binary_jolt_verifier::{
    advice::AdvicePolicy,
    commitment::BitsGeometry,
    error::ProofDecodeError,
    format::FormatError,
    proof::{inspect, inspect_checked, stream::ReadSection},
    transcript::RecordedTranscript,
    verifier::{read_router, verify, ByteAdmission, Single, VerifyRequest},
    whir::{
        join_schedule::Selection,
        params::{Schedule, TraceContext, TraceOpening},
        test_utils::SelectedWhirBits,
    },
};
use jolt_transcript::{Encoding, TranscriptEvent};

macro_rules! stream_cells {
    ($($id:ident),* $(,)?) => {
        /// Cells with their own test, so nextest runs the grammars in parallel.
        pub const CELLS: &[&str] = &[$(stringify!($id)),*];
        $(
            // keep: (e) the verifier authenticates every range this grammar transmits
            #[test]
            fn $id() {
                run_id(stringify!($id));
            }
        )*
    };
}

stream_cells! {
    stream_joined_whir,
    stream_two_whir_recursions,
    stream_public_whir,
    stream_integer,
    stream_bigint,
    stream_mixed_integer_bigint,
    stream_advised_single,
    stream_shared_ticks,
    stream_straddle_load,
    stream_straddle_store,
    stream_straddle_both,
}

pub fn run_flips(cell: &MatrixCell, shape: StreamShape) {
    let fixture = prepare::prepare_single(cell);
    match shape {
        StreamShape::JoinedWhir => return run_committed::<true>(&fixture),
        StreamShape::TwoWhirRecursions => return run_committed::<false>(&fixture),
        StreamShape::Plain | StreamShape::MixedIntegerBigint | StreamShape::SharedTicks => {}
    }
    let (bytes, items) = execute::run_in_pool(4, || {
        wire::capture(|| execute::prove_in_current_pool(&fixture))
    });
    let emitted = Emitted {
        verifier: fixture.preprocessing.verifier(),
        statement: &fixture.statement,
        policy: if fixture.advice.is_some() {
            AdvicePolicy::Require
        } else {
            AdvicePolicy::Forbid
        },
        bytes,
        items,
    };
    match cell.workload {
        Workload::BinaryConfigured if cell.configuration.m() => {
            assert_eq!(emitted.bytes[8], 3);
            verify(VerifyRequest::bytes(
                emitted.verifier,
                emitted.statement,
                &emitted.bytes,
                ByteAdmission::Integer,
                Single::default(),
            ))
            .unwrap();
            for kind in [5, 6] {
                let mut wrong = emitted.bytes.clone();
                wrong[8] = kind;
                assert_eq!(
                    framing::proof_decode_error(emitted.verify(&wrong)),
                    Err(ProofDecodeError::Format(FormatError::DisallowedKind(kind)))
                );
            }
        }
        Workload::BinaryConfigured => assert_eq!(emitted.bytes[8], 2),
        Workload::Bigint { .. } if !cell.configuration.m() => assert_eq!(emitted.bytes[8], 4),
        Workload::AdvisedSingleGuest { .. } => assert_eq!(emitted.bytes[8], 7),
        _ => {}
    }
    if shape == StreamShape::MixedIntegerBigint {
        let header = inspect(&emitted.bytes, emitted.verifier, emitted.statement).unwrap();
        let counts = header.counts().unwrap();
        assert_eq!(counts.counts[0], 1);
        assert_eq!(counts.integer_counts[MOpcode::MUL as usize], 1);
    }
    if shape == StreamShape::SharedTicks {
        let checked = inspect_checked(&emitted.bytes, emitted.verifier, emitted.statement).unwrap();
        assert!(checked.chains().unwrap().has_shared_ticks());
    }
    if let Workload::Straddles { load, store } = cell.workload {
        check_straddle_counts(&fixture, &emitted.bytes, [load, store]);
    }
    emitted.check_flips();
}

/// Each live count is absorbed once and sent once, then reused by LinkCount.
fn check_straddle_counts(fixture: &SingleFixture, bytes: &[u8], live: [bool; 2]) {
    let (replayed, recorded) = prove_with_transcript::<_, RecordedTranscript>(
        &fixture.preprocessing,
        &fixture.statement,
        &fixture.witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    assert_eq!(replayed, bytes);
    let verifier = fixture.preprocessing.verifier();
    let header = inspect(bytes, verifier, &fixture.statement).unwrap();
    let checked = inspect_checked(bytes, verifier, &fixture.statement).unwrap();
    let values = read_router::<_, RecordedTranscript>(&checked, &header, None, &[])
        .unwrap()
        .read_cycles(&checked)
        .unwrap()
        .values;
    for (family, live) in values.straddle.unwrap().families.into_iter().zip(live) {
        assert_eq!(family.is_some(), live);
        let Some(family) = family else { continue };
        assert_ne!(family.count, family.weight);
        let encoded = family.count.encode().as_ref().to_vec();
        let absorbed = recorded
            .events()
            .iter()
            .filter(|event| matches!(event, TranscriptEvent::Absorb(bytes) if *bytes == encoded));
        assert_eq!(absorbed.count(), 1);
        let sent = bytes.windows(encoded.len()).filter(|at| *at == encoded);
        assert_eq!(sent.count(), 1);
    }
}

fn run_committed<const JOIN: bool>(fixture: &SingleFixture) {
    let source = &fixture.preprocessing;
    let preprocessing = ProverPreprocessing::<SelectedWhirBits<JOIN>>::new(
        source.shared_bytecode().bytecode().clone(),
        source.image(),
        source.verifier().config(),
        (),
        source.program().metadata().entry_pc,
    )
    .unwrap();
    let ((bytes, recorded), items) = wire::capture(|| {
        prove_with_transcript::<_, RecordedTranscript>(
            &preprocessing,
            &fixture.statement,
            &fixture.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    // Both grammars start directly with the bridge. Each visited level sends one leaf hint.
    assert_eq!(recorded.label_count(b"binary-jolt/whir-join/v3"), 0);
    let geometry = BitsGeometry {
        log_rows: fixture.witness.trace_exponent().unwrap().get().into(),
    };
    let statics = preprocessing.program().metadata().geometry;
    let parameters = preprocessing.registered_parameters().unwrap();
    let selection = SelectedWhirBits::<JOIN>::selection(geometry, statics, parameters).unwrap();
    let hints = match (JOIN, selection) {
        (true, Selection::Join(join)) => {
            join.trace_count + join.static_count + join.tail.levels().len()
        }
        (false, Selection::TwoRecursions) => {
            let opening = TraceOpening::Committed { statics };
            let trace = TraceContext::for_opening(geometry, parameters, opening).unwrap();
            trace.into_schedule().levels().len()
                + Schedule::static_opening(statics).unwrap().levels().len()
        }
        _ => panic!("unexpected committed WHIR grammar"),
    };
    let leaves = items.iter().filter(|item| item.label == "whir.leaves");
    assert_eq!(leaves.count(), hints);
    let emitted = Emitted {
        verifier: preprocessing.verifier(),
        statement: &fixture.statement,
        policy: AdvicePolicy::Forbid,
        bytes,
        items,
    };
    let reads = emitted.check_reads();

    // A second solution of the terminal WHIR grind also authenticates this prefix.
    let mut bytes = emitted.bytes.clone();
    let (section, at, bits) = reads.nonce_sites().last().unwrap();
    assert_eq!(section, ReadSection::MainOpening);
    assert_eq!(at + 8, bytes.len());
    let terminal = recorded.grinds().last().unwrap();
    assert_eq!(terminal.bits, u32::from(bits.get()));
    let grind = prepare_public_grind(&recorded.inner_at(terminal.event)).unwrap();
    let valid = |nonce| {
        nonce < bits.nonce_bound()
            && grind.check_word(nonce).trailing_zeros() >= u32::from(bits.get())
    };
    let nonce = u64::from_le_bytes(bytes[at..].try_into().unwrap());
    assert!(valid(nonce));
    for bit in 0..64 {
        let changed = nonce ^ (1 << bit);
        bytes[at..].copy_from_slice(&changed.to_le_bytes());
        let accepted = emitted.verify(&bytes).is_ok();
        assert_eq!(accepted, valid(changed), "nonce bit {bit}");
    }
    bytes[at..].copy_from_slice(&nonce.to_le_bytes());
    let offsets = stream_checks::endpoint_offsets(&emitted.items)
        .chain(stream_checks::blind_offsets(bytes.len()));
    for offset in offsets {
        let mask = if offset < at {
            1
        } else {
            (0..8)
                .map(|bit| 1u8 << bit)
                .find(|&mask| !valid(nonce ^ (u64::from(mask) << (8 * (offset - at)))))
                .unwrap()
        };
        stream_checks::flip(&mut bytes, offset, mask, &|wire| emitted.verify(wire));
    }
}
