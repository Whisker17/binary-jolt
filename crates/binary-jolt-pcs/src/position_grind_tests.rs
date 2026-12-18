#![expect(clippy::unwrap_used, reason = "tests use admitted opening fixtures")]

use super::{GrindSite, OpeningSearch};
use crate::backend::PcsExecutionError;
use crate::commit::{commit_with_schedule, ProverState};
use crate::open::open;
use binary_jolt_kernels::oracle::{grinding_search, OracleGrindError};
use binary_jolt_transcript::{
    inspect_prover_lane, PreparedPow, ScriptedLaneInspection, StockKeccakInspection,
};
use binary_jolt_verifier::{
    commitment::{BitsGeometry, BitsOpening},
    grinding::{check, policy::DEFAULT_MAX_BITS, GrindBits},
    transcript::{recorded_fixture, PreparedTranscript, RecordedTranscript},
    whir::{
        error::{WhirError, WhirPhase},
        params::{Queries, Schedule},
    },
};
use jolt_field::F128;
use jolt_transcript::{ProverTranscript, TranscriptEvent};
use std::{ops::Range, sync::Arc};
use thiserror::Error;

const GEOMETRY: BitsGeometry = BitsGeometry { log_rows: 7 };

// keep: (e) grinding rejects unsupported search domains
#[test]
fn oracle_rejects_invalid_search_domains() {
    let stock = || StockKeccakInspection::new(&[0x73; 32]);
    assert!(matches!(
        grinding_search(stock, 0, 0..1),
        Err(OracleGrindError::Difficulty { .. })
    ));
    assert!(matches!(
        grinding_search(stock, 25, Range { start: 2, end: 1 }),
        Err(OracleGrindError::Range { .. })
    ));
    assert!(grinding_search(stock, 25, 0..(1u64 << 32) + 1).is_err());
}

fn commit_fixture(bits: Option<GrindBits>) -> (ProverState, RecordedTranscript) {
    let schedule = Schedule::from_levels(GEOMETRY, &[(5, 3, 4, Queries::All, bits)]).unwrap();
    let mut transcript = recorded_fixture(b"whir-position-search");
    let rows = Arc::from(vec![[0; 4]; 1 << GEOMETRY.log_rows]);
    let (_, state) = commit_with_schedule(GEOMETRY, schedule, &rows, &mut transcript).unwrap();
    (state, transcript)
}

fn opening() -> BitsOpening<'static> {
    const ZERO: F128 = F128::from_raw(0);
    BitsOpening {
        geometry: GEOMETRY,
        row_point: &[ZERO; 7],
        column_point: &[ZERO; 8],
        columns: &[ZERO; 256],
    }
}

#[derive(Debug, Error)]
enum Fault {
    #[error("position search refused")]
    Refused,
    #[error("position search failed")]
    Search,
}

struct Search<F> {
    refuse: bool,
    answer: F,
}

impl<F: FnMut(&PreparedPow) -> Result<Option<u32>, PcsExecutionError<Fault>>> OpeningSearch
    for Search<F>
{
    type Error = Fault;

    fn validate(&self, site: GrindSite) -> Result<(), PcsExecutionError<Fault>> {
        assert_eq!(
            (site.phase, site.level, site.round),
            (WhirPhase::Positions, 0, 0)
        );
        if self.refuse {
            return Err(PcsExecutionError::Backend(Fault::Refused));
        }
        Ok(())
    }

    fn search(
        &mut self,
        _: GrindSite,
        snapshot: &PreparedPow,
    ) -> Result<Option<u32>, PcsExecutionError<Fault>> {
        (self.answer)(snapshot)
    }
}

fn refused_search() -> impl OpeningSearch<Error = Fault> {
    Search {
        refuse: true,
        answer: |_: &PreparedPow| Err(PcsExecutionError::Backend(Fault::Search)),
    }
}

// keep: (d) scheduled positions grinding emits the canonical least nonce and transcript
#[test]
fn opening_search_preserves_the_canonical_position_nonce() {
    let bits = GrindBits::new(4).unwrap();
    let (host, mut host_transcript) = commit_fixture(Some(bits));
    let expected = open(host, &opening(), &mut host_transcript).unwrap();
    let squeeze = host_transcript
        .events()
        .iter()
        .position(|event| matches!(event, TranscriptEvent::Squeeze(8)))
        .unwrap();
    let mut native = host_transcript.inner_at(squeeze - 1);
    let mut verifier = host_transcript.inner_at(squeeze - 1);
    let prepared = native.prepare_pow().unwrap();
    let nonce = native.public_grind(u32::from(bits.get())).unwrap().unwrap();
    let nonce = u32::try_from(nonce).unwrap();
    check(&mut verifier, bits, nonce).unwrap();
    assert_eq!(inspect_prover_lane(&native), inspect_prover_lane(&verifier));
    assert_eq!(
        inspect_prover_lane(&native),
        inspect_prover_lane(&host_transcript.inner_at(squeeze + 1))
    );
    assert_eq!(
        host_transcript.events()[squeeze - 1..=squeeze],
        [
            TranscriptEvent::Absorb(u64::from(nonce).to_le_bytes().to_vec()),
            TranscriptEvent::Squeeze(8),
        ]
    );

    assert!((0..u64::from(nonce))
        .all(|candidate| prepared.check_word(candidate).trailing_zeros() < u32::from(bits.get())));
    let (state, mut transcript) = commit_fixture(Some(bits));
    let mut search = Search {
        refuse: false,
        answer: |snapshot: &PreparedPow| {
            assert_eq!(snapshot, &prepared);
            Ok(Some(nonce))
        },
    };
    let proof = state
        .open_with_positions_search(&opening(), &mut transcript, &mut search)
        .unwrap();
    assert_eq!(proof.levels[0].nonce, Some(nonce));
    assert_eq!(proof, expected);
    assert_eq!(transcript.state(), host_transcript.state());

    let (state, mut transcript) = commit_fixture(None);
    let proof = state
        .open_with_positions_search(&opening(), &mut transcript, &mut refused_search())
        .unwrap();
    assert_eq!(proof.levels[0].nonce, None);
}

// keep: (e) scheduled openings reject failed searches and invalid nonces before absorption
#[test]
fn opening_search_rejects_failures_before_absorbing_the_position_nonce() {
    let bits = GrindBits::new(4).unwrap();
    let (state, mut prefix) = commit_fixture(Some(bits));
    assert!(matches!(
        state.open_with_positions_search(&opening(), &mut prefix, &mut refused_search()),
        Err(PcsExecutionError::Backend(Fault::Refused))
    ));
    let prepared = prefix.prepare_pow().unwrap();
    let invalid = (0..bits.nonce_bound())
        .find(|&nonce| prepared.check_word(nonce).trailing_zeros() < u32::from(bits.get()))
        .unwrap();
    let out_of_range = (bits.nonce_bound()..=u64::from(u32::MAX))
        .find(|&nonce| prepared.check_word(nonce).trailing_zeros() >= u32::from(bits.get()))
        .unwrap();
    for answer in [
        Err(Fault::Search),
        Ok(None),
        Ok(Some(out_of_range)),
        Ok(Some(invalid)),
    ] {
        let backend_failure = answer.is_err();
        let mut answer = Some(answer.map(|nonce| nonce.map(|value| u32::try_from(value).unwrap())));
        let mut search = Search {
            refuse: false,
            answer: |snapshot: &PreparedPow| {
                assert_eq!(snapshot, &prepared);
                answer.take().unwrap().map_err(PcsExecutionError::Backend)
            },
        };
        let (state, mut transcript) = commit_fixture(Some(bits));
        let error = state
            .open_with_positions_search(&opening(), &mut transcript, &mut search)
            .unwrap_err();
        if backend_failure {
            assert!(matches!(error, PcsExecutionError::Backend(Fault::Search)));
        } else {
            assert!(matches!(
                error,
                PcsExecutionError::Protocol(WhirError::PhaseProofOfWork {
                    phase: WhirPhase::Positions,
                    level: 0,
                    round: 0
                })
            ));
        }
        assert!(answer.is_none());
        assert_eq!(transcript.state(), prefix.state());
    }
}

// keep: (c) admitted schedules satisfy the configured grinding bound
#[test]
fn admitted_trace_schedules_respect_the_class_maximum() {
    let admitted =
        |bits: Option<GrindBits>| bits.is_none_or(|bits| u32::from(bits.get()) <= DEFAULT_MAX_BITS);
    for log_rows in 7..=25 {
        let schedule = Schedule::new(BitsGeometry { log_rows }).unwrap();
        assert!(admitted(schedule.parameters().bridge_grind_bits));
        assert!(schedule
            .parameters()
            .closing_grind_bits
            .iter()
            .copied()
            .all(admitted));
        for level in schedule.levels() {
            assert!(admitted(level.next_batch_grind_bits));
            assert!(level.fold_grind_bits.iter().copied().all(admitted));
            assert!(admitted(level.grind_bits));
        }
    }
}
