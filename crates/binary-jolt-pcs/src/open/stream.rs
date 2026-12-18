//! Opening messages are sent by the transcript schedule. A deferred device
//! query reserves exactly the leaf and sibling spans derived at its draw.

use super::engine::QueryWitness;
use super::*;
use crate::query::QueryReadback;
use binary_jolt_transcript::schedule::{Failure, Output};
use binary_jolt_verifier::whir::join::CommittedOpeningProof;
use std::ops::Range;

pub(super) struct Deferred {
    leaves: Range<usize>,
    siblings: Range<usize>,
    witness: QueryWitness,
}

impl Deferred {
    pub(super) fn send(
        pending: &mut Vec<Self>,
        out: &mut Output,
        witness: QueryWitness,
    ) -> Result<(), Failure> {
        match witness {
            QueryWitness::Ready(leaves, digests) => {
                out.hint_words("whir.leaves", leaves.lanes());
                out.hint_words("whir.siblings", digests.as_flattened());
            }
            QueryWitness::Deferred {
                leaf_bytes,
                sibling_bytes,
                ..
            } => {
                let leaves = out.reserve_hint("whir.leaves", leaf_bytes);
                let siblings = out.reserve_hint("whir.siblings", sibling_bytes);
                pending.try_reserve(1).map_err(|_| Failure::Sink)?;
                pending.push(Self {
                    leaves,
                    siblings,
                    witness,
                });
            }
        }
        Ok(())
    }

    pub(super) fn fill(
        self,
        out: &mut Output,
        replies: &mut [Option<QueryReadback>],
    ) -> Result<(), WhirError> {
        let (leaves, digests) = self.witness.resolve(replies)?;
        out.fill_hint_words(self.leaves, leaves.lanes())
            .ok_or(WhirError::JoinFormatMismatch)?;
        out.fill_hint_words(self.siblings, digests.as_flattened())
            .ok_or(WhirError::JoinFormatMismatch)?;
        Ok(())
    }
}

pub(super) trait Destination {
    type Single;
    type Committed;

    fn single<'b, T: PreparedTranscript, E: StdError + Send + Sync + 'static, O: FnMut(Event)>(
        self,
        sink: Sink<'_, 'b, '_, E, O>,
        program: &'b Program,
        transcript: &mut T,
    ) -> Result<Self::Single, PcsExecutionError<E>>;

    fn committed<'b, T: PreparedTranscript, E: StdError + Send + Sync + 'static, O: FnMut(Event)>(
        self,
        sink: Sink<'_, 'b, '_, E, O>,
        program: &'b Program,
        transcript: &mut T,
    ) -> Result<Self::Committed, PcsExecutionError<E>>;
}

pub(super) struct Collect;

impl Destination for Collect {
    type Single = WhirOpeningProof;
    type Committed = CommittedOpeningProof;

    fn single<'b, T: PreparedTranscript, E: StdError + Send + Sync + 'static, O: FnMut(Event)>(
        self,
        mut sink: Sink<'_, 'b, '_, E, O>,
        program: &'b Program,
        transcript: &mut T,
    ) -> Result<Self::Single, PcsExecutionError<E>> {
        sink.run(program, transcript)?;
        sink.single()
    }

    fn committed<
        'b,
        T: PreparedTranscript,
        E: StdError + Send + Sync + 'static,
        O: FnMut(Event),
    >(
        self,
        mut sink: Sink<'_, 'b, '_, E, O>,
        program: &'b Program,
        transcript: &mut T,
    ) -> Result<Self::Committed, PcsExecutionError<E>> {
        sink.run(program, transcript)?;
        sink.committed()
    }
}

impl Destination for &mut Output {
    type Single = ();
    type Committed = ();

    fn single<'b, T: PreparedTranscript, E: StdError + Send + Sync + 'static, O: FnMut(Event)>(
        self,
        sink: Sink<'_, 'b, '_, E, O>,
        program: &'b Program,
        transcript: &mut T,
    ) -> Result<(), PcsExecutionError<E>> {
        sink.run_stream(program, transcript, self)
    }

    fn committed<
        'b,
        T: PreparedTranscript,
        E: StdError + Send + Sync + 'static,
        O: FnMut(Event),
    >(
        self,
        sink: Sink<'_, 'b, '_, E, O>,
        program: &'b Program,
        transcript: &mut T,
    ) -> Result<(), PcsExecutionError<E>> {
        sink.run_stream(program, transcript, self)
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    reason = "fixtures use supported production schedules"
)]
mod tests {
    use super::*;
    use crate::open::{
        join_tests::{production_join_fixture, Fixture},
        test_support::{Recorded, RecordedExt},
    };
    use binary_jolt_verifier::{
        commitment::{BitsCommitmentScheme, OpeningRequest, StaticGeometry},
        proof::stream::Stream,
        whir::{
            join::JoinContext,
            join_schedule::Selection,
            merkle::MerkleScratch,
            params::{ParameterSet, TraceOpening},
            WhirBits,
        },
    };

    // keep: (d) Deferred hints must fill the same bytes and ranges as immediate hints.
    #[test]
    fn deferred_hints_match_immediate_words() {
        let words = [0x0102_0304_0506_0708, u64::MAX];
        let mut immediate = Output::logged();
        immediate.hint_words("rows", &words);
        immediate.hint_words("siblings", &[]);
        immediate.send("next", &[9; 8]);
        let mut deferred = Output::logged();
        let rows = deferred.reserve_hint("rows", 16);
        let siblings = deferred.reserve_hint("siblings", 0);
        deferred.send("next", &[9; 8]);
        assert!(deferred.fill_hint_words(rows.clone(), &[1]).is_none());
        deferred.fill_hint_words(rows, &words).unwrap();
        deferred.fill_hint_words(siblings, &[]).unwrap();
        assert_eq!(immediate.items(), deferred.items());
        let bytes = immediate.into_bytes();
        assert_eq!(&bytes[..8], &[8, 7, 6, 5, 4, 3, 2, 1]);
        assert_eq!(bytes, deferred.into_bytes());
    }

    // keep: (d) All three opening grammars preserve transcript order and end at the next word.
    #[test]
    fn streamed_openings_match_transcripts_and_boundaries() {
        let (t, bs) = (2..=14)
            .flat_map(|t| (2..=12).map(move |bs| (t, bs)))
            .find(|&(t, bs)| {
                matches!(
                    Selection::committed(JoinContext {
                        geometry: BitsGeometry { log_rows: t },
                        static_geometry: StaticGeometry::new(bs - 1, 2).unwrap(),
                        parameters: ParameterSet::default(),
                    }),
                    Ok((Selection::TwoRecursions, _))
                )
            })
            .unwrap();
        for (fixture, committed) in std::iter::once_with(|| (Fixture::new(12, 3), false))
            .chain(std::iter::once_with(|| (Fixture::new(t, bs), true)))
            .chain(
                [false, true]
                    .into_iter()
                    .map(|flag| (production_join_fixture(flag), true)),
            )
        {
            let request = OpeningRequest {
                trace: fixture.opening(),
                statics: committed.then(|| fixture.static_opening()),
            };
            let mode = TraceOpening::new(committed.then_some(fixture.static_geometry));
            let mut prover = Recorded::new(b"stream");
            let (commitment, state) = crate::commit::commit_with_parameters(
                fixture.geometry,
                fixture.parameters,
                mode,
                &fixture.rows,
                &mut prover,
            )
            .unwrap();
            let mut output = Output::logged();
            if let Some(statics) = &request.statics {
                open_committed_stream(
                    state,
                    &fixture.statics,
                    &request.trace,
                    statics,
                    &mut prover,
                    &mut output,
                )
                .unwrap();
            } else {
                open_stream(state, &request.trace, &mut prover, &mut output).unwrap();
            }
            let mut at = 0;
            for item in output.items() {
                assert_eq!(item.range.start, at);
                at = item.range.end;
                assert_eq!(at % 8, 0);
            }
            assert_eq!(output.position(), at);
            let mut bytes = vec![0];
            bytes.extend(output.into_bytes());
            bytes.extend(1_u64.to_le_bytes());
            let mut input = Stream::new(&bytes[1..], 64);
            let mut verifier = Recorded::new(b"stream");
            let state = WhirBits::verify_commit(
                &(),
                HashSuite::Sha3_256,
                fixture.geometry,
                mode,
                &commitment,
                &mut verifier,
            )
            .unwrap();
            let statics = committed.then(|| fixture.static_state());
            WhirBits::verify_trace_stream(
                &(),
                state,
                statics.as_ref(),
                &request,
                &mut input,
                (&mut verifier, &mut MerkleScratch::default()),
            )
            .unwrap();
            assert_eq!(input.position(), 64 + at);
            assert_eq!(input.word().unwrap(), 1);
            input.finish().unwrap();
            assert_eq!(prover.events(), verifier.events());
        }
    }
}
