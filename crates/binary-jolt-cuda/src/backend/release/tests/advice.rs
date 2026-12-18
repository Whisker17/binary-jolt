use super::{
    occupied, prove_with_untrusted_advice_in, BinaryJoltBackend, HashSuite, SourcePreparation,
};
use crate::backend::*;
use std::cell::RefCell;

// keep: (b) a host commitment makes strict release fail at advice.reduce before the first opening.
#[test]
fn strict_release_advice_reuses_one_slot_across_cuts() {
    for suite in HashSuite::ALL {
        let fixture = occupied(suite);
        let backend = CudaBackend::emulated(fixture.plan.shape()).unwrap();
        let session = fixture.plan.session(&backend).unwrap();
        assert!(session.is_strict());
        let proving = AdviceOnly {
            session: &session,
            calls: RefCell::default(),
        };
        for cut in 1..=2 {
            let proof = prove_with_untrusted_advice_in(
                &fixture.pre,
                &fixture.statement,
                &fixture.witness,
                &BinaryJoltBackend::optimized(),
                &proving,
                &[0; 8],
                SourcePreparation::Cpu,
            )
            .unwrap();
            assert_eq!(proving.calls.take(), ["commit", "reduce", "open"]);
            assert_eq!(proof, fixture.cpu_proof, "{suite:?} cut {cut}");
        }
    }
}

struct AdviceOnly<'a> {
    session: &'a CudaSession<'a>,
    calls: RefCell<Vec<&'static str>>,
}

impl ProvingBackend for AdviceOnly<'_> {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn commit_advice<T: PreparedTranscript>(
        &self,
        region: AdviceRegion,
        rows: &Arc<[[u64; ROW_WORDS]]>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, AdviceCommitmentState), BinaryJoltProverError> {
        let committed = self.session.commit_advice(region, rows, transcript)?;
        assert!(matches!(committed.1, AdviceCommitmentState::Device(_)));
        self.calls.borrow_mut().push("commit");
        Ok(committed)
    }

    fn reduce_advice_stream<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        let reduced = self
            .session
            .reduce_advice_stream(state, request, transcript, wire)?;
        self.calls.borrow_mut().push("reduce");
        Ok(reduced)
    }

    fn open_advice_stream<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), BinaryJoltProverError> {
        self.session
            .open_advice_stream(state, opening, transcript, wire)?;
        self.calls.borrow_mut().push("open");
        Ok(())
    }
}
