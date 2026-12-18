use crate::node::NodeResult;
use binary_jolt_prover::prover::advice_identity;
use binary_jolt_verifier::{
    bitz::piop::RecordCounts, join::union::NodeProof as AdvisedNodeProof,
    preprocessing::VerifierPreprocessing, proof::advised_single_header, whir::WhirBits,
};

#[derive(Clone, Copy)]
pub(crate) struct ScopedFrameInput<'a> {
    pub(crate) public: &'a [u8],
    pub(crate) advice: &'a [u8],
    pub(crate) counts: RecordCounts,
    pub(crate) log_trace: u8,
    pub(crate) log_ram: u8,
    pub(crate) final_pc: u64,
}

impl ScopedFrameInput<'_> {
    pub(crate) fn preprocessing(
        self,
        preprocessing: VerifierPreprocessing<WhirBits>,
    ) -> VerifierPreprocessing<WhirBits> {
        preprocessing.with_required_scoped_node_counts(
            self.counts,
            1_u64
                .checked_shl(u32::from(self.log_trace))
                .unwrap_or_default(),
        )
    }

    pub(crate) fn check(
        &self,
        node: &AdvisedNodeProof<'_, WhirBits>,
        key: Option<&[u8; 32]>,
    ) -> NodeResult<()> {
        if node.statement.device.inputs != self.public {
            return Err("node statement disagrees with the retained public input".into());
        }
        if node.preprocessing.key().map(|key| key.digest()) != key {
            return Err("node frame disagrees with the retained program key".into());
        }
        let (actual, log_trace, log_ram, final_pc) =
            advised_single_header(node.proof, node.preprocessing, node.statement)?;
        let expected = advice_identity(&node.statement.device.memory_layout, self.advice)?;
        if actual != expected
            || log_ram != self.log_ram
            || final_pc != self.final_pc
            || log_trace.get() != self.log_trace
        {
            return Err("node proof disagrees with the replayed advice or dimensions".into());
        }
        Ok(())
    }
}
