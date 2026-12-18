use super::*;
use crate::{node::tests::synthetic_image, tree::node_input, CpuNodeProver};
use binary_jolt_arith::TraceExponent;
use binary_jolt_verifier::{
    admission::descriptor::rows,
    advice::AdvicePolicy,
    join::{
        group::{ContextKeys, GroupContext, IntervalReceipt, Port},
        union::{
            decode_output, encode_output, ChildKind, NodeChild, NodeChildren, NodeContext,
            NodeProof as ChildProof,
        },
        ExecutionStatement, JoinError,
    },
    proof::inspect,
    statement::Statement,
};
use common::jolt_device::JoltDevice;

fn fixture() -> (HostNode, Vec<u8>, Vec<u8>) {
    let image = GpuNodeProver::default()
        .load(
            synthetic_image(4, true),
            NodeKind::Upper,
            rows::node().unwrap(),
            None,
        )
        .unwrap();
    let node = image.prepared;
    let context = GroupContext {
        preprocessing: node.preprocessing.verifier(),
        execution: &ExecutionStatement {
            statement: Statement {
                continuation: None,
                device: JoltDevice::new(&node.memory),
            },
            n_max: 2,
        },
        chunk_count: 2,
        genesis_log_T: TraceExponent::literal::<10>(),
        genesis_log_ram: 22,
        keys: ContextKeys::Node(&image.digest),
        policy: AdvicePolicy::Require,
        expected_halt_pc: None,
    }
    .canonical_context(node.row.fields().parameter_set as u8, None)
    .unwrap();
    let entry_pc = node.preprocessing.program().metadata().entry_pc;
    let advice = encode_output(&IntervalReceipt {
        context: context.clone(),
        start: 0,
        end: 2,
        kind: NodeKind::Upper,
        left: Port::Genesis { entry_pc },
        right: Port::Completion { final_pc: entry_pc },
    })
    .unwrap();
    let input = node_input(&context, 0..2, advice).unwrap();
    (node, input.public, input.advice)
}

// keep: (e) the GPU route must reject a different ELF's key, changed context, bad proof and repeated interval
#[test]
fn gpu_node_authenticates_children() {
    let (node, public, advice) = fixture();
    assert!(GpuNodeProver::default()
        .load(
            synthetic_image(5, true),
            NodeKind::Upper,
            node.row.clone(),
            Some(&node.key)
        )
        .is_err());
    let request = GpuNodeProver::prepare(&node, &public, &advice).unwrap();
    let proof = CpuNodeProver.dispatch(&node, request.prepared).unwrap();
    let header = inspect(&proof.wire, node.preprocessing.verifier(), &proof.statement).unwrap();
    assert_eq!(header.records(), &request.records);
    let copy = || SerializedNodeProof {
        statement: proof.statement.clone(),
        wire: proof.wire.clone(),
        expanded_rows: proof.expanded_rows,
    };
    let mut bad = copy();
    let mut receipt = decode_output(&bad.statement.device.outputs).unwrap();
    let digest = node.preprocessing.key().unwrap().digest();
    let offset = receipt
        .context
        .windows(digest.len())
        .rposition(|bytes| bytes == digest)
        .unwrap();
    receipt.context[offset] ^= 1;
    bad.statement.device.outputs = encode_output(&receipt).unwrap();
    assert!(matches!(
        GpuNodeProver::verify(&node, bad)
            .err()
            .unwrap()
            .downcast_ref(),
        Some(JoinError::NodeKey)
    ));
    let mut bad = copy();
    *bad.statement.device.inputs.last_mut().unwrap() ^= 1;
    assert!(matches!(
        GpuNodeProver::verify(&node, bad)
            .err()
            .unwrap()
            .downcast_ref(),
        Some(JoinError::NodeContext)
    ));
    let mut bad = copy();
    let _ = bad.wire.pop();
    assert!(GpuNodeProver::verify(&node, bad).is_err());
    let verified = GpuNodeProver::verify(&node, copy()).unwrap();
    assert_eq!(verified.interval, 0..2);
    let context = NodeContext::from_bytes(&verified.context).unwrap();
    let mut join = context.join(NodeChildren::new(ChildKind::Recursive, 2).unwrap());
    let child = || NodeChild::Recursive {
        proof: ChildProof {
            preprocessing: node.preprocessing.verifier(),
            statement: &proof.statement,
            proof: &proof.wire,
        },
        on_decoded: || {},
    };
    join.push(child()).unwrap();
    assert!(matches!(join.push(child()), Err(JoinError::Shape)));
}

// keep: (a) planning a supported node without CUDA must fail before proving
#[cfg(not(feature = "cuda"))]
#[test]
fn gpu_node_requires_cuda() {
    let (node, public, advice) = fixture();
    let request = GpuNodeProver::prepare(&node, &public, &advice).unwrap();
    let error = GpuNodeProver::new(0)
        .dispatch(&node, request)
        .err()
        .unwrap();
    assert!(
        matches!(error.downcast_ref(), Some(BinaryJoltProverError::Device(reason)) if reason.to_string().contains("cuda feature")),
        "{error}"
    );
}

// keep: (d) two dispatches must reproduce the CPU proof and authenticated frame on one CUDA arena
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn gpu_node_matches_cpu() {
    let (node, public, advice) = fixture();
    let request = CpuNodeProver::prepare(&node, &public, &advice).unwrap();
    let proof = CpuNodeProver.dispatch(&node, request).unwrap();
    let wire = proof.wire.clone();
    let cpu = CpuNodeProver::verify(&node, proof).unwrap();
    let mut prover = GpuNodeProver::default();
    for _ in 0..2 {
        let request = GpuNodeProver::prepare(&node, &public, &advice).unwrap();
        let proof = prover.dispatch(&node, request).unwrap();
        assert_eq!(proof.wire, wire);
        let gpu = GpuNodeProver::verify(&node, proof).unwrap();
        assert_eq!(gpu.frame, cpu.frame);
        assert_eq!(gpu.interval, cpu.interval);
        assert_eq!(gpu.expanded_rows, cpu.expanded_rows);
    }
    assert!(prover.arena.is_some());
    assert!(prover.idle.is_none());
    let _ = prover
        .load(
            synthetic_image(4, true),
            NodeKind::Upper,
            rows::node().unwrap(),
            None,
        )
        .unwrap();
    assert!(prover.arena.is_none());
    assert!(prover.idle.is_none());
}
