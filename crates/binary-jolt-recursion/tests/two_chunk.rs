#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    reason = "a failed proof fails the test, and the check reads the node rows"
)]
#![expect(non_snake_case, reason = "dimension names follow the cycle layout")]

use std::{cell::RefCell, env, path::PathBuf, rc::Rc, time::Instant};

use binary_jolt_recursion::{
    guest::{CensusGuestBuilder, ChunkRequest, GuestImage},
    prove_program_with_node_prover, ChunkSource, CpuNodeProver, HostNode, NodeGuest, NodeImage,
    NodeProof, NodeProver, NodeResult, PipelineResult, PreparedNode, ProofEvent, RecursionPolicy,
    SerializedNodeProof,
};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission, DescriptorPolicy,
    },
    join::{group::NodeKind, union::decode_output},
};
use serde_json::json;

#[derive(Default)]
struct Rows {
    loaded: Option<Instant>,
    last: Option<Instant>,
    /// Interval, trace exponent, expanded rows and dispatch seconds of each proved node.
    proved: Vec<((u32, u32), u8, usize, f64)>,
}

/// The CPU node prover, recording each node's trace exponent and prove time.
struct Recording(Rc<RefCell<Rows>>);

impl NodeProver for Recording {
    type Image = HostNode;
    type Request = PreparedNode;
    type Proof = SerializedNodeProof;

    fn load(
        &mut self,
        image: GuestImage,
        kind: NodeKind,
        descriptor: RegistrationDescriptor,
        key: Option<&[u8]>,
    ) -> PipelineResult<NodeImage<HostNode>> {
        let image = CpuNodeProver.load(image, kind, descriptor, key)?;
        self.0.borrow_mut().loaded = Some(Instant::now());
        Ok(image)
    }

    fn prepare(image: &HostNode, public: &[u8], advice: &[u8]) -> NodeResult<PreparedNode> {
        CpuNodeProver::prepare(image, public, advice)
    }

    fn dispatch(
        &mut self,
        image: &HostNode,
        request: PreparedNode,
    ) -> NodeResult<SerializedNodeProof> {
        let started = Instant::now();
        let log_trace = request.witness.trace_exponent()?.get();
        let proof = CpuNodeProver.dispatch(image, request)?;
        let receipt = decode_output(&proof.statement.device.outputs)?;
        self.0.borrow_mut().proved.push((
            (receipt.start, receipt.end),
            log_trace,
            proof.expanded_rows,
            started.elapsed().as_secs_f64(),
        ));
        Ok(proof)
    }

    fn verify(image: &HostNode, proof: SerializedNodeProof) -> NodeResult<NodeProof> {
        CpuNodeProver::verify(image, proof)
    }
}

// keep: (a) one node proves both adjacent base chunks and verifies as the complete root
// Generate the export with generate-continuation-chunks DIR 2, then run
// BINARY_JOLT_TWO_CHUNK_EXPORT=DIR LLVM_OBJDUMP=... cargo nextest run --release
//   -p binary-jolt-recursion --test two_chunk --run-ignored only
#[test]
#[ignore = "builds the recursion guest and proves one node on the CPU"]
fn two_chunk_export_proves_one_node_to_a_verified_root() {
    let export = PathBuf::from(env::var_os("BINARY_JOLT_TWO_CHUNK_EXPORT").unwrap());
    let mut guests = CensusGuestBuilder {
        target: PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("two-chunk-guests"),
        build_runner: "/usr/bin/env".into(),
        llvm_objdump: env::var_os("LLVM_OBJDUMP").unwrap().into(),
    };
    let rows = Rc::new(RefCell::new(Rows::default()));
    let started = Instant::now();
    let first = ChunkRequest::read_export(&export, 0).unwrap();
    let first = first.parse().unwrap();
    let row = rows::continuation_advice_benchmark(first.configuration).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let root = prove_program_with_node_prover(
        ChunkSource::Export(&export),
        &admission,
        &rows::node().unwrap(),
        NodeGuest::Build(&mut || guests.build_for(RecursionPolicy::Experimental)),
        Recording(Rc::clone(&rows)),
        |event| {
            if let ProofEvent::Node {
                interval,
                expanded_rows,
                ..
            } = event
            {
                let mut rows = rows.borrow_mut();
                let now = Instant::now();
                let since = rows.last.or(rows.loaded).unwrap();
                rows.last = Some(now);
                println!(
                    "{}",
                    json!({
                        "kind": "node", "interval": [interval.0, interval.1],
                        "expanded_rows": expanded_rows,
                        "node_seconds": (now - since).as_secs_f64(),
                    })
                );
            }
            Ok(())
        },
    )
    .unwrap();
    let receipt = root.interval.receipt();
    assert_eq!((receipt.start, receipt.end), (0, 2));
    let rows = rows.borrow();
    for ((start, end), log_T, expanded_rows, prove_seconds) in &rows.proved {
        println!(
            "{}",
            json!({
                "kind": "proved", "interval": [start, end], "log_T": log_T,
                "expanded_rows": expanded_rows, "prove_seconds": prove_seconds,
            })
        );
    }
    println!(
        "{}",
        json!({"kind": "block", "verified": true, "seconds": started.elapsed().as_secs_f64()})
    );
    assert_eq!(rows.proved.len(), 1);
    assert_eq!(rows.proved[0].0, (0, 2));
}
