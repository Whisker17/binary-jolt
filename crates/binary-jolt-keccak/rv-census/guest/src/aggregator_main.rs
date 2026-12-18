#![cfg_attr(not(test), no_main)]

#[cfg(not(test))]
use keccak_rv_verifier_guest::{
    aggregator, recursion_union, NODE_DESCRIPTOR_BYTES, NODE_DESCRIPTOR_DIGEST,
};
#[cfg(not(test))]
mod node_runtime;
#[cfg(not(test))]
use node_runtime as runtime;

#[cfg(not(test))]
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
#[cfg(not(test))]
use binary_jolt_verifier::join::union::{encode_output, NODE_PHASE_WORD, NODE_RECEIPT_LENGTH_WORD};
#[cfg(not(test))]
use recursion_union::{Phase, Status};

#[cfg(not(test))]
fn run() -> Result<Vec<u8>, u64> {
    #[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
    binary_jolt_verifier::node_row_profile::observe(|marker| {
        runtime::output(NODE_PHASE_WORD, marker);
    });
    let (public, advice) = runtime::input().map_err(|status| status as u64)?;
    let observe = |phase: Phase| {
        runtime::output(NODE_PHASE_WORD, phase.marker());
    };
    #[cfg(feature = "node-experimental")]
    let policy = DescriptorPolicy::with_continuations(include!(concat!(
        env!("OUT_DIR"),
        "/node-chunk-cap.rs"
    )));
    #[cfg(not(feature = "node-experimental"))]
    let policy = DescriptorPolicy::release();

    let verified = aggregator::verify_framed(public, advice, policy, admit_node, observe)?;
    encode_output(verified.receipt()).map_err(|_| Status::Output as u64)
}

#[cfg(not(test))]
fn admit_node() -> Result<Admission, u64> {
    let admission = Admission::admit(DescriptorPolicy::release(), NODE_DESCRIPTOR_BYTES)
        .map_err(|_| Status::Admission as u64)?;
    let _ = admission
        .resolve_row(&NODE_DESCRIPTOR_DIGEST)
        .map_err(|_| Status::Admission as u64)?;
    Ok(admission)
}

#[cfg(not(test))]
#[no_mangle]
pub extern "C" fn guest_main() -> ! {
    match run() {
        Ok(bytes) => {
            let (words, _) = bytes.as_chunks::<8>();
            for (index, word) in words.iter().enumerate().skip(NODE_RECEIPT_LENGTH_WORD) {
                runtime::output(index, u64::from_le_bytes(*word));
            }
            if let Some(status) = words.first() {
                runtime::output(0, u64::from_le_bytes(*status));
            }
        }
        Err(code) => runtime::output(0, code),
    }
    runtime::finish(false)
}
