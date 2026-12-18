//! Assemble recursion node inputs and verify exported roots.

use crate::{
    aggregator::{self, AdviceChild},
    continuation::{KeyRoute, Request},
    continuation_fixture::{chunk_count, read_requests},
    continuation_group::{self, predecessor_port},
    provenance::sha256,
    recursion_node_proof,
    recursion_root::{self, RootInputs, RootKeys},
    recursion_union::{node_descriptor, Child},
};
use binary_jolt_verifier::admission::DescriptorPolicy;

/// Census nodes verify base children on the benchmark route.
const POLICY: DescriptorPolicy = DescriptorPolicy::experimental();
const BENCHMARK: KeyRoute<'static> = KeyRoute::Benchmark(POLICY);
use binary_jolt_verifier::{
    admission::{descriptor::RegistrationDescriptor, Admission},
    join::{
        group::{join_receipts, NativeAdmission, Port, VerifiedInterval},
        union::{encode_output, ChildKind, NodeChildren, NodeContext, NodePublicInput},
    },
    key::ProgramKey,
    whir::WhirBits,
};
use serde_json::json;
use std::{error::Error, fs, ops::Range, path::Path, time::Instant};

type NodeResult<T> = Result<T, Box<dyn Error>>;

/// Frames chunks `range` of an indexed export and verifies the group natively. Checks the
/// receipt's interval, and its outgoing port against the next chunk's incoming port.
pub(super) fn verify_range(
    export: &Path,
    range: Range<usize>,
    keys: &[[u8; 32]],
) -> NodeResult<(Vec<u8>, VerifiedInterval<NativeAdmission<WhirBits>>)> {
    let requests = read_requests(export, range.clone())?;
    let frames = requests
        .iter()
        .map(|(_, request)| request.as_slice())
        .collect::<Vec<_>>();
    let input =
        continuation_group::encode(&frames).map_err(|code| format!("group framing ({code})"))?;
    let verified = continuation_group::verify(
        &input,
        keys,
        BENCHMARK,
        |bytes| {
            requests
                .iter()
                .find_map(|(context, _)| Request::parse(bytes, context).ok())
                .ok_or(81u64)
        },
        |_| {},
    )
    .map_err(|code| format!("native group ({code})"))?;
    let receipt = verified.receipt();
    let next = (range.end < chunk_count(export)?)
        .then(|| read_requests(export, range.end..range.end + 1))
        .transpose()?;
    let right = match next.as_deref() {
        Some([(context, request)]) => {
            let request = Request::parse(request, context)
                .map_err(|code| format!("chunk {} request ({code})", range.end))?;
            let port = request.incoming.as_ref().ok_or("missing incoming port")?;
            Some(Port::Interior(Box::new(predecessor_port(port))))
        }
        _ => None,
    };
    if receipt.start as usize != range.start
        || receipt.end as usize != range.end
        || right.is_some_and(|port| port != receipt.right)
        || (next.is_none() && !matches!(receipt.right, Port::Completion { .. }))
    {
        return Err(format!(
            "group receipt [{}, {}) does not match chunks [{}, {})",
            receipt.start, receipt.end, range.start, range.end
        )
        .into());
    }
    Ok((input, verified))
}

/// Natively verifies chunks `range` of an export as one group and as singletons, and checks
/// that joining the singleton receipts reproduces the group receipt.
pub(super) fn check_export_range(export: &Path, range: Range<usize>) -> NodeResult<()> {
    let (input, group) = verify_range(export, range.clone(), &[])?;
    let singletons = range
        .clone()
        .map(|chunk| verify_range(export, chunk..chunk + 1, &[]).map(|(_, receipt)| receipt))
        .collect::<NodeResult<Vec<_>>>()?;
    let joined = join_receipts(&singletons)?;
    let (joined, receipt) = (joined.receipt(), group.receipt());
    // A join is an Upper node and a direct group a Group node; the interval and ports must agree.
    if joined.context != receipt.context
        || (joined.start, joined.end) != (receipt.start, receipt.end)
        || (&joined.left, &joined.right) != (&receipt.left, &receipt.right)
    {
        return Err("joined singleton receipts differ from the group receipt".into());
    }
    println!(
        "{}",
        json!({"kind":"export_range","start":receipt.start,"end":receipt.end,
            "input_bytes":input.len(),"context_sha256":sha256(&receipt.context),
            "joined_singletons":singletons.len()})
    );
    Ok(())
}

fn key_digest(path: &Path, row: &RegistrationDescriptor) -> NodeResult<[u8; 32]> {
    let bytes = fs::read(path)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let key = ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), &bytes, &admission)?;
    Ok(*key.digest())
}

fn assemble_node(key: &Path, public: &Path, advice: &Path, children: &[&str]) -> NodeResult<()> {
    let (tag, _) = children
        .first()
        .and_then(|path| path.split_once(':'))
        .ok_or("expected a tagged child path")?;
    let kind = match tag {
        "base" => ChildKind::Base,
        "recursive" => ChildKind::Recursive,
        _ => return Err("expected a base or recursive child".into()),
    };
    let _ = NodeChildren::new(kind, children.len())?;
    let children = children
        .iter()
        .map(|child| {
            let (tag, path) = child
                .split_once(':')
                .ok_or("expected a tagged child path")?;
            match tag {
                "base" => Ok(AdviceChild::Base(fs::read(path)?)),
                "recursive" => Ok(AdviceChild::Recursive(fs::read(path)?)),
                _ => Err("expected a base or recursive child".into()),
            }
        })
        .collect::<NodeResult<Vec<_>>>()?;
    let (input, encoded) = node_input(node_digest(key)?, &children)?;
    let receipt = aggregator::verify(&input, &encoded, POLICY, |_| {})
        .map_err(|code| format!("native node ({code})"))?;
    fs::write(public, input)?;
    fs::write(advice, encoded)?;
    fs::write(
        public.with_extension("receipt"),
        encode_output(receipt.receipt())?,
    )?;
    Ok(())
}

pub(super) fn node_digest(key: &Path) -> NodeResult<[u8; 32]> {
    key_digest(key, &node_descriptor()?)
}

pub(super) fn node_input(
    node_key: [u8; 32],
    children: &[AdviceChild<impl AsRef<[u8]>>],
) -> NodeResult<(Vec<u8>, Vec<u8>)> {
    let context = match children.first().ok_or("empty node")? {
        AdviceChild::Base(bytes) => {
            aggregator::verify_base(bytes.as_ref(), node_key, POLICY, |_| {})
                .map(|interval| interval.receipt().context.clone())
        }
        AdviceChild::Recursive(bytes) => {
            Child::public_receipt(bytes.as_ref()).map(|receipt| receipt.context)
        }
    };
    let context = context.map_err(|code| format!("first node child ({code})"))?;
    if NodeContext::from_bytes(&context)?.keys().node != node_key {
        return Err("node context names another node key".into());
    }
    let encoded = aggregator::encode_advice(children, POLICY)
        .map_err(|code| format!("node advice ({code})"))?;
    let input = NodePublicInput {
        context: &context,
        advice_bytes: u64::try_from(encoded.len())?,
    }
    .to_bytes()?;
    Ok((input, encoded))
}

pub(super) fn dispatch(args: &[String]) -> NodeResult<()> {
    let args = args.iter().map(String::as_str).collect::<Vec<_>>();
    match args.as_slice() {
        ["export-node-key", elf, traps, key] => {
            recursion_node_proof::export_key(Path::new(elf), Path::new(traps), Path::new(key))
        }
        ["assemble-node", key, public, advice, children @ ..] => assemble_node(
            Path::new(key),
            Path::new(public),
            Path::new(advice),
            children,
        ),
        ["check-node", elf, traps, public, advice, profile @ ..] if profile.len() <= 2 => {
            recursion_node_proof::check_node(
                Path::new(elf),
                Path::new(traps),
                Path::new(public),
                Path::new(advice),
                profile.first().map(Path::new),
                profile.get(1).map(Path::new),
            )
        }
        ["check-node-refusals", elf, traps, export, key] => {
            recursion_node_proof::check_node_refusals(
                Path::new(elf),
                Path::new(traps),
                Path::new(export),
                Path::new(key),
            )
        }
        ["prove-node", elf, traps, public, advice, output] => recursion_node_proof::run(
            Path::new(elf),
            Path::new(traps),
            Path::new(public),
            Path::new(advice),
            Path::new(output),
        ),
        ["check-export-range", export, start, end] => {
            check_export_range(Path::new(export), start.parse()?..end.parse()?)
        }
        ["verify-root", context, request, key, root] => verify_root_inputs(
            &RootInputs {
                context: &fs::read(context)?,
                request: &fs::read(request)?,
                keys: RootKeys::Node {
                    key: &fs::read(key)?,
                },
                root: &fs::read(root)?,
            },
            Instant::now(),
        ),
        _ => Err("invalid recursion node command or argument count".into()),
    }
}

fn verify_root_inputs(inputs: &RootInputs<'_>, started: Instant) -> NodeResult<()> {
    let verified = recursion_root::verify(inputs)?;
    let receipt = verified.interval.receipt();
    let mut report = json!({
        "kind": "recursion_root", "verified": true,
        "interval": [receipt.start, receipt.end], "chunk_count": verified.chunk_count,
        "final_pc": verified.final_pc, "frame_bytes": inputs.root.len(),
        "frame_sha256": sha256(inputs.root), "seconds": started.elapsed().as_secs_f64(),
    });
    let keys = NodeContext::from_bytes(&receipt.context)?.keys();
    report["base_key_digest"] = json!(keys.base);
    report["node_key_digest"] = json!(keys.node);
    println!("{report}");
    Ok(())
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests abort on fixture failures")]
#[path = "nodes_tests.rs"]
pub(super) mod tests;
