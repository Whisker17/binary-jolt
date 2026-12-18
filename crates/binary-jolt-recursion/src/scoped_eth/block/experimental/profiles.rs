use super::{
    fixture_advice, fs, json, node_input, staging_directory, wire_error, AdviceChild, BlockBase,
    ChunkFrames, HashSuite, HostNode, NodeBuildInputs, NodeKind, NodeScopes, Path, PinError,
    PipelineResult, Range, RecursionPolicy, Role, Value,
};
use crate::{node::NodeResult, scoped_eth::fixture::node_context};

pub enum LeafProfile {
    Singletons,
    Pair(usize),
    Subtree(Range<usize>),
}

/// Measures pinned chunks individually, as an adjacent pair or through a recursive parent.
pub fn profile_leaves(
    suite: HashSuite,
    pins: &Path,
    bundle: &Path,
    inputs: &Path,
    output: &Path,
    profile: LeafProfile,
) -> PipelineResult<Value> {
    let mut builder = serde_json::from_slice::<NodeBuildInputs>(&fs::read(inputs)?)?.builder();
    let staging = staging_directory(output)?;
    let staged_bundle = staging.path().join("bundle");
    let base = BlockBase::load_for_nodes(suite, pins, bundle, &staged_bundle)?;
    let chunks = base.files.requests(base.plan.partition.chunk_count)?;
    let requests = chunks.parse()?;
    let first = requests.first().ok_or(PinError::Partition)?;
    let admission = Role::Base.experimental_admission(&base.rows.base)?;
    let scopes = NodeScopes::new(&admission, &base.rows.node).map_err(wire_error)?;
    let parent = if let LeafProfile::Subtree(range) = &profile {
        if range.is_empty() || range.end >= requests.len() {
            return Err(PinError::Partition.into());
        }
        let guest = builder.build_for(RecursionPolicy::Experimental)?;
        let node = HostNode::load(guest, NodeKind::Upper, base.rows.node.clone(), None)?;
        let context = node_context(first, &base.rows.base, &node.digest)?;
        let sibling_end = range.end + 1;
        let target = profile_subtree(&node.prepared, &context, &chunks, &scopes, range.clone())?;
        let sibling = profile_subtree(
            &node.prepared,
            &context,
            &chunks,
            &scopes,
            range.end..sibling_end,
        )?;
        let children = [
            AdviceChild::Recursive(target.as_slice()),
            AdviceChild::Recursive(sibling.as_slice()),
        ];
        let advice = fixture_advice(&children, &scopes)?;
        let input = node_input(&context, range.start..sibling_end, advice)?;
        Some((range, input))
    } else {
        None
    };
    let guest = builder.build_profile()?;
    let image = HostNode::load(guest, NodeKind::Upper, base.rows.node.clone(), None)?;
    fs::create_dir_all(output)?;
    if let Some((range, input)) = parent {
        let label = format!("{}-{}.json", range.start, range.end);
        let (report, result) = image.prepared.census_scoped(&input.public, &input.advice);
        if !write_profile(&output.join(label), report, result, input.advice.len())? {
            return Err(PinError::Results.into());
        }
        return Ok(json!({"output": output}));
    }
    let context = node_context(first, &base.rows.base, &image.digest)?;
    let mut failed = false;
    let (starts, width) = if let LeafProfile::Pair(start) = profile {
        if start >= requests.len().saturating_sub(1) {
            return Err(PinError::Partition.into());
        }
        (start..start + 1, 2)
    } else {
        (0..requests.len(), 1)
    };
    for start in starts {
        let interval = start..start + width;
        let label = format!("{}-{}", interval.start, interval.end);
        let children = chunks
            .wires(interval.clone())?
            .map(AdviceChild::Base)
            .collect::<Vec<_>>();
        let advice = fixture_advice(&children, &scopes)?;
        let input = node_input(&context, interval, advice)?;
        let (report, result) = image.prepared.census_scoped(&input.public, &input.advice);
        failed |= !write_profile(
            &output.join(format!("{label}.json")),
            report,
            result,
            input.advice.len(),
        )?;
    }
    if failed {
        return Err(PinError::Results.into());
    }
    Ok(json!({"output": output}))
}

fn write_profile<T>(
    output: &Path,
    mut report: Value,
    result: NodeResult<T>,
    advice_bytes: usize,
) -> PipelineResult<bool> {
    report["advice_bytes"] = json!(advice_bytes);
    let ok = result.is_ok() && !report["child_rows"].is_null();
    if let Err(error) = result {
        report["error"] = json!(error.to_string());
    }
    fs::write(output, serde_json::to_vec_pretty(&report)?)?;
    Ok(ok)
}

fn profile_subtree(
    image: &HostNode,
    context: &[u8],
    chunks: &ChunkFrames,
    scopes: &NodeScopes<'_>,
    range: Range<usize>,
) -> PipelineResult<Vec<u8>> {
    let advice = if range.len() == 1 {
        let child = chunks
            .wires(range.clone())?
            .next()
            .ok_or(PinError::Partition)?;
        fixture_advice(&[AdviceChild::Base(child)], scopes)?
    } else {
        let mid = range.start + range.len() / 2;
        let left = profile_subtree(image, context, chunks, scopes, range.start..mid)?;
        let right = profile_subtree(image, context, chunks, scopes, mid..range.end)?;
        fixture_advice(
            &[
                AdviceChild::Recursive(left.as_slice()),
                AdviceChild::Recursive(right.as_slice()),
            ],
            scopes,
        )?
    };
    let input = node_input(context, range.clone(), advice)?;
    let (proof, _) = image
        .prove_scoped(&input.public, &input.advice, None, |_, _| {})
        .map_err(|error| format!("proving subtree {range:?}: {error}"))?;
    Ok(proof.frame)
}

/// Measures a prepared parent input for the GF128 benchmark Node.
pub fn profile_node(
    inputs: &Path,
    public: &Path,
    advice: &Path,
    output: &Path,
) -> PipelineResult<Value> {
    let builder: NodeBuildInputs = serde_json::from_slice(&fs::read(inputs)?)?;
    let guest = builder.builder().build_profile()?;
    let row = crate::recursion_union::node_descriptor()?;
    let image = HostNode::load(guest, NodeKind::Upper, row, None)?;
    let advice = fs::read(advice)?;
    let (report, result) = image.prepared.census_profile(&fs::read(public)?, &advice);
    if !write_profile(output, report, result, advice.len())? {
        return Err(PinError::Results.into());
    }
    Ok(json!({"output": output}))
}
