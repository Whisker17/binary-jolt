//! Experimental counted Node trees over proved block chunks.

use std::{
    collections::BTreeMap,
    error::Error,
    fs,
    ops::Range,
    path::{Path, PathBuf},
    time::Instant,
};

use binary_jolt_verifier::{
    admission::descriptor::RegistrationDescriptor,
    advice::AdviceIdentity,
    format::FORMAT_EPOCH,
    hash_suite::HashSuite,
    join::{
        group::{ContextKeys, NodeKind, Port},
        union::{ChildKind, NodeChildren, MAX_NODE_CHILDREN, NODE_OUTPUT_BYTES},
        ExecutionStatement, VerifiedJoinEvent,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    aggregator::{node_children, AdviceChild, NodeScopes},
    continuation::group::verify_requests_cached,
    continuation::{
        request::{encode_scoped, EncodeRequest, Incoming, Predecessor},
        KeyRoute, Request,
    },
    guest::{
        fixture::{check_identity, checked_path, BundleFiles, ChunkFrames, RunPlan},
        CensusGuestBuilder, GuestImage,
    },
    node::{HostNode, PcProfile, ScopedNodeGeometry},
    node_rows,
    recursion_root::{verify_root_with_replay, RootError},
    tree::{fixture_advice, measured_node, node_input},
    PipelineResult, RecursionPolicy, RootVerification,
};

use super::super::{
    base_row, chunk_path, expect_interval, node_path,
    partition::{self, BasePackage, BuiltNode, NodeBuildInputs, ProducerInputs},
    scoped_rows, sha256, wire_error, CheckedFixture, CheckedRoles, PinError, Role, Roles, RootPin,
};
use super::{
    execution, publish, staging_directory, CheckedBase, Partition, PreparedBlock, ProvedBlock,
};

mod bundle;
#[cfg(feature = "node-row-profile")]
mod profiles;
#[cfg(feature = "node-row-profile")]
pub use profiles::{profile_leaves, profile_node, LeafProfile};

#[path = "../node/rss.rs"]
mod rss;

enum Children {
    Base(Range<usize>),
    Recursive(Vec<usize>),
}

struct Step {
    interval: [u32; 2],
    level: usize,
    children: Children,
}

impl Step {
    fn advice<'a>(
        &self,
        chunks: &'a ChunkFrames,
        frames: &'a [Option<Vec<u8>>],
    ) -> PipelineResult<Vec<AdviceChild<&'a [u8]>>> {
        Ok(match &self.children {
            Children::Base(range) => chunks
                .wires(range.clone())?
                .map(AdviceChild::Base)
                .collect(),
            Children::Recursive(children) => children
                .iter()
                .map(|index| {
                    frames
                        .get(*index)
                        .and_then(Option::as_deref)
                        .map(AdviceChild::Recursive)
                        .ok_or(PinError::Partition)
                })
                .collect::<Result<_, _>>()?,
        })
    }

    fn release(&self, chunks: &mut ChunkFrames, frames: &mut [Option<Vec<u8>>]) {
        match &self.children {
            Children::Base(range) => chunks.release(range.clone()),
            Children::Recursive(children) => {
                for &index in children {
                    if let Some(frame) = frames.get_mut(index) {
                        *frame = None;
                    }
                }
            }
        }
    }

    fn kind(&self) -> &'static str {
        match self.children {
            Children::Base(_) => "leaf",
            Children::Recursive(_) => "merge",
        }
    }
}

impl Partition {
    fn check(self, plan: &RunPlan<Self>) -> PipelineResult<()> {
        plan.check_partition(self.chunk_count)?;
        if self.leaf_width > self.chunk_count {
            return Err(PinError::Partition.into());
        }
        let _ = NodeChildren::new(ChildKind::Base, usize::try_from(self.leaf_width)?)
            .map_err(|_| PinError::Partition)?;
        Ok(())
    }

    fn tree(self, plan: &RunPlan<Self>) -> PipelineResult<Vec<Step>> {
        self.check(plan)?;
        let Self {
            chunk_count,
            leaf_width,
        } = self;
        let mut steps = Vec::new();
        let mut level = Vec::new();
        let mut start = 0_u32;
        while start < chunk_count {
            let end = start
                .checked_add(leaf_width)
                .ok_or(PinError::Partition)?
                .min(chunk_count);
            level.push(steps.len());
            steps.push(Step {
                interval: [start, end],
                level: 0,
                children: Children::Base(usize::try_from(start)?..usize::try_from(end)?),
            });
            start = end;
        }
        let mut height = 0_usize;
        while level.len() > 1 {
            height = height.checked_add(1).ok_or(PinError::Partition)?;
            let mut next = Vec::new();
            for group in level.chunks(MAX_NODE_CHILDREN) {
                match *group {
                    [only] => next.push(only),
                    [first, .., last] => {
                        let [start, _] = steps.get(first).ok_or(PinError::Partition)?.interval;
                        let [_, end] = steps.get(last).ok_or(PinError::Partition)?.interval;
                        next.push(steps.len());
                        steps.push(Step {
                            interval: [start, end],
                            level: height,
                            children: Children::Recursive(group.to_vec()),
                        });
                    }
                    [] => return Err(PinError::Partition.into()),
                }
            }
            level = next;
        }
        Ok(steps)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperimentalInputs {
    #[serde(flatten)]
    producer: ProducerInputs<Partition>,
    #[serde(flatten)]
    node: NodeBuildInputs,
    reference_merge: Option<ReferenceMerge>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceMerge {
    pins: PathBuf,
    bundle: PathBuf,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Index {
    format_epoch: u32,
    namespace: String,
    root_pin: RootPin,
    chunk_count: u32,
    leaf_width: u32,
    plan: RunPlan<Partition>,
    frame_jef: bool,
    base_chunk_prove_seconds: Vec<f64>,
    base_shapes: Vec<Value>,
    nodes: Vec<Value>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Pins {
    inventory_sha256: String,
    root_pin: RootPin,
    expected_output: Vec<u8>,
}

struct SavedBlock {
    files: BundleFiles,
    index: Index,
    pins: Pins,
}

impl ExperimentalInputs {
    fn read(path: &Path) -> PipelineResult<Self> {
        Ok(serde_json::from_slice(&fs::read(path)?)?)
    }
}

fn execution_plan(
    plan: &RunPlan<Partition>,
    frame_jef: bool,
) -> Result<RunPlan<Partition>, PinError> {
    let plan = super::execution_plan(plan, frame_jef)?;
    check_node_output(&plan.expected_output)?;
    Ok(plan)
}

fn check_node_output(output: &[u8]) -> Result<(), PinError> {
    if output.len() > NODE_OUTPUT_BYTES {
        return Err(PinError::Results);
    }
    Ok(())
}

fn output_hex(statement: &[u8], expected: &[u8], include: usize) -> Result<String, PinError> {
    if statement != expected {
        return Err(PinError::Results);
    }
    Ok(hex::encode(
        statement.get(..include).ok_or(PinError::Results)?,
    ))
}

#[expect(
    clippy::print_stderr,
    reason = "census reports survive a guest refusal"
)]
fn log_census(case: &str, interval: [u32; 2], report: &Value) {
    eprintln!(
        "{}",
        json!({"case": case, "interval": interval, "census": report})
    );
}

impl ReferenceMerge {
    fn census(self, suite: HashSuite, parent: &Path) -> PipelineResult<Value> {
        let fixture =
            CheckedFixture::load(suite, &parent.join(self.pins), &parent.join(self.bundle))?;
        let node = load_node(&fixture.files, &fixture.rows)?;
        let public = fixture.files.read(&node_path(2, "public.bin"))?;
        let advice = fixture.files.read(&node_path(2, "advice.bin"))?;
        let children = node_children(&advice).map_err(wire_error)?;
        if children.kind() != ChildKind::Recursive || children.get() != 2 {
            return Err(PinError::Partition.into());
        }
        let (report, geometry) = node.census_scoped(&public, &advice);
        let interval = [0, fixture.index.chunk_count];
        log_census("reference-merge", interval, &report);
        let geometry = geometry.map_err(node_error)?;
        let frame = fixture.files.read(&node_path(2, "frame.bin"))?;
        let (verified, _) = node
            .verify_scoped_frame(&frame, &public, &advice, &geometry)
            .map_err(node_error)?;
        expect_interval(verified.receipt(), interval)?;
        Ok(report)
    }
}

fn node_error(error: Box<dyn Error + Send + Sync>) -> Box<dyn Error> {
    error
}

fn load_node(
    files: &BundleFiles,
    rows: &Roles<RegistrationDescriptor>,
) -> PipelineResult<HostNode> {
    Ok(HostNode::load(
        GuestImage {
            elf: files.read("node/image.elf")?,
            traps: String::from_utf8(files.read("node/traps.txt")?)?,
        },
        NodeKind::Upper,
        rows.node.clone(),
        Some(&files.read("node/key.bin")?),
    )?
    .prepared)
}

/// Proves the base partition and executes the first one- and two-child leaves and a reference merge.
#[expect(clippy::print_stderr, reason = "base shapes belong in the census log")]
pub fn census(suite: HashSuite, inputs: &Path, output: &Path) -> PipelineResult<Value> {
    let args = ExperimentalInputs::read(inputs)?;
    let reference_merge = args
        .reference_merge
        .ok_or(PinError::MissingReferenceMerge)?;
    let parent = inputs.parent().ok_or(PinError::Inventory)?;
    let mut producer = args.producer;
    producer.plan = execution_plan(&producer.plan, producer.frame_jef)?;
    let plan = &producer.plan;
    let count = plan.partition.chunk_count;
    let _ = plan.partition.tree(plan)?;
    let merge = reference_merge.census(suite, parent)?;
    let mut partition = producer.prove_for_nodes(suite, parent, output, count)?;
    let rows = scoped_rows(partition.row)?;
    let chunks = partition.files.requests(count)?;
    let requests = chunks.parse()?;
    let node = partition::build_node(
        &mut partition.files,
        &mut args.node.builder(),
        &rows,
        &requests,
    )?;
    let shapes = &node.base_shapes;
    eprintln!(
        "{}",
        json!({"base_shapes": shapes, "base_chunk_prove_seconds": partition.base_chunk_seconds})
    );
    let scopes = NodeScopes::new(partition.base.admission(), &rows.node).map_err(wire_error)?;
    let mut cases = Vec::new();
    let mut first_refusal = None;
    for width in [1, 2] {
        let children = chunks
            .wires(0..width)?
            .map(AdviceChild::Base)
            .collect::<Vec<_>>();
        let advice = fixture_advice(&children, &scopes)?;
        let input = node_input(&node.context, 0..width, advice)?;
        let (mut report, result) = node.image.census_scoped(&input.public, &input.advice);
        report["base_shapes"] = json!(shapes.get(..width).ok_or(PinError::Partition)?);
        report["advice_bytes"] = json!(input.advice.len());
        if let Err(error) = result {
            report["refusal"] = json!(error.to_string());
            if width == 1 {
                first_refusal = Some(error);
            }
        }
        let end = u32::try_from(width)?;
        log_census("leaf", [0, end], &report);
        cases.push(report);
    }
    let census = json!({"leaves": cases, "reference_merge": merge, "base_shapes": shapes, "base_chunk_prove_seconds": partition.base_chunk_seconds});
    partition.files.put_json("census.json", &census)?;
    if let Some(error) = first_refusal {
        return Err(node_error(error));
    }
    Ok(census)
}

/// Proves the block partition and its scoped counted tree.
pub fn prove(suite: HashSuite, inputs: &Path, output: &Path) -> PipelineResult<Value> {
    let started = Instant::now();
    let args = ExperimentalInputs::read(inputs)?;
    args.producer.plan.partition.check(&args.producer.plan)?;
    let parent = inputs.parent().ok_or(PinError::Inventory)?;
    let prepared = PreparedBlock::new(args.producer)?;
    check_node_output(&prepared.execution_plan.expected_output)?;
    let staging = staging_directory(output)?;
    let staged_bundle = staging.path().join("bundle");
    let PreparedBlock {
        mut producer,
        execution_plan,
    } = prepared;
    let plan = std::mem::replace(&mut producer.plan, execution_plan);
    let partition =
        producer.prove_for_nodes(suite, parent, &staged_bundle, plan.partition.chunk_count)?;
    let base = BlockBase {
        files: partition.files,
        rows: scoped_rows(partition.row)?,
        base_pin: partition.base_pin,
        base_chunk_prove_seconds: partition.base_chunk_seconds,
        plan,
        execution_plan: producer.plan,
        frame_jef: producer.frame_jef,
    };
    let receipt = base.prove_nodes(args.node.builder(), staging.path(), started)?;
    publish(staging.path(), output)?;
    Ok(receipt)
}

struct BlockBase {
    files: BundleFiles,
    rows: Roles<RegistrationDescriptor>,
    base_pin: RootPin,
    base_chunk_prove_seconds: Vec<f64>,
    plan: RunPlan<Partition>,
    execution_plan: RunPlan<Partition>,
    frame_jef: bool,
}

/// Proves a new Node tree over the base chunks in a caller-pinned block bundle.
pub fn prove_from(
    suite: HashSuite,
    inputs: &Path,
    output: &Path,
    pins: &Path,
    bundle: &Path,
) -> PipelineResult<Value> {
    let started = Instant::now();
    let builder: NodeBuildInputs = serde_json::from_slice(&fs::read(inputs)?)?;
    let staging = staging_directory(output)?;
    let staged_bundle = staging.path().join("bundle");
    let base = BlockBase::load_for_nodes(suite, pins, bundle, &staged_bundle)?;
    let receipt = base.prove_nodes(builder.builder(), staging.path(), started)?;
    publish(staging.path(), output)?;
    Ok(receipt)
}

/// Checks a saved root against the pinned roles, execution, interval and output.
pub fn verify(
    suite: HashSuite,
    pins: &Path,
    bundle: &Path,
    trusted_node_key: &[u8],
) -> PipelineResult<Value> {
    verify_loaded(SavedBlock::load(pins, bundle)?, suite, trusted_node_key)
}

/// Verifies a scoped block using the caller's base key digest and the installed Node key.
/// The caller also supplies the expected public output.
pub fn verify_with_pin(
    pin: &RootPin,
    trusted_node_key: &[u8],
    expected_output: &[u8],
    bundle: &Path,
) -> PipelineResult<Value> {
    let bundle = bundle.canonicalize()?;
    let inventory_sha256 = sha256(&fs::read(checked_path(&bundle, "SHA256SUMS")?)?);
    let files = partition::load_inventory(&bundle, &inventory_sha256)?;
    let descriptor = files.read("base/descriptor.bin")?;
    let admitted = Role::Base.experimental_policy().admit(&descriptor)?;
    let suite = admitted.descriptor().hash_suite();
    let pins = Pins {
        root_pin: pin.clone(),
        inventory_sha256,
        expected_output: expected_output.to_vec(),
    };
    verify_loaded(
        SavedBlock::from_inventory(files, pins)?,
        suite,
        trusted_node_key,
    )
}

fn verify_loaded(
    saved: SavedBlock,
    suite: HashSuite,
    trusted_node_key: &[u8],
) -> PipelineResult<Value> {
    let started = Instant::now();
    let SavedBlock { files, index, pins } = &saved;
    let plan = execution_plan(&index.plan, index.frame_jef)?;
    let count = index.chunk_count;
    let rows = scoped_rows(base_row(suite)?)?;
    let key = files.read("base/key.bin")?;
    let roles = saved.roles(&rows, &key, trusted_node_key)?;
    let (execution, identity) = execution(
        &files.read("base/image.elf")?,
        &files.read("base/advice.bin")?,
        &plan,
        roles.base.admission(),
        &key,
    )?;
    // The first request records the cutter's selected RAM exponent.
    let first_wire = files.read(&chunk_path(0, "request.bin"))?;
    let first_context = files.read(&chunk_path(0, "context.bin"))?;
    let first = Request::parse(&first_wire, &first_context).map_err(wire_error)?;
    saved.check_request(&first, 0, &rows.base, &key, &execution, &identity)?;
    let digest = roles.node.key().ok_or(PinError::Key(Role::Node))?.digest();
    let context = super::super::fixture::node_context(&first, &rows.base, digest)?;
    if context != files.read("node/context.bin")? {
        return Err(PinError::Results.into());
    }
    let output_hex = hex::encode(&pins.expected_output);
    let (root_index, frame, geometry) = saved.checked_root(&output_hex)?;
    let input = node_input(
        &context,
        0..usize::try_from(count)?,
        files.read(&node_path(root_index, "advice.bin"))?,
    )?;
    let verified = verify_root_with_replay(
        &RootVerification {
            chunk_context: &first_context,
            chunk_request: &first_wire,
            base_descriptor: &rows.base.encode(),
            node_key: trusted_node_key,
            pin: &pins.root_pin,
        },
        &frame,
        Role::Base.experimental_policy().continuation,
        RecursionPolicy::Experimental,
        Some(
            geometry
                .frame_input(&input.public, &input.advice)
                .map_err(node_error)?,
        ),
    )
    .map_err(|error| -> Box<dyn Error> {
        if error == RootError::Incomplete {
            PinError::Partition.into()
        } else {
            error.into()
        }
    })?;
    let receipt = verified.interval.receipt();
    if receipt.right
        != (Port::Completion {
            final_pc: plan.halt_pc,
        })
        || input.public != files.read(&node_path(root_index, "public.bin"))?
        || receipt.to_bytes()? != files.read(&node_path(root_index, "receipt.bin"))?
    {
        return Err(PinError::Results.into());
    }
    Ok(json!({
        "root_interval": [0, count], "output_hex": output_hex,
        "verified_inventory_sha256": pins.inventory_sha256,
        "verify_seconds": started.elapsed().as_secs_f64(),
    }))
}

/// Executes saved Nodes without proving and writes each one's exact per-symbol row profile.
pub fn profile(
    suite: HashSuite,
    pins: &Path,
    bundle: &Path,
    output: &Path,
    nodes: &[usize],
) -> PipelineResult<Value> {
    let pins: Pins = serde_json::from_slice(&fs::read(pins)?)?;
    let files = partition::load_inventory(bundle, &pins.inventory_sha256)?;
    let rows = scoped_rows(base_row(suite)?)?;
    let node = load_node(&files, &rows)?;
    let elf = files.read("node/image.elf")?;
    fs::create_dir_all(output)?;
    let mut reports = Vec::new();
    for &index in nodes {
        let public = files.read(&node_path(index, "public.bin"))?;
        let advice = files.read(&node_path(index, "advice.bin"))?;
        let started = Instant::now();
        let (report, result, profile) =
            node.profile_scoped(&public, &advice, Some(PcProfile::new(&elf)?));
        let profile = profile.ok_or(PinError::Results)?;
        let (profile, edges) = profile.finish();
        fs::write(output.join(format!("node-{index}.tsv")), profile)?;
        fs::write(output.join(format!("node-{index}-edges.tsv")), edges)?;
        let _ = result.map_err(node_error)?;
        reports.push(json!({
            "node": index,
            "census": report,
            "seconds": started.elapsed().as_secs_f64(),
        }));
    }
    let summary = json!({ "nodes": reports });
    fs::write(
        output.join("census.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    Ok(summary)
}

#[cfg(test)]
#[path = "saved_tree_tests.rs"]
mod saved_tree_tests;

#[cfg(test)]
mod eth_block;

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "the test plan must be valid JSON")]
mod tests;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the child fixtures must prove and verify"
)]
mod children {
    use super::{eth_block, sha256, tests::block_plan, BlockBase};
    use crate::aggregator::{encode, verify_using, AdviceChild, NodeRoute, NodeScopes};
    use crate::block_stream::CHUNK_CAP;
    use crate::continuation::{KeyRoute, Request};
    use crate::envelope::Reader;
    use crate::guest::{CensusGuestBuilder, GuestBuilder};
    use crate::recursion_union::{padded_blob, Phase, ADMISSION};
    use crate::scoped_eth::block::prove_base_with_policy;
    use crate::scoped_eth::{base_row, fixture::node_context, scoped_rows, Role};
    use crate::tree::{fixture_advice, node_input};
    use crate::{CpuNodeProver, NodeProver, RecursionPolicy};
    use binary_jolt_verifier::{
        admission::{
            descriptor::admission::CONTINUATION_ADVICE_CHUNK_CAP, Admission, DescriptorPolicy,
        },
        hash_suite::HashSuite,
        join::{group::NodeKind, union::decode_output},
        proof::stream::list::{self, List},
    };
    use common::constants::RAM_START_ADDRESS;
    use serde_json::json;
    use std::{env, fs, path::PathBuf};
    use tempfile::TempDir;

    // keep: (e) a Keccak production base child verifies only under its own scope and context
    #[test]
    fn keccak_production_child_verifies_only_under_its_suite() {
        let directory = TempDir::new().unwrap();
        let root = directory.path();
        let write = |name, bytes: &[u8]| {
            fs::write(root.join(name), bytes).unwrap();
            sha256(bytes)
        };
        let mut plan = block_plan(3, 1, 8);
        plan.expected_output = 14_u64.to_le_bytes().to_vec();
        plan.halt_pc = RAM_START_ADDRESS + 0x210;
        let inputs = json!({
            "plan": plan,
            "elf": "fixture.elf",
            "elf_sha256": write("fixture.elf", &eth_block::partition_elf(false)),
            "advice": "advice.bin",
            "advice_sha256": write("advice.bin", &1_u64.to_le_bytes()),
        });
        let _ = write("inputs.json", &serde_json::to_vec(&inputs).unwrap());
        let inputs = root.join("inputs.json");
        let proved = prove_base_with_policy(
            HashSuite::Keccak256,
            &inputs,
            &root.join("output"),
            Role::Base.experimental_policy(),
        )
        .unwrap();
        let mut base = BlockBase::from_flat(proved).unwrap();
        base.frame().unwrap();
        let frames = base.files.requests(3).unwrap();
        let requests = frames.parse().unwrap();
        let (first, keccak) = (requests.first().unwrap(), &base.rows);
        assert_eq!(keccak.base.hash_suite(), HashSuite::Keccak256);
        let sha3 = scoped_rows(base_row(HashSuite::Sha3_256).unwrap()).unwrap();
        assert!(node_context(first, &sha3.base, &[7; 32]).is_err());
        let context = node_context(first, &keccak.base, &[7; 32]).unwrap();
        let children: Vec<_> = frames.wires(0..2).unwrap().map(AdviceChild::Base).collect();
        let sha3_base = Role::Base.experimental_admission(&sha3.base).unwrap();
        let sha3_scopes = NodeScopes::new(&sha3_base, &sha3.node).unwrap();
        assert!(fixture_advice(&children, &sha3_scopes).is_err());
        let base_admission = Role::Base.experimental_admission(&keccak.base).unwrap();
        let scopes = NodeScopes::new(&base_admission, &keccak.node).unwrap();
        let advice = fixture_advice(&children, &scopes).unwrap();
        let input = node_input(&context, 0..2, advice).unwrap();
        let route = NodeRoute::Admitted(&scopes);
        let verify = |advice: &[u8]| verify_using(&input.public, advice, route, |_| {});
        let verified = verify(&input.advice).unwrap();
        let receipt = verified.receipt();
        assert_eq!(
            (receipt.start, receipt.end, &receipt.context),
            (0, 2, &context)
        );
        let mut items = List::read(&input.advice, 0, 2, input.advice.len()).unwrap();
        let mut reader = Reader::new(items.item().unwrap().1);
        let _ = reader.word().unwrap();
        let descriptor = padded_blob(&mut reader).unwrap();
        let wrong = sha3.base.encode();
        let offset = descriptor.as_ptr().addr() - input.advice.as_ptr().addr();
        let mut tampered = input.advice.clone();
        tampered[offset..offset + descriptor.len()].copy_from_slice(&wrong);
        assert_eq!(verify(&tampered).err(), Some(74));

        let digest = keccak.base.digest().0;
        let find = |prefix: &[u8]| {
            prefix
                .windows(digest.len())
                .position(|window| window == digest)
                .unwrap()
                + prefix.as_ptr().addr()
                - input.advice.as_ptr().addr()
        };
        for index in 0..2 {
            if index != 0 {
                reader = Reader::new(items.item().unwrap().1);
                let _ = reader.word().unwrap();
            }
            let body = padded_blob(&mut reader).unwrap();
            let request = Request::parse_embedded(body, |_| Ok(())).unwrap();
            let key = find(request.key);
            let proof = find(request.proof);
            for prefixes in [&[key][..], &[proof], &[key, proof]] {
                let mut tampered = input.advice.clone();
                for &offset in prefixes {
                    tampered[offset..offset + digest.len()].copy_from_slice(&sha3.base.digest().0);
                }
                assert!(verify(&tampered).is_err());
            }
            let _ = padded_blob(&mut reader).unwrap();
            assert!(reader.empty());
        }
        items.finish().unwrap();

        let admission = Admission::admit(Role::Base.experimental_policy(), descriptor).unwrap();
        let other = Admission::admit(Role::Base.experimental_policy(), &wrong).unwrap();
        let mut cache = None;
        first
            .with_cached_parameters(&mut cache, KeyRoute::Framed(&admission), |_, _| {})
            .unwrap();
        assert_eq!(
            first.with_cached_parameters(&mut cache, KeyRoute::Framed(&other), |_, _| {}),
            Err(74),
        );

        // keep: (b) aligned advice rejects trailing certificate bytes before child verification.
        let successor = requests.get(1).unwrap();
        let mut certificate = successor.incoming.as_ref().unwrap().certificate.to_vec();
        certificate.push(0);
        let frame = successor.replace_certificate(&certificate).unwrap();
        let advice = encode(&[AdviceChild::Base(&frame)], false, route).unwrap();
        let input = node_input(&context, 1..2, advice).unwrap();
        let result = verify_using(&input.public, &input.advice, route, |phase| {
            assert!(!matches!(phase, Phase::Verify(_)));
        });
        assert_eq!(result.err(), Some(83));
    }

    // keep: (a) only the opt-in image verifies the block and its recursive children
    #[test]
    #[ignore = "run in release with LLVM_OBJDUMP set to build the guest and prove two Nodes"]
    fn generic_release_guest_verifies_recursive_children() {
        let directory = TempDir::new().unwrap();
        let root = directory.path();
        let write = |name, bytes: &[u8]| {
            fs::write(root.join(name), bytes).unwrap();
            sha256(bytes)
        };
        let mut plan = block_plan(3, 1, 8);
        plan.expected_output = 14_u64.to_le_bytes().to_vec();
        plan.halt_pc = RAM_START_ADDRESS + 0x210;
        let inputs = json!({
            "plan": plan,
            "elf": "fixture.elf",
            "elf_sha256": write("fixture.elf", &eth_block::partition_elf(false)),
            "advice": "advice.bin",
            "advice_sha256": write("advice.bin", &1_u64.to_le_bytes()),
        });
        let _ = write("inputs.json", &serde_json::to_vec(&inputs).unwrap());
        let proved = prove_base_with_policy(
            HashSuite::Sha3_256,
            &root.join("inputs.json"),
            &root.join("output"),
            Role::Base.experimental_policy(),
        )
        .unwrap();
        let mut base = BlockBase::from_flat(proved).unwrap();
        base.frame().unwrap();
        let frames = base.files.requests(3).unwrap();
        let requests = frames.parse().unwrap();
        let target =
            env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.to_path_buf(), PathBuf::from);
        let mut builder = CensusGuestBuilder {
            target: target.join("generic-release-node"),
            build_runner: "/usr/bin/env".into(),
            llvm_objdump: env::var_os("LLVM_OBJDUMP").unwrap().into(),
        };
        let mut prover = CpuNodeProver;
        let admission = Role::Base.experimental_admission(&base.rows.base).unwrap();
        let scopes = NodeScopes::new(&admission, &base.rows.node).unwrap();
        {
            let guest = builder.build().unwrap();
            let release = prover
                .load(guest, NodeKind::Upper, base.rows.node.clone(), None)
                .unwrap();
            let context = node_context(&requests[0], &base.rows.base, &release.digest).unwrap();
            let children = frames
                .wires(0..1)
                .unwrap()
                .map(AdviceChild::Base)
                .collect::<Vec<_>>();
            let input =
                node_input(&context, 0..1, fixture_advice(&children, &scopes).unwrap()).unwrap();
            assert!(
                CpuNodeProver::prepare(&release.prepared, &input.public, &input.advice).is_err()
            );
            let (report, result) = release.prepared.census_scoped(&input.public, &input.advice);
            assert!(result.is_err());
            assert_eq!(report["guest_status"], ADMISSION, "{report}");
            assert!(report["phases"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| { matches!(row["phase"].as_str(), Some("None" | "Some(Setup)")) }));
        }
        let image = prover
            .load(
                builder.build_for(RecursionPolicy::Experimental).unwrap(),
                NodeKind::Upper,
                base.rows.node.clone(),
                None,
            )
            .unwrap();
        let context =
            node_context(requests.first().unwrap(), &base.rows.base, &image.digest).unwrap();
        let leaves = [0..1, 1..2].map(|interval| {
            let children: Vec<_> = frames
                .wires(interval.clone())
                .unwrap()
                .map(AdviceChild::Base)
                .collect();
            let first_leaf = interval.start == 0;
            let input = node_input(
                &context,
                interval,
                fixture_advice(&children, &scopes).unwrap(),
            )
            .unwrap();
            if first_leaf {
                use crate::node::HostNode;
                use binary_jolt_isa::DecodeMode;
                use binary_jolt_prover::prover::ProverPreprocessing;
                use binary_jolt_verifier::{
                    admission::descriptor::RegistrationDescriptor, whir::WhirBits,
                };

                let first = &requests[0];
                let reject = |guest: &HostNode, public: &[u8], advice: &[u8], limit, replayed| {
                    let mut items = List::read(advice, 0, 1, advice.len()).unwrap();
                    let mut reader = Reader::new(items.item().unwrap().1);
                    let _ = reader.word().unwrap();
                    let admission = Admission::admit(
                        DescriptorPolicy::with_continuations(limit),
                        padded_blob(&mut reader).unwrap(),
                    )
                    .unwrap();
                    let child =
                        Request::parse_embedded(padded_blob(&mut reader).unwrap(), |_| Ok(()))
                            .unwrap();
                    let mut cache = None;
                    assert_eq!(
                        child.with_cached_parameters(
                            &mut cache,
                            KeyRoute::Framed(&admission),
                            |_, _| {}
                        ),
                        Err(74)
                    );
                    // The trace exponent is checked against the row before key replay.
                    assert_eq!(cache.is_some(), replayed);
                    let scopes = NodeScopes::new(&admission, &base.rows.node).unwrap();
                    let route = NodeRoute::Admitted(&scopes);
                    let mut phases = Vec::new();
                    assert_eq!(
                        verify_using(public, advice, route, |phase| phases.push(phase)).err(),
                        Some(74)
                    );
                    assert_eq!(phases, [Phase::Setup, Phase::Prepare(0)]);
                    let (report, result) = guest.census_scoped(public, advice);
                    assert!(result.is_err());
                    assert_eq!(report["guest_status"], 74, "{report}");
                    assert_eq!(
                        report["phases"].as_array().unwrap().last().unwrap()["phase"],
                        "Some(Prepare(0))",
                        "{report}"
                    );
                };
                assert_eq!(first.chunk_cap, CHUNK_CAP);
                let capped = prover
                    .load(
                        builder.build_capped(CHUNK_CAP - 1).unwrap(),
                        NodeKind::Upper,
                        base.rows.node.clone(),
                        None,
                    )
                    .unwrap();
                let limited = node_context(first, &base.rows.base, &capped.digest).unwrap();
                let limited = node_input(&limited, 0..1, input.advice.clone()).unwrap();
                reject(
                    &capped.prepared,
                    &limited.public,
                    &limited.advice,
                    CHUNK_CAP - 1,
                    true,
                );

                let [mut trace, mut ram, mut chunks, mut advice_bytes] =
                    std::array::from_fn(|_| base.rows.base.fields().clone());
                trace.sizes.trace_bits &= !(1 << first.log_T.get());
                ram.sizes.ram_bits &= !(1 << first.genesis_log_ram);
                chunks.statement_caps.chunk_count_max = first.chunk_cap - 1;
                advice_bytes.statement_caps.advice_bytes_max =
                    first.identity.region().byte_length() - 1;
                for (fields, replayed) in [
                    (trace, false),
                    (ram, true),
                    (chunks, true),
                    (advice_bytes, true),
                ] {
                    let configuration = fields.configuration;
                    let row = RegistrationDescriptor::new(fields).unwrap();
                    let admission = Role::Base.experimental_admission(&row).unwrap();
                    let (pp, _) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
                        &eth_block::partition_elf(false),
                        plan.memory(),
                        DecodeMode::DataHoles,
                        (),
                        configuration.ap(),
                        configuration,
                        &admission,
                    )
                    .unwrap();
                    let mut advice = input.advice.clone();
                    let mut replace = |old: &[u8], new: &[u8]| {
                        let start = advice
                            .windows(old.len())
                            .position(|bytes| bytes == old)
                            .unwrap();
                        advice[start..start + old.len()].copy_from_slice(new);
                    };
                    replace(&base.rows.base.encode(), &row.encode());
                    replace(first.key, &pp.key().unwrap().to_bytes());
                    replace(&base.rows.base.digest().0, &row.digest().0);
                    reject(
                        &image.prepared,
                        &input.public,
                        &advice,
                        CONTINUATION_ADVICE_CHUNK_CAP,
                        replayed,
                    );
                }
            }
            let request =
                CpuNodeProver::prepare(&image.prepared, &input.public, &input.advice).unwrap();
            let proof = prover.dispatch(&image.prepared, request).unwrap();
            CpuNodeProver::verify(&image.prepared, proof).unwrap().frame
        });
        let children = leaves
            .each_ref()
            .map(|leaf| AdviceChild::Recursive(leaf.as_slice()));
        let input =
            node_input(&context, 0..2, fixture_advice(&children, &scopes).unwrap()).unwrap();
        let mut items = List::read(&input.advice, 0, 2, input.advice.len()).unwrap();
        let (_, first) = items.item().unwrap();
        let (_, second) = items.item().unwrap();
        let mut injected = first[..8].to_vec();
        crate::recursion_union::blob(&mut injected, &base.rows.base.encode());
        injected.extend_from_slice(&first[8..]);
        let tampered = list::encode(&[&injected, second], 2, usize::MAX).unwrap();
        let bad = node_input(&context, 0..2, tampered).unwrap();
        assert!(CpuNodeProver::prepare(&image.prepared, &bad.public, &bad.advice).is_err());
        let root = CpuNodeProver::prepare(&image.prepared, &input.public, &input.advice).unwrap();
        let receipt = decode_output(&root.statement.device.outputs).unwrap();
        assert_eq!(
            (receipt.start, receipt.end, receipt.context),
            (0, 2, context)
        );
    }
}
