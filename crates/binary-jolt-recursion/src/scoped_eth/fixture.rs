use std::{
    cell::RefCell,
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use binary_jolt_prover::prover::advice_identity;
use binary_jolt_verifier::{
    admission::descriptor::RegistrationDescriptor,
    format::FORMAT_EPOCH,
    hash_suite::HashSuite,
    join::{
        group::{ContextKeys, IntervalReceipt, NodeKind, Port},
        ExecutionStatement,
    },
    key::ProgramKey,
    preprocessing::VerifierPreprocessing,
    whir::WhirBits,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    aggregator::{AdviceChild, NodeScopes},
    block_stream::{replay_scoped_base, StreamEvent, StreamPurpose, CHUNK_CAP},
    continuation::{KeyRoute, Request},
    guest::{
        fixture::{
            checked_read, inspect_proof, inspect_verification, single_result, BundleFiles,
            CutObservation, FixtureExecution, ObservedCounts, RunPlan, SingleStatement,
        },
        CensusGuestBuilder, GuestImage,
    },
    node::{HostNode, ScopedNodeGeometry},
    recursion_root::{verify_root_with_replay, with_group_context_on, RootError},
    recursion_union::Child,
    tree::{fixture_advice, measured_node, node_case, node_input},
    PipelineResult, RecursionPolicy, RootVerification,
};

use super::{
    base_row, expect_interval, node_path,
    partition::{self, BasePackage, NodeBuildInputs, ProducerInputs, ProvedPartition},
    scoped_rows, sha256, FixturePartition, PinError, Role, Roles, RootPin,
};

pub struct CheckedRoles {
    pub base: VerifierPreprocessing<WhirBits>,
    pub node: VerifierPreprocessing<WhirBits>,
}

impl CheckedRoles {
    /// Admits the base key under the root pin and uses the trusted Node key.
    pub fn load(
        rows: &Roles<RegistrationDescriptor>,
        pin: &RootPin,
        descriptors: Roles<&[u8]>,
        keys: Roles<&[u8]>,
        trusted_node_key: &[u8],
    ) -> PipelineResult<Self> {
        if keys.node != trusted_node_key {
            return Err(PinError::Key(Role::Node).into());
        }
        let load = |role| -> PipelineResult<_> {
            let row = rows.get(role);
            if *descriptors.get(role) != row.encode() {
                return Err(PinError::Descriptor(role).into());
            }
            let admission = role.experimental_admission(row)?;
            let key =
                ProgramKey::from_bytes_descriptor(&(), row.digest(), keys.get(role), &admission)
                    .map_err(|_| PinError::Key(role))?;
            if role == Role::Base && !pin.matches(&key) {
                return Err(PinError::Key(Role::Base).into());
            }
            Ok(VerifierPreprocessing::committed(key, (), &admission))
        };
        Ok(Self {
            base: load(Role::Base)?,
            node: load(Role::Node)?,
        })
    }
}

impl RunPlan {
    pub(crate) fn chunk_count(&self) -> PipelineResult<u32> {
        let [[origin, left], [right, end]] = self.partition.leaf_intervals;
        if origin != 0 || left == 0 || left != right || right >= end || end < 3 {
            return Err(PinError::Partition.into());
        }
        self.check_partition(end)?;
        Ok(end)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureInputs {
    #[serde(flatten)]
    block: ProducerInputs<FixturePartition>,
    #[serde(flatten)]
    node: NodeBuildInputs,
    single_advice: PathBuf,
    single_advice_sha256: String,
    single_expected_output: Vec<u8>,
    single_halt_pc: u64,
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BundleIndex {
    format_epoch: u32,
    namespace: String,
    root_pin: RootPin,
    pub(super) chunk_count: u32,
    leaf_intervals: [[u32; 2]; 2],
    plan: RunPlan,
    case_results: Value,
    flat_advised_single: Value,
}

#[derive(Deserialize)]
struct FixturePins {
    inventory_sha256: String,
    #[serde(flatten)]
    index: BundleIndex,
}

pub(super) fn node_context(
    first: &Request<'_>,
    scope: &RegistrationDescriptor,
    key: &[u8; 32],
) -> PipelineResult<Vec<u8>> {
    Ok(with_group_context_on(
        first,
        ContextKeys::Node(key),
        KeyRoute::Framed(&Role::Base.experimental_admission(scope)?),
        |group, common, parameters| {
            group
                .canonical_context(parameters, Some(common))
                .map_err(|_| RootError::Context)
        },
    )?)
}

/// Base proofs and advice for a scoped fixture, before building recursive Node proofs.
pub struct ProvedBase {
    plan: RunPlan,
    rows: Roles<RegistrationDescriptor>,
    files: BundleFiles,
    base: VerifierPreprocessing<WhirBits>,
    base_pin: RootPin,
    flat_advised_single: Value,
    base_rows: usize,
    single_rows: usize,
    builder: CensusGuestBuilder,
}

impl ProvedBase {
    /// Replay and verify the base partition, reporting the geometry used by the fixture inspector.
    pub fn inspect(&self) -> PipelineResult<Vec<Value>> {
        let requests = self.files.requests(self.plan.chunk_count()?)?;
        let (_, shapes) = verify_base(
            &self.files,
            &self.plan,
            &self.rows.base,
            &self.base,
            &requests.parse()?,
            (
                &self.files.read("base/image.elf")?,
                &self.files.read("base/key.bin")?,
            ),
            true,
        )?;
        Ok(shapes)
    }
}

/// Prove the partitioned execution and its flat Single under the approved block descriptor.
pub fn prove_base(suite: HashSuite, inputs: &Path, output: &Path) -> PipelineResult<ProvedBase> {
    let args: FixtureInputs = serde_json::from_slice(&fs::read(inputs)?)?;
    let count = args.block.plan.chunk_count()?;
    let root = inputs.parent().ok_or(PinError::Inventory)?;
    let single_advice = checked_read(&root.join(args.single_advice), &args.single_advice_sha256)?;
    let ProvedPartition {
        row,
        mut files,
        base,
        base_key_bytes,
        base_pin,
        elf,
        base_rows,
        ..
    } = args.block.prove_for_nodes(suite, root, output, count)?;
    let rows = scoped_rows(row)?;
    let base_config = rows.base.fields().configuration;
    let mut single = None;
    let mut single_execution =
        FixtureExecution::new(args.block.plan.trace_limit, args.single_halt_pc);
    args.block
        .plan
        .request(
            &elf,
            &single_advice,
            args.single_expected_output,
            base_config,
        )
        .run_admitted(
            base.admission(),
            StreamPurpose::Flat(Some(&mut single_execution)),
            |event| {
                let StreamEvent::Chunk(publication) = event else {
                    return Ok(());
                };
                if publication.chunks.len() != 1 {
                    return Err(PinError::Partition.into());
                }
                let statement = publication.statement(0)?;
                if statement.continuation.is_some()
                    || publication.certificate(0)?.is_some()
                    || publication.key != base_key_bytes
                    || single.is_some()
                {
                    return Err(PinError::Results.into());
                }
                single = Some((
                    SingleStatement {
                        device: statement.device.clone(),
                        n_max: publication.advice.n_max(),
                        halt_pc: args.single_halt_pc,
                    },
                    publication.proof(0)?.to_vec(),
                ));
                Ok(())
            },
        )?;
    let (statement, proof) = single.ok_or(PinError::Results)?;
    let statement_bytes = serde_json::to_vec_pretty(&statement)?;
    files.put("flat-advised-single/statement.json", &statement_bytes)?;
    files.put("flat-advised-single/proof.bin", &proof)?;
    files.put("flat-advised-single/advice.bin", &single_advice)?;
    let flat_advised_single = single_result(
        &base,
        &rows.node,
        &base_pin,
        &statement,
        &statement_bytes,
        &proof,
        &single_advice,
    )?;
    Ok(ProvedBase {
        plan: args.block.plan,
        rows,
        files,
        base,
        base_pin,
        flat_advised_single,
        base_rows,
        single_rows: single_execution.rows,
        builder: args.node.builder(),
    })
}

/// Produces a bundle and its inventory. An independent operator supplies the pins for verification.
pub fn prove(suite: HashSuite, inputs: &Path, output: &Path) -> PipelineResult<Value> {
    let started = Instant::now();
    let ProvedBase {
        plan,
        rows,
        mut files,
        base,
        base_pin,
        flat_advised_single,
        base_rows,
        single_rows,
        mut builder,
    } = prove_base(suite, inputs, output)?;
    let count = plan.chunk_count()?;
    let mut chunk_frames = files.requests(count)?;
    let node = {
        let requests = chunk_frames.parse()?;
        partition::build_node(&mut files, &mut builder, &rows, &requests)?
    };
    let scopes = NodeScopes::new(base.admission(), &rows.node).map_err(super::wire_error)?;
    let [left, right] = plan.partition.leaf_intervals;
    let mut node_cases = Vec::new();
    let mut leaves = Vec::new();
    for (index, interval @ [start, end]) in [left, right].into_iter().enumerate() {
        let range = usize::try_from(start)?..usize::try_from(end)?;
        let advice = {
            let children: Vec<_> = chunk_frames
                .wires(range.clone())?
                .map(AdviceChild::Base)
                .collect();
            fixture_advice(&children, &scopes)?
        };
        chunk_frames.release(range);
        let node_case = measured_node(
            &mut files,
            (index, interval),
            &node.image,
            &node.context,
            advice,
            None,
        )?;
        leaves.push(node_case.frame);
        node_cases.push(node_case.summary);
    }
    drop(chunk_frames);
    let advice = {
        let children: Vec<_> = leaves
            .iter()
            .map(|frame| AdviceChild::Recursive(frame.as_slice()))
            .collect();
        fixture_advice(&children, &scopes)?
    };
    drop(leaves);
    let root_case = measured_node(
        &mut files,
        (2, [0, count]),
        &node.image,
        &node.context,
        advice,
        None,
    )?;
    node_cases.push(root_case.summary);
    let case_results = json!({"nodes": node_cases, "flat_join": "verified", "base_replay_rows": base_rows, "single_replay_rows": single_rows});
    let leaf_intervals = plan.partition.leaf_intervals;
    let index = BundleIndex {
        format_epoch: FORMAT_EPOCH,
        namespace: "Provisional".to_owned(),
        root_pin: base_pin,
        chunk_count: count,
        leaf_intervals,
        plan,
        case_results,
        flat_advised_single,
    };
    files.put_json("index.json", &index)?;
    let inventory_sha256 = partition::write_inventory(&files)?;
    Ok(json!({
        "index": index, "inventory_sha256": inventory_sha256,
        "artifacts": files.hashes, "prove_seconds": started.elapsed().as_secs_f64(),
    }))
}

fn verify_base<P>(
    files: &BundleFiles,
    plan: &RunPlan<P>,
    row: &RegistrationDescriptor,
    base: &VerifierPreprocessing<WhirBits>,
    requests: &[Request<'_>],
    (elf, key): (&[u8], &[u8]),
    inspect: bool,
) -> PipelineResult<(usize, Vec<Value>)> {
    let count = u32::try_from(requests.len())?;
    let advice = files.read("base/advice.bin")?;
    let base_config = row.fields().configuration;
    let cut_ends = requests
        .iter()
        .take(requests.len().saturating_sub(1))
        .scan(0_usize, |start, request| {
            let next = request
                .statement
                .continuation
                .as_ref()
                .and_then(|continuation| continuation.t_c())
                .and_then(|rows| usize::try_from(rows).ok())
                .filter(|&rows| rows != 0)
                .and_then(|rows| start.checked_add(rows));
            Some(next.ok_or(PinError::Partition).inspect(|&end| *start = end))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let replay = replay_scoped_base(
        plan.partitioned_request(elf, &advice, base_config),
        base.admission(),
        key,
        FixtureExecution::new(plan.trace_limit, plan.halt_pc),
        inspect.then_some(cut_ends.as_slice()),
    )?;
    let expected_advice = advice_identity(&replay.genesis.device.memory_layout, &advice)?;
    let execution = ExecutionStatement {
        statement: replay.genesis,
        n_max: CHUNK_CAP,
    };
    let package = BasePackage::checked(
        files,
        requests,
        row,
        key,
        &execution,
        plan.trace_exponent,
        &expected_advice,
    )?;
    let mut intervals = Vec::new();
    let mut cut = 0_usize;
    let ends = cut_ends.into_iter().chain([replay.rows]);
    for (index, (request, end)) in (0..count).zip(requests.iter().zip(ends)) {
        if cut >= end
            || end > replay.rows
            || (index == count - 1
                && request
                    .statement
                    .continuation
                    .as_ref()
                    .is_some_and(|chunk| chunk.t_c().is_some()))
        {
            return Err(PinError::Partition.into());
        }
        if inspect {
            intervals.push([cut, end]);
        }
        cut = end;
    }
    let ((), admitted) =
        inspect_verification(inspect, || package.verify(base, &execution, plan.halt_pc))?;
    if admitted.len() != intervals.len() || admitted.len() != replay.cuts.len() {
        return Err(PinError::Results.into());
    }
    let shapes = intervals
        .into_iter()
        .zip(replay.cuts)
        .zip(admitted)
        .enumerate()
        .map(|(index, ((interval @ [start, end], observed), admitted))| {
            let chunk = package.chunks.get(index).ok_or(PinError::Partition)?;
            inspect_proof(
                json!({"case_id": format!("chunk-{index}"), "proof_sha256": sha256(chunk.proof),
                    "source_interval": interval, "interval": [index, index + 1]}),
                end - start,
                observed,
                admitted,
            )
        })
        .collect::<PipelineResult<_>>()?;
    Ok((replay.rows, shapes))
}

/// Checked role identities and a hash-verified inventory, shared by the fixture consumers.
pub struct CheckedFixture {
    pub(super) files: BundleFiles,
    pub(super) index: BundleIndex,
    roles: CheckedRoles,
    pub(super) rows: Roles<RegistrationDescriptor>,
    inventory_sha256: String,
}

impl CheckedFixture {
    pub fn load(suite: HashSuite, pins: &Path, bundle: &Path) -> PipelineResult<Self> {
        let pins: FixturePins = serde_json::from_slice(&fs::read(pins)?)?;
        let files = partition::load_inventory(bundle, &pins.inventory_sha256)?;
        let index: BundleIndex = files.read_json("index.json")?;
        if index.format_epoch != FORMAT_EPOCH {
            return Err(PinError::Epoch.into());
        }
        if index.namespace != "Provisional" {
            return Err(PinError::Namespace.into());
        }
        if index != pins.index
            || index.chunk_count != index.plan.chunk_count()?
            || index.leaf_intervals != index.plan.partition.leaf_intervals
        {
            return Err(PinError::Results.into());
        }
        let rows = scoped_rows(base_row(suite)?)?;
        let node_key = files.read("node/key.bin")?;
        let roles = CheckedRoles::load(
            &rows,
            &index.root_pin,
            Roles {
                base: &files.read("base/descriptor.bin")?,
                node: &files.read("node/descriptor.bin")?,
            },
            Roles {
                base: &files.read("base/key.bin")?,
                node: &node_key,
            },
            &node_key,
        )?;
        files.check_inventory(index.chunk_count, 3, true)?;
        Ok(Self {
            files,
            index,
            roles,
            rows,
            inventory_sha256: pins.inventory_sha256,
        })
    }

    pub fn roles(&self) -> &CheckedRoles {
        &self.roles
    }

    pub fn verify(&self, inspect: bool) -> PipelineResult<Value> {
        let started = Instant::now();
        let files = &self.files;
        let index = &self.index;
        let plan = &index.plan;
        let count = index.chunk_count;
        let elf = files.read("base/image.elf")?;
        let key = files.read("base/key.bin")?;
        let base_config = self.rows.base.fields().configuration;
        let chunk_frames = files.requests(count)?;
        let requests = chunk_frames.parse()?;
        let first = requests.first().ok_or(PinError::Partition)?;
        let (base_rows, mut shapes) = verify_base(
            files,
            plan,
            &self.rows.base,
            &self.roles.base,
            &requests,
            (&elf, &key),
            inspect,
        )?;
        let statement_bytes = files.read("flat-advised-single/statement.json")?;
        let statement: SingleStatement = serde_json::from_slice(&statement_bytes)?;
        let single_advice = files.read("flat-advised-single/advice.bin")?;
        let single_proof = files.read("flat-advised-single/proof.bin")?;
        let mut single_replay = replay_scoped_base(
            plan.request(
                &elf,
                &single_advice,
                statement.device.outputs.clone(),
                base_config,
            ),
            self.roles.base.admission(),
            &key,
            FixtureExecution::new(plan.trace_limit, statement.halt_pc),
            inspect.then_some(&[]),
        )?;
        if statement.device != single_replay.genesis.device {
            return Err(PinError::Results.into());
        }
        let (single, admitted) = inspect_verification(inspect, || {
            single_result(
                &self.roles.base,
                &self.rows.node,
                &index.root_pin,
                &statement,
                &statement_bytes,
                &single_proof,
                &single_advice,
            )
        })?;
        if inspect {
            let [admitted] = <[_; 1]>::try_from(admitted).map_err(|_| PinError::Results)?;
            shapes.push(inspect_proof(
                json!({"case_id": "flat-advised-single", "proof_sha256": sha256(&single_proof),
                    "source_interval": [0, single_replay.rows], "interval": [0, 1]}),
                single_replay.rows,
                single_replay.cuts.pop().ok_or(PinError::Results)?,
                admitted,
            )?);
        }
        let node_key = files.read("node/key.bin")?;
        let node = HostNode::load(
            GuestImage {
                elf: files.read("node/image.elf")?,
                traps: String::from_utf8(files.read("node/traps.txt")?)?,
            },
            NodeKind::Upper,
            self.rows.node.clone(),
            Some(&node_key),
        )?;
        let context = node_context(first, &self.rows.base, &node.digest)?;
        if context != files.read("node/context.bin")? {
            return Err(PinError::Results.into());
        }
        let root_verification = RootVerification {
            chunk_context: first.context,
            chunk_request: &files.read(&super::chunk_path(0, "request.bin"))?,
            base_descriptor: &self.rows.base.encode(),
            node_key: &node_key,
            pin: &index.root_pin,
        };
        let mut previous: Option<IntervalReceipt> = None;
        let mut frames = Vec::new();
        let mut node_cases = Vec::new();
        let scopes = NodeScopes::new(self.roles.base.admission(), &self.rows.node)
            .map_err(super::wire_error)?;
        let [left, right] = index.leaf_intervals;
        let root = [0, count];
        for (ordinal, interval @ [start, end]) in [left, right, root].into_iter().enumerate() {
            let children: Vec<_> = if interval == root {
                frames
                    .iter()
                    .map(|frame: &Vec<u8>| AdviceChild::Recursive(frame.as_slice()))
                    .collect()
            } else {
                chunk_frames
                    .wires(usize::try_from(start)?..usize::try_from(end)?)?
                    .map(AdviceChild::Base)
                    .collect()
            };
            let expected = fixture_advice(&children, &scopes)?;
            let input = node_input(
                &context,
                usize::try_from(start)?..usize::try_from(end)?,
                expected,
            )?;
            if input.public != files.read(&node_path(ordinal, "public.bin"))?
                || input.advice != files.read(&node_path(ordinal, "advice.bin"))?
            {
                return Err(PinError::Results.into());
            }
            let geometry: ScopedNodeGeometry =
                files.read_json(&node_path(ordinal, "geometry.json"))?;
            let frame = files.read(&node_path(ordinal, "frame.bin"))?;
            let ((verified, proof), admitted) = inspect_verification(inspect, || {
                if interval == root {
                    let replay = geometry
                        .frame_input(&input.public, &input.advice)
                        .map_err(|error| -> Box<dyn Error> { error })?;
                    let verified = verify_root_with_replay(
                        &root_verification,
                        &frame,
                        Role::Base.experimental_policy().continuation,
                        RecursionPolicy::Experimental,
                        Some(replay),
                    )?;
                    let child = Child::parse(&frame).map_err(super::wire_error)?;
                    Ok((verified.interval, child.proof()))
                } else {
                    node.prepared
                        .verify_scoped_frame(&frame, &input.public, &input.advice, &geometry)
                        .map_err(|error| -> Box<dyn Error> { error })
                }
            })?;
            let observed_counts = inspect.then(RefCell::<ObservedCounts>::default);
            let observed = node
                .prepared
                .replay_scoped(
                    &input.public,
                    &input.advice,
                    verified.receipt(),
                    observed_counts.as_ref(),
                )
                .map_err(|error| -> Box<dyn Error> { error })?;
            if geometry != observed {
                return Err(PinError::Results.into());
            }
            if let Some(observed_counts) = observed_counts {
                let [admitted] = <[_; 1]>::try_from(admitted).map_err(|_| PinError::Results)?;
                let counts = ObservedCounts {
                    m: observed.actual_m,
                    ..observed_counts.into_inner()
                };
                shapes.push(inspect_proof(
                    json!({"case_id": format!("node-{ordinal}"), "proof_sha256": sha256(proof),
                        "frame_sha256": sha256(&frame), "interval": interval}),
                    observed.executed_rows,
                    CutObservation {
                        counts,
                        ..CutObservation::default()
                    },
                    admitted,
                )?);
            }
            let receipt = verified.receipt();
            expect_interval(receipt, interval)?;
            if receipt.to_bytes()? != files.read(&node_path(ordinal, "receipt.bin"))?
                || (start == 0
                    && receipt.left
                        != (Port::Genesis {
                            entry_pc: self.roles.base.program().metadata().entry_pc,
                        }))
                || (end == count
                    && receipt.right
                        != (Port::Completion {
                            final_pc: plan.halt_pc,
                        }))
                || (interval == right
                    && previous
                        .as_ref()
                        .is_none_or(|left| left.right != receipt.left))
            {
                return Err(PinError::Partition.into());
            }
            previous = Some(receipt.clone());
            node_cases.push(node_case(interval, &frame, input.advice.len(), &geometry));
            frames.push(frame);
        }
        let cases = json!({"nodes": node_cases, "flat_join": "verified", "base_replay_rows": base_rows, "single_replay_rows": single_replay.rows});
        if cases != index.case_results || single != index.flat_advised_single {
            return Err(PinError::Results.into());
        }
        Ok(json!({
            "namespace": index.namespace, "root_pin": index.root_pin,
            "decoded_rows": { "base": format!("{:?}", self.rows.base.fields()), "node": format!("{:?}", self.rows.node.fields()) },
            "plan": plan, "chunk_count": count, "leaf_intervals": index.leaf_intervals, "root_interval": root,
            "verified_inventory_sha256": self.inventory_sha256, "artifacts": files.hashes,
            "case_results": cases, "flat_advised_single": single, "proof_geometries": shapes,
            "verify_seconds": started.elapsed().as_secs_f64(),
        }))
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the test uses a temporary producer input"
)]
mod tests {
    use super::{prove_base, HashSuite, PinError};
    use serde_json::json;
    use std::fs;
    use tempfile::TempDir;

    // keep: (d) the original fixture producer requires at least three chunks.
    #[test]
    fn fixture_refuses_a_two_chunk_partition() {
        let directory = TempDir::new().unwrap();
        let inputs = directory.path().join("inputs.json");
        let spec = json!({
            "elf": "absent", "elf_sha256": "",
            "advice": "absent", "advice_sha256": "", "node_target": "",
            "node_build_runner": "", "llvm_objdump": "",
            "single_advice": "absent", "single_advice_sha256": "",
            "single_expected_output": [], "single_halt_pc": 0,
            "plan": {
                "parent": "", "candidate": "", "commit": "", "tree": "", "rustc": "",
                "features": ["scoped-eth"], "memory": [0, 8, 0, 8, 256, 4096],
                "trace_exponent": 6, "trace_limit": 256, "ram_exponent": null,
                "leaf_intervals": [[0, 1], [1, 2]], "expected_output": [14], "halt_pc": 0,
            }
        });
        fs::write(&inputs, serde_json::to_vec(&spec).unwrap()).unwrap();
        let result = prove_base(HashSuite::Sha3_256, &inputs, &directory.path().join("out"));
        assert_eq!(
            result
                .err()
                .as_deref()
                .and_then(|error| error.downcast_ref()),
            Some(&PinError::Partition)
        );
    }
}
