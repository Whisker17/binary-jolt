//! Produce and verify the Ethereum block base bundle.

use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

use binary_jolt_arith::TraceExponent;
use binary_jolt_prover::prover::advice_identity;
use binary_jolt_verifier::{
    admission::{
        bounds::{ContextBound, MAX_PUBLIC_IO_WORDS},
        descriptor::RegistrationDescriptor,
        Admission, DescriptorPolicy,
    },
    advice::AdviceIdentity,
    format::FORMAT_EPOCH,
    hash_suite::HashSuite,
    join::{ChunkBytes, ExecutionStatement, VerifiedJoinEvent},
    preprocessing::VerifierPreprocessing,
    statement::Statement,
    whir::WhirBits,
};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use crate::{
    block_stream::{scoped::prepare_genesis, CHUNK_CAP},
    continuation::request::decode_statement,
    guest::fixture::{BundleFiles, RunPlan},
    PipelineResult,
};

use super::{
    base_row, chunk_path, key_for_row,
    partition::{self, BasePackage, ProducerInputs},
    PinError, Role, RootPin,
};

mod publish;
use publish::publish;

#[cfg(feature = "scoped-eth")]
mod experimental;
#[cfg(feature = "scoped-eth")]
pub use experimental::{census, profile, prove, prove_from, verify, verify_with_pin};
#[cfg(feature = "node-row-profile")]
pub use experimental::{profile_leaves, profile_node, LeafProfile};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
struct Partition {
    chunk_count: u32,
    #[serde(default = "default_leaf_width")]
    leaf_width: u32,
}

const fn default_leaf_width() -> u32 {
    1
}

fn execution_plan(
    plan: &RunPlan<Partition>,
    frame_jef: bool,
) -> Result<RunPlan<Partition>, PinError> {
    let layout = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        ..plan.memory()
    })
    .map_err(|_| PinError::Results)?;
    let size = usize::try_from(layout.max_output_size).map_err(|_| PinError::Results)?;
    let output_len = plan.expected_output.len();
    if output_len > size {
        return Err(PinError::Results);
    }
    let encoded_len = if frame_jef { size } else { output_len };
    let _ = ContextBound::io_words(0, encoded_len, MAX_PUBLIC_IO_WORDS)
        .map_err(|_| PinError::Results)?;
    let mut plan = plan.clone();
    if frame_jef {
        let additional = size.checked_sub(output_len).ok_or(PinError::Results)?;
        plan.expected_output
            .try_reserve(additional)
            .map_err(|_| PinError::Results)?;
        plan.expected_output.resize(size, 0);
    }
    Ok(plan)
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Index {
    format_epoch: u32,
    namespace: String,
    base: RootPin,
    plan: RunPlan<Partition>,
    frame_jef: bool,
    base_chunk_prove_seconds: Vec<f64>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Pins {
    inventory_sha256: String,
    base: RootPin,
    elf_sha256: String,
    expected_output: Vec<u8>,
    halt_pc: u64,
}

/// Saved chunk proofs and independent pins for one block.
pub struct ProvedBlock {
    files: BundleFiles,
    row: RegistrationDescriptor,
    index: Index,
    pins: Pins,
    execution_plan: RunPlan<Partition>,
}

impl ProvedBlock {
    pub fn receipt(&self) -> Value {
        json!({
            "chunks": self.index.plan.partition.chunk_count,
            "elf_sha256": self.pins.elf_sha256,
            "inventory_sha256": self.pins.inventory_sha256,
            "base_chunk_prove_seconds": self.index.base_chunk_prove_seconds,
        })
    }
}

/// Proves all base chunks and saves their files in `output/bundle` and pins in `output/pins.json`.
pub fn prove_base(suite: HashSuite, inputs: &Path, output: &Path) -> PipelineResult<ProvedBlock> {
    prove_base_with_policy(suite, inputs, output, DescriptorPolicy::release())
}

/// Proves a block under the caller's explicit descriptor policy.
pub fn prove_base_with_policy(
    suite: HashSuite,
    inputs: &Path,
    output: &Path,
    policy: DescriptorPolicy,
) -> PipelineResult<ProvedBlock> {
    let producer = serde_json::from_slice(&fs::read(inputs)?)?;
    let parent = inputs.parent().ok_or(PinError::Inventory)?;
    PreparedBlock::new(producer)?.prove(suite, parent, output, policy)
}

struct PreparedBlock {
    producer: ProducerInputs<Partition>,
    execution_plan: RunPlan<Partition>,
}

impl PreparedBlock {
    fn new(producer: ProducerInputs<Partition>) -> Result<Self, PinError> {
        producer
            .plan
            .check_partition(producer.plan.partition.chunk_count)?;
        let execution_plan = execution_plan(&producer.plan, producer.frame_jef)?;
        Ok(Self {
            producer,
            execution_plan,
        })
    }

    fn prove(
        self,
        suite: HashSuite,
        parent: &Path,
        output: &Path,
        policy: DescriptorPolicy,
    ) -> PipelineResult<ProvedBlock> {
        let Self {
            mut producer,
            execution_plan,
        } = self;
        let plan = std::mem::replace(&mut producer.plan, execution_plan);
        let staging = staging_directory(output)?;
        let partition = producer.prove(
            suite,
            policy,
            parent,
            &staging.path().join("bundle"),
            plan.partition.chunk_count,
        )?;
        let mut files = partition.files;
        let index = Index {
            format_epoch: FORMAT_EPOCH,
            namespace: "Production".to_owned(),
            base: partition.base_pin,
            plan,
            frame_jef: producer.frame_jef,
            base_chunk_prove_seconds: partition.base_chunk_seconds,
        };
        files.put_json("index.json", &index)?;
        let pins = Pins {
            inventory_sha256: partition::write_inventory(&files)?,
            base: index.base.clone(),
            elf_sha256: files
                .hashes
                .get("base/image.elf")
                .ok_or(PinError::Inventory)?
                .clone(),
            expected_output: index.plan.expected_output.clone(),
            halt_pc: index.plan.halt_pc,
        };
        fs::write(
            staging.path().join("pins.json"),
            serde_json::to_vec_pretty(&pins)?,
        )?;
        publish(staging.path(), output)?;
        files.root = output.join("bundle").canonicalize()?;
        Ok(ProvedBlock {
            files,
            row: partition.row,
            index,
            pins,
            execution_plan: producer.plan,
        })
    }
}

fn staging_directory(output: &Path) -> PipelineResult<TempDir> {
    let destination = if output.is_dir() {
        output
    } else {
        output
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    };
    fs::create_dir_all(destination)?;
    Ok(tempfile::tempdir_in(destination)?)
}

fn execution(
    elf: &[u8],
    advice: &[u8],
    plan: &RunPlan<Partition>,
    admission: &Admission,
    key: &[u8],
) -> PipelineResult<(ExecutionStatement, AdviceIdentity)> {
    let row = admission.selected_row();
    let statement = prepare_genesis(
        elf,
        plan.memory(),
        row.fields().configuration,
        plan.expected_output.clone(),
        admission,
        key,
    )?;
    let identity = advice_identity(&statement.device.memory_layout, advice)?;
    Ok((
        ExecutionStatement {
            statement,
            n_max: CHUNK_CAP,
        },
        identity,
    ))
}

/// Checks the pinned inventory, verifies every proof and seam, and authenticates the halt and output.
pub fn verify_flat(
    suite: HashSuite,
    pins: &Path,
    bundle: &Path,
    observe: impl FnMut(VerifiedJoinEvent<'_>),
) -> PipelineResult<Value> {
    verify_flat_with_policy(suite, pins, bundle, DescriptorPolicy::release(), observe)
}

/// Verifies the pinned proofs under the caller's explicit descriptor policy.
pub fn verify_flat_with_policy(
    suite: HashSuite,
    pins: &Path,
    bundle: &Path,
    policy: DescriptorPolicy,
    observe: impl FnMut(VerifiedJoinEvent<'_>),
) -> PipelineResult<Value> {
    let started = Instant::now();
    ProvedBlock::load(suite, pins, bundle)?.verify(policy, observe, started)
}

impl ProvedBlock {
    fn load(suite: HashSuite, pins: &Path, bundle: &Path) -> PipelineResult<Self> {
        let pins = serde_json::from_slice(&fs::read(pins)?)?;
        Self::load_pinned(suite, pins, bundle)
    }

    fn load_pinned(suite: HashSuite, pins: Pins, bundle: &Path) -> PipelineResult<Self> {
        let row = base_row(suite)?;
        let files = partition::load_inventory(bundle, &pins.inventory_sha256)?;
        let index: Index = files.read_json("index.json")?;
        if index.format_epoch != FORMAT_EPOCH {
            return Err(PinError::Epoch.into());
        }
        if index.namespace != "Production" {
            return Err(PinError::Namespace.into());
        }
        index
            .plan
            .check_partition(index.plan.partition.chunk_count)?;
        let count = index.plan.partition.chunk_count;
        if index.base != pins.base
            || index.plan.expected_output != pins.expected_output
            || index.plan.halt_pc != pins.halt_pc
            || index.base_chunk_prove_seconds.len() != usize::try_from(count)?
        {
            return Err(PinError::Results.into());
        }
        // The four base files and the index were inventoried alongside two
        // members per chunk and one certificate per cut. Every required name
        // is read through the inventory before the join.
        let members = usize::try_from(count)?
            .checked_mul(3)
            .and_then(|members| members.checked_add(4))
            .ok_or(PinError::Inventory)?;
        if files.hashes.len() != members {
            return Err(PinError::Inventory.into());
        }
        if files.hashes.get("base/image.elf") != Some(&pins.elf_sha256) {
            return Err(PinError::Inventory.into());
        }
        let execution_plan = execution_plan(&index.plan, index.frame_jef)?;
        Ok(Self {
            files,
            row,
            index,
            pins,
            execution_plan,
        })
    }

    fn verify(
        &self,
        policy: DescriptorPolicy,
        mut observe: impl FnMut(VerifiedJoinEvent<'_>),
        started: Instant,
    ) -> PipelineResult<Value> {
        let Self {
            files,
            row,
            pins,
            execution_plan: plan,
            ..
        } = self;
        let base = CheckedBase::read(files, plan, row, &pins.base, policy)?;
        let package = base.package();
        let mut chunk_time = Duration::ZERO;
        let mut join_time = Duration::ZERO;
        package.verify_observed(
            &base.preprocessing,
            &base.execution,
            pins.halt_pc,
            |event| {
                match event {
                    VerifiedJoinEvent::Chunk { duration, .. } => chunk_time += duration,
                    VerifiedJoinEvent::Seam { duration, .. } => join_time += duration,
                }
                observe(event);
            },
        )?;
        let mut hasher = Sha256::new();
        let mut proof_bytes = 0_u64;
        for chunk in &package.chunks {
            proof_bytes = proof_bytes
                .checked_add(u64::try_from(chunk.proof.len())?)
                .ok_or(PinError::Results)?;
            hasher.update(chunk.proof);
        }
        Ok(json!({
            "status": "pass",
            "verified": true,
            "output_checked": true,
            "wall_s": started.elapsed().as_secs_f64(),
            "chunk_s": chunk_time.as_secs_f64(),
            "join_s": join_time.as_secs_f64(),
            "proof_bytes": proof_bytes,
            "chunks": plan.partition.chunk_count,
            "aggregate_sha256": hex::encode(hasher.finalize()),
            "elf_sha256": pins.elf_sha256,
            "inventory_sha256": pins.inventory_sha256,
            "output_hex": hex::encode(&pins.expected_output),
        }))
    }
}

struct CheckedBase {
    #[cfg(feature = "scoped-eth")]
    key: Vec<u8>,
    preprocessing: VerifierPreprocessing<WhirBits>,
    execution: ExecutionStatement,
    advice: AdviceIdentity,
    chunks: Vec<(Statement, Vec<u8>)>,
    certificates: Vec<Vec<u8>>,
}

impl CheckedBase {
    fn read(
        files: &BundleFiles,
        plan: &RunPlan<Partition>,
        row: &RegistrationDescriptor,
        pin: &RootPin,
        policy: DescriptorPolicy,
    ) -> PipelineResult<Self> {
        let descriptor = files.read("base/descriptor.bin")?;
        if descriptor != row.encode() {
            return Err(PinError::Descriptor(Role::Base).into());
        }
        let key = files.read("base/key.bin")?;
        let admission = Admission::admit(policy, &descriptor)?;
        let base_key = key_for_row(&key, row, &admission)?;
        if !pin.matches(&base_key) {
            return Err(PinError::Key(Role::Base).into());
        }
        let preprocessing = VerifierPreprocessing::committed(base_key, (), &admission);
        let (execution, advice) = {
            let elf = files.read("base/image.elf")?;
            let advice = files.read("base/advice.bin")?;
            execution(&elf, &advice, plan, &admission, &key)?
        };
        let count = plan.partition.chunk_count;
        let trace = TraceExponent::try_from(u64::from(plan.trace_exponent))
            .map_err(|_| PinError::Partition)?;
        let mut chunks = Vec::new();
        let mut certificates = Vec::new();
        for index in 0..count {
            let statement = decode_statement(
                &files.read(&chunk_path(index, "statement.bin"))?,
                &execution.statement,
                preprocessing.program().metadata(),
                trace,
                index,
                count,
                execution.n_max,
            )
            .map_err(|_| PinError::Partition)?;
            let proof = files.read(&chunk_path(index, "proof.bin"))?;
            chunks.push((statement, proof));
            if index != 0 {
                certificates.push(files.read(&chunk_path(index, "predecessor.bin"))?);
            }
        }
        Ok(Self {
            #[cfg(feature = "scoped-eth")]
            key,
            preprocessing,
            execution,
            advice,
            chunks,
            certificates,
        })
    }

    fn package(&self) -> BasePackage<'_> {
        BasePackage {
            chunks: self
                .chunks
                .iter()
                .map(|(statement, proof)| ChunkBytes { statement, proof })
                .collect(),
            certificates: self.certificates.iter().map(Vec::as_slice).collect(),
            advice: &self.advice,
        }
    }
}

// keep: (e) both policies prove and verify the same bucketed production chunk
#[cfg(all(test, feature = "test-utils", feature = "scoped-eth"))]
#[test]
#[ignore = "requires block 26437503, the production guest and the archived run plan"]
fn production_chunk_uses_bucket_ceilings_under_both_policies() -> PipelineResult<()> {
    use crate::{
        block_stream::{StreamEvent, StreamPurpose},
        guest::fixture::checked_read,
    };
    use binary_jolt_verifier::proof::advised_record_counts;
    use std::env;

    let inputs: ProducerInputs<Partition> =
        serde_json::from_slice(&fs::read(env::var("BINARY_JOLT_BLOCK_INPUTS")?)?)?;
    let plan = execution_plan(&inputs.plan, true)?;
    let elf = checked_read(
        Path::new(&env::var("BINARY_JOLT_SHAPES_ELF")?),
        "c040eb49567e0d4d4f444303e1dd8b97b343e75d1e1fd92f4001962701e04298",
    )?;
    let advice = postcard::to_stdvec(&checked_read(
        Path::new(&env::var("BINARY_JOLT_BLOCK_INPUT")?),
        "9c14a0461008936bc0e47bb129c5fea0d15a543b8696af28e7503513674935c5",
    )?)?;
    let row = base_row(HashSuite::Sha3_256)?;
    let first = |admission: Admission| -> PipelineResult<Vec<u8>> {
        let request = plan.partitioned_request(&elf, &advice, row.fields().configuration);
        let mut proved = None;
        let result = request.run_admitted(&admission, StreamPurpose::Flat(None), |event| {
            let StreamEvent::Chunk(publication) = event else {
                return Err("no first chunk".into());
            };
            assert_eq!(
                publication.key,
                include_bytes!(
                    "../../../binary-jolt-verifier/src/statement/bigint/shapes/block-key.bin"
                )
            );
            let key = key_for_row(publication.key, &row, &admission)?;
            let verifier = VerifierPreprocessing::committed(key, (), &admission);
            let statement = publication.statement(0)?;
            let wire = publication.proof(0)?;
            let [live, ceilings, placed, bound] =
                advised_record_counts(wire, &verifier, statement)?;
            assert_ne!(live, ceilings);
            assert_eq!(placed, ceilings);
            assert_eq!(bound, live);
            proved = Some(wire.to_vec());
            // Publication follows receipt verification.
            Err("first chunk verified".into())
        });
        if let Some(wire) = proved {
            assert_eq!(
                result.err().map(|e| e.to_string()).as_deref(),
                Some("first chunk verified")
            );
            return Ok(wire);
        }
        result?;
        Err("no verified chunk".into())
    };
    assert_eq!(
        first(Role::Base.experimental_admission(&row)?)?,
        first(Admission::admit(
            DescriptorPolicy::release(),
            &row.encode()
        )?)?,
    );
    Ok(())
}
