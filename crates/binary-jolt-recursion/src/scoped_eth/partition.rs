#[cfg(feature = "scoped-eth")]
use binary_jolt_verifier::join::NoObserver;
use std::{
    collections::BTreeMap,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
};

#[cfg(feature = "scoped-eth")]
use super::Role;
#[cfg(feature = "scoped-eth")]
use binary_jolt_verifier::join::group::NodeKind;
use binary_jolt_verifier::{
    admission::{descriptor::RegistrationDescriptor, Admission, DescriptorPolicy},
    advice::{AdviceIdentity, AdvicePolicy},
    hash_suite::HashSuite,
    join::{compose, ChunkBytes, ExecutionStatement, FlatBytes, VerifiedJoinEvent},
    preprocessing::VerifierPreprocessing,
    whir::WhirBits,
};
use serde::Deserialize;
#[cfg(feature = "scoped-eth")]
use serde_json::Value;

use crate::{
    block_stream::{ChunkPublication, StreamEvent, StreamPurpose},
    continuation::request::encode_statement,
    guest::fixture::{checked_path, checked_read, BundleFiles, FixtureExecution, RunPlan},
    PipelineResult,
};

use super::{base_row, chunk_path, key_for_row, sha256, wire_error, PinError, RootPin};
#[cfg(feature = "scoped-eth")]
use super::{fixture::node_context, Roles};
#[cfg(feature = "scoped-eth")]
use crate::continuation::Request;
#[cfg(feature = "scoped-eth")]
use crate::{
    guest::{fixture::check_identity, CensusGuestBuilder},
    node::HostNode,
    tree::base_shapes,
    RecursionPolicy,
};

#[derive(Deserialize)]
pub(super) struct ProducerInputs<P> {
    pub(super) plan: RunPlan<P>,
    elf: PathBuf,
    elf_sha256: String,
    advice: PathBuf,
    advice_sha256: String,
    #[serde(default)]
    pub(super) frame_jef: bool,
}

#[cfg(feature = "scoped-eth")]
#[derive(Deserialize)]
pub(super) struct NodeBuildInputs {
    node_target: PathBuf,
    node_build_runner: PathBuf,
    llvm_objdump: PathBuf,
}

pub(super) struct ProvedPartition {
    pub(super) row: RegistrationDescriptor,
    pub(super) files: BundleFiles,
    #[cfg(feature = "scoped-eth")]
    pub(super) base: VerifierPreprocessing<WhirBits>,
    #[cfg(feature = "scoped-eth")]
    pub(super) base_key_bytes: Vec<u8>,
    pub(super) base_pin: RootPin,
    #[cfg(feature = "scoped-eth")]
    pub(super) elf: Vec<u8>,
    #[cfg(feature = "scoped-eth")]
    pub(super) base_rows: usize,
    pub(super) base_chunk_seconds: Vec<f64>,
}

impl<P> ProducerInputs<P> {
    pub(super) fn prove(
        &self,
        suite: HashSuite,
        policy: DescriptorPolicy,
        root: &Path,
        output: &Path,
        count: u32,
    ) -> PipelineResult<ProvedPartition> {
        self.prove_with(
            suite,
            policy,
            root,
            output,
            count,
            |files, publication, _, index| {
                let statement = publication.statement(usize::try_from(index)?)?;
                let statement = encode_statement(statement).map_err(wire_error)?;
                files.put(&chunk_path(index, "statement.bin"), &statement)
            },
        )
    }

    #[cfg(feature = "scoped-eth")]
    pub(super) fn prove_for_nodes(
        &self,
        suite: HashSuite,
        root: &Path,
        output: &Path,
        count: u32,
    ) -> PipelineResult<ProvedPartition> {
        self.prove_with(
            suite,
            Role::Base.experimental_policy(),
            root,
            output,
            count,
            |files, publication, row, index| {
                let request = publication.encode_in_scope(usize::try_from(index)?, count, row)?;
                files.put(&chunk_path(index, "context.bin"), request.context())?;
                files.put(&chunk_path(index, "request.bin"), request.request())
            },
        )
    }

    fn prove_with(
        &self,
        suite: HashSuite,
        policy: DescriptorPolicy,
        root: &Path,
        output: &Path,
        count: u32,
        save_statement: impl Fn(
            &mut BundleFiles,
            &ChunkPublication<'_>,
            &RegistrationDescriptor,
            u32,
        ) -> PipelineResult<()>,
    ) -> PipelineResult<ProvedPartition> {
        let elf = checked_read(&root.join(&self.elf), &self.elf_sha256)?;
        let advice = checked_read(&root.join(&self.advice), &self.advice_sha256)?;
        let advice = if self.frame_jef {
            postcard::to_stdvec(&advice)?
        } else {
            advice
        };
        let row = base_row(suite)?;
        let admission = &Admission::admit(policy, &row.encode())?;
        fs::create_dir(output)?;
        let mut files = BundleFiles {
            root: output.canonicalize()?,
            hashes: BTreeMap::new(),
        };
        files.put("base/image.elf", &elf)?;
        files.put("base/advice.bin", &advice)?;
        files.put("base/descriptor.bin", &row.encode())?;
        let base_config = row.fields().configuration;
        let request = self.plan.partitioned_request(&elf, &advice, base_config);
        let mut base_execution = FixtureExecution::new(self.plan.trace_limit, self.plan.halt_pc);
        let mut base_key_bytes = None;
        let mut base_chunk_seconds = Vec::with_capacity(usize::try_from(count)?);
        let purpose = StreamPurpose::Flat(Some(&mut base_execution));
        request.run_admitted(admission, purpose, |event| {
            let StreamEvent::Chunk(mut publication) = event else {
                return Ok(());
            };
            let index = publication.timing.index;
            let chunk_index = u32::try_from(index)?;
            if chunk_index >= count || base_key_bytes.is_some() {
                return Err(PinError::Partition.into());
            }
            base_chunk_seconds.push(publication.cpu_prove_seconds.ok_or(PinError::Results)?);
            files.put(
                &chunk_path(chunk_index, "proof.bin"),
                publication.proof(index)?,
            )?;
            save_statement(&mut files, &publication, &row, chunk_index)?;
            if let Some(cert) = publication.certificate(index)? {
                files.put(&chunk_path(chunk_index, "predecessor.bin"), cert)?;
            }
            publication.release_chunk(index);
            if publication.last {
                if chunk_index + 1 != count {
                    return Err(PinError::Partition.into());
                }
                files.put("base/key.bin", publication.key)?;
                base_key_bytes = Some(publication.key.to_vec());
            }
            Ok(())
        })?;
        let base_key_bytes = base_key_bytes.ok_or(PinError::Partition)?;
        let base_key = key_for_row(&base_key_bytes, &row, admission)?;
        let base_pin = RootPin::for_key(&base_key);
        Ok(ProvedPartition {
            row,
            files,
            #[cfg(feature = "scoped-eth")]
            base: VerifierPreprocessing::committed(base_key, (), admission),
            #[cfg(feature = "scoped-eth")]
            base_key_bytes,
            base_pin,
            #[cfg(feature = "scoped-eth")]
            elf,
            #[cfg(feature = "scoped-eth")]
            base_rows: base_execution.rows,
            base_chunk_seconds,
        })
    }
}

#[cfg(feature = "scoped-eth")]
impl NodeBuildInputs {
    pub(super) fn builder(self) -> CensusGuestBuilder {
        CensusGuestBuilder {
            target: self.node_target,
            build_runner: self.node_build_runner,
            llvm_objdump: self.llvm_objdump,
        }
    }
}

#[cfg(feature = "scoped-eth")]
pub(super) struct BuiltNode {
    pub(super) image: HostNode,
    pub(super) context: Vec<u8>,
    pub(super) base_shapes: Vec<Value>,
}

#[cfg(feature = "scoped-eth")]
pub(super) fn build_node(
    files: &mut BundleFiles,
    builder: &mut CensusGuestBuilder,
    rows: &Roles<RegistrationDescriptor>,
    requests: &[Request<'_>],
) -> PipelineResult<BuiltNode> {
    let base_shapes = base_shapes(requests, &rows.base)?;
    let guest = builder.build_for(RecursionPolicy::Experimental)?;
    files.put("node/descriptor.bin", &rows.node.encode())?;
    files.put("node/image.elf", &guest.elf)?;
    files.put("node/traps.txt", guest.traps.as_bytes())?;
    let node = HostNode::load(guest, NodeKind::Upper, rows.node.clone(), None)?;
    files.put("node/key.bin", &node.key)?;
    let first = requests.first().ok_or(PinError::Partition)?;
    let context = node_context(first, &rows.base, &node.digest)?;
    files.put("node/context.bin", &context)?;
    Ok(BuiltNode {
        image: node.prepared,
        context,
        base_shapes,
    })
}

pub(super) fn write_inventory(files: &BundleFiles) -> PipelineResult<String> {
    let mut inventory = String::new();
    for (path, hash) in &files.hashes {
        writeln!(inventory, "{hash}  {path}")?;
    }
    fs::write(files.root.join("SHA256SUMS"), &inventory)?;
    Ok(sha256(inventory.as_bytes()))
}

pub(super) fn load_inventory(bundle: &Path, expected: &str) -> PipelineResult<BundleFiles> {
    let root = bundle.canonicalize()?;
    let inventory = checked_read(&checked_path(&root, "SHA256SUMS")?, expected)?;
    let mut hashes = BTreeMap::new();
    for line in std::str::from_utf8(&inventory)?.lines() {
        let (hash, path) = line.split_once("  ").ok_or(PinError::Inventory)?;
        let mut digest = [0; 32];
        hex::decode_to_slice(hash, &mut digest).map_err(|_| PinError::Inventory)?;
        if hashes.insert(path.to_owned(), hash.to_owned()).is_some() {
            return Err(PinError::Inventory.into());
        }
    }
    Ok(BundleFiles { root, hashes })
}

pub(super) struct BasePackage<'a> {
    pub(super) chunks: Vec<ChunkBytes<'a>>,
    pub(super) certificates: Vec<&'a [u8]>,
    pub(super) advice: &'a AdviceIdentity,
}

#[cfg(feature = "scoped-eth")]
impl<'a> BasePackage<'a> {
    pub(super) fn checked(
        files: &BundleFiles,
        requests: &'a [Request<'a>],
        row: &RegistrationDescriptor,
        key: &[u8],
        execution: &ExecutionStatement,
        trace_exponent: u8,
        advice: &'a AdviceIdentity,
    ) -> PipelineResult<Self> {
        let count = u32::try_from(requests.len())?;
        let first = requests.first().ok_or(PinError::Partition)?;
        let genesis = &execution.statement;
        let mut chunks = Vec::new();
        let mut certificates = Vec::new();
        for (index, request) in (0..count).zip(requests) {
            if request.key != key
                || request.configuration != row.fields().configuration
                || request.chunk_count != count
                || request.chunk_cap != execution.n_max
                || request.statement.device != genesis.device
                || request.genesis_log_ram != first.genesis_log_ram
                || request.log_T.get() != trace_exponent
                || request
                    .statement
                    .continuation
                    .as_ref()
                    .is_none_or(|chunk| chunk.index() != index)
                || request.proof != files.read(&chunk_path(index, "proof.bin"))?
            {
                return Err(PinError::Partition.into());
            }
            check_identity(&request.identity, advice)?;
            if let Some(incoming) = &request.incoming {
                if incoming.certificate != files.read(&chunk_path(index, "predecessor.bin"))? {
                    return Err(PinError::Partition.into());
                }
                certificates.push(incoming.certificate);
            }
            chunks.push(ChunkBytes {
                statement: &request.statement,
                proof: request.proof,
            });
        }
        Ok(Self {
            chunks,
            certificates,
            advice,
        })
    }

    #[cfg(feature = "scoped-eth")]
    pub(super) fn verify(
        &self,
        base: &VerifierPreprocessing<WhirBits>,
        execution: &ExecutionStatement,
        halt_pc: u64,
    ) -> PipelineResult<()> {
        Ok(compose(
            FlatBytes {
                preprocessing: base,
                execution,
                chunks: &self.chunks,
                certificates: &self.certificates,
                policy: AdvicePolicy::Require,
                expected_advice: None,
                expected_halt_pc: Some(halt_pc),
            },
            NoObserver,
        )?)
    }
}

impl BasePackage<'_> {
    pub(super) fn verify_observed(
        &self,
        base: &VerifierPreprocessing<WhirBits>,
        execution: &ExecutionStatement,
        halt_pc: u64,
        observe: impl FnMut(VerifiedJoinEvent<'_>),
    ) -> PipelineResult<()> {
        Ok(compose(
            FlatBytes {
                preprocessing: base,
                execution,
                chunks: &self.chunks,
                certificates: &self.certificates,
                policy: AdvicePolicy::Require,
                expected_advice: Some(self.advice),
                expected_halt_pc: Some(halt_pc),
            },
            observe,
        )?)
    }
}
