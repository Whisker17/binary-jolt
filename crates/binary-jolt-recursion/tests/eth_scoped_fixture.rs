#![cfg(feature = "scoped-eth")]
#![expect(clippy::unwrap_used, reason = "the fixture has known valid inputs")]

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

use binary_jolt_arith::{integer::MOpcode, Configuration, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::ChunkBuilder,
    plane::BinaryJoltWitness,
    prover::{advice_identity, prove_with_untrusted_advice, ProverPreprocessing},
};
use binary_jolt_recursion::scoped_eth::{
    base_row, block, prove_base, sha256, CheckedRoles, PinError, ProvedBase, Role, Roles, RootPin,
};
use binary_jolt_trace::{adapt_with_keccak_records, Execution};
use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DomainError, RegistrationDescriptor},
        Admission, ContinuationPolicy, DescriptorPolicy,
    },
    advice::{AdviceError, AdviceIdentity, AdvicePolicy, CheckedAdvisedExecution},
    bitz::piop::RecordCounts,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::FORMAT_EPOCH,
    hash_suite::HashSuite,
    join::{
        compose, group::AdmittedChunk, ChunkBytes, ExecutionStatement, FlatBytes, JoinError,
        NoObserver, VerifiedJoinEvent,
    },
    preprocessing::VerifierPreprocessing,
    proof::{advised_single_header, inspect},
    statement::{CheckedInputs, PinnedIntegerRecipe, PinnedIntegerShape, Statement},
    verifier::{verify as verify_execution, ByteAdmission, Chunk, Single, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS, jolt_device::MemoryConfig, protected_words::ProtectedWords,
};
use jolt_program::execution::TraceInputs;
use jolt_riscv::JOLT_SUCCESS_WORD;
use serde_json::{json, Value};
use tempfile::TempDir;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[path = "../src/scoped_eth/block/experimental/eth_block.rs"]
mod eth_block;
use eth_block::partition_elf;

const SUITE: HashSuite = HashSuite::Sha3_256;

fn node_row() -> RegistrationDescriptor {
    rows::node().unwrap()
}

fn opt_in(row: &RegistrationDescriptor) -> DescriptorPolicy {
    DescriptorPolicy {
        continuation: ContinuationPolicy::Experimental {
            chunk_cap: row.fields().statement_caps.chunk_count_max,
        },
        ..DescriptorPolicy::release()
    }
}

fn memory() -> MemoryConfig {
    MemoryConfig {
        max_untrusted_advice_size: 8,
        stack_size: 256,
        heap_size: 256,
        program_size: Some(4096),
        ..MemoryConfig::default()
    }
}

fn preprocess(
    row: &RegistrationDescriptor,
    first_instruction: u32,
) -> ProverPreprocessing<WhirBits> {
    let elf = build_elf64(
        &[first_instruction, JOLT_SUCCESS_WORD],
        &[],
        StrtabOrder::GnuLd,
    );
    setup(row, &elf, memory()).0
}

fn setup(
    row: &RegistrationDescriptor,
    elf: &[u8],
    memory: MemoryConfig,
) -> (ProverPreprocessing<WhirBits>, MemoryConfig, ProtectedWords) {
    let configuration = row.fields().configuration;
    let node = row.is_advised_single();
    let policy = if node {
        DescriptorPolicy::experimental()
    } else {
        opt_in(row)
    };
    let (preprocessing, admitted) = ProverPreprocessing::new_advice_descriptor(
        elf,
        memory,
        DecodeMode::Strict,
        (),
        !node,
        configuration,
        &Admission::admit(policy, &row.encode()).unwrap(),
    )
    .unwrap();
    (
        preprocessing,
        admitted.memory_config(),
        admitted.protected_words().clone(),
    )
}

/// Traces an advised guest on `row` and adapts its records.
fn execute(
    row: &RegistrationDescriptor,
    elf: Vec<u8>,
    memory: MemoryConfig,
    advice: &[u8],
) -> (ProverPreprocessing<WhirBits>, Statement, Execution) {
    let (preprocessing, memory, protected) = setup(row, &elf, memory);
    let profile = row.fields().configuration.source_profile();
    let source = SourceTracerBackend::for_bytecode(preprocessing.bytecode(), DecodeMode::Strict)
        .with_protected_words(protected)
        .trace_keccak(
            &BinaryJoltProgram::from_elf_bytes_with_profile(elf, profile),
            TraceInputs::new(Vec::new(), advice.to_vec(), Vec::new(), memory),
        )
        .unwrap();
    let mut device = source.device;
    device.untrusted_advice.clear();
    let execution = adapt_with_keccak_records(
        preprocessing.bytecode(),
        &preprocessing.image(),
        &device.memory_layout,
        preprocessing.verifier().program().metadata().entry_pc,
        source.trace,
    )
    .unwrap();
    let statement = Statement {
        device,
        continuation: None,
    };
    (preprocessing, statement, execution)
}

fn prove_single(
    row: &RegistrationDescriptor,
) -> (
    ProverPreprocessing<WhirBits>,
    Statement,
    TraceExponent,
    Vec<u8>,
) {
    let elf = build_elf64(
        &[0x0030_0313, 0x0263_03b3, JOLT_SUCCESS_WORD],
        &[],
        StrtabOrder::GnuLd,
    );
    let (preprocessing, statement, execution) = execute(row, elf, memory(), &[0; 8]);
    let checked = CheckedInputs::of_statement(
        preprocessing.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(execution.log_T())).unwrap(),
        execution.log_K_ram,
        execution.final_pc(),
    )
    .unwrap();
    let witness = BinaryJoltWitness::from_facts_with_ports(
        checked.layout().clone(),
        preprocessing.shared_bytecode().clone(),
        &execution.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &execution.ports,
        &execution.straddles,
    )
    .unwrap();
    let proof = prove_with_untrusted_advice(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
        &[0; 8],
    )
    .unwrap();
    let log_trace = inspect(&proof, preprocessing.verifier(), &statement)
        .unwrap()
        .log_T();
    (preprocessing, statement, log_trace, proof)
}

/// The M-family counts of the `prove_single` guest.
fn node_counts() -> RecordCounts {
    MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL))
}

const NO_COUNTS: RecordCounts = [0; MOpcode::ALL.len()];

/// An advised Single proved on the node row.
struct CountedNode {
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    proof: Vec<u8>,
    exponents: u64,
}

impl CountedNode {
    fn prove() -> Self {
        let (preprocessing, statement, log_trace, proof) = prove_single(&node_row());
        Self {
            preprocessing,
            statement,
            proof,
            exponents: 1 << log_trace.get(),
        }
    }

    /// A caller that has admitted no proof and requires these record counts.
    fn caller(&self, counts: RecordCounts, exponents: u64) -> VerifierPreprocessing<WhirBits> {
        let admission =
            Admission::admit(DescriptorPolicy::experimental(), &node_row().encode()).unwrap();
        VerifierPreprocessing::committed(self.preprocessing.key().unwrap().clone(), (), &admission)
            .with_required_scoped_node_counts(counts, exponents)
    }
}

fn refuses_counts(error: &BinaryJoltVerifierError) -> bool {
    matches!(
        error,
        BinaryJoltVerifierError::InvalidHeader(DomainError::Context("canonical node shape"))
    )
}

fn flat_single<'a>(
    preprocessing: &'a VerifierPreprocessing<WhirBits>,
    execution: &'a ExecutionStatement,
    chunks: &'a [ChunkBytes<'a>],
    expected_advice: Option<&'a AdviceIdentity>,
) -> FlatBytes<'a, WhirBits> {
    FlatBytes {
        preprocessing,
        execution,
        chunks,
        certificates: &[],
        policy: AdvicePolicy::Require,
        expected_advice,
        expected_halt_pc: Some(RAM_START_ADDRESS + 8),
    }
}

// keep: (e) release and opt-in admission resolve only the exact block row
#[test]
fn scoped_route_admits_only_the_production_block_digest() {
    let configuration = Configuration::from_mask(63).unwrap();
    let fixture = rows::fixture(configuration, 2).unwrap();
    let block = rows::scoped_eth_block(configuration).unwrap();
    let node = node_row();
    for policy in [DescriptorPolicy::release(), opt_in(&block)] {
        let admission = Admission::admit(policy, &block.encode()).unwrap();
        assert_eq!(admission.resolve_row(&block.digest()), Ok(&block));
        for row in [&fixture, &node] {
            assert_eq!(
                admission.resolve_row(&row.digest()),
                Err(DomainError::NotAdmitted)
            );
        }
    }
    assert_eq!(
        Admission::admit(DescriptorPolicy::experimental(), &block.encode())
            .unwrap()
            .resolve_row(&block.digest()),
        Ok(&block)
    );
    let caller = Admission::admit(DescriptorPolicy::experimental(), &node.encode()).unwrap();
    assert_eq!(caller.resolve_row(&node.digest()), Ok(&node));
}

// keep: (e) the encoded Single reader rejects a foreign key scope before parsing the body.
#[test]
fn scoped_flat_advised_single_requires_block_scope() {
    let base = base_row(SUITE).unwrap();
    let node = node_row();
    let (preprocessing, statement, _, proof) = prove_single(&base);
    let foreign = VerifierPreprocessing::committed(
        preprocessing.key().unwrap().clone(),
        (),
        &Admission::admit(DescriptorPolicy::experimental(), &node.encode()).unwrap(),
    );
    let execution = ExecutionStatement {
        statement,
        n_max: 1,
    };
    let chunks = [ChunkBytes {
        statement: &execution.statement,
        proof: &proof,
    }];
    let verify = |preprocessing| {
        compose(
            flat_single(preprocessing, &execution, &chunks, None),
            NoObserver,
        )
    };
    assert!(matches!(
        verify(&foreign),
        Err(JoinError::Chunk { chunk: 0, source })
            if matches!(*source, BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::Descriptor(DomainError::NotAdmitted)
            ))
    ));
    verify(preprocessing.verifier()).unwrap();
}

// keep: (e) flat verification binds the advised proof to the expected advice identity.
#[test]
fn flat_join_rejects_unpinned_advice_identity() {
    let row = base_row(SUITE).unwrap();
    let (preprocessing, statement, _, proof) = prove_single(&row);
    let other = advice_identity(&statement.device.memory_layout, &[1; 8]).unwrap();
    let execution = ExecutionStatement {
        statement,
        n_max: 1,
    };
    let mut observed = false;
    let result = compose(
        flat_single(
            preprocessing.verifier(),
            &execution,
            &[ChunkBytes {
                statement: &execution.statement,
                proof: &proof,
            }],
            Some(&other),
        ),
        |_: VerifiedJoinEvent<'_>| observed = true,
    );
    assert!(matches!(
        result,
        Err(JoinError::Chunk { chunk: 0, source })
            if matches!(*source, BinaryJoltVerifierError::Advice(AdviceError::Identity))
    ));
    assert!(!observed);
}

// keep: (e) the Node readers accept only the counted schedule and refuse others before decoding.
#[test]
fn scoped_node_readers_enforce_counted_schedule() {
    let node = CountedNode::prove();
    let read_required = |caller: &VerifierPreprocessing<WhirBits>| {
        let mut decoded = false;
        let result = verify_execution(
            VerifyRequest::required_bytes(caller, &node.statement, &node.proof)
                .on_decoded(|| decoded = true),
        );
        (result, decoded)
    };
    let read_single = |caller: &VerifierPreprocessing<WhirBits>| {
        verify_execution(VerifyRequest::bytes(
            caller,
            &node.statement,
            &node.proof,
            ByteAdmission::Execution,
            Single(AdvicePolicy::Require),
        ))
    };

    let counts = node_counts();
    read_single(&node.caller(counts, node.exponents)).unwrap();
    // The second read of one caller uses its warm admission.
    let caller = node.caller(counts, node.exponents);
    for _ in 0..2 {
        let (result, decoded) = read_required(&caller);
        assert!(result.is_ok() && decoded, "{result:?}");
        let (_, _, ram, _) = advised_single_header(&node.proof, &caller, &node.statement).unwrap();
        assert!(ram < 23);
    }

    for (counts, exponents) in [(NO_COUNTS, node.exponents), (counts, 0)] {
        let (result, decoded) = read_required(&node.caller(counts, exponents));
        assert!(!decoded);
        let error = result.unwrap_err();
        assert!(refuses_counts(&error), "{error:?}");
        let error = read_single(&node.caller(counts, exponents)).unwrap_err();
        assert!(refuses_counts(&error), "{error:?}");
    }
}

// keep: (b) the package verifier admits an advised Single with the required Node counts.
#[test]
fn scoped_node_package_bytes_enforce_counted_schedule() {
    let node = CountedNode::prove();
    let chunks = [ChunkBytes {
        statement: &node.statement,
        proof: &node.proof,
    }];
    let verify = |execution: &ExecutionStatement, counts| {
        let caller = node.caller(counts, node.exponents);
        compose(flat_single(&caller, execution, &chunks, None), NoObserver)
    };
    let [execution, wrong_execution] = [false, true].map(|wrong| {
        let mut statement = node.statement.clone();
        statement.device.panic ^= wrong;
        ExecutionStatement {
            statement,
            n_max: 1,
        }
    });
    verify(&execution, node_counts()).unwrap();
    assert!(matches!(
        verify(&wrong_execution, node_counts()),
        Err(JoinError::SharedStatement { chunk: 0 })
    ));
    // Count admission precedes the census's shared-statement error.
    for execution in [&execution, &wrong_execution] {
        let result = verify(execution, NO_COUNTS);
        assert!(
            matches!(
                &result,
                Err(JoinError::Chunk { chunk: 0, source }) if refuses_counts(source)
            ),
            "{result:?}"
        );
    }
}

// keep: (b) the advised execution context admits a Single with the required Node counts.
#[test]
fn scoped_node_context_bytes_enforce_counted_schedule() {
    let node = CountedNode::prove();
    let verifier = node.preprocessing.verifier();
    let (identity, log_trace, log_k_ram, final_pc) =
        advised_single_header(&node.proof, verifier, &node.statement).unwrap();
    let checked =
        CheckedInputs::of_statement(verifier, &node.statement, log_trace, log_k_ram, final_pc)
            .unwrap();
    let parameter_set = inspect(&node.proof, verifier, &node.statement)
        .unwrap()
        .parameter_set();
    let common = CheckedAdvisedExecution::single(&checked, 1, parameter_set, identity).unwrap();
    let read = |counts| {
        verify_execution(VerifyRequest::chunk_bytes(
            &node.caller(counts, node.exponents),
            &node.statement,
            &node.proof,
            Chunk(Some(&common)),
        ))
        .map(drop)
    };
    read(node_counts()).unwrap();
    assert!(refuses_counts(&read(NO_COUNTS).unwrap_err()));
}

// keep: (e) fixture role files cannot select a different descriptor or key.
#[test]
fn scoped_loader_binds_role_digests_and_keys() {
    let base = base_row(SUITE).unwrap();
    let node = node_row();
    let base_preprocessing = preprocess(&base, 0x0000_0013);
    let node_preprocessing = preprocess(&node, 0x0010_0093);
    let base_key = base_preprocessing.key().unwrap();
    let node_key = node_preprocessing.key().unwrap();
    let pin = RootPin::for_key(base_key);
    let rows = Roles {
        base: base.clone(),
        node: node.clone(),
    };
    let base_descriptor = base.encode();
    let node_descriptor = node.encode();
    let base_key = base_key.to_bytes();
    let node_key = node_key.to_bytes();
    let load = |base_descriptor: &[u8], base_key: &[u8], trusted_node_key: &[u8]| {
        CheckedRoles::load(
            &rows,
            &pin,
            Roles {
                base: base_descriptor,
                node: &node_descriptor,
            },
            Roles {
                base: base_key,
                node: &node_key,
            },
            trusted_node_key,
        )
    };
    assert!(load(&base_descriptor, &base_key, &node_key).is_ok());
    let wrong = load(&node_descriptor, &base_key, &node_key).err().unwrap();
    assert_eq!(
        wrong.downcast_ref(),
        Some(&PinError::Descriptor(Role::Base))
    );
    let wrong = load(&base_descriptor, &node_key, &node_key).err().unwrap();
    assert_eq!(wrong.downcast_ref(), Some(&PinError::Key(Role::Base)));
    let wrong = load(&base_descriptor, &base_key, &[0; 32]).err().unwrap();
    assert_eq!(wrong.downcast_ref(), Some(&PinError::Key(Role::Node)));
}

/// Writes an input file and returns its digest for the plan.
fn write_hashed(root: &Path, name: &str, bytes: &[u8]) -> String {
    fs::write(root.join(name), bytes).unwrap();
    sha256(bytes)
}

fn prove_partition(ram_exponent: Option<u8>) -> (TempDir, ProvedBase) {
    let directory = TempDir::new().unwrap();
    let root = directory.path();
    let write = |name, bytes: &[u8]| write_hashed(root, name, bytes);
    let inputs = json!({
        "plan": {
            "parent": "9545775784ba4c9bc317433062c85125af9ae55a",
            "candidate": "rf-e3-scoped-route",
            "commit": "",
            "tree": "",
            "rustc": "",
            "features": ["scoped-eth"],
            "memory": [0, 8, 0, 8, 256, 16384],
            "trace_exponent": 6,
            "trace_limit": 256,
            "ram_exponent": ram_exponent,
            "leaf_intervals": [[0, 2], [2, 3]],
            "expected_output": 14_u64.to_le_bytes(),
            "halt_pc": RAM_START_ADDRESS + 0x210,
        },
        "elf": "fixture.elf",
        "elf_sha256": write("fixture.elf", &partition_elf(false)),
        "advice": "advice.bin",
        "advice_sha256": write("advice.bin", &1_u64.to_le_bytes()),
        "single_advice": "single.bin",
        "single_advice_sha256": write("single.bin", &[0; 8]),
        "single_expected_output": 14_u64.to_le_bytes(),
        "single_halt_pc": RAM_START_ADDRESS + 0x210,
        "node_target": "",
        "node_build_runner": "",
        "llvm_objdump": "",
    });
    let _ = write("inputs.json", &serde_json::to_vec(&inputs).unwrap());
    let proved = prove_base(SUITE, &root.join("inputs.json"), &root.join("bundle")).unwrap();
    (directory, proved)
}

// keep: (b) an explicit three-chunk RAM schedule must not reach the Single cutter.
#[test]
fn scoped_prove_accepts_explicit_ram_schedule_for_the_partition() {
    let (directory, proved) = prove_partition(Some(8));
    let proof = fs::metadata(
        directory
            .path()
            .join("bundle/flat-advised-single/proof.bin"),
    )
    .unwrap();
    assert_ne!(proof.len(), 0);
    let cuts = proved.inspect().unwrap();
    assert_eq!(cuts.len(), 3);
    assert!(cuts.iter().all(|cut| cut["log_ram"] == 8));
}

// keep: (a) the scoped inspector reports live classes beside padded proof capacities.
#[test]
fn scoped_inspect_reports_observed_family_counts() {
    let (_directory, proved) = prove_partition(None);
    let cuts = proved.inspect().unwrap();
    let first = cuts.first().unwrap();
    let last = cuts.last().unwrap();
    assert_eq!(first["observed_counts"]["gf"], 1);
    for (count, kind) in [("gf", 1), ("carryless", 4)] {
        let lanes = first["binary_families"].as_array().unwrap();
        let capacity = &lanes.iter().find(|family| family["kind"] == kind).unwrap()["padded_count"];
        let observed = first["observed_counts"][count].as_u64().unwrap();
        assert!((1..=capacity.as_u64().unwrap()).contains(&observed));
    }
    for (cut, class) in [(first, "sha3"), (last, "keccak")] {
        let observed = cut["observed_counts"][class].as_u64().unwrap();
        assert!(
            (1..=cut["keccak_padded_count"].as_u64().unwrap()).contains(&observed),
            "{class} {}",
            cut["observed_counts"]
        );
    }
}

const XBIGINT_LOG_T: u8 = 6;
const XBIGINT_ADVICE: [u8; 8] = 2_u64.to_le_bytes();
const XBIGINT_OUTPUT: [u8; 8] = 14_u64.to_le_bytes();
const XBIGINT_MEMORY: MemoryConfig = MemoryConfig {
    max_input_size: 0,
    max_output_size: 8,
    max_trusted_advice_size: 0,
    max_untrusted_advice_size: 8,
    stack_size: 256,
    heap_size: 4096,
    program_size: None,
};

fn xbigint_elf() -> (Vec<u8>, u64) {
    let text = include_bytes!("fixtures/eth_scoped_xbigint.bin");
    let (words, tail) = text.as_chunks::<4>();
    assert_eq!(tail, b"");
    let words: Vec<_> = words.iter().copied().map(u32::from_le_bytes).collect();
    let halt_pc = RAM_START_ADDRESS + text.len() as u64 - 4;
    (build_elf64(&words, &[], StrtabOrder::GnuLd), halt_pc)
}

// keep: (b) the counted scoped tree verifies Xbigint and straddling RAM across a base seam.
#[test]
fn scoped_xbigint_two_chunk_root_verifies() {
    let directory = TempDir::new().unwrap();
    let root = directory.path();
    let write = |name, bytes: &[u8]| write_hashed(root, name, bytes);
    let (elf, halt_pc) = xbigint_elf();
    let llvm_objdump = env::var_os("LLVM_OBJDUMP").map_or_else(
        || {
            let output = Command::new("rustc")
                .args(["+1.99.1", "--print", "target-libdir"])
                .output()
                .unwrap();
            assert!(output.status.success());
            let libdir = String::from_utf8(output.stdout).unwrap();
            let tool = PathBuf::from(libdir.trim())
                .with_file_name("bin")
                .join("llvm-objdump");
            if tool.is_file() {
                tool
            } else {
                PathBuf::from("llvm-objdump")
            }
        },
        PathBuf::from,
    );
    let target = env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")), PathBuf::from)
        .join("scratch/scoped-xbigint-node");
    let memory = XBIGINT_MEMORY;
    let inputs = json!({
        "plan": {
            "parent": "",
            "candidate": "scoped-xbigint-two-chunk",
            "commit": "",
            "tree": "",
            "rustc": "",
            "features": ["scoped-eth"],
            "memory": [memory.max_input_size, memory.max_output_size, memory.max_trusted_advice_size,
                memory.max_untrusted_advice_size, memory.stack_size, memory.heap_size],
            "trace_exponent": XBIGINT_LOG_T,
            "trace_limit": 128,
            "ram_exponent": null,
            "chunk_count": 2,
            "leaf_width": 1,
            "expected_output": XBIGINT_OUTPUT,
            "halt_pc": halt_pc,
        },
        "elf": "guest.elf",
        "elf_sha256": write("guest.elf", &elf),
        "advice": "advice.bin",
        "advice_sha256": write("advice.bin", &XBIGINT_ADVICE),
        "node_target": target,
        "node_build_runner": "/usr/bin/env",
        "llvm_objdump": llvm_objdump,
    });
    let _ = write("inputs.json", &serde_json::to_vec(&inputs).unwrap());
    let output = root.join("output");
    let bundle = output.join("bundle");
    let _ = block::prove(SUITE, &root.join("inputs.json"), &output).unwrap();
    let index: Value =
        serde_json::from_slice(&fs::read(bundle.join("index.json")).unwrap()).unwrap();
    let nodes = index["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 3);
    for (node, interval) in nodes.iter().zip([[0, 1], [1, 2], [0, 2]]) {
        assert_eq!(node["interval"], json!(interval));
    }
    let shapes = index["base_shapes"].as_array().unwrap();
    let occupied = |kind: &str| {
        shapes.iter().any(|shape| {
            shape[kind]
                .as_array()
                .unwrap()
                .iter()
                .any(|count| count.as_u64().unwrap_or_default() > 0)
        })
    };
    assert!(occupied("bigint_counts"));
    assert!(occupied("straddle_padded_counts"));
    let pins = output.join("pins.json");
    let node_key = fs::read(bundle.join("node/key.bin")).unwrap();
    let pin: RootPin = serde_json::from_value(index["root_pin"].clone()).unwrap();
    let verified = block::verify_with_pin(&pin, &node_key, &XBIGINT_OUTPUT, &bundle).unwrap();
    assert_eq!(verified["root_interval"], json!([0, 2]));
    assert_eq!(verified["output_hex"], hex::encode(XBIGINT_OUTPUT));

    let _ = write(
        "campaign.json",
        &serde_json::to_vec(&json!({
            "campaign_epoch": 3, "format_epoch": FORMAT_EPOCH, "namespace": "Provisional",
            "gf": "pair", "bigint_flavours": 10, "miller_rabin_bases": 70,
            "hash_suite": SUITE.id(),
        }))
        .unwrap(),
    );
    let cli = Command::new(env!("CARGO_BIN_EXE_binary-jolt-eth"))
        .args(["experimental", "verify-block"])
        .arg(root.join("campaign.json"))
        .arg(&pins)
        .arg(&bundle)
        .arg("--node-key")
        .arg(bundle.join("node/key.bin"))
        .output()
        .unwrap();
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let cli: Value = serde_json::from_slice(&cli.stdout).unwrap();
    assert_eq!(cli["root_interval"], verified["root_interval"]);
    assert_eq!(cli["output_hex"], verified["output_hex"]);

    scoped_block_root_rejects_wrong_expectations(&node_key, &pins, &bundle, &index);
    scoped_block_base_reuse_rejects_wrong_proof(&pins, &bundle, root);
}

// keep: (e) saved base reuse checks the pinned proof and its embedded copy.
fn scoped_block_base_reuse_rejects_wrong_proof(pins: &Path, bundle: &Path, root: &Path) {
    let inputs = root.join("inputs.json");
    let output = root.join("reuse");
    let name = "chunks/0/proof.bin";
    let proof_path = bundle.join(name);
    let original = fs::read(&proof_path).unwrap();
    let wrong = fs::read(bundle.join("chunks/1/proof.bin")).unwrap();
    fs::write(&proof_path, &wrong).unwrap();
    let error = block::prove_from(SUITE, &inputs, &output, pins, bundle).unwrap_err();
    assert_eq!(error.downcast_ref(), Some(&PinError::Inventory));

    let inventory_path = bundle.join("SHA256SUMS");
    let inventory = fs::read_to_string(&inventory_path).unwrap();
    let replacement = inventory.replace(
        &format!("{}  {name}\n", sha256(&original)),
        &format!("{}  {name}\n", sha256(&wrong)),
    );
    let mut pin: Value = serde_json::from_slice(&fs::read(pins).unwrap()).unwrap();
    pin["inventory_sha256"] = json!(sha256(replacement.as_bytes()));
    let new_pins = root.join("reuse-pins.json");
    fs::write(&new_pins, serde_json::to_vec(&pin).unwrap()).unwrap();
    fs::write(&inventory_path, replacement).unwrap();
    let error = block::prove_from(SUITE, &inputs, &output, &new_pins, bundle).unwrap_err();
    assert_eq!(error.downcast_ref(), Some(&PinError::Partition));
    assert!(!output.exists());
}

fn scoped_block_root_rejects_wrong_expectations(
    node_key: &[u8],
    pins: &Path,
    bundle: &Path,
    index: &Value,
) {
    let inventory_path = bundle.join("SHA256SUMS");
    let original_inventory = fs::read_to_string(&inventory_path).unwrap();
    let original_pins = fs::read(pins).unwrap();
    let pinned: Value = serde_json::from_slice(&original_pins).unwrap();
    let refuse = |changes: Vec<(String, Vec<u8>)>, mut pin: Value, expected: PinError| {
        let mut inventory = original_inventory.clone();
        let mut originals = Vec::new();
        for (name, bytes) in changes {
            let path = bundle.join(&name);
            let original = fs::read(&path).unwrap();
            let line = format!("{}  {name}\n", sha256(&original));
            assert!(inventory.contains(&line));
            inventory = inventory.replace(&line, &format!("{}  {name}\n", sha256(&bytes)));
            fs::write(&path, bytes).unwrap();
            originals.push((path, original));
        }
        pin["inventory_sha256"] = json!(sha256(inventory.as_bytes()));
        fs::write(&inventory_path, inventory).unwrap();
        fs::write(pins, serde_json::to_vec_pretty(&pin).unwrap()).unwrap();
        let refused = block::verify(SUITE, pins, bundle, node_key).unwrap_err();
        assert_eq!(
            refused.downcast_ref::<PinError>(),
            Some(&expected),
            "{refused}"
        );
        for (path, original) in originals {
            fs::write(path, original).unwrap();
        }
        fs::write(&inventory_path, &original_inventory).unwrap();
        fs::write(pins, &original_pins).unwrap();
    };

    let mut wrong_interval = index.clone();
    for field in ["executed_rows", "padded_rows", "frame_sha256"] {
        wrong_interval["nodes"][2][field] = index["nodes"][0][field].clone();
    }
    let mut leaf: Vec<_> = [
        "frame.bin",
        "receipt.bin",
        "public.bin",
        "advice.bin",
        "geometry.json",
    ]
    .into_iter()
    .map(|name| {
        (
            format!("nodes/2/{name}"),
            fs::read(bundle.join(format!("nodes/0/{name}"))).unwrap(),
        )
    })
    .collect();
    leaf.push((
        "index.json".into(),
        serde_json::to_vec(&wrong_interval).unwrap(),
    ));
    refuse(leaf, pinned.clone(), PinError::Partition);

    let mut output = XBIGINT_OUTPUT;
    output[0] ^= 1;
    let mut wrong_output = index.clone();
    wrong_output["plan"]["expected_output"] = json!(output);
    wrong_output["nodes"][2]["output_hex"] = json!(hex::encode(output));
    let mut wrong_pins = pinned.clone();
    wrong_pins["expected_output"] = json!(output);
    refuse(
        vec![(
            "index.json".into(),
            serde_json::to_vec(&wrong_output).unwrap(),
        )],
        wrong_pins,
        PinError::Results,
    );

    refuse(
        vec![(
            "node/key.bin".into(),
            fs::read(bundle.join("base/key.bin")).unwrap(),
        )],
        pinned,
        PinError::Key(Role::Node),
    );
}

// keep: (e) the aligned scoped child decoder refuses a pinned recipe for other bigint counts.
#[test]
fn scoped_xbigint_root_rejects_wrong_recipe() {
    let row = base_row(SUITE).unwrap();
    let (elf, _) = xbigint_elf();
    let (preprocessing, genesis, execution) = execute(&row, elf, XBIGINT_MEMORY, &XBIGINT_ADVICE);
    let parameters = Default::default();
    let backend = BinaryJoltBackend::optimized();
    let facts = &execution.facts[..execution.source_rows];
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &genesis,
        TraceExponent::literal::<XBIGINT_LOG_T>(),
        None,
        &parameters,
    )
    .unwrap()
    .with_untrusted_advice(&XBIGINT_ADVICE, 2)
    .unwrap()
    .with_validated_trace_and_ports(facts, &execution.ports, &execution.straddles)
    .unwrap();
    builder
        .queue_ports(&execution.ports, &execution.straddles)
        .unwrap();
    let (mut builder, mut sealer) = builder.into_prover(&backend).into_parts();
    let witness = facts
        .iter()
        .find_map(|&fact| builder.push(fact).unwrap())
        .unwrap();
    let child = sealer.prove(witness).unwrap().chunk;
    let common = sealer.advised_execution().unwrap();
    let verifier = preprocessing.verifier();
    let statement = &child.statement;
    let admit = |recipe| AdmittedChunk::pinned(&child.proof, verifier, statement, common, recipe);
    let admitted = admit(None).unwrap();
    let counts = admitted.header().counts().unwrap().counts;
    let class = counts.iter().position(|&count| count != 0).unwrap();
    assert!(admitted
        .checked()
        .families()
        .straddle_records()
        .iter()
        .any(Option::is_some));
    let recipe = admitted.pinned_recipe().unwrap();
    let chunk = statement.continuation.as_ref().unwrap();
    let _ = admit(Some(admitted.pinned_recipe().unwrap())).unwrap();
    let mut wrong_counts = counts;
    wrong_counts[class] = 0;
    let wrong = PinnedIntegerRecipe::from_continuation_image(
        PinnedIntegerShape {
            bigint: Some(&wrong_counts),
            ..recipe.shape()
        },
        chunk.role(),
        chunk.index(),
        None,
        recipe.arithmetic().cloned(),
    );
    // A schedule whose layout no longer fits the counts is refused when the
    // recipe loads; otherwise the reader refuses the counts.
    match wrong {
        Err(error) => assert!(matches!(error, ProofDecodeError::ProofShape)),
        Ok(wrong) => assert!(matches!(
            admit(Some(wrong)),
            Err(BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::ProofShape
            ))
        )),
    }
}
