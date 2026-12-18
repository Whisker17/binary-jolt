use crate::{
    advised_trace::trace_advised_source,
    aggregator::{self, AdviceChild},
    asm,
    continuation::{
        request::{encode, EncodeRequest, Incoming, Predecessor},
        Request,
    },
    continuation_group,
    forged::{assert_honest_prefix_passes_batch, assert_semantic_batch_rejection, ForgedBackend},
    recursion_root::{self, RootInputs, RootKeys},
    recursion_union::{encode_child, node_descriptor, node_row, Child},
    BENCHMARK, POLICY,
};
use binary_jolt_arith::{cycle::CycleFacts, integer::MOpcode, Addon, Configuration, TraceExponent};
use binary_jolt_isa::{BigintFlavour, DecodeMode, KeccakCall};
use binary_jolt_prover::prover::wire_log;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::ChunkBuilder,
    optimized::source::SourcePreparation,
    plane::BinaryJoltWitness,
    prover::{prove_with_untrusted_advice, prove_with_untrusted_advice_in, ProverPreprocessing},
};
use binary_jolt_trace::{adapt_with_keccak_records, preprocess_with_configuration};
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission,
    },
    bitz::bigint::BigintHeader,
    join::{
        group::{ContextKeys, IntervalReceipt, NodeKind, Port},
        union::{decode_output, encode_output, GroupInput, NodePublicInput, RecursiveKeys},
    },
    program::{MachineConfig, ProgramMode},
    proof::{admit_integer_chunk, stream::ProofReads},
    statement::{CheckedInputs, Statement},
    verifier::{verify, Chunk, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
    protected_words::ProtectedWords,
};
use jolt_program::execution::{JoltProgram, TraceInputs};
use std::{num::NonZeroUsize, sync::OnceLock};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn address(words: &mut Vec<u32>, register: u8, address: u64) {
    let pc = RAM_START_ADDRESS + 4 * words.len() as u64;
    let offset = (address as i64 - pc as i64) as i32;
    let high = (offset + 0x800) >> 12;
    words.extend([
        asm::auipc(register, high),
        asm::addi(register, register, offset - (high << 12)),
    ]);
}

type Packet = (Vec<u8>, Vec<u8>);

// At this size the advice opening samples Merkle leaves.
const NODE_ADVICE_BYTES: usize = 8192;

struct Joint {
    packets: Vec<Packet>,
    foreign_key: Vec<u8>,
}

fn joint() -> &'static Joint {
    static JOINT: OnceLock<Joint> = OnceLock::new();
    JOINT.get_or_init(|| prove_joint_requests(false))
}

pub(super) fn joint_requests() -> &'static [Packet] {
    &joint().packets
}

pub(super) fn foreign_base_key() -> &'static [u8] {
    &joint().foreign_key
}

#[expect(
    clippy::expect_used,
    reason = "mutation replay distinguishes a rejected base proof"
)]
fn prove_joint_requests(mixed: bool) -> Joint {
    const LOG_T: u8 = 6;
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let row = rows::continuation_advice_benchmark(configuration).unwrap();
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        stack_size: 256,
        heap_size: 0x4000,
        program_size: Some(0x1000),
    };
    let layout = MemoryLayout::try_new(&memory).unwrap();
    let advice = 2_u64.to_le_bytes();
    let mut words = Vec::new();
    address(&mut words, 20, layout.untrusted_advice_start);
    words.extend([
        asm::ld(2, 20, 0),
        asm::addi(3, 0, 7),
        asm::add(7, 2, 3) | 1 << 25,
    ]);
    let result = if mixed {
        address(&mut words, 10, RAM_START_ADDRESS + 0x400);
        words.extend([
            asm::addi(11, 10, 0x100),
            asm::addi(12, 10, 0x200),
            asm::addi(19, 10, 0x300),
            KeccakCall::Sha3_256_64.word(),
        ]);
        words.resize((1 << LOG_T) - 1, asm::addi(0, 0, 0));
        words.extend([
            asm::sd(19, 7, 7),
            asm::ld(8, 19, 7),
            BigintFlavour::from_slot(0, false).unwrap().word(),
        ]);
        8
    } else {
        words.resize(1 << LOG_T, asm::addi(0, 0, 0));
        7
    };
    address(&mut words, 20, layout.output_start);
    words.extend([asm::sd(20, result, 0), asm::jolt_success()]);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        memory,
        DecodeMode::Strict,
        (),
        true,
        configuration,
        &admission,
    )
    .unwrap();
    let foreign = rows::advice_fixture(configuration).unwrap();
    let foreign_program =
        preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
    let foreign_preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        foreign_program.bytecode,
        foreign_program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        foreign.digest(),
        &Admission::admit(DescriptorPolicy::experimental(), &foreign.encode()).unwrap(),
        foreign_program.entry_pc,
    )
    .unwrap();
    let foreign_key = foreign_preprocessing.key().unwrap().to_bytes();
    let entry_pc = admitted.image().entry_address;
    let memory = admitted.memory_config();
    let inputs = TraceInputs::new(Vec::new(), advice.to_vec(), Vec::new(), memory);
    let streaming_rows = NonZeroUsize::new(1 << LOG_T).unwrap();
    let (trace, mut device) = if mixed {
        let backend =
            SourceTracerBackend::for_bytecode(preprocessing.bytecode(), DecodeMode::Strict)
                .with_protected_words(admitted.protected_words().clone())
                .with_streaming_rows(streaming_rows);
        let source = backend
            .trace_keccak(
                &JoltProgram::from_elf_bytes_with_profile(
                    elf,
                    configuration.source_profile().base_isa(),
                ),
                inputs,
            )
            .unwrap();
        let trace = adapt_with_keccak_records(
            preprocessing.bytecode(),
            &preprocessing.image(),
            &source.device.memory_layout,
            entry_pc,
            source.trace,
        )
        .unwrap();
        (trace, source.device)
    } else {
        let source = trace_advised_source(elf, inputs, &preprocessing, entry_pc, streaming_rows);
        (source.trace, source.device)
    };
    assert_eq!(device.outputs, 14_u64.to_le_bytes());
    let mut facts = trace.facts;
    if mixed {
        facts.truncate(trace.source_rows);
    } else {
        let stall = *facts.last().unwrap();
        let first_stall = facts.iter().position(|fact| *fact == stall).unwrap();
        facts.truncate(first_stall + 1);
    }
    device.untrusted_advice.clear();
    let genesis = Statement {
        continuation: None,
        device,
    };

    let backend = BinaryJoltBackend::optimized();
    let parameters = preprocessing.registered_parameters().unwrap();
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &genesis,
        TraceExponent::literal::<LOG_T>(),
        None,
        &parameters,
    )
    .unwrap()
    .with_untrusted_advice(&advice, 4)
    .unwrap()
    .with_validated_trace_and_ports(&facts, &trace.ports, &trace.straddles)
    .unwrap();
    builder.queue_ports(&trace.ports, &trace.straddles).unwrap();
    let (mut builder, mut sealer) = builder.into_prover(&backend).into_parts();
    let mut proven = Vec::new();
    for &fact in &facts {
        let chunk = builder
            .push(fact)
            .and_then(|witness| witness.map(|witness| sealer.prove(witness)).transpose());
        proven.extend(chunk.expect("joint base proof must include its replayed port events"));
    }
    let last = builder.finish().and_then(|witness| sealer.prove(witness));
    proven.push(last.expect("joint base proof must include its replayed port events"));
    assert_eq!(proven.len(), 2);
    let common = sealer.advised_execution().unwrap();
    let verifier = preprocessing.verifier();
    let key = verifier.key().unwrap().to_bytes();
    let first = &proven.first().unwrap().chunk;
    let first_admitted =
        admit_integer_chunk(&first.proof, verifier, &first.statement, Some(common), None).unwrap();
    let header = first_admitted.header().counts().unwrap();
    assert!(header.counts.iter().all(|&count| count == 0));
    assert_eq!(
        header.integer_counts,
        MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL)),
    );
    if mixed {
        let last = &proven.last().unwrap().chunk;
        let first_checked = first_admitted.checked();
        let last_admitted =
            admit_integer_chunk(&last.proof, verifier, &last.statement, Some(common), None)
                .unwrap();
        let last_checked = last_admitted.checked();
        assert_eq!(trace.straddles.len(), 2);
        assert_eq!(first_checked.families().straddle_records(), [None, Some(0)]);
        assert_eq!(last_checked.families().straddle_records(), [Some(0), None]);
        assert_eq!(first_checked.families().keccak_ports().len(), 1);
        assert_eq!(last_checked.families().keccak_ports(), []);
        let counts = &last_admitted.header().counts().unwrap().counts;
        assert_eq!(counts.iter().sum::<u64>(), 1);
    }
    let first_receipt = verify(VerifyRequest::chunk_bytes(
        verifier,
        &first.statement,
        &first.proof,
        Chunk(Some(common)),
    ))
    .unwrap();
    let packets = proven
        .iter()
        .map(|proved| {
            let chunk = &proved.chunk;
            let proof = &chunk.proof;
            if mixed {
                let reads = ProofReads::capture(|| {
                    verify(VerifyRequest::chunk_bytes(
                        verifier,
                        &chunk.statement,
                        proof,
                        Chunk(Some(common)),
                    ))
                    .map(drop)
                })
                .unwrap();
                reads
                    .replay(proof, || {
                        Ok(admit_integer_chunk(
                            proof,
                            verifier,
                            &chunk.statement,
                            Some(common),
                            None,
                        )?
                        .header()
                        .body_offset())
                    })
                    .unwrap();
            }
            let certificate = proved.certificate.as_ref().map(|certificate| {
                let snapshot = chunk
                    .statement
                    .continuation
                    .as_ref()
                    .unwrap()
                    .snapshot_in()
                    .unwrap();
                certificate.to_bytes(snapshot.n()).unwrap()
            });
            encode(EncodeRequest {
                configuration,
                key: &key,
                genesis: &genesis,
                genesis_log_ram: first_admitted.header().log_K_ram(),
                chunk: &chunk.statement,
                chunk_count: 2,
                advice: common,
                proof,
                incoming: certificate.as_deref().map(|certificate| Incoming {
                    predecessor: Predecessor {
                        statement: &first.statement,
                        log_ram: first_admitted.header().log_K_ram(),
                        receipt: &first_receipt,
                    },
                    certificate,
                }),
            })
            .unwrap()
        })
        .collect();
    Joint {
        packets,
        foreign_key,
    }
}

struct Node {
    elf: Vec<u8>,
    start_pc: u64,
    memory: MemoryConfig,
    preprocessing: ProverPreprocessing<WhirBits>,
    protected: ProtectedWords,
}

impl Node {
    fn new(row: &RegistrationDescriptor, output_bytes: usize, extra_nop: bool) -> Self {
        let memory = MemoryConfig {
            max_input_size: 4096,
            max_output_size: output_bytes as u64,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: NODE_ADVICE_BYTES as u64,
            stack_size: 256,
            heap_size: 0x1000,
            program_size: Some(0x1000),
        };
        let layout = MemoryLayout::try_new(&memory).unwrap();
        let mut words = vec![asm::addi(6, 0, 3), 0x0263_03b3];
        if extra_nop {
            words.push(asm::addi(0, 0, 0));
        }
        address(&mut words, 20, layout.untrusted_advice_start);
        address(&mut words, 21, layout.output_start);
        if row.fields().configuration.xbigint() {
            address(
                &mut words,
                22,
                layout.untrusted_advice_start + NODE_ADVICE_BYTES as u64 - 8,
            );
            words.extend([asm::ld(8, 22, 0), asm::beq(8, 0, 8), 0x0263_03b3]);
        }
        for _ in 0..output_bytes / size_of::<u64>() {
            words.extend([
                asm::ld(8, 20, 0),
                asm::sd(21, 8, 0),
                asm::addi(20, 20, 8),
                asm::addi(21, 21, 8),
            ]);
        }
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let (preprocessing, admitted) = ProverPreprocessing::new_advice_descriptor(
            &elf,
            memory,
            DecodeMode::Strict,
            (),
            false,
            row.fields().configuration,
            &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        )
        .unwrap();
        Self {
            elf,
            start_pc: admitted.image().entry_address,
            preprocessing,
            protected: admitted.protected_words().clone(),
            memory: admitted.memory_config(),
        }
    }

    fn key(&self) -> Vec<u8> {
        self.preprocessing.key().unwrap().to_bytes()
    }

    fn digest(&self) -> [u8; 32] {
        *self.preprocessing.key().unwrap().digest()
    }

    fn prove_receipt(
        &self,
        receipt: &IntervalReceipt,
        undeclared_bytes: u64,
        double_rows: bool,
    ) -> Vec<u8> {
        self.prove_receipt_with(receipt, undeclared_bytes, double_rows, false)
    }

    fn prove_receipt_forged_bytecode(&self, receipt: &IntervalReceipt) -> Vec<u8> {
        self.prove_receipt_with(receipt, 0, false, true)
    }

    fn prove_receipt_with(
        &self,
        receipt: &IntervalReceipt,
        undeclared_bytes: u64,
        double_rows: bool,
        forge_bytecode: bool,
    ) -> Vec<u8> {
        let output = encode_output(receipt).unwrap();
        let mut advice = output.clone();
        advice.resize(NODE_ADVICE_BYTES, 0);
        if double_rows {
            advice[NODE_ADVICE_BYTES - 8] = 1;
        }
        let public = NodePublicInput {
            context: &receipt.context,
            advice_bytes: advice.len() as u64 - undeclared_bytes,
        };
        self.prove_with(
            public.to_bytes().unwrap(),
            &output,
            &advice,
            double_rows,
            forge_bytecode,
        )
    }

    fn prove(&self, input: Vec<u8>, output: &[u8], advice: &[u8], double_rows: bool) -> Vec<u8> {
        self.prove_with(input, output, advice, double_rows, false)
    }

    fn prove_with(
        &self,
        input: Vec<u8>,
        output: &[u8],
        advice: &[u8],
        double_rows: bool,
        forge_bytecode: bool,
    ) -> Vec<u8> {
        let preprocessing = &self.preprocessing;
        let profile = preprocessing.bytecode().configuration().source_profile();
        let layout = MemoryLayout::try_new(&self.memory).unwrap();
        let mut source =
            SourceTracerBackend::for_bytecode(preprocessing.bytecode(), DecodeMode::Strict)
                .with_protected_words(self.protected.clone())
                .with_program_end_limit(layout.stack_end)
                .trace_keccak(
                    &JoltProgram::from_elf_bytes_with_profile(self.elf.clone(), profile.base_isa()),
                    TraceInputs::new(input, advice.to_vec(), Vec::new(), self.memory),
                )
                .unwrap();
        assert_eq!(source.device.outputs, output);
        source.device.untrusted_advice.clear();
        let mut execution = adapt_with_keccak_records(
            preprocessing.bytecode(),
            &preprocessing.image(),
            &layout,
            self.start_pc,
            source.trace,
        )
        .unwrap();
        if double_rows {
            let stall = CycleFacts::stall(preprocessing.bytecode(), execution.final_pc()).unwrap();
            execution.facts.resize(execution.facts.len() * 2, stall);
        }
        let statement = Statement {
            continuation: None,
            device: source.device,
        };
        let verifier = preprocessing.verifier();
        let counts = MOpcode::ALL
            .map(|opcode| u64::from(opcode == MOpcode::MUL) * (1 + u64::from(double_rows)));
        let checked = CheckedInputs::of_statement(
            verifier,
            &statement,
            TraceExponent::try_from(u64::from(execution.log_T())).unwrap(),
            execution.log_K_ram,
            execution.final_pc(),
        )
        .unwrap();
        let checked = if preprocessing.bytecode().configuration().xbigint() {
            checked.with_key_bigint_counts(BigintHeader {
                counts: Default::default(),
                integer_counts: counts,
            })
        } else {
            checked.with_integer_counts(&counts)
        }
        .unwrap();
        let start = layout
            .remapped_word_address(layout.untrusted_advice_start)
            .unwrap();
        let initial_ram = advice
            .chunks(8)
            .enumerate()
            .map(|(offset, bytes)| {
                let mut word = [0; 8];
                word[..bytes.len()].copy_from_slice(bytes);
                (start + offset as u64, u64::from_le_bytes(word))
            })
            .filter(|&(_, word)| word != 0)
            .chain(preprocessing.initial_ram(&checked))
            .collect();
        let witness = BinaryJoltWitness::from_facts(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &execution.facts,
            initial_ram,
        )
        .unwrap();
        let proof = if forge_bytecode {
            let forged = ForgedBackend::memory_bytecode();
            let _ = prove_with_untrusted_advice_in(
                preprocessing,
                &statement,
                &witness,
                &BinaryJoltBackend::optimized(),
                &forged,
                advice,
                SourcePreparation::Cpu,
            )
            .unwrap_err();
            forged.take_proof()
        } else {
            prove_with_untrusted_advice(
                preprocessing,
                &statement,
                &witness,
                &BinaryJoltBackend::optimized(),
                advice,
            )
            .unwrap()
        };
        encode_child(&self.key(), &statement, &proof).unwrap()
    }
}

pub(super) struct Root {
    pub(super) legacy: Option<(RecursiveKeys, Vec<u8>)>,
    pub(super) upper_key: Vec<u8>,
    pub(super) other_upper_key: Vec<u8>,
    pub(super) frame: Vec<u8>,
    pub(super) items: Vec<Item>,
}

impl Root {
    pub(super) fn legacy_keys(&self) -> RecursiveKeys {
        self.legacy.as_ref().unwrap().0
    }

    pub(super) fn group_key(&self) -> &[u8] {
        &self.legacy.as_ref().unwrap().1
    }

    pub(super) fn inputs<'a>(&'a self, root: &'a [u8]) -> RootInputs<'a> {
        self.inputs_for(root, joint_requests().first().unwrap())
    }

    fn inputs_for<'a>(&'a self, root: &'a [u8], (context, request): &'a Packet) -> RootInputs<'a> {
        RootInputs {
            context,
            request,
            keys: match self.legacy.as_ref() {
                None => RootKeys::Node {
                    key: &self.upper_key,
                },
                Some((_, group_key)) => RootKeys::GroupAndUnion {
                    group: group_key,
                    upper: &self.upper_key,
                },
            },
            root,
        }
    }
}

pub(super) fn root() -> &'static Root {
    static ROOT: OnceLock<Root> = OnceLock::new();
    ROOT.get_or_init(|| build_root(false, 0))
}

pub(super) fn aggregate_root() -> &'static Root {
    static ROOT: OnceLock<Root> = OnceLock::new();
    ROOT.get_or_init(|| build_root(true, 0))
}

pub(super) fn padded_aggregate_root() -> Root {
    build_root(true, 1)
}

// keep: (e) the same Node key must pin the first PC at the root and as a child
#[test]
fn node_rejects_an_alternate_entry_at_root_and_as_child() {
    use super::{JoinError, NodeContext, NodeProof, RootError};

    let root = aggregate_root();
    assert!(recursion_root::verify(&root.inputs(&root.frame)).is_ok());
    super::with_root_node(root, |node| {
        let receipt = decode_output(&node.statement.device.outputs).unwrap();
        let context = NodeContext::from_bytes(&receipt.context).unwrap();
        let mut runner = Node::new(
            &node_descriptor().unwrap(),
            node.statement.device.outputs.len(),
            false,
        );
        assert_eq!(runner.key(), root.upper_key);
        let honest_frame = runner.prove_receipt_forged_bytecode(&receipt);
        let honest_proof = Child::parse(&honest_frame).unwrap().proof();
        let honest_err = context
            .verify_child(
                NodeProof {
                    proof: honest_proof,
                    ..node
                },
                || {},
            )
            .err()
            .unwrap();
        assert!(
            matches!(honest_err, JoinError::Chunk { .. }),
            "{honest_err:?}"
        );
        if let JoinError::Chunk { source, .. } = honest_err {
            assert_honest_prefix_passes_batch(&source, "memory.bytecode", "honest node prefix");
        }
        // Change only the tracer's ELF entry after preprocessing, skipping the first ADDI.
        runner.start_pc += 4;
        runner.elf[24..32].copy_from_slice(&runner.start_pc.to_le_bytes());
        let frame = runner.prove_receipt_forged_bytecode(&receipt);
        let proof = Child::parse(&frame).unwrap().proof();
        assert_eq!(
            frame,
            encode_child(&root.upper_key, node.statement, proof).unwrap()
        );
        assert!(matches!(
            recursion_root::verify(&root.inputs(&frame)),
            Err(RootError::Verify(92))
        ));
        let mut decoded = false;
        let changed = NodeProof { proof, ..node };
        assert!(context.verify_child(node, || {}).is_ok());
        let result = context.verify_child(changed, || decoded = true);
        assert!(decoded);
        let err = result.err().unwrap();
        assert!(matches!(err, JoinError::Chunk { .. }), "{err:?}");
        if let JoinError::Chunk { source, .. } = err {
            assert_semantic_batch_rejection(&source, "memory.bytecode", "alternate node entry");
        }
    });
}

// keep: (a) the fresh advised joint root binds a store and load across its base proofs
#[test]
fn joint_root_covers_a_fused_straddle() {
    let joint = prove_joint_requests(true);
    let root = build_root_for(&joint.packets, true, 0);
    let first = joint.packets.first().unwrap();
    let inputs = root.inputs_for(&root.frame, first);
    let verified = recursion_root::verify(&inputs).unwrap();
    let receipt = verified.interval.receipt();
    assert_eq!(
        (receipt.start, receipt.end, verified.chunk_count),
        (0, 2, 2)
    );
}

pub(super) fn prove_node_pair(
    row: &RegistrationDescriptor,
    distinct: bool,
) -> (Vec<u8>, [Vec<u8>; 2]) {
    let [first, last]: &[Packet; 2] = joint_requests().try_into().unwrap();
    let base = aggregator::verify_base(&first.1, [0; 32], POLICY, |_| {}).unwrap();
    let output_bytes = encode_output(base.receipt()).unwrap().len();
    let node = Node::new(row, output_bytes, false);
    let request = Request::parse(&first.1, &first.0).unwrap();
    let node_key = node.digest();
    let context = recursion_root::with_group_context(
        &request,
        ContextKeys::Node(&node_key),
        |group, common, parameters| Ok(group.canonical_context(parameters, Some(common)).unwrap()),
    )
    .unwrap();
    let frames = [(first, false), (last, distinct)].map(|((_, request), double_rows)| {
        let advice = aggregator::encode_advice(&[AdviceChild::Base(request)], POLICY).unwrap();
        let public = NodePublicInput {
            context: &context,
            advice_bytes: advice.len() as u64,
        };
        let verified =
            aggregator::verify(&public.to_bytes().unwrap(), &advice, POLICY, |_| {}).unwrap();
        node.prove_receipt(verified.receipt(), 0, double_rows)
    });
    (context, frames)
}

fn build_root(unified: bool, undeclared_bytes: u64) -> Root {
    build_root_for(joint_requests(), unified, undeclared_bytes)
}

fn build_root_for(requests: &[Packet], unified: bool, undeclared_bytes: u64) -> Root {
    let upper_row = if unified {
        node_descriptor()
    } else {
        node_row(NodeKind::Upper)
    }
    .unwrap();
    let group_row = node_row(NodeKind::Group).unwrap();
    let first = requests.first().unwrap();
    let last = requests.last().unwrap();
    let request = Request::parse(&first.1, &first.0).unwrap();
    let gamma = |keys| {
        recursion_root::with_group_context(&request, keys, |group, common, parameters| {
            Ok((
                group.canonical_context(parameters, Some(common)).unwrap(),
                group.preprocessing.program().metadata().entry_pc,
            ))
        })
        .unwrap()
    };
    // The receipt's length depends on its context fields but not on the key digests.
    let empty_keys = if unified {
        ContextKeys::Node(&[0; 32])
    } else {
        ContextKeys::Legacy(&[[0; 32]; 2])
    };
    let (context, entry_pc) = gamma(empty_keys);
    let shape = IntervalReceipt {
        context,
        start: 0,
        end: 2,
        kind: NodeKind::Upper,
        left: Port::Genesis { entry_pc },
        right: Port::Completion {
            final_pc: RAM_START_ADDRESS,
        },
    };
    let output_bytes = encode_output(&shape).unwrap().len();
    let upper = Node::new(&upper_row, output_bytes, false);
    let other_upper = Node::new(&upper_row, output_bytes, true);
    let group = (!unified).then(|| Node::new(&group_row, output_bytes, false));
    let legacy = group.map(|group| {
        let keys = RecursiveKeys {
            group: group.digest(),
            upper: upper.digest(),
        };
        (keys, group.key())
    });
    let legacy_keys = legacy.as_ref().map(|(keys, _)| keys.as_array());
    let upper_digest = upper.digest();
    let keys = match legacy_keys.as_ref() {
        Some(keys) => ContextKeys::Legacy(keys),
        None => ContextKeys::Node(&upper_digest),
    };
    let (context, _) = gamma(keys);
    let receipt = if unified {
        let advice = aggregator::encode_advice(
            &[AdviceChild::Base(&first.1), AdviceChild::Base(&last.1)],
            POLICY,
        )
        .unwrap();
        let input = NodePublicInput {
            context: &context,
            advice_bytes: advice.len() as u64,
        };
        aggregator::verify(&input.to_bytes().unwrap(), &advice, POLICY, |_| {})
            .unwrap()
            .receipt()
            .clone()
    } else {
        let last_request = Request::parse(&last.1, &last.0).unwrap();
        let joined = continuation_group::verify_requests(
            &request,
            &[last_request],
            legacy_keys.as_ref().unwrap(),
            BENCHMARK,
            |_| {},
        )
        .unwrap();
        IntervalReceipt {
            kind: NodeKind::Upper,
            ..joined.receipt().clone()
        }
    };
    assert_eq!(receipt.context, context);
    let (frame, logs) =
        wire_log::capture(|| upper.prove_receipt(&receipt, undeclared_bytes, false));
    let [items] = logs.try_into().unwrap();
    Root {
        items,
        legacy,
        upper_key: upper.key(),
        other_upper_key: other_upper.key(),
        frame,
    }
}

pub(super) struct GroupFrames {
    pub normal: Vec<u8>,
    pub padded: Vec<u8>,
    pub old_layout: Vec<u8>,
}

pub(super) fn group() -> &'static GroupFrames {
    static GROUP: OnceLock<GroupFrames> = OnceLock::new();
    GROUP.get_or_init(|| {
        let row = node_row(NodeKind::Group).unwrap();
        let root = root();
        let mut receipt = Child::parse(&root.frame)
            .unwrap()
            .with_node(|node| Ok(decode_output(&node.statement.device.outputs).unwrap()))
            .unwrap();
        receipt.kind = NodeKind::Group;
        let node = Node::new(&row, encode_output(&receipt).unwrap().len(), false);
        assert_eq!(node.key(), root.group_key());
        let output = encode_output(&receipt).unwrap();
        let keys = root.legacy_keys();
        let input = GroupInput {
            keys,
            advice_bytes: output.len() as u64,
        }
        .to_bytes();
        let normal = node.prove(input.clone(), &output, &output, false);
        let mut padded = output.clone();
        padded.push(1);

        // The old public layout placed the chunk count, horizon and inline request around the keys.
        let mut old_input = Vec::new();
        for word in [97_u64, 1, 2] {
            old_input.extend(word.to_le_bytes());
        }
        old_input.extend(keys.group);
        old_input.extend(keys.upper);
        old_input.extend(1_u64.to_le_bytes());
        old_input.push(0);
        GroupFrames {
            normal,
            padded: node.prove(input, &output, &padded, false),
            old_layout: node.prove(old_input, &output, &output, false),
        }
    })
}
