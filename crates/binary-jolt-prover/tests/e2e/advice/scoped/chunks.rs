//! Chunk construction and group checks shared with the allocation-sensitive reader.
use super::RecordBlock;
use crate::advised_trace::trace_advised_source;
use binary_jolt_arith::{
    family::capacity::RecordType, Addon, Configuration, KeccakCall, TraceExponent,
};
use binary_jolt_isa::{BigintFlavour, DecodeMode};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{ChunkBuilder, ChunkingError},
    prover::ProverPreprocessing,
    test_programs::asm,
};
use binary_jolt_trace::Execution;
use binary_jolt_verifier::{
    admission::Admission,
    advice::{AdvicePolicy, CheckedAdvisedExecution},
    join::{
        compose,
        group::{
            check_root, join_receipts, AdmittedChunk, ContextKeys, Group, GroupContext,
            GroupRequest, Incoming, NativeAdmission, PinnedGroup, PinnedSuccessor, Port,
            VerifiedInterval,
        },
        ChunkProof, ExecutionStatement, JoinError, NoObserver,
    },
    preprocessing::VerifierPreprocessing,
    proof::inspect,
    snapshot::{SnapshotCertificate, SnapshotCertificateBytes},
    statement::Statement,
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::TraceInputs;
use std::num::NonZeroUsize;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
use tracing::{
    span::{Attributes, Id},
    Subscriber,
};
use tracing_subscriber::{
    layer::{Context, SubscriberExt},
    Layer, Registry,
};

pub(super) struct Traced {
    pub(super) log_t: TraceExponent,
    pub(super) preprocessing: ProverPreprocessing<WhirBits>,
    pub(super) statement: Statement,
    pub(super) execution: Execution,
}

pub(super) struct Run {
    pub(super) chunks: Vec<ChunkProof>,
    pub(super) certificates: Vec<SnapshotCertificate>,
    pub(super) common: CheckedAdvisedExecution,
}

#[derive(Clone, Default)]
struct AdviceEvents(Arc<[AtomicUsize; 3]>);

impl AdviceEvents {
    fn counts(&self) -> [usize; 3] {
        self.0
            .each_ref()
            .map(|counter| counter.load(Ordering::Relaxed))
    }
}

impl<S: Subscriber> Layer<S> for AdviceEvents {
    fn on_new_span(&self, attrs: &Attributes<'_>, _id: &Id, _ctx: Context<'_, S>) {
        let index = match attrs.metadata().name() {
            "rv64i.advice.commit" => 0,
            "rv64i.advice.reduction" => 1,
            "rv64i.advice.opening" => 2,
            _ => return,
        };
        let _previous = self.0[index].fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn prove_run(traced: &Traced, bytes: &[u8], cap: u32) -> Result<Run, ChunkingError> {
    let events = AdviceEvents::default();
    let subscriber = Registry::default().with(events.clone());
    tracing::subscriber::with_default(subscriber, || run_with_events(traced, bytes, cap, &events))
}

fn run_with_events(
    traced: &Traced,
    bytes: &[u8],
    cap: u32,
    events: &AdviceEvents,
) -> Result<Run, ChunkingError> {
    let parameters = Default::default();
    let backend = BinaryJoltBackend::optimized();
    let mut builder = ChunkBuilder::new(
        &traced.preprocessing,
        &traced.statement,
        traced.log_t,
        None,
        &parameters,
    )?
    .with_untrusted_advice(bytes, cap)?
    .with_validated_trace_and_ports(
        &traced.execution.facts,
        &traced.execution.ports,
        &traced.execution.straddles,
    )?;
    builder.queue_ports(&traced.execution.ports, &traced.execution.straddles)?;
    let (mut builder, mut sealer) = builder.into_prover(&backend).into_parts();
    let mut chunks = Vec::new();
    let mut certificates = Vec::new();
    let mut seal = |chunk, before: [usize; 3]| -> Result<(), ChunkingError> {
        let proved = sealer.prove_assembled(chunk, None)?.finish()?;
        let [commit, reduce, open] = before;
        let first = usize::from(chunks.is_empty());
        assert_eq!(events.counts(), [commit, reduce + first, open + first]);
        chunks.push(proved.chunk);
        certificates.extend(proved.certificate);
        Ok(())
    };
    for &fact in &traced.execution.facts {
        if let Some(chunk) = builder.push_assembled(fact)? {
            seal(chunk, events.counts())?;
        }
    }
    let before = events.counts();
    seal(builder.finish_assembled(None)?, before)?;
    assert_eq!(events.counts(), [1, 1, 1]);
    Ok(Run {
        chunks,
        certificates,
        common: sealer.advised_execution().unwrap().clone(),
    })
}

#[derive(Clone)]
pub(super) struct Wires {
    pub(super) statements: Vec<Statement>,
    pub(super) proofs: Vec<Vec<u8>>,
    pub(super) certificates: Vec<Vec<u8>>,
}

impl Wires {
    pub(super) fn new(run: &Run) -> Self {
        Self {
            statements: run.chunks.iter().map(|c| c.statement.clone()).collect(),
            proofs: run.chunks.iter().map(|chunk| chunk.proof.clone()).collect(),
            certificates: run
                .certificates
                .iter()
                .zip(&run.chunks)
                .map(|(cert, c)| {
                    let n = c
                        .statement
                        .continuation
                        .as_ref()
                        .unwrap()
                        .snapshot_out()
                        .unwrap()
                        .n();
                    cert.to_bytes(n).unwrap()
                })
                .collect(),
        }
    }
}

pub(super) fn check_pinned_groups(
    traced: &Traced,
    run: &Run,
    wires: &Wires,
    execution: &ExecutionStatement,
) {
    let preprocessing = traced.preprocessing.verifier();
    let count = run.chunks.len();
    let first = &run.chunks[0];
    let header = inspect(&first.proof, preprocessing, &first.statement).unwrap();
    let context = GroupContext {
        preprocessing,
        execution,
        chunk_count: count as u32,
        genesis_log_T: header.log_T(),
        genesis_log_ram: header.log_K_ram(),
        keys: ContextKeys::Legacy(&[]),
        policy: AdvicePolicy::Require,
        expected_halt_pc: None,
    };
    let decoded = wires
        .proofs
        .iter()
        .zip(&wires.statements)
        .map(|(bytes, statement)| {
            let recipe = AdmittedChunk::pinned(bytes, preprocessing, statement, &run.common, None)
                .unwrap()
                .pinned_recipe()
                .unwrap();
            AdmittedChunk::pinned(bytes, preprocessing, statement, &run.common, Some(recipe))
                .unwrap()
        })
        .collect::<Vec<_>>();

    let mut intervals = Vec::<Vec<VerifiedInterval<NativeAdmission<WhirBits>>>>::new();
    for start in 0..count {
        let prior = start.checked_sub(1).map(|left| {
            let Port::Interior(port) = &intervals[left][0].receipt().right else {
                panic!("singleton before the last chunk must export an interior port")
            };
            port
        });
        let mut row = Vec::new();
        for end in start + 1..=count {
            let certificates = &run.certificates[start..end - 1];
            let incoming = || {
                prior.map(|port| Incoming {
                    port,
                    certificate: &run.certificates[start - 1],
                })
            };
            let expected = compose(
                GroupRequest {
                    context: &context,
                    group: Group {
                        start: start as u32,
                        chunks: &run.chunks[start..end],
                        certificates,
                        incoming: incoming(),
                    },
                },
                NoObserver,
            )
            .unwrap();
            let actual = compose(
                GroupRequest {
                    context: &context,
                    group: PinnedGroup {
                        start: start as u32,
                        chunks: &decoded[start..end],
                        certificates,
                        incoming: incoming(),
                    },
                },
                |_| {},
            )
            .unwrap();
            assert_eq!(
                expected.receipt().to_bytes().unwrap(),
                actual.receipt().to_bytes().unwrap()
            );
            if let (1, 2, Some(port)) = (start, end, prior) {
                let verify_wire = |bytes: &[u8]| {
                    compose(
                        GroupRequest {
                            context: &context,
                            group: PinnedSuccessor {
                                start: 1,
                                chunk: &decoded[1],
                                incoming: Incoming {
                                    port,
                                    certificate: SnapshotCertificateBytes::new(bytes),
                                },
                            },
                        },
                        |_| {},
                    )
                };
                let mut certificate = wires.certificates[0].clone();
                let borrowed = verify_wire(&certificate).unwrap();
                assert_eq!(
                    expected.receipt().to_bytes().unwrap(),
                    borrowed.receipt().to_bytes().unwrap()
                );
                certificate.push(0);
                assert!(matches!(
                    verify_wire(&certificate),
                    Err(JoinError::Certificate { cut: 1, .. })
                ));
            }
            row.push(actual);
        }
        intervals.push(row);
    }
    let whole = intervals[0][count - 1].receipt();
    for mask in 0..1_usize << (count - 1) {
        let mut start = 0;
        let children = (1..=count)
            .filter(|&end| end == count || mask & (1 << (end - 1)) != 0)
            .map(|end| {
                let child = intervals[start][end - start - 1].clone();
                start = end;
                child
            })
            .collect::<Vec<_>>();
        let root = join_receipts(&children).unwrap();
        check_root(&context, &root).unwrap();
        assert_eq!(root.receipt().context, whole.context);
        assert_eq!(root.receipt().left, whole.left);
        assert_eq!(root.receipt().right, whole.right);
    }
    let other = VerifierPreprocessing::committed(
        preprocessing.key().unwrap().clone(),
        (),
        preprocessing.admission(),
    );
    let other_context = GroupContext {
        preprocessing: &other,
        ..context
    };
    assert!(matches!(
        compose(
            GroupRequest {
                context: &other_context,
                group: PinnedGroup {
                    start: 0,
                    chunks: &decoded,
                    certificates: &run.certificates,
                    incoming: None,
                }
            },
            |_| {}
        ),
        Err(JoinError::SharedStatement { chunk: 0 })
    ));
}

pub(super) fn mixed_trace(admission: &Admission, occupied_bigint: bool) -> Traced {
    let config = MemoryConfig {
        max_input_size: 0,
        max_output_size: 24,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        stack_size: 256,
        heap_size: 0x4000,
        program_size: Some(0x1000),
    };
    let memory = MemoryLayout::try_new(&config).unwrap();
    let offset =
        |address| i32::try_from(i128::from(address) - i128::from(RAM_START_ADDRESS)).unwrap();
    let (multiply, result) = if occupied_bigint {
        (
            BigintFlavour::from_slot(0, false).unwrap().word(),
            asm::ld(7, 12, 0),
        )
    } else {
        // MUL x7, x2, x3, then write the same result word as the Xbigint call.
        (
            (1 << 25) | (3 << 20) | (2 << 15) | (7 << 7) | 0x33,
            asm::sd(12, 7, 0),
        )
    };
    let mut words = vec![
        asm::auipc(20, 0),
        asm::ld(2, 20, offset(memory.untrusted_advice_start)),
        asm::addi(3, 0, 7),
        asm::auipc(10, 2),
        asm::addi(10, 10, -12),
        asm::addi(11, 10, 32),
        asm::addi(12, 10, 64),
        asm::sd(10, 2, 0),
        asm::sd(11, 3, 0),
        multiply,
        result,
        asm::sd(20, 7, offset(memory.output_start)),
        asm::addi(10, 10, 1024),
        KeccakCall::KeccakF.word(),
        asm::ld(7, 10, 0),
        asm::sd(20, 7, offset(memory.output_start + 8)),
    ];
    words.resize(150, asm::addi(0, 0, 0));
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        config,
        DecodeMode::Strict,
        (),
        true,
        xbigint_configuration(),
        admission,
    )
    .unwrap();
    let mut source = trace_advised_source(
        elf,
        TraceInputs::new(
            Vec::new(),
            2_u64.to_le_bytes().to_vec(),
            Vec::new(),
            admitted.memory_config(),
        ),
        &preprocessing,
        admitted.image().entry_address,
        NonZeroUsize::new(32).unwrap(),
    );
    source.device.untrusted_advice.clear();
    assert!(!source.device.panic);
    let expected = [14_u64, 0xf125_8f79_40e1_dde7]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(source.device.outputs, expected);
    let statement = Statement {
        device: source.device,
        continuation: None,
    };
    Traced {
        log_t: TraceExponent::literal::<6>(),
        preprocessing,
        statement,
        execution: source.trace,
    }
}

// Append the first Xbigint entry after the M records, then realign the body.
pub(super) fn insert_count(
    bytes: &[u8],
    start: usize,
    block: &RecordBlock,
    class: BigintFlavour,
    count: u32,
) -> Vec<u8> {
    let id = RecordType::Bigint(class).id();
    assert!(block.count(id).is_none());
    let mut changed = bytes[..block.end].to_vec();
    changed[start] += 1;
    changed.push(id);
    changed.extend(count.to_le_bytes());
    changed.extend(count.to_le_bytes());
    let end = block.end + size_of::<u64>();
    changed.extend_from_slice(&bytes[block.end..end]);
    changed.resize(changed.len().next_multiple_of(8), 0);
    changed.extend_from_slice(&bytes[end.next_multiple_of(8)..]);
    changed
}

pub(super) fn xbigint_configuration() -> Configuration {
    Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint)
}
