#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "the synthetic package has a fixed header and chunk count"
)]

use super::{
    census::preconditions, compose, ChunkBytes, ExecutionStatement, FlatBytes, JoinError,
    NoObserver, VerifiedJoinEvent, MAX_EXECUTION_CHUNKS,
};
use crate::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    advice::AdvicePolicy,
    continuation::Continuation,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, ProofKind, PREFIX_BYTES},
    preprocessing::VerifierPreprocessing,
    program::PublicProgram,
    proof::inspect,
    snapshot::SnapshotIdentity,
    statement::Statement,
    whir::WhirBits,
};
use binary_jolt_arith::{Bytecode, Configuration, Layout};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig},
};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;

fn join_inputs() -> (VerifierPreprocessing<WhirBits>, ExecutionStatement) {
    let configuration = Configuration::RV64I;
    let log_K_ram = configuration.min_log_ram();
    let device = JoltDevice::new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 8,
        heap_size: 512,
        program_size: Some(8),
    });
    let layout = Layout::new(2, log_K_ram, device.memory_layout.get_lowest_address()).unwrap();
    let pc = RAM_START_ADDRESS;
    let halt = decode_instruction(0x6f, pc, false, RV64IMAC_JOLT).unwrap();
    let bytecode = Bytecode::preprocess(&[halt], &layout).unwrap();
    let image = device.memory_layout.remapped_word_address(pc).unwrap();
    let program = PublicProgram::new(&bytecode, vec![(image, 0x6f)], bytecode.pc_base()).unwrap();
    let row = rows::fixture(configuration, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let digest = admission.selected_row().digest();
    let preprocessing = VerifierPreprocessing::<WhirBits>::public(program, (), &admission)
        .with_descriptor(digest)
        .unwrap();
    let execution = ExecutionStatement {
        statement: Statement {
            device,
            continuation: None,
        },
        n_max: MAX_EXECUTION_CHUNKS,
    };
    (preprocessing, execution)
}

fn native_prefix(preprocessing: &VerifierPreprocessing<WhirBits>) -> Vec<u8> {
    let mut wire = Vec::new();
    ProofKind::RegisteredNative.write(&mut wire);
    wire.extend(preprocessing.admission().selected_row().digest().0);
    wire.extend([
        5,
        u8::try_from(Configuration::RV64I.min_log_ram()).unwrap(),
        0,
    ]);
    wire.extend(preprocessing.program().metadata().entry_pc.to_le_bytes());
    wire.resize(wire.len().next_multiple_of(8), 0);
    wire
}

// keep: (e) late chunk decode errors and oversized package rejection
#[test]
fn join_scans_more_than_256_chunk_headers() {
    let (preprocessing, mut execution) = join_inputs();
    let configuration = Configuration::RV64I;
    let pc = preprocessing.program().metadata().entry_pc;
    let snapshot = SnapshotIdentity::new(5, [0; 32], None).unwrap();
    let registers = vec![0; configuration.register_count()];
    let statements: Vec<_> = (0..=256)
        .map(|index| Statement {
            continuation: Some(match index {
                0 => Continuation::First {
                    pc_in: pc,
                    t_c: 2,
                    pc_out: pc,
                    r_out: registers.clone(),
                    snapshot_out: snapshot,
                },
                256 => Continuation::Last {
                    pc_in: pc,
                    c: index,
                    r_in: registers.clone(),
                    snapshot_in: snapshot,
                },
                _ => Continuation::Middle {
                    pc_in: pc,
                    c: index,
                    t_c: 2,
                    pc_out: pc,
                    r_in: registers.clone(),
                    r_out: registers.clone(),
                    snapshot_in: snapshot,
                    snapshot_out: snapshot,
                },
            }),
            ..execution.statement.clone()
        })
        .collect();
    let wire = native_prefix(&preprocessing);
    let mut chunks: Vec<_> = statements
        .iter()
        .map(|statement| ChunkBytes {
            statement,
            proof: &wire,
        })
        .collect();
    let certificates = [&[][..]; 256];
    let scan = |execution: &ExecutionStatement, chunks: &[ChunkBytes<'_>]| {
        let mut observed = false;
        let result = compose(
            FlatBytes {
                preprocessing: &preprocessing,
                execution,
                chunks,
                certificates: &certificates,
                policy: AdvicePolicy::Forbid,
                expected_advice: None,
                expected_halt_pc: None,
            },
            |_: VerifiedJoinEvent<'_>| observed = true,
        );
        assert!(!observed);
        result
    };
    assert!(matches!(
        scan(&execution, &chunks),
        Err(JoinError::UncertifiedProfile)
    ));
    let mut oversized = statements[128].clone();
    if let Some(Continuation::Middle { t_c, .. }) = &mut oversized.continuation {
        *t_c = (1 << 31) + 1;
    }
    chunks[128].statement = &oversized;
    assert!(matches!(
        scan(&execution, &chunks),
        Err(JoinError::Chunk { chunk: 128, source })
            if matches!(*source, BinaryJoltVerifierError::ContinuationStatement { check: 2 })
    ));
    chunks[128].statement = &statements[128];
    chunks.last_mut().unwrap().proof = &[];
    assert!(matches!(
        scan(&execution, &chunks),
        Err(JoinError::Chunk { chunk: 256, .. })
    ));

    let max = usize::try_from(MAX_EXECUTION_CHUNKS).unwrap();
    assert!(preconditions(&execution, max, max - 1).is_ok());
    assert!(matches!(
        preconditions(&execution, max + 1, max),
        Err(JoinError::Shape)
    ));
    execution.n_max = 256;
    assert!(matches!(scan(&execution, &chunks), Err(JoinError::Shape)));
    execution.n_max = MAX_EXECUTION_CHUNKS + 1;
    assert!(matches!(
        preconditions(&execution, 1, 0),
        Err(JoinError::Shape)
    ));
    execution.n_max = 0;
    assert!(matches!(
        preconditions(&execution, 1, 0),
        Err(JoinError::Shape)
    ));
}

// keep: (e) oversized proof lengths fail the borrowed census before body decoding
#[test]
fn borrowed_reader_checks_lengths_before_allocation() {
    let (preprocessing, execution) = join_inputs();
    let mut wire = native_prefix(&preprocessing);
    let bound = inspect(&wire, &preprocessing, &execution.statement)
        .unwrap()
        .byte_bound();
    wire.resize(usize::try_from(bound).unwrap() + 1, 0);
    assert!(matches!(
        compose(
            FlatBytes {
                preprocessing: &preprocessing,
                execution: &execution,
                chunks: &[ChunkBytes { statement: &execution.statement, proof: &wire }],
                certificates: &[],
                policy: AdvicePolicy::Forbid,
                expected_advice: None,
                expected_halt_pc: None,
            },
            NoObserver,
        ),
        Err(JoinError::Chunk { chunk: 0, source })
            if matches!(*source, BinaryJoltVerifierError::Wire { at: 0, error: ProofDecodeError::Length })
    ));
}

// keep: (e) the borrowed reader reports the first bad prefix in a mixed package
#[test]
fn borrowed_reader_requires_one_kind_for_the_package() {
    let (preprocessing, execution) = join_inputs();
    let mut first = Vec::new();
    ProofKind::RegisteredNative.write(&mut first);
    first.extend(preprocessing.admission().selected_row().digest().0);
    let mut advised = Vec::new();
    ProofKind::Advised.write(&mut advised);
    let chunks = [first.as_slice(), &advised, b"BJPF\x25\0\0\0\x01"].map(|proof| ChunkBytes {
        statement: &execution.statement,
        proof,
    });
    assert!(matches!(
        compose(
            FlatBytes {
                preprocessing: &preprocessing,
                execution: &execution,
                chunks: &chunks,
                certificates: &[&[], &[]],
                policy: AdvicePolicy::Permit,
                expected_advice: None,
                expected_halt_pc: None,
            },
            NoObserver,
        ),
        Err(JoinError::Chunk { chunk: 1, source })
            if matches!(*source, BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::Format(FormatError::DisallowedKind(7))
            ))
    ));
}

// keep: (e) the sibling kind pass reports each truncated field before reading a registration
#[test]
fn flat_chunk_prefix_reports_field_start_before_registration() {
    let (preprocessing, execution) = join_inputs();
    let mut prefix = Vec::new();
    ProofKind::RegisteredNative.write(&mut prefix);
    for cut in 0..PREFIX_BYTES {
        let chunks = [prefix.as_slice(), &prefix[..cut]].map(|proof| ChunkBytes {
            statement: &execution.statement,
            proof,
        });
        let result = compose(
            FlatBytes {
                preprocessing: &preprocessing,
                execution: &execution,
                chunks: &chunks,
                certificates: &[&[]],
                policy: AdvicePolicy::Forbid,
                expected_advice: None,
                expected_halt_pc: None,
            },
            NoObserver,
        );
        assert!(
            matches!(result, Err(JoinError::Chunk { chunk: 1, source })
            if matches!(*source, BinaryJoltVerifierError::Wire {
                at, error: ProofDecodeError::Truncated
            } if at == cut / 4 * 4)),
            "cut {cut}"
        );
    }
}
