//! Prove a small advised continuation and export every chunk's guest request.

use crate::{
    asm,
    continuation::Request,
    continuation_export::{chunk_directory, Index, Run, INDEX},
};
use binary_jolt_isa::{DecodeMode, INSTRUCTION_BYTES};
use binary_jolt_prover::{
    backend::BinaryJoltBackend, continuation::ChunkBuilder, prover::ProverPreprocessing,
};
use binary_jolt_trace::adapt_with_keccak_records;
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::statement::TraceExponent;
use binary_jolt_verifier::{
    admission::{
        descriptor::{exponent_mask, rows, DomainError},
        Admission,
    },
    continuation::Continuation,
    join::union::{MAX_CHUNK_CHILDREN, MAX_NODE_CHILDREN},
    statement::Statement,
    verifier::{verify, Chunk, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::{JoltProgram, TraceInputs};
use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
    fs,
    ops::Range,
    path::Path,
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const LOG_T: u8 = 6;
const DEFAULT_CHUNK_CAP: u32 = 4;
/// The default continuation fixture's chunk count.
const CHUNKS: usize = 3;
const SQUARE_X6_INTO_X7: u32 = 0x0263_03b3;

type FixtureResult<T> = Result<T, Box<dyn Error>>;

pub(super) fn address(words: &mut Vec<u32>, register: u8, address: u64) {
    let pc = RAM_START_ADDRESS + INSTRUCTION_BYTES * words.len() as u64;
    let offset = (address as i64 - pc as i64) as i32;
    let high = (offset + 0x800) >> 12;
    words.extend([
        asm::auipc(register, high),
        asm::addi(register, register, offset - (high << 12)),
    ]);
}

fn program(
    advice: &[u8],
    memory: &MemoryLayout,
    high_store: Option<u64>,
    chunks: usize,
    repeat_mul: bool,
) -> FixtureResult<Vec<u32>> {
    let high_word = (advice.len() - 1) / 8;
    let mut words = vec![asm::auipc(20, 0), asm::addi(6, 0, 3), SQUARE_X6_INTO_X7];
    if let Some(store) = high_store {
        address(&mut words, 20, store);
        words.push(asm::sd(20, 7, 0));
    }
    let terminal = chunks
        .checked_sub(1)
        .and_then(|cuts| cuts.checked_mul(1 << LOG_T))
        .ok_or("fixture trace length overflow")?;
    words.resize(terminal, asm::addi(0, 0, 0));
    if repeat_mul {
        let second_chunk = words
            .get_mut(1 << LOG_T)
            .ok_or("two-MUL fixture requires a middle chunk")?;
        *second_chunk = SQUARE_X6_INTO_X7;
    }
    address(
        &mut words,
        20,
        memory.untrusted_advice_start + 8 * high_word as u64,
    );
    words.push(asm::ld(8, 20, 0));
    address(&mut words, 20, memory.output_start);
    words.push(asm::sd(20, 8, 0));
    words.push(asm::jolt_success());
    Ok(words)
}

pub(super) fn generate(directory: &Path) -> FixtureResult<()> {
    generate_with_snapshot(directory, None, CHUNKS, false)
}

pub(super) fn generate_at_exponent(directory: &Path, n: u8) -> FixtureResult<()> {
    generate_with_snapshot(directory, Some(n), CHUNKS, false)
}

/// Generates a fixture of `chunks` chunks, two to the advised chunk cap.
pub(super) fn generate_chunks(directory: &Path, chunks: usize) -> FixtureResult<()> {
    generate_with_snapshot(directory, None, chunks, false)
}

pub(super) fn generate_two_mul(directory: &Path) -> FixtureResult<()> {
    generate_with_snapshot(directory, None, CHUNKS, true)
}

fn generate_with_snapshot(
    directory: &Path,
    snapshot_n: Option<u8>,
    chunks: usize,
    repeat_mul: bool,
) -> FixtureResult<()> {
    let max_chunks = MAX_CHUNK_CHILDREN
        .checked_mul(MAX_NODE_CHILDREN)
        .ok_or("fixture chunk cap overflow")?;
    if !(2..=max_chunks).contains(&chunks) {
        return Err(format!("a fixture has 2 to {max_chunks} chunks, not {chunks}").into());
    }
    let chunk_cap = u32::try_from(chunks)?.max(DEFAULT_CHUNK_CAP);
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK)?;
    if snapshot_n.is_some_and(|n| row.fields().sizes.ram_bits & exponent_mask(n, n) == 0) {
        return Err(DomainError::Dimension("snapshot RAM").into());
    }
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let mut advice = vec![0; 267];
    advice[264..].copy_from_slice(&[0x51, 0x62, 0x73]);
    // A nonzero word at index 2^(n-1) selects n and persists across both cuts.
    let high_offset = snapshot_n.map(|n| 8_u64 << (n - 1));
    let config = MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: (advice.len() as u64).next_power_of_two(),
        max_output_size: 8,
        stack_size: 256,
        heap_size: high_offset.map_or(0x1000, |offset| offset + 8),
        program_size: None,
    };
    let memory = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0x1000),
        ..config
    })?;
    let high_store = high_offset.map(|offset| memory.get_lowest_address() + offset);
    let elf = build_elf64(
        &program(&advice, &memory, high_store, chunks, repeat_mul)?,
        &[],
        StrtabOrder::GnuLd,
    );
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        config,
        DecodeMode::Strict,
        (),
        true,
        RV64IM_ZICCLSM_XKECCAK,
        &admission,
    )?;
    let memory_config = admitted.memory_config();
    let memory = MemoryLayout::try_new(&memory_config)?;
    if high_store.is_some_and(|store| store < memory.heap_end - memory.heap_size) {
        return Err("snapshot fixture store falls below the heap".into());
    }
    let entry_pc = admitted.image().entry_address;
    let profile = preprocessing.bytecode().configuration().source_profile();
    let mut source = SourceTracerBackend::with_row_capacity(64)
        .with_profile(profile)
        .with_misaligned_accesses(true)
        .with_protected_words(admitted.protected_words().clone())
        .trace_keccak(
            &JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa()),
            TraceInputs::new(Vec::new(), advice.clone(), Vec::new(), memory_config),
        )?;
    if source.device.panic || !source.device.outputs.starts_with(&advice[264..]) {
        return Err("advised fixture program did not output its last advice bytes".into());
    }
    source.device.untrusted_advice.clear();
    let mut execution = adapt_with_keccak_records(
        preprocessing.bytecode(),
        &preprocessing.image(),
        &memory,
        entry_pc,
        source.trace,
    )?;
    // End the trace at the first terminal stall instead of padding Last with it.
    let stall = *execution.facts.last().ok_or("empty advised trace")?;
    let end = execution
        .facts
        .iter()
        .position(|fact| *fact == stall)
        .ok_or("missing terminal stall")?;
    execution.facts.truncate(end + 1);
    let genesis = Statement {
        continuation: None,
        device: source.device,
    };

    let backend = BinaryJoltBackend::optimized();
    let parameters = Default::default();
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &genesis,
        TraceExponent::literal::<LOG_T>(),
        None,
        &parameters,
    )?
    .with_untrusted_advice(&advice, chunk_cap)?
    .with_captured_records(
        execution.precompile_records.take().unwrap_or_default(),
        std::mem::take(&mut execution.gf_pairs),
    );
    builder.queue_ports(&execution.ports, &execution.straddles)?;
    let (mut builder, mut sealer) = builder
        .into_prover(&backend)
        .with_validated_trace(&execution.facts)?
        .into_parts();
    let mut proven = Vec::new();
    for &fact in &execution.facts {
        if let Some(witness) = builder.push(fact)? {
            proven.push(sealer.prove(witness)?);
        }
    }
    proven.push(sealer.prove(builder.finish()?)?);
    let common = sealer
        .advised_execution()
        .ok_or("missing advised execution")?;
    if proven.len() != chunks {
        return Err(format!("expected {chunks} chunks, proved {}", proven.len()).into());
    }
    if let Some(n) = snapshot_n {
        for (index, chunk) in proven.iter().enumerate() {
            let block = chunk
                .chunk
                .statement
                .continuation
                .as_ref()
                .ok_or("snapshot fixture has no continuation")?;
            if block.snapshot_in().map(|snapshot| snapshot.n()) != (index > 0).then_some(n)
                || block.snapshot_out().map(|snapshot| snapshot.n())
                    != (index + 1 < chunks).then_some(n)
            {
                return Err(
                    format!("chunk {index} did not carry the expected snapshot n={n}").into(),
                );
            }
        }
    }
    let verifier = preprocessing.verifier();
    let key = verifier.key().ok_or("missing committed key")?.to_bytes();
    let (chunks, certificates): (Vec<_>, Vec<_>) = proven
        .into_iter()
        .map(|proven| (proven.chunk, proven.certificate))
        .unzip();
    let receipts = chunks
        .iter()
        .map(|chunk| {
            verify(VerifyRequest::chunk_bytes(
                verifier,
                &chunk.statement,
                &chunk.proof,
                Chunk(Some(common)),
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Run {
        configuration: preprocessing.bytecode().configuration(),
        key: &key,
        genesis: &genesis,
        advice: common,
        preprocessing: verifier,
        chunks: &chunks,
        receipts: &receipts,
    }
    .export(directory, |index| {
        let chunk = &chunks[index];
        let statement = &chunk.statement;
        let certificate = certificates[index]
            .as_ref()
            .map(|certificate| -> FixtureResult<_> {
                let n = statement
                    .continuation
                    .as_ref()
                    .and_then(Continuation::snapshot_in)
                    .ok_or("missing incoming snapshot")?
                    .n();
                Ok(certificate.to_bytes(n)?)
            })
            .transpose()
            .map_err(|error| error.to_string())?;
        Ok(certificate)
    })
    .map_err(|error| error as Box<dyn Error>)
}

/// Proves a small committed program under the recursion node's row and frames
/// it as an Upper child, as a control for host framing and Single proof verification in
/// advice packing. The program copies its advice, a synthetic receipt with a five-byte
/// placeholder context, to its output, and its public input is empty. The child lies
/// outside union admission: a union verifier refuses its receipt context before it
/// compares the key.
#[cfg(test)]
pub(super) fn recursive_child() -> FixtureResult<Vec<u8>> {
    use crate::recursion_union::{encode_child, node_descriptor};
    use binary_jolt_prover::{plane::BinaryJoltWitness, prover::prove_with_untrusted_advice};
    use binary_jolt_verifier::{
        advice::AdviceRegion,
        join::{
            group::{IntervalReceipt, NodeKind, Port},
            union::encode_output,
        },
        statement::CheckedInputs,
    };

    let advice = encode_output(&IntervalReceipt {
        context: vec![7; 5],
        start: 0,
        end: 1,
        kind: NodeKind::Upper,
        left: Port::Genesis {
            entry_pc: RAM_START_ADDRESS,
        },
        right: Port::Completion {
            final_pc: RAM_START_ADDRESS + 4,
        },
    })?;
    let config = MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: (advice.len() as u64).next_power_of_two(),
        max_output_size: advice.len() as u64,
        stack_size: 256,
        heap_size: 0x1000,
        program_size: Some(0x1000),
    };
    let memory = MemoryLayout::try_new(&config)?;
    let mut words = Vec::new();
    address(&mut words, 5, memory.untrusted_advice_start);
    address(&mut words, 6, memory.output_start);
    for offset in (0..advice.len() as i32).step_by(8) {
        words.extend([asm::ld(7, 5, offset), asm::sd(6, 7, offset)]);
    }
    words.extend([0x0263_03b3, asm::jolt_success()]); // mul x7,x6,x6
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let row = node_descriptor()?;
    let configuration = row.fields().configuration;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        config,
        DecodeMode::Strict,
        (),
        false,
        configuration,
        &admission,
    )?;
    let (image, memory_config, protected) = admitted.into_parts();
    let profile = configuration.source_profile();
    let elf = JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa());
    let memory = MemoryLayout::try_new(&memory_config)?;
    let entry_pc = image.entry_address;
    let mut source = SourceTracerBackend::with_row_capacity(64)
        .with_profile(profile)
        .with_protected_words(protected)
        .trace_keccak(
            &elf,
            TraceInputs::new(Vec::new(), advice.clone(), Vec::new(), memory_config),
        )?;
    if source.device.panic || source.device.outputs != advice {
        return Err("recursive child program did not output its receipt".into());
    }
    source.device.untrusted_advice.clear();
    let execution = adapt_with_keccak_records(
        preprocessing.bytecode(),
        &preprocessing.image(),
        &memory,
        entry_pc,
        source.trace,
    )?;
    let statement = Statement {
        continuation: None,
        device: source.device,
    };
    let verifier = preprocessing.verifier();
    let checked = CheckedInputs::of_statement(
        verifier,
        &statement,
        TraceExponent::try_from(u64::from(execution.log_T()))?,
        execution.log_K_ram.max(configuration.min_log_ram() as u8),
        execution.final_pc(),
    )?;
    let mut initial_ram = preprocessing.initial_ram(&checked);
    let region = AdviceRegion::new(&memory, advice.len() as u64)?;
    initial_ram.extend(
        advice
            .chunks(8)
            .zip(region.start_word()..)
            .filter_map(|(bytes, index)| {
                let word = u64::from_le_bytes(bytes.try_into().ok()?);
                (word != 0).then_some((index, word))
            }),
    );
    initial_ram.sort_unstable_by_key(|&(index, _)| index);
    let witness = BinaryJoltWitness::from_captured_facts(
        checked.layout().clone(),
        preprocessing.shared_bytecode().clone(),
        &execution.facts,
        initial_ram,
        &memory,
        &execution.ports,
        &execution.straddles,
        execution.precompile_records,
        Some(&execution.gf_pairs),
    )?;
    let wire = prove_with_untrusted_advice(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
        &advice,
    )?;
    let key = verifier.key().ok_or("missing committed key")?.to_bytes();
    encode_child(&key, &statement, &wire)
        .map_err(|code| format!("cannot frame the recursive child ({code})").into())
}

/// The number of chunks an indexed export lists.
pub(super) fn chunk_count(directory: &Path) -> FixtureResult<usize> {
    let index: Index = serde_json::from_slice(&fs::read(directory.join(INDEX))?)?;
    Ok(index.chunks.len())
}

/// Why a chunk range of an indexed export cannot be loaded.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum RangeError {
    Empty(Range<usize>),
    PastEnd {
        end: usize,
        chunks: usize,
    },
    /// The directory of chunk `index` holds chunk `held` of an execution of `count` chunks.
    Misplaced {
        index: usize,
        held: Option<u32>,
        count: u32,
    },
}

impl Display for RangeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Empty(range) => write!(f, "empty chunk range [{}, {})", range.start, range.end),
            Self::PastEnd { end, chunks } => {
                write!(
                    f,
                    "chunk range ends at {end}, past the {chunks} exported chunks"
                )
            }
            Self::Misplaced { index, held, count } => write!(
                f,
                "directory of chunk {index} holds chunk {held:?} of a {count}-chunk execution"
            ),
        }
    }
}

impl Error for RangeError {}

/// Reads chunks `range` of an indexed export as (context, request) pairs. Refuses an empty
/// range, a range past the indexed chunk count, and a directory holding another chunk.
pub(super) fn read_requests(
    directory: &Path,
    range: Range<usize>,
) -> FixtureResult<Vec<(Vec<u8>, Vec<u8>)>> {
    let chunks = chunk_count(directory)?;
    if range.is_empty() {
        return Err(RangeError::Empty(range).into());
    }
    if range.end > chunks {
        return Err(RangeError::PastEnd {
            end: range.end,
            chunks,
        }
        .into());
    }
    range
        .map(|index| {
            let path = directory.join(chunk_directory(index));
            let context = fs::read(path.join("context.bin"))?;
            let request = fs::read(path.join("accepted.bin"))?;
            let parsed = Request::parse(&request, &context)
                .map_err(|code| format!("{} ({code})", path.display()))?;
            let held = parsed
                .statement
                .continuation
                .as_ref()
                .map(Continuation::index);
            if held != Some(index as u32) || parsed.chunk_count as usize != chunks {
                return Err(RangeError::Misplaced {
                    index,
                    held,
                    count: parsed.chunk_count,
                }
                .into());
            }
            Ok((context, request))
        })
        .collect()
}
