use std::{collections::BTreeSet, env, fs, path::Path};

use binary_jolt_arith::Bytecode;
use binary_jolt_isa::{AdmittedAdviceElf, DecodeMode, ImageWords};
use binary_jolt_prover::prover::advice_identity;
use binary_jolt_recursion::{scoped_eth::sha256, PipelineResult};
use binary_jolt_verifier::{
    admission::{Admission, DescriptorPolicy},
    advice::{AdvicePolicy, CheckedAdvisedExecution},
    join::{compose, ChunkBytes, ExecutionStatement, FlatBytes, VerifiedJoinEvent},
    key::ProgramKey,
    preprocessing::VerifierPreprocessing,
    program::describe,
    proof::inspect,
    public::bytecode::HaltSuccessor,
    statement::Statement,
    whir::{params::DEFAULT_SET_ID, WhirBits},
};
use common::jolt_device::MemoryLayout;
use serde::Serialize;

use crate::xbigint_caller::{
    evidence::{CaseEvidence, Events, Index},
    read_pinned,
    statement::PublicStatement,
    Args, Case, Inputs,
};

#[derive(Serialize)]
struct Replay {
    #[serde(flatten)]
    index: Index,
    producer_index_sha256: String,
    executable_sha256: String,
    verified: bool,
}

pub fn run(inputs: &Inputs, args: &Args) -> PipelineResult<()> {
    let root = args
        .proofs
        .as_ref()
        .ok_or("missing proof directory")?
        .canonicalize()?;
    let raw_index = fs::read(root.join("index.json"))?;
    let index: Index = serde_json::from_slice(&raw_index)?;
    if index.pins != inputs.pins || index.cases.len() != inputs.cases.len() {
        return Err("proof inventory differs from pinned inputs".into());
    }
    for (case, record) in inputs.cases.iter().zip(&index.cases) {
        verify_case(inputs, &root, case, record)?;
    }
    let receipt = Replay {
        index,
        producer_index_sha256: sha256(&raw_index),
        executable_sha256: sha256(&fs::read(env::current_exe()?)?),
        verified: true,
    };
    fs::write(&args.out, serde_json::to_vec_pretty(&receipt)?)?;
    Ok(())
}

fn verify_case(
    inputs: &Inputs,
    root: &Path,
    case: &Case,
    record: &CaseEvidence,
) -> PipelineResult<()> {
    let files = &record.files;
    let count = record.cuts.len();
    if record.case_id != case.case_id
        || record.source != case.source
        || record.precompile != case.precompile
        || record.elf_sha256 != case.elf_sha256
        || record.expected_output_sha256 != case.expected_output_sha256
        || record.actual_output_sha256 != case.expected_output_sha256
        || record.key_digest != case.binding.key_digest
        || record.descriptor_digest != case.binding.descriptor_digest
        || record.dispatch_spans != case.dispatch_spans
        || count == 0
        || count != files.statements.len()
        || count != record.proofs.len()
        || count.checked_sub(1) != Some(files.seams.len())
        || u32::try_from(count)? > case.execution.n_max
    {
        return Err(format!(
            "{}: proof record differs from pinned caller or is incomplete",
            case.case_id
        )
        .into());
    }
    let inventory = [
        &files.elf,
        &files.output,
        &files.key,
        &files.descriptor,
        &files.framed_advice,
        &files.events,
        &files.genesis,
        &files.context,
    ]
    .into_iter()
    .chain(&files.statements)
    .chain(&files.seams)
    .chain(&record.proofs);
    let mut seen = BTreeSet::new();
    for file in inventory {
        if !file.path.starts_with(Path::new(&case.case_id)) || !seen.insert(&file.path) {
            return Err("repeated or foreign file in caller proof inventory".into());
        }
    }

    let elf = files.elf.read(root)?;
    let output = files.output.read(root)?;
    let advice = files.framed_advice.read(root)?;
    if elf != read_pinned(&inputs.root.join(&case.elf), &case.elf_sha256)?
        || output
            != read_pinned(
                &inputs.root.join(&case.expected_output),
                &case.expected_output_sha256,
            )?
        || advice
            != read_pinned(
                &inputs.root.join(&case.framed_advice),
                &case.framed_advice_sha256,
            )?
        || files.descriptor.read(root)? != inputs.row.encode()
    {
        return Err(format!(
            "{}: retained caller inputs differ from their pins",
            case.case_id
        )
        .into());
    }

    let (verifier, genesis) = reopen(inputs, case, &elf, &files.key.read(root)?, output)?;
    let retained =
        serde_json::from_slice::<PublicStatement>(&files.genesis.read(root)?)?.try_into()?;
    if genesis != retained {
        return Err("retained genesis differs from pinned caller statement".into());
    }
    let execution = ExecutionStatement {
        statement: genesis,
        n_max: case.execution.n_max,
    };
    let events: Events = serde_json::from_slice(&files.events.read(root)?)?;
    events.check(case.execution.trace_limit)?;
    if events.source_cycles != case.execution.source_cycles
        || events.adapted_cycles != case.execution.adapted_cycles
    {
        return Err("retained trace lengths differ from pinned caller geometry".into());
    }
    events.check_spans(case)?;
    let statements = files
        .statements
        .iter()
        .map(|file| serde_json::from_slice::<PublicStatement>(&file.read(root)?)?.try_into())
        .collect::<PipelineResult<Vec<Statement>>>()?;
    let proofs = record
        .proofs
        .iter()
        .map(|file| file.read(root))
        .collect::<PipelineResult<Vec<_>>>()?;
    let seams = files
        .seams
        .iter()
        .map(|file| file.read(root))
        .collect::<PipelineResult<Vec<_>>>()?;
    let chunks: Vec<_> = statements
        .iter()
        .zip(&proofs)
        .map(|(statement, proof)| ChunkBytes { statement, proof })
        .collect();
    let certificates: Vec<_> = seams.iter().map(Vec::as_slice).collect();

    let identity = advice_identity(&execution.statement.device.memory_layout, &advice)?;
    let mut common = None;
    compose(
        FlatBytes {
            preprocessing: &verifier,
            execution: &execution,
            chunks: &chunks,
            certificates: &certificates,
            policy: AdvicePolicy::Require,
            expected_advice: Some(&identity),
            expected_halt_pc: Some(case.execution.halt_pc),
        },
        |event: VerifiedJoinEvent<'_>| {
            if let VerifiedJoinEvent::Chunk {
                index: 0, advice, ..
            } = event
            {
                common = advice.cloned();
            }
        },
    )?;
    let common = common.ok_or("verified execution omitted its advice context")?;
    if common.canonical_bytes() != files.context.read(root)? {
        return Err("retained context differs from admitted caller and advice".into());
    }
    check_cuts(
        &verifier,
        &common,
        &chunks,
        record,
        &events,
        case.execution.log_t,
    )
}

/// Checks that the retained cuts tile the event interval and match each verified proof header.
fn check_cuts(
    verifier: &VerifierPreprocessing<WhirBits>,
    common: &CheckedAdvisedExecution,
    chunks: &[ChunkBytes<'_>],
    record: &CaseEvidence,
    events: &Events,
    log_t: u8,
) -> PipelineResult<()> {
    let mut cursor = 0;
    for (chunk, cut) in chunks.iter().zip(&record.cuts) {
        let [start, end] = cut.interval;
        let live = end.checked_sub(start).ok_or("reversed proof cut")?;
        if start != cursor
            || cut.interval != cut.source_interval
            || chunk
                .statement
                .continuation
                .as_ref()
                .and_then(|part| part.t_c())
                .is_some_and(|rows| usize::try_from(rows) != Ok(live))
            || cut.class_counts != events.count(cut.source_interval)?
        {
            return Err("retained cut disagrees with the verified statement or PortCycles".into());
        }
        let proof = inspect(chunk.proof, verifier, chunk.statement)?;
        common.check_binding(proof.advice().ok_or("missing advised chunk header")?)?;
        if proof.parameter_set() != DEFAULT_SET_ID
            || proof.log_T().get() != log_t
            || proof.log_T().get() != cut.log_t
            || live > proof.log_T().cycles()
            || proof.log_K_ram() != cut.log_ram
            || proof.counts().map(|counts| counts.counts) != Some(cut.class_counts)
        {
            return Err(
                "verified proof header disagrees with retained cut counts or dimensions".into(),
            );
        }
        cursor = end;
    }
    if cursor != events.adapted_cycles {
        return Err("proof cuts do not cover the complete event interval".into());
    }
    Ok(())
}

fn reopen(
    inputs: &Inputs,
    case: &Case,
    elf: &[u8],
    key_bytes: &[u8],
    output: Vec<u8>,
) -> PipelineResult<(VerifierPreprocessing<WhirBits>, Statement)> {
    let row = &inputs.row;
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode())?;
    let key =
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), key_bytes, &admission)?;
    if hex::encode(key.digest()) != case.binding.key_digest {
        return Err("retained key does not match the pinned ELF key".into());
    }
    let configuration = row.fields().configuration;
    let image = AdmittedAdviceElf::decode(
        elf,
        case.execution.memory(),
        &configuration.source_profile(),
        DecodeMode::DataHoles,
    )?;
    let memory = image.memory_config();
    let layout = MemoryLayout::try_new(&memory)?;
    let bytecode = Bytecode::preprocess_image(
        &image.image().instructions,
        layout.get_lowest_address(),
        configuration,
    )?
    .with_continuations()?;
    let words = ImageWords::image_words(image.image(), layout.get_lowest_address())?;
    let program = describe(&bytecode, &words, image.image().entry_address)?;
    if key.program_digest() != &program.program_digest
        || key.metadata() != &program.metadata
        || !HaltSuccessor::ends_at(&bytecode, case.execution.halt_pc, false)
    {
        return Err("retained key or terminal PC disagrees with the pinned ELF".into());
    }
    let verifier = VerifierPreprocessing::committed(key, (), &admission);
    let genesis = case.execution.genesis(memory, output)?;
    Ok((verifier, genesis))
}
