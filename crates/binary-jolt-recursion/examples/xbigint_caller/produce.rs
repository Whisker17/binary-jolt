use std::{fs, path::Path, time::Instant};

use binary_jolt_arith::TraceExponent;
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{ChunkBuilder, ProvenChunk},
    prover::ProverPreprocessing,
};
use binary_jolt_recursion::{scoped_eth::sha256, PipelineResult};
use binary_jolt_tracer::{
    segment::{RecordDomains, Scout},
    BinaryJoltProgram, SourceTracerBackend,
};
use binary_jolt_verifier::{
    admission::{Admission, DescriptorPolicy},
    advice::CheckedAdvisedExecution,
    proof::inspect,
    statement::Statement,
    whir::WhirBits,
};
use common::{jolt_device::MemoryConfig, protected_words::ProtectedWords};
use jolt_program::execution::TraceInputs;
use tempfile::tempdir_in;

use crate::xbigint_caller::{
    evidence::{CaseEvidence, Cut, Events, FileRef, Files, Index, PortEvent},
    read_pinned,
    statement::PublicStatement,
    Case, Inputs,
};

pub fn run(inputs: &Inputs, root: &Path) -> PipelineResult<()> {
    if root.try_exists()? {
        return Err("caller proof output already exists".into());
    }
    let parent = root
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staged = tempdir_in(parent)?;
    let mut cases = Vec::new();
    for case in &inputs.cases {
        cases.push(prove_case(inputs, case, staged.path())?);
    }
    let index = Index {
        pins: inputs.pins.clone(),
        cases,
    };
    fs::write(
        staged.path().join("index.json"),
        serde_json::to_vec_pretty(&index)?,
    )?;
    fs::rename(staged.path(), root)?;
    Ok(())
}

fn prove_case(inputs: &Inputs, case: &Case, root: &Path) -> PipelineResult<CaseEvidence> {
    let started = Instant::now();
    let elf = read_pinned(&inputs.root.join(&case.elf), &case.elf_sha256)?;
    let framed_advice = read_pinned(
        &inputs.root.join(&case.framed_advice),
        &case.framed_advice_sha256,
    )?;
    let expected_output = read_pinned(
        &inputs.root.join(&case.expected_output),
        &case.expected_output_sha256,
    )?;
    let row = &inputs.row;
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        case.execution.memory(),
        DecodeMode::DataHoles,
        (),
        true,
        row.fields().configuration,
        &Admission::admit(DescriptorPolicy::release(), &row.encode())?,
    )?;
    let key = preprocessing.key().ok_or("missing committed caller key")?;
    let key_digest = hex::encode(key.digest());
    if key_digest != case.binding.key_digest {
        return Err(format!("{}: admitted ELF differs from pinned key", case.case_id).into());
    }
    let memory = admitted.memory_config();
    let genesis = case.execution.genesis(memory, expected_output)?;
    let source = Source {
        elf: &elf,
        advice: &framed_advice,
        memory,
        preprocessing: &preprocessing,
        protected: admitted.protected_words(),
        genesis: &genesis,
        case,
    };
    let parameters = Default::default();
    let backend = BinaryJoltBackend::optimized();
    let builder = ChunkBuilder::new(
        &preprocessing,
        &genesis,
        TraceExponent::try_from(u64::from(case.execution.log_t))?,
        case.execution.ram_exponents.as_deref(),
        &parameters,
    )?
    .with_untrusted_advice(&framed_advice, case.execution.n_max)?;
    fs::create_dir(root.join(&case.case_id))?;
    let (builder, mut sealer) = builder.into_prover(&backend).into_parts();
    let mut proof_files = ProofFiles::default();
    let mut ports = Vec::new();
    let mut cycles = 0_usize;
    let execution = builder
        .plan_execution(
            |domains, image| source.start(domains, image),
            |scout| source.check_halt(scout),
            |assembler, cut| -> PipelineResult<bool> {
                let end = cycles
                    .checked_add(cut.admitted_rows())
                    .filter(|&rows| rows <= case.execution.trace_limit)
                    .ok_or("caller trace exceeds its pinned limit")?;
                let witness = assembler.assemble_planned(cut, || {})?;
                for call in witness.witness().port_calls() {
                    let mut call = call.clone();
                    call.cycle = call
                        .cycle
                        .checked_add(cycles)
                        .ok_or("port cycle overflow")?;
                    ports.push(PortEvent::from(&call));
                }
                let proof = sealer.prove_cpu_stream(witness)?;
                let common = sealer.advised_execution().ok_or("missing checked advice")?;
                proof_files.push(root, &source, proof, common)?;
                cycles = end;
                Ok(true)
            },
        )?
        .ok_or("caller trace stopped before its halt")?;
    let common = sealer.advised_execution().ok_or("missing checked advice")?;
    let output = execution.device.outputs;
    let events = Events {
        source_cycles: execution.dimensions.trace_length,
        adapted_cycles: cycles,
        ports,
    };
    events.check(case.execution.trace_limit)?;
    events.check_spans(case)?;
    proof_files.check_cuts(&events)?;
    Ok(CaseEvidence {
        case_id: case.case_id.clone(),
        source: case.source,
        precompile: case.precompile.clone(),
        elf_sha256: case.elf_sha256.clone(),
        expected_output_sha256: case.expected_output_sha256.clone(),
        actual_output_sha256: sha256(&output),
        key_digest,
        descriptor_digest: hex::encode(row.digest().0),
        dispatch_spans: case.dispatch_spans.clone(),
        cuts: proof_files.cuts,
        proofs: proof_files.proofs,
        files: Files {
            elf: source.write(root, "caller.elf", &elf)?,
            output: source.write(root, "output.bin", &output)?,
            key: source.write(root, "key.bin", &key.to_bytes())?,
            descriptor: source.write(root, "descriptor.bin", &row.encode())?,
            framed_advice: source.write(root, "framed-advice.bin", &framed_advice)?,
            events: source.write(root, "events.json", &serde_json::to_vec(&events)?)?,
            genesis: source.write(
                root,
                "genesis.json",
                &serde_json::to_vec(&PublicStatement::from(&genesis))?,
            )?,
            context: source.write(root, "context.bin", common.canonical_bytes())?,
            statements: proof_files.statements,
            seams: proof_files.seams,
        },
        cpu_elapsed_ms: u64::try_from(started.elapsed().as_millis())?,
    })
}

struct Source<'a> {
    elf: &'a [u8],
    advice: &'a [u8],
    memory: MemoryConfig,
    preprocessing: &'a ProverPreprocessing<WhirBits>,
    protected: &'a ProtectedWords,
    genesis: &'a Statement,
    case: &'a Case,
}

impl Source<'_> {
    fn start(&self, domains: RecordDomains, image: &[(u64, u64)]) -> PipelineResult<Scout> {
        let bytecode = self.preprocessing.bytecode();
        let program = BinaryJoltProgram::from_elf_bytes_with_profile(
            self.elf.to_vec(),
            bytecode.configuration().source_profile(),
        );
        let backend = SourceTracerBackend::for_bytecode(bytecode, DecodeMode::DataHoles)
            .with_protected_words(self.protected.clone())
            .with_program_end_limit(self.genesis.device.memory_layout.stack_end);
        Ok(backend.start_scout_with_ram(
            &program,
            TraceInputs::new(Vec::new(), self.advice.to_vec(), Vec::new(), self.memory),
            domains,
            Some(image),
        )?)
    }

    fn check_halt(&self, scout: &Scout) -> PipelineResult<()> {
        let device = scout.device();
        let pc = scout.checkpoint().pc;
        let rows = scout.dimensions().trace_length;
        let execution = &self.case.execution;
        if device.panic
            || device.outputs != self.genesis.device.outputs
            || pc != execution.halt_pc
            || rows != execution.source_cycles
            || rows != execution.adapted_cycles
        {
            return Err(format!(
                "{}: guest output, terminal PC or source geometry differs",
                self.case.case_id
            )
            .into());
        }
        Ok(())
    }

    fn write(&self, root: &Path, name: &str, bytes: &[u8]) -> PipelineResult<FileRef> {
        FileRef::write(root, Path::new(&self.case.case_id).join(name), bytes)
    }
}

#[derive(Default)]
struct ProofFiles {
    cuts: Vec<Cut>,
    statements: Vec<FileRef>,
    proofs: Vec<FileRef>,
    seams: Vec<FileRef>,
}

impl ProofFiles {
    fn push(
        &mut self,
        root: &Path,
        source: &Source<'_>,
        mut proved: ProvenChunk,
        common: &CheckedAdvisedExecution,
    ) -> PipelineResult<()> {
        let index = self.proofs.len();
        let statement = &proved.chunk.statement;
        let bytes = &proved.chunk.proof;
        let proof = inspect(bytes, source.preprocessing.verifier(), statement)?;
        common.check_binding(proof.advice().ok_or("missing advised chunk header")?)?;
        let start = self.cuts.last().map_or(0, |cut| {
            let [_, end] = cut.interval;
            end
        });
        let end = match statement.continuation.as_ref().and_then(|part| part.t_c()) {
            Some(count) => start
                .checked_add(usize::try_from(count)?)
                .ok_or("cut interval overflow")?,
            None => start,
        };
        let counts = proof
            .counts()
            .ok_or("scoped proof has no bigint header")?
            .counts;
        let cut = Cut {
            interval: [start, end],
            source_interval: [start, end],
            log_t: proof.log_T().get(),
            log_ram: proof.log_K_ram(),
            class_counts: counts,
        };
        self.proofs
            .push(source.write(root, &format!("{index}.proof"), bytes)?);
        self.statements.push(source.write(
            root,
            &format!("{index}.statement.json"),
            &serde_json::to_vec(&PublicStatement::from(statement))?,
        )?);
        if let Some(seam) = proved.take_certificate_wire()? {
            self.seams
                .push(source.write(root, &format!("{index}.seam"), &seam.bytes)?);
        }
        self.cuts.push(cut);
        Ok(())
    }

    fn check_cuts(&mut self, events: &Events) -> PipelineResult<()> {
        let last = self
            .cuts
            .last_mut()
            .ok_or("producer emitted no terminal cut")?;
        let [start, _] = last.interval;
        last.interval = [start, events.adapted_cycles];
        last.source_interval = [start, events.source_cycles];
        for cut in &self.cuts {
            if events.count(cut.source_interval)? != cut.class_counts {
                return Err("encoded proof count differs from caller events in its cut".into());
            }
        }
        Ok(())
    }
}
