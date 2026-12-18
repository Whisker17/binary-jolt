//! Guest execution, admission and proof export for recursion nodes.
#![expect(non_snake_case, reason = "dimension names follow the cycle layout")]

use crate::{
    corpus::{Guest, InputBinding},
    manifest::{LocatedElf, ProgramManifest},
    node_guest::NodeRelease,
    node_rows,
    provenance::sha256,
    recursion_node_diagnostics::GuestDiagnostics,
    recursion_union::{encode_child, node_descriptor, Child},
};
use binary_jolt_arith::{integer::MOpcode, Bytecode, TraceExponent};
use binary_jolt_isa::{admit_advice_elf, SourceTraceRow};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    plane::BinaryJoltWitness,
    prover::{prove_with_untrusted_advice, ProverPreprocessing},
};
use binary_jolt_trace::{adapt_with_keccak_records, Program};
use binary_jolt_tracer::{KeccakTrace, SourceTracerBackend};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::proof::inspect;
use binary_jolt_verifier::{
    admission::{
        descriptor::{DomainContext, RegistrationDescriptor},
        Admission, Dimensions,
    },
    advice::{check_context, AdviceRegion},
    continuation::Role,
    join::{
        group::{IntervalReceipt, NodeKind},
        union::{decode_output, NodeContext, NodeProof},
    },
    key::ProgramMetadata,
    program::{describe, ProgramMode},
    statement::{CheckedInputs, Statement},
    whir::WhirBits,
};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_program::execution::{JoltProgram, TraceError, TraceInputs};
use serde_json::json;
use std::{
    env::{var, VarError},
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[path = "measure.rs"]
mod measure;

#[path = "refusals.rs"]
mod refusals;

pub(super) use measure::check_node;
pub(super) use refusals::check_node_refusals;

type NodeResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum NodeProver {
    Cpu,
}

impl NodeProver {
    fn selected() -> NodeResult<Self> {
        match var("BINARY_JOLT_NODE_PROVER").as_deref() {
            Ok("cpu") | Err(VarError::NotPresent) => Ok(Self::Cpu),
            _ => Err("BINARY_JOLT_NODE_PROVER expects cpu".into()),
        }
    }
}

pub(super) fn run(
    elf: &Path,
    traps: &Path,
    public_request: &Path,
    advice: &Path,
    output: &Path,
) -> NodeResult<()> {
    let started = Instant::now();
    let elf = fs::read(elf)?;
    let row = node_descriptor()?;
    let (guest, memory) = Guest::load_node(
        &elf,
        &fs::read_to_string(traps)?,
        NodeKind::Upper,
        &row,
        None,
    )?;
    let metadata = guest.preprocessed.verifier().program().metadata().clone();
    let (image, preprocessing) =
        NodeImage::from_loaded(elf, guest, NodeKind::Upper, memory, metadata)?;
    let public = fs::read(public_request)?;
    let advice = fs::read(advice)?;
    let node = ProvingImage::new(image, preprocessing)?;
    let load_seconds = started.elapsed().as_secs_f64();
    let prepared = node.prepare(&public, advice)?;
    let mode = NodeProver::selected()?;
    let proving = Instant::now();
    let (wire, log_K_ram) = match mode {
        NodeProver::Cpu => prepared.prove_cpu()?,
    };
    prepared
        .complete(wire, log_K_ram, proving.elapsed().as_secs_f64())
        .verify(output, load_seconds)
}

/// Writes the node key and its build manifest, `<output>.manifest.json`. The ELF needs
/// the build record its producer wrote beside it.
pub(super) fn export_key(elf: &Path, traps: &Path, output: &Path) -> NodeResult<()> {
    let elf = LocatedElf::read(elf)?;
    let (guest, memory) = Guest::load_node(
        elf.bytes(),
        &fs::read_to_string(traps)?,
        NodeKind::Upper,
        &node_descriptor()?,
        None,
    )?;
    let preprocessing = guest.preprocessed;
    let manifest = ProgramManifest::generate(&elf, &memory, preprocessing.verifier())?;
    let key = preprocessing.key().ok_or("committed node has no key")?;
    fs::write(output, key.to_bytes())?;
    fs::write(sidecar(output, ".manifest.json"), manifest.to_json()?)?;
    println!(
        "{}",
        json!({"kind": "recursion_node_key", "manifest": manifest})
    );
    Ok(())
}

pub(super) fn load_guest(elf: &[u8], traps: &Path) -> NodeResult<Guest> {
    let mut guest = Guest::load(elf, &fs::read_to_string(traps)?)?;
    if guest.layout.max_untrusted_advice_size == 0 {
        return Err("node ELF has no untrusted advice region".into());
    }
    let bytecode = &guest.preprocessed.bytecode;
    let words = admit_advice_elf(elf, &guest.layout, bytecode.pc_base(), bytecode.extent())?;
    guest.backend = guest.backend.with_protected_words(words);
    Ok(guest)
}

struct NodeImage {
    program: JoltProgram,
    elf_digest: String,
    metadata: ProgramMetadata,
    layout: MemoryLayout,
    memory: MemoryConfig,
    backend: SourceTracerBackend,
    input_binding: InputBinding,
    row: RegistrationDescriptor,
    kind: NodeKind,
}

impl NodeImage {
    fn from_guest(elf: Vec<u8>, guest: Guest, kind: NodeKind) -> NodeResult<(Self, Program)> {
        let program = &guest.preprocessed;
        let metadata = describe(&program.bytecode, &program.image, program.entry_pc)?.metadata;
        let memory = program.memory_config;
        Self::from_loaded(elf, guest, kind, memory, metadata)
    }

    fn from_loaded<P>(
        elf: Vec<u8>,
        guest: Guest<P>,
        kind: NodeKind,
        memory: MemoryConfig,
        metadata: ProgramMetadata,
    ) -> NodeResult<(Self, P)> {
        let release = guest
            .node_release
            .ok_or("ELF is missing its node release marker")?;
        let image = Self {
            elf_digest: sha256(&elf),
            program: JoltProgram::from_elf_bytes_with_profile(
                elf,
                metadata.profile.configuration().source_profile().base_isa(),
            ),
            metadata,
            layout: guest.layout,
            memory,
            backend: guest.backend,
            input_binding: guest.input_binding,
            row: release.row(kind)?,
            kind,
        };
        Ok((image, guest.preprocessed))
    }

    fn execution<'a>(
        &'a self,
        bytecode: &'a Bytecode,
        public: &[u8],
        advice: Vec<u8>,
    ) -> NodeResult<NodeExecution<'a>> {
        let public = self
            .input_binding
            .encode_checked(public, self.memory.max_input_size)?;
        Ok(NodeExecution {
            image: self,
            bytecode,
            public,
            advice,
        })
    }
}

pub(super) struct ProvingImage {
    image: NodeImage,
    preprocessing: ProverPreprocessing<WhirBits>,
    key: Vec<u8>,
    key_digest: [u8; 32],
}

impl ProvingImage {
    fn new(image: NodeImage, preprocessing: ProverPreprocessing<WhirBits>) -> NodeResult<Self> {
        let key = preprocessing.key().ok_or("committed node has no key")?;
        let key_digest = *key.digest();
        let key = key.to_bytes();
        Ok(Self {
            image,
            preprocessing,
            key,
            key_digest,
        })
    }

    pub(super) fn prepare(&self, public: &[u8], advice: Vec<u8>) -> NodeResult<PreparedNode<'_>> {
        let execution = self
            .image
            .execution(self.preprocessing.bytecode(), public, advice)?;
        execution.prepare(self)
    }
}

struct NodeExecution<'a> {
    image: &'a NodeImage,
    bytecode: &'a Bytecode,
    public: Vec<u8>,
    advice: Vec<u8>,
}

struct Preflight {
    statement: Statement,
    log_T: TraceExponent,
    receipt: IntervalReceipt,
    advice_region: AdviceRegion,
    expanded_rows: usize,
    log_K_ram: u8,
    final_pc: u64,
}

impl NodeExecution<'_> {
    fn check(
        &self,
        trace: Option<&mut KeccakTrace>,
        mut observe: impl FnMut(SourceTraceRow),
    ) -> NodeResult<Preflight> {
        let started = Instant::now();
        let image = self.image;
        let kind = image.kind;
        let row = &image.row;
        let advice_region = AdviceRegion::new(&image.layout, self.advice.len() as u64)?;
        let mut final_pc = 0;
        let mut counts = [0; MOpcode::ALL.len()];
        let mut diagnostics = GuestDiagnostics::new(image.program.elf_bytes())?;
        let max_rows = node_rows::host_row_cap();
        let (mut trace_rows, mut trace_ports, trace_records) =
            trace.map_or((None, None, None), |trace| {
                (
                    Some((
                        &mut trace.rows,
                        &mut trace.second_words,
                        &mut trace.gf_pairs,
                    )),
                    Some(&mut trace.ports),
                    Some(&mut trace.records),
                )
            });
        let mut observed = image.backend.try_execute_precompiles_observed_with_pairs(
            &image.program,
            TraceInputs::new(
                self.public.clone(),
                self.advice.clone(),
                Vec::new(),
                image.memory,
            ),
            |index, cycle, second, pair| {
                if index >= max_rows {
                    return Err(TraceError::Backend("node exceeds the CPU node row cap").into());
                }
                let opcode = self
                    .bytecode
                    .index_of_pc(cycle.pc())
                    .and_then(|index| self.bytecode.rows().get(index))
                    .and_then(|instruction| instruction.mode)
                    .and_then(MOpcode::from_mode);
                if let Some(opcode) = opcode {
                    counts[opcode as usize] += 1;
                }
                observe(cycle);
                if let Some(diagnostics) = &mut diagnostics {
                    diagnostics.observe(cycle);
                }
                final_pc = cycle.next_pc();
                if let Some((rows, second_words, gf_pairs)) = trace_rows.as_mut() {
                    rows.push(cycle);
                    second_words.extend(second);
                    gf_pairs.extend(pair);
                }
                Ok(())
            },
            |port| {
                if let Some(ports) = trace_ports.as_mut() {
                    ports.push(port);
                }
            },
            trace_records.is_some(),
        )?;
        let status = observed
            .device
            .outputs
            .first_chunk::<8>()
            .map(|word| u64::from_le_bytes(*word));
        if observed.device.panic || observed.device.inputs != self.public {
            return Err(format!("node preflight failed panic or public input checks: panic={}, public_matches={}, status={status:?}, final_pc={final_pc:#x}", observed.device.panic, observed.device.inputs == self.public).into());
        }
        if observed.device.untrusted_advice != self.advice {
            return Err("traced private advice disagrees with the supplied advice".into());
        }
        let expanded_rows = observed.dimensions.trace_length;
        let receipt = decode_output(&observed.device.outputs).map_err(|error| {
            format!("node receipt does not decode: {error:?}, status={status:?}, expanded_rows={expanded_rows}, m_records={counts:?}")
        })?;
        if receipt.kind != kind {
            return Err("node receipt kind disagrees with the proof mode".into());
        }
        let log_T = node_rows::node_exponent(expanded_rows, max_rows)?;
        let padded = 1_usize << log_T;
        let metadata = &image.metadata;
        let log_K_ram = node_rows::ram_exponent(
            &image.layout,
            metadata,
            advice_region,
            observed
                .dimensions
                .ram_bounds
                .max()
                .map(|address| address.get()),
        )?;
        let collection_witness_bytes = padded as u64 * node_rows::bytes_per_row();
        println!(
            "{}",
            json!({
                "kind": "recursion_node_preflight",
                "node_kind": format!("{:?}", receipt.kind),
                "interval": [receipt.start, receipt.end],
                "expanded_rows": expanded_rows, "padded_rows": padded,
                "log_T": log_T, "log_K_ram": log_K_ram,
                "elf_sha256": image.elf_digest,
                "descriptor": format!("{:?}", row.digest()),
                "public_bytes": self.public.len(),
                "advice_bytes": self.advice.len(),
                "m_records": counts,
                "collection_witness_model_bytes": collection_witness_bytes,
                "seconds": started.elapsed().as_secs_f64(),
            })
        );
        row.validate_context::<WhirBits>(&DomainContext {
            dimensions: Dimensions {
                trace_bits: log_T,
                ram_bits: log_K_ram,
                bytecode_bits: u8::try_from(metadata.geometry.log_K_bytecode())?,
            },
            mode: ProgramMode::Committed,
            role: Role::Single,
            parameter_set: row.fields().parameter_set,
            metadata,
        })
        .map_err(|error| {
            format!(
                "existing node descriptor refuses T{log_T} and RAM exponent {log_K_ram}: {error}"
            )
        })?;
        if let Some(records) = trace_records {
            *records = Some(observed.trace);
        }
        observed.device.untrusted_advice = Vec::new();
        Ok(Preflight {
            statement: Statement {
                continuation: None,
                device: observed.device,
            },
            receipt,
            advice_region,
            log_T: TraceExponent::try_from(u64::from(log_T))?,
            expanded_rows,
            log_K_ram,
            final_pc,
        })
    }

    fn prepare(self, node: &ProvingImage) -> NodeResult<PreparedNode<'_>> {
        let mut trace = KeccakTrace::default();
        let preflight = self.check(Some(&mut trace), |_| {})?;
        if trace.rows.len() != preflight.expanded_rows {
            return Err("collected node trace length disagrees with the execution".into());
        }
        let started = Instant::now();
        let Self { image, advice, .. } = self;
        let preprocessing = &node.preprocessing;
        let verifier = preprocessing.verifier();
        let statement = &preflight.statement;
        verifier.admit_default_integer_route(statement, preflight.log_T)?;
        check_context(verifier, statement, preflight.log_T)?;
        let checked = CheckedInputs::of_statement(
            verifier,
            statement,
            preflight.log_T,
            preflight.log_K_ram,
            preflight.final_pc,
        )?;
        if TraceLayout::new(checked.layout())
            .fields()
            .packed::<u64>()
            .is_err()
        {
            return Err("the advised node prover requires a narrow trace witness".into());
        }
        let key_seconds = started.elapsed().as_secs_f64();
        let image_words = preprocessing.image();
        let mut execution = adapt_with_keccak_records(
            preprocessing.bytecode(),
            &image_words,
            &image.layout,
            checked.entry_pc(),
            trace,
        )?;
        node_rows::pad_execution(
            &mut execution,
            preprocessing.bytecode(),
            preflight.log_T.get(),
        )?;
        if execution.log_T() != preflight.log_T.get()
            || execution.log_K_ram > preflight.log_K_ram
            || execution.final_pc() != preflight.final_pc
        {
            return Err("collected node execution disagrees with bounded preflight".into());
        }
        let trace_seconds = started.elapsed().as_secs_f64() - key_seconds;
        let mut initial_ram = preprocessing.initial_ram(&checked);
        for (offset, bytes) in advice.chunks(8).enumerate() {
            let mut word = [0; 8];
            word[..bytes.len()].copy_from_slice(bytes);
            let word = u64::from_le_bytes(word);
            if word != 0 {
                initial_ram.push((preflight.advice_region.start_word() + offset as u64, word));
            }
        }
        initial_ram.sort_unstable_by_key(|&(index, _)| index);
        let witness = BinaryJoltWitness::from_captured_facts(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &execution.facts,
            initial_ram,
            &image.layout,
            &execution.ports,
            &execution.straddles,
            execution.precompile_records.take(),
            Some(&execution.gf_pairs),
        )?;
        drop(execution);
        let witness_seconds = started.elapsed().as_secs_f64() - key_seconds - trace_seconds;
        Ok(PreparedNode {
            node,
            preflight,
            advice,
            witness,
            trace_seconds,
            witness_seconds,
            admission_seconds: key_seconds,
        })
    }
}

pub(super) struct PreparedNode<'a> {
    node: &'a ProvingImage,
    preflight: Preflight,
    advice: Vec<u8>,
    witness: BinaryJoltWitness,
    trace_seconds: f64,
    witness_seconds: f64,
    admission_seconds: f64,
}

impl<'a> PreparedNode<'a> {
    fn prove_cpu(&self) -> NodeResult<(Vec<u8>, u8)> {
        let preprocessing = &self.node.preprocessing;
        let statement = &self.preflight.statement;
        let proof = prove_with_untrusted_advice(
            preprocessing,
            statement,
            &self.witness,
            &BinaryJoltBackend::optimized(),
            &self.advice,
        )?;
        let log_K_ram = inspect(&proof, preprocessing.verifier(), statement)?.log_K_ram();
        Ok((proof, log_K_ram))
    }

    pub(super) fn complete(
        self,
        wire: Vec<u8>,
        log_K_ram: u8,
        prove_seconds: f64,
    ) -> ProvedNode<'a> {
        ProvedNode {
            node: self.node,
            preflight: self.preflight,
            wire,
            log_K_ram,
            prove_seconds,
            trace_seconds: self.trace_seconds,
            witness_seconds: self.witness_seconds,
            admission_seconds: self.admission_seconds,
        }
    }
}

pub(super) struct ProvedNode<'a> {
    node: &'a ProvingImage,
    preflight: Preflight,
    wire: Vec<u8>,
    log_K_ram: u8,
    prove_seconds: f64,
    trace_seconds: f64,
    witness_seconds: f64,
    admission_seconds: f64,
}

impl ProvedNode<'_> {
    pub(super) fn verify(self, output: &Path, load_seconds: f64) -> NodeResult<()> {
        let verifying = Instant::now();
        let frame = self
            .preflight
            .export(output, &self.node.key, &self.wire, &self.node.image)?;
        let receipt = &self.preflight.receipt;
        println!(
            "{}",
            json!({
                "kind": "recursion_node_proof", "node_kind": format!("{:?}", receipt.kind),
                "interval": [receipt.start, receipt.end], "verified": true,
                "log_T": self.preflight.log_T.get(), "log_K_ram": self.log_K_ram,
                "key_digest": self.node.key_digest, "key_bytes": self.node.key.len(),
                "proof_bytes": self.wire.len(), "proof_sha256": sha256(&self.wire), "frame_bytes": frame,
                "preprocessing_seconds": load_seconds + self.admission_seconds,
                "trace_seconds": self.trace_seconds, "witness_seconds": self.witness_seconds,
                "prove_seconds": self.prove_seconds,
                "verify_export_seconds": verifying.elapsed().as_secs_f64(),
            })
        );
        Ok(())
    }
}

impl Preflight {
    fn export(
        &self,
        output: &Path,
        key: &[u8],
        proof: &[u8],
        image: &NodeImage,
    ) -> NodeResult<usize> {
        let frame = encode_child(key, &self.statement, proof)
            .map_err(|code| format!("could not frame proved node: {code}"))?;
        let child = Child::parse(&frame)
            .map_err(|code| format!("could not parse the exported child frame: {code}"))?;
        let admission = Admission::admit(DescriptorPolicy::release(), &image.row.encode())?;
        let context = NodeContext::from_bytes(&self.receipt.context)?;
        let _ = child
            .with_node_using(
                &admission,
                |pp| pp,
                |node: NodeProof<'_, WhirBits>| Ok(context.verify_child(node, || {})),
            )
            .map_err(|code| format!("could not admit the exported child frame: {code}"))?
            .map_err(|error| format!("exported child proof did not verify: {error}"))?;
        fs::write(sidecar(output, ".key"), key)?;
        if self.statement.device.inputs.len() <= 1 << 20 {
            fs::write(sidecar(output, ".inputs"), &self.statement.device.inputs)?;
        }
        fs::write(sidecar(output, ".outputs"), &self.statement.device.outputs)?;
        fs::write(sidecar(output, ".receipt"), self.receipt.to_bytes()?)?;
        fs::write(output, &frame)?;
        Ok(frame.len())
    }
}

fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut file = path.as_os_str().to_owned();
    file.push(suffix);
    file.into()
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "literal group export fixture")]
mod tests {
    use super::*;
    use crate::{asm, continuation_fixture::address};
    use binary_jolt_arith::KeccakCall;
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_prover::plane::WitnessTraceRef;
    use binary_jolt_verifier::{
        advice::AdvicePolicy,
        join::{
            group::{ContextKeys, GroupContext, Port},
            union::{encode_output, NodePublicInput, MAX_NODE_PUBLIC_INPUT_BYTES},
            ExecutionStatement,
        },
    };
    use common::constants::RAM_START_ADDRESS;
    use common::jolt_device::JoltDevice;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    // keep: (b) CPU node export retains a traced Keccak port and verifies its advised proof
    #[test]
    fn cpu_node_export_verifies_a_guest_with_keccak() {
        let memory = MemoryConfig {
            max_input_size: MAX_NODE_PUBLIC_INPUT_BYTES as u64,
            max_output_size: 1024,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 1024,
            heap_size: 4096,
            stack_size: 0,
            program_size: Some(4096),
        };
        let layout = MemoryLayout::try_new(&memory).unwrap();
        let mut words = Vec::new();
        address(&mut words, 10, RAM_START_ADDRESS + 2048);
        words.push(KeccakCall::KeccakF.word());
        address(&mut words, 5, layout.untrusted_advice_start);
        address(&mut words, 6, layout.output_start);
        address(&mut words, 7, layout.input_start);
        words.extend([
            asm::ld(7, 7, 8),
            asm::ld(8, 5, 0),
            asm::sd(6, 8, 0),
            asm::addi(5, 5, 8),
            asm::addi(6, 6, 8),
            asm::addi(7, 7, -8),
            asm::bne(7, 0, -20),
            asm::jolt_success(),
        ]);
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let row = node_descriptor().unwrap();
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            memory,
            DecodeMode::Strict,
            (),
            false,
            row.fields().configuration,
            &admission,
        )
        .unwrap();
        let memory = admitted.memory_config();
        let metadata = preprocessing.verifier().program().metadata().clone();
        let layout = MemoryLayout::try_new(&memory).unwrap();
        let backend =
            SourceTracerBackend::for_bytecode(preprocessing.bytecode(), DecodeMode::Strict)
                .with_protected_words(admitted.protected_words().clone());
        let image = NodeImage {
            program: JoltProgram::from_elf_bytes_with_profile(
                elf.clone(),
                row.fields().configuration.source_profile().base_isa(),
            ),
            elf_digest: sha256(&elf),
            metadata,
            layout,
            memory,
            backend,
            input_binding: InputBinding::Legacy,
            row,
            kind: NodeKind::Upper,
        };
        let node = ProvingImage::new(image, preprocessing).unwrap();
        let execution = ExecutionStatement {
            statement: Statement {
                continuation: None,
                device: JoltDevice::new(&memory),
            },
            n_max: 1,
        };
        let context = GroupContext {
            preprocessing: node.preprocessing.verifier(),
            execution: &execution,
            chunk_count: 1,
            genesis_log_T: TraceExponent::literal::<6>(),
            genesis_log_ram: 10,
            keys: ContextKeys::Node(&node.key_digest),
            policy: AdvicePolicy::Forbid,
            expected_halt_pc: None,
        }
        .canonical_context(
            u8::try_from(node.image.row.fields().parameter_set).unwrap(),
            None,
        )
        .unwrap();
        let receipt = IntervalReceipt {
            context,
            start: 0,
            end: 1,
            kind: NodeKind::Upper,
            left: Port::Genesis {
                entry_pc: node.image.metadata.entry_pc,
            },
            right: Port::Completion {
                final_pc: node.image.metadata.entry_pc,
            },
        };
        let advice = encode_output(&receipt).unwrap();
        let public = NodePublicInput {
            context: &receipt.context,
            advice_bytes: advice.len() as u64,
        }
        .to_bytes()
        .unwrap();
        let prepared = node.prepare(&public, advice).unwrap();
        let WitnessTraceRef::Narrow(trace) = prepared.witness.trace() else {
            panic!("the CPU group fixture should use a narrow witness");
        };
        assert_eq!(trace.plane_view().ram_port_events().records().count(), 1);
        let (wire, log_ram) = prepared.prove_cpu().unwrap();
        let output =
            std::env::temp_dir().join(format!("keccak-group-{}.frame", std::process::id()));
        let mut corrupted = wire.clone();
        *corrupted.last_mut().unwrap() ^= 1;
        let failure = prepared
            .preflight
            .export(&output, &node.key, &corrupted, &node.image)
            .unwrap_err();
        assert!(
            failure
                .to_string()
                .starts_with("exported child proof did not verify"),
            "group export accepted a corrupted proof or failed before verification: {failure}"
        );
        prepared
            .complete(wire, log_ram, 0.0)
            .verify(&output, 0.0)
            .unwrap();
        let frame = fs::read(&output).unwrap();
        assert_eq!(Child::public_receipt(&frame).unwrap(), receipt);
        fs::remove_file(&output).unwrap();
        for suffix in [".key", ".inputs", ".outputs", ".receipt"] {
            fs::remove_file(sidecar(&output, suffix)).unwrap();
        }
    }
}
