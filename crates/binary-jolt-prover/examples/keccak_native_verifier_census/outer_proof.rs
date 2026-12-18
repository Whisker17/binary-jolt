//! Bounded CPU outer proofs of an explicitly pinned verifier request.
#![expect(non_snake_case, reason = "dimension names follow the cycle layout")]
use crate::{
    continuation::{KeyRoute, Receipt as ContinuationReceipt, Request, PORT_DIGEST_WORD},
    corpus::{Guest, InputBinding, CONFIGURATION, PROFILE},
    node_rows::HOST_BYTES,
    outer::{verify_pinned, Input, OUTER_SUCCESS, RV64IM_CONFIGURATION},
    provenance::sha256,
};
use binary_jolt_arith::{Addon, BitsRow, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::{DecodeMode, SourceTraceRow};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    plane::{BinaryJoltWitness, WitnessTraceRef},
    prover::{prove_owned, prove_wide, CpuBackend, ProverPreprocessing},
};
use binary_jolt_trace::{trace_adapt, Program};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission,
    },
    program::{describe, MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::JoltDevice};
use jolt_program::execution::{JoltProgram, TraceInputs};
use serde_json::json;
use std::{error::Error, fs, fs::File, mem::size_of, path::Path, time::Instant};
use tracing_chrome::ChromeLayerBuilder;
use tracing_subscriber::{layer::SubscriberExt, Registry};

type ProofRun<T> = Result<T, Box<dyn Error>>;

pub(super) fn run(
    elf: &Path,
    trap_manifest: &Path,
    context: &Path,
    request: &Path,
    options: &[String],
) -> ProofRun<()> {
    let (proof_output, chrome_trace) = match options {
        [] => (None, None),
        [proof] if !proof.starts_with("--") => (Some(Path::new(proof)), None),
        [proof, flag, trace]
            if flag == "--chrome-trace"
                && proof != trace
                && !proof.starts_with("--")
                && !trace.starts_with("--") =>
        {
            (Some(Path::new(proof)), Some(Path::new(trace)))
        }
        _ => return Err("expected [PROOF [--chrome-trace TRACE]] with distinct paths".into()),
    };
    let elf = fs::read(elf)?;
    let context = fs::read(context)?;
    let request = fs::read(request)?;
    if context.is_empty() || !elf.windows(context.len()).any(|bytes| bytes == context) {
        return Err("expected an embedded pinned context for a supported recursion fixture".into());
    }
    let inner = InnerRequest::parse(&request, &context)?;
    let preflight = OuterPreflight::measure(&elf, trap_manifest, &context, &inner)?;
    let Some(proof_output) = proof_output else {
        println!(
            "{}",
            json!({"kind":"outer_admission","descriptor":format!("{:?}", preflight.registration.digest()),"log_K_ram":preflight.log_K_ram,"proof_attempted":false})
        );
        return Ok(());
    };
    preflight.prove(&elf, &inner, proof_output, chrome_trace)
}

struct InnerRequest<'a> {
    bytes: &'a [u8],
    configuration: Configuration,
    log_T: u8,
    proof_offset: usize,
    success_word: u64,
    continuation_receipt: Option<ContinuationReceipt>,
}

impl<'a> InnerRequest<'a> {
    fn parse(bytes: &'a [u8], context: &[u8]) -> ProofRun<Self> {
        if Request::is_request(bytes) {
            let parsed = Request::parse(bytes, context)
                .map_err(|code| format!("continuation framing or pinned context failed: {code}"))?;
            let receipt = parsed
                .verify_native(KeyRoute::Benchmark(DescriptorPolicy::experimental()))
                .map_err(|code| format!("native continuation verification failed: {code}"))?;
            return Ok(Self {
                bytes,
                configuration: parsed.configuration(),
                log_T: parsed.log_T.get(),
                proof_offset: parsed.proof_offset(),
                success_word: OUTER_SUCCESS,
                continuation_receipt: Some(receipt),
            });
        }

        let parsed = Input::parse(bytes, Some(context))
            .map_err(|code| format!("request framing or pinned context failed: {code}"))?;
        let log_T = parsed
            .trace_exponent()
            .map_err(|code| format!("invalid inner trace exponent ({code})"))?
            .get();
        let frozen =
            parsed.configuration == Configuration::RV64I.with(Addon::Xkeccak) && log_T == 6;
        let rv64im = parsed.configuration == RV64IM_CONFIGURATION && matches!(log_T, 20 | 24 | 26);
        if !(frozen || rv64im) {
            return Err("expected a supported recursion fixture".into());
        }
        if parsed.proof.is_empty() {
            return Err("outer proof mutation check requires nonempty inner proof bytes".into());
        }
        Ok(Self {
            bytes,
            configuration: parsed.configuration,
            log_T,
            proof_offset: bytes.len() - parsed.proof.len() - 1,
            success_word: verify_pinned(bytes, context).unwrap_or(0),
            continuation_receipt: None,
        })
    }

    fn matches_output(&self, output: &[u8]) -> bool {
        output.starts_with(&self.success_word.to_le_bytes())
            && self
                .continuation_receipt
                .as_ref()
                .is_none_or(|receipt| matches_receipt(output, receipt))
    }
}

fn matches_receipt(output: &[u8], receipt: &ContinuationReceipt) -> bool {
    let start = PORT_DIGEST_WORD * size_of::<u64>();
    let port_digest = receipt.encoded_port_digest();
    output.starts_with(&OUTER_SUCCESS.to_le_bytes())
        && output.get(start..start + port_digest.len()) == Some(port_digest.as_slice())
}

struct OuterPreflight {
    program: Program,
    observed_device: JoltDevice,
    public_input: Vec<u8>,
    input_binding: InputBinding,
    registration: RegistrationDescriptor,
    log_T: u8,
    log_K_ram: u8,
}

impl OuterPreflight {
    fn measure(
        elf: &[u8],
        trap_manifest: &Path,
        context: &[u8],
        inner: &InnerRequest<'_>,
    ) -> ProofRun<Self> {
        let Guest {
            image,
            preprocessed: program,
            layout: memory_layout,
            backend,
            input_binding,
            ..
        } = Guest::load(elf, &fs::read_to_string(trap_manifest)?)?;
        let input_limit = program.memory_config.max_input_size;
        let public_input = input_binding.encode_checked(inner.bytes, input_limit)?;
        let mut physical = 0_u64;
        let preflight_started = Instant::now();
        let observed = backend.execute_keccak_observed(
            &JoltProgram::from_elf_bytes_with_profile(elf.to_vec(), PROFILE.base_isa()),
            TraceInputs::new(
                public_input.clone(),
                Vec::new(),
                Vec::new(),
                program.memory_config,
            ),
            |_, row, _| {
                physical += u64::from(
                    image
                        .instructions
                        .get(row.instruction_index() as usize)
                        .is_some_and(|instruction| instruction.row().address as u64 == row.pc()),
                );
            },
        )?;
        if observed.device.panic || !inner.matches_output(&observed.device.outputs) {
            return Err(
                "preflight guest panic flag or receipt disagrees with native verification".into(),
            );
        }
        let expanded = observed.dimensions.trace_length;
        let padded = expanded
            .checked_next_power_of_two()
            .ok_or("trace padding overflow")?;
        let log_T = u8::try_from(padded.ilog2())?;
        let highest_address = observed
            .dimensions
            .ram_bounds
            .max()
            .map_or(RAM_START_ADDRESS, |address| {
                RAM_START_ADDRESS.max(address.into())
            });
        let high_word = memory_layout.remapped_word_address(highest_address)?;
        let image_words = program.image.last().map_or(0, |&(word, _)| word + 1);
        let ram_words = (high_word + 1)
            .max(image_words)
            .max(1 << CONFIGURATION.min_log_ram());
        let log_K_ram = u8::try_from(
            ram_words
                .checked_next_power_of_two()
                .ok_or("RAM padding overflow")?
                .ilog2(),
        )?;
        let collection_witness_model = padded as u64
            * (size_of::<SourceTraceRow>()
                + size_of::<CycleFacts>()
                + size_of::<BitsRow>()
                + TraceLayout::TRACE_WORDS * size_of::<u64>()
                + size_of::<u128>()) as u64;
        let scope = if inner.continuation_receipt.is_some() {
            "pinned advised continuation; outer experimental benchmark descriptor"
        } else {
            "pinned SHA3 recursion fixture; outer experimental benchmark descriptor"
        };
        println!(
            "{}",
            json!({
                "kind":"outer_preflight", "scope":scope,
                "inner_configuration":inner.configuration.to_string(), "inner_log_T":inner.log_T,
                "elf_sha256":sha256(elf), "context_sha256":sha256(context),
                "request_sha256":sha256(inner.bytes), "input_region_bytes":input_limit,
                "request_bytes":inner.bytes.len(), "receipt":inner.success_word, "accepts_inner":inner.success_word==OUTER_SUCCESS,
                "physical_instructions":physical, "expanded_rows":expanded, "padded_rows":padded,
                "log_T":log_T, "log_K_ram":log_K_ram, "collection_witness_model_bytes":collection_witness_model,
                "model_excludes":"prover working tables, allocator retention and static preprocessing",
                "seconds":preflight_started.elapsed().as_secs_f64(),
            })
        );
        if log_T > 26 {
            return Err("outer proof exceeds the hard 2^26 padded-row limit; accepting execution awaits M2 or row reductions".into());
        }
        if collection_witness_model > HOST_BYTES {
            return Err(
                "source collection and witness model exceeds the hard 48 GiB RSS limit".into(),
            );
        }
        let row = rows::benchmark(CONFIGURATION, 2)?;
        if row.fields().sizes.ram_bits & (1_u64 << log_K_ram) == 0 {
            return Err(format!("existing benchmark descriptor refuses RAM exponent {log_K_ram}; no admission was extended").into());
        }
        let metadata = describe(&program.bytecode, &program.image, program.entry_pc)?.metadata;
        let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let log_K_ram = log_K_ram.max(u8::try_from((image_end - 1).bit_width())?);
        if row.fields().sizes.ram_bits & (1_u64 << log_K_ram) == 0 {
            return Err(
                format!("static image region needs unadmitted RAM exponent {log_K_ram}").into(),
            );
        }
        Ok(Self {
            program,
            observed_device: observed.device,
            public_input,
            input_binding,
            registration: row,
            log_T,
            log_K_ram,
        })
    }

    fn prove(
        self,
        elf: &[u8],
        inner: &InnerRequest<'_>,
        proof_output: &Path,
        chrome_trace: Option<&Path>,
    ) -> ProofRun<()> {
        let Self {
            program,
            observed_device,
            public_input,
            input_binding,
            registration: row,
            log_T,
            log_K_ram,
        } = self;
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
        let started = Instant::now();
        let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
            program.bytecode,
            program.image,
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            (),
            row.digest(),
            &admission,
            program.entry_pc,
        )?;
        // The ELF sizes the emulator program region. The committed image region sizes the RAM domain.
        let output = trace_adapt(
            elf,
            &public_input,
            &program.memory_config,
            DecodeMode::DataHoles,
            preprocessing.bytecode(),
            &preprocessing.image(),
            program.entry_pc,
        )?;
        if output.trace.log_T() != log_T
            || output.trace.log_K_ram > log_K_ram
            || output.device.memory_layout != observed_device.memory_layout
            || output.device.inputs != public_input
            || output.device.outputs != observed_device.outputs
            || output.device.panic
        {
            return Err("collected execution disagrees with bounded preflight".into());
        }
        let final_pc = output.trace.final_pc();
        let statement = Statement {
            continuation: None,
            device: output.device,
        };
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            TraceExponent::try_from(u64::from(log_T))?,
            log_K_ram,
            final_pc,
        )?;
        let witness = BinaryJoltWitness::from_captured_facts(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &output.trace.facts,
            preprocessing.initial_ram(&checked),
            &statement.device.memory_layout,
            &output.trace.ports,
            &output.trace.straddles,
            output.trace.precompile_records,
            Some(&output.trace.gf_pairs),
        )?;
        drop(output.trace.facts);
        let witness_seconds = started.elapsed().as_secs_f64();
        let chrome_guard = chrome_trace
            .map(|path| {
                let (layer, guard) = ChromeLayerBuilder::new()
                    .writer(File::create(path)?)
                    .include_args(true)
                    .include_locations(false)
                    .build();
                tracing::subscriber::set_global_default(Registry::default().with(layer))?;
                Ok::<_, Box<dyn Error>>(guard)
            })
            .transpose()?;
        let prove_span = tracing::info_span!("recursion.prove").entered();
        let proving = Instant::now();
        let proof = match witness.trace() {
            WitnessTraceRef::Narrow(_) => prove_owned(
                &preprocessing,
                &statement,
                witness,
                &BinaryJoltBackend::optimized(),
                &CpuBackend,
                |phase| {
                    println!(
                        "{}",
                        json!({"kind":"outer_phase","phase":phase,"seconds":proving.elapsed().as_secs_f64()})
                    );
                },
            )?,
            WitnessTraceRef::Wide(_) => {
                println!(
                    "{}",
                    json!({"kind":"outer_phase","phase":"prove_wide","seconds":0})
                );
                let result = prove_wide(
                    &preprocessing,
                    &statement,
                    &witness,
                    &BinaryJoltBackend::<_, u128>::optimized(),
                    &CpuBackend,
                );
                drop(witness);
                result?
            }
        };
        let prove_seconds = proving.elapsed().as_secs_f64();
        drop(prove_span);
        let bytes = proof;
        let verify_span = tracing::info_span!("recursion.verify").entered();
        let verify_started = Instant::now();
        verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            &statement,
            &bytes,
            ByteAdmission::Execution,
            Single::default(),
        ))?;
        let verify_seconds = verify_started.elapsed().as_secs_f64();
        drop(verify_span);
        drop(chrome_guard);
        let mutations = Mutations {
            preprocessing: &preprocessing,
            statement: &statement,
            proof: &bytes,
        };
        mutations.check(inner, input_binding)?;
        fs::write(proof_output, &bytes)?;
        let key = preprocessing
            .verifier()
            .key()
            .ok_or("outer committed program has no key")?;
        println!(
            "{}",
            json!({
                "kind":"outer_proof", "scope":"provisional descriptor with open end-to-end security proof obligations",
                "program_mode":"committed", "digest":"SHA3-256", "descriptor":format!("{:?}",row.digest()),
                "proof_bytes":bytes.len(),"proof_sha256":sha256(&bytes), "key_bytes":key.to_bytes().len(),
                "key_digest":format!("{:02x?}",key.digest()), "public_input_bytes":statement.device.inputs.len(),
                "receipt_bytes":statement.device.outputs.len(), "accepts_inner":inner.success_word==OUTER_SUCCESS,
                "witness_seconds":witness_seconds, "prove_seconds":prove_seconds, "verify_seconds":verify_seconds,
                "verified":true, "mutations_rejected":["outer_public_input","receipt","outer_program_key","inner_proof_bytes"],
            })
        );
        Ok(())
    }
}

struct Mutations<'a> {
    preprocessing: &'a ProverPreprocessing<WhirBits>,
    statement: &'a Statement,
    proof: &'a [u8],
}

impl Mutations<'_> {
    fn check(&self, inner: &InnerRequest<'_>, input_binding: InputBinding) -> ProofRun<()> {
        let mut changed = self.statement.clone();
        *changed
            .device
            .inputs
            .first_mut()
            .ok_or("missing outer public input")? ^= 1;
        if verify(VerifyRequest::bytes(
            self.preprocessing,
            &changed,
            self.proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .is_ok()
        {
            return Err("changed outer public input verified".into());
        }
        let mut changed = self.statement.clone();
        *changed
            .device
            .outputs
            .first_mut()
            .ok_or("missing receipt")? ^= 1;
        if verify(VerifyRequest::bytes(
            self.preprocessing,
            &changed,
            self.proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .is_ok()
        {
            return Err("changed receipt verified".into());
        }
        let mut changed = self.statement.clone();
        *changed
            .device
            .inputs
            .get_mut(input_binding.prefix_len() + inner.proof_offset)
            .ok_or("missing inner proof")? ^= 1;
        if verify(VerifyRequest::bytes(
            self.preprocessing,
            &changed,
            self.proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .is_ok()
        {
            return Err("changed inner proof bytes verified under the original outer proof".into());
        }
        let descriptor = self
            .preprocessing
            .descriptor_digest()
            .ok_or("missing outer descriptor")?;
        let mut image = self.preprocessing.image();
        let (_, word) = image.last_mut().ok_or("missing outer program image")?;
        *word = word.wrapping_add(1).max(1);
        let foreign = ProverPreprocessing::<WhirBits>::new_descriptor(
            self.preprocessing.bytecode().clone(),
            image,
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            (),
            descriptor,
            self.preprocessing.verifier().admission(),
            self.preprocessing.program().metadata().entry_pc,
        )?;
        if foreign.key().map(|key| key.digest()) == self.preprocessing.key().map(|key| key.digest())
        {
            return Err("outer program mutation produced the original key".into());
        }
        if verify(VerifyRequest::bytes(
            foreign.verifier(),
            self.statement,
            self.proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .is_ok()
        {
            return Err("changed valid outer program key verified".into());
        }
        Ok(())
    }
}
