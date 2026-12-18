//! Actual RV execution of the native Keccak and complete WhirBits verifiers.
//!
//! Build with `--release --features test-utils,trace-timing --example
//! keccak_native_verifier_census`. `generate <input.bin> <9|14|18> [seed]`
//! makes a full padded native proof. `generate-outer <input.bin>`
//! `<public|committed> <entropy.bin> [9|14|18]` makes a genuine complete proof.
//! The default n9 uses mixed K+M+GF; n14/n18 use the compiled K5 permutation guest.
//! `census <guest.elf> <input.bin>`
//! `[strict|data-holes [manifest.json]]` executes the reusable guest through the bounded observer.
//! Use the external benchmark lock and memory reservation for both commands.
//! Native openings remain obligations; complete inputs authenticate the entire proof.
#![expect(
    clippy::print_stdout,
    clippy::indexing_slicing,
    reason = "manual census validates all dimensions before accessing fixed input/output fields"
)]

use keccak_rv_verifier_guest::aggregator;
#[expect(
    dead_code,
    reason = "the shared integration encoder supports other instruction families"
)]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
use keccak_rv_verifier_guest::continuation;
use keccak_rv_verifier_guest::continuation::export as continuation_export;
#[path = "keccak_native_verifier_census/continuation/fixture.rs"]
mod continuation_fixture;
use keccak_rv_verifier_guest::continuation::group as continuation_group;
#[path = "keccak_native_verifier_census/corpus.rs"]
mod corpus;
use keccak_rv_verifier_guest::envelope;
#[expect(
    dead_code,
    reason = "the integration fixtures also cover mixed and software guests"
)]
#[expect(
    clippy::unwrap_used,
    reason = "shared test fixture aborts if preparation of its fixed literal guest violates its contract"
)]
#[path = "../tests/support/keccak.rs"]
mod fixture;
#[path = "keccak_native_verifier_census/ledger.rs"]
mod ledger;
#[expect(
    non_snake_case,
    reason = "manifest fields retain their protocol dimension names in JSON"
)]
#[path = "keccak_native_verifier_census/manifest.rs"]
mod manifest;
use binary_jolt_recursion::node_guest;
use binary_jolt_recursion::node_rows;
use keccak_rv_verifier_guest::memory;
#[path = "../../binary-jolt-keccak/rv-census/opening_inventory.rs"]
mod opening_inventory;
use keccak_rv_verifier_guest::outer;
#[path = "keccak_native_verifier_census/outer_proof.rs"]
mod outer_proof;
use binary_jolt_recursion::provenance;
#[expect(dead_code, reason = "this driver only needs configured preparation")]
#[path = "../tests/support/real_programs.rs"]
mod real_programs;
#[path = "keccak_native_verifier_census/realistic.rs"]
mod realistic;
#[path = "keccak_native_verifier_census/recursion/node/diagnostics.rs"]
mod recursion_node_diagnostics;
#[path = "keccak_native_verifier_census/recursion/node/proof.rs"]
mod recursion_node_proof;
#[path = "keccak_native_verifier_census/recursion/nodes.rs"]
mod recursion_nodes;
#[cfg(test)]
#[path = "../tests/support/segment_replay.rs"]
mod segment_replay;
use binary_jolt_recursion::recursion_root;
use keccak_rv_verifier_guest::recursion_union;

mod tool {
    use crate::corpus::Guest;
    use crate::envelope::{
        byte_checksum, checksum, Input, INPUT_ADDRESS, INPUT_LIMIT, MAGIC, OUTPUT_ADDRESS,
        OUTPUT_BYTES, PHASE_WORD, SESSION, SUCCESS,
    };
    use crate::memory::HEAP_BYTES;
    use crate::outer::{Input as OuterInput, ENTROPY_LIMIT, OUTER_MAGIC, OUTER_SUCCESS};
    use crate::provenance::{guest_provenance, sha256};
    use crate::{
        fixture,
        opening_inventory::{self, Inventory},
    };
    use binary_jolt_arith::{
        keccak::KeccakNative, Addon, Configuration, KeccakCall, KeccakCallExt, KeccakDirection,
        KeccakPort,
    };
    use binary_jolt_isa::{decode_elf_with_mode, DecodeMode, PortCall};
    use binary_jolt_keccak::{
        census::Census, prove, verify, Opening, OutputClaim, PermutationStatement, Shape, Witness,
    };
    use binary_jolt_trace::preprocess_with_configuration;
    use binary_jolt_tracer::SourceTracerBackend;
    use binary_jolt_transcript::LaneKeccak;
    use binary_jolt_verifier::{
        admission::Admission,
        commitment::BitsGeometry,
        grinding::PhaseTable,
        key::FamilyEntry,
        program::ProgramMode,
        proof::{inspect, stream::ProofReads},
        statement::CheckedInputs,
        verifier::{verify as verify_complete, ByteAdmission, Single, VerifyRequest},
        whir::WhirBits,
    };
    use common::jolt_device::{MemoryConfig, MemoryLayout};
    use jolt_field::F128;
    use jolt_program::execution::{JoltProgram, TraceInputs};
    use jolt_riscv::RamAccess;
    use jolt_transcript::{prover_transcript, verifier_transcript, FieldTranscript, PROTOCOL_ID};
    use serde_json::{json, Value};
    use std::{cell::Cell, collections::BTreeMap, error::Error, fs, path::Path};

    type ToolResult<T> = Result<T, Box<dyn Error>>;

    fn field(bytes: &mut Vec<u8>, value: F128) {
        bytes.extend_from_slice(&value.to_raw().to_le_bytes());
    }

    fn opening(bytes: &mut Vec<u8>, claim: &Opening) {
        bytes.extend_from_slice(&(claim.point.len() as u64).to_le_bytes());
        for &coordinate in &claim.point {
            field(bytes, coordinate);
        }
        field(bytes, claim.value);
    }

    fn generate(path: &Path, k: usize, seed: u64) -> ToolResult<()> {
        if ![9, 14, 18].contains(&k) {
            return Err("expected k9, k14 or k18".into());
        }
        let shape = Shape::new(k, 12)?;
        let inputs = (0..shape.n())
            .map(|instance| {
                std::array::from_fn(|lane| {
                    (instance as u64 ^ seed)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .rotate_left(lane as u32)
                        ^ lane as u64
                })
            })
            .collect::<Vec<[u64; 25]>>();
        let witness = Witness::generate(shape, &inputs)?;
        let mut point_transcript = prover_transcript::<LaneKeccak>(&SESSION, &[k as u64, seed]);
        let instance = (0..k)
            .map(|_| point_transcript.challenge())
            .collect::<Result<Vec<F128>, _>>()
            .map_err(|_| "instance challenge")?;
        let output = OutputClaim::of_inputs(shape, &inputs, instance)?;
        let mut output_bytes = Vec::new();
        for &coordinate in &output.instance {
            field(&mut output_bytes, coordinate);
        }
        for &lane in &output.lanes {
            field(&mut output_bytes, lane);
        }
        let statement = PermutationStatement::new(shape, output)?;
        let mut transcript = prover_transcript::<LaneKeccak>(&SESSION, &[k as u64, seed]);
        let (proof, claims) = prove(&mut transcript, &statement, &witness)?;
        let mut transcript = verifier_transcript::<LaneKeccak>(&SESSION, &[k as u64, seed], &[]);
        if verify(&mut transcript, &statement, &proof)? != claims {
            return Err("generated obligations disagree".into());
        }
        transcript.check_eof()?;
        let census = Census::family(k)?;
        let nonces = census.verified_nonces(&proof)?;
        let mut bytes = vec![0; 8];
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&PROTOCOL_ID);
        for word in [
            k as u64,
            seed,
            proof.messages.len() as u64,
            proof.nonces.len() as u64,
        ] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(&output_bytes);
        for &message in &proof.messages {
            field(&mut bytes, message);
        }
        bytes.extend_from_slice(&proof.nonces);
        opening(
            &mut bytes,
            claims
                .middle
                .as_ref()
                .ok_or("missing depth12 middle claim")?,
        );
        opening(&mut bytes, &claims.inputs);
        opening(&mut bytes, &claims.output);
        let len = bytes.len();
        if len > INPUT_LIMIT {
            return Err("profiling envelope exceeds public input bound".into());
        }
        bytes[..8].copy_from_slice(&(len as u64).to_le_bytes());
        let parsed = Input::parse(&bytes).map_err(|code| format!("generated envelope: {code}"))?;
        if parsed.claims != claims {
            return Err("serialized obligations disagree".into());
        }
        fs::write(path, &bytes)?;
        println!(
            "{}",
            json!({
                "scope":"authentic full padded native depth12 proof input; no outer PCS",
                "k":k,"instances":shape.n(),"seed":seed,"envelope_bytes":len,
                "input_sha256":sha256(&bytes),
                "proof_message_fields":proof.messages.len(),"nonce_bytes":proof.nonces.len(),
                "host_verified":true,"claims_authenticated":false,
                "expected_guest_checksum":checksum(&claims),
                "nonce_inventory":nonces.iter().map(|nonce| json!({
                    "phase":format!("{:?}",nonce.phase),"difficulty":nonce.difficulty,
                    "nonce":nonce.nonce,"encoded_bytes":nonce.encoded_bytes
                })).collect::<Vec<_>>()
            })
        );
        Ok(())
    }

    fn blob(bytes: &mut Vec<u8>, payload: &[u8]) {
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(payload);
    }

    fn generate_outer(
        path: &Path,
        mode: ProgramMode,
        entropy_path: &Path,
        k: usize,
    ) -> ToolResult<()> {
        if ![9, 14, 18].contains(&k) {
            return Err("expected complete-proof n9, n14 or n18".into());
        }
        let entropy = fs::read(entropy_path)?;
        if entropy.is_empty() || entropy.len() > ENTROPY_LIMIT {
            return Err("entropy tape must contain 1..4096 host OS entropy bytes".into());
        }
        let (configuration, elf, input, calls) = if k == 9 {
            let configuration = Configuration::RV64I
                .with(Addon::M)
                .with(Addon::Xgf128)
                .with(Addon::Xkeccak);
            (
                configuration,
                fixture::literal_guest(configuration, KeccakCall::KeccakF),
                Vec::new(),
                1_u64,
            )
        } else {
            let calls = if k == 14 { 8193_u64 } else { 131_073_u64 };
            (
                Configuration::RV64I.with(Addon::Xkeccak),
                include_bytes!("../../binary-jolt-trace/tests/fixtures/keccak-permutations.elf")
                    .to_vec(),
                calls.to_le_bytes().to_vec(),
                calls,
            )
        };
        let prepared = fixture::prepare_with_scheme::<WhirBits>(
            &elf,
            configuration,
            mode,
            &input,
            None,
            (),
            &Admission::fixture::<WhirBits>(configuration, mode),
        );
        if prepared.flavours.len() as u64 != calls {
            return Err(
                "compiled guest's observed Keccak call count differs from requested workload"
                    .into(),
            );
        }
        let proof = prepared.prove()?;
        let verifier = prepared.preprocessing.verifier();
        verify_complete(VerifyRequest::bytes(
            verifier,
            &prepared.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))?;
        let log_t = inspect(&proof, verifier, &prepared.statement)?
            .log_T()
            .get();
        let mut bytes = vec![0; 8];
        bytes.extend_from_slice(OUTER_MAGIC);
        bytes.extend_from_slice(&PROTOCOL_ID);
        let device = &prepared.statement.device;
        let memory = &device.memory_layout;
        for word in [
            u64::from(configuration.mask()),
            u64::from(mode == ProgramMode::Committed),
            memory.max_input_size,
            memory.max_output_size,
            memory.max_trusted_advice_size,
            memory.max_untrusted_advice_size,
            memory.stack_size,
            memory.heap_size,
            memory.program_size,
        ] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        blob(&mut bytes, &device.inputs);
        blob(&mut bytes, &device.outputs);
        blob(&mut bytes, &entropy);
        match mode {
            ProgramMode::Public => blob(&mut bytes, &elf),
            ProgramMode::Committed => blob(
                &mut bytes,
                &prepared
                    .preprocessing
                    .verifier()
                    .key()
                    .ok_or("committed fixture has no key")?
                    .to_bytes(),
            ),
        }
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        blob(&mut bytes, &proof);
        let len = bytes.len();
        if len > INPUT_LIMIT {
            return Err("complete proof envelope exceeds public input region".into());
        }
        bytes[..8].copy_from_slice(&(len as u64).to_le_bytes());
        let checked = ProfileInput::new(&bytes)?;
        if !checked.complete || checked.k != k {
            return Err(format!(
                "complete census descriptor is n{}, expected n{k}",
                checked.k
            )
            .into());
        }
        fs::write(path, &bytes)?;
        println!(
            "{}",
            json!({"scope":"authentic complete Binary-Jolt WhirBits proof input",
            "program_mode":format!("{mode:?}"),"k":checked.k,"log_T":log_t,
            "guest_workload":if k == 9 { "mixed K+M+GF" } else { "compiled K5 Keccak permutation loop" },
            "live_keccak_calls":calls,"inner_guest_sha256":sha256(&elf),
            "input_sha256":sha256(&bytes),"envelope_bytes":len,
            "proof_bytes":proof.len(),"host_verified":true,"entropy_tape":checked.entropy,
            "verified_proof_inventory":checked.inventory})
        );
        Ok(())
    }

    struct ProfileInput {
        k: usize,
        status: u64,
        checksum: u64,
        complete: bool,
        scope: &'static str,
        inventory: Value,
        entropy: Value,
        entropy_bytes: usize,
    }

    impl ProfileInput {
        fn new(bytes: &[u8]) -> ToolResult<Self> {
            match bytes.get(8..16) {
                Some(magic) if magic == MAGIC => Self::native(bytes),
                Some(magic) if magic == OUTER_MAGIC => Self::complete(bytes),
                _ => Err("unknown profiling input scope".into()),
            }
        }
        fn native(bytes: &[u8]) -> ToolResult<Self> {
            let input =
                Input::parse(bytes).map_err(|code| format!("invalid native envelope:{code}"))?;
            let mut transcript =
                verifier_transcript::<LaneKeccak>(&SESSION, &[input.k as u64, input.seed], &[]);
            if verify(&mut transcript, &input.statement, &input.proof)? != input.claims {
                return Err("native expected obligations differ".into());
            }
            transcript.check_eof()?;
            let model = Census::family(input.k)?;
            let inventory = json!({"native_shards":1,"message_fields":input.proof.messages.len(),
                "nonce_bytes":input.proof.nonces.len(),"native_nonces":model.verified_nonces(&input.proof)?
                    .iter().map(|nonce|json!({"phase":format!("{:?}",nonce.phase),"difficulty":nonce.difficulty,
                        "nonce":nonce.nonce,"encoded_bytes":nonce.encoded_bytes})).collect::<Vec<_>>()});
            Ok(Self { k:input.k,status:SUCCESS,checksum:checksum(&input.claims),complete:false,
                scope:"actual RV native depth12 wrapper verification; outer link/records/tensors/PCS excluded",
                inventory,entropy:Value::Null,entropy_bytes:0 })
        }
        fn complete(bytes: &[u8]) -> ToolResult<Self> {
            let input = OuterInput::parse(bytes, None)
                .map_err(|code| format!("invalid outer envelope:{code}"))?;
            let prepared = input
                .prepare()
                .map_err(|code| format!("outer preprocessing:{code}"))?;
            let verifier = &prepared.preprocessing;
            let header = &prepared.header;
            let reads = ProofReads::capture(|| {
                verify_complete(VerifyRequest::bytes(
                    verifier,
                    &input.statement,
                    input.proof,
                    ByteAdmission::Execution,
                    Single::default(),
                ))
            })?;
            let checked = if let Some(counts) = header.counts() {
                CheckedInputs::of_integer_header(
                    verifier,
                    &input.statement,
                    header.log_T(),
                    header.log_K_ram(),
                    header.exponents(),
                    header.final_pc(),
                    &counts.integer_counts,
                )?
            } else {
                CheckedInputs::of_header(
                    verifier,
                    &input.statement,
                    header.log_T(),
                    header.log_K_ram(),
                    header.exponents(),
                    header.final_pc(),
                )?
            };
            let descriptor = checked.families();
            let families = &verifier.program().metadata().families;
            let slots = FamilyEntry::keccak_exponents(families, header.exponents())
                .ok_or("complete census proof has no Keccak declaration")?;
            let k = KeccakNative::from_slots(slots)
                .map(|batch| usize::from(batch.n()))
                .ok_or("complete census proof has no Keccak family")?;
            let front = PhaseTable::for_checked(&checked)?;
            let Inventory {
                frontend,
                native,
                opening,
            } = opening_inventory::actual(
                input.proof,
                &reads,
                &front,
                BitsGeometry {
                    log_rows: descriptor.placement().log_rows(),
                },
                checked.static_geometry(),
                header.parameter_set(),
            )?;
            let native_inventory = [json!({
                "statement":0, "partition_slots":slots, "message_fields":reads.keccak_fields(),
                "nonce_bytes":native.len() * 8, "nonces":native,
            })];
            let mut all_nonces = frontend.clone();
            all_nonces.extend(native.into_iter().map(|mut nonce| {
                nonce["phase"] = json!(format!(
                    "native.shard0.{}",
                    nonce["phase"].as_str().unwrap_or_default()
                ));
                nonce
            }));
            all_nonces.extend(
                opening["sites"]
                    .as_array()
                    .ok_or("opening inventory has no sites")?
                    .iter()
                    .cloned(),
            );
            all_nonces.sort_by_key(|nonce| nonce["offset"].as_u64());
            let mut histogram = BTreeMap::<u64, usize>::new();
            let mut nonce_bytes = 0u64;
            let mut expected_hashes = 0u64;
            for nonce in &all_nonces {
                let bits = nonce["difficulty"]
                    .as_u64()
                    .ok_or("nonce difficulty absent")?;
                *histogram.entry(bits).or_default() += 1;
                expected_hashes += 1 << bits;
                nonce_bytes += nonce["encoded_bytes"]
                    .as_u64()
                    .ok_or("nonce byte count absent")?;
            }
            let entropy = json!({"purpose":"std HashMap and committed-key private RNG initialization; no proof generation",
                "sha256":sha256(input.entropy),"bytes":input.entropy.len(),
                "source_contract":"caller supplies and freezes host OS entropy in the profiling input",
                "on_exhaustion":"guest fails; no fallback"});
            let inventory = json!({"proof_bytes":input.proof.len(),"program_mode":format!("{:?}",prepared.preprocessing.program().mode()),
                "log_T":header.log_T().get(),"log_K_ram":header.log_K_ram(),
                "family_exponents":header.exponents(),"committed_sheets_log":descriptor.placement().log_committed_sheets(),
                "native_shards":1,"native":native_inventory,"frontend":frontend,
                "opening_nonces":opening,"complete_nonce_inventory":{"count":all_nonces.len(),"encoded_bytes":nonce_bytes,
                    "difficulty_histogram":histogram,"sites":all_nonces},
                "opening_parameter_set":header.parameter_set(),
                "expected_hashes":expected_hashes,
                "native_f128_source_model_scope":"native reduction subset only; actual entire-verifier software instructions are measured separately"});
            Ok(Self { k,status:OUTER_SUCCESS,checksum:byte_checksum(bytes),complete:true,
                scope:"actual complete Binary-Jolt WhirBits verification, including native Keccak, records/link/tensor authentication and PCS",
                inventory,entropy,entropy_bytes:input.entropy.len() })
        }
    }

    #[derive(Clone, Copy, Default)]
    struct Counts {
        rows: u64,
        physical: u64,
        reads: u64,
        writes: u64,
        read_bytes: u64,
        write_bytes: u64,
        second_words: u64,
    }

    impl Counts {
        fn json(self) -> Value {
            json!({"source_rows":self.rows,"physical_instructions":self.physical,
                "ordinary_loads":self.reads,
                "ordinary_stores":self.writes,"ordinary_load_bytes":self.read_bytes,
                "ordinary_store_bytes":self.write_bytes,"second_word_rows":self.second_words})
        }
    }

    struct Instruction {
        pc: u64,
        label: String,
        width: u8,
    }

    #[expect(
        clippy::print_stderr,
        reason = "long census executions report source-row progress separately from JSON results"
    )]
    fn census(
        elf_path: &Path,
        input_path: &Path,
        decode: DecodeMode,
        trap_manifest: Option<&Path>,
    ) -> ToolResult<()> {
        let elf = fs::read(elf_path)?;
        let bytes = fs::read(input_path)?;
        let trap_manifest = trap_manifest.map(fs::read_to_string).transpose()?;
        let input = ProfileInput::new(&bytes)?;
        let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak);
        let profile = configuration.source_profile();
        let config = MemoryConfig {
            max_input_size: INPUT_LIMIT as u64,
            max_output_size: OUTPUT_BYTES as u64,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 2 * 1024 * 1024 + 8192,
            heap_size: HEAP_BYTES + 8192,
            program_size: None,
        };
        let preprocessed = preprocess_with_configuration(&elf, config, decode, configuration)?;
        let memory = MemoryLayout::try_new(&preprocessed.memory_config)?;
        if (memory.input_start, memory.output_start)
            != (INPUT_ADDRESS as u64, OUTPUT_ADDRESS as u64)
        {
            return Err("census runtime MMIO disagrees with canonical MemoryLayout".into());
        }
        let phase_address = memory.output_start + PHASE_WORD as u64 * 8;
        let decoded = decode_elf_with_mode(&elf, &profile, decode)?;
        let provenance = guest_provenance(
            &elf,
            &decoded
                .instructions
                .iter()
                .map(|instruction| instruction.row().address as u64)
                .collect::<Vec<_>>(),
            decode,
            trap_manifest.as_deref().unwrap_or(include_str!(
                "../../binary-jolt-keccak/rv-census/guest/compiler-traps.json"
            )),
        )?;
        let instructions = decoded
            .instructions
            .iter()
            .map(|instruction| {
                let pc = instruction.row().address as u64;
                let row = preprocessed
                    .bytecode
                    .index_of_pc(pc)
                    .and_then(|index| preprocessed.bytecode.rows().get(index))
                    .ok_or("decoded instruction missing bytecode row")?;
                let width = row
                    .variant
                    .and_then(|variant| variant.line_for(configuration).access)
                    .map_or(0, |access| access.width);
                Ok(Instruction {
                    pc,
                    label: format!("{:?}", instruction.kind()),
                    width,
                })
            })
            .collect::<ToolResult<Vec<_>>>()?;
        let backend = SourceTracerBackend::for_bytecode(&preprocessed.bytecode, decode);
        let program = JoltProgram::from_elf_bytes_with_profile(elf.clone(), profile.base_isa());
        let phase = Cell::new(0usize);
        let mut phases = [Counts::default(); 4];
        let mut instruction_counts = vec![0u64; instructions.len()];
        let mut invalid_index = false;
        let mut lowest_post_image_ram = None::<u64>;
        let mut calls = [0u64; 4];
        let mut calls_by_phase = [0u64; 4];
        let output = backend.try_execute_keccak_observed_with_ports(
            &program,
            TraceInputs::new(
                bytes.clone(),
                Vec::new(),
                Vec::new(),
                preprocessed.memory_config,
            ),
            |cycle, row, second| {
                if cycle > 0 && cycle.is_multiple_of(1 << 30) {
                    eprintln!(
                        "census progress: rows={cycle} phase={} pc={:#x}",
                        phase.get(),
                        row.pc()
                    );
                }
                let ram_address = match row.ram_access() {
                    RamAccess::Read(read) => Some(read.address),
                    RamAccess::Write(write) => Some(write.address),
                    RamAccess::NoOp => None,
                };
                if let Some(address) = ram_address.filter(|&address| address >= decoded.program_end)
                {
                    lowest_post_image_ram =
                        Some(lowest_post_image_ram.map_or(address, |old| old.min(address)));
                }
                let count = &mut phases[phase.get()];
                count.rows += 1;
                count.second_words += u64::from(second.is_some());
                let Some(instruction) = instructions.get(row.instruction_index() as usize) else {
                    invalid_index = true;
                    return Ok(());
                };
                if row.pc() != instruction.pc {
                    invalid_index = true;
                    return Ok(());
                }
                count.physical += 1;
                instruction_counts[row.instruction_index() as usize] += 1;
                match row.ram_access() {
                    RamAccess::Read(_) => {
                        count.reads += 1;
                        count.read_bytes += u64::from(instruction.width);
                    }
                    RamAccess::Write(write) => {
                        count.writes += 1;
                        count.write_bytes += u64::from(instruction.width);
                        if write.address == phase_address && write.post_value < 4 {
                            phase.set(write.post_value as usize);
                        }
                    }
                    RamAccess::NoOp => {}
                }
                Ok(())
            },
            |record| {
                if let PortCall::Keccak(call) = record.call {
                    calls[call as usize] += 1;
                    calls_by_phase[phase.get()] += 1;
                }
            },
        )?;
        if invalid_index || output.device.panic || output.device.outputs.len() != OUTPUT_BYTES {
            return Err(format!(
                "RV verifier failed: invalid_index={invalid_index}, panic={}, output_bytes={}, output={:02x?}",
                output.device.panic,
                output.device.outputs.len(),
                output.device.outputs
            )
            .into());
        }
        let words = output
            .device
            .outputs
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u64::from_le_bytes(*word))
            .collect::<Vec<_>>();
        if words[0] != input.status
            || words[1] != input.k as u64
            || words[PHASE_WORD] != 3
            || words[15] != input.checksum
        {
            return Err(
                format!("RV verifier did not return checked obligations: {words:?}").into(),
            );
        }
        if words[16] > input.entropy_bytes as u64 || (!input.complete && words[16] != 0) {
            return Err("guest entropy consumption exceeds declared tape".into());
        }
        let stack_top = words[12];
        let guest_heap_end = words[13];
        if stack_top
            .checked_sub(2 * 1024 * 1024)
            .is_none_or(|bottom| bottom < decoded.program_end)
            || stack_top > memory.heap_end
            || stack_top.checked_add(4096 + HEAP_BYTES) != Some(guest_heap_end)
            || guest_heap_end > memory.heap_end
        {
            return Err("linker stack/heap bounds exceed canonical configured RAM".into());
        }
        let mut histogram = BTreeMap::<&str, u64>::new();
        for (instruction, count) in instructions.iter().zip(&instruction_counts) {
            if *count > 0 {
                *histogram.entry(&instruction.label).or_default() += count;
            }
        }
        let mut precompile_reads = 0u64;
        let mut precompile_writes = 0u64;
        for (flavour, count) in KeccakCall::ALL.into_iter().zip(calls) {
            for port in KeccakPort::ALL {
                if let Some(port) = flavour.port(port) {
                    let words = count * port.slots.len() as u64;
                    match port.direction {
                        KeccakDirection::Read => precompile_reads += words,
                        KeccakDirection::Write => precompile_writes += words,
                        KeccakDirection::ReadWrite => {
                            precompile_reads += words;
                            precompile_writes += words;
                        }
                    }
                }
            }
        }
        let rows = phases.iter().map(|phase| phase.rows).sum::<u64>();
        let physical = phases.iter().map(|phase| phase.physical).sum::<u64>();
        let call_count = calls.iter().sum::<u64>();
        if rows != output.dimensions.trace_length as u64
            || physical != rows
            || calls_by_phase.iter().sum::<u64>() != call_count
        {
            return Err("observed instruction or call inventory failed conservation".into());
        }
        let model = Census::family(input.k)?;
        println!(
            "{}",
            json!({
                "scope":input.scope,
                "census_overhead":"guest parsing, phase markers, allocator counters and result export are included in physical counts; canonical_verify is phase1",
                "admitted_execution_profile":"RV64I+M+Xkeccak; A/C/Xgf128 disabled; reached decode holes fail",
                "omitted_compiler_unimp_words":provenance,
                "k":input.k,"native_shards":1,"decode_mode":format!("{decode:?}"),
                "elf_sha256":sha256(&elf),
                "input_sha256":sha256(&bytes),"verified":true,
                "claims_authenticated":input.complete,"field_basis":"x^128+x^7+x^2+x+1",
                "field_lowering":"existing portable software F128; no Xgf128 extension enabled",
                "actual_xgf128_calls":0,"physical_instruction_histogram_including_port_calls":histogram,
                "ordinary_instructions_excluding_port_calls":physical-call_count,
                "phases":{"parse_and_prepare":phases[0].json(),"canonical_verify":phases[1].json(),
                    "result_export":phases[2].json(),"termination":phases[3].json()},
                "measured_keccak_calls":calls,"measured_keccak_calls_by_phase":calls_by_phase,
                "canonical_precompile_inventory_for_observed_calls":{
                    "port_call_rows":call_count,"read_words":precompile_reads,
                    "write_words":precompile_writes,"read_bytes":8*precompile_reads,"write_bytes":8*precompile_writes},
                "measured_guest_allocator":{"mechanism":"single-hart bounded bump; no physical reclamation",
                    "allocations":words[2],"reallocations":words[3],"deallocations":words[4],
                    "live_requested_bytes":words[5],"peak_requested_bytes":words[6],"retained_bump_bytes":words[7],
                    "total_requested_bytes":words[8],"bump_before_verify":words[9],
                "verify_allocations":words[10],"verify_deallocations":words[11],
                "stack_top":stack_top,"heap_start":stack_top+4096,"heap_end":guest_heap_end,
                "observed_stack_word_address_span_bytes":lowest_post_image_ram.filter(|&address|address<stack_top).map(|address|stack_top-address),
                    "host_rss_peak_bytes":null,"guest_stack_peak_bytes":null},
                "verified_proof_inventory":input.inventory,
                "frozen_std_entropy_tape":input.entropy,
                "measured_std_entropy_consumed_bytes":words[16],
                "source_model_not_measured":{"native_warm_f128_products":model.arithmetic.native_warm_multiplications,
                    "wrapper_first_scalar_products":model.arithmetic.wrapper_first_scalar_multiplications,
                    "cold_inversions":model.arithmetic.cold_word_tail_inversions,
                    "cold_products":model.arithmetic.cold_word_tail_multiplications,
                    "products_per_inversion":model.arithmetic.multiplications_per_inversion,
                    "squares_per_inversion":model.arithmetic.squares_per_inversion},
                "observed_physical_instruction_bytes":binary_jolt_isa::INSTRUCTION_BYTES*phases.iter().map(|phase|phase.physical).sum::<u64>(),
                "observed_source_rows":phases.iter().map(|phase|phase.rows).sum::<u64>()
            })
        );
        Ok(())
    }

    pub fn run() -> ToolResult<()> {
        let args = std::env::args().skip(1).collect::<Vec<_>>();
        match args.first().map(String::as_str) {
            Some("generate") if (3..=4).contains(&args.len()) => generate(
                Path::new(&args[1]),
                args[2].parse()?,
                args.get(3).map_or(Ok(1), |seed| seed.parse())?,
            ),
            Some("generate-outer") if (4..=5).contains(&args.len()) => {
                let mode = match args[2].as_str() {
                    "public" => ProgramMode::Public,
                    "committed" => ProgramMode::Committed,
                    _ => return Err("expected public or committed".into()),
                };
                generate_outer(
                    Path::new(&args[1]),
                    mode,
                    Path::new(&args[3]),
                    args.get(4).map_or(Ok(9), |k| k.parse())?,
                )
            }
            Some("census") if (3..=5).contains(&args.len()) => {
                let decode = match args.get(3).map_or("strict", String::as_str) {
                    "strict" => DecodeMode::Strict,
                    "data-holes" => DecodeMode::DataHoles,
                    _ => return Err("expected strict or data-holes".into()),
                };
                if args.len() == 5 && decode != DecodeMode::DataHoles {
                    return Err("an explicit trap manifest requires data-holes".into());
                }
                census(
                    Path::new(&args[1]),
                    Path::new(&args[2]),
                    decode,
                    args.get(4).map(Path::new),
                )
            }
            Some("ledger-recursion") if (5..=7).contains(&args.len()) => crate::ledger::run(
                Path::new(&args[1]),
                Path::new(&args[2]),
                Path::new(&args[3]),
                Path::new(&args[4]),
                args.get(5).map(Path::new),
                args.get(6).map(Path::new),
            ),
            Some("recursion-bytecode-size") if args.len() == 3 => {
                let elf = fs::read(&args[1])?;
                let guest = Guest::load(&elf, &fs::read_to_string(&args[2])?)?;
                println!("{}", crate::corpus::bytecode_size(&guest)?);
                Ok(())
            }
            Some("prove-recursion") if args.len() >= 5 => crate::outer_proof::run(
                Path::new(&args[1]),
                Path::new(&args[2]),
                Path::new(&args[3]),
                Path::new(&args[4]),
                &args[5..],
            ),
            Some("generate-recursion") if args.len() == 2 => {
                crate::corpus::generate(Path::new(&args[1]))
            }
            Some("generate-rv64im-recursion") if args.len() == 3 => {
                crate::realistic::generate(Path::new(&args[1]), args[2].parse()?)
            }
            Some("generate-rv64im-smoke") if args.len() == 2 => {
                crate::realistic::generate_smoke(Path::new(&args[1]))
            }
            Some("check-recursion") if args.len() == 4 => crate::corpus::check(
                Path::new(&args[1]),
                Path::new(&args[2]),
                Path::new(&args[3]),
                false,
            ),
            Some("generate-continuation-recursion") if args.len() == 2 => {
                crate::continuation_fixture::generate(Path::new(&args[1]))
            }
            Some("generate-continuation-recursion") if args.len() == 3 => {
                crate::continuation_fixture::generate_at_exponent(
                    Path::new(&args[1]), args[2].parse()?,
                )
            }
            Some("generate-continuation-chunks") if args.len() == 3 => {
                crate::continuation_fixture::generate_chunks(Path::new(&args[1]), args[2].parse()?)
            }
            Some("generate-two-mul-continuation") if args.len() == 2 => {
                crate::continuation_fixture::generate_two_mul(Path::new(&args[1]))
            }
            Some("export-node-key" | "assemble-node" | "check-node" | "check-node-refusals" | "prove-node"
                | "verify-root" | "check-export-range") => crate::recursion_nodes::dispatch(&args),
            Some("check-recursion-oom") if args.len() == 4 => crate::corpus::check(
                Path::new(&args[1]),
                Path::new(&args[2]),
                Path::new(&args[3]),
                true,
            ),
            _ => Err(
                "expected generate, generate-outer, census, generate-recursion, generate-rv64im-recursion, generate-rv64im-smoke, generate-continuation-recursion, generate-continuation-chunks, check-recursion, check-node, ledger-recursion, recursion-bytecode-size or prove-recursion"
                    .into(),
            ),
        }
    }
}

use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    tool::run()
}
