use super::{asm, build_elf64, load_address, BigintFlavour, PortCall, PortCycle, StrtabOrder};
use crate::wire;
use binary_jolt_arith::{Addon, Configuration, MemoryFamily, TraceExponent};
use binary_jolt_isa::{DecodeMode, KeccakCall};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{ChunkBuilder, ChunkingError, ProvenChunk},
    prover::ProverPreprocessing,
    stages::hosted::device::testing::inspect_hosted_specs,
};
use binary_jolt_trace::Execution;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::join::{compose, FlatBytes, NoObserver};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission, ContinuationPolicy, DescriptorPolicy,
    },
    advice::{AdvicePolicy, CheckedAdvisedExecution},
    bitz::bridge::bigint::BigintCycleValues,
    bitz::{front::FrontError, prime::PrimeError},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    join::{ChunkBytes, ExecutionStatement, JoinError},
    program::ProgramMode,
    proof::{
        admit_integer_chunk, inspect, inspect_checked,
        stream::{ProofReads, ReadSection},
    },
    stages::reduce::ports::{Functional, Pointer, PortPoints, PortReads},
    statement::{CheckedInputs, Statement},
    transcript::RecordedTranscript,
    verifier::{read_router, verify, Chunk, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_field::{One, Zero, F128};
use jolt_program::execution::{TraceInputs, TraceOutput};
use jolt_verifier::VerifierError;
use num_bigint::BigUint;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, fs, num::NonZeroUsize, ops::Range, path::PathBuf};

#[path = "../../support/advised_trace.rs"]
mod advised_trace;
mod mask63;
use advised_trace::trace_advised_source;

// Python MAX*MAX % p and pow(MAX, -1, p) from the phase A report, in slot order.
const MAX_RESULTS: [(&str, &str); 5] = [
    (
        "1000007a0000e8900",
        "be4316dba038daad273e4bda627ecf687c8941a534b5ba270b2a4b24b07e6798",
    ),
    (
        "9d671cd581c69bc5e697f5e45bcd07c3e972508f6d0e38f00911af2e084453c3",
        "1a2f66582f865803fc36e5fd38feed2cd04dd978f7b69d07f178ad1b6c2151c8",
    ),
    (
        "2fffffffffffffffffffffffefffffffdffffffff0000000000000002",
        "e1e1e1e10f0f0f0f69696969b4b4b4b45a5a5a5b0f0f0f0e87878787c3c3c3c2",
    ),
    (
        "66e12d92f3d956222845b2392b6bec58c0676ef797ecacb06a97e21bb7403945",
        "646b78f8384d6e771ef9319a025559fc5af4a6580d5e25e84c7cbf12b54961cc",
    ),
    (
        "1b27fe6177da16ea331e1dd69ad04bfc3876ad515128b60d88930156a0e9dc97",
        "3458cbb5594bcd9918edb20c53c7fd0ac12eb9545b2bee2639530f4b1ea35ec",
    ),
];

// Heap words inside every admitted layout of these programs, independent of the program size.
const SCRATCH: u64 = RAM_START_ADDRESS + 0x2000;

fn scoped_row() -> RegistrationDescriptor {
    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    assert_eq!(configuration.mask(), 63);
    assert_eq!(configuration.profile_word(), 64);
    rows::scoped_eth_block(configuration).unwrap()
}

struct Fixture {
    preprocessing: ProverPreprocessing<WhirBits>,
    execution: Execution,
    statement: ExecutionStatement,
    advice: [u8; 8],
}

impl Fixture {
    fn trace(
        row: &RegistrationDescriptor,
        advice: u64,
        program: impl FnOnce(&MemoryLayout) -> Vec<u32>,
    ) -> Self {
        Self::trace_with(row, advice, program, trace_advised_source)
    }

    fn trace_with(
        row: &RegistrationDescriptor,
        advice: u64,
        program: impl FnOnce(&MemoryLayout) -> Vec<u32>,
        trace: impl FnOnce(
            Vec<u8>,
            TraceInputs,
            &ProverPreprocessing<WhirBits>,
            u64,
            NonZeroUsize,
        ) -> TraceOutput<Execution>,
    ) -> Self {
        let config = MemoryConfig {
            max_input_size: 0,
            max_output_size: 32,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 8,
            stack_size: 256,
            heap_size: 0x4000,
            program_size: Some(0x1000),
        };
        let memory = MemoryLayout::try_new(&config).unwrap();
        let words = program(&memory);
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let policy = DescriptorPolicy {
            continuation: ContinuationPolicy::Experimental {
                chunk_cap: row.fields().statement_caps.chunk_count_max,
            },
            ..DescriptorPolicy::release()
        };
        let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            config,
            DecodeMode::Strict,
            (),
            true,
            row.fields().configuration,
            &Admission::admit(policy, &row.encode()).unwrap(),
        )
        .unwrap();
        assert_eq!(preprocessing.registration().unwrap(), Some(row));
        assert_eq!(
            preprocessing.verifier().program().mode(),
            ProgramMode::Committed
        );
        let advice = advice.to_le_bytes();
        let entry_pc = admitted.image().entry_address;
        let mut output = trace(
            elf,
            TraceInputs::new(
                Vec::new(),
                advice.to_vec(),
                Vec::new(),
                admitted.memory_config(),
            ),
            &preprocessing,
            entry_pc,
            NonZeroUsize::new(32).unwrap(),
        );
        assert!(!output.device.panic);
        assert_eq!(output.device.untrusted_advice, advice);
        output.device.untrusted_advice.clear();
        Self {
            preprocessing,
            execution: output.trace,
            statement: ExecutionStatement {
                statement: Statement {
                    device: output.device,
                    continuation: None,
                },
                n_max: 8,
            },
            advice,
        }
    }

    fn prove(&self) -> (Vec<ProvenChunk>, CheckedAdvisedExecution) {
        self.try_prove(TraceExponent::literal::<6>()).unwrap()
    }

    fn try_prove(
        &self,
        trace: TraceExponent,
    ) -> Result<(Vec<ProvenChunk>, CheckedAdvisedExecution), ChunkingError> {
        let parameters = Default::default();
        let backend = BinaryJoltBackend::optimized();
        let mut builder = ChunkBuilder::new(
            &self.preprocessing,
            &self.statement.statement,
            trace,
            None,
            &parameters,
        )?
        .with_untrusted_advice(&self.advice, self.statement.n_max)?
        .with_validated_trace_and_ports(
            &self.execution.facts,
            &self.execution.ports,
            &self.execution.straddles,
        )?;
        builder.queue_ports(&self.execution.ports, &self.execution.straddles)?;
        let (mut builder, mut sealer) = builder.into_prover(&backend).into_parts();
        let mut chunks = Vec::new();
        for &fact in &self.execution.facts {
            if let Some(chunk) = builder.push_assembled(fact)? {
                chunks.push(sealer.prove_assembled(chunk, None)?.finish()?);
            }
        }
        let chunk = builder.finish_assembled(None)?;
        chunks.push(sealer.prove_assembled(chunk, None)?.finish()?);
        let common = sealer.advised_execution().unwrap().clone();
        Ok((chunks, common))
    }

    fn verify_and_export(&self, row: &RegistrationDescriptor, case: &str) -> Vec<[u64; 10]> {
        let key = self.preprocessing.verifier();
        let (chunks, common) = self.prove();
        let mut wires = Vec::new();
        let mut certificates = Vec::new();
        let mut counts = Vec::new();
        let mut start = 0;
        for (index, proved) in chunks.iter().enumerate() {
            let chunk = &proved.chunk;
            let wire = chunk.proof.clone();
            let _ = verify(VerifyRequest::chunk_bytes(
                key,
                &chunk.statement,
                &wire,
                Chunk(Some(&common)),
            ))
            .unwrap();
            let decoded =
                admit_integer_chunk(&wire, key, &chunk.statement, Some(&common), None).unwrap();
            let end = chunk
                .statement
                .continuation
                .as_ref()
                .and_then(|cut| cut.t_c())
                .map_or(self.execution.facts.len(), |length| start + length as usize);
            assert_eq!(
                decoded.checked().families().bigint_placement().is_some(),
                row.fields().configuration.xbigint()
            );
            let actual = decoded.header().counts().unwrap().counts;
            assert_eq!(actual, count_classes(&self.execution.ports, start..end));
            counts.push(actual);
            start = end;
            if let Some(certificate) = &proved.certificate {
                let previous = &chunks[index - 1].chunk.statement;
                let n = previous
                    .continuation
                    .as_ref()
                    .unwrap()
                    .snapshot_out()
                    .unwrap()
                    .n();
                certificates.push(certificate.to_bytes(n).unwrap());
            }
            wires.push(wire);
        }
        assert_eq!(start, self.execution.facts.len());
        let wire_chunks = chunks
            .iter()
            .zip(&wires)
            .map(|(chunk, proof)| ChunkBytes {
                statement: &chunk.chunk.statement,
                proof,
            })
            .collect::<Vec<_>>();
        let seams = certificates.iter().map(Vec::as_slice).collect::<Vec<_>>();
        compose(
            FlatBytes {
                preprocessing: key,
                execution: &self.statement,
                chunks: &wire_chunks,
                certificates: &seams,
                policy: AdvicePolicy::Require,
                expected_advice: None,
                expected_halt_pc: Some(self.execution.final_pc()),
            },
            NoObserver,
        )
        .unwrap();
        if let Some(directory) = env::var_os("XBIGINT_SCOPED_EXPORT_DIR") {
            let directory = PathBuf::from(directory);
            fs::create_dir_all(&directory).unwrap();
            let bytes = if let [single] = wires.as_slice() {
                single.clone()
            } else {
                // All component proofs in cut order, followed by the seam certificates.
                let mut framed = Vec::new();
                for component in wires.iter().chain(&certificates) {
                    framed.extend((component.len() as u64).to_le_bytes());
                    framed.extend(component);
                }
                framed
            };
            let record = json!({
                "case": case,
                "mask": row.fields().configuration.mask(),
                "profile_word": row.fields().configuration.profile_word(),
                "advice_policy": "Require",
                "key_digest": hex::encode(key.program().binding_digest()),
                "descriptor_digest": hex::encode(row.digest().0),
                "proof_sha256": hex::encode(Sha256::digest(&bytes)),
                "cut_class_counts": counts,
            });
            fs::write(directory.join(format!("{case}.proof")), bytes).unwrap();
            fs::write(
                directory.join(format!("{case}.json")),
                serde_json::to_vec_pretty(&record).unwrap(),
            )
            .unwrap();
        }
        counts
    }
}

fn count_classes(ports: &[PortCycle], cycles: Range<usize>) -> [u64; 10] {
    let mut counts = [0; 10];
    for event in ports.iter().filter(|event| cycles.contains(&event.cycle)) {
        if let PortCall::Bigint(flavour) = event.call {
            counts[usize::from(flavour.index())] += 1;
        }
    }
    counts
}

/// Writes the advice word to every operand word, then issues `calls` identical calls.
fn repeated_program(memory: &MemoryLayout, flavour: BigintFlavour, calls: usize) -> Vec<u32> {
    let mut words = Vec::new();
    load_address(&mut words, 5, memory.untrusted_advice_start);
    load_address(&mut words, 10, SCRATCH);
    load_address(
        &mut words,
        if flavour.is_inverse() { 11 } else { 12 },
        memory.output_start,
    );
    words.push(asm::ld(5, 5, 0));
    if !flavour.is_inverse() {
        words.push(asm::addi(11, 10, 32));
    }
    for offset in [0, 8, 16, 24] {
        words.push(asm::sd(10, 5, offset));
        if !flavour.is_inverse() {
            words.push(asm::sd(11, 5, offset));
        }
    }
    words.extend(vec![flavour.word(); calls]);
    words.push(asm::jolt_success());
    words
}

// keep: (a) the cutter retries the first overflowing class in a new, verifiable chunk
#[test]
fn advised_chunk_cuts_before_the_second_ceiling_overflows() {
    for row in [
        scoped_row(),
        rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap(),
    ] {
        let fixture = Fixture::trace(&row, 2, |_| {
            let mul = super::mul(6, 2, 3);
            let mut words = vec![mul; 20];
            words.extend([mul | (3 << 12); 41]); // MULHU 41 raises its capacity from 40 to 48.
            words.push(asm::jolt_success());
            words
        });
        assert!(fixture.execution.facts.len() < 64);
        let case = format!("ceiling-{}", row.fields().configuration.mask());
        assert_eq!(fixture.verify_and_export(&row, &case).len(), 2);
    }
}

// keep: (a) the committed scoped block row admits every active call with required advice
#[test]
fn scoped_block_row_proves_each_xbigint_class() {
    let row = scoped_row();
    for flavour in BigintFlavour::all() {
        let fixture = Fixture::trace(&row, u64::MAX, |memory| {
            repeated_program(memory, flavour, 1)
        });
        let (product, inverse) = MAX_RESULTS[flavour.prime_slot()];
        let expected = if flavour.is_inverse() {
            inverse
        } else {
            product
        };
        let mut expected = BigUint::parse_bytes(expected.as_bytes(), 16)
            .unwrap()
            .to_bytes_le();
        expected.resize(32, 0);
        assert_eq!(fixture.statement.statement.device.outputs, expected);
        let [event] = fixture.execution.ports.as_slice() else {
            panic!("expected one scoped bigint call");
        };
        assert_eq!(event.call, PortCall::Bigint(flavour));
        let mut counts = [0; 10];
        counts[usize::from(flavour.index())] = 1;
        assert_eq!(
            fixture.verify_and_export(&row, &format!("class-{}", 13 + flavour.index())),
            [counts],
        );
    }
}

fn mixed_program(memory: &MemoryLayout) -> Vec<u32> {
    let mut words = Vec::new();
    let multiply = BigintFlavour::from_slot(0, false).unwrap().word();
    load_address(&mut words, 5, memory.untrusted_advice_start);
    load_address(&mut words, 10, SCRATCH);
    load_address(&mut words, 20, memory.output_start);
    words.extend([
        asm::ld(5, 5, 0),
        asm::addi(6, 0, 7),
        asm::addi(11, 10, 32),
        asm::sd(10, 5, 0),
        asm::sd(11, 6, 0),
        asm::addi(12, 10, 0),
        multiply,
        multiply,
        multiply,
        asm::ld(7, 10, 0),
        asm::sd(20, 7, 0),
        asm::addi(2, 0, 12),
        asm::addi(3, 0, 3),
        (1 << 25) | (3 << 20) | (2 << 15) | (4 << 12) | (8 << 7) | 0x33,
        asm::sd(20, 8, 8),
        asm::addi(21, 10, 0),
        asm::addi(10, 21, 256),
        KeccakCall::KeccakF.word(),
        asm::ld(7, 10, 0),
        asm::sd(20, 7, 16),
    ]);
    words.resize(80, asm::addi(0, 0, 0));
    words.extend([
        asm::addi(10, 21, 0),
        asm::addi(12, 10, 8),
        multiply,
        asm::ld(7, 12, 0),
        asm::sd(20, 7, 24),
        asm::jolt_success(),
        BigintFlavour::from_slot(1, false).unwrap().word(),
    ]);
    words
}

// keep: (c) real advised cuts preserve aliased writes and the traced mixed class populations
#[test]
fn advised_xbigint_aliases_across_mixed_cuts() {
    let row = scoped_row();
    let fixture = Fixture::trace(&row, 2, mixed_program);
    let expected = [686_u64, 4, 0xf125_8f79_40e1_dde7, 4802]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(fixture.statement.statement.device.outputs, expected);
    let [first, _, _, keccak, last] = fixture.execution.ports.as_slice() else {
        panic!("expected three early multiplies, one Keccak and one late multiply");
    };
    assert_eq!(first.ports[0].first_address, first.ports[2].first_address);
    assert_eq!(last.ports[0].first_address + 8, last.ports[2].first_address);
    assert_eq!(keccak.call, PortCall::Keccak(KeccakCall::KeccakF));
    let (counts, specs) = inspect_hosted_specs(|| fixture.verify_and_export(&row, "mixed-aliases"));
    assert!(!specs.contains("missing"));
    for expected in [
        "CpuOuter",
        "BridgeGather",
        "NativeCycles",
        "AttachedLink",
        "PortCarrier",
        "KeccakLink",
        "BigintRecord",
    ] {
        assert!(specs.contains(expected), "missing {expected}: {specs:?}");
    }
    assert!(counts.len() >= 2);
    assert_eq!(counts.iter().filter(|cut| cut[0] > 0).count(), 2);
    assert!(counts.iter().any(|cut| cut[0] == 3));
    assert!(counts.iter().all(|cut| cut[2] == 0));
}

// keep: (d) the direct and flat scoped verifiers refuse a forged class count, operand base or output delta
#[test]
fn scoped_block_row_rejects_inconsistent_xbigint_records() {
    let row = scoped_row();
    let flavour = BigintFlavour::from_slot(0, false).unwrap();
    let fixture = Fixture::trace(&row, u64::MAX, |memory| {
        repeated_program(memory, flavour, 3)
    });
    let key = fixture.preprocessing.verifier();
    let ((chunks, common), items) = wire::capture(|| fixture.prove());
    let [proved] = chunks.as_slice() else {
        panic!("expected one Single proof");
    };
    let statement = &proved.chunk.statement;
    let honest = &proved.chunk.proof;
    let verify_both = |proof: &[u8]| {
        let direct = verify(VerifyRequest::chunk_bytes(
            key,
            statement,
            proof,
            Chunk(Some(&common)),
        ))
        .map(drop);
        let flat = compose(
            FlatBytes {
                preprocessing: key,
                execution: &fixture.statement,
                chunks: &[ChunkBytes { statement, proof }],
                certificates: &[],
                policy: AdvicePolicy::Require,
                expected_advice: None,
                expected_halt_pc: Some(fixture.execution.final_pc()),
            },
            NoObserver,
        );
        (direct, flat)
    };
    let (direct, flat) = verify_both(honest);
    direct.unwrap();
    flat.unwrap();
    let forge = |tamper: &dyn Fn(&mut [u8])| {
        let mut forged = honest.clone();
        tamper(&mut forged);
        verify_both(&forged)
    };
    let checked = inspect_checked(honest, key, statement).unwrap();
    let [sent] = checked.port_families().schedule().fields.as_slice() else {
        panic!("expected one occupied port family");
    };
    let field = first_base_field(&checked, *sent);
    // The single occupied Xbigint class ends immediately before the final PC.
    let header = wire::ranges(&items, "proof.header", "header")
        .next()
        .unwrap();
    assert_eq!(
        header.start,
        crate::tamper::class_wire::advised_native_start(
            honest,
            common.identity().commitment().samples.len()
        )
    );
    let count = header.end - size_of::<u64>() - size_of::<u32>();
    assert_eq!(&honest[count..count + 4], &3u32.to_le_bytes());
    let outputs = wire::ranges(&items, "memory.bytecode", "output").collect::<Vec<_>>();
    let base = outputs[outputs.len() - sent + field].start;
    let exit = wire::ranges(&items, "router.slots", "exit").collect::<Vec<_>>();
    assert_eq!(exit.len(), 3, "native, memory, and one output delta");
    let delta = exit[2].start;
    // A count that keeps the padded shape (3 to 4) reaches the verifier; 3 to 2 is a shape error.
    refuses(
        "header count",
        forge(&|proof| proof[count..count + 4].copy_from_slice(&4u32.to_le_bytes())),
        |error| {
            matches!(
                error,
                BinaryJoltVerifierError::Integer(FrontError::Prime(PrimeError::GrindFailed))
            )
        },
    );
    // The sent port fields follow Bytecode's last round nonce, so a changed
    // base read reaches the host's final-claim comparison.
    refuses("operand base", forge(&|proof| proof[base] ^= 1), |error| {
        matches!(
            error,
            BinaryJoltVerifierError::Batch { batch: "memory.bytecode", source }
                if matches!(source.as_ref(), BinaryJoltVerifierError::TerminalMismatch {
                    batch: "memory.bytecode"
                })
        )
    });
    // Which nonce first fails depends on the transcript after the delta changes.
    refuses("output delta", forge(&|proof| proof[delta] ^= 1), |error| {
        matches!(
            error,
            BinaryJoltVerifierError::Batch { batch: "router.slots", source }
                if stage_failure(source, "router.slots", |reason| {
                    reason
                        .strip_prefix("round ")
                        .and_then(|reason| reason.strip_suffix(": proof of work rejected"))
                        .is_some_and(|round| round.parse::<usize>().is_ok())
                })
        )
    });
}

// keep: (e) the scoped Xbigint bridge rejects nonzero derived cycle scalars
#[test]
fn scoped_xbigint_rejects_tampered_derived_cycle_scalars() {
    let row = scoped_row();
    let flavour = BigintFlavour::from_slot(0, false).unwrap();
    let fixture = Fixture::trace(&row, u64::MAX, |memory| {
        repeated_program(memory, flavour, 1)
    });
    let key = fixture.preprocessing.verifier();
    let ((chunks, common), items) = wire::capture(|| fixture.prove());
    let [proved] = chunks.as_slice() else {
        panic!("expected one Single proof");
    };
    let statement = &proved.chunk.statement;
    let proof = &proved.chunk.proof;
    let check = |bytes: &[u8]| {
        verify(VerifyRequest::chunk_bytes(
            key,
            statement,
            bytes,
            Chunk(Some(&common)),
        ))
        .map(drop)
    };
    check(proof).unwrap();
    let header = inspect(proof, key, statement).unwrap();
    let checked = inspect_checked(proof, key, statement).unwrap();
    let geometry = checked.keccak_link_geometry().unwrap();
    let mut router =
        read_router::<_, RecordedTranscript>(&checked, &header, Some(&common), &geometry).unwrap();
    let scalars = router.read_cycles(&checked).unwrap().bigint_values.unwrap();
    assert!(scalars.lane.is_zero());
    assert_eq!(scalars.owned_tag, Some(F128::zero()));
    assert!(!BigintCycleValues::sends_scalar_cells(checked.families()));
    let outputs = wire::ranges(&items, "router.cycles", "output").collect::<Vec<_>>();
    let at = outputs[outputs.len() - scalars.coverage.len()].start;
    assert_eq!(
        wire::values(proof, at..outputs.last().unwrap().end),
        scalars.coverage
    );
    for (lane, tag) in [(F128::one(), F128::zero()), (F128::zero(), F128::one())] {
        let fields = scalars
            .pushed
            .iter()
            .copied()
            .chain(scalars.inc)
            .chain([lane, tag])
            .chain(scalars.coverage.iter().copied())
            .collect::<Vec<_>>();
        assert!(matches!(
            BigintCycleValues::from_fields(&fields, checked.families()),
            Err(ProofDecodeError::ProofShape)
        ));
        let mut changed = proof.clone();
        drop(
            changed.splice(
                at..at,
                [lane, tag]
                    .into_iter()
                    .flat_map(|v| v.to_raw().to_le_bytes()),
            ),
        );
        assert!(check(&changed).is_err());
    }
}

// keep: (d) the registered mask-63 reader rejects the retired committed opening tag
#[test]
fn scoped_xbigint_rejects_reinserted_committed_opening_tag() {
    let row = scoped_row();
    let flavour = BigintFlavour::from_slot(0, false).unwrap();
    let fixture = Fixture::trace(&row, u64::MAX, |memory| {
        repeated_program(memory, flavour, 1)
    });
    let key = fixture.preprocessing.verifier();
    let (chunks, common) = fixture.prove();
    let [proved] = chunks.as_slice() else {
        panic!("expected one Single proof");
    };
    let statement = &proved.chunk.statement;
    let proof = &proved.chunk.proof;
    let read = |bytes: &[u8]| {
        verify(VerifyRequest::chunk_bytes(
            key,
            statement,
            bytes,
            Chunk(Some(&common)),
        ))
        .map(drop)
    };
    let reads = ProofReads::capture(|| read(proof)).unwrap();
    let start = reads.section_start(ReadSection::MainOpening).unwrap();
    for tag in [0, 1] {
        let mut changed = proof.clone();
        changed.insert(start, tag);
        assert!(
            read(&changed).is_err(),
            "accepted retired opening tag {tag}"
        );
    }
}

/// The index of the first sent `reduce.ports` field that reads port 0's base pointer, from the
/// verifier's own grouping of the fixture's one occupied family. Grouping is structural, so zero
/// points suffice.
fn first_base_field(checked: &CheckedInputs<'_, WhirBits>, sent: usize) -> usize {
    let [geometry] = checked.port_families().families() else {
        panic!("expected one occupied port family");
    };
    assert_eq!(geometry.kind().unwrap(), MemoryFamily::Bigint);
    let family = &geometry.family;
    let zeros = |len| vec![F128::zero(); len];
    let points = PortPoints {
        a_ram: zeros(family.ram.log_K_ram()),
        r_bit: zeros(6),
        r_4: zeros(family.cycle.bits()),
        r_5: zeros(family.cycle.bits()),
        r_3: Some(zeros(family.cycle.bits())),
        straddle: None,
    };
    let reads = PortReads::compile(family, &points, &zeros(family.lane_bits()), None).unwrap();
    let fields = family.fields(&reads).unwrap();
    assert_eq!(fields.len(), sent);
    fields
        .iter()
        .position(|group| {
            group[0].pointer() == Some(Pointer::Base(0))
                && !matches!(group[0], Functional::Padding { .. })
        })
        .unwrap()
}

type Verdicts = (Result<(), BinaryJoltVerifierError>, Result<(), JoinError>);

/// Requires the direct and flat verifiers to refuse a forgery with the expected error.
fn refuses(field: &str, (direct, flat): Verdicts, expected: fn(&BinaryJoltVerifierError) -> bool) {
    match direct {
        Err(error) if expected(&error) => {}
        other => panic!("{field} forgery: direct verifier returned {other:?}"),
    }
    match flat {
        Err(JoinError::Chunk { chunk: 0, source }) if expected(&source) => {}
        other => panic!("{field} forgery: flat verifier returned {other:?}"),
    }
}

fn stage_failure(
    error: &BinaryJoltVerifierError,
    expected_stage: &str,
    reason_matches: impl FnOnce(&str) -> bool,
) -> bool {
    matches!(
        error,
        BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed { stage, reason })
            if stage == expected_stage && reason_matches(reason)
    )
}
