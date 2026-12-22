//! Frozen proof and transcript encodings of the transparent counting loop.

use super::framing::proof_decode_error;
use crate::{
    support::{self, asm, Program, RecordedTranscriptExt},
    wire,
};
use binary_jolt_arith::{Configuration, TraceExponentError};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{
        transparent::{TransparentBits, TransparentOpening},
        BitsCommitmentProver,
    },
    prover::{prove, ProverPreprocessing},
};
use binary_jolt_transcript::{ScriptedLaneInspection, StockKeccakInspection};
use binary_jolt_verifier::{
    admission::descriptor::envelope::REGISTERED_PREFIX_BYTES,
    commitment::{squeeze_bytes, BitsGeometry, StaticGeometry},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, RecordBlock},
    hash_suite::HashSuite,
    proof::{
        inspect,
        stream::{ProofReads, ReadSection, Stream},
    },
    statement::{CheckedInputs, Statement},
    transcript::{preamble, recorded_fixture, Identity, ProgramMode, RecordedTranscript},
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::params::TraceOpening,
};
use jolt_field::{CanonicalBytes, F128};
use jolt_transcript::FieldTranscript;
use serde_json::Value;
use sha3::{Digest, Sha3_256};

fn unhex(hex: &str) -> Vec<u8> {
    hex.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|digits| u8::from_str_radix(std::str::from_utf8(digits).unwrap(), 16).unwrap())
        .collect()
}

fn digest_vectors() -> Value {
    serde_json::from_str(include_str!("../../vectors/digest_vectors.json")).unwrap()
}

// keep: (d) the preamble and commitment absorb independently recorded native bytes
#[test]
fn counting_loop_preamble_has_independent_native_bytes_and_commit_state() {
    let (statement, preprocessing, witness) = support::counting_loop();
    assert_eq!(
        support::counting_loop_facts().last().unwrap().next_pc,
        0x8000_0018
    );
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        witness.trace_exponent().unwrap(),
        5,
        witness.final_pc(),
    )
    .unwrap();
    let set = TransparentBits::transcript_parameter_set(&());
    let mut transcript: RecordedTranscript = preamble(&checked, set).unwrap();
    let vectors = digest_vectors();
    let expected = &vectors["sha3"];
    assert_eq!(transcript.challenge_count(), 0);
    let key = preprocessing.verifier().key().unwrap();
    assert_eq!(
        key.program_digest().as_slice(),
        unhex(expected["program_digest"].as_str().unwrap())
    );
    assert_eq!(
        key.digest().as_slice(),
        unhex(expected["key_digest"].as_str().unwrap())
    );
    let native = unhex(expected["transcript"]["preamble"].as_str().unwrap());
    let session =
        Identity::new(Configuration::RV64I, ProgramMode::Committed, set).session_id(false);
    let mut independent = StockKeccakInspection::new(&session);
    independent.absorb(&native);
    assert_eq!(transcript.state(), independent.inspect());
    let packed_prefix: [[u64; 4]; 10] = [
        [0x0000_0000_8000_0000, 0x0000_0000_0000_0000, 0, 0],
        [0x0000_0000_ffff_fff8, 0x0001_0000_0000_0000, 0, 0],
        [0x0000_0000_0000_0000, 0x0002_0000_0000_0000, 0, 0],
        [0x0000_0000_0000_0003, 0x0004_0000_0000_0000, 0, 0],
        [0x0000_0000_0000_0001, 0x0008_0000_0000_0000, 0, 0],
        [0x0000_0000_0000_0000, 0x0010_0000_0001_0005, 0, 0],
        [0x0000_0000_0000_0003, 0x0008_0000_0000_0000, 0, 0],
        [0x0000_0000_0000_0000, 0x0010_0000_0001_0001, 0, 0],
        [0x0000_0000_0000_0001, 0x0008_0000_0000_0000, 0, 0],
        [0x0000_0000_0000_0000, 0x0010_0000_0000_0000, 0, 0],
    ];
    assert_eq!(&witness.bits()[..10], &packed_prefix);
    assert!(witness.bits()[10..]
        .iter()
        .all(|row| *row == [0, 1 << 53, 0, 0]));
    let (commitment, _) = TransparentBits::commit(
        &(),
        HashSuite::Sha3_256,
        &Default::default(),
        BitsGeometry { log_rows: 6 },
        TraceOpening::Public,
        witness.bits(),
        &mut transcript,
    )
    .unwrap();
    let digest = unhex(expected["trace_commitment"].as_str().unwrap());
    assert_eq!(commitment.0.as_slice(), digest);
    independent.absorb(&digest);
    assert_eq!(transcript.state(), independent.inspect());
    let mut successor = [0u8; 32];
    independent.squeeze(&mut successor);
    assert_eq!(
        transcript.into_inner().verifier_message::<[u8; 32]>(),
        successor
    );
}

fn check_malformed(
    bytes: &[u8],
    reads: &ProofReads,
    preprocessing: &ProverPreprocessing<TransparentBits>,
    statement: &Statement,
) {
    let verifier = preprocessing.verifier();
    let header = inspect(bytes, verifier, statement).unwrap();
    let start = header.body_offset();
    let decode = |bytes: &[u8]| {
        proof_decode_error(reads.replay(bytes, || {
            Ok(inspect(bytes, verifier, statement)?.body_offset())
        }))
    };
    decode(bytes).unwrap();
    for end in 0..bytes.len() {
        let result = if end < start {
            decode(&bytes[..end])
        } else {
            proof_decode_error(reads.replay(&bytes[..end], || Ok(start)))
        };
        assert_eq!(result, Err(ProofDecodeError::Truncated), "cut at {end}");
    }
    let mut changed = bytes.to_vec();
    changed.push(0);
    assert!(matches!(reads.replay(&changed, || Ok(start)),
        Err(BinaryJoltVerifierError::Wire {at,error:ProofDecodeError::TrailingBytes}) if at == bytes.len()));
    let cap = usize::try_from(header.byte_bound()).unwrap();
    changed.resize(cap + 1, 0);
    assert_eq!(decode(&changed), Err(ProofDecodeError::Length));
    for magic in [0, 1, 2, 3] {
        changed = bytes.to_vec();
        changed[0] = magic;
        assert_eq!(decode(&changed), Err(FormatError::WrongMagic.into()));
    }
    let padding = REGISTERED_PREFIX_BYTES + 2 + RecordBlock::All.encoded_len(header.records()) + 8;
    for at in padding..start {
        changed = bytes.to_vec();
        changed[at] = 1;
        assert_eq!(decode(&changed), Err(ProofDecodeError::ProofShape));
    }
    changed = bytes.to_vec();
    changed[REGISTERED_PREFIX_BYTES] = 32;
    assert_eq!(
        decode(&changed),
        Err(ProofDecodeError::TraceExponentTooLarge(
            TraceExponentError { log_t: 32 }
        ))
    );
    for (t, a) in [(0, 5), (6, 4), (6, 62)] {
        changed = bytes.to_vec();
        changed[REGISTERED_PREFIX_BYTES] = t;
        changed[REGISTERED_PREFIX_BYTES + 1] = a;
        assert_eq!(decode(&changed), Err(ProofDecodeError::Dimensions));
    }
    let (at, bits) = reads.nonce_offsets().next().unwrap();
    for end in at..at + 8 {
        assert!(matches!(reads.replay(&bytes[..end], || Ok(start)),
            Err(BinaryJoltVerifierError::Wire { at: offset, error: ProofDecodeError::Truncated }) if offset == at));
    }
    for word in [bits.nonce_bound(), 1_u64 << 32, u64::MAX] {
        changed = bytes.to_vec();
        changed[at..at + 8].copy_from_slice(&word.to_le_bytes());
        assert!(matches!(reads.replay(&changed, || Ok(start)),
            Err(BinaryJoltVerifierError::Wire {at:offset,error:ProofDecodeError::ProofShape}) if offset == at));
    }
    changed[at..at + 8].copy_from_slice(&(bits.nonce_bound() - 1).to_le_bytes());
    decode(&changed).unwrap();
    drop(changed.drain(at..at + 8));
    assert!(decode(&changed).is_err());
    changed = bytes.to_vec();
    drop(changed.splice(start..start, [0; 8]));
    assert!(decode(&changed).is_err());
}

// keep: (d) wide challenges concatenate consecutive scalar draws
#[test]
fn larger_challenge_bytes_use_only_consecutive_scalar_draws() {
    for len in [0_usize, 1, 16, 24, 32, 33] {
        let mut expected = recorded_fixture(b"challenge-byte-fixture");
        let mut literal = Vec::new();
        for _ in 0..len.div_ceil(16) {
            let mut encoding = [0; 16];
            expected.challenge().unwrap().to_bytes_le(&mut encoding);
            literal.extend_from_slice(&encoding);
        }
        literal.truncate(len);
        let mut actual = recorded_fixture(b"challenge-byte-fixture");
        let mut output = vec![0; len];
        squeeze_bytes(&mut actual, &mut output).unwrap();
        assert_eq!(output, literal);
        assert_eq!(actual.challenge_count(), len.div_ceil(16));
        assert_eq!(actual.state(), expected.state());
    }
}

// keep: (d) the counting-loop proof has the frozen bytes, (e) and every malformed envelope has its typed error
#[test]
fn counting_loop_proof_has_the_frozen_encoding_and_rejects_malformed_envelopes() {
    let (statement, preprocessing, witness) = support::counting_loop();
    assert_eq!(statement.device.inputs, [0x12, 0x34]);
    let proof = prove::<TransparentBits>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    assert_eq!(proof, include_bytes!("../../vectors/wire-sha3.bin"));
    let vectors = digest_vectors();
    let expected = &vectors["sha3"];
    assert_eq!(
        proof.len() as u64,
        expected["wire_length"].as_u64().unwrap()
    );
    assert_eq!(
        Sha3_256::digest(&proof).as_slice(),
        unhex(expected["wire_sha3_256"].as_str().unwrap())
    );
    let verifier = preprocessing.verifier();
    let reads = wire::check(&proof, verifier, &statement);
    let header = inspect(&proof, verifier, &statement).unwrap();
    assert_eq!(
        usize::from(header.log_K_ram()),
        witness.layout().log_K_ram()
    );
    assert_eq!(header.final_pc(), witness.final_pc());
    let opening = reads.section_start(ReadSection::MainOpening).unwrap();
    let mut stream = Stream::new(&proof[opening..], opening);
    let rows = TransparentOpening::read_stream(&mut stream, BitsGeometry { log_rows: 6 }).unwrap();
    assert_eq!(rows.0.as_ref(), witness.bits().as_ref());
    stream.finish().unwrap();
    assert_eq!(proof[8], 2);
    super::framing_faults(&proof, header.byte_bound(), |bytes| {
        verify(VerifyRequest::bytes(
            verifier,
            &statement,
            bytes,
            ByteAdmission::Execution,
            Single::default(),
        ))
    });
    check_malformed(&proof, &reads, &preprocessing, &statement);
}

// keep: (d) reader round offsets and ordered field spans match all eight writer batches
#[test]
fn extended_counting_loop_preserves_seeded_field_order() {
    let mut words = Program::CountingLoop.words();
    let _ = words.splice(6..6, [asm::addi(0, 0, 0); 2]);
    let (statement, preprocessing, witness, _) =
        support::program_words_fixture_with_facts::<TransparentBits>(
            Program::CountingLoop,
            6,
            words,
            3,
            ProgramMode::Committed,
            Configuration::RV64I,
        );
    let backend = BinaryJoltBackend::optimized();
    let (mut bytes, items) =
        wire::capture(|| prove(&preprocessing, &statement, &witness, &backend).unwrap());
    let reads = wire::check(&bytes, preprocessing.verifier(), &statement);
    let header = inspect(&bytes, preprocessing.verifier(), &statement).unwrap();
    assert_eq!(header.final_pc(), 0x8000_0020);
    assert_eq!(header.log_K_ram(), 5);
    assert_eq!(header.log_T().get(), 6);
    let opening = reads.section_start(ReadSection::MainOpening).unwrap();
    let body = header.body_offset();
    bytes[body..body + 32].fill(0xa5);
    let mut starts = reads.round_offsets();
    let mut seed = 1_u128;
    for (label, rounds, degree, values) in [
        ("spartan.outer", 12, 3, 3),
        ("router.slots", 17, 2, 5),
        ("router.cycles", 6, 5, 18),
        ("memory.read", 11, 3, 7),
        ("memory.image", 3, 2, 256),
        ("memory.value", 6, 4, 4),
        ("memory.bytecode", 4, 2, 257),
        ("reduce.cycles", 6, 3, 256),
    ] {
        let mut round = 0;
        let mut outputs = 0;
        for item in items.iter().filter(|item| item.label == label) {
            match item.kind {
                "nonce" => continue,
                "fields" => {
                    assert_eq!(
                        starts.next(),
                        Some(item.range.start),
                        "{label} round {round}"
                    );
                    assert_eq!(item.range.len(), 16 * degree, "{label} round {round}");
                    round += 1;
                }
                "input" => assert_eq!((label, seed), ("memory.image", 167)),
                "output" => outputs += 1,
                kind => panic!("unexpected {label} payload {kind}"),
            }
            let (fields, tail) = bytes[item.range.clone()].as_chunks_mut::<16>();
            assert_eq!(tail.len(), 0, "{label} {}", item.kind);
            for (index, field) in fields.iter_mut().enumerate() {
                let value = if item.kind == "fields" && round % 2 == 1 && index != 0 {
                    0
                } else {
                    seed
                };
                field.copy_from_slice(&value.to_le_bytes());
                seed += 1;
            }
        }
        assert_eq!((round, outputs), (rounds, values), "{label}");
    }
    assert_eq!(starts.next(), None);
    assert_eq!(seed, 997);
    for (i, word) in bytes[opening..]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .enumerate()
    {
        word.copy_from_slice(&(i as u64 * 0x0101).to_le_bytes());
    }
    let mut stream = inspect(&bytes, preprocessing.verifier(), &statement)
        .unwrap()
        .stream();
    assert_eq!(stream.digest().unwrap(), [0xa5; 32]);
    let mut rounds = reads.round_offsets();
    for expected in [[1, 0, 0], [4, 5, 6]] {
        let at = rounds.next().unwrap();
        assert_eq!(
            Stream::new(&bytes[at..], at).values::<3>().unwrap(),
            expected.map(F128::from_raw)
        );
    }
    let fields: Vec<_> = reads
        .field_spans()
        .flat_map(|range| {
            Stream::new(&bytes[range.clone()], range.start)
                .vector(range.len() / 16)
                .unwrap()
        })
        .collect();
    let expected: Vec<_> = [
        37..40,
        74..79,
        109..127,
        160..168,
        174..430,
        454..458,
        466..723,
        741..997,
    ]
    .into_iter()
    .flatten()
    .map(F128::from_raw)
    .collect();
    assert_eq!(fields, expected);
    let mut stream = Stream::new(&bytes[opening..], opening);
    let rows = TransparentOpening::read_stream(&mut stream, BitsGeometry { log_rows: 6 }).unwrap();
    assert_eq!(
        rows.0.iter().flatten().copied().collect::<Vec<_>>(),
        (0..256_u64).map(|i| i * 0x0101).collect::<Vec<_>>()
    );
    stream.finish().unwrap();
    assert!(StaticGeometry::new(28, 3).is_ok());
    for b in [0, 29] {
        assert!(StaticGeometry::new(b, 3).is_err());
    }
    check_malformed(&bytes, &reads, &preprocessing, &statement);
}
