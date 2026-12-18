//! Families 2, 4 and 5: the small test programs of the prover's test support
//! (`crates/binary-jolt-prover/tests/support/mod.rs`, compiled here read-only through
//! `#[path]`), as public programs, proved under `TransparentBits` at each trace exponent. Family
//! 2 also records Rust's image evaluation of each admitted program at a few points.

#![expect(non_snake_case, reason = "protocol dimensions follow Rust's notation")]

#[expect(
    dead_code,
    reason = "the prover's test support serves its whole suite; the generator uses its programs"
)]
#[path = "../../../../../crates/binary-jolt-prover/tests/support/mod.rs"]
pub mod support;

use binary_jolt_arith::{Bytecode, BytecodeColumn, Configuration, KindSelector};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::prover::{prove_with_transcript, wire_log, ProverPreprocessing};
use binary_jolt_transcript::{inspect_prover_lane, schedule::Item};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::points::PointsError;
use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::{
    inspect,
    stream::{ProofReads, ReadSection},
};
use binary_jolt_verifier::public::ram_init::evaluate_words;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::{preamble, RecordedTranscript};
use binary_jolt_verifier::verifier::{
    replay_bytes, verify, ByteAdmission, Bytes, Single, VerifyRequest,
};
use jolt_field::F128;
use jolt_transcript::TranscriptEvent;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};
use std::ops::Range;

use crate::wide_ram::LOG_T;
use crate::{element, hex, state};
use support::{Program, PROGRAMS};

/// Trace exponents of the five programs in the standard suite.
const LOG_TS: [u8; 3] = [6, 8, 10];

/// The proof section containing the round messages and the three claimed outputs.
const TAMPERED_SECTION: &str = "spartan.outer";

/// The seed of the image evaluation points.
const IMAGE_SEED: u64 = 0x13a9e;

/// The image evaluation points of a program whose RAM point has `log_K_ram` coordinates: two
/// full points, then an address point of two coordinates, fewer than the three bits the largest
/// image index of every program needs, and a bit point of five coordinates.
fn image_points(rng: &mut StdRng, log_K_ram: usize) -> Vec<(Vec<F128>, Vec<F128>)> {
    let mut point = |len: usize| {
        (0..len)
            .map(|_| F128::from_raw(rng.gen()))
            .collect::<Vec<_>>()
    };
    vec![
        (point(log_K_ram), point(6)),
        (point(log_K_ram), point(6)),
        (point(2), point(6)),
        (point(log_K_ram), point(5)),
    ]
}

/// Rust's outcome of an image evaluation: the value, or the dimension or index error.
fn image_outcome(result: Result<F128, PointsError>) -> Value {
    match result {
        Ok(value) => json!({ "value": element(value) }),
        Err(PointsError::Dimension { expected, actual }) => {
            json!({ "error": "Dimension", "expected": expected, "actual": actual })
        }
        Err(PointsError::Index { index, variables }) => {
            json!({ "error": "Index", "index": index, "variables": variables })
        }
        Err(error) => panic!("unexpected image evaluation error {error:?}"),
    }
}

/// A one-bit mask at `index`, or zero.
fn bit(index: Option<usize>) -> u64 {
    index.map_or(0, |i| 1 << i)
}

/// The bytecode rows in the Lean form (`BytecodeRows`, `Verifier/Types.lean`). The immediate,
/// target, variant selector and register masks are Rust's own columns
/// (`BytecodeRow::column_for` under `Configuration::RV64I`), which are zero on an invalid row.
/// The kind masks have bit `s` for each kind digit `s` of `Configuration::kind_digit`, and
/// `flags` holds `Branch`, `Store` and `Valid` in bits 0, 1 and 2.
pub fn rows(bytecode: &Bytecode) -> Value {
    let configuration = Configuration::RV64I;
    let mut fields: [Vec<u64>; 10] = Default::default();
    for row in bytecode.rows() {
        let column = |column| row.column_for(column, configuration);
        let digit = |selector| {
            row.variant
                .and_then(|variant| configuration.kind_digit(variant, selector))
        };
        let flags = u64::from(digit(KindSelector::Branch).is_some())
            | u64::from(digit(KindSelector::Store).is_some()) << 1
            | column(BytecodeColumn::Valid) << 2;
        let values = [
            column(BytecodeColumn::Imm),
            column(BytecodeColumn::PCPlusImm),
            column(BytecodeColumn::Variant),
            bit(digit(KindSelector::Shift)),
            bit(digit(KindSelector::Access)),
            bit(digit(KindSelector::Key)),
            column(BytecodeColumn::Rs1Ra),
            column(BytecodeColumn::Rs2Ra),
            column(BytecodeColumn::RdWa),
            flags,
        ];
        for (field, value) in fields.iter_mut().zip(values) {
            field.push(value);
        }
    }
    let names = [
        "imm",
        "pc_imm",
        "variant",
        "shift_kind",
        "access_kind",
        "key_kind",
        "rs1_ra",
        "rs2_ra",
        "rd_wa",
        "flags",
    ];
    Value::Object(
        names
            .iter()
            .zip(fields)
            .map(|(name, field)| (name.to_string(), json!(field)))
            .collect(),
    )
}

/// The program, statement and header of a public run: what admission reads.
fn admitted_inputs(
    statement: &Statement,
    preprocessing: &ProverPreprocessing<TransparentBits>,
    log_K_ram: usize,
    final_pc: u64,
) -> Value {
    let bytecode = preprocessing.bytecode();
    assert_eq!(
        bytecode.rows().len(),
        1 << bytecode.log_K(),
        "the rows fill the exponent"
    );
    let program = preprocessing
        .verifier()
        .program()
        .public()
        .expect("a public program");
    let m = &statement.device.memory_layout;
    let words = [
        m.program_size,
        m.max_trusted_advice_size,
        m.trusted_advice_start,
        m.trusted_advice_end,
        m.max_untrusted_advice_size,
        m.untrusted_advice_start,
        m.untrusted_advice_end,
        m.max_input_size,
        m.max_output_size,
        m.input_start,
        m.input_end,
        m.output_start,
        m.output_end,
        m.stack_size,
        m.stack_end,
        m.heap_size,
        m.heap_end,
        m.io_end,
    ];
    json!({
        "program": {
            "log_K_bytecode": bytecode.log_K(),
            "pc_base": bytecode.pc_base(),
            "lowest_address": m.get_lowest_address(),
            "rows": rows(bytecode),
            "image": program.image().iter().map(|&(i, v)| json!([i, v])).collect::<Vec<_>>(),
            "packed_rows": program.rows().iter().map(|row| json!(row)).collect::<Vec<_>>(),
            "digest": hex(program.digest()),
        },
        "statement": {
            "memory_layout": words,
            "entry_pc": program.metadata().entry_pc,
            "inputs": hex(&statement.device.inputs),
            "outputs": hex(&statement.device.outputs),
            "panic": statement.device.panic,
        },
        "header": { "log_K_ram": log_K_ram, "final_pc": final_pc },
    })
}

fn event(event: &TranscriptEvent<F128>) -> Value {
    match event {
        TranscriptEvent::Absorb(bytes) => json!(format!("a {}", hex(bytes))),
        TranscriptEvent::Squeeze(len) => json!(format!("s {len}")),
        TranscriptEvent::Challenges(values) => json!(format!(
            "c {}",
            values
                .iter()
                .map(|v| element(*v))
                .collect::<Vec<_>>()
                .join(" ")
        )),
    }
}

pub fn request<'a, S: BitsCommitmentScheme>(
    pp: &'a VerifierPreprocessing<S>,
    statement: &'a Statement,
    bytes: &'a [u8],
) -> VerifyRequest<S, Bytes<'a, S>, Single> {
    VerifyRequest::bytes(
        pp,
        statement,
        bytes,
        ByteAdmission::Execution,
        Single::default(),
    )
}

pub fn verified_reads<S: BitsCommitmentScheme>(
    pp: &VerifierPreprocessing<S>,
    statement: &Statement,
    bytes: &[u8],
) -> ProofReads {
    let reads = ProofReads::capture(|| verify(request(pp, statement, bytes)))
        .expect("the emitted proof verifies");
    reads
        .replay(bytes, || Ok(inspect(bytes, pp, statement)?.body_offset()))
        .expect("the checked reads consume the entire proof");
    reads
}

// Keep the fixture section names while grouping adjacent writes from the execution stream.
fn sections(items: Vec<Item>, len: usize) -> Vec<(&'static str, Range<usize>)> {
    let mut sections: Vec<(&str, Range<usize>)> = Vec::new();
    let mut at = 0;
    for item in items {
        assert_eq!(item.range.start, at);
        at = item.range.end;
        let name = match item.label {
            "proof.header" => "header",
            "trace.commitment" => "bits_commitment",
            "spartan.f2" => "front_end_nonces",
            "trace.rows" => "opening",
            label => label,
        };
        if let Some((_, span)) = sections.last_mut().filter(|(label, _)| *label == name) {
            span.end = at;
        } else {
            sections.push((name, item.range));
        }
    }
    assert_eq!(at, len);
    sections
}

/// One program at every trace exponent: its family 2 record and its families 4 and 5 runs. The
/// image evaluation points come from `IMAGE_SEED + position`. Cost: per exponent t, one proof of
/// 2^t cycles, verification and replay of its bytes, and verification of the tampered proof.
fn program_runs(program: Program, position: u64) -> (Value, Value) {
    let mut inputs = None;
    let mut initialized = Vec::new();
    let mut image_evals: Option<Value> = None;
    let mut runs = Vec::new();
    let panics = matches!(program, Program::CountingLoopPanics);
    let exponents = if panics {
        std::slice::from_ref(&LOG_T)
    } else {
        &LOG_TS[..]
    };
    for &log_T in exponents {
        let (statement, preprocessing, witness) = if panics {
            crate::wide_ram::fixture()
        } else {
            support::program_fixture_in(program, log_T, ProgramMode::Public)
        };
        let log_K_ram = witness.layout().log_K_ram();
        let final_pc = witness.final_pc();
        let current = admitted_inputs(&statement, &preprocessing, log_K_ram, final_pc);
        match &inputs {
            Some(first) => assert_eq!(first, &current, "the inputs do not depend on log_T"),
            None => inputs = Some(current),
        }
        // Family 2: the state after the session id and the statement instance.
        let checked = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            witness.trace_exponent().expect("the trace exponent"),
            log_K_ram as u8,
            final_pc,
        )
        .expect("the statement admits");
        // Rust's public image evaluation in `memory.value`
        // (`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`).
        let image = preprocessing
            .verifier()
            .program()
            .public()
            .expect("a public program")
            .image();
        assert!(
            image.last().is_some_and(|&(index, _)| index >= 1 << 2),
            "the two-coordinate address point is too short for the image"
        );
        let mut rng = StdRng::seed_from_u64(IMAGE_SEED + position);
        let evals = Value::Array(
            image_points(&mut rng, log_K_ram)
                .into_iter()
                .map(|(a_ram, r_bit)| {
                    json!({
                        "a_ram": a_ram.iter().copied().map(element).collect::<Vec<_>>(),
                        "r_bit": r_bit.iter().copied().map(element).collect::<Vec<_>>(),
                        "rust": image_outcome(evaluate_words(&checked, image, &a_ram, &r_bit)),
                    })
                })
                .collect(),
        );
        match &image_evals {
            Some(first) => assert_eq!(
                first, &evals,
                "the image evaluations do not depend on log_T"
            ),
            None => image_evals = Some(evals),
        }
        let initial = preamble::<TransparentBits, RecordedTranscript>(&checked, 1)
            .expect("the preamble encodes");
        initialized.push(json!({
            "log_T": log_T,
            "state": state(&inspect_prover_lane(initial.inner())),
            "initialization_bytes": initial.initialization_bytes().expect("native session"),
        }));
        // Family 4: the whole run.
        let (result, logs) = wire_log::capture(|| {
            prove_with_transcript::<TransparentBits, RecordedTranscript>(
                &preprocessing,
                &statement,
                &witness,
                &BinaryJoltBackend::optimized(),
            )
        });
        let (bytes, recorded) = result.expect("the program proves");
        let [items] = logs.try_into().expect("one proof");
        let sections = sections(items, bytes.len());
        let pp = preprocessing.verifier();
        let reads = verified_reads(pp, &statement, &bytes);
        let replayed =
            replay_bytes::<RecordedTranscript, _>(request(pp, &statement, &bytes)).unwrap();
        assert_eq!(replayed.events(), recorded.events());
        let section = |name: &str| {
            sections
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, range)| range.clone())
                .expect("the section exists")
        };
        let events = recorded.events();
        // The live prover's state, not a replay of the recorded events.
        let final_state = inspect_prover_lane(recorded.inner());
        // Family 5: the trace table is the opening's tail, and its digest is the commitment.
        let table: Vec<u8> = witness
            .bits()
            .iter()
            .flat_map(|row| row.iter().flat_map(|word| word.to_le_bytes()))
            .collect();
        let opening = section("opening");
        assert_eq!(
            reads.section_start(ReadSection::MainOpening),
            Some(opening.start)
        );
        assert_eq!(&bytes[opening.clone()], &table[..]);
        let commitment = section("bits_commitment");
        assert_eq!(
            reads.section_start(ReadSection::Body),
            Some(commitment.start)
        );
        let digest = &bytes[commitment];
        assert_eq!(digest.len(), 32);
        assert_eq!(
            events.first(),
            Some(&TranscriptEvent::Absorb(digest.to_vec())),
            "the commitment is the first absorb"
        );
        // The final 16 bytes of spartan.outer encode cz.
        let outer = section(TAMPERED_SECTION);
        let offset = if panics { outer.end - 16 } else { outer.start };
        let mut tampered = bytes.clone();
        tampered[offset] ^= 1;
        let error =
            verify(request(pp, &statement, &tampered)).expect_err("a tampered proof verified");
        let verdict = format!("verify: {error:?}");
        runs.push(json!({
            "log_T": log_T,
            "proof": hex(&bytes),
            "sections": sections
                .iter()
                .map(|(name, range)| json!([name, range.start, range.end]))
                .collect::<Vec<_>>(),
            "events": events.iter().map(event).collect::<Vec<_>>(),
            "final_state": state(&final_state),
            "trace_table": {
                "start": opening.start,
                "end": opening.end,
                "digest": hex(digest),
            },
            "tampered": {
                "section": TAMPERED_SECTION,
                "offset": offset,
                "xor": 1,
                "rust": verdict,
            },
        }));
    }
    let mut record = inputs.expect("at least one exponent");
    record["name"] = json!(program.name());
    record["initialized"] = Value::Array(initialized);
    record["image_evals"] = image_evals.expect("at least one exponent");
    let runs = json!({ "program": program.name(), "runs": runs });
    (record, runs)
}

/// The fixture files of families 2, 4 and 5: `initialized.json`, and one `runs/<program>.json`
/// per program. Cost: one `program_runs` per program.
pub fn files() -> Vec<(String, &'static str, Value)> {
    let source = "the public programs of support::PROGRAMS \
                  (crates/binary-jolt-prover/tests/support/mod.rs)";
    let mut programs = Vec::new();
    let mut files = Vec::new();
    for (position, program) in PROGRAMS.into_iter().enumerate() {
        let (record, runs) = program_runs(program, position as u64);
        programs.push(record);
        let runs_source = format!(
            "{source}; support::program_fixture_in(program, log_T, ProgramMode::Public), \
             prove_with_transcript::<TransparentBits, RecordedTranscript> with \
             BinaryJoltBackend's CPU kernels, wire_log::capture, \
             ScriptedTranscript::events, and the final state from inspect_prover_lane of the \
             live RecordedTranscript::inner; the trace table is the tail of the \
             opening section and its digest is the bits commitment; the tampered proof \
             flips the first byte of {TAMPERED_SECTION} and records Rust's \
             verify error"
        );
        let mut runs = runs;
        runs["source"] = json!(runs_source);
        files.push((
            format!("runs/{}.json", program.name()),
            "whole runs and trace digests",
            runs,
        ));
    }
    let program = Program::CountingLoopPanics;
    let (record, mut runs) = program_runs(program, PROGRAMS.len() as u64);
    runs["record"] = record;
    runs["source"] = json!(
        "crates/binary-jolt-prover/src/test_programs.rs::Program::CountingLoopPanics with \
         an enlarged heap, proved and verified like the other public runs. The tamper flips \
         the low byte of cz and records the Rust verifier's error."
    );
    files.push((
        format!("runs/{}.json", program.name()),
        "whole runs and trace digests",
        runs,
    ));
    let initialized = json!({
        "source": format!(
            "{source}; support::program_fixture_in(program, log_T, ProgramMode::Public); \
             the rows from Bytecode::rows, with BytecodeRow::column_for and \
             Configuration::kind_digit under Configuration::RV64I; packed_rows is \
             PublicProgram::rows, the [u64; 4] BitsRow of each row; the state is inspect_prover_lane of RecordedTranscript::inner \
             after preamble(checked, 1), and initialization_bytes is \
             ScriptedTranscript::initialization_bytes; image_evals is \
             public::ram_init::evaluate_words(checked, program.image(), a_ram, r_bit), as \
             memory.value calls it, at the points of image_points from StdRng seeded with \
             IMAGE_SEED plus the program's position, the same at every log_T"
        ),
        "programs": programs,
    });
    files.insert(
        0,
        (
            "initialized.json".to_string(),
            "initialized states",
            initialized,
        ),
    );
    files
}
