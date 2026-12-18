//! Generate the SHA3-256 counting-loop wire fixtures.
//! Run on Linux with `cargo run -p binary-jolt-prover --features test-utils
//! --example generate_digest_fixture -- <output-dir>`. Check the independent
//! digest manifest before committing the outputs. Pass `--keys-only` after
//! the output directory to emit key vectors alone.

#[expect(
    dead_code,
    reason = "the generator uses the shared counting-loop fixture"
)]
#[path = "../tests/support/mod.rs"]
mod support;
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_isa::{decode_instruction, Profile, INSTRUCTION_BYTES};
use binary_jolt_planner::catalogue::write_changed;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    commitment::BitsCommitmentProver,
    key::{derive_program_key, ProgramSource},
    prover::prove_with_transcript,
};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{admission::Admission, hash_suite::HashSuite, program::ProgramMode};
use binary_jolt_verifier::{
    key::ProgramKey,
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use common::constants::RAM_START_ADDRESS;
use jolt_field::CanonicalBytes;
use jolt_transcript::TranscriptEvent;
use serde_json::{json, Value};
use std::{error::Error, fmt::Write, path::PathBuf};
use support::{RecordedTranscript, RecordedTranscriptExt};

#[cfg(not(test))]
fn main() -> Result<(), Box<dyn Error>> {
    let directory = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("provide an output directory")?,
    );
    generate(
        directory,
        std::env::args().nth(2).as_deref() == Some("--keys-only"),
    )
}

pub fn generate(directory: PathBuf, keys_only: bool) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(&directory)?;
    let _ = write_changed(
        directory.join("key-vectors-sha3.json"),
        serde_json::to_vec_pretty(&key_vectors()?)?,
    )?;
    if keys_only {
        return Ok(());
    }
    let (statement, preprocessing, witness) = support::counting_loop();
    if preprocessing.verifier().hash_suite() != HashSuite::Sha3_256 {
        return Err("fixtures require SHA3-256 digests".into());
    }
    let (proof, transcript) = prove_with_transcript::<TransparentBits, RecordedTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )?;
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))?;
    let key = preprocessing
        .verifier()
        .key()
        .ok_or("committed key missing")?;
    let events: Vec<_> = transcript
        .events()
        .iter()
        .map(|event| match event {
            TranscriptEvent::Absorb(bytes) => json!(["absorb", bytes]),
            TranscriptEvent::Squeeze(len) => json!(["squeeze", len]),
            TranscriptEvent::Challenges(fields) => json!([
                "challenges",
                fields
                    .iter()
                    .flat_map(|field| field.to_raw().to_le_bytes())
                    .collect::<Vec<_>>()
            ]),
        })
        .collect();
    let tape = json!({"events": events, "batch_ends": transcript.batch_event_ends()});
    let _ = write_changed(
        directory.join("events-sha3.json"),
        serde_json::to_vec(&tape)?,
    )?;
    let _ = write_changed(directory.join("wire-sha3.bin"), proof)?;
    let _ = write_changed(directory.join("key-sha3.bin"), key.to_bytes())?;
    Ok(())
}

fn key_vectors() -> Result<Value, Box<dyn Error>> {
    let words = [
        0x0000_0117,
        0xff81_0113,
        0x0000_0093,
        0x0030_0193,
        0x0010_8093,
        0xfe30_cee3,
        0x0010_0213,
        0x0041_3023,
        0x0000_006f,
    ];
    let instructions = words
        .iter()
        .enumerate()
        .map(|(index, word)| {
            decode_instruction(
                *word,
                RAM_START_ADDRESS + INSTRUCTION_BYTES * index as u64,
                false,
                &Profile::RV64I,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let image = words
        .chunks(2)
        .enumerate()
        .map(|(index, pair)| {
            (
                4 + index as u64,
                u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32),
            )
        })
        .collect::<Vec<_>>();
    let derive =
        |configuration: Configuration, b| -> Result<ProgramKey<WhirBits>, Box<dyn Error>> {
            let layout = Layout::new_with_configuration(
                b,
                configuration.min_log_ram(),
                RAM_START_ADDRESS - 32,
                configuration,
            )?;
            Ok(derive_program_key::<WhirBits>(
                &(),
                &ProgramSource {
                    entry_pc: RAM_START_ADDRESS,
                    instructions: &instructions,
                    image: &image,
                    layout: &layout,
                },
                &Admission::fixture::<WhirBits>(configuration, ProgramMode::Committed),
            )?
            .0)
        };
    let whir = derive(Configuration::RV64I, 4)?;
    let layout = Layout::new(4, 5, RAM_START_ADDRESS - 32)?;
    let transparent = derive_program_key::<TransparentBits>(
        &(),
        &ProgramSource {
            entry_pc: RAM_START_ADDRESS,
            instructions: &instructions,
            image: &image,
            layout: &layout,
        },
        &Admission::fixture::<TransparentBits>(Configuration::RV64I, ProgramMode::Committed),
    )?
    .0;
    let sample = whir
        .static_state()
        .sample_point()
        .iter()
        .flat_map(|point| {
            let mut bytes = [0u8; 16];
            point.to_bytes_le(&mut bytes);
            bytes
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "counting_loop_whir": key_vector(&whir),
        "counting_loop_transparent": key_vector(&transparent),
        "whir_sample_point": hex(&sample),
        "configured_zicclsm": key_vector(&derive(Configuration::RV64I.with(Addon::Zicclsm), 11)?),
        "configured_zbc_xgf128": key_vector(&derive(Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128), 4)?),
    }))
}

fn key_vector<S: BitsCommitmentProver>(key: &ProgramKey<S>) -> Value {
    json!({
        "key": hex(&key.to_bytes()),
        "key_digest": hex(key.digest()),
        "program_digest": hex(key.program_digest()),
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(
        String::with_capacity(2 * bytes.len()),
        |mut output, byte| {
            let _ = write!(output, "{byte:02x}");
            output
        },
    )
}
