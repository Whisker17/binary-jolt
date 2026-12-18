use crate::{
    fixture,
    outer::{OUTER_MAGIC, OUTER_SUCCESS, REQUEST_END},
};
use binary_jolt_arith::{Addon, Configuration, KeccakCall};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    admission::{
        descriptor::envelope::{read_prefix, REGISTERED_PREFIX_BYTES},
        Admission,
    },
    format::{ProofKind, PREFIX_BYTES},
    program::ProgramMode,
    proof::{
        inspect,
        stream::{ProofReads, ReadSection},
    },
    statement::Statement,
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use jolt_transcript::PROTOCOL_ID;
use rayon::ThreadPoolBuilder;
use serde_json::{json, Value};
use std::error::Error;

pub(super) struct Corpus {
    pub context: Vec<u8>,
    pub cases: Vec<Case>,
}

pub(super) struct Case {
    pub name: &'static str,
    pub bytes: Vec<u8>,
    pub expected: Expected,
}

pub(super) struct Expected {
    pub guest_receipt: [u8; 8],
    pub native_accepts: bool,
    pub outer_accepts: bool,
}

impl Expected {
    pub(super) fn into_json(self) -> Value {
        json!({
            "guest_receipt": self.guest_receipt,
            "native_accepts": self.native_accepts,
            "outer_accepts": self.outer_accepts,
        })
    }

    pub(super) fn from_json(value: Value) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            guest_receipt: serde_json::from_value(value["guest_receipt"].clone())?,
            native_accepts: serde_json::from_value(value["native_accepts"].clone())?,
            outer_accepts: serde_json::from_value(value["outer_accepts"].clone())?,
        })
    }
}

fn blob(bytes: &mut Vec<u8>, payload: &[u8]) {
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(payload);
}

pub(crate) fn frame(context: &[u8], proof: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 8];
    bytes.extend_from_slice(context);
    bytes.resize(bytes.len().next_multiple_of(8), 0);
    blob(&mut bytes, proof);
    bytes.push(REQUEST_END);
    let len = bytes.len() as u64;
    bytes[..8].copy_from_slice(&len.to_le_bytes());
    bytes
}

pub(crate) struct Context {
    pub bytes: Vec<u8>,
    words_start: usize,
    inputs_length: usize,
    key_start: usize,
}

impl Context {
    pub fn new(configuration: Configuration, statement: &Statement, key: &[u8]) -> Self {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(OUTER_MAGIC);
        bytes.extend_from_slice(&PROTOCOL_ID);
        let words_start = bytes.len();
        let device = &statement.device;
        let memory = &device.memory_layout;
        for word in [
            u64::from(configuration.mask()),
            1,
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
        let inputs_length = bytes.len();
        blob(&mut bytes, &device.inputs);
        blob(&mut bytes, &device.outputs);
        blob(&mut bytes, &[]);
        let key_start = bytes.len() + 8;
        blob(&mut bytes, key);
        Self {
            bytes,
            words_start,
            inputs_length,
            key_start,
        }
    }
}

pub(super) fn generate() -> Result<Corpus, Box<dyn Error>> {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let elf = fixture::literal_guest(configuration, KeccakCall::KeccakF);
    let prepared = fixture::prepare_with_scheme::<WhirBits>(
        &elf,
        configuration,
        ProgramMode::Committed,
        &[],
        None,
        (),
        &Admission::fixture::<WhirBits>(configuration, ProgramMode::Committed),
    );
    let pool = ThreadPoolBuilder::new().num_threads(4).build()?;
    let proof_bytes = pool.install(|| prepared.prove())?;
    let preprocessing = prepared.preprocessing.verifier();
    let accept = |bytes: &[u8]| {
        verify(VerifyRequest::bytes(
            preprocessing,
            &prepared.statement,
            bytes,
            ByteAdmission::Execution,
            Single::default(),
        ))
    };
    let reads = ProofReads::capture(|| accept(&proof_bytes))?;
    let header = inspect(&proof_bytes, preprocessing, &prepared.statement)?;
    let replay = |bytes: &[u8]| {
        reads.replay(bytes, || {
            Ok(inspect(bytes, preprocessing, &prepared.statement)?.body_offset())
        })
    };
    replay(&proof_bytes)?;

    let key = preprocessing
        .key()
        .ok_or("committed corpus fixture has no key")?
        .to_bytes();
    let Context {
        bytes: context,
        words_start,
        inputs_length,
        key_start,
    } = Context::new(configuration, &prepared.statement, &key);
    let accepted = frame(&context, &proof_bytes);
    let proof_length = (context.len() + 8).next_multiple_of(8);
    let proof_start = proof_length + 8;
    let mut cases = vec![Case {
        name: "accepted",
        bytes: accepted.clone(),
        expected: Expected {
            guest_receipt: OUTER_SUCCESS.to_le_bytes(),
            native_accepts: true,
            outer_accepts: true,
        },
    }];
    let mut reject = |name, bytes| {
        cases.push(Case {
            name,
            bytes,
            expected: Expected {
                guest_receipt: 0_u64.to_le_bytes(),
                native_accepts: false,
                outer_accepts: false,
            },
        });
    };
    reject("empty", Vec::new());
    reject("short_length", vec![0; 7]);
    let context_end = context.len() + 8;
    if proof_length > context_end {
        let mut nonzero = accepted.clone();
        nonzero[proof_length - 1] = 1;
        reject("nonzero_context_padding", nonzero);
        let mut short = accepted[..proof_length - 1].to_vec();
        let len = short.len() as u64;
        short[..8].copy_from_slice(&len.to_le_bytes());
        reject("short_context_padding", short);
    }
    let mut extra = accepted.clone();
    drop(extra.splice(proof_length..proof_length, [0; 8]));
    let len = extra.len() as u64;
    extra[..8].copy_from_slice(&len.to_le_bytes());
    reject("extra_context_padding_word", extra);
    for (name, offset) in [
        ("wrong_magic", 8),
        ("wrong_digest", 16),
        ("wrong_key", 8 + key_start + key.len() - 1),
        ("wrong_statement", 8 + words_start + 24),
        ("wrong_proof_version", proof_start + PREFIX_BYTES - 2),
    ] {
        let mut bytes = accepted.clone();
        bytes[offset] ^= 1;
        reject(name, bytes);
    }
    let mut wrong_mode = accepted.clone();
    wrong_mode[8 + words_start + 8..8 + words_start + 16].copy_from_slice(&0_u64.to_le_bytes());
    reject("wrong_mode", wrong_mode);
    let mut wrong_trace = accepted.clone();
    wrong_trace[proof_start + REGISTERED_PREFIX_BYTES] = header.log_T().get() + 1;
    reject("wrong_trace_dimensions", wrong_trace);
    let mut short_length = accepted.clone();
    short_length[..8].copy_from_slice(&((accepted.len() - 1) as u64).to_le_bytes());
    reject("declared_length_short", short_length);
    for (name, offset) in [
        ("declared_length_overflow", 0),
        ("input_length_overflow", 8 + inputs_length),
        ("proof_length_overflow", proof_length),
    ] {
        let mut bytes = accepted.clone();
        bytes[offset..offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        reject(name, bytes);
    }
    let mut truncated = accepted.clone();
    let _ = truncated.pop();
    let len = truncated.len() as u64;
    truncated[..8].copy_from_slice(&len.to_le_bytes());
    reject("transport_eof", truncated);
    reject("zero_filled_eof", accepted[..accepted.len() - 1].to_vec());
    let mut zero_suffix = accepted.clone();
    zero_suffix.push(0);
    let mut nonzero_suffix = accepted.clone();
    nonzero_suffix.push(1);
    reject("unframed_nonzero_suffix", nonzero_suffix);
    let mut trailing = accepted.clone();
    trailing.push(0);
    let len = trailing.len() as u64;
    trailing[..8].copy_from_slice(&len.to_le_bytes());
    reject("transport_trailing", trailing);
    reject(
        "proof_eof",
        frame(&context, &proof_bytes[..proof_bytes.len() - 1]),
    );
    let mut trailing_proof = proof_bytes.clone();
    trailing_proof.push(0);
    reject("proof_trailing", frame(&context, &trailing_proof));

    let header_payload = read_prefix(
        &proof_bytes[..header.body_offset()],
        preprocessing.descriptor_digest(),
        ProofKind::RegisteredNative,
    )?;
    let [short, sponge] = header.exponents() else {
        return Err("corpus family mutation requires the two Keccak slots".into());
    };
    if header_payload.len() < 4 || (*short == 0 && *sponge == 0) {
        return Err("corpus family mutation needs an occupied Keccak slot".into());
    }
    let slot = usize::from(*short == 0);
    let mut wrong_family = proof_bytes.clone();
    wrong_family[REGISTERED_PREFIX_BYTES + 2 + slot] ^= 1;
    reject("wrong_family_descriptor", frame(&context, &wrong_family));

    let sumcheck = reads.round_offsets().next().ok_or("no outer sumcheck")?;
    let nonce = reads
        .nonce_sites()
        .find(|(section, _, _)| *section == ReadSection::Body)
        .ok_or("no protected front-end site")?
        .1;
    let opening = reads
        .section_start(ReadSection::MainOpening)
        .ok_or("no opening")?;
    for (name, start, width) in [
        ("tampered_sumcheck", sumcheck, 16),
        ("bad_nonce", nonce, 8),
        ("bad_opening", opening, 16),
    ] {
        let mutation = (start..start + width)
            .find_map(|offset| {
                let mut bytes = proof_bytes.clone();
                *bytes.get_mut(offset)? ^= 1;
                (replay(&bytes).is_ok() && accept(&bytes).is_err()).then_some(bytes)
            })
            .ok_or_else(|| format!("no canonical rejected one-bit mutation for {name}"))?;
        reject(name, frame(&context, &mutation));
    }
    // The guest accepts a zero suffix, and the outer consumer checks the exact length.
    cases.push(Case {
        name: "unframed_zero_suffix",
        bytes: zero_suffix,
        expected: Expected {
            guest_receipt: OUTER_SUCCESS.to_le_bytes(),
            native_accepts: false,
            outer_accepts: false,
        },
    });
    Ok(Corpus { context, cases })
}
