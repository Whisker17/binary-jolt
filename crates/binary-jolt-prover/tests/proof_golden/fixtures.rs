use super::real_programs::{self, Prepared};
use binary_jolt_arith::Configuration;
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::prover::prove_with_parameters;
use binary_jolt_prover::prover::wire_log;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::format::ProofKind;
use binary_jolt_verifier::key::ProgramKey;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::{verify, Single, VerifyRequest};
use common::jolt_device::MemoryConfig;
use rayon::ThreadPoolBuilder;
use sha2::Digest;
use sha2::Sha256;
use std::fmt::Write;
use std::ops::Range;

pub(crate) struct Fixture {
    pub(crate) elf: &'static [u8],
    pub(crate) input: u64,
    pub(crate) output: u64,
    pub(crate) cycles: usize,
    pub(crate) log_t: u8,
    pub(crate) bytecode_exponent: usize,
    pub(crate) image_exponent: usize,
}

pub(crate) const INPUT_LOOP: Fixture = Fixture {
    elf: include_bytes!("../fixtures/real/input-loop.elf"),
    input: 8,
    output: 28,
    cycles: 71,
    log_t: 7,
    bytecode_exponent: 5,
    image_exponent: 4,
};
pub(crate) const RECURSION: Fixture = Fixture {
    elf: include_bytes!("../fixtures/real/recursion.elf"),
    input: 6,
    output: 22,
    cycles: 111,
    log_t: 7,
    bytecode_exponent: 5,
    image_exponent: 4,
};
/// The input-loop guest at the largest trace `TransparentBits` admits. It splits the cycle
/// dimension into many chunks and, under `WhirBits`, reaches three WHIR levels and sharded
/// folding; bytecode, RAM and input stay small, so their parallel paths need another guest.
pub(crate) const LARGE_LOOP: Fixture = Fixture {
    input: 120_000,
    output: 7_199_940_000,
    cycles: 840_015,
    log_t: 20,
    ..INPUT_LOOP
};

/// The pool size compared against one thread; fixed so the comparison is the same on every machine.
pub(crate) const PARALLEL_THREADS: usize = 4;

pub(crate) struct Golden {
    pub(crate) mode: ProgramMode,
    pub(crate) proof: &'static str,
    pub(crate) sections: Option<&'static [(&'static str, &'static str)]>,
}

pub(crate) fn sha256(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

pub(crate) fn memory_config() -> MemoryConfig {
    MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 4096,
        program_size: None,
    }
}

/// The fixture's program, statement and witness, after checking its geometry.
pub(crate) fn prepared<S>(fixture: &Fixture, mode: ProgramMode) -> Prepared<S>
where
    S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>,
{
    let admission = if S::BACKEND_ID == Some(1) {
        let row = rows::fixture(
            Configuration::RV64I,
            match mode {
                ProgramMode::Public => 1,
                ProgramMode::Committed => 2,
            },
        )
        .unwrap();
        Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap()
    } else {
        Admission::fixture::<S>(Configuration::RV64I, mode)
    };
    let prepared = real_programs::prepare::<S>(
        fixture.elf,
        memory_config(),
        DecodeMode::Strict,
        &fixture.input.to_le_bytes(),
        mode,
        (),
        (),
        &admission,
    )
    .unwrap();
    assert!(!prepared.statement.device.panic);
    assert_eq!(
        prepared.statement.device.outputs,
        fixture.output.to_le_bytes()
    );
    assert_eq!(
        (
            prepared.cycles,
            prepared.witness.trace_exponent().unwrap().get(),
            prepared.witness.layout().log_K_bytecode(),
            prepared.witness.layout().log_K_ram(),
            prepared.witness.layout().log_sheets(),
            prepared
                .preprocessing
                .verifier()
                .program()
                .metadata()
                .geometry
                .log_image_words()
        ),
        (
            fixture.cycles,
            fixture.log_t,
            fixture.bytecode_exponent,
            10,
            0,
            fixture.image_exponent
        ),
    );
    prepared
}

pub(crate) fn golden<S>(fixture: &Fixture, parameters: S::TraceParameters, expected: &Golden)
where
    S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>,
    S::TraceParameters: Sync,
    ProverPreprocessing<S>: Sync,
{
    let prepared = prepared::<S>(fixture, expected.mode);
    let verifier = prepared.preprocessing.verifier();
    let row = verifier.admission().selected_row();
    assert_eq!(Some(row.fields().commitment_backend), S::BACKEND_ID);
    if expected.mode == ProgramMode::Committed {
        let key = verifier.key().unwrap();
        let bytes = key.to_bytes();
        let decoded =
            ProgramKey::<S>::from_bytes_descriptor(&(), row.digest(), &bytes, verifier.admission())
                .unwrap();
        assert_eq!(decoded.digest(), key.digest());
        assert_eq!(decoded.to_bytes(), bytes);
    }
    let prove_bytes = || {
        let (bytes, logs) = wire_log::capture(|| prove_fixture(&prepared, &parameters));
        let [items] = logs.try_into().unwrap();
        let mut sections: Vec<(&str, Range<usize>)> = Vec::new();
        let mut at = 0;
        for item in items {
            assert_eq!(item.range.start, at);
            at = item.range.end;
            if let Some((label, range)) = sections.last_mut() {
                if *label == item.label {
                    range.end = at;
                    continue;
                }
            }
            sections.push((item.label, item.range));
        }
        assert_eq!(bytes.len(), at);
        (bytes, sections)
    };
    let in_pool = |threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(prove_bytes)
    };
    let (single, single_sections) = in_pool(1);
    let (bytes, sections) = in_pool(PARALLEL_THREADS);
    assert_ne!(bytes, [] as [u8; 0]);
    let actual = section_digests(&bytes, sections);
    let single_digests = section_digests(&single, single_sections);
    let single_digests: Vec<(&str, &str)> = single_digests
        .iter()
        .map(|(name, digest)| (*name, digest.as_str()))
        .collect();
    assert!(
        single == bytes,
        "1-thread and {PARALLEL_THREADS}-thread proofs differ in sections {:?}",
        changed_sections(&actual, &single_digests)
    );
    assert!(ProofKind::RegisteredNative.read(&bytes).is_ok());
    verify(VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        &bytes,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let whole = sha256(&bytes);
    if let Some(sections) = expected.sections {
        let changed = changed_sections(&actual, sections);
        let mut table = String::new();
        for (name, digest) in &actual {
            writeln!(table, "                (\"{name}\", \"{digest}\"),").unwrap();
        }
        assert!(
            changed.is_empty(),
            "proof changed in sections {changed:?}; new golden:\n            proof: \"{whole}\",\n            sections: &[\n{table}            ],"
        );
    }
    assert_eq!(whole, expected.proof);
}

pub(crate) fn prove_fixture<S: BitsCommitmentProver>(
    prepared: &Prepared<S>,
    parameters: &S::TraceParameters,
) -> Vec<u8> {
    prove_with_parameters::<S>(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        &BinaryJoltBackend::optimized(),
        parameters,
    )
    .unwrap()
}

/// Truncated digests of each named wire section.
pub(crate) fn section_digests(
    bytes: &[u8],
    sections: Vec<(&'static str, Range<usize>)>,
) -> Vec<(&'static str, String)> {
    sections
        .into_iter()
        .map(|(name, range)| (name, sha256(&bytes[range])[..16].to_owned()))
        .collect()
}

/// Names of the sections whose name or digest differs by position, including sections present on one side only.
pub(crate) fn changed_sections<'a>(
    actual: &[(&'a str, String)],
    expected: &[(&'a str, &str)],
) -> Vec<&'a str> {
    (0..actual.len().max(expected.len()))
        .filter_map(|index| {
            let found = actual
                .get(index)
                .map(|(name, digest)| (*name, digest.as_str()));
            let wanted = expected.get(index).copied();
            found
                .or(wanted)
                .filter(|_| found != wanted)
                .map(|(name, _)| name)
        })
        .collect()
}
