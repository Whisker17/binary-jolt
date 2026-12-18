#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "invalid fixtures fail the enclosing test"
)]

use super::*;
use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout};
use binary_jolt_isa::{decode_instruction, Profile};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DescriptorDigest, RegistrationDescriptor},
        Admission,
    },
    commitment::BitsCommitmentScheme,
    key::KeyError,
    program::{MachineConfig, ProgramMode},
    whir::WhirBits,
};
use common::constants::RAM_START_ADDRESS;
use serde_json::{json, Value};

const ELF: &[u8] = b"\x7fELF located test image";

fn record(elf_sha256: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "producer": "crates/binary-jolt-keccak/rv-census/build-guest.sh",
        "elf_sha256": elf_sha256,
        "manifest": "crates/binary-jolt-keccak/rv-census/guest/Cargo.toml",
        "manifest_sha256": "55".repeat(32),
        "bin": "keccak-rv-verifier-guest",
        "features": ["compact"],
        "profile": "release",
        "cargo_args": ["--no-default-features", "--features", "compact"],
        "target_spec_sha256": "11".repeat(32),
        "lockfile_sha256": "22".repeat(32),
        "environment": {
            "CARGO_PROFILE_RELEASE_DEBUG": "line-tables-only",
            "RUSTFLAGS": "-Zfmt-debug=none",
        },
        "cargo_config": {".cargo/config.toml": "66".repeat(32)},
        "toolchain": {"rustc": "rustc 1.99.1", "cargo": "cargo 1.99.1"},
        "source": {
            "revision": "33".repeat(20),
            "state": {"dirty": {
                "diff_sha256": "77".repeat(32),
                "untracked": {"guest/src/helper.rs": "88".repeat(32)},
            }},
        },
        "inputs": {
            "BINARY_JOLT_RECURSION_CONTEXT": {"files": ["44".repeat(32)]},
            "BINARY_JOLT_RECURSION_TEST_OOM": {"value": "1"},
        },
    }))
    .unwrap()
}

fn located() -> LocatedElf {
    LocatedElf::bind(ELF.to_vec(), &record(&hex::encode(Sha256::digest(ELF)))).unwrap()
}

fn counting_loop(configuration: Configuration) -> (Bytecode, Vec<(u64, u64)>) {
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
    let instructions: Vec<_> = words
        .iter()
        .enumerate()
        .map(|(index, &word)| {
            decode_instruction(
                word,
                RAM_START_ADDRESS + 4 * index as u64,
                false,
                &Profile::RV64I,
            )
            .unwrap()
        })
        .collect();
    let image = words
        .chunks(2)
        .enumerate()
        .map(|(index, pair)| {
            (
                4 + index as u64,
                u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32),
            )
        })
        .collect();
    let layout =
        Layout::new_with_configuration(4, 5, RAM_START_ADDRESS - 32, configuration).unwrap();
    (Bytecode::preprocess(&instructions, &layout).unwrap(), image)
}

fn generate(
    configuration: Configuration,
    mode: ProgramMode,
    descriptor: DescriptorDigest,
    admission: &Admission,
) -> Result<(ProverPreprocessing<WhirBits>, ProgramManifest), ManifestError<WhirError>> {
    let elf = located();
    let (bytecode, image) = counting_loop(configuration);
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        bytecode,
        image,
        MachineConfig {
            program: mode,
            ..MachineConfig::default()
        },
        (),
        descriptor,
        admission,
        RAM_START_ADDRESS,
    )?;
    let manifest =
        ProgramManifest::generate(&elf, &MemoryConfig::default(), preprocessing.verifier())?;
    Ok((preprocessing, manifest))
}

type WhirError = <WhirBits as BitsCommitmentScheme>::Error;

fn fixture(configuration: Configuration, mode: u8) -> RegistrationDescriptor {
    rows::fixture(configuration, mode).unwrap()
}

// keep: (d) committed manifest key bytes match the registered WHIR vector
#[test]
fn committed_rv64i_manifest_carries_the_registered_key() {
    use binary_jolt_verifier::key::registered_key_prefix;

    let row = fixture(Configuration::RV64I, 2);
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();

    let vectors: Value =
        serde_json::from_str(include_str!("../../../tests/vectors/key-vectors-sha3.json")).unwrap();
    let vector = &vectors["counting_loop_whir"];
    let (preprocessing, manifest) = generate(
        Configuration::RV64I,
        ProgramMode::Committed,
        row.digest(),
        &admission,
    )
    .unwrap();
    let frozen = hex::decode(vector["key"].as_str().unwrap()).unwrap();
    assert_eq!(preprocessing.key().unwrap().to_bytes(), frozen);
    assert_eq!(
        manifest.key,
        Some(KeyEntry {
            digest: vector["key_digest"].as_str().unwrap().to_owned(),
            sha256: hex::encode(Sha256::digest(&frozen)),
            bytes: frozen.len(),
        })
    );
    assert_eq!(manifest.admission.descriptor, hex::encode(row.digest().0));
    let (digest, body) = registered_key_prefix(&frozen).unwrap();
    assert_eq!(digest, row.digest());
    assert_eq!(manifest.program.mode, Mode::Committed);
    assert_eq!(manifest.program.configuration, "rv64i");
    assert_eq!(&manifest.program.program_digest, &hex::encode(&body[..32]));
    assert!(matches!(
        manifest.program.shape,
        ShapeEntry::Committed { .. }
    ));
    assert_eq!(manifest.elf_sha256, hex::encode(Sha256::digest(ELF)));
    let encoded = manifest.to_json().unwrap();
    let (_, again) = generate(
        Configuration::RV64I,
        ProgramMode::Committed,
        row.digest(),
        &admission,
    )
    .unwrap();
    assert_eq!(again.to_json().unwrap(), encoded);
    let value: Value = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(
        value["admission"],
        serde_json::to_value(&manifest.admission).unwrap()
    );
    assert_eq!(
        value["build"],
        serde_json::from_slice::<Value>(&record(&manifest.elf_sha256)).unwrap()
    );
}

// keep: (a) public manifests identify their descriptor and omit a key
#[test]
fn public_manifests_bind_the_registration_without_a_key() {
    for configuration in [Configuration::RV64I, Configuration::RV64I.with(Addon::M)] {
        let row = fixture(configuration, 1);
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        let (preprocessing, registered) =
            generate(configuration, ProgramMode::Public, row.digest(), &admission).unwrap();
        assert_eq!(preprocessing.descriptor_digest(), Some(row.digest()));
        assert_eq!(registered.key, None);
        assert_eq!(registered.program.mode, Mode::Public);
        assert_eq!(
            registered.admission,
            AdmissionEntry {
                descriptor: hex::encode(row.digest().0),
                continuation_scope: "SingleOnly".to_owned(),
            }
        );
        assert_eq!(
            registered.program.shape,
            ShapeEntry::Public {
                log_K_bytecode: registered.program.metadata.log_K_bytecode,
            }
        );
    }
}

#[test]
fn unadmitted_production_keygen_rejects_without_a_manifest() {
    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    for (mode, tag) in [(ProgramMode::Public, 1), (ProgramMode::Committed, 2)] {
        let unadmitted = fixture(configuration, tag);
        let admission = Admission::admit(
            DescriptorPolicy::release(),
            &fixture(Configuration::RV64I, tag).encode(),
        )
        .unwrap();
        assert!(matches!(
            generate(configuration, mode, unadmitted.digest(), &admission),
            Err(ManifestError::Keygen(ProgramKeyError::Key(
                KeyError::Descriptor(DomainError::NotAdmitted)
            )))
        ));
    }
    // An admitted row for another configuration is an ordinary context error.
    let other = fixture(Configuration::RV64I.with(Addon::M).with(Addon::Zbc), 2);
    let admission = Admission::admit(DescriptorPolicy::experimental(), &other.encode()).unwrap();
    let mismatch = generate(
        configuration,
        ProgramMode::Committed,
        other.digest(),
        &admission,
    );
    assert!(matches!(
        mismatch,
        Err(ManifestError::Keygen(ProgramKeyError::Key(
            KeyError::Descriptor(DomainError::Context("configuration"))
        )))
    ));
}

#[test]
fn a_record_must_come_from_the_producer_of_this_elf() {
    let directory =
        std::env::temp_dir().join(format!("binary-jolt-manifest-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let elf = directory.join("guest.elf");
    fs::write(&elf, ELF).unwrap();
    let mut sidecar = elf.clone().into_os_string();
    sidecar.push(BUILD_RECORD_SUFFIX);
    let _ = fs::remove_file(&sidecar);
    assert!(matches!(
        LocatedElf::read(&elf),
        Err(BuildRecordError::Missing { record }) if record.as_os_str() == sidecar
    ));
    fs::write(&sidecar, record(&"00".repeat(32))).unwrap();
    assert!(matches!(
        LocatedElf::read(&elf),
        Err(BuildRecordError::Stale { recorded, actual })
            if recorded == "00".repeat(32) && actual == hex::encode(Sha256::digest(ELF))
    ));
    let mut extra: Value =
        serde_json::from_slice(&record(&hex::encode(Sha256::digest(ELF)))).unwrap();
    extra["checkout"] = json!("inferred");
    fs::write(&sidecar, serde_json::to_vec(&extra).unwrap()).unwrap();
    assert!(matches!(
        LocatedElf::read(&elf),
        Err(BuildRecordError::Malformed(_))
    ));
    fs::write(&sidecar, record(&hex::encode(Sha256::digest(ELF)))).unwrap();
    let located = LocatedElf::read(&elf).expect("a matching record locates the ELF");
    assert_eq!(located.bytes(), ELF);
    fs::remove_dir_all(&directory).unwrap();
}
