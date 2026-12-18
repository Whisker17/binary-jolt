#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "independent canonical vectors and bounded context fixtures"
)]

use super::*;
use crate::admission::{ContinuationPolicy, DescriptorPolicy};
use crate::hash_suite::HashSuite;
use crate::{
    admission::descriptor::{admission::Admission, rows},
    advice::{AdviceRegion, MAX_LOG_WORDS},
    commitment::StaticGeometry,
    key::{ProgramKey, ProgramMetadata, StaticProfile},
    preprocessing::VerifierPreprocessing,
    transcript::recorded_fixture,
    whir::{params::Schedule, wire::WhirCommitment, WhirBits},
};
use binary_jolt_arith::{Configuration, TraceExponent};
use binary_jolt_transcript::ScriptedLaneInspection;
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
};
use jolt_field::F128;
use jolt_program::preprocess::compute_max_ram_k;
use jolt_transcript::Transcript;
use std::sync::Arc;

struct Fixture {
    statement: Statement,
    preprocessing: VerifierPreprocessing<WhirBits>,
    row: RegistrationDescriptor,
    identity: AdviceIdentity,
    ram_bits: u8,
}

impl Fixture {
    fn new(capacity: u64, length: u64) -> Self {
        let mut device = JoltDevice::new(&MemoryConfig {
            max_input_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: capacity,
            max_output_size: 8,
            stack_size: 8,
            heap_size: 8,
            program_size: Some(32),
        });
        device.inputs = vec![2, 3, 5];
        device.outputs = vec![7, 11];
        let layout = &device.memory_layout;
        let ram_bits = u8::try_from(compute_max_ram_k(layout).unwrap().ilog2()).unwrap();
        let metadata = ProgramMetadata {
            profile: StaticProfile::RV64I,
            pc_base: RAM_START_ADDRESS,
            entry_pc: RAM_START_ADDRESS,
            geometry: StaticGeometry::new(1, 2).unwrap(),
            extent: 1,
            lowest_address: layout.get_lowest_address(),
            image_start: layout.remapped_word_address(RAM_START_ADDRESS).unwrap(),
            families: vec![],
            pad_index: None,
        };
        let static_samples = Schedule::static_table(metadata.geometry)
            .unwrap()
            .commit_samples();
        let row = rows::advice_fixture(Configuration::RV64I).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let key = ProgramKey::<WhirBits>::new_descriptor(
            &(),
            row.digest(),
            [0x23; 32],
            metadata,
            WhirCommitment {
                parameters: ParameterSet::default(),
                root: [0x45; 32],
                samples: vec![F128::from_raw(0); static_samples],
            },
            &admission,
        )
        .unwrap();
        let region = AdviceRegion::new(layout, length).unwrap();
        let schedule =
            Schedule::public_trace(region.geometry(), region.parameters().unwrap()).unwrap();
        let identity = AdviceIdentity::new(
            region,
            WhirCommitment {
                parameters: region.parameters().unwrap(),
                root: [0x67; 32],
                samples: (0..schedule.commit_samples())
                    .map(|i| F128::from_raw(i as u128 + 17))
                    .collect(),
            },
        )
        .unwrap();
        Self {
            statement: Statement {
                device,
                continuation: None,
            },
            preprocessing: VerifierPreprocessing::committed(key, (), &admission),
            row,
            identity,
            ram_bits,
        }
    }

    fn checked(&self) -> CheckedInputs<'_, WhirBits> {
        CheckedInputs::of_statement(
            &self.preprocessing,
            &self.statement,
            TraceExponent::literal::<6>(),
            self.ram_bits,
            RAM_START_ADDRESS,
        )
        .unwrap()
    }

    fn parameter_set(&self) -> u8 {
        u8::try_from(self.row.fields().parameter_set).unwrap()
    }

    fn context(&self, cap: u32) -> Result<CheckedAdvisedExecution, AdvisedExecutionError> {
        CheckedAdvisedExecution::single(
            &self.checked(),
            cap,
            self.parameter_set(),
            self.identity.clone(),
        )
    }
}

// keep: (d) positional advice execution bytes against a frozen vector
#[test]
fn common_writer_matches_the_positional_spec_vector() {
    let row = rows::advice_fixture(Configuration::RV64I).unwrap();
    let statement = Statement {
        continuation: None,
        device: JoltDevice {
            inputs: vec![0xa1, 0xb2, 0xc3],
            outputs: vec![0xd4],
            panic: true,
            trusted_advice: vec![],
            untrusted_advice: vec![],
            memory_layout: MemoryLayout {
                program_size: 1,
                max_trusted_advice_size: 2,
                trusted_advice_start: 3,
                trusted_advice_end: 4,
                max_untrusted_advice_size: 5,
                untrusted_advice_start: 6,
                untrusted_advice_end: 7,
                max_input_size: 8,
                max_output_size: 9,
                input_start: 10,
                input_end: 11,
                output_start: 12,
                output_end: 13,
                stack_size: 14,
                stack_end: 15,
                heap_size: 16,
                heap_end: 17,
                io_end: 18,
            },
        },
    };
    // Distinct synthetic layout values make every position observable. Public
    // constructors separately require a canonical, checked MemoryLayout.
    let bytes = common_payload(
        &statement,
        (0x1122_3344_5566_7788, TraceExponent::literal::<5>()),
        &row,
        &[0x23; 32],
        0x0102_0304,
        1,
        &[0xe5, 0xf6],
    )
    .unwrap();
    let mut expected = b"binary-jolt/advised-exec/v1\0\0\0\0\0".to_vec();
    for word in [u64::from(row.fields().hash_suite), 0, 1, 1, 1] {
        expected.extend(word.to_le_bytes());
    }
    expected.extend([0x23; 32]);
    expected.extend(row.digest().0);
    for word in [
        0x1122_3344_5566_7788_u64,
        5,
        0x0102_0304,
        3,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
    ] {
        expected.extend(word.to_le_bytes());
    }
    expected.extend([3, 0, 0, 0, 0, 0, 0, 0, 0xa1, 0xb2, 0xc3, 0, 0, 0, 0, 0]);
    expected.extend([1, 0, 0, 0, 0, 0, 0, 0, 0xd4, 0, 0, 0, 0, 0, 0, 0]);
    expected.extend(1_u64.to_le_bytes());
    expected.extend(1_u64.to_le_bytes());
    expected.extend([2, 0, 0, 0, 0, 0, 0, 0, 0xe5, 0xf6, 0, 0, 0, 0, 0, 0]);
    assert_eq!(bytes, expected);
}

// keep: (e) advice binding rejects changed samples and invalid caps
#[test]
fn checked_single_binds_cap_and_each_advice_commit_sample() {
    let max_bytes = 8 << MAX_LOG_WORDS;
    let mut fixture = Fixture::new(max_bytes, max_bytes);
    assert_eq!(fixture.identity.commitment().samples.len(), 2);
    let base = fixture.context(1).unwrap();
    assert_eq!(base.canonical_bytes().len() % 8, 0);
    assert_eq!(
        base.digest(),
        &HashSuite::Sha3_256.digest(base.canonical_bytes())
    );
    assert_ne!(base.digest(), fixture.context(256).unwrap().digest());
    assert!(matches!(
        fixture.context(0),
        Err(AdvisedExecutionError::Cap)
    ));
    for index in 0..2 {
        let original = fixture.identity.clone();
        let mut commitment = original.commitment().clone();
        commitment.samples[index] += F128::from_raw(1);
        fixture.identity = AdviceIdentity::new(original.region(), commitment).unwrap();
        assert_ne!(base.digest(), fixture.context(1).unwrap().digest());
        assert!(base
            .check_binding(AdvisedExecutionBinding {
                identity: &fixture.identity,
                ..base.binding()
            })
            .is_err());
        fixture.identity = original;
    }
    assert!(
        CheckedAdvisedExecution::single(&fixture.checked(), 1, 2, fixture.identity.clone())
            .is_err()
    );
}

// keep: (e) rejects an oversized advice length in the identity header
#[test]
fn advice_header_rejects_length_above_the_word_limit() {
    let max_bytes = 8 << MAX_LOG_WORDS;
    let fixture = Fixture::new(2 * max_bytes, max_bytes);
    assert!(matches!(
        AdviceIdentity::read_header(
            &(max_bytes + 1).to_le_bytes(),
            &fixture.statement.device.memory_layout
        ),
        Err(AdviceError::Region)
    ));
}

// keep: (e) chunk binding rejects changes before transcript absorption
#[test]
fn chunk_binding_checks_all_fields_before_absorbing_and_draws_no_challenge() {
    let fixture = Fixture::new(1024, 9);
    {
        let checked = fixture.checked();
        let context = fixture.context(8).unwrap();
        let mut transcript = recorded_fixture(b"advised-binding-test");
        let before = transcript.state();
        let wrong_digest = [0xff; 32];
        for binding in [
            AdvisedExecutionBinding {
                n_max: 9,
                ..context.binding()
            },
            AdvisedExecutionBinding {
                digest: &wrong_digest,
                ..context.binding()
            },
        ] {
            assert!(context
                .bind_chunk(&checked, fixture.parameter_set(), binding, &mut transcript)
                .is_err());
            assert_eq!(transcript.state(), before);
        }
        let mut expected = recorded_fixture(b"advised-binding-test");
        expected.append(&Digest256(*context.digest()));
        let mut identity_wire = Vec::new();
        fixture.identity.write(&mut identity_wire);
        expected.append_bytes(&identity_wire);
        context
            .bind_chunk(
                &checked,
                fixture.parameter_set(),
                context.binding(),
                &mut transcript,
            )
            .unwrap();
        assert_eq!(transcript.state(), expected.state());
        assert_eq!(transcript.state().squeeze_pos, before.squeeze_pos);
    };
}

// keep: (e) advice binding rejects changed public output and unadmitted contexts, including a
// Keccak-256 row under a SHA3-256 key
#[test]
fn changed_common_public_fields_and_unadmitted_multi_contexts_fail() {
    let mut fixture = Fixture::new(1024, 9);
    let base = fixture.context(8).unwrap();
    fixture.statement.device.outputs[0] ^= 1;
    assert_ne!(base.digest(), fixture.context(8).unwrap().digest());
    {
        let checked = fixture.checked();
        let mut transcript = recorded_fixture(b"changed-public-device");
        let before = transcript.state();
        assert!(base
            .bind_chunk(
                &checked,
                fixture.parameter_set(),
                base.binding(),
                &mut transcript
            )
            .is_err());
        assert_eq!(before, transcript.state());
        assert!(matches!(
            CheckedAdvisedExecution::continuation(
                &checked,
                &fixture.row,
                1,
                fixture.parameter_set(),
                fixture.identity.clone()
            ),
            Err(AdvisedExecutionError::Cap)
        ));
    };
    let capped = DescriptorPolicy {
        continuation: ContinuationPolicy::Experimental { chunk_cap: 7 },
        ..DescriptorPolicy::experimental()
    };
    let capped = Admission::admit(capped, &fixture.row.encode()).unwrap();
    let key = Arc::clone(fixture.preprocessing.key().unwrap());
    let capped = VerifierPreprocessing::committed(key, (), &capped);
    let checked = CheckedInputs::of_statement(
        &capped,
        &fixture.statement,
        TraceExponent::literal::<6>(),
        fixture.ram_bits,
        RAM_START_ADDRESS,
    )
    .unwrap();
    let identity = fixture.identity.clone();
    assert!(matches!(
        CheckedAdvisedExecution::continuation(
            &checked,
            &fixture.row,
            8,
            fixture.parameter_set(),
            identity
        ),
        Err(AdvisedExecutionError::ContinuationAdmission)
    ));
    let mut fields = fixture.row.fields().clone();
    fields.hash_suite = HashSuite::Keccak256.id();
    let keccak = Admission::admit(
        DescriptorPolicy::experimental(),
        &RegistrationDescriptor::new(fields).unwrap().encode(),
    )
    .unwrap();
    let key = Arc::clone(fixture.preprocessing.key().unwrap());
    fixture.preprocessing = VerifierPreprocessing::committed(key, (), &keccak);
    assert!(matches!(
        fixture.preprocessing.registration(),
        Err(DomainError::NotAdmitted)
    ));
}

// keep: (d) advice context digest binds logical I/O lengths
#[test]
fn common_digest_binds_logical_io_lengths_including_zero_suffixes() {
    let mut fixture = Fixture::new(1024, 9);
    let original = *fixture.context(4).unwrap().digest();
    fixture.statement.device.inputs.push(0);
    let longer_input = *fixture.context(4).unwrap().digest();
    assert_ne!(original, longer_input);
    assert_eq!(fixture.statement.device.inputs.pop(), Some(0));
    fixture.statement.device.outputs.push(0);
    let longer_output = *fixture.context(4).unwrap().digest();
    assert_ne!(original, longer_output);
    assert_ne!(longer_input, longer_output);
}
