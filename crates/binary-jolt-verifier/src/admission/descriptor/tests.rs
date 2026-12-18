#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests inspect bounded wire fixtures"
)]

use super::continuation::profile::{certified_profile, ContinuationProfile, CERTIFIED_PROFILES};
#[cfg(feature = "test-utils")]
use super::rows::RV64IM_ZICCLSM_XKECCAK;
use super::*;
use crate::admission::Dimensions;
use crate::admission::{AdmissionError, DescriptorPolicy};
use crate::bitz::bigint::BigintHeader;
use crate::commitment::StaticGeometry;
use crate::continuation::Role;
use crate::key::{FamilyEntry, ProgramMetadata, StaticProfile};
#[cfg(feature = "test-utils")]
use crate::preprocessing::VerifierPreprocessing;
use crate::program::ProgramMode;
use crate::statement::FamilyDescriptor;
use crate::whir::WhirBits;
use admission::Admission;
use binary_jolt_arith::family::planner::PLACEMENT_RULE_VERSION;
use binary_jolt_arith::{Addon, Layout};
#[cfg(feature = "test-utils")]
use common::jolt_device::MemoryLayout;
use serde_json::Value;
use sha3::{Digest, Sha3_256};
use std::collections::BTreeSet;

const SHARED_VECTORS: &str =
    include_str!("../../../../../scripts/fixtures/registration_descriptor.json");

// keep: (b) an unlisted Advised fixture cannot admit a First chunk
#[test]
fn unlisted_advised_fixture_refuses_first_chunk() {
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let mut fields = rows::fixture(configuration, 2).unwrap().fields().clone();
    fields.continuation_scope = ContinuationScope::Advised;
    assert_eq!(fields.classify_route(), Some(Route::AdvisedChunks));
    assert_eq!(
        TEST_CONTINUATIONS.admit(&fields.encode()),
        Err(AdmissionError::RouteUndefined)
    );
}

// keep: (b) a narrowed M-free fixture works for Single and refuses chunk roles
#[test]
fn m_free_single_only_fixture_refuses_first_chunk() {
    let configuration = Configuration::RV64I;
    let mut fields = rows::fixture(configuration, 2).unwrap().fields().clone();
    fields.caps.tiles -= 1;
    let policy = DescriptorPolicy::experimental();
    let row = policy.admit(&fields.encode()).unwrap();
    check_single_only(row.descriptor());
}

// keep: (e) the sole release Node admits its advised Single and no chunk role
#[test]
fn node_admits_only_advised_single() {
    let node = rows::node().unwrap();
    assert_eq!(node.fields().configuration.mask(), 63);
    assert_eq!(node.hash_suite(), HashSuite::Sha3_256);
    assert!(node.is_advised_single());
    let admitted = Admission::admit(DescriptorPolicy::release(), &node.encode()).unwrap();
    assert_eq!(
        admitted.advice_row(node.fields().configuration, false),
        Some(&node)
    );
    check_single_only(&node);
}

fn check_single_only(row: &RegistrationDescriptor) {
    let metadata = metadata(row.fields().configuration, 12, 2, 2);
    let check = |role| {
        row.validate_context::<WhirBits>(&DomainContext {
            dimensions: Dimensions {
                trace_bits: 16,
                ram_bits: 16,
                bytecode_bits: 12,
            },
            mode: ProgramMode::Committed,
            role,
            parameter_set: REGISTERED_SET,
            metadata: &metadata,
        })
    };
    assert_eq!(check(Role::Single), Ok(()));
    for role in [Role::First, Role::Middle, Role::Last] {
        assert_eq!(check(role), Err(DomainError::Context("continuation scope")));
    }
}

// keep: (d) native header slots use the wire exponents of their corresponding kinds.
#[test]
fn native_header_declarations_follow_family_kinds() {
    let row = rows::fixture(Configuration::ALL_ON, 2).unwrap();
    let families = [1, 2, 4].map(|kind| FamilyEntry { kind, n_max: 20 });
    let header = BigintHeader {
        counts: Default::default(),
        integer_counts: Default::default(),
    };
    row.check_header_declarations(&families, &[3, 10, 0, 5], header, |declarations| {
        for (slot, log_rows, real_records) in
            [(GF128_SLOT, 2, 4), (KECCAK_SLOT, 9, 512), (ZBC_SLOT, 4, 16)]
        {
            let declaration = declarations
                .iter()
                .find(|declaration| declaration.key.component_slot == slot)
                .unwrap();
            assert_eq!(
                declaration.present,
                Some(PresentRecords {
                    log_rows,
                    real_records
                })
            );
        }
        Ok(())
    })
    .unwrap();
}

// keep: (d) regenerates the schedule consumed by the committed advice acceptance test.
#[cfg(feature = "test-utils")]
#[test]
#[ignore = "fixture writer invoked by python3 -B scripts/binary_jolt_regen.py --write cpu"]
fn write_generated_mul_schedule() {
    use std::fs::File;
    use std::path::{Path, PathBuf};

    let source = rows::mul_schedule_source().unwrap();
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts")
        .join("binary-jolt-epoch-artifacts.json");
    let manifest: Value = serde_json::from_reader(File::open(manifest_path).unwrap()).unwrap();
    let destination = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|artifact| artifact["stage"] == "cpu")
        .filter_map(|artifact| artifact["path"].as_str())
        .find(|path| Path::new(path).ends_with("generated_mul_schedule.rs"))
        .unwrap();
    let output = PathBuf::from(std::env::var_os("REGEN_OUT").unwrap()).join(destination);
    std::fs::write(output, source).unwrap();
}

pub(super) fn unhex(value: &str) -> Vec<u8> {
    let (pairs, remainder) = value.as_bytes().as_chunks::<2>();
    assert_eq!(remainder, b"");
    pairs
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn decode_vector(vector: &Value) -> (Vec<u8>, RegistrationDescriptor) {
    let bytes = unhex(vector["canonical_hex"].as_str().unwrap());
    let descriptor = RegistrationDescriptor::decode(&bytes)
        .map_err(|error| (vector["name"].as_str(), error))
        .unwrap();
    (bytes, descriptor)
}

// keep: (d) canonical registrations agree with independently encoded bytes and digests
#[test]
fn canonical_catalogue() {
    let vectors: Value = serde_json::from_str(SHARED_VECTORS).unwrap();
    let vectors = vectors["vectors"].as_array().unwrap();
    for suite in [SHA3_HASH_SUITE, KECCAK_HASH_SUITE] {
        let mut fixture_digests = BTreeSet::new();
        #[cfg(feature = "test-utils")]
        let mut catalogue_digests = BTreeSet::new();
        let block = rows::scoped_eth_block_for(
            Configuration::ALL_ON.with(Addon::Xbigint),
            HashSuite::from_id(suite).unwrap(),
        )
        .unwrap();
        let production = Admission::admit(DescriptorPolicy::release(), &block.encode()).unwrap();
        assert_eq!(production.resolve_row(&block.digest()), Ok(&block));
        for vector in vectors
            .iter()
            .filter(|vector| vector["descriptor"]["hash_suite"] == suite)
        {
            let (bytes, descriptor) = decode_vector(vector);
            let digest = descriptor.digest();
            assert_eq!(descriptor.encode(), bytes, "{}", vector["name"]);
            assert_eq!(
                digest.0.as_slice(),
                unhex(vector["digest_hex"].as_str().unwrap())
            );
            let name = vector["name"].as_str().unwrap();
            let fixture = name.starts_with("rv64") || name.starts_with("all_addons");
            if fixture {
                assert!(fixture_digests.insert(digest));
            }
            let release = Admission::admit(DescriptorPolicy::release(), &bytes);
            if descriptor.uses_joint_continuation_budget() {
                if descriptor == block {
                    assert_eq!(release.as_ref(), Ok(&production));
                } else if CERTIFIED_PROFILES
                    .iter()
                    .any(|profile| profile.compatible(descriptor.fields()))
                {
                    assert_eq!(release.unwrap().resolve_row(&digest), Ok(&descriptor));
                } else {
                    assert_eq!(release, Err(AdmissionError::ContinuationNotCertified));
                }
                assert_eq!(
                    Admission::admit(TEST_CONTINUATIONS, &bytes)
                        .unwrap()
                        .resolve_row(&digest),
                    Ok(&descriptor)
                );
            } else if name.starts_with("advice-fixture_1_")
                || (!cfg!(feature = "test-utils")
                    && suite == KECCAK_HASH_SUITE
                    && descriptor.route == Some(Route::SingleAdvice))
            {
                assert_eq!(release, Err(AdmissionError::RouteUndefined));
            } else {
                assert_eq!(
                    release.unwrap().resolve_row(&digest),
                    Ok(&descriptor),
                    "{name}"
                );
            }
            let scoped = Admission::admit(DescriptorPolicy::experimental(), &bytes).unwrap();
            assert_eq!(scoped.resolve_row(&digest), Ok(&descriptor));
            if descriptor != block {
                assert_eq!(
                    production.resolve_row(&digest),
                    Err(DomainError::NotAdmitted)
                );
                assert_eq!(
                    scoped.resolve_row(&block.digest()),
                    Err(DomainError::NotAdmitted)
                );
            }
            #[cfg(feature = "test-utils")]
            {
                let _ = catalogue_digests.insert(digest);
            }
        }
        assert_eq!(
            fixture_digests,
            rows::test_fixtures_for_suite(suite)
                .unwrap()
                .iter()
                .map(RegistrationDescriptor::digest)
                .collect()
        );
        #[cfg(feature = "test-utils")]
        {
            let catalogue = rows::catalogue_for_suite(suite).unwrap();
            let generated = catalogue
                .iter()
                .map(|(_, row)| row.digest())
                .collect::<BTreeSet<_>>();
            assert_eq!(catalogue.len(), generated.len() + 1);
            let mut aliases = catalogue.iter().filter(|(_, row)| {
                row.fields().configuration.mask() == 3
                    && row.fields().program_modes == 2
                    && row.fields().sizes.trace_bits.count_ones() == 26
            });
            let (left, right) = (aliases.next().unwrap(), aliases.next().unwrap());
            assert_eq!(
                (left.0, right.0),
                ("benchmark", "integer-continuation-benchmark")
            );
            assert_eq!(left.1, right.1);
            for (name, row) in &catalogue {
                assert_eq!(rows::is_node(row), *name == "node");
            }
            assert_eq!(catalogue_digests, generated);
        }
    }
}

pub(crate) fn listed_domains(
) -> impl Iterator<Item = (&'static ContinuationProfile, RegistrationDescriptor)> {
    let vectors: Value = serde_json::from_str(SHARED_VECTORS).unwrap();
    let rows: Vec<_> = vectors["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|vector| decode_vector(vector).1)
        .filter(RegistrationDescriptor::uses_joint_continuation_budget)
        .collect();
    CERTIFIED_PROFILES
        .iter()
        .flat_map(|profile| profile.suites.iter().map(move |&suite| (profile, suite)))
        .map(move |(profile, suite)| {
            let mut matches = rows
                .iter()
                .filter(|row| row.fields().hash_suite == suite && profile.compatible(row.fields()));
            let row = matches.next().unwrap();
            assert!(matches.next().is_none());
            (profile, row.clone())
        })
}

// keep: (e) each listed suite must cover its descriptor at the full horizon and reject larger declarations
#[test]
fn certified_profile_boundaries() {
    let mut blocks = BTreeSet::new();
    for (profile, row) in listed_domains() {
        let fields = row.fields();
        let selected = certified_profile(
            profile.mode,
            fields.configuration.mask(),
            fields.parameter_set,
            profile.log_T,
        )
        .unwrap();
        assert_eq!(selected, profile);
        if rows::production_block(row.hash_suite()).as_ref() == Ok(&row) {
            assert!(blocks.insert((fields.hash_suite, profile.log_T)));
        }
        let cap = profile.n_cap;
        let families = profile.family_bounds;
        let max = *profile.ram_range.end();
        assert_eq!(fields.statement_caps.chunk_count_max, cap);
        assert_eq!(
            fields.sizes.ram_bits,
            exponent_mask(*profile.ram_range.start(), max)
        );
        assert_eq!(families.len(), fields.configuration.family_slots().count());
        let admits =
            |ram, exponents: &[u8], n| selected.admits(Some(ram), [None; 2], Some(exponents), n);
        for ram in profile.ram_range.clone() {
            assert!(admits(ram, families, cap), "{profile:?} {ram}");
        }
        assert!(!admits(max, families, cap + 1));
        let mut oversized = families.to_vec();
        for slot in 0..families.len() {
            oversized[slot] += 1;
            assert!(!admits(max, &oversized, cap));
            oversized[slot] -= 1;
        }
    }
    assert_eq!(blocks.len(), 52);
}

// keep: (d) release Node rows keep their frozen encodings and route selection
#[cfg(not(feature = "test-utils"))]
#[test]
fn release_node_rows_match_frozen_vectors() {
    let vectors: Value = serde_json::from_str(SHARED_VECTORS).unwrap();
    let node = rows::node().unwrap();
    let vector = vectors["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|vector| vector["name"] == "node_64_committed")
        .unwrap();
    let bytes = unhex(vector["canonical_hex"].as_str().unwrap());
    assert_eq!(node.encode(), bytes);
    assert_eq!(
        node.digest().0.as_slice(),
        unhex(vector["digest_hex"].as_str().unwrap())
    );
    let admission = Admission::admit(DescriptorPolicy::release(), &bytes).unwrap();
    assert_eq!(
        admission.advice_row(node.fields().configuration, false),
        Some(&node)
    );
    assert!(node.is_advised_single());
    let mut keccak = node.fields().clone();
    keccak.hash_suite = KECCAK_HASH_SUITE;
    assert_eq!(
        Admission::admit(DescriptorPolicy::release(), &keccak.encode()),
        Err(AdmissionError::RouteUndefined)
    );
}

// keep: (e) the named constructors reject configuration and mode pairs outside the wire catalogue
#[cfg(feature = "test-utils")]
#[test]
fn canonical_catalogue_named_constructor_boundary() {
    use super::rows::NAMED;

    let vectors: Value = serde_json::from_str(SHARED_VECTORS).unwrap();
    let admitted = vectors["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|vector| {
            let fields = &vector["descriptor"];
            let name = vector["name"].as_str().unwrap().split('_').next().unwrap();
            NAMED.iter().find(|(_, label, ..)| *label == name).map(|_| {
                (
                    fields["hash_suite"].as_u64().unwrap() as u16,
                    name,
                    fields["configuration"].as_u64().unwrap(),
                    fields["program_modes"].as_u64().unwrap() as u8,
                )
            })
        })
        .collect::<BTreeSet<_>>();

    for suite in [SHA3_HASH_SUITE, KECCAK_HASH_SUITE] {
        for mask in 0..64 {
            let configuration = Configuration::from_mask(mask).unwrap();
            for &(shape, name, ..) in NAMED {
                for mode in [0, 1, 2, 3, u8::MAX] {
                    let result = shape.row(configuration, mode, suite);
                    if admitted.contains(&(suite, name, configuration.profile_word(), mode)) {
                        assert!(
                            result.is_ok(),
                            "{shape:?} {configuration}/{mode}: {result:?}"
                        );
                    } else {
                        assert_eq!(
                            result,
                            Err(DomainError::Context(
                                "named registration configuration or program mode"
                            )),
                            "{shape:?} {configuration}/{mode}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(feature = "test-utils")]
pub(crate) fn catalogue_preprocessing(
    row: &RegistrationDescriptor,
    advised_memory: Option<&MemoryLayout>,
) -> VerifierPreprocessing<WhirBits> {
    use crate::key::{FamilyEntry, ProgramKey};
    use crate::program::PublicProgram;
    use crate::whir::{
        params::{ParameterSet, Schedule},
        wire::WhirCommitment,
    };
    use binary_jolt_arith::{Bytecode, Layout};
    use common::constants::RAM_START_ADDRESS;
    use jolt_field::{Zero, F128};
    use jolt_program::image::decode::decode_instruction;
    use jolt_riscv::RV64IMAC_JOLT;

    let fields = row.fields();
    let configuration = fields.configuration;
    let policy = if advised_memory.is_some() {
        DescriptorPolicy::release()
    } else if row.uses_joint_continuation_budget() {
        TEST_CONTINUATIONS
    } else {
        DescriptorPolicy::experimental()
    };
    let admission = Admission::admit(policy, &row.encode()).unwrap();
    let (lowest_address, image_start) =
        advised_memory.map_or((RAM_START_ADDRESS - 16, 2), |memory| {
            (
                memory.get_lowest_address(),
                memory.remapped_word_address(RAM_START_ADDRESS).unwrap(),
            )
        });
    if fields.program_modes == 1 {
        let layout = Layout::new_with_configuration(
            if configuration.zicclsm() { 11 } else { 1 },
            configuration.min_log_ram(),
            lowest_address,
            configuration,
        )
        .unwrap();
        let instruction =
            decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
        let mut bytecode = Bytecode::preprocess(&[instruction], &layout).unwrap();
        if advised_memory.is_some() && configuration.ap() {
            bytecode = bytecode.with_continuations().unwrap();
        }
        let program =
            PublicProgram::new(&bytecode, vec![(image_start, 0x6f)], RAM_START_ADDRESS).unwrap();
        return VerifierPreprocessing::public(program, (), &admission);
    }
    let bytecode = 11_usize.max(fields.sizes.bytecode_bits.trailing_zeros() as usize);
    let mut metadata = metadata(configuration, bytecode, 2, 1);
    if advised_memory.is_some() {
        metadata.pc_base = RAM_START_ADDRESS;
        metadata.entry_pc = RAM_START_ADDRESS;
        metadata.lowest_address = lowest_address;
        metadata.image_start = image_start;
        metadata.pad_index = configuration.ap().then_some(metadata.extent);
    }
    metadata.families = FamilyEntry::of(configuration);
    let samples = Schedule::static_table(metadata.geometry)
        .unwrap()
        .commit_samples();
    let key = ProgramKey::new_descriptor(
        &(),
        row.digest(),
        [0; 32],
        metadata,
        WhirCommitment {
            parameters: ParameterSet::UNPREFIXED,
            root: [0; 32],
            samples: vec![F128::zero(); samples],
        },
        &admission,
    )
    .unwrap();
    VerifierPreprocessing::committed(key, (), &admission)
}

mod mutations;

pub(super) fn metadata(
    configuration: Configuration,
    bytecode_bits: usize,
    image_bits: usize,
    extent: u64,
) -> ProgramMetadata {
    ProgramMetadata {
        profile: StaticProfile::new(configuration),
        pc_base: 0,
        entry_pc: 0,
        geometry: StaticGeometry::configured(configuration, bytecode_bits, image_bits).unwrap(),
        extent,
        lowest_address: 0,
        image_start: 0,
        families: Vec::new(),
        pad_index: None,
    }
}

pub(super) fn absent(descriptor: &RegistrationDescriptor) -> Vec<Declaration> {
    descriptor
        .fields()
        .record_domains
        .iter()
        .map(|domain| Declaration {
            key: domain.key,
            key_log_rows_max: domain.key_log_rows_max,
            present: None,
            sponge: None,
        })
        .collect()
}

// keep: (e) binds the hash suite into fixture and production registration digests
#[test]
fn registration_digests_bind_the_hash_suite() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let metadata = metadata(configuration, 4, 4, 16);
    let sha3 = rows::fixture(configuration, 1).unwrap();
    let keccak = rows::fixture_for(configuration, 1, HashSuite::Keccak256).unwrap();
    assert_eq!(sha3.hash_suite(), HashSuite::Sha3_256);
    assert_eq!(keccak.hash_suite(), HashSuite::Keccak256);
    assert_ne!(keccak.digest(), sha3.digest());
    for row in [&sha3, &keccak] {
        assert_eq!(
            row.validate_metadata::<WhirBits>(&metadata, ProgramMode::Public),
            Ok(())
        );
        let mut bytes = row.encode();
        assert_eq!(RegistrationDescriptor::decode(&bytes).as_ref(), Ok(row));
        bytes[6..8].copy_from_slice(&3u16.to_le_bytes());
        assert_eq!(
            RegistrationDescriptor::decode(&bytes),
            Err(DomainError::Unknown("hash suite"))
        );
    }

    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let mut fields = rows::scoped_eth_block(configuration)
        .unwrap()
        .fields()
        .clone();
    fields.hash_suite = KECCAK_HASH_SUITE;
    let keccak = RegistrationDescriptor::new(fields).unwrap();
    assert_eq!(
        Ok(&keccak),
        rows::scoped_eth_block_for(configuration, HashSuite::Keccak256).as_ref()
    );
    let blocks = HashSuite::ALL.map(|suite| rows::scoped_eth_block_for(configuration, suite));
    for [own, other] in [[0, 1], [1, 0]] {
        let (own, other) = (
            blocks[own].as_ref().unwrap(),
            blocks[other].as_ref().unwrap(),
        );
        let production = Admission::admit(TEST_CONTINUATIONS, &own.encode()).unwrap();
        assert_eq!(production.resolve_row(&own.digest()), Ok(own));
        assert_eq!(
            production.resolve_row(&other.digest()),
            Err(DomainError::NotAdmitted)
        );
    }
}

// keep: (e) rejects mismatched descriptor context, declarations and geometry
#[test]
fn membership_checks_declarations_modes_context_and_native_policy() {
    for descriptor in rows::test_fixtures().unwrap() {
        let configuration = descriptor.fields().configuration;
        if !configuration.m() || configuration.xbigint() {
            continue;
        }
        let mode = if descriptor.fields().program_modes == 1 {
            ProgramMode::Public
        } else {
            ProgramMode::Committed
        };
        let dimensions = Dimensions {
            trace_bits: 10,
            ram_bits: 10,
            bytecode_bits: 4,
        };
        let metadata = metadata(configuration, 4, 4, 16);
        let layout = Layout::new_with_configuration(
            usize::from(dimensions.bytecode_bits),
            usize::from(dimensions.ram_bits),
            0,
            configuration,
        )
        .unwrap();
        let families =
            FamilyDescriptor::new(&layout, usize::from(dimensions.trace_bits), &[], &[]).unwrap();
        let mut declarations = absent(&descriptor);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let context = DomainContext {
                dimensions,
                mode,
                role: Role::Single,
                parameter_set: REGISTERED_SET,
                metadata: &metadata,
            };
            assert_eq!(
                descriptor.validate_context::<WhirBits>(&context).is_ok(),
                mode == if descriptor.fields().program_modes == 1 {
                    ProgramMode::Public
                } else {
                    ProgramMode::Committed
                }
            );
        }
        assert_eq!(descriptor.check_compiled_geometry(&families), Ok(()));
        for index in 0..declarations.len() {
            let original = declarations[index];
            let log_rows = if original.key.component_slot == KECCAK_SLOT {
                9
            } else {
                0
            };
            declarations[index].present = Some(PresentRecords {
                log_rows,
                real_records: 1,
            });
            assert!(descriptor
                .validate_declarations(&declarations, dimensions)
                .is_ok());
            declarations[index].present = Some(PresentRecords {
                log_rows,
                real_records: 0,
            });
            assert_eq!(
                descriptor.validate_declarations(&declarations, dimensions),
                Err(DomainError::Declarations)
            );
            declarations[index] = original;
        }
        let mut context = DomainContext {
            dimensions,
            mode,
            role: Role::Single,
            parameter_set: REGISTERED_SET,
            metadata: &metadata,
        };
        let mut fields = descriptor.fields().clone();
        fields.program_modes = 1;
        let public_only = RegistrationDescriptor::new(fields).unwrap();
        context.mode = ProgramMode::Committed;
        assert_eq!(
            public_only.validate_context::<WhirBits>(&context),
            Err(DomainError::Context("program mode"))
        );
        context.mode = mode;
        let mut wrong_metadata = metadata.clone();
        wrong_metadata.profile = StaticProfile::new(Configuration::RV64I);
        let changed = DomainContext {
            metadata: &wrong_metadata,
            ..context
        };
        assert_eq!(
            descriptor.validate_context::<WhirBits>(&changed),
            Err(DomainError::Context("configuration"))
        );
        context.parameter_set = 2;
        assert_eq!(
            descriptor.validate_context::<WhirBits>(&context),
            Err(DomainError::Context("parameter set"))
        );
        context.parameter_set = REGISTERED_SET;
        context.role = Role::First;
        if configuration.ap() {
            assert_eq!(
                descriptor.validate_context::<WhirBits>(&context),
                Err(DomainError::Context("continuation scope"))
            );
        } else {
            descriptor.validate_context::<WhirBits>(&context).unwrap();
        }
        let mut tight_sheets = descriptor.fields().clone();
        tight_sheets.native_policy.native_sheets_max = 0;
        let tight = RegistrationDescriptor::from_fields_unchecked(tight_sheets);
        assert_eq!(
            tight.check_compiled_geometry(&families),
            Err(DomainError::NativeGeometry)
        );
    }
}

// keep: (e) rejects invalid fixture resource ceilings
#[test]
fn fixture_resource_ceilings_are_checked() {
    let descriptor = rows::test_fixtures()
        .unwrap()
        .into_iter()
        .find(|row| row.fields().configuration == Configuration::ALL_ON)
        .unwrap();
    for cap in [
        ResourceCaps {
            tiles: (1 << 16) + 1,
            ..descriptor.fields().caps
        },
        ResourceCaps {
            expanded_coefficients: (1 << 24) + 1,
            ..descriptor.fields().caps
        },
        ResourceCaps {
            pointer_read_entries: (1 << 20) + 1,
            ..descriptor.fields().caps
        },
    ] {
        let mut fields = descriptor.fields().clone();
        fields.caps = cap;
        assert!(RegistrationDescriptor::new(fields).is_err());
    }
}

// keep: (e) rejects sizes and resources beyond implementation limits
#[test]
fn descriptor_limits_follow_the_implementation_owners() {
    let mut fields = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))
        .unwrap()
        .fields()
        .clone();
    let configuration = fields.configuration;
    fields.caps = ResourceCaps {
        tiles: MAX_COMPILATION_TILES,
        expanded_coefficients: MAX_COMPILATION_COEFFICIENT_ENTRIES,
        pointer_read_entries: MAX_POINTER_READ_ENTRIES,
    };
    assert!(RegistrationDescriptor::new(fields.clone()).is_ok());
    let mut changed = fields.clone();
    changed.sizes.bytecode_bits = 1 << (configuration.max_log_bytecode() + 1);
    assert_eq!(
        RegistrationDescriptor::new(changed),
        Err(DomainError::Restriction("bytecode"))
    );
    for (resource, maximum) in [
        ("image", StaticGeometry::MAX_LOG_IMAGE_WORDS.min(32)),
        (
            "static rows",
            StaticGeometry::MAX_SCHEDULED_LOG_ROWS.min(32),
        ),
    ] {
        let mut changed = fields.clone();
        let mask = 1 << (maximum + 1);
        if resource == "image" {
            changed.sizes.image_bits = mask;
        } else {
            changed.sizes.static_row_bits = mask;
        }
        assert_eq!(
            RegistrationDescriptor::new(changed),
            Err(DomainError::Restriction(resource))
        );
    }
    for (resource, maximum) in [
        ("tiles", MAX_COMPILATION_TILES),
        ("expanded coefficients", MAX_COMPILATION_COEFFICIENT_ENTRIES),
        ("pointer reads", MAX_POINTER_READ_ENTRIES),
    ] {
        let mut changed = fields.clone();
        match resource {
            "tiles" => changed.caps.tiles = maximum + 1,
            "expanded coefficients" => changed.caps.expanded_coefficients = maximum + 1,
            _ => changed.caps.pointer_read_entries = maximum + 1,
        }
        assert_eq!(
            RegistrationDescriptor::new(changed),
            Err(DomainError::Restriction(resource))
        );
    }
}

// keep: (e) leaves unknown identities unadmitted
#[test]
fn unknown_identity_is_not_admitted() {
    assert_eq!(
        Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Public)
            .resolve_row(&DescriptorDigest([0; 32])),
        Err(DomainError::NotAdmitted)
    );
}

// keep: (c) the release Node, block suites and fixtures require the current placement certificate
#[test]
fn must_cover_certificate_domains() {
    let full = Configuration::ALL_ON.with(Addon::Xbigint);
    let mut required = vec![rows::node().unwrap()];
    for suite in HashSuite::ALL {
        required.push(rows::scoped_eth_block_for(full, suite).unwrap());
        required.extend(rows::test_fixtures_for_suite(suite.id()).unwrap());
    }
    assert_eq!(required.len(), 159);
    #[cfg(feature = "test-utils")]
    required.push(rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap());
    assert_eq!(
        SOUNDNESS_CERTIFICATE.placement_rule_version,
        PLACEMENT_RULE_VERSION
    );
    for row in required {
        let route = row.route.unwrap();
        assert!(SOUNDNESS_CERTIFICATE.covers(row.fields(), route));
        let stale = Certificate {
            placement_rule_version: 3,
            gr5_export_sha256: [0; 32],
            export_sha256: [0; 32],
        };
        assert!(!stale.covers(row.fields(), route));
        assert_eq!(
            TEST_CONTINUATIONS
                .admit(&row.encode())
                .unwrap()
                .descriptor(),
            &row
        );
    }
}

// keep: (e) an experimental backend cannot use WHIR's certificate even in a test build
#[test]
fn release_refuses_transparent_descriptors() {
    for mode in [1, 2] {
        let mut fields = rows::fixture(Configuration::RV64I, mode)
            .unwrap()
            .fields()
            .clone();
        fields.commitment_backend = 2;
        assert_eq!(
            RegistrationDescriptor::new(fields.clone()),
            Err(DomainError::Unknown("parameter set"))
        );
        fields.parameter_set = 1;
        assert!(DescriptorPolicy::experimental()
            .admit(&fields.encode())
            .is_ok());
        assert_eq!(
            DescriptorPolicy::release().admit(&fields.encode()),
            Err(AdmissionError::RouteUndefined)
        );
    }
}

// keep: (e) a scheme with no backend identity cannot use an admitted WHIR row
#[test]
fn unnamed_scheme_refuses_registration() {
    use crate::statement::tests::FixtureScheme;
    let row = rows::fixture(Configuration::RV64I, 2).unwrap();
    assert_eq!(
        row.validate_metadata::<FixtureScheme<false>>(
            &metadata(Configuration::RV64I, 6, 2, 2),
            ProgramMode::Committed
        ),
        Err(DomainError::Context("commitment backend"))
    );
}
