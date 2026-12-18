use binary_jolt_arith::TraceExponentError;

use super::*;
use crate::admission::descriptor::{exponent_mask, DomainError};
use crate::advice::AdvicePolicy;
use crate::format::RecordBlock;
use crate::key::KeyError;
use crate::program::PublicProgram;
use crate::snapshot::SnapshotIdentity;
use crate::stages::link::keccak_port::KeccakPortShape;
use crate::whir::params::ParameterSet;
use binary_jolt_arith::{
    family::capacity::{RecordEntries, RecordEntry, RecordType},
    integer::MOpcode,
    keccak::KeccakPartition,
};

// keep: (e) rejects invalid configuration-specific dimensions
#[test]
fn configured_statement_dimensions_use_the_admitted_domains() {
    let base = Configuration::RV64I;
    let configurations = [
        (base, 24, 5),
        (base.with(Addon::M), 24, 5),
        (base.with(Addon::Zicclsm), 24, 5),
        (base.with(Addon::Zbc), 24, 5),
        (base.with(Addon::Xgf128), 24, 5),
        (base.with(Addon::Zbc).with(Addon::Xgf128), 24, 5),
        (
            base.with(Addon::M)
                .with(Addon::Zicclsm)
                .with(Addon::Zbc)
                .with(Addon::Xgf128),
            24,
            5,
        ),
        (Configuration::ALL_ON, 24, 5),
    ];
    for (configuration, max_bytecode, min_ram) in configurations {
        for b in [1, max_bytecode] {
            for a in [min_ram, 32] {
                let layout = check_layout(b, a, 0, configuration).unwrap();
                assert_eq!(layout.configuration(), configuration);
            }
        }
        assert!(
            matches!(
                check_layout(max_bytecode + 1, min_ram, 0, configuration),
                Err(BinaryJoltVerifierError::Layout(LayoutError::LogSizeOutOfRange {
                    name: "log_K_bytecode",
                    log_size,
                })) if log_size == max_bytecode + 1
            ),
            "{configuration}"
        );
        assert!(
            matches!(
                check_layout(1, min_ram - 1, 0, configuration),
                Err(BinaryJoltVerifierError::RamExponentTooSmall { log_K_ram })
                    if log_K_ram == min_ram - 1
            ),
            "{configuration}"
        );
        assert!(
            matches!(
                check_layout(1, 33, 0, configuration),
                Err(BinaryJoltVerifierError::Layout(
                    LayoutError::RamExponentTooLarge { log_K_ram: 33 }
                ))
            ),
            "{configuration}"
        );
    }
}

// keep: (e) rejects final PCs outside the configured program range
#[test]
fn configured_final_pc_keeps_padding_only_without_expansion_rows() {
    let base = Configuration::RV64I;
    for configuration in [
        base.with(Addon::M),
        base.with(Addon::Zbc),
        base.with(Addon::Zicclsm),
    ] {
        assert_eq!(
            check_final_pc(&Grid::for_configuration(0x100, 3, configuration), 4, 0x13c).unwrap(),
            15
        );
        assert!(matches!(
            check_final_pc(&Grid::for_configuration(0x100, 3, configuration), 4, 0x140),
            Err(BinaryJoltVerifierError::FinalPcPastRange { .. })
        ));
    }
    for configuration in [
        base.with(Addon::Xgf128),
        base.with(Addon::Zbc).with(Addon::Xgf128),
        base.with(Addon::M)
            .with(Addon::Zicclsm)
            .with(Addon::Zbc)
            .with(Addon::Xgf128),
        Configuration::ALL_ON,
    ] {
        assert_eq!(
            check_final_pc(&Grid::for_configuration(0x100, 3, configuration), 4, 0x108).unwrap(),
            2
        );
        for final_pc in [0x10c, 0x110, 0x13c] {
            assert!(
                matches!(
                    check_final_pc(&Grid::for_configuration(0x100, 3, configuration), 4, final_pc),
                    Err(BinaryJoltVerifierError::FinalPcPastExtent {
                        final_pc: rejected,
                        pc_base: 0x100,
                        extent: 3,
                    }) if rejected == final_pc
                ),
                "{configuration}"
            );
        }
        assert!(matches!(
            check_final_pc(&Grid::for_configuration(0x100, 3, configuration), 4, 0x10d),
            Err(BinaryJoltVerifierError::FinalPcMisaligned { final_pc: 0x10d })
        ));
        assert!(matches!(
            check_final_pc(&Grid::for_configuration(0x100, 3, configuration), 4, 0xfc),
            Err(BinaryJoltVerifierError::FinalPcBelowBase {
                final_pc: 0xfc,
                pc_base: 0x100,
            })
        ));
        let mut metadata = preprocess_code(0x100, 2).program().metadata().clone();
        metadata.profile = StaticProfile::new(configuration);
        metadata.families = FamilyEntry::of(configuration);
        metadata.entry_pc = 0x100;
        metadata.validate().unwrap();
        metadata.entry_pc = 0x10d;
        assert!(matches!(metadata.validate(), Err(KeyError::PcAlignment)));
    }
}

// keep: (e) rejects invalid Keccak statement dimensions before proof processing; (c) a port key places m_K = e − 1 = 9 records and admits family 512 on those rectangles
#[test]
fn statement_admits_keccak_and_checks_the_registered_ram_domain() {
    use crate::whir::error::WhirError;
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let statement = statement(MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        max_output_size: 16,
        stack_size: 8,
        heap_size: 512,
        program_size: Some(8),
    });
    let lowest = statement.device.memory_layout.get_lowest_address();
    let layout =
        Layout::new_with_configuration(6, configuration.min_log_ram(), lowest, configuration)
            .unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
    let metadata = ProgramMetadata {
        pad_index: None,
        profile: StaticProfile::new(configuration),
        pc_base: bytecode.pc_base(),
        entry_pc: bytecode.pc_base(),
        geometry: StaticGeometry::for_image_words(configuration, 6, 0).unwrap(),
        extent: bytecode.extent(),
        lowest_address: lowest,
        image_start: 4,
        families: FamilyEntry::of(configuration),
    };
    let preprocessing = committed_fixture(metadata);
    assert!(matches!(
        CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            TraceExponent::literal::<1>(),
            0,
            RAM_START_ADDRESS
        ),
        Err(BinaryJoltVerifierError::Descriptor(DomainError::Dimension(
            "RAM"
        )))
    ));
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::literal::<1>(),
        configuration.min_log_ram() as u8,
        RAM_START_ADDRESS,
    )
    .unwrap();
    assert_eq!(checked.layout().configuration(), configuration);
    assert_eq!(checked.layout().log_sheets(), 0);
    assert_eq!(checked.families().keccak_ports(), []);
    let present = CheckedInputs::of_header(
        &preprocessing,
        &statement,
        TraceExponent::literal::<10>(),
        configuration.min_log_ram() as u8,
        &[0, 10],
        RAM_START_ADDRESS,
    )
    .unwrap();
    let table = present.families().keccak_ports().first().unwrap();
    assert_eq!(table.shape.record_bits(), 9);
    assert_eq!(
        table.shape,
        KeccakPortShape::new(
            KeccakPartition::Sponge,
            1 << 9,
            present.log_T(),
            present.layout()
        )
        .unwrap()
        .unwrap()
    );
    let placed: Vec<_> = (table.rects.iter())
        .map(|rect| rect.log_columns + rect.log_rows)
        .collect();
    assert_eq!(placed, table.shape.exponents());
    let families = present.port_families().families();
    assert_eq!(families.len(), 1);
    assert_eq!(families[0].id, 513);
    assert_eq!(families[0].rects, table.rects);
    assert!(matches!(
        ParameterSet::trace(255),
        Err(WhirError::UnsupportedParameterSet { id: 255 })
    ));
}

fn admit_records<'a>(
    preprocessing: &'a VerifierPreprocessing<FixtureScheme>,
    statement: &'a Statement,
    log_t: u8,
    records: &RecordEntries,
) -> Result<CheckedInputs<'a, FixtureScheme>, BinaryJoltVerifierError> {
    let config = preprocessing.program().metadata().profile.configuration();
    let kind = if config.m() {
        ProofKind::Integer
    } else {
        ProofKind::RegisteredNative
    };
    let mut wire = Vec::new();
    kind.write(&mut wire);
    wire.extend(preprocessing.descriptor_digest().unwrap().0);
    wire.extend([log_t, config.min_log_ram() as u8]);
    RecordBlock::All.write(records, &mut wire);
    wire.extend(RAM_START_ADDRESS.to_le_bytes());
    wire.resize(wire.len().next_multiple_of(8), 0);
    crate::proof::admit(&wire, preprocessing, statement, AdvicePolicy::Permit, None)
        .map(|(_, checked)| checked)
}

// keep: (e) both Keccak partitions and zero-live reservations consume the same trace budget
#[test]
fn aggregate_record_charge() {
    let statement = heap_statement();
    let short = |b| RecordEntry::new(RecordType::Keccak(KeccakPartition::Short), b, None).unwrap();
    let sponge = RecordEntry::new(RecordType::Keccak(KeccakPartition::Sponge), 512, None).unwrap();
    let mul = RecordEntry::new(RecordType::M(MOpcode::MUL), 1, Some(0)).unwrap();
    let native = Configuration::RV64I.with(Addon::Xkeccak);
    for (config, second) in [(native, sponge), (native.with(Addon::M), mul)] {
        let prep = keyed(config, FamilyEntry::of(config), &statement);
        for b in [1024 - second.capacity(), 1024] {
            let records = RecordEntries::new([short(b), second]).unwrap();
            let wire = admit_records(&prep, &statement, 10, &records);
            let context = CheckedInputs::of_record_header(
                &prep,
                &statement,
                TraceExponent::literal::<10>(),
                config.min_log_ram() as u8,
                records.clone(),
                RAM_START_ADDRESS,
                false,
            );
            for result in [wire, context] {
                if b == 1024 {
                    assert!(matches!(
                        result,
                        Err(BinaryJoltVerifierError::InvalidHeader(
                            DomainError::Resource("live cycles")
                        ))
                    ));
                } else {
                    let checked = result.unwrap();
                    assert_eq!(checked.records().unwrap(), &records);
                    if config.m() {
                        let placement = checked.families().integer_placement().unwrap();
                        assert_eq!(placement.capacities()[MOpcode::MUL as usize], 1);
                        assert_eq!(placement.counts()[MOpcode::MUL as usize], 0);
                    }
                }
            }
        }
    }
}

// keep: (b) a singleton fits a 32-cycle trace even though GKR batches at least 512 calls
#[test]
fn singleton_keccak_placement() {
    let statement = heap_statement();
    let config = Configuration::RV64I.with(Addon::Xkeccak);
    let prep = keyed(config, FamilyEntry::of(config), &statement);
    let short = RecordType::Keccak(KeccakPartition::Short);
    let records = RecordEntries::new([RecordEntry::new(short, 1, None).unwrap()]).unwrap();
    let checked = admit_records(&prep, &statement, 5, &records).unwrap();
    let families = checked.families();
    let table = families.keccak_ports().first().unwrap();
    assert_eq!(table.shape.capacity(), 1);
    assert_eq!(table.shape.record_bits(), 0);
    assert!(table
        .rects
        .iter()
        .map(|r| r.log_columns + r.log_rows)
        .eq(table.shape.exponents()));
    assert_eq!(checked.port_families().families()[0].rects, table.rects);
    assert_eq!(families.keccak_native_shape().unwrap().unwrap().n(), 512);
    assert!(checked.records().unwrap().statement_words().eq([1, 257]));
}

// keep: (b) partial flag tables retain each rank span through integer layout and cache hits
#[test]
fn partial_flag_prefix() {
    let statement = heap_statement();
    let config = Configuration::RV64I.with(Addon::Zicclsm).with(Addon::M);
    let prep = keyed(config, FamilyEntry::of(config), &statement);
    let mut previous = None;
    for capacity in [3, 4, 3] {
        let records = RecordEntries::new([
            RecordEntry::new(RecordType::StraddleLoad(0), capacity, Some(capacity)).unwrap(),
            RecordEntry::new(RecordType::M(MOpcode::MUL), 1, Some(1)).unwrap(),
        ])
        .unwrap();
        let checked = admit_records(&prep, &statement, 10, &records).unwrap();
        let families = checked.families();
        assert_eq!(families.records().unwrap().as_ref(), &records);
        let placement = families.straddle_rectangles().unwrap();
        assert_eq!(
            placement[0].table.piece_count(1),
            capacity.count_ones() as usize
        );
        if let Some(words) = &previous {
            assert_eq!(*words == families.words(), capacity == 3);
        } else {
            previous = Some(families.words());
        }
    }
}

fn full_capacity(metadata: ProgramMetadata) -> VerifierPreprocessing<FixtureScheme> {
    let configuration = metadata.profile.configuration();
    let mut fields = rows::fixture(configuration, 2).unwrap().fields().clone();
    fields.sizes.trace_bits |= 1 << LOG_T_MAX;
    fields.sizes.bytecode_bits |= 1 << 24;
    fields.sizes.ram_bits |= 1 << 24;
    fields.sizes.committed_row_bits |= 1 << LOG_T_MAX;
    for domain in &mut fields.record_domains {
        domain.present_log_rows = exponent_mask(0, 24);
        domain.key_log_rows_max = 24;
        domain.max_real_records = 1 << 24;
    }
    let row = RegistrationDescriptor::new(fields).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    committed_under(metadata, &admission)
}

// keep: (a) Keccak statement admission supports its full trace capacity
#[test]
fn checked_keccak_admits_full_capacity_geometry() {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let statement = statement(MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        max_output_size: 16,
        stack_size: 8,
        heap_size: 8 << 20,
        program_size: Some(8),
    });
    let log_T = TraceExponent::literal::<LOG_T_MAX>();
    let lowest = statement.device.memory_layout.get_lowest_address();
    let metadata = ProgramMetadata {
        profile: StaticProfile::new(configuration),
        pc_base: RAM_START_ADDRESS,
        entry_pc: RAM_START_ADDRESS,
        geometry: StaticGeometry::configured(configuration, 20, 2).unwrap(),
        extent: 1,
        pad_index: None,
        lowest_address: lowest,
        image_start: 4,
        families: FamilyEntry::of(configuration),
    };
    let preprocessing = full_capacity(metadata);
    let checked = CheckedInputs::of_header(
        &preprocessing,
        &statement,
        log_T,
        20,
        &[0, 25],
        RAM_START_ADDRESS,
    )
    .unwrap();
    assert_eq!(checked.layout().log_sheets(), 0);
    assert_eq!(
        checked
            .families()
            .keccak_ports()
            .first()
            .unwrap()
            .shape
            .record_bits(),
        24
    );
}

// keep: (e) rejects image segments crossing RAM or the I/O region
#[test]
fn configured_image_region_boundaries_are_exact() {
    let base = Configuration::RV64I;
    // A heap of 512 bytes admits `K_ram = 64`; the I/O region ends at word 4.
    let honest = statement(MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        max_output_size: 16,
        stack_size: 8,
        heap_size: 512,
        program_size: Some(8),
    });
    let lowest = honest.device.memory_layout.get_lowest_address();
    for (configuration, log_K_bytecode) in [
        (base, 4),
        (base.with(Addon::Zicclsm), 11),
        (base.with(Addon::Zbc), 4),
        (base.with(Addon::Xgf128), 4),
        (base.with(Addon::Zbc).with(Addon::Xgf128), 4),
    ] {
        let layout = Layout::new_with_configuration(
            log_K_bytecode,
            configuration.min_log_ram(),
            lowest,
            configuration,
        )
        .unwrap();
        let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
        let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
        let check = |log_K_ram: u8, m: usize, start: u64| {
            let metadata = ProgramMetadata {
                pad_index: None,
                profile: StaticProfile::new(configuration),
                pc_base: bytecode.pc_base(),
                entry_pc: bytecode.pc_base(),
                geometry: StaticGeometry::configured(configuration, log_K_bytecode, m).unwrap(),
                extent: bytecode.extent(),
                lowest_address: lowest,
                image_start: start,
                families: FamilyEntry::of(configuration),
            };
            let preprocessing = committed_fixture(metadata);
            CheckedInputs::of_statement(
                &preprocessing,
                &honest,
                TraceExponent::literal::<1>(),
                log_K_ram,
                RAM_START_ADDRESS,
            )
            .map(|_| ())
        };
        let min_log_ram = u8::try_from(configuration.min_log_ram()).unwrap();
        for log_K_ram in [min_log_ram, 6] {
            let ram_K = 1_u64 << log_K_ram;
            for m in [2, 3] {
                let words = 1_u64 << m;
                for start in [4, ram_K - words] {
                    assert!(
                        check(log_K_ram, m, start).is_ok(),
                        "{configuration} a={log_K_ram} m={m} s={start}"
                    );
                }
                assert!(
                    matches!(
                        check(log_K_ram, m, 3),
                        Err(BinaryJoltVerifierError::ImageInsideIo { index: 3 })
                    ),
                    "{configuration} a={log_K_ram} m={m}"
                );
                let outside = ram_K - words + 1;
                assert!(
                    matches!(
                        check(log_K_ram, m, outside),
                        Err(BinaryJoltVerifierError::ImageOutsideRam { index })
                            if index == outside
                    ),
                    "{configuration} a={log_K_ram} m={m}"
                );
            }
        }
    }
}

// keep: (e) rejects tall tables above the row exponent limit
#[test]
fn statement_rejects_excessive_tall_table_row_exponent() {
    let layout = Layout::new(24, 24, 0).unwrap();
    assert_eq!(check_row_exponent(32, &layout).unwrap(), 32);
    let two_sheets = Layout::new(8, 29, 0)
        .unwrap()
        .with_read_address_counts(2, 5)
        .unwrap();
    let admitted = FamilyDescriptor::new(&two_sheets, 31, &[], &[]).unwrap();
    assert_eq!(check_row_exponent(31, admitted.layout()).unwrap(), 32);
    assert_eq!(admitted.placement().log_rows(), 32);
    assert!(matches!(
        check_row_exponent(33, &layout),
        Err(BinaryJoltVerifierError::RowExponentTooLarge { log_rows: 33 })
    ));
}

// keep: (a) binary family statements admit the full trace domain
#[test]
fn selected_binary_layout_admits_the_largest_trace() {
    for addon in [Addon::Zbc, Addon::Xgf128] {
        let configuration = Configuration::RV64I.with(addon);
        let statement = statement(MemoryConfig {
            max_input_size: 0,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 16,
            stack_size: 8,
            heap_size: 1 << 27,
            program_size: Some(8),
        });
        let log_T = TraceExponent::literal::<LOG_T_MAX>();
        let lowest = statement.device.memory_layout.get_lowest_address();
        let native = Layout::new_with_configuration(24, 24, lowest, configuration).unwrap();
        assert_eq!(native.log_sheets(), 0);
        let metadata = ProgramMetadata {
            profile: StaticProfile::new(configuration),
            pc_base: RAM_START_ADDRESS,
            entry_pc: RAM_START_ADDRESS,
            geometry: StaticGeometry::configured(configuration, 24, 2).unwrap(),
            extent: 1,
            lowest_address: lowest,
            image_start: 4,
            families: FamilyEntry::of(configuration),
            pad_index: None,
        };
        let preprocessing = full_capacity(metadata);
        let checked = CheckedInputs::of_header(
            &preprocessing,
            &statement,
            log_T,
            24,
            &[1],
            RAM_START_ADDRESS,
        )
        .unwrap();
        assert_eq!(checked.layout().log_sheets(), 0);
        assert_eq!(checked.families().placement().log_rows(), 31);
        let empty = CheckedInputs::of_header(
            &preprocessing,
            &statement,
            log_T,
            24,
            &[0],
            RAM_START_ADDRESS,
        )
        .unwrap();
        assert!(empty.families().first_present().is_none());
        assert_eq!(empty.layout(), &native);
        assert_eq!(empty.families().placement().log_rows(), 31);
    }
}

// keep: (e) rejects unsupported trace and RAM sizes
#[test]
fn statement_rejects_unsupported_trace_and_ram_dimensions() {
    let statement = small_statement();
    let preprocessing = preprocess(&statement, vec![(4, 0x6f)]);
    let mut proof = fixture_header();
    proof.log_T = TraceExponent::literal::<0>();
    assert!(matches!(
        check(&preprocessing, &statement, &proof),
        Err(BinaryJoltVerifierError::TraceExponentZero)
    ));
    proof.log_T = TraceExponent::literal::<1>();
    for log_ram in [4, 62] {
        proof.log_K_ram = log_ram;
        assert!(matches!(
            check(&preprocessing, &statement, &proof),
            Err(BinaryJoltVerifierError::Descriptor(DomainError::Dimension(
                "RAM"
            )))
        ));
    }
    assert!(matches!(
        check_layout(1, 4, 0, Configuration::RV64I),
        Err(BinaryJoltVerifierError::RamExponentTooSmall { log_K_ram: 4 })
    ));
    assert!(matches!(
        check_layout(1, 62, 0, Configuration::RV64I),
        Err(BinaryJoltVerifierError::Layout(
            LayoutError::RamExponentTooLarge { log_K_ram: 62 }
        ))
    ));
    proof.log_K_ram = 6;
    let near_limit = preprocess_at(u64::MAX - 255, &[(4, 0x6f)]);
    assert!(matches!(
        check(&near_limit, &statement, &proof),
        Err(BinaryJoltVerifierError::RamRangeOverflow)
    ));
    assert!(matches!(
        check(&preprocessing, &statement, &proof),
        Err(BinaryJoltVerifierError::RamTooLarge)
    ));
}

// keep: (e) rejects unexpected advice and noncanonical memory
#[test]
fn statement_rejects_advice_and_noncanonical_memory_regions() {
    let honest = small_statement();
    let preprocessing = preprocess(&honest, vec![(4, 0x6f)]);
    let proof = fixture_header();
    for trusted in [true, false] {
        let mut statement = honest.clone();
        if trusted {
            statement.device.trusted_advice.push(1);
        } else {
            statement.device.untrusted_advice.push(1);
        }
        assert!(matches!(
            check(&preprocessing, &statement, &proof),
            Err(BinaryJoltVerifierError::AdviceNotEmpty)
        ));
    }
    let mut empty_mask = honest.clone();
    empty_mask.device.memory_layout.input_start = RAM_START_ADDRESS;
    empty_mask.device.memory_layout.input_end = RAM_START_ADDRESS;
    empty_mask.device.memory_layout.output_start = RAM_START_ADDRESS - 8;
    empty_mask.device.memory_layout.output_end = RAM_START_ADDRESS - 8;
    let mut overlapping = statement(MemoryConfig {
        max_input_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        max_output_size: 16,
        stack_size: 8,
        heap_size: 8,
        program_size: Some(8),
    });
    overlapping.device.memory_layout.output_start = overlapping.device.memory_layout.input_start;
    overlapping.device.memory_layout.output_end = overlapping.device.memory_layout.input_end;
    let mut unaligned = honest.clone();
    unaligned.device.memory_layout.input_start += 1;
    for statement in [empty_mask, overlapping, unaligned] {
        assert!(matches!(
            check(&preprocessing, &statement, &proof),
            Err(BinaryJoltVerifierError::NonCanonicalMemoryLayout)
        ));
    }
}

// keep: (e) rejects malformed public memory, I/O and final PCs
#[test]
fn statement_rejects_base_segments_io_image_and_final_pc() {
    let honest = small_statement();
    let preprocessing = preprocess(&honest, vec![(4, 0x6f)]);
    let mut proof = fixture_header();
    let wrong_base = preprocess_at(RAM_START_ADDRESS - 24, &[(4, 0x6f)]);
    assert!(matches!(
        check(&wrong_base, &honest, &proof),
        Err(BinaryJoltVerifierError::LowestAddressMismatch)
    ));
    let mut input = honest.clone();
    input.device.inputs.push(1);
    assert!(matches!(
        check(&preprocessing, &input, &proof),
        Err(BinaryJoltVerifierError::InputsTooLong)
    ));
    let mut output = honest.clone();
    output.device.outputs = vec![1; 17];
    assert!(matches!(
        check(&preprocessing, &output, &proof),
        Err(BinaryJoltVerifierError::OutputsTooLong)
    ));
    let large_io = statement(MemoryConfig {
        max_input_size: 512,
        ..MemoryConfig {
            max_input_size: 0,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 0,
            stack_size: 8,
            heap_size: 8,
            program_size: Some(8),
        }
    });
    let large_preprocessing = preprocess(&large_io, vec![(128, 0x6f)]);
    assert!(matches!(
        check(&large_preprocessing, &large_io, &proof),
        Err(BinaryJoltVerifierError::IoRangeTooLarge)
    ));
    // Exact lower and upper image region boundaries, committed program check 6.
    for start in [4, 28] {
        let preprocessing = preprocess(&honest, vec![(start, 0x6f)]);
        assert!(check(&preprocessing, &honest, &proof).is_ok());
    }
    let image_inside_io = preprocess(&honest, vec![(3, 0x6f)]);
    assert!(matches!(
        check(&image_inside_io, &honest, &proof),
        Err(BinaryJoltVerifierError::ImageInsideIo { index: 3 })
    ));
    let image_outside_ram = preprocess(&honest, vec![(29, 0x6f)]);
    assert!(matches!(
        check(&image_outside_ram, &honest, &proof),
        Err(BinaryJoltVerifierError::ImageOutsideRam { index: 29 })
    ));
    proof.final_pc = RAM_START_ADDRESS + 4;
    assert!(check(&preprocessing, &honest, &proof).is_ok());
    proof.final_pc = RAM_START_ADDRESS + 2;
    assert!(matches!(
        check(&preprocessing, &honest, &proof),
        Err(BinaryJoltVerifierError::FinalPcMisaligned { .. })
    ));
}

/// The image starts at `RAM_START_ADDRESS`, so a nonzero image word in either
/// I/O gap word is rejected in both program modes.
// keep: (e) rejects image words in the I/O gap in both modes
#[test]
fn image_words_in_the_io_gap_are_rejected_in_both_modes() {
    let honest = small_statement();
    let layout = &honest.device.memory_layout;
    let gap = layout.remapped_word_address(layout.io_end).unwrap()
        ..layout.remapped_word_address(RAM_START_ADDRESS).unwrap();
    assert_eq!(gap, 2..4);
    let bytecode = bytecode(layout.get_lowest_address());
    for index in gap {
        let image = vec![(index, 0x6f), (4, 0x6f)];
        let admission =
            Admission::fixture::<FixtureScheme>(Configuration::RV64I, ProgramMode::Public);
        let public = VerifierPreprocessing::<FixtureScheme>::public(
            PublicProgram::new(&bytecode, image.clone(), bytecode.pc_base()).unwrap(),
            (),
            &admission,
        )
        .with_descriptor(admission.selected_row().digest())
        .unwrap();
        for preprocessing in [public, preprocess(&honest, image)] {
            assert!(matches!(
                CheckedInputs::of_statement(&preprocessing, &honest, TraceExponent::literal::<1>(), 5, RAM_START_ADDRESS),
                Err(BinaryJoltVerifierError::ImageInsideIo { index: found }) if found == index
            ));
        }
    }
}

// keep: (e) only the admitted widths of columns and compressed rounds fit exactly
#[test]
fn admitted_widths_consume_exactly_one_vector_or_round() {
    for fields in [255, 257] {
        let bytes = vec![0; 16 * fields];
        let mut stream = Stream::new(&bytes, 0);
        assert!(stream.vector(256).and_then(|_| stream.finish()).is_err());
    }
    for coefficients in [0, 4, 2] {
        let bytes = vec![0; 16 * coefficients];
        let mut stream = Stream::new(&bytes, 0);
        assert!(stream.round(3, None).and_then(|_| stream.finish()).is_err());
    }
}

// keep: (a) public input extraction excludes reserved advice addresses
#[test]
fn input_words_contains_only_public_inputs_with_advice_capacity() {
    let mut statement = statement(MemoryConfig {
        max_input_size: 16,
        max_trusted_advice_size: 16,
        max_untrusted_advice_size: 0,
        max_output_size: 8,
        stack_size: 8,
        heap_size: 8,
        program_size: Some(8),
    });
    statement.device.inputs = vec![7, 0, 0, 0, 0, 0, 0, 0, 0];
    statement.device.outputs = vec![9];
    let preprocessing = preprocess(&statement, vec![(8, 0x6f)]);
    let checked = fixture_header()
        .checked(&preprocessing, &statement)
        .unwrap();
    assert_eq!(checked.input_words(), [(2, 7)]);
    assert_eq!(checked.io().io_mask_start, 2);
    assert_eq!(checked.io().io_mask_end, 5);

    for (bytes, expected) in [
        (vec![], vec![]),
        (vec![0; 9], vec![]),
        (vec![0, 0, 0, 0, 0, 0, 0, 0, 5], vec![(3, 5)]),
        (vec![1, 2], vec![(2, 0x0201)]),
    ] {
        statement.device.inputs = bytes;
        let checked = fixture_header()
            .checked(&preprocessing, &statement)
            .unwrap();
        assert_eq!(checked.input_words(), expected);
    }
}

// keep: (e) rejects production integer routes within fixture admission
#[cfg(feature = "test-utils")]
#[test]
fn production_integer_routes_remain_pending_inside_fixture_admission() {
    use crate::admission::descriptor::{rows, DomainError};
    use crate::admission::Admission;
    use crate::admission::DescriptorPolicy;
    use crate::format::ProofKind;
    use crate::program::PublicProgram;

    for configuration in Configuration::ALL
        .into_iter()
        .filter(|configuration| configuration.m())
    {
        let statement = heap_statement();
        let log_T = TraceExponent::literal::<5>();
        let lowest = statement.device.memory_layout.get_lowest_address();
        let layout =
            Layout::new_with_configuration(11, configuration.min_log_ram(), lowest, configuration)
                .unwrap();
        let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
        let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
        let row = rows::fixture(configuration, 1).unwrap();
        for admission in [
            Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap(),
            Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        ] {
            let preprocessing = VerifierPreprocessing::<FixtureScheme>::public(
                PublicProgram::new(&bytecode, Vec::new(), bytecode.pc_base()).unwrap(),
                (),
                &admission,
            );
            let ram = u8::try_from(
                compute_max_ram_k(&statement.device.memory_layout)
                    .unwrap()
                    .ilog2(),
            )
            .unwrap();
            let exponents =
                vec![
                    0;
                    FamilyEntry::exponent_entries(&preprocessing.program().metadata().families)
                        .count()
                ];
            let mut prefix = Vec::new();
            ProofKind::Integer.write(&mut prefix);
            prefix.extend([0xff; 32]);
            let pending = |error: Option<BinaryJoltVerifierError>| {
                assert!(matches!(
                    error,
                    Some(BinaryJoltVerifierError::Descriptor(
                        DomainError::NotAdmitted
                    ))
                ));
            };
            {
                assert_eq!(
                    preprocessing.integer_registration().err(),
                    Some(DomainError::NotAdmitted)
                );
                pending(
                    CheckedInputs::of_statement(
                        &preprocessing,
                        &statement,
                        log_T,
                        ram,
                        RAM_START_ADDRESS,
                    )
                    .err(),
                );
                pending(
                    CheckedInputs::of_header(
                        &preprocessing,
                        &statement,
                        log_T,
                        ram,
                        &exponents,
                        RAM_START_ADDRESS,
                    )
                    .err(),
                );
                pending(fixture_header().checked(&preprocessing, &statement).err());
                pending(crate::proof::inspect(&prefix, &preprocessing, &statement).err());
            }
        }
    }
}

// keep: (e) chunk verification bounds the real cycle count by the trace exponent
#[test]
fn chunk_verification_rejects_a_real_cycle_count_above_the_trace() {
    let mut statement = small_statement();
    let preprocessing = preprocess(&statement, vec![(4, 0x6f)]);
    use crate::admission::descriptor::envelope::REGISTERED_PREFIX_BYTES;
    let mut proof = fixture_bytes(committed_shape());
    let trace_bits = preprocessing
        .admission()
        .selected_row()
        .fields()
        .sizes
        .trace_bits;
    let log_t = u8::try_from(trace_bits.ilog2()).unwrap();
    statement.continuation = Some(Continuation::First {
        pc_in: RAM_START_ADDRESS,
        t_c: (1 << log_t) + 1,
        pc_out: RAM_START_ADDRESS,
        r_out: vec![0; 32],
        snapshot_out: SnapshotIdentity::new(5, [0; 32], None).unwrap(),
    });
    use crate::verifier::{verify, Chunk, VerifyRequest};
    let mut check = |exponent| {
        proof[REGISTERED_PREFIX_BYTES] = exponent;
        verify(VerifyRequest::chunk_bytes(
            &preprocessing,
            &statement,
            &proof,
            Chunk::default(),
        ))
    };
    assert!(matches!(
        check(LOG_T_MAX),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::Descriptor(DomainError::Dimension("trace"))
        ))
    ));
    assert!(matches!(
        check(log_t),
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 2 })
    ));
}

/// A committed key of `small_statement`'s layout whose PC range is
/// `[pc_base, pc_base + 4 extent)`.
fn preprocess_code(pc_base: u64, extent: u64) -> VerifierPreprocessing<FixtureScheme> {
    let metadata = ProgramMetadata {
        pad_index: None,
        profile: StaticProfile::RV64I,
        pc_base,
        entry_pc: pc_base,
        geometry: StaticGeometry::for_image_words(Configuration::RV64I, 1, 1).unwrap(),
        extent,
        lowest_address: small_statement().device.memory_layout.get_lowest_address(),
        image_start: 4,
        families: Vec::new(),
    };
    committed_fixture(metadata)
}

// keep: (e) code below the lowest RAM address or past the RAM domain is rejected
#[test]
fn pc_range_outside_the_ram_domain_is_rejected() {
    let honest = small_statement();
    let lowest = honest.device.memory_layout.get_lowest_address();
    let domain_end = lowest + 8 * 32;
    for (pc_base, extent) in [(lowest - 4, 1), (domain_end - 4, 2)] {
        let mut proof = fixture_header();
        proof.final_pc = pc_base;
        assert!(matches!(
            check(&preprocess_code(pc_base, extent), &honest, &proof),
            Err(BinaryJoltVerifierError::CodeOutsideRam { pc_base: p, extent: e })
                if (p, e) == (pc_base, extent)
        ));
    }
}

// keep: (a) code that ends exactly at the RAM domain end is admitted
#[test]
fn pc_range_ending_at_the_ram_domain_end_is_admitted() {
    let honest = small_statement();
    let lowest = honest.device.memory_layout.get_lowest_address();
    let pc_base = lowest + 8 * 32 - 8;
    let mut proof = fixture_header();
    proof.final_pc = pc_base;
    check(&preprocess_code(pc_base, 2), &honest, &proof).unwrap();
}

// keep: (e) the raw family-descriptor entry rejects a trace exponent above the cap
#[test]
fn family_descriptor_rejects_a_raw_trace_exponent_above_the_cap() {
    let layout = Layout::new(24, 24, 0).unwrap();
    assert!(matches!(
        FamilyDescriptor::new(&layout, 32, &[], &[]),
        Err(BinaryJoltVerifierError::TraceExponentTooLarge(
            TraceExponentError { log_t: 32 }
        ))
    ));
    assert!(FamilyDescriptor::new(&layout, 31, &[], &[]).is_ok());
}
