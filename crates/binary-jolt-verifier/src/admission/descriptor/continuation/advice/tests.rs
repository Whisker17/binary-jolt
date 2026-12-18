#![expect(
    clippy::unwrap_used,
    reason = "bounded registration fixtures and frozen protocol vectors"
)]

mod corpus;
mod identity_checks;

use super::super::super::admission::CONTINUATION_ADVICE_CHUNK_CAP;
use super::*;
use crate::admission::{AdmissionError, DescriptorPolicy};
use crate::hash_suite::HashSuite;
use crate::snapshot::SNAPSHOT_BITS_MAX;
#[cfg(feature = "test-utils")]
use crate::statement::PinnedContinuationGeometry;
use crate::{
    admission::{
        bounds::CompilationBound,
        descriptor::{admission::Admission, rows},
    },
    advice::{check_context, check_trace_context, AdviceError},
    bitz::{
        bigint::BigintHeader,
        plan::{BitzVersion, IntegerClass},
    },
    commitment::StaticGeometry,
    continuation::{Continuation, Role},
    error::BinaryJoltVerifierError,
    format::FormatError,
    key::{FamilyEntry, ProgramKey, ProgramMetadata, StaticProfile},
    preprocessing::VerifierPreprocessing,
    snapshot::SnapshotIdentity,
    stages::link::keccak_port::KeccakPortShape,
    statement::{CheckedInputs, Statement},
    whir::{
        params::{ParameterSet, Schedule},
        wire::WhirCommitment,
        WhirBits,
    },
};
use crate::{bitz::piop::IntegerLayout, stages::link::binary::descriptor::KeccakRecordShape};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{
    integer::{placement::RecordPlacement, MOpcode, RecordLayout, M_RECORD_BITS},
    Layout,
};
use binary_jolt_arith::{FamilyKind, TraceExponent};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig},
};
use jolt_field::{Zero, F128};

const DIVU_TEST_RECORDS: u64 = 34_191;
const REMU_TEST_RECORDS: u64 = 11;

fn counts(entries: &[(MOpcode, u64)]) -> [u64; MOpcode::ALL.len()] {
    MOpcode::ALL.map(|opcode| {
        entries
            .iter()
            .find(|(candidate, _)| *candidate == opcode)
            .map_or(0, |(_, count)| *count)
    })
}

#[test]
fn budgeted_advice_rows_admit_the_full_catalogue_under_exact_scope() {
    use crate::bitz::plan::BIGINT_CLASSES;

    for configuration in [RV64IM_ZICCLSM_XKECCAK, MIXED_CONFIGURATION] {
        let row = continuation_advice_benchmark(configuration).unwrap();
        let digest = row.digest();
        assert!(row.uses_joint_continuation_budget());
        assert_eq!(
            Admission::admit_with_profiles(DescriptorPolicy::release(), &row.encode(), &[]),
            Err(AdmissionError::ContinuationNotCertified)
        );
        assert_eq!(
            row.fields()
                .record_domains
                .iter()
                .filter(|domain| domain.key.component_slot == INTEGER_SLOT)
                .count(),
            MOpcode::ALL.len()
                + if configuration.xbigint() {
                    BIGINT_CLASSES
                } else {
                    0
                }
        );
        assert_eq!(
            Admission::admit(DescriptorPolicy::experimental(), &row.encode())
                .unwrap()
                .resolve_row(&digest)
                .unwrap(),
            &row
        );
    }
}

// keep: (d) both binary tables and all public straddle tiles share the frontend member budget
#[test]
fn fully_occupied_frontend() {
    use crate::admission::bounds::MAX_FRONTEND_MEMBERS;
    use crate::bitz::plan::BIGINT_CLASSES;
    use crate::proof::check_frontend;

    let config = Configuration::ALL_ON.with(Addon::Xbigint);
    let header = BigintHeader {
        counts: [1; BIGINT_CLASSES],
        integer_counts: [1 << 14; MOpcode::ALL.len()],
    };
    for suite in HashSuite::ALL {
        let row = rows::scoped_eth_block_for(config, suite).unwrap();
        let (prep, mut statement, ram) = header_fixture_for(&row, true);
        let log_T = TraceExponent::literal::<23>();
        for role in [Role::Single, Role::First, Role::Middle, Role::Last] {
            set_role(&mut statement, log_T, ram, role);
            let inventory = |gf, cl| {
                let checked = CheckedInputs::of_untrusted_advice_header(
                    &prep,
                    &statement,
                    log_T,
                    ram,
                    &[gf, 10, 10, 0, cl, 0, 1, 1],
                    RAM_START_ADDRESS,
                )
                .unwrap()
                .with_key_bigint_counts(header)
                .unwrap();
                let hosting = checked.hosting().unwrap();
                assert!(hosting.product_rounds().eq([gf, cl]
                    .into_iter()
                    .filter_map(|height| height.checked_sub(1).map(usize::from))));
                check_frontend(&checked, &hosting).unwrap()
            };
            let members = inventory(1, 1);
            // Each binary table adds a product and a gather record member.
            assert_eq!(members, inventory(0, 1) + 2);
            assert_eq!(members, inventory(1, 0) + 2);
            assert_eq!(
                members + usize::from(role.has_input()) + usize::from(role.has_output()),
                MAX_FRONTEND_MEMBERS - 4
            );
        }
    }
}

// keep: (e) the cycle charge depends on declared capacities even for the same live counts
#[test]
fn joint_capacity_charge_is_independent_of_role() {
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    let records = |a, b| {
        RecordEntries::new([
            RecordEntry::new(RecordType::M(MOpcode::MUL), a, Some(20)).unwrap(),
            RecordEntry::new(RecordType::M(MOpcode::MULHU), b, Some(36)).unwrap(),
        ])
        .unwrap()
    };
    for row in [
        rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap(),
        continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap(),
    ] {
        assert_eq!(row.check_capacities(6, &records(20, 36)), Ok(()));
        assert_eq!(
            row.check_capacities(6, &records(32, 64)),
            Err(DomainError::Resource("live cycles"))
        );
        assert_eq!(row.check_capacities(7, &records(32, 64)), Ok(()));
    }
}

// keep: (e) 20 + 36 live records fit T=64 but their 32 + 64 ceilings do not
#[test]
fn chunk_preflight_checks_exact_class_capacities() {
    use crate::statement::RegisteredRecords;
    for row in [
        rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap(),
        continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap(),
    ] {
        let (view, mut statement, ram) = header_fixture_for(&row, false);
        let exponents = keccak_exponents(&view.program().metadata().families, 0);
        let header = BigintHeader {
            integer_counts: counts(&[(MOpcode::MUL, 20), (MOpcode::MULHU, 36)]),
            counts: Default::default(),
        };
        let mut check = |log_T, role, header: &BigintHeader| {
            set_role(&mut statement, log_T, ram, role);
            let records = if row.fields().configuration.xbigint() {
                RegisteredRecords::Bigint(header)
            } else {
                RegisteredRecords::Online(&header.integer_counts)
            };
            CheckedInputs::preflight_registered_class_header(
                &row,
                &view,
                &statement,
                (log_T, ram),
                &exponents,
                records,
                view.program().metadata().entry_pc,
            )
        };
        let reserved = BigintHeader {
            integer_counts: counts(&[(MOpcode::MUL, 32), (MOpcode::MULHU, 64)]),
            ..header
        };
        for role in [Role::Single, Role::First, Role::Middle, Role::Last] {
            check(TraceExponent::literal::<6>(), role, &header).unwrap();
            assert!(matches!(
                check(TraceExponent::literal::<6>(), role, &reserved),
                Err(BinaryJoltVerifierError::InvalidHeader(
                    DomainError::Resource("live cycles")
                ))
            ));
            check(TraceExponent::literal::<7>(), role, &reserved).unwrap();
        }
    }
}

#[test]
fn joint_budget_prices_exact_capacities_within_a_bucket() {
    use crate::statement::FamilyDescriptor;

    let configuration = MIXED_CONFIGURATION;
    let row = continuation_advice_benchmark(configuration).unwrap();
    let (preprocessing, _, ram) = header_fixture_for(&row, false);
    let metadata = preprocessing.program().metadata();
    let layout = Layout::new_with_configuration(
        metadata.geometry.log_K_bytecode(),
        usize::from(ram),
        metadata.lowest_address,
        configuration,
    )
    .unwrap();
    let native = FamilyDescriptor::new(
        &layout,
        6,
        &metadata.families,
        &vec![0; FamilyEntry::exponent_entries(&metadata.families).count()],
    )
    .unwrap();
    let at = |count| {
        row.check_joint_budget(
            &preprocessing,
            &native,
            Role::Single,
            &BigintHeader {
                integer_counts: counts(&[(MOpcode::DIVUW, count)]),
                counts: Default::default(),
            },
        )
        .unwrap()
    };
    let (a, b) = (at(3), at(4));
    for (admitted, count) in [(&a, 3), (&b, 4)] {
        let reserved = counts(&[(MOpcode::DIVUW, count)]);
        assert_eq!(
            admitted.families.integer_placement().unwrap().capacities(),
            &reserved
        );
        assert!(admitted.families.bigint_placement().is_some());
        assert_eq!(
            admitted.arithmetic,
            crate::bitz::plan::plan_bigint_records(&reserved, &Default::default(), 6).unwrap()
        );
    }
    assert_ne!(a.arithmetic, b.arithmetic);

    let admit = |mul, mulh| {
        row.check_joint_budget(
            &preprocessing,
            &native,
            Role::Single,
            &BigintHeader {
                integer_counts: counts(&[(MOpcode::MUL, mul), (MOpcode::MULH, mulh)]),
                counts: Default::default(),
            },
        )
        .unwrap()
    };
    let (small, large) = (admit(3, 5), admit(4, 6));
    assert_eq!(
        small.families.integer_placement().unwrap().log_records(),
        Some(3)
    );
    assert_eq!(
        large.families.integer_placement().unwrap().log_records(),
        Some(4)
    );

    for ordinal in 0..bigint_header(0).counts.len() {
        let mut header = bigint_header(0);
        *header.counts.get_mut(ordinal).unwrap() = 1;
        let admitted = row
            .check_joint_budget(&preprocessing, &native, Role::Single, &header)
            .unwrap();
        assert_eq!(
            admitted.families.bigint_placement().unwrap().counts(),
            &header.counts
        );
        assert_eq!(
            admitted
                .families
                .bigint_placement()
                .unwrap()
                .classes()
                .first()
                .unwrap()
                .capacity(),
            1
        );
    }
}

#[test]
fn joint_m_row_uses_the_trace_capacity_for_keccak() {
    let row = continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let domain = row.record_limits(6).unwrap();
    assert_eq!(
        domain
            .domains
            .into_iter()
            .find(|(key, _)| key.component_slot == KECCAK_SLOT)
            .unwrap()
            .1,
        1 << 6,
    );
}

// keep: (e) old identities and replacements with noncanonical caps stay retired
#[test]
fn superseded_t25_xbigint_descriptor_stays_retired() {
    use crate::admission::descriptor::SCHEMA_VERSION;
    use crate::format::FORMAT_EPOCH;

    let archived = include_bytes!("../../../../../tests/fixtures/superseded-xbigint-t25.bin");
    assert_eq!(
        RegistrationDescriptor::decode(archived),
        Err(DomainError::Format(FormatError::WrongEpoch {
            expected: FORMAT_EPOCH,
            received: 0x0100_0103
        })),
    );
    let mut reframed = SCHEMA_VERSION.to_le_bytes().to_vec();
    reframed.extend(FORMAT_EPOCH.to_le_bytes());
    let old_header = [1, 0, 3];
    reframed.extend_from_slice(archived.strip_prefix(&old_header).unwrap());
    assert!(RegistrationDescriptor::decode(&reframed).is_err());

    let current = continuation_advice_benchmark(MIXED_CONFIGURATION).unwrap();
    let mut fields = current.fields().clone();
    fields.sizes.trace_bits = exponent_mask(6, 25);
    assert_eq!(
        RegistrationDescriptor::new(fields),
        Err(DomainError::Format(FormatError::UnsupportedPolicy))
    );
}

#[test]
fn exact_scope_has_no_fixture_or_benchmark_fallback() {
    let row = continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    assert!(Admission::admit(
        DescriptorPolicy::release(),
        &rows::fixture(Configuration::RV64I, 2).unwrap().encode()
    )
    .unwrap()
    .continuation_advice_row(RV64IM_ZICCLSM_XKECCAK)
    .is_none());
    for other in [
        rows::fixture(RV64IM_ZICCLSM_XKECCAK, 2).unwrap(),
        rows::benchmark(RV64IM_ZICCLSM_XKECCAK, 2).unwrap(),
        rows::advice_fixture(RV64IM_ZICCLSM_XKECCAK).unwrap(),
    ] {
        assert_ne!(other.digest(), row.digest());
        let admission =
            Admission::admit(DescriptorPolicy::experimental(), &other.encode()).unwrap();
        assert!(admission
            .continuation_advice_row(other.fields().configuration)
            .is_none());
        assert!(other.check_admitted_continuation_advice_scope(256).is_err());
    }
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    assert_eq!(
        admission.continuation_advice_row(RV64IM_ZICCLSM_XKECCAK),
        Some(&row)
    );
    assert!(admission
        .continuation_advice_row(Configuration::RV64I)
        .is_none());
    for cap in [1, 257, CONTINUATION_ADVICE_CHUNK_CAP] {
        row.check_admitted_continuation_advice_scope(cap).unwrap();
    }
    for cap in [0, CONTINUATION_ADVICE_CHUNK_CAP + 1] {
        assert!(row.check_admitted_continuation_advice_scope(cap).is_err());
    }
}

#[test]
fn saved_integer_populations_reproduce_the_frozen_p7_bit_counts() {
    let layout = Layout::new_with_configuration(19, 26, 0, RV64IM_ZICCLSM_XKECCAK).unwrap();
    let pointer = RecordLayout::new(64, 23, M_RECORD_BITS).unwrap();
    assert_eq!(pointer.pointer().widths(), &[3, 3, 3, 3, 3, 3, 3, 2]);
    assert_eq!(pointer.committed_bits(), 116);
    for (counts, expected) in [
        (
            counts(&[(MOpcode::MUL, 581_091), (MOpcode::MULHU, 534_685)]),
            243_269_632_u64,
        ),
        (
            counts(&[(MOpcode::MUL, 672_390), (MOpcode::MULHU, 614_692)]),
            243_269_632,
        ),
        (
            counts(&[
                (MOpcode::MUL, (1 << 22) + 1),
                (MOpcode::MULHU, (1 << 22) - 34_191 - 11 - 1),
                (MOpcode::DIVU, 34_191),
                (MOpcode::REMU, 11),
            ]),
            1_467_221_824,
        ),
    ] {
        let placement = RecordPlacement::new(&layout, 23, &counts, &[]).unwrap();
        let integer = IntegerLayout::new(&counts).unwrap();
        // P7 prices padding per opcode. The unified root reserves one shared table.
        let actual: u64 = integer
            .m_blocks()
            .map(|(opcode, block)| {
                let bits = u64::from(opcode.class().hint_bits())
                    + pointer.pointer().committed_bits() as u64;
                (1_u64 << block.log_capacity) * bits
            })
            .sum();
        assert_eq!(actual, expected);
        assert!(placement.geometry().log_rows() <= 26);
        assert_eq!(
            integer.log_bits(),
            if expected == 243_269_632 { 29 } else { 32 }
        );
    }
    let shape = KeccakRecordShape::new(18, 23).unwrap();
    assert_eq!(shape.segments(), [29, 29, 29, 29, 30, 30, 30, 25]);
    assert_eq!(
        shape
            .segments()
            .iter()
            .map(|&bits| 1_u64 << bits)
            .sum::<u64>(),
        5_402_263_552
    );
}

fn header_fixture(saved: bool) -> (VerifierPreprocessing<WhirBits>, Statement, u8) {
    header_fixture_for(
        &continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap(),
        saved,
    )
}

fn header_fixture_for(
    row: &RegistrationDescriptor,
    saved: bool,
) -> (VerifierPreprocessing<WhirBits>, Statement, u8) {
    capped_header_fixture(row, saved, CONTINUATION_ADVICE_CHUNK_CAP)
}

fn capped_header_fixture(
    row: &RegistrationDescriptor,
    saved: bool,
    chunk_cap: u32,
) -> (VerifierPreprocessing<WhirBits>, Statement, u8) {
    let (bytecode, image, ram, config) = if saved {
        (
            19,
            22,
            26,
            MemoryConfig {
                max_input_size: 0,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: row.fields().statement_caps.advice_bytes_max,
                max_output_size: 80,
                stack_size: 32 << 20,
                heap_size: 1536 << 20,
                program_size: Some(32 << 20),
            },
        )
    } else {
        (
            11,
            2,
            6,
            MemoryConfig {
                max_input_size: 0,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 128,
                max_output_size: 8,
                stack_size: 8,
                heap_size: 64,
                program_size: Some(32),
            },
        )
    };
    let device = JoltDevice::new(&config);
    let memory = &device.memory_layout;
    if !saved {
        assert_eq!(memory.max_ram_k().unwrap(), 1 << ram);
    }
    let configuration = row.fields().configuration;
    let policy = DescriptorPolicy::with_continuations(chunk_cap);
    let admission = Admission::admit(policy, &row.encode()).unwrap();
    let geometry = StaticGeometry::configured(configuration, bytecode, image).unwrap();
    if saved {
        assert_eq!(geometry.log_rows(), 21);
        assert_eq!(
            (
                memory.get_lowest_address(),
                memory.untrusted_advice_start,
                memory.output_start,
                memory.io_end
            ),
            (0x7c00_0000, 0x7c00_0000, 0x7e00_0000, 0x7e00_0050)
        );
    }
    let metadata = ProgramMetadata {
        profile: StaticProfile::new(configuration),
        pc_base: RAM_START_ADDRESS,
        entry_pc: RAM_START_ADDRESS,
        geometry,
        extent: 1,
        lowest_address: memory.get_lowest_address(),
        image_start: memory.remapped_word_address(RAM_START_ADDRESS).unwrap(),
        families: FamilyEntry::of(configuration),
        pad_index: (configuration.ap() && !row.is_advised_single()).then_some(1),
    };
    let key = ProgramKey::<WhirBits>::new_descriptor(
        &(),
        row.digest(),
        [0; 32],
        metadata,
        WhirCommitment {
            parameters: ParameterSet::UNPREFIXED,
            root: [0; 32],
            samples: vec![F128::zero(); Schedule::static_table(geometry).unwrap().commit_samples()],
        },
        &admission,
    )
    .unwrap();
    (
        VerifierPreprocessing::committed(key, (), &admission),
        Statement {
            device,
            continuation: None,
        },
        ram,
    )
}

fn keccak_exponents(families: &[FamilyEntry], byte: u8) -> Vec<u8> {
    families
        .iter()
        .flat_map(|entry| {
            let keccak = entry.kind == FamilyKind::Keccak.code();
            std::iter::once(if keccak { byte } else { 0 }).chain(keccak.then_some(0))
        })
        .collect()
}

mod headers;
use headers::bigint_header;

#[test]
fn scoped_row_reaches_real_header_admission_for_saved_and_small_shapes() {
    let row = continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    {
        for saved in [false, true] {
            let (preprocessing, statement, ram) = header_fixture(saved);
            let families = &preprocessing.program().metadata().families;
            for t in if saved { 23..=23 } else { 6..=23 } {
                let log_T = TraceExponent::try_from(t).unwrap();
                let cycle_budget = 1_u64 << t;
                let records = counts(&[
                    (MOpcode::MUL, cycle_budget / 2),
                    (MOpcode::MULHU, cycle_budget / 2),
                ]);
                let exponents = vec![0; FamilyEntry::exponent_entries(families).count()];
                let checked = CheckedInputs::of_integer_header(
                    &preprocessing,
                    &statement,
                    log_T,
                    ram,
                    &exponents,
                    RAM_START_ADDRESS,
                    &records,
                )
                .unwrap();
                assert_eq!(checked.families().registration_digest(), Some(row.digest()));
                assert!(checked.families().placement().log_rows() <= 26);
            }
        }
    };
}

#[test]
fn admits_t25_continuation_shapes_with_census_counts() {
    {
        let (preprocessing, mut statement, ram) = header_fixture(true);
        let log_T = TraceExponent::literal::<25>();
        for (index, role, records, calls, committed_rows) in [
            (
                0,
                Role::First,
                counts(&[
                    (MOpcode::MUL, 2_648_601),
                    (MOpcode::MULHU, 2_463_924),
                    (MOpcode::DIVU, 1),
                ]),
                185,
                25,
            ),
            (
                17,
                Role::Middle,
                counts(&[
                    (MOpcode::MUL, 1_518_459),
                    (MOpcode::MULHU, 1_397_329),
                    (MOpcode::DIVU, 36),
                    (MOpcode::REMU, 2),
                ]),
                66_233,
                25,
            ),
            (43, Role::Last, counts(&[]), 0, 25),
        ] {
            set_role(&mut statement, log_T, ram, role);
            if let Some(Continuation::Middle { c, .. } | Continuation::Last { c, .. }) =
                &mut statement.continuation
            {
                *c = index;
            }
            check_context(&preprocessing, &statement, log_T).unwrap();
            let layout = Layout::new_with_configuration(19, 26, 0, RV64IM_ZICCLSM_XKECCAK).unwrap();
            let keccak = KeccakPortShape::new(KeccakPartition::Sponge, calls, 25, &layout).unwrap();
            let family_exponent = keccak.map_or(0, |shape| shape.record_bits() + 1);
            let family_exponent = u8::try_from(family_exponent).unwrap();
            let checked = CheckedInputs::of_integer_header(
                &preprocessing,
                &statement,
                log_T,
                ram,
                &[family_exponent, 0, 0, 0, 0],
                RAM_START_ADDRESS,
                &records,
            )
            .unwrap();
            assert_eq!(checked.role(), role);
            assert_eq!(checked.families().placement().log_rows(), committed_rows);
        }
        let log_T = TraceExponent::try_from(u64::from(TRACE_MAX + 1)).unwrap();
        assert!(matches!(
            check_context(&preprocessing, &statement, log_T),
            Err(AdviceError::Admission)
        ));
    };
}

fn set_role(statement: &mut Statement, log_T: TraceExponent, ram: u8, role: Role) {
    let samples = Schedule::snapshot(usize::from(ram) - 2)
        .unwrap()
        .commit_samples();
    let snapshot =
        SnapshotIdentity::new(ram, [0; 32], (samples == 2).then_some([F128::zero(); 2])).unwrap();
    let registers = vec![0; RV64IM_ZICCLSM_XKECCAK.register_count()];
    statement.continuation = match role {
        Role::Single => None,
        Role::First => Some(Continuation::First {
            pc_in: RAM_START_ADDRESS,
            t_c: 1 << log_T.get(),
            pc_out: RAM_START_ADDRESS,
            r_out: registers,
            snapshot_out: snapshot,
        }),
        Role::Middle => Some(Continuation::Middle {
            pc_in: RAM_START_ADDRESS,
            c: 1,
            t_c: 1 << log_T.get(),
            pc_out: RAM_START_ADDRESS,
            r_in: registers.clone(),
            r_out: registers,
            snapshot_in: snapshot,
            snapshot_out: snapshot,
        }),
        Role::Last => Some(Continuation::Last {
            pc_in: RAM_START_ADDRESS,
            c: 1,
            r_in: registers,
            snapshot_in: snapshot,
        }),
    };
}

/// Regression coverage through T23 under the caps of that ceiling.
/// `worst_case_t25_and_t26_shapes_pin_unified_resources_through_preflight`
/// covers the current caps.
#[test]
fn maximal_family_windows_through_t23_fit_the_t23_scoped_resources_at_every_role() {
    {
        let mut port_reads = 0;
        for saved in [false, true] {
            let (preprocessing, mut statement, ram) = header_fixture(saved);
            let families = &preprocessing.program().metadata().families;
            for t in if saved { 23..=23 } else { 6..=23 } {
                let log_T = TraceExponent::try_from(u64::from(t)).unwrap();
                let budget = 1_u64 << t;
                let div = DIVU_TEST_RECORDS.min(budget / 8);
                let rem = REMU_TEST_RECORDS.min(budget / 16);
                let maximal = counts(&[
                    (MOpcode::MUL, budget / 2 + 1),
                    (MOpcode::MULHU, budget / 2 - div - rem - 1),
                    (MOpcode::DIVU, div),
                    (MOpcode::REMU, rem),
                ]);
                let bucketed = counts(&[
                    (MOpcode::MUL, budget / 2),
                    (MOpcode::MULHU, budget / 4),
                    (MOpcode::DIVU, div),
                    (MOpcode::REMU, rem),
                ]);
                for role in [Role::Single, Role::First, Role::Middle, Role::Last] {
                    set_role(&mut statement, log_T, ram, role);
                    let native_bits = (t >= 9 || role != Role::Single).then(|| t.clamp(9, 18));
                    let native_cycles = native_bits.map_or(0, |bits| 1_u64 << bits);
                    for (records, native_bits, live_cycles) in [
                        (&bucketed, None, bucketed.iter().sum()),
                        (&maximal, None, budget),
                        (&maximal, native_bits, budget + native_cycles),
                        (&[0; 13], native_bits, native_cycles),
                    ] {
                        let exponents: Vec<_> =
                            keccak_exponents(families, native_bits.map_or(0, |bits| bits + 1));
                        let result = CheckedInputs::of_integer_header(
                            &preprocessing,
                            &statement,
                            log_T,
                            ram,
                            &exponents,
                            RAM_START_ADDRESS,
                            records,
                        );
                        if live_cycles > budget {
                            assert!(matches!(
                                result,
                                Err(BinaryJoltVerifierError::InvalidHeader(
                                    DomainError::Resource("live cycles")
                                ))
                            ));
                            continue;
                        }
                        let checked = result.unwrap();
                        assert!(checked.families().placement().log_rows() <= 26);
                        let resources = CompilationBound::staged(checked.families()).unwrap();
                        assert!(resources.tiles <= 106);
                        assert!(resources.coefficient_entries <= 839);
                        if !checked.families().keccak_ports().is_empty() {
                            port_reads = port_reads.max(resources.pointer_read_entries);
                        } else {
                            assert!(resources.pointer_read_entries <= 14_784);
                        }
                    }
                }
            }
        }
        assert_eq!(port_reads, 51_136, "T23 pointer reads with Keccak ports");
    };
}

/// Every M class the row admits, at its largest padded window, with every
/// admitted Keccak window, in both header layouts and every role. The
/// componentwise maxima pin the tile, coefficient, and pointer-read counts
/// under the unified layout after scoped header admission.
#[test]
fn worst_case_t25_and_t26_shapes_pin_unified_resources_through_preflight() {
    let full = counts(&[
        (MOpcode::MUL, 1 << 23),
        (MOpcode::MULHU, 1 << 23),
        (MOpcode::DIVU, DIVU_TEST_RECORDS),
        (MOpcode::REMU, REMU_TEST_RECORDS),
    ]);
    let wide = counts(&[
        (MOpcode::MUL, 1 << 23),
        (MOpcode::MULHU, 1 << 23),
        (MOpcode::DIVU, 1),
        (MOpcode::REMU, 1),
    ]);
    let multiply_only = counts(&[(MOpcode::MUL, 1 << 23), (MOpcode::MULHU, 1 << 23)]);
    {
        let mut peaks = [[0; 3]; 2];
        for saved in [false, true] {
            let (preprocessing, mut statement, ram) = header_fixture(saved);
            let families = &preprocessing.program().metadata().families;
            for (peak, t) in peaks.iter_mut().zip([25, 26]) {
                let log_T = TraceExponent::try_from(t).unwrap();
                for role in [Role::Single, Role::First, Role::Middle, Role::Last] {
                    set_role(&mut statement, log_T, ram, role);
                    for keccak in 10..=19 {
                        let exponents = keccak_exponents(families, keccak);
                        for records in [&full, &wide, &multiply_only] {
                            let checked = CheckedInputs::of_integer_header(
                                &preprocessing,
                                &statement,
                                log_T,
                                ram,
                                &exponents,
                                RAM_START_ADDRESS,
                                records,
                            )
                            .unwrap();
                            let resources = CompilationBound::staged(checked.families()).unwrap();
                            for (maximum, value) in peak.iter_mut().zip([
                                resources.tiles,
                                resources.coefficient_entries,
                                resources.pointer_read_entries,
                            ]) {
                                *maximum = value.max(*maximum);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            peaks,
            [[64, 596, 95_776], [81, 648, 72_256]],
            "T25 and T26 compilation ledger"
        );
    };
}

// keep: (e) a grouped Single still authenticates the joint row's genesis and horizon
#[test]
fn grouped_single_preflights_joint_genesis() {
    use crate::advice::AdvicePolicy;
    use crate::join::{
        group::{ContextKeys, GroupContext},
        ExecutionStatement, JoinError,
    };

    let row = continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let (preprocessing, statement, ram) = capped_header_fixture(&row, false, 1);
    let log_T = TraceExponent::literal::<6>();
    let _ = CheckedInputs::of_advised_genesis(&preprocessing, &statement, log_T, ram).unwrap();
    let check = |genesis_log_ram, n_max| {
        GroupContext {
            preprocessing: &preprocessing,
            execution: &ExecutionStatement {
                statement: statement.clone(),
                n_max,
            },
            chunk_count: 1,
            genesis_log_T: log_T,
            genesis_log_ram,
            keys: ContextKeys::Legacy(&[]),
            policy: AdvicePolicy::Require,
            expected_halt_pc: None,
        }
        .admit_root_package(true)
    };
    assert!(check(ram, 1).unwrap().is_some());
    assert!(matches!(check(4, 1), Err(JoinError::UncertifiedProfile)));
    assert!(matches!(check(ram, 2), Err(JoinError::UncertifiedProfile)));
    assert!(check(ram, 0).is_err());
}

#[test]
fn advised_profile_requires_exact_scope_and_bounds_every_admitted_chunk() {
    {
        let (preprocessing, _, _) = header_fixture(false);
        for (trace, ram, cap) in [
            (1, 5, 1),
            (23, 26, 256),
            (24, 26, 256),
            (25, 26, 256),
            (26, 26, 257),
            (26, 26, CONTINUATION_ADVICE_CHUNK_CAP),
        ] {
            preprocessing.admit_continuation(trace, ram, cap).unwrap();
        }
        for (trace, ram, cap) in [
            (0, 6, 1),
            (TRACE_MAX + 1, 6, 1),
            (6, 4, 1),
            (6, SNAPSHOT_BITS_MAX + 1, 1),
            (6, 6, 0),
            (6, 6, CONTINUATION_ADVICE_CHUNK_CAP + 1),
        ] {
            assert!(preprocessing.admit_continuation(trace, ram, cap).is_err());
        }
    }
}

mod transcript;

/// Every row of an Xbigint configuration declares the ten bigint
/// domains once, in flavour order, with class ids `13 + flavour.index()`.
#[test]
fn every_xbigint_row_declares_the_ten_bigint_domains() {
    use crate::admission::descriptor::production::RV64IM_ALL_XBIGINT;
    use binary_jolt_arith::Addon;

    let expected = (13..=22).collect::<Vec<u16>>();
    let fixture = Configuration::default()
        .with(Addon::M)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    for row in [
        rows::scoped_eth_block(RV64IM_ALL_XBIGINT).unwrap(),
        continuation_advice_benchmark(MIXED_CONFIGURATION).unwrap(),
        rows::fixture(fixture, 1).unwrap(),
    ] {
        let bigint = row
            .fields()
            .record_domains
            .iter()
            .filter(|domain| domain.key.component_slot == INTEGER_SLOT && domain.key.class_id >= 13)
            .map(|domain| domain.key.class_id)
            .collect::<Vec<_>>();
        assert_eq!(bigint, expected, "{:?}", row.fields().continuation_scope);
    }
}
