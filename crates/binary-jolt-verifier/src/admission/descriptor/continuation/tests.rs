#![cfg(feature = "test-utils")]
#![expect(clippy::unwrap_used, reason = "tests use bounded fixture descriptors")]

use super::super::rows::RV64IM_ZICCLSM_XKECCAK;
use super::super::tests::{absent, metadata};
use super::super::{
    rows, DomainContext, DomainError, PresentRecords, RegistrationDescriptor, ResourceCaps,
    GF128_SLOT, INTEGER_SLOT, KECCAK_SLOT, REGISTERED_SET, ZBC_SLOT, ZICCLSM_SLOT,
};
use crate::admission::bounds::CompilationBound;
use crate::admission::Dimensions;
use crate::commitment::StaticGeometry;
use crate::continuation::{Continuation, Role};
use crate::key::{FamilyEntry, StaticProfile};
use crate::program::ProgramMode;
use crate::statement::FamilyDescriptor;
use crate::whir::WhirBits;
use binary_jolt_arith::{Addon, Configuration, FamilyKind, Layout};

// keep: (e) rejects chunk dimensions and resources outside the descriptor
#[test]
fn chunk_membership_keeps_fixture_dimensions_and_resources() {
    let dimensions = Dimensions {
        trace_bits: 10,
        ram_bits: 6,
        bytecode_bits: 6,
    };
    for configuration in Configuration::ALL.into_iter().filter(|c| c.m()) {
        let layout = Layout::new_with_configuration(
            usize::from(dimensions.bytecode_bits),
            usize::from(dimensions.ram_bits),
            0,
            configuration,
        )
        .unwrap();
        let entries = FamilyEntry::of(configuration);
        let exponents: Vec<u8> = FamilyEntry::exponent_entries(&entries)
            .map(|entry| {
                if entry.kind == FamilyKind::Keccak.code() {
                    10
                } else {
                    0
                }
            })
            .collect();
        let families = FamilyDescriptor::new(
            &layout,
            usize::from(dimensions.trace_bits),
            &entries,
            &exponents,
        )
        .unwrap();
        let resources = CompilationBound::staged(&families).unwrap();
        for (mode_bit, mode) in [(1, ProgramMode::Public), (2, ProgramMode::Committed)] {
            let descriptor = rows::fixture(configuration, mode_bit).unwrap();
            let mut metadata = metadata(configuration, 6, 2, 2);
            metadata.pad_index = configuration.ap().then_some(1);
            let mut declarations = absent(&descriptor);
            for declaration in &mut declarations {
                if declaration.key.component_slot == KECCAK_SLOT {
                    declaration.present = Some(PresentRecords {
                        log_rows: 9,
                        real_records: 1,
                    });
                }
            }
            for role in [Role::First, Role::Middle, Role::Last] {
                let context = DomainContext {
                    dimensions,
                    mode,
                    role,
                    parameter_set: REGISTERED_SET,
                    metadata: &metadata,
                };
                descriptor.validate_context::<WhirBits>(&context).unwrap();
                let _ = descriptor
                    .validate_declarations(&declarations, dimensions)
                    .unwrap();
                descriptor.check_compiled_geometry(&families).unwrap();
                if configuration.xkeccak() {
                    for name in ["tiles", "expanded coefficients", "pointer reads"] {
                        let mut fields = descriptor.fields().clone();
                        match name {
                            "tiles" => {
                                fields.caps.tiles = resources.tiles.checked_sub(1).unwrap();
                            }
                            "expanded coefficients" => {
                                fields.caps.expanded_coefficients =
                                    resources.coefficient_entries.checked_sub(1).unwrap();
                            }
                            _ => {
                                fields.caps.pointer_read_entries =
                                    resources.pointer_read_entries.checked_sub(1).unwrap();
                            }
                        }
                        let narrowed = RegistrationDescriptor::from_fields_unchecked(fields);
                        assert_eq!(
                            narrowed.check_compiled_geometry(&families),
                            Err(DomainError::Resource(name))
                        );
                    }
                }
                let oversized = DomainContext {
                    dimensions: Dimensions {
                        ram_bits: 32,
                        ..dimensions
                    },
                    ..context
                };
                assert_eq!(
                    descriptor.validate_context::<WhirBits>(&oversized),
                    Err(DomainError::Context("continuation scope"))
                );
            }
        }
    }
}

// keep: (a) the Keccak declaration height is local, independent of GKR padding
#[test]
fn singleton_keccak_declarations_have_local_height_zero_in_every_role() {
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak);
    let descriptor = rows::fixture(configuration, 2).unwrap();
    let dimensions = Dimensions {
        trace_bits: 7,
        ram_bits: 6,
        bytecode_bits: 6,
    };
    let mut declarations = absent(&descriptor);
    for (log_rows, real_records) in [(0, 1), (9, 1), (10, 513)] {
        let declaration = declarations
            .iter_mut()
            .find(|declaration| declaration.key.component_slot == KECCAK_SLOT)
            .unwrap();
        declaration.present = Some(PresentRecords {
            log_rows,
            real_records,
        });
        let result = descriptor.validate_declarations(&declarations, dimensions);
        if log_rows == 0 {
            assert_eq!(result, Ok([Some(0), None]));
        } else {
            assert_eq!(result, Err(DomainError::Resource("live cycles")));
        }
    }
}

// keep: (e) the scoped block row refuses a public-mode continuation context
#[test]
fn activation_keeps_production_membership_closed() {
    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let descriptor = rows::scoped_eth_block(configuration).unwrap();
    let metadata = metadata(configuration, 6, 2, 2);
    assert_eq!(
        descriptor.validate_context::<WhirBits>(&DomainContext {
            dimensions: Dimensions {
                trace_bits: 20,
                ram_bits: 6,
                bytecode_bits: 6,
            },
            mode: ProgramMode::Public,
            role: Role::First,
            parameter_set: REGISTERED_SET,
            metadata: &metadata,
        }),
        Err(DomainError::Context("program mode"))
    );
}

// keep: (e) enforces the general trace bound for every admitted chunk role
#[test]
fn m_fixture_rows_keep_chunk_bounds() {
    for (name, descriptor) in rows::catalogue().unwrap() {
        let configuration = descriptor.fields().configuration;
        if name == "fixture" && configuration.m() {
            let mode = if descriptor.fields().program_modes == 1 {
                ProgramMode::Public
            } else {
                ProgramMode::Committed
            };
            for domain in &descriptor.fields().record_domains {
                assert_eq!(domain.key_log_rows_max, 28);
                assert_eq!(domain.present_log_rows >> 29, 0);
                assert_eq!(domain.max_real_records, 1 << 28);
            }
            let mut metadata = metadata(configuration, 6, 2, 2);
            metadata.pad_index = configuration.ap().then_some(1);
            let mut context = DomainContext {
                dimensions: Dimensions {
                    trace_bits: 21,
                    ram_bits: 6,
                    bytecode_bits: 6,
                },
                mode,
                role: Role::Single,
                parameter_set: REGISTERED_SET,
                metadata: &metadata,
            };
            for trace_bits in [21, 26, 28] {
                context.dimensions.trace_bits = trace_bits;
                for role in [Role::Single, Role::First, Role::Middle, Role::Last] {
                    context.role = role;
                    descriptor.validate_context::<WhirBits>(&context).unwrap();
                }
            }
            context.role = Role::Single;
            context.dimensions.trace_bits = 29;
            assert_eq!(
                descriptor.validate_context::<WhirBits>(&context),
                Err(DomainError::Dimension("trace"))
            );
        }
    }
}

// keep: (e) rejects oversized fixture chunk geometry
#[test]
fn rv64im_zicclsm_xkeccak_fixture_chunks_keep_bound_geometry() {
    let configuration = RV64IM_ZICCLSM_XKECCAK;
    let mut metadata = metadata(configuration, 19, 22, 2);
    metadata.pad_index = Some(1);
    for (mode_bit, mode) in [(1, ProgramMode::Public), (2, ProgramMode::Committed)] {
        let descriptor = rows::fixture(configuration, mode_bit).unwrap();
        let mut context = DomainContext {
            dimensions: Dimensions {
                trace_bits: 28,
                ram_bits: 31,
                bytecode_bits: 19,
            },
            mode,
            role: Role::Single,
            parameter_set: REGISTERED_SET,
            metadata: &metadata,
        };
        for role in [Role::First, Role::Middle, Role::Last] {
            context.role = role;
            descriptor.validate_context::<WhirBits>(&context).unwrap();
        }
        context.dimensions.trace_bits = 29;
        assert_eq!(
            descriptor.validate_context::<WhirBits>(&context),
            Err(DomainError::Dimension("trace"))
        );
        context.dimensions.trace_bits = 28;
        context.dimensions.ram_bits = 32;
        assert_eq!(
            descriptor.validate_context::<WhirBits>(&context),
            Err(DomainError::Context("continuation scope"))
        );
        context.role = Role::Single;
        assert_eq!(
            descriptor.validate_context::<WhirBits>(&context),
            Err(DomainError::Dimension("RAM"))
        );
    }
}

// keep: (e) rejects trace, RAM and bytecode dimensions outside the production domain
#[test]
fn production_dimension_masks_match_reviewed_domain_boundaries() {
    let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    let trace_min = Continuation::min_log_trace(row.fields().configuration);
    let trace_cases = [
        (0, false),
        (trace_min - 1, false),
        (trace_min, true),
        (20, true),
        (28, true),
        (29, false),
        (32, false),
    ];
    let ram_cases = [(4, false), (5, true), (31, true), (32, false), (33, false)];
    for &(trace_bits, trace_valid) in &trace_cases {
        for &(ram_bits, ram_valid) in &ram_cases {
            for (bytecode_bits, bytecode_valid) in [(0, false), (1, true), (28, true), (29, false)]
            {
                assert_eq!(
                    row.validate_dimensions(Dimensions {
                        trace_bits,
                        bytecode_bits,
                        ram_bits,
                    })
                    .is_ok(),
                    trace_valid && ram_valid && bytecode_valid,
                    "{} trace={trace_bits}, RAM={ram_bits}, bytecode={bytecode_bits}",
                    row.display_label(),
                );
            }
        }
    }
}

// keep: (e) rejects mismatched configurations and oversized program metadata
#[test]
fn production_metadata_modes_and_extents_use_explicit_boundaries() {
    let descriptor = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    let dimensions = Dimensions {
        trace_bits: 25,
        ram_bits: 26,
        bytecode_bits: 4,
    };
    let mode_bit = |mode| match mode {
        ProgramMode::Public => 1,
        ProgramMode::Committed => 2,
    };
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        for (bytecode, image, extent, valid) in [
            (4, 2, 0, true),
            (4, 2, 1, true),
            (4, 2, 16, true),
            (4, 2, 17, false),
            (4, 26, 16, true),
            (4, 27, 16, false),
            (5, 2, 16, false),
            (4, 2, u64::MAX, false),
        ] {
            let ok = StaticGeometry::configured(descriptor.fields().configuration, bytecode, image)
                .is_ok()
                && descriptor
                    .validate_context::<WhirBits>(&DomainContext {
                        dimensions,
                        mode,
                        role: Role::Single,
                        parameter_set: REGISTERED_SET,
                        metadata: &metadata(
                            descriptor.fields().configuration,
                            bytecode,
                            image,
                            extent,
                        ),
                    })
                    .is_ok();
            assert_eq!(
                ok,
                valid && mode_bit(mode) == descriptor.fields().program_modes
            );
        }
        let mut wrong_metadata = metadata(descriptor.fields().configuration, 4, 2, 1);
        wrong_metadata.profile = StaticProfile::new(Configuration::RV64I);
        assert_eq!(
            descriptor.validate_context::<WhirBits>(&DomainContext {
                dimensions,
                mode,
                role: Role::Single,
                parameter_set: REGISTERED_SET,
                metadata: &wrong_metadata,
            }),
            Err(DomainError::Context("configuration"))
        );
    }
}

// keep: (e) rejects invalid family declarations and record counts
#[test]
fn production_declaration_boundaries_distinguish_absence_from_zero_records() {
    let descriptor = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    let dimensions = Dimensions {
        trace_bits: 26,
        ram_bits: 26,
        bytecode_bits: 4,
    };
    let cap = 26_u8;
    let m_cases = [
        (0, 0, false),
        (0, 1, true),
        (cap - 1, 1 << (cap - 1), true),
        (cap - 1, (1 << (cap - 1)) + 1, false),
        (cap, (1 << (cap - 1)) + 1, true),
        (cap, 1 << cap, true),
        (cap, (1 << cap) + 1, false),
    ];
    let mulmod_cases = [
        (0, 0, false),
        (0, 1, true),
        (23, 1 << 23, true),
        (23, (1 << 23) + 1, false),
        (24, 1 << 24, true),
        (25, (1 << 24) + 1, false),
        (26, 1 << 26, false),
    ];
    let invmod_cases = [
        (0, 0, false),
        (0, 1, true),
        (24, 1 << 24, true),
        (24, (1 << 24) + 1, false),
        (25, 1 << 25, true),
        (26, (1 << 25) + 1, false),
        (26, 1 << 26, false),
    ];
    for domain in &descriptor.fields().record_domains {
        let cases: &[(u8, u64, bool)] = match domain.key.component_slot {
            INTEGER_SLOT => match domain.key.bigint_ordinal() {
                None => &m_cases,
                Some(ordinal) if ordinal.is_multiple_of(2) => &mulmod_cases,
                Some(_) => &invmod_cases,
            },
            KECCAK_SLOT => &[
                (0, 0, false),
                (0, 1, true),
                (8, 1 << 8, true),
                (8, (1 << 8) + 1, false),
                (9, 1 << 9, true),
                (26, 1 << 26, true),
                (27, 1 << 27, false),
            ],
            GF128_SLOT | ZBC_SLOT | ZICCLSM_SLOT => {
                &[(0, 1, true), (26, 1 << 26, true), (27, 1 << 27, false)]
            }
            _ => unreachable!(),
        };
        for &(log_rows, real_records, valid) in cases {
            let mut declarations = absent(&descriptor);
            let declaration = declarations
                .iter_mut()
                .find(|entry| entry.key == domain.key)
                .unwrap();
            declaration.present = Some(PresentRecords {
                log_rows,
                real_records,
            });
            assert_eq!(
                descriptor
                    .validate_declarations(&declarations, dimensions)
                    .is_ok(),
                valid,
                "{:?} with exponent {log_rows} and count {real_records}",
                domain.key,
            );
        }
    }
    let mut declarations = absent(&descriptor);
    assert!(descriptor
        .validate_declarations(&declarations, dimensions)
        .is_ok());
    if let Some(first) = declarations.first_mut() {
        first.key_log_rows_max = 33;
    }
    assert_eq!(
        descriptor.validate_declarations(&declarations, dimensions),
        Err(DomainError::Declarations)
    );
}

// keep: (e) rejects compiled layouts and compiler resources above production limits
#[test]
fn production_row_and_resource_caps_include_each_exact_limit() {
    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let descriptor = rows::scoped_eth_block(configuration).unwrap();
    let layout = Layout::new_with_configuration(4, 26, 0, configuration).unwrap();
    let entries = FamilyEntry::of(configuration);
    let build = |keccak_slots: [u8; 2]| {
        let mut slots = keccak_slots.into_iter();
        let exponents: Vec<u8> = FamilyEntry::exponent_entries(&entries)
            .map(|entry| {
                if entry.kind == FamilyKind::Keccak.code() {
                    slots.next().unwrap()
                } else {
                    0
                }
            })
            .collect();
        FamilyDescriptor::new(&layout, 25, &entries, &exponents).unwrap()
    };
    let base = CompilationBound::staged(&build([0, 0])).unwrap();
    let sponge = CompilationBound::staged(&build([0, 11])).unwrap();
    let short = CompilationBound::staged(&build([10, 0])).unwrap();
    let both_families = build([10, 10]);
    let resources = CompilationBound::staged(&both_families).unwrap();
    assert_eq!(resources.tiles, sponge.tiles + short.tiles - base.tiles);
    assert_eq!(
        resources.coefficient_entries,
        sponge.coefficient_entries + short.coefficient_entries - base.coefficient_entries
    );
    assert_eq!(
        resources.pointer_read_entries,
        sponge.pointer_read_entries + short.pointer_read_entries - base.pointer_read_entries
    );
    for (tiles, coefficients, reads, valid) in [
        (
            resources.tiles,
            resources.coefficient_entries,
            resources.pointer_read_entries,
            true,
        ),
        (
            resources.tiles.saturating_sub(1),
            resources.coefficient_entries,
            resources.pointer_read_entries,
            resources.tiles == 0,
        ),
        (
            resources.tiles,
            resources.coefficient_entries - 1,
            resources.pointer_read_entries,
            false,
        ),
        (
            resources.tiles,
            resources.coefficient_entries,
            resources.pointer_read_entries.saturating_sub(1),
            resources.pointer_read_entries == 0,
        ),
    ] {
        let mut fields = descriptor.fields().clone();
        fields.caps = ResourceCaps {
            tiles,
            expanded_coefficients: coefficients,
            pointer_read_entries: reads,
        };
        let bounded = RegistrationDescriptor::from_fields_unchecked(fields);
        assert_eq!(
            bounded.check_compiled_geometry(&both_families).is_ok(),
            valid
        );
    }
}
