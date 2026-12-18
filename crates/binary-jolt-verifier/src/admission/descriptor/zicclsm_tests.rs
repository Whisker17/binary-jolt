#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests construct valid rows and index fixed component slots"
)]

use super::{rows, DomainError, RegistrationDescriptor, ZICCLSM_SLOT};
use crate::admission::Dimensions;
use crate::bitz::bigint::BigintHeader;
use crate::error::BinaryJoltVerifierError;
use crate::key::FamilyEntry;
use crate::statement::FamilyDescriptor;
use binary_jolt_arith::{Addon, Configuration};

fn zicclsm_configurations() -> impl Iterator<Item = Configuration> {
    Configuration::ALL.into_iter().filter(|c| c.zicclsm())
}

// keep: (e) a Zicclsm row requires its straddle record domains
#[test]
fn zicclsm_descriptor_requires_record_domains() {
    let mixed = (Configuration::RV64I.with(Addon::M))
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    for configuration in [Configuration::RV64I.with(Addon::Zicclsm), mixed] {
        for mode in [1, 2] {
            let row = rows::fixture(configuration, mode).unwrap();
            let mut fields = row.fields().clone();
            fields
                .record_domains
                .retain(|domain| domain.key.component_slot != ZICCLSM_SLOT);
            assert_eq!(
                RegistrationDescriptor::new(fields).map(|row| row.digest()),
                Err(DomainError::RecordDomains),
                "{configuration} mode {mode}"
            );
        }
    }
}

// keep: (a) every Zicclsm configuration declares StraddleLoad then StraddleStore; no other configuration declares either
#[test]
fn zicclsm_descriptor_declares_both_straddle_families() {
    let mixed = Configuration::ALL_ON.with(Addon::Xbigint);
    for configuration in Configuration::ALL.into_iter().chain([mixed]) {
        let row = rows::fixture(configuration, 2).unwrap();
        let trace_max = row.fields().sizes.trace_bits.ilog2();
        let kinds: Vec<_> = (FamilyEntry::of(configuration).into_iter())
            .filter(|entry| matches!(entry.kind, 9 | 10))
            .map(|entry| (entry.kind, entry.n_max))
            .collect();
        let domains: Vec<_> = row
            .fields()
            .record_domains
            .iter()
            .filter(|domain| domain.key.component_slot == ZICCLSM_SLOT)
            .map(|domain| {
                (
                    domain.key.class_id,
                    domain.allow_absent,
                    domain.max_real_records,
                )
            })
            .collect();
        if configuration.zicclsm() {
            assert_eq!(kinds, [(9, 32), (10, 32)], "{configuration}");
            assert_eq!(
                domains,
                (0..37)
                    .map(|id| (id, true, 1 << trace_max))
                    .collect::<Vec<_>>(),
                "{configuration}"
            );
        } else {
            assert!(kinds.is_empty(), "{configuration}");
            assert!(domains.is_empty(), "{configuration}");
        }
    }
}

// keep: (e) both straddle declarations share the trace budget, with one cycle per reserved slot
#[test]
fn zicclsm_joint_budget_counts_straddles_once_per_cycle() {
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let row = rows::fixture(configuration, 2).unwrap();
    let families = FamilyEntry::of(configuration);
    let dimensions = Dimensions {
        trace_bits: 2,
        ram_bits: 5,
        bytecode_bits: 4,
    };
    let header = BigintHeader {
        counts: Default::default(),
        integer_counts: Default::default(),
    };
    for exponents in [[0, 0], [3, 0], [0, 3], [2, 2]] {
        row.check_joint_header(dimensions, &families, &exponents, header)
            .unwrap();
    }
    for exponents in [[3, 1], [3, 3]] {
        assert!(matches!(
            row.check_joint_header(dimensions, &families, &exponents, header),
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Resource("live cycles")
            ))
        ));
    }
}

// keep: (e) a straddle family-size byte is 0 or 1+m with m at most log T, at every Zicclsm configuration
#[test]
fn straddle_family_size_byte_is_zero_or_one_plus_m() {
    for configuration in zicclsm_configurations() {
        let families = FamilyEntry::of(configuration);
        let zeros = vec![0; FamilyEntry::exponent_entries(&families).count()];
        for log_T in [1_u8, 5, 20, 31] {
            FamilyDescriptor::check_exponents_at(&families, &zeros, log_T).unwrap();
            for (index, _) in FamilyEntry::exponent_entries(&families)
                .enumerate()
                .filter(|(_, e)| e.kind >= 9)
            {
                let with = |byte: u8| {
                    let mut exponents = zeros.clone();
                    exponents[index] = byte;
                    FamilyDescriptor::check_exponents_at(&families, &exponents, log_T)
                };
                for m in 0..=log_T {
                    with(1 + m).unwrap();
                }
                for byte in [2 + log_T, 33, u8::MAX] {
                    assert!(matches!(
                        with(byte),
                        Err(BinaryJoltVerifierError::FamilyExponent { family, exponent })
                            if family == index && exponent == byte
                    ));
                }
            }
        }
    }
}
