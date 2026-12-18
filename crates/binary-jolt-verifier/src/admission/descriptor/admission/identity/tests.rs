#![expect(clippy::unwrap_used, reason = "tests construct valid rows")]

use crate::admission::descriptor::{rows, DomainError};
use crate::bitz::plan::BitzVersion;
use binary_jolt_arith::{Addon, Configuration};
use sha3::{Digest, Sha3_256};
use std::collections::BTreeSet;

use super::check_integer_version;

fn port_configurations() -> [Configuration; 3] {
    let keccak = Configuration::RV64I.with(Addon::Xkeccak);
    let bigint = Configuration::RV64I.with(Addon::Xbigint);
    [keccak, bigint, keccak.with(Addon::Xbigint)]
}

// keep: (c) each port configuration and mode has one descriptor identity, recomputed from its framing
#[test]
fn port_descriptor_identity_is_one_per_configuration_and_mode() {
    let mut digests = BTreeSet::new();
    let extra = [Configuration::RV64I, Configuration::RV64I.with(Addon::M)];
    for configuration in port_configurations().into_iter().chain(extra) {
        for mode in [1, 2] {
            let row = rows::fixture(configuration, mode).unwrap();
            let admits_version = configuration.m() || configuration.xbigint();
            for supplied in [None, Some(4), Some(5), Some(7), Some(8), Some(u16::MAX)] {
                assert_eq!(
                    check_integer_version(&row, supplied),
                    Err(DomainError::NotAdmitted)
                );
            }
            let pinned = Some(BitzVersion::DESCRIPTOR_VERSION);
            assert_eq!(check_integer_version(&row, pinned).is_ok(), admits_version);
            let bytes = row.encode();
            let mut hash = Sha3_256::new();
            hash.update(b"binary-jolt/registration-descriptor/v1\0");
            hash.update((bytes.len() as u32).to_le_bytes());
            hash.update(&bytes);
            assert_eq!(row.digest().0, <[u8; 32]>::from(hash.finalize()));
            assert!(digests.insert(row.digest()), "{configuration} mode {mode}");
        }
    }
    assert_eq!(digests.len(), 10);
}

// keep: (e) proof-header port declarations reach descriptor admission without a panic
#[test]
fn port_descriptor_admission_never_panics() {
    use crate::admission::descriptor::{
        bigint_keys, tests::absent, PresentRecords, RecordKey, KECCAK_SLOT,
    };
    use crate::admission::Dimensions;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    const EXPONENTS: [u8; 7] = [0, 1, 9, 32, 63, 64, u8::MAX];
    const COUNTS: [u64; 7] = [
        0,
        1,
        (1 << 32) - 1,
        1 << 32,
        (1 << 32) + 1,
        u32::MAX as u64,
        u64::MAX,
    ];
    let keccak = Configuration::RV64I.with(Addon::Xkeccak);
    let configurations = [
        keccak,
        Configuration::RV64I.with(Addon::Xbigint),
        keccak.with(Addon::Xbigint),
    ];
    let rows = configurations
        .into_iter()
        .flat_map(|configuration| [1, 2].map(|mode| rows::fixture(configuration, mode).unwrap()))
        .chain([rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap()]);
    let keccak_key = RecordKey {
        component_slot: KECCAK_SLOT,
        class_id: 0,
    };
    for row in rows {
        for key in std::iter::once(keccak_key).chain(bigint_keys()) {
            for (log_rows, real_records) in EXPONENTS
                .into_iter()
                .flat_map(|log_rows| COUNTS.map(|count| (log_rows, count)))
            {
                let mut declarations = absent(&row);
                let Some(declaration) = declarations.iter_mut().find(|entry| entry.key == key)
                else {
                    continue;
                };
                declaration.present = Some(PresentRecords {
                    log_rows,
                    real_records,
                });
                for trace_bits in [0, 1, 28, 63, 64, u8::MAX] {
                    let dimensions = Dimensions {
                        trace_bits,
                        ram_bits: 20,
                        bytecode_bits: 6,
                    };
                    let admitted = catch_unwind(AssertUnwindSafe(|| {
                        row.validate_declarations(&declarations, dimensions)
                    }));
                    assert!(
                        admitted.is_ok(),
                        "{key:?} {log_rows} {real_records} {trace_bits}"
                    );
                }
            }
        }
    }
}
