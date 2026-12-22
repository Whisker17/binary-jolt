#![expect(clippy::unwrap_used, reason = "tests use the pending production rows")]

use super::super::production::{minimum_cycles, GF128_CYCLES, ZBC_CYCLES};
use super::super::tests::absent;
use super::super::{
    exponent_mask, rows, Declaration, DomainError, PresentRecords, RecordKey, RecordLimits,
    RegistrationDescriptor, GF128_SLOT, INTEGER_SLOT, KECCAK_SLOT, ZBC_SLOT,
};
use crate::admission::Dimensions;
use crate::bitz::plan::IntegerClass;
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration};

fn native_families(configuration: Configuration) -> Vec<(RecordKey, u64, &'static str)> {
    let keccak = family_key(KECCAK_SLOT);
    let cycles = minimum_cycles(keccak, 0, 1).unwrap();
    let mut families = vec![(keccak, cycles, "Keccak records")];
    if configuration.xgf128() {
        families.push((family_key(GF128_SLOT), GF128_CYCLES.into(), "GF128 records"));
    }
    if configuration.zbc() {
        families.push((family_key(ZBC_SLOT), ZBC_CYCLES.into(), "Zbc records"));
    }
    families
}

fn production_rows() -> Vec<RegistrationDescriptor> {
    vec![rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap()]
}

fn dimensions(trace_bits: u8) -> Dimensions {
    Dimensions {
        trace_bits,
        ram_bits: 20,
        bytecode_bits: 6,
    }
}

fn integer_key(class: IntegerClass) -> RecordKey {
    RecordKey {
        component_slot: INTEGER_SLOT,
        class_id: class as u16,
    }
}

fn m_key(opcode: MOpcode) -> RecordKey {
    integer_key(IntegerClass::of_opcode(opcode))
}

fn family_key(slot: u8) -> RecordKey {
    RecordKey {
        component_slot: slot,
        class_id: 0,
    }
}

/// The canonical honest declaration of `count` live records of `key`.
fn declare(row: &RegistrationDescriptor, key: RecordKey, count: u64) -> Vec<Declaration> {
    let log_rows = count.next_power_of_two().ilog2();
    let real_records = count;
    let mut declarations = absent(row);
    declarations
        .iter_mut()
        .find(|declaration| declaration.key == key)
        .unwrap()
        .present = Some(PresentRecords {
        log_rows: log_rows as u8,
        real_records,
    });
    declarations
}

fn check(
    row: &RegistrationDescriptor,
    key: RecordKey,
    count: u64,
    trace_bits: u8,
) -> Result<(), DomainError> {
    row.validate_declarations(&declare(row, key, count), dimensions(trace_bits))
        .map(drop)
}

fn limit(limits: &RecordLimits, key: RecordKey) -> u64 {
    limits
        .domains
        .iter()
        .find_map(|&(domain, limit)| (domain == key).then_some(limit))
        .unwrap()
}

/// The row's cap on one domain's live count.
fn domain_cap(row: &RegistrationDescriptor, key: RecordKey) -> u64 {
    let domain = row
        .fields()
        .record_domains
        .iter()
        .find(|domain| domain.key == key)
        .unwrap();
    domain.max_real_records.min(1 << domain.key_log_rows_max)
}

/// Independent per-class Xbigint ceiling: `floor(2^35 / b_i^+)` capped by the outer `2^27` M
/// total (`2^27, 2^26, 2^25, 2^24`).
fn independent_xbigint_cap(key: RecordKey) -> u64 {
    match key.record_type().unwrap() {
        RecordType::M(
            MOpcode::MUL
            | MOpcode::MULH
            | MOpcode::MULHSU
            | MOpcode::MULHU
            | MOpcode::MULW
            | MOpcode::DIVW
            | MOpcode::DIVUW
            | MOpcode::REMW
            | MOpcode::REMUW,
        ) => 1_u64 << 27,
        RecordType::M(MOpcode::DIV | MOpcode::DIVU | MOpcode::REM | MOpcode::REMU) => 1_u64 << 26,
        RecordType::Bigint(flavour) => {
            if flavour.is_inverse() {
                1_u64 << 25
            } else {
                1_u64 << 24
            }
        }
        RecordType::GfMultiply(_)
        | RecordType::Keccak(_)
        | RecordType::CarrylessMultiply(_)
        | RecordType::StraddleLoad(_)
        | RecordType::StraddleStore(_) => u64::MAX,
    }
}

fn expected_limit(row: &RegistrationDescriptor, key: RecordKey, trace_bits: u8) -> u64 {
    let base = domain_cap(row, key).min(1_u64 << trace_bits);
    if row.fields().configuration.xbigint() {
        base.min(independent_xbigint_cap(key))
    } else {
        base
    }
}

#[test]
fn every_pure_vertex_fits_its_cycle_budget_or_hits_its_cap() {
    for row in production_rows() {
        let configuration = row.fields().configuration;
        let mut families = native_families(configuration);
        families.extend([
            (m_key(MOpcode::MUL), 1, "M capacities"),
            (m_key(MOpcode::REM), 1, "M capacities"),
            (m_key(MOpcode::MULW), 1, "M capacities"),
            (
                integer_key(IntegerClass::Secp256k1MulMod),
                1,
                "bigint records",
            ),
            (
                integer_key(IntegerClass::Secp256k1InvMod),
                1,
                "bigint records",
            ),
        ]);
        let trace_max = 63 - row.fields().sizes.trace_bits.leading_zeros() as u8;
        for trace_bits in 1..=trace_max {
            let limits = row.record_limits(trace_bits).unwrap();
            assert_eq!(limits.m_records, 1 << trace_bits.min(27));
            for &(key, cap) in &limits.domains {
                let case = format!("{configuration} t={trace_bits} {key:?}");
                assert_eq!(cap, expected_limit(&row, key, trace_bits), "{case}");
            }
            for &(key, cycles, name) in &families {
                let cap = expected_limit(&row, key, trace_bits);
                let vertex = (1_u64 << trace_bits) / cycles;
                if vertex == 0 {
                    continue;
                }
                let count = vertex.min(cap);
                let case = format!("{configuration} t={trace_bits} {key:?}");
                assert_eq!(check(&row, key, count, trace_bits), Ok(()), "{case}");
                assert!(limit(&limits, key) >= count, "{case}");
                if vertex > cap {
                    assert_eq!(limit(&limits, key), cap, "{case}");
                    assert_eq!(
                        check(&row, key, cap + 1, trace_bits),
                        Err(DomainError::Resource(name)),
                        "{case}"
                    );
                }
            }
        }
    }
}

/// `row` with native domain `key` capped at `2^log_cap` records: the whole
/// domain as a production row declares it, or only its record count.
fn narrowed(
    row: &RegistrationDescriptor,
    key: RecordKey,
    log_cap: u8,
    whole: bool,
) -> RegistrationDescriptor {
    let mut fields = row.fields().clone();
    let domain = fields
        .record_domains
        .iter_mut()
        .find(|domain| domain.key == key)
        .unwrap();
    if whole {
        domain.present_log_rows = exponent_mask(0, log_cap);
        domain.key_log_rows_max = log_cap;
    }
    domain.max_real_records = 1 << log_cap;
    RegistrationDescriptor::from_fields_unchecked(fields)
}

#[test]
fn narrowed_native_domains_reject_their_cap_plus_one() {
    // The production native caps reach the largest trace, so no pure vertex
    // exceeds them; a cap of 2^12 leaves cap + 1 inside the trace.
    const LOG_CAP: u8 = 12;
    for row in production_rows() {
        let configuration = row.fields().configuration;
        let trace_max = 63 - row.fields().sizes.trace_bits.leading_zeros() as u8;
        for (key, cycles, name) in native_families(configuration) {
            for whole in [true, false] {
                let narrow = narrowed(&row, key, LOG_CAP, whole);
                let cap = domain_cap(&narrow, key);
                assert_eq!(cap, 1 << LOG_CAP);
                let mut rejected = 0;
                for trace_bits in 1..=trace_max {
                    if (1_u64 << trace_bits) / cycles <= cap {
                        continue;
                    }
                    let case = format!("{configuration} t={trace_bits} {key:?}");
                    let limits = narrow.record_limits(trace_bits).unwrap();
                    assert_eq!(limit(&limits, key), cap, "{case}");
                    assert_eq!(check(&narrow, key, cap, trace_bits), Ok(()), "{case}");
                    assert_eq!(
                        check(&narrow, key, cap + 1, trace_bits),
                        Err(DomainError::Resource(name)),
                        "{case}"
                    );
                    // The production cap admits the same count.
                    assert_eq!(check(&row, key, cap + 1, trace_bits), Ok(()), "{case}");
                    rejected += 1;
                }
                assert!(rejected > 0, "{configuration} {key:?}");
            }
        }
    }
}

#[test]
fn single_t1_and_short_keccak_follow_the_live_cycle_budget() {
    for row in production_rows() {
        assert_eq!(check(&row, m_key(MOpcode::MUL), 2, 1), Ok(()));
        let limits = row.record_limits(1).unwrap();
        assert_eq!(limits.m_records, 2);
        assert_eq!(
            row.validate_integer_counts(
                &MOpcode::ALL.map(|op| 3 * u64::from(op == MOpcode::MUL)),
                1
            ),
            Err(DomainError::Resource("live cycles"))
        );
        if row.fields().configuration.xgf128() {
            assert_eq!(check(&row, family_key(GF128_SLOT), 1, 1), Ok(()));
        }
        let keccak = family_key(KECCAK_SLOT);
        for trace_bits in 1..=8 {
            assert_eq!(check(&row, keccak, 1, trace_bits), Ok(()));
        }
        assert_eq!(
            check(&row, keccak, 1 << 10, 9),
            Err(DomainError::Resource("live cycles"))
        );
        assert_eq!(check(&row, keccak, 1, 6), Ok(()));
    }
}

#[test]
fn rounded_headers_that_no_honest_prover_emits_are_malformed() {
    for row in production_rows() {
        let present = |key: RecordKey, log_rows: u8, real_records: u64| {
            let mut declarations = absent(&row);
            declarations
                .iter_mut()
                .find(|declaration| declaration.key == key)
                .unwrap()
                .present = Some(PresentRecords {
                log_rows,
                real_records,
            });
            row.validate_declarations(&declarations, dimensions(20))
                .map(drop)
        };
        let mul = m_key(MOpcode::MUL);
        let keccak = family_key(KECCAK_SLOT);
        for (key, log_rows, real_records) in [
            (mul, 2, 5),
            (mul, 3, 0),
            (mul, 0, u64::MAX),
            (keccak, 8, 257),
        ] {
            assert_eq!(
                present(key, log_rows, real_records),
                Err(DomainError::Declarations),
                "{key:?} {log_rows} {real_records}"
            );
        }
        assert_eq!(present(mul, 3, 5), Ok(()));
        assert_eq!(present(keccak, 8, 256), Ok(()));
        assert_eq!(present(keccak, 10, 1_024), Ok(()));
        // An all-padding Keccak table above the trace exponent is still a capacity refusal.
        assert_eq!(
            row.validate_declarations(&declare(&row, keccak, 1 << 17), dimensions(16))
                .map(drop),
            Err(DomainError::Resource("live cycles"))
        );
    }
    let fixture = rows::fixture(Configuration::RV64I.with(Addon::M), 1).unwrap();
    let mut declarations = absent(&fixture);
    declarations
        .iter_mut()
        .find(|declaration| declaration.key == m_key(MOpcode::MUL))
        .unwrap()
        .present = Some(PresentRecords {
        log_rows: 0,
        real_records: u64::MAX,
    });
    assert_eq!(
        fixture
            .validate_declarations(&declarations, dimensions(20))
            .map(drop),
        Err(DomainError::Declarations)
    );
}

#[test]
fn record_limits_stop_at_a_record_cap_below_the_mask_top() {
    let caps = [(MOpcode::DIVU, 34_191), (MOpcode::REMU, 11)];
    let row = {
        let mut fields = production_rows().pop().unwrap().fields().clone();
        for (opcode, cap) in caps {
            let domain = fields
                .record_domains
                .iter_mut()
                .find(|domain| domain.key == m_key(opcode))
                .unwrap();
            domain.max_real_records = cap;
        }
        RegistrationDescriptor::from_fields_unchecked(fields)
    };
    let limits = row.record_limits(23).unwrap();
    for (opcode, cap) in caps {
        let key = m_key(opcode);
        assert_eq!(limit(&limits, key), cap);
        assert_eq!(check(&row, key, cap, 23), Ok(()));
        assert_eq!(
            check(&row, key, cap + 1, 23),
            Err(DomainError::Resource("M records"))
        );
    }
}
