use super::*;
use crate::admission::bounds::CompilationBound;
use crate::admission::descriptor::rows;
use binary_jolt_arith::Addon;

// keep: (e) rejects staged compilation exceeding descriptor caps
#[test]
fn staged_compilation_enforces_each_descriptor_cap() {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Xgf128)
        .with(Addon::Zbc);
    let layout = Layout::new_with_configuration(4, 5, 0, configuration).unwrap();
    let families = FamilyEntry::of(configuration);
    let exponents = families
        .iter()
        .map(|entry| u8::from(entry.kind != 3))
        .collect::<Vec<_>>();
    let base = FamilyDescriptor::new(&layout, 12, &families, &exponents).unwrap();
    let staged = base.with_integer_counts(&[1; MOpcode::ALL.len()]).unwrap();
    let bound = CompilationBound::staged(&staged).unwrap();
    let row = rows::fixture(configuration, 1).unwrap();
    assert!(row.validate_resources(bound).is_ok());
    let caps = row.fields().caps;
    let at_cap = CompilationBound {
        tiles: caps.tiles,
        coefficient_entries: caps.expanded_coefficients,
        pointer_read_entries: caps.pointer_read_entries,
    };
    assert_eq!(row.validate_resources(at_cap), Ok(()));
    for (name, over_cap) in [
        (
            "tiles",
            CompilationBound {
                tiles: caps.tiles + 1,
                ..at_cap
            },
        ),
        (
            "expanded coefficients",
            CompilationBound {
                coefficient_entries: caps.expanded_coefficients + 1,
                ..at_cap
            },
        ),
        (
            "pointer reads",
            CompilationBound {
                pointer_read_entries: caps.pointer_read_entries + 1,
                ..at_cap
            },
        ),
    ] {
        assert_eq!(
            row.validate_resources(over_cap),
            Err(DomainError::Resource(name))
        );
    }
}

// keep: (e) chunk rows permit absence and every Keccak height through the cap
#[test]
fn registered_keccak_exponent_respects_record_domain() {
    use crate::admission::descriptor::{exponent_mask, rows::RV64IM_ZICCLSM_XKECCAK, KECCAK_SLOT};
    use crate::admission::{AdmissionError, DescriptorPolicy};

    let configuration = RV64IM_ZICCLSM_XKECCAK;
    let families = FamilyEntry::of(configuration);
    let dims = Dimensions {
        trace_bits: 11,
        ram_bits: 10,
        bytecode_bits: 4,
    };
    let header = BigintHeader {
        counts: Default::default(),
        integer_counts: Default::default(),
    };
    let fixture = rows::fixture(configuration, 2).unwrap();
    let single = |row: &RegistrationDescriptor, sizes: &[u8]| {
        let records = RegisteredRecords::Online(&header.integer_counts);
        check_header_records(row, &families, sizes, records, dims)
    };
    assert_eq!(
        single(&fixture, &[0, 1, 0, 0]),
        Err(DomainError::Declarations)
    );
    for role in [Role::Single, Role::First] {
        for allow_absent in [false, true] {
            let mut fields = fixture.fields().clone();
            let domain = fields
                .record_domains
                .iter_mut()
                .find(|domain| domain.key.component_slot == KECCAK_SLOT)
                .unwrap();
            domain.allow_absent = allow_absent;
            domain.present_log_rows = exponent_mask(0, 10);
            domain.key_log_rows_max = 10;
            domain.max_real_records = 1 << 10;
            let wire = RegistrationDescriptor::from_fields_unchecked(fields).encode();
            let admission = DescriptorPolicy::experimental().admit(&wire);
            if !allow_absent {
                assert_eq!(
                    admission,
                    Err(AdmissionError::Descriptor(DomainError::Restriction(
                        "record domain"
                    )))
                );
                continue;
            }
            let admission = admission.unwrap();
            let row = admission.descriptor();
            for byte in (0..=12).chain([255]) {
                let expected = byte <= 11;
                let sizes = [byte, 0, 0, 0, 0];
                let admitted = if role == Role::Single {
                    single(row, &sizes).is_ok()
                } else {
                    row.check_joint_header(dims, &families, &sizes, header)
                        .is_ok()
                };
                assert_eq!(admitted, expected, "{role:?} {byte} {allow_absent}");
            }
        }
    }
}
