use super::{FamilyEntry, KeyError, ProgramKey, ProgramMetadata, StaticGeometry, StaticProfile};
use crate::admission::descriptor::{rows, DescriptorDigest, DomainError};
use crate::admission::Admission;
use crate::admission::DescriptorPolicy;
use crate::format::KeyKind;
use crate::whir::WhirBits;
use binary_jolt_arith::{Addon, Configuration};

// keep: (e) rejects unadmitted and mismatched descriptor keys
#[test]
fn descriptor_key_admits_the_expected_row_and_compares_the_wire() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let committed_row = rows::fixture(configuration, 2).unwrap();
    let public_row = rows::fixture(configuration, 1).unwrap();
    let committed = committed_row.digest();
    let public = public_row.digest();
    let production = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))
        .unwrap()
        .digest();
    let retired = [
        "4c2a85c9c5c5ad9877988aac23e4028fdc72f0643eb923a4677978b6afd2efc9",
        "8ca6a6e349724883ec2bab771e6ee2021eecc389879d05c245a3a6a989846889",
    ]
    .map(|hex| {
        let mut digest = [0; 32];
        for (byte, pair) in digest.iter_mut().zip(hex.as_bytes().as_chunks::<2>().0) {
            *byte = u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap();
        }
        DescriptorDigest(digest)
    });
    let mut bytes = Vec::new();
    KeyKind::Registered.write(&mut bytes);
    bytes.extend(committed.0);
    assert!(matches!(
        ProgramKey::<WhirBits>::from_bytes_descriptor(
            &(),
            committed,
            &bytes,
            &Admission::admit(DescriptorPolicy::release(), &public_row.encode()).unwrap()
        ),
        Err(KeyError::Descriptor(DomainError::NotAdmitted))
    ));
    {
        let admission =
            Admission::admit(DescriptorPolicy::experimental(), &committed_row.encode()).unwrap();
        for pending in [production, DescriptorDigest([0xff; 32]), public]
            .into_iter()
            .chain(retired)
        {
            let mut pending_bytes = Vec::new();
            KeyKind::Registered.write(&mut pending_bytes);
            pending_bytes.extend(pending.0);
            assert!(matches!(
                ProgramKey::<WhirBits>::from_bytes_descriptor(
                    &(),
                    committed,
                    &pending_bytes,
                    &admission
                ),
                Err(KeyError::Descriptor(DomainError::Context(
                    "key registration"
                )))
            ));
            assert!(matches!(
                ProgramKey::<WhirBits>::from_bytes_descriptor(&(), pending, &bytes, &admission),
                Err(KeyError::Descriptor(DomainError::NotAdmitted))
            ));
        }
        assert!(matches!(
            ProgramKey::<WhirBits>::from_bytes_descriptor(&(), committed, &bytes, &admission),
            Err(KeyError::HeaderLength)
        ));
        let metadata = ProgramMetadata {
            pad_index: None,
            profile: StaticProfile::new(configuration),
            pc_base: 16,
            entry_pc: 16,
            geometry: StaticGeometry::configured(configuration, 1, 2).unwrap(),
            extent: 1,
            lowest_address: 0,
            image_start: 2,
            families: FamilyEntry::of(configuration),
        };
        ProgramKey::<WhirBits>::check_descriptor_context(committed, &metadata, &admission).unwrap();
        {
            let admission =
                Admission::admit(DescriptorPolicy::experimental(), &public_row.encode()).unwrap();
            assert!(matches!(
                ProgramKey::<WhirBits>::check_descriptor_context(public, &metadata, &admission),
                Err(KeyError::Descriptor(DomainError::Context("program mode")))
            ));
        };
    };
}
