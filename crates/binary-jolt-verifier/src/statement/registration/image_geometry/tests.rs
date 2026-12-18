#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests build bounded canonical geometry and mutate known fields"
)]

use super::{
    GeneratedIntegerEntry, GeneratedSingleRoute, PinnedContinuationGeometry, PinnedIntegerGeometry,
};
use crate::hash_suite::HashSuite;
use crate::{
    admission::descriptor::DescriptorDigest,
    bitz::prepared::PreparedInteger,
    commitment::StaticGeometry,
    hosting::Hosting,
    key::{FamilyEntry, ProgramMetadata, StaticProfile},
    statement::{FamilyDescriptor, IntegerHeader, Statement},
};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, Layout, TraceExponent};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig},
};

fn retained_geometry() -> (FamilyDescriptor, PinnedIntegerGeometry<'static>) {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Xgf128)
        .with(Addon::Xkeccak);
    let entries = FamilyEntry::of(configuration);
    let exponents: Vec<_> = entries
        .iter()
        .flat_map(|entry| {
            let size = if matches!(entry.kind, 1 | 2) { 10 } else { 0 };
            std::iter::once(size).chain((entry.kind == 2).then_some(0))
        })
        .collect();
    let layout = Layout::new_with_configuration(8, 14, 0, configuration).unwrap();
    let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
    let families = FamilyDescriptor::new(&layout, 16, &entries, &exponents)
        .unwrap()
        .with_integer_counts(&counts)
        .unwrap();
    let geometry = pinned(&families, entries);
    (families, geometry)
}

fn pinned(
    families: &FamilyDescriptor,
    entries: Vec<FamilyEntry>,
) -> PinnedIntegerGeometry<'static> {
    let (placement, _) = PreparedInteger::placement(families).unwrap();
    let layout = families.layout();
    PinnedIntegerGeometry {
        log_K_bytecode: layout.log_K_bytecode(),
        lowest_address: layout.lowest_address(),
        families: entries.leak(),
        bytecode_widths: layout
            .bytecode_ra()
            .iter()
            .map(|chunk| chunk.bits())
            .collect::<Vec<_>>()
            .leak(),
        ram_widths: layout
            .ram_ra()
            .iter()
            .map(|chunk| chunk.bits())
            .collect::<Vec<_>>()
            .leak(),
        log_committed_sheets: placement.geometry().log_committed_sheets(),
        rects: placement.geometry().rects().to_vec().leak(),
        pointer_chunks: placement
            .pointer()
            .map(|pointer| pointer.widths().len() as u32),
        retained_pointer_chunks: families
            .binary_pointer()
            .map(|pointer| pointer.chunks().len()),
        placement_digest: families.digest(HashSuite::Sha3_256),
        registration_digest: [7; 32],
        version: None,
        hosting: Hosting::native,
    }
}

// keep: (e) rejects staged geometry with mismatched family exponents
#[test]
fn generated_integer_geometry_preserves_mixed_retained_segments() {
    let (families, geometry) = retained_geometry();
    let (placement, _) = PreparedInteger::placement(&families).unwrap();
    let exponents: Vec<_> = families
        .families
        .iter()
        .map(|(_, exponent)| *exponent)
        .collect();
    let header = IntegerHeader {
        log_T: TraceExponent::literal::<16>(),
        log_K_ram: 14,
        native: exponents.as_slice().into(),
        final_pc: RAM_START_ADDRESS,
        counts: placement.counts(),
    };
    let layout = families.layout();
    let materialized = geometry
        .materialize(
            (
                layout.log_K_bytecode(),
                layout.lowest_address(),
                layout.configuration(),
            ),
            &header,
            geometry.families,
            None,
        )
        .unwrap();
    assert_eq!(materialized, families);
    let mut bad_exponents = exponents.clone();
    bad_exponents[0] += 1;
    let invalid = IntegerHeader {
        native: bad_exponents.as_slice().into(),
        ..header
    };
    assert!(geometry
        .materialize(
            (
                layout.log_K_bytecode(),
                layout.lowest_address(),
                layout.configuration()
            ),
            &invalid,
            geometry.families,
            None,
        )
        .is_err());
}

// keep: (e) rejects reuse of prepared arithmetic for a different header
#[test]
fn generated_arithmetic_matches_exact_admitted_header_shape() {
    let (families, geometry) = retained_geometry();
    let (placement, _) = PreparedInteger::placement(&families).unwrap();
    let exponents: &[u8] = families.exponents().leak();
    let descriptor = DescriptorDigest(geometry.registration_digest);
    let mut entry = GeneratedIntegerEntry {
        route: GeneratedSingleRoute::Bare,
        log_T: 16,
        counts: *placement.counts(),
        arithmetic: None,
        log_K_ram: 14,
        family_exponents: exponents,
        geometry,
    };
    let configuration = families.layout().configuration();
    let mut metadata = ProgramMetadata {
        profile: StaticProfile::new(configuration),
        geometry: StaticGeometry::for_image_words(configuration, 8, 1).unwrap(),
        lowest_address: 0,
        families: entry.geometry.families.to_vec(),
        pc_base: RAM_START_ADDRESS,
        entry_pc: RAM_START_ADDRESS,
        extent: 1,
        image_start: RAM_START_ADDRESS / 8,
        pad_index: None,
    };
    let statement = Statement {
        continuation: None,
        device: JoltDevice::new(&MemoryConfig {
            program_size: Some(8),
            ..MemoryConfig::default()
        }),
    };
    let header = IntegerHeader {
        log_T: TraceExponent::literal::<16>(),
        log_K_ram: 14,
        native: exponents.into(),
        final_pc: RAM_START_ADDRESS,
        counts: placement.counts(),
    };
    assert!(entry.matches(
        descriptor,
        &metadata,
        &statement,
        &header,
        GeneratedSingleRoute::Bare
    ));
    assert!(!entry.matches(
        descriptor,
        &metadata,
        &statement,
        &header,
        GeneratedSingleRoute::Advised
    ));
    entry.geometry.registration_digest = [8; 32];
    assert!(!entry.matches(
        descriptor,
        &metadata,
        &statement,
        &header,
        GeneratedSingleRoute::Bare
    ));
    entry.geometry.registration_digest = descriptor.0;
    entry.log_T += 1;
    assert!(!entry.matches(
        descriptor,
        &metadata,
        &statement,
        &header,
        GeneratedSingleRoute::Bare
    ));
    entry.log_T -= 1;
    entry.counts[0] += 1;
    assert!(!entry.matches(
        descriptor,
        &metadata,
        &statement,
        &header,
        GeneratedSingleRoute::Bare
    ));
    entry.counts[0] -= 1;
    metadata.families[0].n_max -= 1;
    assert!(!entry.matches(
        descriptor,
        &metadata,
        &statement,
        &header,
        GeneratedSingleRoute::Bare
    ));
}

// keep: (e) pinned and exact admission reject a map, pointer, widths or counts the counts do not derive
#[test]
fn integer_admission_rederives_the_unified_map_from_the_counts() {
    let (families, geometry) = retained_geometry();
    let (placement, _) = PreparedInteger::placement(&families).unwrap();
    let exponents: Vec<_> = families.families.iter().map(|(_, e)| *e).collect();
    let header = IntegerHeader {
        log_T: TraceExponent::literal::<16>(),
        log_K_ram: 14,
        native: exponents.as_slice().into(),
        final_pc: RAM_START_ADDRESS,
        counts: placement.counts(),
    };
    let layout = families.layout();
    let site = (
        layout.log_K_bytecode(),
        layout.lowest_address(),
        layout.configuration(),
    );
    let admits = |geometry: &PinnedIntegerGeometry| {
        geometry
            .materialize(site, &header, geometry.families, None)
            .is_ok()
    };
    assert!(admits(&geometry));
    let (advice, pointer) = placement.record_rects().unwrap();
    let (advice, span) = (advice.spans()[0].rect, pointer.spans()[0].rect);
    let mut rects = geometry.rects.to_vec();
    let at = |rect| rects.iter().position(|&r| r == rect).unwrap();
    let (a, p) = (at(advice), at(span));
    rects[a] = Rect {
        column: span.column,
        row: span.row,
        ..advice
    };
    rects[p] = Rect {
        column: advice.column,
        row: advice.row,
        ..span
    };
    let swapped = PinnedIntegerGeometry {
        rects: rects.leak(),
        ..geometry
    };
    assert!(!admits(&swapped));
    let chunks = PinnedIntegerGeometry {
        pointer_chunks: geometry.pointer_chunks.map(|n| n + 1),
        ..geometry
    };
    assert!(!admits(&chunks));
    let mut ram_widths = geometry.ram_widths.to_vec();
    let last = ram_widths.pop().unwrap();
    ram_widths.extend([last - 1, 1]);
    let widths = PinnedIntegerGeometry {
        ram_widths: ram_widths.leak(),
        ..geometry
    };
    assert!(!admits(&widths));

    let configuration = layout.configuration();
    let entries = FamilyEntry::of(configuration);
    let base = Layout::new_with_configuration(8, 14, 0, configuration).unwrap();
    for counts in [
        MOpcode::ALL.map(|opcode| (u64::from(opcode == MOpcode::MUL) << 16) | 1),
        MOpcode::ALL.map(|opcode| if opcode == MOpcode::MUL { u64::MAX } else { 1 }),
    ] {
        let exact = FamilyDescriptor::new(&base, 16, &entries, &exponents)
            .unwrap()
            .with_integer_counts(&counts);
        assert!(exact.is_err());
    }
}

// keep: (e) exact decode with an admitted placement still rejects a differing claim
#[test]
fn admitted_integer_geometry_is_checked_against_the_claim() {
    let (families, geometry) = retained_geometry();
    let (placement, _) = PreparedInteger::placement(&families).unwrap();
    let exponents: Vec<_> = families.families.iter().map(|(_, e)| *e).collect();
    let header = IntegerHeader {
        log_T: TraceExponent::literal::<16>(),
        log_K_ram: 14,
        native: exponents.as_slice().into(),
        final_pc: RAM_START_ADDRESS,
        counts: placement.counts(),
    };
    let layout = families.layout();
    let site = (
        layout.log_K_bytecode(),
        layout.lowest_address(),
        layout.configuration(),
    );
    let base = Layout::new_with_configuration(8, 14, 0, layout.configuration()).unwrap();
    let admitted = FamilyDescriptor::new(&base, 16, geometry.families, &exponents)
        .unwrap()
        .with_integer_counts(placement.counts())
        .unwrap();
    let materialized = geometry
        .materialize(site, &header, geometry.families, Some(admitted.clone()))
        .unwrap();
    assert_eq!(materialized, families);
    let chunks = PinnedIntegerGeometry {
        pointer_chunks: geometry.pointer_chunks.map(|n| n + 1),
        ..geometry
    };
    let mut rects = geometry.rects.to_vec();
    rects.swap(0, 1);
    let swapped = PinnedIntegerGeometry {
        rects: rects.leak(),
        ..geometry
    };
    for claimed in [chunks, swapped] {
        assert!(claimed
            .materialize(site, &header, geometry.families, Some(admitted.clone()))
            .is_err());
    }
}

// keep: (e) a Keccak continuation image binds its M pointer claim
#[test]
fn keccak_continuation_rejects_a_dropped_m_pointer() {
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak);
    let entries = FamilyEntry::of(configuration);
    let exponents: Vec<_> = entries
        .iter()
        .flat_map(|entry| {
            let size = if entry.kind == 2 { 10 } else { 0 };
            std::iter::once(size).chain((entry.kind == 2).then_some(0))
        })
        .collect();
    let layout = Layout::new_with_configuration(8, 14, 0, configuration).unwrap();
    let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
    let families = FamilyDescriptor::new(&layout, 16, &entries, &exponents)
        .unwrap()
        .with_integer_counts(&counts)
        .unwrap();
    let integer = pinned(&families, entries);
    assert!(!families.keccak_ports().is_empty() && integer.pointer_chunks.is_some());
    let header = IntegerHeader {
        log_T: TraceExponent::literal::<16>(),
        log_K_ram: 14,
        native: exponents.as_slice().into(),
        final_pc: RAM_START_ADDRESS,
        counts: &counts,
    };
    let site = (8, 0, configuration);
    let admit = |integer| {
        PinnedContinuationGeometry { integer }.materialize(site, &header, integer.families, None)
    };
    assert_eq!(admit(integer).unwrap(), families);
    let dropped = PinnedIntegerGeometry {
        pointer_chunks: None,
        ..integer
    };
    assert!(admit(dropped).is_err());
}
