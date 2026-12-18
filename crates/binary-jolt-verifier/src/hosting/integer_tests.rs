//! Native hosting vectors generated independently of the Rust scheduler.
#![expect(
    clippy::unwrap_used,
    reason = "frozen descriptors have admitted geometry"
)]

use super::FamilyDescriptor;
use crate::bitz::prepared::PreparedInteger;
use crate::continuation::Role;
use crate::grinding::RoundBatch;
use crate::key::FamilyEntry;
use crate::proof::geometry_for_role;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Addon, Configuration, FamilyKind, Layout};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Debug, Deserialize)]
struct Retained {
    gf: u8,
    cl: u8,
    keccak: u8,
}

#[derive(Debug, Deserialize)]
struct HostingRow {
    log_t: usize,
    b: usize,
    a: usize,
    counts: BTreeMap<String, u64>,
    retained: Retained,
    pointer_chunks: Option<usize>,
    read_degrees: Vec<usize>,
    value_degrees: Vec<usize>,
    bytecode_degrees: Vec<usize>,
    outer_degrees: Vec<usize>,
    auxiliary_rounds: Option<usize>,
    link_degree: usize,
    reduction_member_count: usize,
}

#[derive(Deserialize)]
struct Fixture {
    hosting_rows: Vec<HostingRow>,
}

fn vectors() -> Vec<HostingRow> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../tests/fixtures/bitz_budget.json")).unwrap();
    assert_eq!(fixture.hosting_rows.len(), 13);
    fixture.hosting_rows
}

// keep: (b) singleton and multi-round GF tables both have a product and a high-write check
#[test]
fn gf_vectors_cover_both_hosts() {
    let rows = vectors();
    let gf_only = rows
        .iter()
        .filter(|row| row.retained.gf != 0 && row.retained.cl == 0);
    assert!(gf_only
        .map(|row| (row.log_t, row.b, row.a, row.retained.gf))
        .eq([(8, 5, 10, 1), (8, 17, 14, 6)]));
}

// keep: (d) statement record hosting before ports, including scalar binary identities
#[test]
fn native_hosting_matches_independent_vectors() {
    let rows = vectors();

    for row in rows {
        let mut configuration = Configuration::RV64I.with(Addon::M);
        for (present, addon) in [
            (row.retained.gf != 0, Addon::Xgf128),
            (row.retained.cl != 0, Addon::Zbc),
            (row.retained.keccak != 0, Addon::Xkeccak),
        ] {
            if present {
                configuration = configuration.with(addon);
            }
        }
        let layout = Layout::new_with_configuration(row.b, row.a, 0, configuration).unwrap();
        let entries = FamilyEntry::of(configuration);
        let exponents = FamilyEntry::exponent_slots(&entries)
            .map(|(entry, slot)| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::GfMultiply) => row.retained.gf,
                Some(FamilyKind::CarrylessMultiply) => row.retained.cl,
                Some(FamilyKind::Keccak) if slot == KeccakPartition::Sponge.index() => {
                    row.retained.keccak
                }
                _ => 0,
            })
            .collect::<Vec<_>>();
        let counts =
            MOpcode::ALL.map(|opcode| row.counts.get(&format!("{opcode:?}")).copied().unwrap_or(0));
        let descriptor = FamilyDescriptor::new(&layout, row.log_t, &entries, &exponents)
            .unwrap()
            .with_integer_counts(&counts)
            .unwrap();
        let placement = descriptor.integer_placement().unwrap();
        let pointer_chunks = placement.pointer().map(|pointer| pointer.widths().len());
        assert_eq!(pointer_chunks, row.pointer_chunks, "{row:?}");
        let prepared = PreparedInteger::new(&descriptor).unwrap();
        let hosting = prepared.hosting();
        if let Some(rounds) = row.auxiliary_rounds {
            assert!(
                hosting
                    .members(RoundBatch::Outer)
                    .last()
                    .is_some_and(|degrees| degrees == vec![2; rounds]),
                "{row:?}"
            );
        }
        // The frozen integer vectors include the former flag factor on GF-only
        // tails. The two-digit high write now has one factor per digit and IncHi.
        let mut bytecode = row.bytecode_degrees.clone();
        let products = [row.retained.gf, row.retained.cl]
            .into_iter()
            .filter_map(|height| height.checked_sub(1).map(usize::from));
        assert!(hosting.product_rounds().eq(products.clone()), "{row:?}");
        let mut outer = hosting.members(RoundBatch::Outer).collect::<Vec<_>>();
        for rounds in products.rev() {
            assert_eq!(outer.pop().unwrap(), vec![3; rounds], "{row:?}");
            if row.retained.cl == 0 && rounds != 0 {
                let start = bytecode.len().checked_sub(rounds).unwrap();
                let (_, tail) = bytecode.split_at_mut_checked(start).unwrap();
                assert_eq!(tail, &[4; 5]);
                tail.fill(3);
            }
        }
        let geometry = geometry_for_role(
            row.log_t,
            descriptor.layout(),
            None,
            Role::Single,
            hosting.has_pair_reads(),
        )
        .unwrap();
        for (batch, native, expected) in [
            (RoundBatch::Read, &geometry.memory_read, &row.read_degrees),
            (
                RoundBatch::Value,
                &geometry.memory_value,
                &row.value_degrees,
            ),
            (RoundBatch::Bytecode, &geometry.memory_bytecode, &bytecode),
        ] {
            assert_eq!(&hosting.widths(batch, native).unwrap(), expected, "{row:?}");
        }
        assert_eq!(
            hosting
                .widths(RoundBatch::Outer, &geometry.spartan_outer)
                .unwrap(),
            row.outer_degrees,
            "{row:?}"
        );
        assert!(hosting.members(RoundBatch::Read).next().is_none());
        assert!(hosting.members(RoundBatch::Value).next().is_none());
        if let Some(rounds) = placement.log_records() {
            let keccak_members = descriptor
                .keccak_ports()
                .iter()
                .map(|family| family.shape.link_degrees().unwrap().len())
                .sum();
            let integer = hosting
                .members(RoundBatch::Bytecode)
                .nth(keccak_members)
                .unwrap();
            assert_eq!(integer.len(), rounds as usize, "{row:?}");
        }
        let links = hosting.link_groups();
        assert_eq!(
            row.link_degree,
            usize::from(row.retained.cl.max(row.retained.gf))
        );
        assert!(links.is_empty(), "{row:?}");
        let reductions = hosting.members(RoundBatch::Reduction).collect::<Vec<_>>();
        assert_eq!(reductions.len(), row.reduction_member_count, "{row:?}");
        for degrees in reductions {
            assert_eq!(degrees, vec![2; row.log_t], "{row:?}");
        }
    }
}
