#![expect(
    clippy::unwrap_used,
    reason = "the CPU fixture uses checked record geometry"
)]

use super::{Family, Group};
use binary_jolt_arith::family::binary::{CarrylessRecord, GfRecord};
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::link::binary::{gf, BinaryRecordTable};
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::stages::link::binary::{gf::RecordReduction, shapes, BinaryRecordShape};
use binary_jolt_verifier::stages::link::pointer::MirrorCoefficients;
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_field::F128;

pub fn descriptor(log_t: usize, sizes: [u8; 2]) -> FamilyDescriptor {
    let config = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let layout = Layout::new_with_configuration(8, 8, 0, config).unwrap();
    FamilyDescriptor::new(&layout, log_t, &FamilyEntry::of(config), &sizes).unwrap()
}

fn table(shape: &BinaryRecordShape, class: u8, corrupt: bool) -> (BinaryRecordTable, usize) {
    let capacity = 1_usize << shape.records();
    let live = match capacity {
        1 | 2 => capacity,
        4 => 3,
        _ => capacity - 1,
    };
    let mut table = if shape.is_gf() {
        let records = (0..live as u64)
            .map(|i| {
                let a = (1_u128 << 127) ^ u128::from(i);
                let b = 2_u128 ^ (u128::from(i) << 64);
                GfRecord::new(2 * i, (i % 3) as u8, [a, b], !i).unwrap()
            })
            .collect::<Vec<_>>();
        BinaryRecordTable::gf(&records, shape).unwrap()
    } else {
        let records = (0..live as u64)
            .map(|i| CarrylessRecord::new(2 * i + 1, class, !i, i ^ (1_u64 << 63)).unwrap())
            .collect::<Vec<_>>();
        BinaryRecordTable::carryless(&records, shape).unwrap()
    };
    if corrupt {
        // The projections must consume even malformed committed products and dead digits.
        let product = shape.word_layouts().remove(0);
        let group = &mut table.groups[product.group];
        let bit = product.columns.end - 1;
        group.set(0, bit, !group.bit(0, bit).unwrap()).unwrap();
        let aux = table.groups.last_mut().unwrap();
        aux.set(0, 2, true).unwrap();
        for chunk in shape.pointer().chunks() {
            for column in chunk.columns.clone() {
                aux.set(capacity - 1, column, true).unwrap();
            }
        }
    }
    (table, live)
}

pub fn member(
    desc: &FamilyDescriptor,
    index: usize,
    class: u8,
    corrupt: bool,
) -> (RecordReduction, Box<dyn HostedProver>, BinaryRecordTable) {
    let shape = shapes(desc).unwrap().remove(index);
    let (table, live) = table(&shape, class, corrupt);
    let fields = |seed: u128, n| {
        (0..n)
            .map(|i| F128::from_raw((seed << 64) + i as u128))
            .collect::<Vec<_>>()
    };
    let reduction = RecordReduction::new(
        shape.clone(),
        desc.binary()[index].rects.clone(),
        live,
        (
            &fields(1, 6),
            &fields(2, desc.log_T()),
            &fields(3, desc.log_T()),
        ),
        (Omega::default(), F128::from_raw(47), F128::from_raw(31)),
        F128::default(),
        fields(5, shape.records()),
        &fields(6, MirrorCoefficients::draws(shape.pointer())),
    )
    .unwrap();
    let member = gf::member(&reduction, &table).unwrap();
    (reduction, member, table)
}

pub fn groups(desc: &FamilyDescriptor) -> Vec<Group> {
    shapes(desc)
        .unwrap()
        .into_iter()
        .map(|s| Group {
            family: Family::Binary { kind: s.kind() },
            sender: 0,
            fields: s.record_outputs(),
            degrees: s.degrees().unwrap(),
        })
        .collect()
}
