#![expect(
    clippy::unwrap_used,
    reason = "fixed shapes and proof fixtures must be admitted"
)]

use super::*;
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_verifier::{key::FamilyEntry, stages::hosted::HostedMember};
use oracle::groups;

// keep: (d) compare every weighted coefficient, shared sender and tensor against the CPU batch
#[test]
fn binary_projections_match_hosted_members() {
    let sizes = [
        [1, 0],
        [0, 1],
        [1, 1],
        [3, 0],
        [2, 4],
        [1, 5],
        [7, 10],
        [10, 5],
        [12, 1],
    ];
    for sizes in sizes {
        let desc = oracle::descriptor(12, sizes);
        assert!(matches!(
            Plan::new(&desc, &groups(&desc), 12, 3 << 30),
            Err(HostedRecordError::Unsupported)
        ));
        let layout = Plan::layout(&desc, &groups(&desc), 12, 3 << 30)
            .unwrap()
            .unwrap();
        for i in 0..desc.binary().len() {
            let packet = &layout.packets[i];
            let receipt = F128::from_raw((1_u128 << 96) | (u128::from(packet.gf) << 64) | 7);
            layout.check_receipt(i, 7, receipt).unwrap();
            assert!(layout.check_receipt(i, 8, receipt).is_err());
            assert!(layout.check_receipt(i, 0, F128::default()).is_err());
            assert!(layout.check_receipt(i, 7, F128::from_raw(7)).is_err());
            assert!(layout.check_receipt(1 - i, 7, receipt).is_err());
            assert!(layout
                .check_receipt(i, 7, F128::from_raw((3_u128 << 96) | 1))
                .is_err());
            let (reduction, member, table) = oracle::member(&desc, i, 2, sizes.contains(&10));
            let mut bits = vec![[u64::MAX; ROW_WORDS]; 1 << desc.placement().log_rows()];
            table
                .write(&mut bits, reduction.shape(), &desc.binary()[i].rects)
                .unwrap();
            let outcome = super::super::tests::check_projection(member);
            let outputs = outcome.output_claims;
            let check = reduction.member(outputs.clone()).unwrap();
            assert_eq!(
                check.expected_final_claim(&outcome.point).unwrap(),
                outcome.final_claim
            );
            let tensors = reduction.claims(&outcome.point, &outputs).unwrap();
            assert_eq!(tensors.len(), reduction.shape().record_outputs());
            let slots = &layout.ranges()[i].claims;
            assert_eq!(slots.len(), tensors.len());
            for (tensor, slot) in tensors.into_iter().zip(slots) {
                assert_eq!(tensor.reads.len(), 1);
                assert_eq!(tensor.reads[0].rect, slot.rect);
                tensor.check(desc.placement().log_rows()).unwrap();
                let mut value = F128::default();
                for read in &tensor.reads {
                    for pos in 0..1u64 << read.variables() {
                        let (col, row) = read.rect.cell(pos);
                        if bits[row as usize][col / 64] >> (col % 64) & 1 != 0 {
                            value += read.weight_at(pos);
                        }
                    }
                }
                assert_eq!(tensor.value, value);
            }
        }
    }
}

// keep: (a) a singleton floor uses scratch, and mixed plans cannot reuse a stale schedule or lease
#[test]
fn binary_windows_and_fold_budget() {
    let config = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let layout = Layout::new_with_configuration(19, 25, 0, config).unwrap();
    let desc = |sizes: [u8; 2]| {
        FamilyDescriptor::new(&layout, 26, &FamilyEntry::of(config), &sizes).unwrap()
    };
    let empty = desc([0, 0]);
    assert!(Plan::new(&empty, &[], 26, 0).unwrap().is_none());
    let floor = desc([3, 0]);
    assert!(Plan::layout(&floor, &groups(&floor), 2, 0).is_err());
    let singleton = desc([1, 0]);
    assert!(Plan::layout(&singleton, &groups(&singleton), 0, 0).is_err());
    assert_eq!(
        Plan::layout(&singleton, &groups(&singleton), 19, 0)
            .unwrap()
            .unwrap()
            .groups[0]
            .window,
        19..19
    );
    let p = Plan::layout(&floor, &groups(&floor), 26, 0)
        .unwrap()
        .unwrap();
    assert_eq!(p.fold_bytes(), 0);
    assert_eq!(p.groups[0].window, 24..26);
    assert_eq!(p.groups[0].sender.len(), groups(&floor)[0].fields);
    let mixed = desc([26, 25]);
    let mut g = groups(&mixed);
    let budget = (3 * (1 << 18) * (2 * g[0].fields + g[1].fields) * 16) as u64;
    let p = Plan::layout(&mixed, &g, 26, budget).unwrap().unwrap();
    assert_eq!(p.depth, 5);
    assert!(Plan::layout(&mixed, &g, 26, p.fold_bytes() - 1).is_err());
    assert!(Plan::layout(&mixed, &g, 24, 3 << 30).is_err());
    g.swap(0, 1);
    assert!(Plan::layout(&mixed, &g, 26, 3 << 30).is_err());
    g.swap(0, 1);
    g[0].sender = 1;
    assert!(Plan::layout(&mixed, &g, 26, 3 << 30).is_err());
}

// keep: (c) compare the unrounded doubled forecast, independently of any measured timing
#[test]
fn authorized_floor_forecast_boundary() {
    let mib = 1_u64 << 20;
    let bytes_26 = 26 * (3 * 352 + 64 * 128 / 4 + mib) + 128 * mib * 2;
    let products_26 = 26 * (539 * 3 + 128 / 2 + 65_536) + 4 * mib * 2;
    let doubled_ns = (8 * bytes_26 / (26 * 4475)).max(32 * products_26 / (26 * 1363)) + 4000 * 55;
    assert_eq!(doubled_ns, 240_337);
    assert!(240_338 > doubled_ns);
}
