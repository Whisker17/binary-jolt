#![expect(clippy::unwrap_used, reason = "known memory and census controls")]

use binary_jolt_arith::{keccak::KeccakPartition, Layout};
use binary_jolt_keccak::Shape as NativeShape;
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortShape;

use super::{Events, PlacementError, RecordOffsets, ResidentPlan, Shape, RESERVE};
use crate::device::fits;
use crate::keccak_gkr::{resident::AllocationSet, KeccakGkrBackend, MAX_ARENA_BYTES};

pub(in crate::keccak_gkr::records) const EVENTS: Events = Events {
    checkpoint: 100,
    seed: 101,
    first_bind: 102,
    last_bind: 103,
    opening: 104,
    split: 105,
    bytecode: 107,
    terminals: 108,
    last_placed_read: 109,
    drain: 110,
};

fn plan(n: usize, live: [Option<usize>; 2]) -> ResidentPlan {
    KeccakGkrBackend::resident_plan(NativeShape::new(n, 12).unwrap(), live[0], live[1], 0)
        .unwrap()
        .unwrap()
}

fn t26_outputs(plan: &ResidentPlan) -> [usize; 2] {
    let layout = Layout::new(8, 25, 0).unwrap();
    let n = plan.geometry.shape.n_log();
    let shape = KeccakPortShape::with_records(KeccakPartition::Short, n, 26, &layout).unwrap();
    [shape.link_outputs().len(); 2]
}

// keep: (c) Validate live peer separation, arena identity and the three snapshot slots.
#[test]
fn snapshots_and_reuse() {
    let e = EVENTS;
    let native = plan(18, [Some(513), Some(1)]);
    let outputs = t26_outputs(&native);
    let place = |last| {
        let mut arena = Shape::new(26, 1, vec![]);
        let peer = arena.table::<u8>(16 << 20, 0..=last).unwrap();
        let t = native.declare_records(&mut arena, e, outputs).unwrap();
        let packed = fits(&arena).unwrap();
        let off = t.placement(&packed).unwrap();
        assert_eq!(off.packed_end(), packed.bytes());
        let concurrent = &packed.tables[peer.index];
        if last >= e.bytecode {
            let early = &packed.tables[t.early.index];
            assert!(
                early.offset + early.len as u64 <= concurrent.offset
                    || concurrent.offset + concurrent.len as u64 <= early.offset
            );
        }
        off
    };
    let off = place(e.split);
    let reserved = place(e.terminals);
    // SAFETY: one synthetic arena with no dispatch or dereference.
    let lease = unsafe { AllocationSet::claim_records(2, 19, 4096, &reserved, [0; 3]) }.unwrap();
    lease.check_records(2, 19, &reserved).unwrap();
    assert!(lease.check_records(2, 19, &off).is_err());
    assert!(lease.check_records(3, 19, &reserved).is_err());
    assert!(lease.check_records(2, 20, &reserved).is_err());
    let foreign = RecordOffsets {
        early: off.early,
        ..reserved
    };
    assert!(lease.check_records(2, 19, &foreign).is_err());
    let mut changed = reserved;
    changed.banks[0][0] += 256;
    assert!(lease.check_records(2, 19, &changed).is_err());
    for log_words in [20, 25, 26] {
        let mut arena = Shape::new(26, 1, vec![]);
        assert!(arena.continuation_snapshots(log_words, 2).is_err());
        arena.continuation_snapshots(log_words, 3).unwrap();
        let tables = native.declare_records(&mut arena, e, outputs).unwrap();
        let layout = fits(&arena).unwrap();
        let offsets = tables.placement(&layout).unwrap();
        let regions = offsets.native.map(|o| 4096 + o);
        let header = Some(4096 + offsets.headers);
        assert_eq!(offsets.base(regions, header), Some(4096));
        let mut shifted = offsets;
        shifted.native[0] += 256;
        assert_eq!(shifted.base(regions, header), None);
        assert_eq!(
            tables.placement(&fits(&Shape::new(26, 1, vec![])).unwrap()),
            Err(PlacementError::Foreign)
        );
    }
}

impl ResidentPlan {
    pub(in crate::keccak_gkr) fn check_early_reuse(&self) {
        let mut arena = Shape::new(26, 1, vec![]);
        let outputs = t26_outputs(self);
        let overlap = Events {
            bytecode: EVENTS.split,
            ..EVENTS
        };
        assert!(self.declare_records(&mut arena, overlap, outputs).is_err());
        let tables = self.declare_records(&mut arena, EVENTS, outputs).unwrap();
        let _offsets = tables.placement(&fits(&arena).unwrap()).unwrap();
    }
}

// keep: (a) The mixed cut screen must not cap fixed cuts or standalone n=24.
#[test]
fn prospective_boundaries() {
    let limit = MAX_ARENA_BYTES as u64 - RESERVE;
    for n in [17, 19, 20, 23, 24] {
        let native = plan(n, [Some(1), Some(1)]);
        let b = native.record_budget_for(t26_outputs(&native)).unwrap();
        let end = b.peak() + b.history.iter().sum::<usize>() as u64;
        let external = limit - end;
        assert_eq!(b.prospective(&[end], external, end), n <= 23);
        assert!(!b.prospective(&[end], external, end - 1));
        assert!(!b.prospective(&[end - 1], external, end));
        assert!(!b.prospective(&[end, end + 1], external, u64::MAX));
        assert!(!b.prospective(&[end], u64::MAX, u64::MAX));
    }
    assert!(plan(24, [None, Some(1 << 24)])
        .record_budget_for([0, usize::MAX])
        .is_err());
}
