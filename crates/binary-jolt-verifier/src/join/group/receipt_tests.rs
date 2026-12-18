#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "the receipt fixtures have fixed shapes"
)]

use super::{InteriorPort, IntervalReceipt, NodeKind, Port, PredecessorPort};
use crate::{
    continuation::Role,
    snapshot::{SnapshotIdentity, SnapshotRequest},
};
use jolt_field::F128;

fn port() -> InteriorPort {
    let field = F128::from_raw(u128::MAX);
    let snapshot = SnapshotIdentity::new(14, [6; 32], Some([field; 2])).unwrap();
    InteriorPort {
        pc: 4,
        registers: (0..32).collect(),
        predecessor: PredecessorPort {
            index: 0,
            role: Role::First,
            log_ram: 15,
            request: SnapshotRequest {
                chunk: 0,
                snapshot,
                row_point: vec![field; 12],
                column_point: [field; 8],
                columns: Box::new([field; 256]),
            },
            seal: [7; 32],
        },
    }
}

// keep: (e) receipt decoder rejects trailing port bytes
#[test]
fn group_receipt_preserves_full_interior_port_and_rejects_suffixes() {
    let receipt = IntervalReceipt {
        context: b"execution".to_vec(),
        start: 1,
        end: 2,
        kind: NodeKind::Group,
        left: Port::Interior(Box::new(port())),
        right: Port::Completion { final_pc: 12 },
    };
    let mut bytes = receipt.to_bytes().unwrap();
    assert_eq!(IntervalReceipt::from_bytes(&bytes).unwrap(), receipt);
    bytes.push(0);
    assert!(IntervalReceipt::from_bytes(&bytes).is_err());
    // Widen the 9-byte final port to include the suffix.
    let final_frame_length = bytes.len() - 10 - size_of::<u32>();
    bytes[final_frame_length..final_frame_length + size_of::<u32>()]
        .copy_from_slice(&10_u32.to_le_bytes());
    assert!(IntervalReceipt::from_bytes(&bytes).is_err());
}

// keep: (e) interior port decoder rejects bad snapshot sample widths
#[test]
fn group_receipt_rejects_malformed_snapshot_sample_width() {
    let original = port();
    let mut bytes = original.to_bytes(1).unwrap();
    assert_eq!(InteriorPort::from_bytes(&bytes, 1).unwrap(), original);
    // PC, 32 register words in one frame, index/role/m, request index, n and root.
    let sample_length = 8 + (4 + 32 * 8) + (4 + 1 + 1) + 4 + 1 + 32;
    bytes[sample_length..sample_length + size_of::<u32>()].copy_from_slice(&31_u32.to_le_bytes());
    assert!(InteriorPort::from_bytes(&bytes, 1).is_err());
}
