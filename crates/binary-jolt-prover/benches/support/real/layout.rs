use binary_jolt_arith::family::segments::{Placement, Rect};
use binary_jolt_verifier::{commitment::BitsCommitmentScheme, statement::CheckedInputs};
use serde_json::{json, Value};

pub fn summary<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> Value {
    let families = checked.families();
    let layout = checked.layout();
    let spare_columns: usize = Placement::spare(layout, checked.log_T())
        .iter()
        .map(|rect| 1usize << rect.log_columns)
        .sum();
    json!({
        "committed_sheets": families.placement().committed_sheets(),
        "trace_sheets": 1usize << layout.log_sheets(),
        "native_end_column": layout.used_columns(),
        "used_columns": layout.columns() - spare_columns,
        "spare_columns": spare_columns,
        "chunks": layout.chunks().count(),
        "keccak_capacities": families.keccak_ports().iter().map(|port| json!({
            "partition": port.shape.partition().index(), "capacity": port.shape.capacity(),
        })).collect::<Vec<_>>(),
        "straddle_capacities": families.straddle_records().map(|log| log.map(|n| 1u64 << n)),
        "bigint": families.bigint_placement().map(|placement| placement.classes().iter().map(|class| json!({
            "class": class.ordinal(), "capacity": class.capacity(), "count": class.live(),
        })).collect::<Vec<_>>()),
        "bytecode_widths": layout.bytecode_ra().iter().map(|chunk| chunk.bits()).collect::<Vec<_>>(),
        "ram_widths": layout.ram_ra().iter().map(|chunk| chunk.bits()).collect::<Vec<_>>(),
        "binary_families": families.binary().iter().map(|family| json!({
            "kind": family.kind,
            "capacity": 1u64 << family.n,
            "rectangles": family.rects.iter().map(rectangle).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "rectangles": families.placement().rects().iter().map(rectangle).collect::<Vec<_>>(),
        "integer": families.integer_placement().map(|integer| json!({
            "counts": integer.counts(),
            "capacities": integer.capacities(),
            "pointer_widths": integer.pointer().map(|pointer| pointer.widths()),
            "allocated_bits": integer.allocated_bits().to_string(),
        })),
    })
}

fn rectangle(rect: &Rect) -> Value {
    json!({
        "column": rect.column,
        "row": rect.row,
        "log_columns": rect.log_columns,
        "log_rows": rect.log_rows,
    })
}
