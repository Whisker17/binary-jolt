#![expect(
    clippy::unwrap_used,
    reason = "the temporary saved-tree fixture has valid inputs"
)]

use super::{
    chunk_path, fs, json, node_path, partition, sha256, tests::block_plan, BTreeMap, BundleFiles,
    Path, SavedBlock, ScopedNodeGeometry, FORMAT_EPOCH,
};

pub(super) fn saved_tree(temp: &Path, intervals: &[[u32; 2]]) -> SavedBlock {
    let mut files = BundleFiles {
        root: temp.join("bundle"),
        hashes: BTreeMap::new(),
    };
    let chunk_count = 4;
    let plan = block_plan(chunk_count, 1, 8);
    let root_pin = json!({"base_key_digest": ""});
    for prefix in ["base", "node"] {
        for name in ["image.elf", "descriptor.bin", "key.bin"] {
            files.put(&format!("{prefix}/{name}"), &[]).unwrap();
        }
    }
    for path in ["base/advice.bin", "node/traps.txt", "node/context.bin"] {
        files.put(path, &[]).unwrap();
    }
    for chunk in 0..chunk_count {
        for name in ["context.bin", "request.bin", "proof.bin"] {
            files.put(&chunk_path(chunk, name), &[]).unwrap();
        }
        if chunk > 0 {
            files
                .put(&chunk_path(chunk, "predecessor.bin"), &[])
                .unwrap();
        }
    }
    let geometry = ScopedNodeGeometry {
        executed_rows: 1,
        padded_rows: 1,
        actual_m: Default::default(),
        bigint: Default::default(),
        log_ram: 1,
        final_pc: 0,
    };
    let mut nodes = Vec::new();
    for (node, interval) in intervals.iter().enumerate() {
        for name in ["receipt.bin", "public.bin", "advice.bin"] {
            files.put(&node_path(node, name), &[]).unwrap();
        }
        let frame = serde_json::to_vec(interval).unwrap();
        files.put(&node_path(node, "frame.bin"), &frame).unwrap();
        files
            .put_json(&node_path(node, "geometry.json"), &geometry)
            .unwrap();
        nodes.push(json!({"interval": interval, "frame_sha256": sha256(&frame),
            "executed_rows": 1, "padded_rows": 1, "output_hex": "0e"}));
    }
    files.put_json("index.json", &json!({"format_epoch": FORMAT_EPOCH,
        "namespace": "Provisional", "root_pin": root_pin, "chunk_count": chunk_count, "leaf_width": 1,
        "plan": plan, "frame_jef": false, "base_chunk_prove_seconds": [0, 0, 0, 0], "base_shapes": [], "nodes": nodes})).unwrap();
    let pins = temp.join("pins.json");
    let pin_values = json!({"inventory_sha256": partition::write_inventory(&files).unwrap(),
        "root_pin": root_pin, "expected_output": plan.expected_output});
    fs::write(&pins, serde_json::to_vec(&pin_values).unwrap()).unwrap();
    SavedBlock::load(&pins, &files.root).unwrap()
}
