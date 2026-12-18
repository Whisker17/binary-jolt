use super::{
    census, eth_block, execution_plan, output_hex, prove, saved_tree_tests::saved_tree, sha256,
    BlockBase, CheckedBase, Partition, PinError, RunPlan,
};
use crate::block_stream::CHUNK_CAP;
use crate::continuation::request::encode_scoped_with_limit;
use crate::scoped_eth::block::{prove_base_with_policy, verify_flat_with_policy};
use crate::scoped_eth::Role;
use binary_jolt_verifier::{hash_suite::HashSuite, join::union::NODE_OUTPUT_BYTES};
use common::constants::RAM_START_ADDRESS;
use serde_json::json;
use std::fs;
use tempfile::TempDir;

pub(super) fn block_plan(
    chunk_count: u32,
    leaf_width: u32,
    output_size: u64,
) -> RunPlan<Partition> {
    serde_json::from_value(json!({
        "parent": "", "candidate": "", "commit": "", "tree": "", "rustc": "",
        "features": ["scoped-eth"], "memory": [0, output_size, 0, 8, 256, 4096],
        "trace_exponent": 6, "trace_limit": 256, "ram_exponent": null,
        "chunk_count": chunk_count, "leaf_width": leaf_width,
        "expected_output": [14], "halt_pc": 0x8000_0000_u64
    }))
    .unwrap()
}

// keep: (b) the guest request limit applies after successful production proving and verification.
#[test]
fn flat_block_output_exceeds_guest_frame_limit() {
    let directory = TempDir::new().unwrap();
    let root = directory.path();
    let write = |name, bytes: &[u8]| {
        fs::write(root.join(name), bytes).unwrap();
        sha256(bytes)
    };
    let mut plan = block_plan(3, 1, 128);
    plan.expected_output = vec![0; 128];
    plan.expected_output[0] = 14;
    plan.expected_output[127] = 14;
    plan.halt_pc = RAM_START_ADDRESS + 0x214;
    let inputs = json!({
        "plan": plan,
        "elf": "fixture.elf",
        "elf_sha256": write("fixture.elf", &eth_block::partition_elf(true)),
        "advice": "advice.bin",
        "advice_sha256": write("advice.bin", &1_u64.to_le_bytes()),
    });
    let _ = write("inputs.json", &serde_json::to_vec(&inputs).unwrap());
    let output = root.join("output");
    let proved = prove_base_with_policy(
        HashSuite::Sha3_256,
        &root.join("inputs.json"),
        &output,
        Role::Base.experimental_policy(),
    )
    .unwrap();
    let verified = verify_flat_with_policy(
        HashSuite::Sha3_256,
        &output.join("pins.json"),
        &output.join("bundle"),
        Role::Base.experimental_policy(),
        |_| {},
    )
    .unwrap();
    assert_eq!(verified["output_hex"], hex::encode(&plan.expected_output));

    let mut base = BlockBase::from_flat(proved).unwrap();
    let checked = CheckedBase::read(
        &base.files,
        &plan,
        &base.rows.base,
        &base.base_pin,
        Role::Base.experimental_policy(),
    )
    .unwrap();
    let limit = 100;
    assert!(plan.expected_output.len() > limit);
    let error = checked
        .write_node_requests(&mut base.files, &plan, &base.rows.base, |source, row| {
            encode_scoped_with_limit(source, row, limit)
        })
        .unwrap_err();
    assert_eq!(error.to_string(), "fixture frame refused (70)");
    assert!(!base.files.root.join("chunks/0/request.bin").exists());

    base.frame().unwrap();
    let frames = base.files.requests(plan.partition.chunk_count).unwrap();
    let requests = frames.parse().unwrap();
    assert_eq!(requests.len(), 3);
    assert_eq!(
        requests.first().unwrap().statement.device.outputs,
        plan.expected_output
    );
}

// keep: (b) root selection uses the pinned tree and requires the full block interval.
#[test]
fn saved_root_accepts_binary_and_quaternary_trees() {
    let leaves = [[0, 1], [1, 2], [2, 3], [3, 4]];
    let binary = [leaves.as_slice(), &[[0, 2], [2, 4], [0, 4]]].concat();
    let quaternary = [leaves.as_slice(), &[[0, 4]]].concat();
    let check = |intervals: &[[u32; 2]]| {
        let temp = TempDir::new().unwrap();
        saved_tree(temp.path(), intervals).checked_root("0e")
    };
    for (intervals, root_index) in [(binary, 6), (quaternary, 4)] {
        let (root, frame, _) = check(&intervals).unwrap();
        assert_eq!(root, root_index);
        assert_eq!(frame, b"[0,4]");

        let mut reordered = intervals.clone();
        reordered.swap(root_index - 1, root_index);
        for malformed in [&intervals[..root_index], &reordered] {
            assert!(matches!(check(malformed), Err(error)
                if error.downcast_ref() == Some(&PinError::Results)));
        }
    }
}

// keep: (a) the block entry rejects invalid geometry and covers every valid chunk exactly once.
#[test]
fn block_geometry_bounds_caller_inputs() {
    for chunk_count in (0..=CHUNK_CAP + 1).chain([u32::MAX]) {
        for width in [0, 1, 2, 3, chunk_count, u32::MAX] {
            let plan = block_plan(chunk_count, width, 8);
            match plan.partition.tree(&plan) {
                Ok(tree) => {
                    assert_eq!(tree.last().unwrap().interval, [0, chunk_count]);
                    let mut next = 0;
                    for step in tree.iter().take_while(|step| step.level == 0) {
                        let [start, end] = step.interval;
                        assert_eq!(start, next);
                        assert!((1..=width).contains(&(end - start)));
                        next = end;
                    }
                    assert_eq!(next, chunk_count);
                }
                Err(error) => assert_eq!(error.downcast_ref(), Some(&PinError::Partition)),
            }
        }
    }
    for output_size in (0_u64..=96).chain([1 << 32, u64::MAX]) {
        let plan = block_plan(2, 1, output_size);
        match execution_plan(&plan, true) {
            Ok(plan) => {
                assert_eq!(
                    plan.expected_output.len() as u64,
                    output_size.div_ceil(8) * 8
                );
                assert_eq!(plan.expected_output.first(), Some(&14));
                assert!(plan.expected_output.iter().skip(1).all(|&byte| byte == 0));
            }
            Err(error) => assert_eq!(error, PinError::Results),
        }
    }
    assert_eq!(output_hex(&[14, 0], &[14, 0], 1), Ok("0e".into()));
    assert_eq!(output_hex(&[14, 0], &[14, 1], 1), Err(PinError::Results));
    assert_eq!(output_hex(&[14, 0], &[14, 0], 3), Err(PinError::Results));
}

// keep: (b) a real block's 79-byte request and 80-byte equivalent accept the same output.
#[test]
fn block_prepares_the_rounded_output_capacity() {
    let mut plan = block_plan(8, 1, 79);
    plan.expected_output = vec![14; 80];
    assert_eq!(execution_plan(&plan, false), Ok(plan.clone()));
    plan.expected_output.truncate(72);
    let mut padded = vec![14; 72];
    padded.extend([0; 8]);
    assert_eq!(execution_plan(&plan, true).unwrap().expected_output, padded);
}

// keep: (a) both VM capacity and the encoded Node output must fit their respective bounds.
#[test]
fn block_refuses_an_output_exceeding_the_rounded_capacity() {
    let mut plan = block_plan(8, 1, 72);
    plan.expected_output = vec![14; 80];
    assert_eq!(execution_plan(&plan, false), Err(PinError::Results));
    assert_eq!(execution_plan(&plan, true), Err(PinError::Results));
    let mut large = block_plan(8, 1, NODE_OUTPUT_BYTES as u64 + 1);
    assert_eq!(execution_plan(&large, false), Ok(large.clone()));
    assert_eq!(execution_plan(&large, true), Err(PinError::Results));
    large.expected_output = vec![14; NODE_OUTPUT_BYTES + 1];
    assert_eq!(execution_plan(&large, false), Err(PinError::Results));
}

// keep: (b) an oversized Node output is rejected before fresh tree proving opens its inputs.
#[test]
fn fresh_tree_rejects_oversized_node_output_before_proving() {
    let directory = TempDir::new().unwrap();
    let inputs = directory.path().join("inputs.json");
    let output = directory.path().join("out");
    let spec = json!({
        "plan": block_plan(2, 1, NODE_OUTPUT_BYTES as u64 + 1),
        "elf": "absent", "elf_sha256": "", "advice": "absent", "advice_sha256": "",
        "frame_jef": true,
        "node_target": "", "node_build_runner": "", "llvm_objdump": ""
    });
    fs::write(&inputs, serde_json::to_vec(&spec).unwrap()).unwrap();

    let error = prove(HashSuite::Sha3_256, &inputs, &output).unwrap_err();
    assert_eq!(error.downcast_ref(), Some(&PinError::Results));
    assert!(!output.exists());
}

// keep: (a) the census requires a merge reference before it starts proving.
#[test]
fn census_refuses_a_missing_merge_reference() {
    let directory = TempDir::new().unwrap();
    let inputs = directory.path().join("inputs.json");
    let output = directory.path().join("out");
    let spec = json!({
        "plan": block_plan(8, 1, 80),
        "elf": "absent", "elf_sha256": "", "advice": "absent", "advice_sha256": "",
        "node_target": "", "node_build_runner": "", "llvm_objdump": ""
    });
    fs::write(&inputs, serde_json::to_vec(&spec).unwrap()).unwrap();
    let error = census(HashSuite::Sha3_256, &inputs, &output).unwrap_err();
    assert_eq!(error.downcast_ref(), Some(&PinError::MissingReferenceMerge));
    assert!(!output.exists());
}
