#![cfg(feature = "trace-timing")]
#![expect(
    clippy::unwrap_used,
    reason = "tiny guest smoke failures fail the test"
)]
#[expect(dead_code, reason = "shared RV64I assembler covers other guests")]
#[path = "../../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[expect(
    dead_code,
    reason = "shared production fixture exposes other bench routes"
)]
#[path = "../../benches/support/production.rs"]
mod production;
#[expect(dead_code, reason = "smoke tests select individual source arms")]
#[expect(
    clippy::module_inception,
    reason = "the suite was a crate of its own, and its shared support module has the suite's name"
)]
#[path = "../support/source_profile.rs"]
mod source_profile;

use source_profile::{Arm, Runner};

fn smoke(arm: Arm) {
    const EXECUTED_ROWS: u64 = 127;
    let record = Runner::new(7, "terminating", 16, 7)
        .unwrap()
        .sample(arm, arm.workers(2), 0)
        .unwrap();
    assert_eq!(record["n"], EXECUTED_ROWS);
    assert_eq!(record["T"], 128);
    assert_eq!(record["host_to_device_bytes"], 0);
    assert!(record["wall_s"].as_f64().unwrap() > 0.0);
    assert_eq!(record["instruction_visits"], EXECUTED_ROWS);
    if matches!(arm, Arm::ExecuteObserved | Arm::TraceLog) {
        assert_eq!(record["emitted_source_rows"], 0);
        assert_eq!(record["source_row_bytes_produced"], 0);
    } else {
        assert_eq!(record["emitted_source_rows"], EXECUTED_ROWS);
    }
    if arm == Arm::TraceLog {
        assert!(
            record["memory_accesses"].as_u64().unwrap()
                > record["first_touch_records"].as_u64().unwrap()
        );
        assert!(record["first_touch_records"].as_u64().unwrap() > 1);
        // The guest first reads input 7 and then overwrites initially zero high RAM.
        assert_eq!(
            record["first_touch_head"][0],
            serde_json::json!([0, 0x8000_0000_u64 - 32, 7])
        );
        assert_eq!(
            record["first_touch_head"][1],
            serde_json::json!([0, 0x8000_0000_u64 - 32 + 8 * 63, 0])
        );
    }
    if arm == Arm::AdaptReplay {
        assert_eq!(record["canonical_rows"], 128);
    }
}

#[test]
fn source_profile_observed_execution_smoke() {
    smoke(Arm::ExecuteObserved);
}
#[test]
fn source_profile_trace_log_smoke() {
    smoke(Arm::TraceLog);
}
#[test]
fn source_profile_serial_smoke() {
    smoke(Arm::Serial);
}
#[test]
fn source_profile_parallel_x1_smoke() {
    smoke(Arm::Parallel1);
}
#[test]
fn source_profile_parallel_x4_smoke() {
    smoke(Arm::Parallel4);
}
#[test]
fn source_profile_parallel_x11_smoke() {
    smoke(Arm::Parallel11);
}
#[test]
fn source_profile_adapt_replay_smoke() {
    smoke(Arm::AdaptReplay);
}

#[test]
fn source_profile_parallel_scheduler_replays_beyond_first_chunk() {
    const EXECUTED_ROWS: u64 = 524_287;
    let runner = Runner::new(19, "terminating", 1024, 7).unwrap();
    for arm in [Arm::Parallel1, Arm::Parallel4, Arm::Parallel11] {
        let record = runner.sample(arm, arm.workers(1), 0).unwrap();
        assert_eq!(record["n"], EXECUTED_ROWS);
        assert_eq!(record["T"], 524_288);
        assert_eq!(record["emitted_source_rows"], EXECUTED_ROWS);
        assert!(record["instruction_visits"].as_u64().unwrap() > EXECUTED_ROWS);
    }
}
