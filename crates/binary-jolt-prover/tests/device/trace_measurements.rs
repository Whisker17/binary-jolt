#![expect(
    clippy::expect_used,
    reason = "missing Python fails the measurement format tests"
)]

use std::{path::Path, process::Command};

#[test]
fn device_trace_summary_and_validator_format_contracts() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let status = Command::new("python3")
        .current_dir(root)
        .args([
            "-B",
            "-m",
            "unittest",
            "scripts.tests.test_binary_jolt_device_trace_summary",
            "scripts.tests.test_binary_jolt_cuda_inventory",
            "-q",
        ])
        .status()
        .expect("Python runs the DeviceTrace measurement format tests");
    assert!(status.success());
}
