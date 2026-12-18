//! Checks the input and layout pins and reports differences from the historical census.
use super::BenchError;
use common::jolt_device::MemoryLayout;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use std::fmt::Write as FmtWrite;
use std::io::Write as IoWrite;

fn sha256(bytes: &[u8]) -> String {
    let mut digest = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(digest, "{byte:02x}");
    }
    digest
}

const MANIFEST: &str =
    include_str!("../../../tests/fixtures/real/rv64im-zicclsm-xkeccak-trusted.json");

fn check_fields(expected: &Value, actual: &Value) -> Result<(), BenchError> {
    for (key, value) in expected.as_object().ok_or("invalid census fixture")? {
        if actual.get(key) != Some(value) {
            return Err(format!(
                "pinned fixture mismatch in {key}: expected {value}, observed {}",
                actual[key]
            )
            .into());
        }
    }
    Ok(())
}

fn report_differences(section: &str, baseline: &Value, actual: &Value) -> Result<(), BenchError> {
    for (key, value) in baseline.as_object().ok_or("invalid census fixture")? {
        if actual.get(key) != Some(value) {
            writeln!(
                std::io::stderr(),
                "historical {section} difference in {key}: baseline {value}, observed {}",
                actual[key]
            )?;
        }
    }
    Ok(())
}

pub(super) fn check_setup(
    elf: &[u8],
    framed: &[u8],
    expected_output: &[u8],
    entry_pc: u64,
    layout: &MemoryLayout,
) -> Result<(), BenchError> {
    let manifest: Value = serde_json::from_str(MANIFEST)?;
    let observed = json!({
        "elf_sha256":sha256(elf),
        "framed_sha256":sha256(framed),
        "output_sha256":sha256(expected_output),
        "entry_pc":entry_pc, "layout":layout,
    });
    let setup = &manifest["setup"];
    check_fields(
        &json!({
            "framed_sha256": setup["framed_sha256"],
            "output_sha256": setup["output_sha256"],
            "entry_pc": setup["entry_pc"],
            "layout": setup["layout"],
        }),
        &observed,
    )?;
    writeln!(
        std::io::stderr(),
        "census baseline: {}",
        manifest["census_provenance"]
    )?;
    report_differences(
        "setup",
        &json!({"elf_sha256": setup["elf_sha256"]}),
        &observed,
    )
}

pub(super) fn check_trace(result: &Value) -> Result<(), BenchError> {
    let manifest: Value = serde_json::from_str(MANIFEST)?;
    report_differences("census", &manifest["census"], result)?;
    let diagnostics = &result["fixture_diagnostics"];
    report_differences("inventory", &manifest["inventory"], diagnostics)?;
    let plan = &diagnostics["cut_plan"];
    report_differences("cut plan", &manifest["cut_plan"], plan)?;
    let chunks = plan["chunks"].as_array().ok_or("missing census cuts")?;
    let populations: Vec<_> = chunks
        .iter()
        .map(|cut| [&cut["real_rows"], &cut["live_m"], &cut["keccak"]])
        .collect();
    let digest = sha256(&serde_json::to_vec(&populations)?);
    report_differences(
        "cut populations",
        &json!({"sha256": manifest["cut_populations_sha256"]}),
        &json!({"sha256": digest}),
    )
}
