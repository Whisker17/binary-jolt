#![expect(clippy::unwrap_used, reason = "invalid receipt fixtures fail the test")]

#[path = "support/host_work.rs"]
mod host_work;

use host_work::Execution;
use serde_json::Value;

#[test]
fn fixed20_inventory_preserves_trace_and_residual_payload_contracts() {
    let passes: Vec<Value> = serde_json::from_str(&host_work::json(
        22,
        20,
        20,
        0,
        true,
        1 << 19,
        Execution {
            cpu_route: false,
            bytecode: false,
            image: false,
            ram_output: false,
        },
    ))
    .unwrap();
    for name in [
        "source_trace_emission",
        "witness_replay_words_and_digits",
        "witness_replay_bits",
        "source_cycle_validation_and_common_group_stores",
    ] {
        let row = passes.iter().find(|row| row["name"] == name).unwrap();
        let extent = row["extent_elements"].as_u64().unwrap();
        let payload = row["payload_extent_bytes"].as_u64().unwrap();
        assert!(extent >= 1 << 22 && extent % (1 << 22) == 0, "{name}");
        assert!(payload > 0 && payload % extent == 0, "{name}");
        assert_eq!(row["observed_elements"], extent, "{name}");
        assert_eq!(row["pass_executions"], 1, "{name}");
    }
    for name in [
        "ram_output_final_image_fold",
        "memory_bytecode_tables_and_reductions",
    ] {
        let row = passes.iter().find(|row| row["name"] == name).unwrap();
        assert_eq!(row["extent_elements"], 1_048_576);
        assert!(row["observed_elements"].is_null());
    }
    assert!(passes
        .iter()
        .any(|row| row["category"] == "witness_bulk_bridge"));
    assert!(passes
        .iter()
        .any(|row| row["category"] == "trace_emission_exemption"));
}

#[test]
fn proof_only_inventory_excludes_fixture_passes_from_measured_interval() {
    let passes: Vec<Value> = serde_json::from_str(&host_work::json(
        22,
        20,
        20,
        0,
        false,
        1 << 19,
        Execution {
            cpu_route: true,
            bytecode: false,
            image: false,
            ram_output: false,
        },
    ))
    .unwrap();
    let source = passes
        .iter()
        .find(|row| row["name"] == "source_trace_emission")
        .unwrap();
    assert_eq!(source["observed_elements"], 0);
    assert_eq!(source["pass_executions"], 0);
    let bridge = passes
        .iter()
        .find(|row| row["name"] == "original_inc_bridge")
        .unwrap();
    assert_eq!(bridge["observed_elements"], 0);
    for geometry in [(255, 0), (22, 1)] {
        let refused: Vec<Value> = serde_json::from_str(&host_work::json(
            geometry.0,
            20,
            20,
            geometry.1,
            true,
            1 << 19,
            Execution {
                cpu_route: false,
                bytecode: false,
                image: false,
                ram_output: false,
            },
        ))
        .unwrap();
        assert_eq!(refused[0]["measurement"]["status"], "unavailable");
    }
}

#[test]
fn memory_bytecode_device_inventory_reports_absent_host_passes_and_bridges() {
    let passes: Vec<Value> = serde_json::from_str(&host_work::json(
        22,
        20,
        20,
        0,
        true,
        1 << 19,
        Execution {
            cpu_route: false,
            bytecode: true,
            image: true,
            ram_output: true,
        },
    ))
    .unwrap();
    for name in [
        "router_row_weights_bridge",
        "register_read_weights_bridge",
        "memory_bytecode_scatter",
        "memory_bytecode_tables_and_reductions",
        "memory_image_static_reductions",
        "ram_output_final_image_fold",
    ] {
        let row = passes.iter().find(|row| row["name"] == name).unwrap();
        assert_eq!(row["observed_elements"], 0);
        assert_eq!(row["pass_executions"], 0);
        assert_eq!(row["measurement"]["status"], "known_successful_path");
    }
    let row = passes
        .iter()
        .find(|row| row["name"] == "tail_chunk_gathers_and_three_g_tables")
        .unwrap();
    assert!(row["observed_elements"].is_null());
}
