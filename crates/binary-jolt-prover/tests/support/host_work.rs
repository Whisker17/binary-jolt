//! Conservative pass inventory for successful materialized interpreter cells.
//! Payload extents describe data, not allocator reservations or peak live memory.

use binary_jolt_arith::{BitsRow, CycleFacts, Layout};
use binary_jolt_isa::SourceTraceRow;
use binary_jolt_kernels::source::layout::TraceLayout;
use serde_json::Value;
use std::mem::size_of;

struct Pass {
    name: &'static str,
    category: &'static str,
    domain: &'static str,
    extent_elements: u128,
    payload_extent_bytes: Option<u128>,
    observed: Observation,
}

enum Observation {
    Known { elements: u128, executions: u64 },
    Unavailable(&'static str),
}

impl Pass {
    fn json(&self) -> String {
        let payload = self
            .payload_extent_bytes
            .map_or_else(|| "null".to_owned(), |bytes| bytes.to_string());
        let observed = match self.observed {
            Observation::Known { elements, executions } => format!(
                "\"observed_elements\":{elements},\"pass_executions\":{executions},\"measurement\":{{\"status\":\"known_successful_path\"}}"
            ),
            Observation::Unavailable(reason) => format!(
                "\"observed_elements\":null,\"pass_executions\":null,\"measurement\":{{\"status\":\"unavailable\",\"reason\":\"{reason}\"}}"
            ),
        };
        format!(
            "{{\"name\":\"{}\",\"category\":\"{}\",\"domain\":\"{}\",\"extent_elements\":{},\"payload_extent_bytes\":{},{} }}",
            self.name, self.category, self.domain, self.extent_elements, payload, observed,
        )
    }
}

pub struct Execution {
    pub cpu_route: bool,
    pub bytecode: bool,
    pub image: bool,
    pub ram_output: bool,
}

/// Counts are for a completed proof and the benchmark's fixed interpreter.
/// `pipeline` includes fresh tracing, adaptation and replay; proof-only cells
/// perform those passes outside this interval. Conditional consumer loops remain
/// unavailable until their sealed selections and execution counts are observed.
pub fn json(
    log_t: u8,
    log_k_bytecode: u8,
    log_k_ram: u8,
    log_sheets: u8,
    pipeline: bool,
    image_words: usize,
    execution: Execution,
) -> String {
    let cpu_route = execution.cpu_route;
    let Some(cycles) = 1_u64.checked_shl(u32::from(log_t)).map(u128::from) else {
        return "[{\"measurement\":{\"status\":\"unavailable\",\"reason\":\"trace geometry overflow\"}}]".to_owned();
    };
    let Ok(layout) = Layout::new(usize::from(log_k_bytecode), usize::from(log_k_ram), 0) else {
        return "[{\"measurement\":{\"status\":\"unavailable\",\"reason\":\"invalid address geometry\"}}]".to_owned();
    };
    if layout.log_sheets() != usize::from(log_sheets) {
        return "[{\"measurement\":{\"status\":\"unavailable\",\"reason\":\"sheet geometry disagrees with canonical layout\"}}]".to_owned();
    }
    let bytecode = 1_u128 << log_k_bytecode;
    let ram = 1_u128 << log_k_ram;
    let sheets = 1_u128 << log_sheets;
    let digit_bytes = if TraceLayout::new(&layout).fields().required_bits() <= 64 {
        size_of::<u64>()
    } else {
        size_of::<u128>()
    };
    let replay_bytes = cycles * (TraceLayout::TRACE_WORDS * size_of::<u64>() + digit_bytes) as u128;
    let group_bytes = cycles * (layout.bytecode_ra().len() + layout.ram_ra().len() + 4) as u128;
    let interval_cycles = if pipeline { cycles } else { 0 };
    let pipeline_pass = || Observation::Known {
        elements: interval_cycles,
        executions: u64::from(pipeline),
    };
    let conditional =
        || Observation::Unavailable("sealed per-member host execution counts are not recorded");
    let no_cpu_bridge = || {
        if cpu_route {
            Observation::Known {
                elements: 0,
                executions: 0,
            }
        } else {
            Observation::Unavailable(
                "bridge selection and accepted transfer bytes require operation evidence",
            )
        }
    };
    let bytecode_host = || {
        if execution.bytecode {
            Observation::Known {
                elements: 0,
                executions: 0,
            }
        } else {
            conditional()
        }
    };
    let bytecode_bridge = || {
        if execution.bytecode {
            Observation::Known {
                elements: 0,
                executions: 0,
            }
        } else {
            no_cpu_bridge()
        }
    };
    let passes = [
        Pass { name: "source_trace_emission", category: "trace_emission_exemption", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: Some(size_of::<SourceTraceRow>() as u128 * cycles), observed: pipeline_pass() },
        Pass { name: "source_adaptation_facts", category: "witness_dependent", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: Some(size_of::<CycleFacts>() as u128 * cycles), observed: pipeline_pass() },
        Pass { name: "witness_replay_words_and_digits", category: "witness_dependent", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: Some(replay_bytes), observed: pipeline_pass() },
        Pass { name: "witness_replay_bits", category: "witness_dependent", domain: "trace_cycles_times_sheets", extent_elements: cycles * sheets, payload_extent_bytes: Some(size_of::<BitsRow>() as u128 * cycles * sheets), observed: pipeline_pass() },
        Pass { name: "initial_ram_dense_initialization", category: "witness_dependent", domain: "ram_words", extent_elements: ram, payload_extent_bytes: Some(8 * ram), observed: Observation::Unavailable("initial-state zero-fill and sparse-scatter loop counters are not instrumented") },
        Pass { name: "initial_ram_sparse_image_and_input_copy", category: "proof_specific_static_and_input", domain: "initial_ram_words", extent_elements: image_words as u128, payload_extent_bytes: None, observed: Observation::Unavailable("canonical initial-RAM iterators and preflight collections are not instrumented; public program image extent is not available in this legacy inventory") },
        Pass { name: "source_cycle_validation_and_common_group_stores", category: "witness_dependent", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: Some(group_bytes), observed: Observation::Known { elements: cycles, executions: 1 } },
        Pass { name: "source_additional_group_stores", category: "witness_dependent", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: None, observed: Observation::Unavailable("host outer and selector group widths require the sealed group plan") },
        Pass { name: "source_bytecode_validation_cache", category: "static_program_validation", domain: "bytecode_rows", extent_elements: bytecode, payload_extent_bytes: None, observed: Observation::Known { elements: bytecode, executions: 1 } },
        Pass { name: "pageable_upload_encoding_and_copy", category: "witness_dependent", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: Some(replay_bytes), observed: if cpu_route { Observation::Known { elements: 0, executions: 0 } } else { conditional() } },
        Pass { name: "spartan_inner_scatter_and_fold", category: "witness_dependent", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: None, observed: conditional() },
        Pass { name: "original_inc_bridge", category: "witness_bulk_bridge", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: Some(16 * cycles), observed: no_cpu_bridge() },
        Pass { name: "original_ram_address_weights_bridge", category: "witness_bulk_bridge", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: Some(16 * cycles), observed: no_cpu_bridge() },
        Pass { name: "router_row_weights_bridge", category: "witness_bulk_bridge", domain: "bytecode_rows", extent_elements: bytecode, payload_extent_bytes: Some(16 * bytecode), observed: bytecode_bridge() },
        Pass { name: "register_read_weights_bridge", category: "witness_bulk_bridge", domain: "bytecode_rows", extent_elements: bytecode, payload_extent_bytes: Some(16 * bytecode), observed: bytecode_bridge() },
        Pass { name: "register_and_ram_read_host_preparation", category: "witness_dependent", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: None, observed: conditional() },
        Pass { name: "ram_output_final_image_fold", category: "witness_dependent", domain: "ram_words", extent_elements: ram, payload_extent_bytes: Some(8 * ram), observed: if execution.ram_output { Observation::Known { elements: 0, executions: 0 } } else { conditional() } },
        Pass { name: "memory_value_host_preparation_and_reductions", category: "witness_dependent", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: None, observed: conditional() },
        Pass { name: "memory_bytecode_scatter", category: "witness_dependent", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: None, observed: bytecode_host() },
        Pass { name: "memory_bytecode_tables_and_reductions", category: "witness_dependent", domain: "bytecode_rows", extent_elements: bytecode, payload_extent_bytes: None, observed: bytecode_host() },
        Pass { name: "tail_chunk_gathers_and_three_g_tables", category: "witness_dependent", domain: "trace_cycles", extent_elements: cycles, payload_extent_bytes: Some(48 * cycles), observed: conditional() },
        Pass { name: "tail_bits_column_pass", category: "witness_dependent", domain: "trace_cycles_times_sheets", extent_elements: cycles * sheets, payload_extent_bytes: Some(size_of::<BitsRow>() as u128 * cycles * sheets), observed: conditional() },
        Pass { name: "whir_opening_host_continuation", category: "witness_dependent", domain: "shrinking_encoded_trace", extent_elements: cycles * sheets, payload_extent_bytes: None, observed: conditional() },
        Pass { name: "memory_image_static_reductions", category: "proof_specific_static", domain: "program_image_words", extent_elements: image_words as u128, payload_extent_bytes: None, observed: if execution.image { Observation::Known { elements: 0, executions: 0 } } else { conditional() } },
        Pass { name: "public_input_output_and_transcript", category: "public_or_transcript", domain: "public_values", extent_elements: 0, payload_extent_bytes: None, observed: Observation::Unavailable("public input lengths and variable proof-of-work trials require separate observations") },
        Pass { name: "checked_serialization", category: "proof_size", domain: "serialized_proof_bytes", extent_elements: 0, payload_extent_bytes: None, observed: Observation::Unavailable("actual checked serialized bytes are reported by pipeline receipt") },
    ];
    format!(
        "[{}]",
        passes.iter().map(Pass::json).collect::<Vec<_>>().join(",")
    )
}

/// Payload byte counts observed by the direct transport mirror.
#[derive(Clone, Copy)]
pub struct MirrorObservation {
    pub capacity: u64,
    pub written: u64,
    pub zeroed: u64,
    pub copied: u64,
}

pub struct ProductionObservation {
    pub source_rows: usize,
    pub pinned: bool,
    pub mirror: Option<MirrorObservation>,
}

/// A successful production helper has checked its observed source count and
/// final padded geometry. Pinned emission retains the .2 host mirror and its
/// initialization/conversion passes; it performs no second fact replay.
pub fn production_json(
    log_t: u8,
    log_k_bytecode: u8,
    log_k_ram: u8,
    log_sheets: u8,
    image_words: usize,
    execution: Execution,
    observation: ProductionObservation,
) -> String {
    let ProductionObservation {
        source_rows,
        pinned,
        mirror,
    } = observation;
    let mut inventory: Value = serde_json::from_str(&json(
        log_t,
        log_k_bytecode,
        log_k_ram,
        log_sheets,
        true,
        image_words,
        execution,
    ))
    .unwrap_or_else(|_| serde_json::json!([{ "measurement": {"status":"unavailable", "reason":"host inventory JSON decode failed"} }]));
    let Some(cycles) = 1_u64.checked_shl(u32::from(log_t)) else {
        return "[{\"measurement\":{\"status\":\"unavailable\",\"reason\":\"trace geometry overflow\"}}]".to_owned();
    };
    if inventory
        .as_array()
        .and_then(|passes| passes.first())
        .is_some_and(|pass| pass["measurement"]["status"] == "unavailable")
    {
        return inventory.to_string();
    }
    let Some(padding) = cycles
        .checked_sub(source_rows as u64)
        .filter(|_| source_rows != 0)
    else {
        return "[{\"measurement\":{\"status\":\"unavailable\",\"reason\":\"invalid observed source count\"}}]".to_owned();
    };
    if let Some(passes) = inventory.as_array_mut() {
        for pass in passes.iter_mut() {
            let name = pass["name"].as_str().unwrap_or_default().to_owned();
            match name.as_str() {
                "source_trace_emission" | "source_adaptation_facts" => {
                    pass["observed_elements"] = serde_json::json!(source_rows);
                    pass["extent_elements"] = serde_json::json!(source_rows);
                    pass["payload_extent_bytes"] = serde_json::json!(
                        source_rows
                            * if name == "source_trace_emission" {
                                size_of::<SourceTraceRow>()
                            } else {
                                size_of::<CycleFacts>()
                            }
                    );
                    pass["measurement"] = serde_json::json!({"status":"verified_source_summary"});
                    if pinned && name == "source_adaptation_facts" {
                        pass["category"] = serde_json::json!("canonical_emission_transient_fact");
                    }
                }
                "witness_replay_words_and_digits" | "witness_replay_bits" if pinned => {
                    pass["name"] = serde_json::json!(if name == "witness_replay_bits" {
                        "canonical_emission_bits"
                    } else {
                        "canonical_emission_words_and_digits"
                    });
                    pass["category"] = serde_json::json!("canonical_emission");
                    pass["measurement"] = serde_json::json!({"status":"verified_source_summary"});
                }
                "pageable_upload_encoding_and_copy" if pinned => {
                    pass["observed_elements"] = serde_json::json!(0);
                    pass["pass_executions"] = serde_json::json!(0);
                    pass["measurement"] = serde_json::json!({"status":"direct_pinned_destination"});
                }
                _ => {}
            }
        }
        passes.push(
            serde_json::json!({"name":"canonical_padding_facts","category":"canonical_emission",
            "domain":"padding_cycles","extent_elements":padding,
            "observed_elements":padding,"pass_executions":u64::from(source_rows as u64 != cycles),
            "measurement":{"status":"verified_source_summary"}}),
        );
        if !pinned {
            passes.push(serde_json::json!({"name":"materialized_cycle_facts_storage","category":"retained_host_storage",
                "domain":"trace_cycles","extent_elements":cycles,"payload_extent_bytes":cycles*size_of::<CycleFacts>() as u64,
                "measurement":{"status":"verified_materialized_path"}}));
        }
        if pinned {
            let (writes, zero_init, copies) = mirror
                .map_or((cycles * 88, cycles * 88, cycles * 32), |mirror| {
                    (mirror.written, mirror.zeroed, mirror.copied)
                });
            for (name, elements, bytes) in [
                ("residual_host_mirror_row_stores", cycles, writes),
                (
                    "residual_host_mirror_zero_initialization",
                    if zero_init == 0 { 0 } else { cycles },
                    zero_init,
                ),
                (
                    "residual_host_bits_arc_conversion",
                    if copies == 0 { 0 } else { cycles },
                    copies,
                ),
                ("second_fact_replay", 0, 0),
                ("materialized_cycle_facts_storage", 0, 0),
            ] {
                passes.push(
                    serde_json::json!({"name":name,"category":"residual_host_witness",
                    "domain":"trace_cycles","extent_elements":cycles,"observed_elements":elements,
                    "written_bytes":bytes,"pass_executions":u64::from(elements != 0),
                    "measurement":{"status":"verified_emission_path"}}),
                );
            }
            if let Some(mirror) = mirror {
                passes.push(serde_json::json!({"name":"retained_host_mirror_capacity","category":"retained_host_storage",
                    "domain":"allocated_bytes","capacity_bytes":mirror.capacity,
                    "measurement":{"status":"observed_transport_mirror"}}));
            }
        }
    }
    inventory.to_string()
}

#[cfg(test)]
mod tests {

    #[test]
    fn pipeline_trace_pinned_inventory_keeps_residual_mirrors_and_zero_second_replay() {
        use super::{production_json, Execution, MirrorObservation, ProductionObservation};
        use serde_json::Value;
        let rows: Vec<Value> = serde_json::from_str(&production_json(
            7,
            6,
            6,
            0,
            32,
            Execution {
                cpu_route: false,
                bytecode: false,
                image: false,
                ram_output: false,
            },
            ProductionObservation {
                source_rows: 124,
                pinned: true,
                mirror: None,
            },
        ))
        .unwrap();
        let row = |name| rows.iter().find(|row| row["name"] == name).unwrap();
        assert_eq!(row("source_trace_emission")["observed_elements"], 124);
        assert_eq!(
            row("canonical_emission_words_and_digits")["observed_elements"],
            128
        );
        assert_eq!(row("canonical_emission_bits")["observed_elements"], 128);
        assert_eq!(row("second_fact_replay")["pass_executions"], 0);
        assert_eq!(
            row("materialized_cycle_facts_storage")["observed_elements"],
            0
        );
        assert_eq!(
            row("pageable_upload_encoding_and_copy")["observed_elements"],
            0
        );
        assert_eq!(
            row("residual_host_mirror_row_stores")["written_bytes"],
            11264
        );
        assert_eq!(
            row("residual_host_bits_arc_conversion")["written_bytes"],
            4096
        );
        assert_eq!(
            row("source_cycle_validation_and_common_group_stores")["observed_elements"],
            128
        );
        assert!(row("tail_chunk_gathers_and_three_g_tables")["observed_elements"].is_null());
        assert!(rows
            .iter()
            .all(|row| row["name"] != "witness_replay_words_and_digits"));
        let rows: Vec<Value> = serde_json::from_str(&production_json(
            7,
            6,
            6,
            0,
            32,
            Execution {
                cpu_route: false,
                bytecode: false,
                image: false,
                ram_output: false,
            },
            ProductionObservation {
                source_rows: 124,
                pinned: true,
                mirror: Some(MirrorObservation {
                    capacity: 11264,
                    written: 11264,
                    zeroed: 0,
                    copied: 0,
                }),
            },
        ))
        .unwrap();
        let row = |name| rows.iter().find(|row| row["name"] == name).unwrap();
        assert_eq!(
            row("residual_host_mirror_row_stores")["written_bytes"],
            11264
        );
        assert_eq!(
            row("residual_host_mirror_zero_initialization")["written_bytes"],
            0
        );
        assert_eq!(row("residual_host_bits_arc_conversion")["written_bytes"], 0);
        assert_eq!(
            row("retained_host_mirror_capacity")["capacity_bytes"],
            11264
        );
    }
}
