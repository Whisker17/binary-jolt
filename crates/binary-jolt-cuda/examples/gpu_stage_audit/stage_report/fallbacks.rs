use std::collections::BTreeMap;
use std::fmt::{Display, Formatter, Result as FmtResult};

use serde_json::{json, Value};

use super::{DeviceRun, REDUCE_CYCLES, ROUTER_CYCLES, ROUTER_SLOTS, WHIR_OPEN_GRIND};
use crate::timing::{Run, SpanRecord};
use crate::workload::Case;

const HOST_PREPARATION_STAGES: &[&str] = &[
    "mext.witness.committed_rows",
    "rv64i.family.router_prefix",
    "rv64i.family.router_cycles",
    "bitz.bridge.prefix_tables",
    "cuda.memory.read.upload.initial",
    "whir.static_bridge_overlap",
    "whir.join_static_scale",
    "whir.join_static_induction",
];

fn requires_launch(case: &Case, device: &DeviceRun, stage: &str) -> bool {
    match stage {
        "bitz.auxiliary_commit" | "rv64i.integer.open" => device.opening_rounds.auxiliary.is_some(),
        "bitz.arithmetic" => case.device_records,
        ROUTER_SLOTS
        | ROUTER_CYCLES
        | REDUCE_CYCLES
        | WHIR_OPEN_GRIND
        | "bitz.witness"
        | "bitz.witness.payload"
        | "cuda.whir.auxiliary.open"
        | "cuda.memory.bytecode"
        | "cuda.memory.bytecode.run"
        | "cuda.memory.bytecode.record_check"
        | "rv64i.commit"
        | "rv64i.spartan.outer"
        | "rv64i.open" => true,
        _ => false,
    }
}

pub(super) fn launch_free(span: &SpanRecord) -> bool {
    span.telemetry.launches == 0 && span.telemetry.graph_nodes == 0
}

#[derive(Default)]
pub(crate) struct FallbackSummary {
    gpu_runs: usize,
    spans: BTreeMap<&'static str, usize>,
    host_preparation: BTreeMap<&'static str, (usize, f64)>,
    memory_calls: usize,
    zero_device_work: usize,
}

impl Display for FallbackSummary {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        if self.gpu_runs == 0 {
            return write!(f, "CPU fallback audit had no paired native GPU runs");
        }
        let count = self.spans.values().sum::<usize>();
        write!(f, "CPU fallback spans: {count}")?;
        for (index, (stage, count)) in self.spans.iter().enumerate() {
            let separator = if index == 0 { " (" } else { ", " };
            write!(f, "{separator}{stage}={count}")?;
        }
        if count > 0 {
            write!(f, ")")?;
        }
        write!(
            f,
            " | memory fallback calls: {} | enabled zero-device-work fields: {} | GPU runs: {}",
            self.memory_calls, self.zero_device_work, self.gpu_runs,
        )?;
        for (stage, (count, ms)) in &self.host_preparation {
            write!(f, " | host preparation {stage}: {count} spans, {ms:.3} ms")?;
        }
        Ok(())
    }
}

impl FallbackSummary {
    pub(super) fn record(
        &mut self,
        case: &Case,
        cpu: &Run,
        device: &DeviceRun,
        label: &str,
        failures: &mut Vec<String>,
    ) -> Value {
        self.gpu_runs += 1;
        if cpu.hosted_integer_records != device.run.hosted_integer_records {
            failures.push(format!(
                "{label}: CPU and device hosted different integer records"
            ));
        }
        let mut host_preparation = Vec::new();
        let mut spans = Vec::new();
        for span in &device.run.spans {
            let stage = span.name;
            if HOST_PREPARATION_STAGES.contains(&stage) {
                let (count, ms) = self.host_preparation.entry(stage).or_default();
                *count += 1;
                *ms += span.ms;
                host_preparation.push(json!({ "stage": stage, "gpu_ms": span.ms }));
                continue;
            }
            let explicit = stage.split('.').any(|part| part == "cpu");
            if !(explicit || requires_launch(case, device, stage) && launch_free(span)) {
                continue;
            }
            let reason = if explicit { "cpu_span" } else { "no_launches" };
            *self.spans.entry(stage).or_default() += 1;
            spans.push(json!({
                "stage": stage,
                "reason": reason,
                "gpu_ms": span.ms,
            }));
            failures.push(format!(
                "{label}: CPU fallback in {stage} ({reason}, {:.3} ms)",
                span.ms
            ));
        }

        let fallback = device.memory_fallbacks;
        let mut memory = Vec::new();
        let mut memory_calls = 0;
        for (stage, count) in [
            ("read", fallback.read),
            ("image", fallback.image),
            ("value", fallback.value),
            ("bytecode", fallback.bytecode),
        ] {
            if count == 0 {
                continue;
            }
            memory_calls += count;
            memory.push(json!({ "stage": stage, "count": count }));
            failures.push(format!(
                "{label}: memory.{stage} recorded {count} CPU fallback calls"
            ));
        }
        self.memory_calls += memory_calls;

        let mut zero_device_work = Vec::new();
        for (stage, count) in device.required_work(case) {
            if count == 0 {
                zero_device_work.push(stage);
                failures.push(format!("{label}: enabled device_work.{stage} is zero"));
            }
        }
        self.zero_device_work += zero_device_work.len();
        json!({
            "span_count": spans.len(),
            "unexpected_span_count": spans.len(),
            "spans": spans,
            "host_preparation_span_count": host_preparation.len(),
            "host_preparation_spans": host_preparation,
            "memory_fallback_call_count": memory_calls,
            "memory": memory,
            "zero_device_work_count": zero_device_work.len(),
            "zero_device_work": zero_device_work,
        })
    }
}
