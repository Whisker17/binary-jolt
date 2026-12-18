use std::{
    cell::Cell,
    fs::File,
    io::{Result as IoResult, Write},
};

use binary_jolt_recursion::NodeAttempt;
use binary_jolt_verifier::join::union::{
    ChildKind, NodeChildren, NODE_ADVICE_BYTES, NODE_TRACE_MAX_LOG,
};
use serde_json::{json, Value};

#[derive(Default, Clone, Copy)]
struct Counts {
    nodes: usize,
    failed: usize,
    initial: usize,
    seconds: f64,
}

pub(super) struct Events {
    file: Option<File>,
    counts: Cell<Counts>,
}

impl Events {
    pub fn new(file: Option<File>) -> Self {
        Self {
            file,
            counts: Cell::default(),
        }
    }

    pub fn write(&self, event: &Value) -> IoResult<()> {
        if let Some(mut file) = self.file.as_ref() {
            writeln!(file, "{event}")?;
        }
        Ok(())
    }

    pub fn node(&self, attempt: &NodeAttempt) -> IoResult<()> {
        if self.file.is_none() {
            return Ok(());
        }
        let mut counts = self.counts.get();
        counts.initial += usize::from(!attempt.retry);
        counts.failed += usize::from(attempt.failed_phase.is_some());
        counts.nodes += usize::from(attempt.failed_phase.is_none());
        counts.seconds += attempt.elapsed_seconds;
        self.counts.set(counts);

        let group_size = attempt.group.map(NodeChildren::get);
        let size = group_size.unwrap_or(0);
        let keys = &attempt.plan_keys[..size];
        let encode_keys = |keys: &[Option<[u8; 32]>]| {
            keys.iter()
                .map(|key| key.map(hex::encode))
                .collect::<Vec<_>>()
        };
        let dispatched = !matches!(attempt.failed_phase, Some("pack" | "prepare"));
        let cold =
            (dispatched && attempt.advice_bytes.is_some() && keys.iter().all(Option::is_some))
                .then(|| {
                    keys.iter()
                        .enumerate()
                        .filter(|(i, key)| !keys[..*i].contains(key))
                        .count()
                });
        self.write(&json!({
            "kind": "node",
            "route": attempt.route,
            "interval": [attempt.interval.start, attempt.interval.end],
            "group": if attempt.retry { "retry" } else { "initial" },
            "group_kind": attempt.group.map(|group| match group.kind() {
                ChildKind::Base => "base",
                ChildKind::Recursive => "recursive",
            }),
            "group_size": group_size,
            "child_intervals": &attempt.child_intervals[..size],
            "child_keys": encode_keys(&attempt.child_keys[..size]),
            "plan_keys": encode_keys(keys),
            "cache_model": "distinct_capacity_plans_per_attempt",
            "cold_plan_builds": if attempt.failed_phase == Some("pack") { Some(0) } else { cold },
            "cache_hits": if attempt.failed_phase == Some("pack") { Some(0) } else { cold.map(|n| size - n) },
            "advice_bytes": attempt.advice_bytes,
            "advice_cap": NODE_ADVICE_BYTES,
            "proof_bytes": attempt.proof_bytes,
            "frame_bytes": attempt.frame_bytes,
            "expanded_rows": attempt.expanded_rows,
            "rows_lower_bound": attempt.rows_lower_bound,
            "row_cap": 1usize << NODE_TRACE_MAX_LOG,
            "prove_seconds": attempt.prove_seconds,
            "verify_seconds": attempt.verify_seconds,
            "overflow": attempt.overflow,
            "failed_phase": attempt.failed_phase,
            "error": attempt.error,
            "elapsed_seconds": attempt.elapsed_seconds,
        }))
    }

    pub fn summary(&self, chunks: usize) -> IoResult<()> {
        let counts = self.counts.get();
        self.write(&json!({
            "kind": "tree", "chunks": chunks, "nodes": counts.nodes,
            "failed_attempts": counts.failed,
            "extra_nodes": counts.nodes.saturating_sub(counts.initial),
            "node_seconds": counts.seconds,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_recursion::{node_rows::NodeRowsError, PipelineResult};
    use keccak_rv_verifier_guest::aggregator::{node_children, PackError};

    fn emitted(attempt: &NodeAttempt) -> PipelineResult<Value> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("events.jsonl");
        Events::new(Some(File::create(&path)?)).node(attempt)?;
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }

    // keep: (b) a malformed group must produce a failure event before dispatch
    #[test]
    fn malformed_group_event() -> PipelineResult<()> {
        let mut attempt = NodeAttempt::default();
        let code = node_children(&[]).err().ok_or("accepted malformed group")?;
        attempt.record_failure("pack", &PackError::Invalid(code));
        let event = emitted(&attempt)?;
        assert_eq!(event["failed_phase"], "pack");
        assert_eq!(event["overflow"], false);
        assert!(event["group_size"].is_null());
        Ok(())
    }

    // keep: (a) a trace stopped one row beyond budget reports a lower bound and no proof
    #[test]
    fn failed_node_event() -> PipelineResult<()> {
        let mut attempt = NodeAttempt {
            group: Some(NodeChildren::new(ChildKind::Recursive, 4)?),
            advice_bytes: Some(1024),
            retry: true,
            ..NodeAttempt::default()
        };
        attempt.record_failure("prepare", &NodeRowsError::AboveCap { rows: 11, cap: 10 });
        let event = emitted(&attempt)?;
        assert_eq!(event["failed_phase"], "prepare");
        assert_eq!(event["group"], "retry");
        assert_eq!(event["expanded_rows"], 11);
        assert_eq!(event["rows_lower_bound"], true);
        assert_eq!(event["overflow"], true);
        assert!(event["proof_bytes"].is_null());
        Ok(())
    }
}
