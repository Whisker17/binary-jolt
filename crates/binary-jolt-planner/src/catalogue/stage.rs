//! The staged check contract: cumulative stages, per-check statuses and the report.

use std::str::FromStr;

use serde_json::{json, Value};

use super::CatalogueError;

/// A cumulative workflow stage, named after the checks it adds. Each stage is first
/// enforced by one pull request of the verifier-specialization plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Catalogue,
    Manifests,
    Routes,
    Structure,
    Decode,
    Images,
}

impl Stage {
    pub const ALL: [Self; 6] = [
        Self::Catalogue,
        Self::Manifests,
        Self::Routes,
        Self::Structure,
        Self::Decode,
        Self::Images,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Catalogue => "catalogue",
            Self::Manifests => "manifests",
            Self::Routes => "routes",
            Self::Structure => "structure",
            Self::Decode => "decode",
            Self::Images => "images",
        }
    }

    /// The pull request that first enforces this stage's checks.
    pub const fn pr(self) -> &'static str {
        match self {
            Self::Catalogue => "A",
            Self::Manifests => "B",
            Self::Routes => "C",
            Self::Structure => "D",
            Self::Decode => "E",
            Self::Images => "F",
        }
    }

    /// The stages whose checks this tool implements. Any other stage's checks are reported
    /// as deferred.
    pub const fn implemented(self) -> bool {
        matches!(self, Self::Catalogue | Self::Routes)
    }
}

impl FromStr for Stage {
    type Err = CatalogueError;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|stage| stage.name() == name)
            .ok_or_else(|| CatalogueError::UnknownStage(name.to_owned()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Passed,
    /// The check ran and observed exactly the rejection the contract requires.
    ExpectedRejection,
    /// The check is not implemented yet; its owner completes it.
    Deferred,
    Failed,
}

/// The result of one check, for one registry entry or descriptor subject when `entry` is set.
#[derive(Clone, Debug)]
pub struct Check {
    pub id: &'static str,
    pub entry: Option<String>,
    /// The first stage that requires this check; its pull request implements it.
    pub stage: Stage,
    pub status: Status,
    pub reason: String,
}

/// The observed outcome of an implemented check.
pub struct Outcome {
    pub status: Status,
    pub reason: String,
}

impl Outcome {
    pub fn passed(reason: impl Into<String>) -> Self {
        Self {
            status: Status::Passed,
            reason: reason.into(),
        }
    }

    pub fn rejected(reason: impl Into<String>) -> Self {
        Self {
            status: Status::ExpectedRejection,
            reason: reason.into(),
        }
    }
}

impl Check {
    /// An implemented catalogue-stage check.
    pub fn active(
        id: &'static str,
        entry: Option<&str>,
        outcome: Result<Outcome, CatalogueError>,
    ) -> Self {
        Self::ran(id, entry, Stage::Catalogue, outcome)
    }

    /// An implemented check that `stage` first requires.
    pub fn ran(
        id: &'static str,
        entry: Option<&str>,
        stage: Stage,
        outcome: Result<Outcome, CatalogueError>,
    ) -> Self {
        let (status, reason) = match outcome {
            Ok(Outcome { status, reason }) => (status, reason),
            Err(error) => (Status::Failed, error.to_string()),
        };
        Self {
            id,
            entry: entry.map(str::to_owned),
            stage,
            status,
            reason,
        }
    }

    /// A check that `stage` first requires and its pull request implements.
    pub fn deferred(
        id: &'static str,
        entry: Option<&str>,
        stage: Stage,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            id,
            entry: entry.map(str::to_owned),
            stage,
            status: Status::Deferred,
            reason: reason.into(),
        }
    }

    pub fn status_name(&self) -> String {
        match self.status {
            Status::Passed => "passed".to_owned(),
            Status::ExpectedRejection => "expected_rejection".to_owned(),
            Status::Deferred => format!("deferred_until_{}", self.stage.pr()),
            Status::Failed => "failed".to_owned(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Check,
    Write,
}

/// Every check of one run. `qualified` is false when no stage was named, which requests
/// the full workflow.
pub struct Report {
    pub requested: Stage,
    pub qualified: bool,
    pub mode: Mode,
    pub hash_suite: Option<u16>,
    pub checks: Vec<Check>,
}

#[derive(Default)]
struct Counts {
    passed: usize,
    rejected: usize,
    failed: usize,
    required_deferred: usize,
    later_deferred: usize,
}

impl Report {
    pub fn required(&self, check: &Check) -> bool {
        check.stage <= self.requested
    }

    fn counts(&self) -> Counts {
        let mut counts = Counts::default();
        for check in &self.checks {
            let count = match (check.status, self.required(check)) {
                (Status::Passed, _) => &mut counts.passed,
                (Status::ExpectedRejection, _) => &mut counts.rejected,
                (Status::Failed, _) => &mut counts.failed,
                (Status::Deferred, true) => &mut counts.required_deferred,
                (Status::Deferred, false) => &mut counts.later_deferred,
            };
            *count += 1;
        }
        counts
    }

    /// True when no check failed and every check the requested stage requires ran.
    pub fn complete(&self) -> bool {
        let counts = self.counts();
        counts.failed == 0 && counts.required_deferred == 0
    }

    pub fn summary(&self) -> String {
        let counts = self.counts();
        let scope = if self.qualified {
            format!(
                "stage {} (through {})",
                self.requested.name(),
                self.requested.pr()
            )
        } else {
            "full workflow (A-F)".to_owned()
        };
        let verdict = match (self.complete(), counts.later_deferred) {
            (true, 0) => "requested stage complete",
            (true, _) => "requested stage complete; full workflow incomplete",
            (false, _) => "requested stage incomplete; full workflow incomplete",
        };
        format!(
            "{scope}: {} passed, {} expected_rejection, {} failed, {} required but not \
             implemented, {} deferred to later stages; {verdict}. Performance (G) is \
             reported separately and is not certification.",
            counts.passed,
            counts.rejected,
            counts.failed,
            counts.required_deferred,
            counts.later_deferred,
        )
    }

    pub fn to_json(&self, tooling_features: &[&str]) -> Value {
        let results: Vec<Value> = self
            .checks
            .iter()
            .map(|check| {
                json!({
                    "check": check.id,
                    "entry": check.entry,
                    "stage": check.stage.name(),
                    "owner": check.stage.pr(),
                    "status": check.status_name(),
                    "required": self.required(check),
                    "reason": check.reason,
                })
            })
            .collect();
        json!({
            "requested_stage": if self.qualified { Some(self.requested.name()) } else { None },
            "mode": match self.mode { Mode::Check => "check", Mode::Write => "write" },
            "hash_suite": self.hash_suite,
            "tooling_features": tooling_features,
            "results": results,
            "complete": self.complete(),
            "summary": self.summary(),
        })
    }
}
