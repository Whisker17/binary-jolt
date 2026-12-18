//! The identity a stored admission binds to: clones of a witness share it, and
//! every constructor and transformation gives its result a new one.

use super::BinaryJoltWitness;
#[cfg(feature = "test-utils")]
use super::WitnessTrace;
use crate::continuation::capacity::CapacityPolicy;
#[cfg(feature = "test-utils")]
use crate::integer::IntegerRecords;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct FetchCounts {
    pub(crate) rows: AtomicUsize,
    pub(crate) cells: AtomicUsize,
}

#[derive(Debug, Default)]
struct AdmissionSettings {
    policy: CapacityPolicy,
    #[cfg(test)]
    fetches: FetchCounts,
}

/// A witness's identity. The allocation lives while any holder does, so two
/// live identities are equal exactly when one was cloned from the other.
#[derive(Clone, Debug, Default)]
pub(crate) struct WitnessId(Arc<AdmissionSettings>);

impl WitnessId {
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn renewed(&self) -> Self {
        Self::new(self.0.policy.clone())
    }

    fn new(policy: CapacityPolicy) -> Self {
        Self(Arc::new(AdmissionSettings {
            policy,
            #[cfg(test)]
            fetches: FetchCounts::default(),
        }))
    }

    #[cfg(test)]
    pub(crate) fn fetch_counts(&self) -> &FetchCounts {
        &self.0.fetches
    }
}

impl BinaryJoltWitness {
    /// Select the prover's capacity declaration and invalidate any prior admission.
    pub fn with_capacity_policy(mut self, policy: CapacityPolicy) -> Self {
        self.id = WitnessId::new(policy);
        self
    }

    pub(crate) fn capacity_policy(&self) -> &CapacityPolicy {
        &self.id.0.policy
    }

    /// Test-only malicious endpoint injection. Keeps the trace intact so verifier
    /// tests can prove against a false final RAM table without witness replay.
    #[cfg(feature = "test-utils")]
    pub fn replace_final_ram_for_test(&mut self, words: Vec<u64>) {
        self.final_ram = Arc::new(words);
        self.id = self.id.renewed();
    }
}

#[cfg(feature = "test-utils")]
impl BinaryJoltWitness {
    /// Injects opcode buckets into a malicious witness without replaying its rows.
    /// A new identity prevents reuse of a prior stored admission.
    pub fn replace_integer_records_for_test(&mut self, records: Arc<IntegerRecords>) {
        match &mut self.trace {
            WitnessTrace::Narrow(trace) => trace.integer_records = Some(records),
            WitnessTrace::Wide(trace) => trace.integer_records = Some(records),
        }
        self.id = self.id.renewed();
    }
}
