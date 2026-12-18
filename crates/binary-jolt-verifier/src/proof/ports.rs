//! RAM port sections of batches `memory.read` and `memory.value`.
//!
//! [`RamPortFields`] fixes every count before a field is read; an empty plan
//! writes and reads nothing.

use super::*;
use crate::bitz::plan::Levels;
use crate::stages::memory::read::{RamPortFields, RamPortPlan};
use crate::stages::reduce::ports::PortFamilies;
use crate::stages::router::cycles::ports::PortLinks;
#[cfg(any(test, feature = "test-utils"))]
use jolt_sumcheck::CompressedSumcheckProof;

/// Each port family's exit fields in key order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortBatchProof {
    /// Encoding context supplied by the enclosing native proof.
    pub program_shape: Option<ProgramShape>,
    pub fields: Vec<Vec<F128>>,
}

/// A port batch proved without a memory host for component tests.
#[cfg(any(test, feature = "test-utils"))]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StandalonePortProof {
    pub rounds: CompressedSumcheckProof<F128>,
    pub body: PortBatchProof,
}

/// The read section, written after batch `memory.read`'s hosted outputs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReadPortValues {
    /// `RA_P(a_ram,r_4)` per reading family.
    pub ra: Vec<F128>,
    /// `WA_P(a_ram,b,r_4)` per writing family.
    pub wa: Vec<F128>,
}

/// The value section: `WA_P(a_ram,b,r_5)` per writing family, written after
/// batch `memory.value`'s hosted outputs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ValuePortValues {
    pub wa: Vec<F128>,
}

impl ReadPortValues {
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn fits(&self, fields: RamPortFields) -> bool {
        self.ra.len() == fields.ra() && self.wa.len() == fields.read_writers
    }
}

impl ValuePortValues {
    pub(crate) fn fits(&self, fields: RamPortFields) -> bool {
        self.wa.len() == fields.value_writers
    }
}
#[derive(Clone, Copy)]
pub(super) struct PortWire<'a> {
    pub(super) ram: RamPortFields,
    pub(super) links: &'a PortLinks,
    fields: &'a [usize],
    pub(super) levels: Option<&'a Levels>,
}
impl Default for PortWire<'_> {
    fn default() -> Self {
        static EMPTY: PortLinks = PortLinks {
            flags: Vec::new(),
            classes: Vec::new(),
        };
        Self {
            ram: RamPortFields::default(),
            links: &EMPTY,
            fields: &[],

            levels: None,
        }
    }
}

pub(super) fn has_staged_ports(descriptor: &FamilyDescriptor) -> bool {
    descriptor.has_bigint_records()
        || !descriptor.keccak_ports().is_empty()
        || descriptor.straddle_records().iter().any(Option::is_some)
}

impl<'a> PortWire<'a> {
    pub(super) fn of_checked<S: BitsCommitmentScheme>(checked: &'a CheckedInputs<'_, S>) -> Self {
        Self::of_plan(
            checked.port_plan(),
            checked.port_links(),
            checked.port_families(),
        )
        .with_levels(checked.exponent_levels())
    }

    pub(super) fn of_plan(
        plan: &RamPortPlan,
        links: &'a PortLinks,
        families: &'a PortFamilies,
    ) -> Self {
        Self {
            ram: plan.fields(true),
            links,
            fields: &families.schedule().fields,

            levels: None,
        }
    }

    pub(super) fn with_levels(mut self, levels: Option<&'a Levels>) -> Self {
        self.levels = levels;
        self
    }

    pub(super) fn elements(self) -> Result<usize, ProofDecodeError> {
        self.fields
            .iter()
            .try_fold(0usize, |sum, &count| sum.checked_add(count))
            .ok_or(ProofDecodeError::Length)
    }
}
