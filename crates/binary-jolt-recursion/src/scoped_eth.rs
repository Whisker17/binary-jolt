//! Caller-pinned admission for Ethereum block proofs.

use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

use binary_jolt_arith::{Addon, Configuration};
#[cfg(feature = "scoped-eth")]
use binary_jolt_verifier::admission::{
    descriptor::admission::CONTINUATION_ADVICE_CHUNK_CAP, DescriptorPolicy,
};
#[cfg(feature = "scoped-eth")]
use binary_jolt_verifier::join::group::IntervalReceipt;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission,
    },
    hash_suite::HashSuite,
    key::ProgramKey,
    whir::WhirBits,
};
use serde::{Deserialize, Serialize};

use crate::PipelineResult;
pub use crate::{provenance::sha256, recursion_root::RootPin};

pub mod block;
#[cfg(feature = "scoped-eth")]
mod fixture;
#[cfg(feature = "scoped-eth")]
pub use fixture::{prove, prove_base, CheckedFixture, CheckedRoles, ProvedBase};
mod partition;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct FixturePartition {
    pub(crate) leaf_intervals: [[u32; 2]; 2],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Base,
    Node,
}

#[cfg(feature = "scoped-eth")]
impl Role {
    fn experimental_policy(self) -> DescriptorPolicy {
        match self {
            Self::Base => DescriptorPolicy::with_continuations(CONTINUATION_ADVICE_CHUNK_CAP),
            Self::Node => DescriptorPolicy::release(),
        }
    }

    pub(crate) fn experimental_admission(
        self,
        row: &RegistrationDescriptor,
    ) -> Result<Admission, PinError> {
        Admission::admit(self.experimental_policy(), &row.encode()).map_err(|_| PinError::Key(self))
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum PinError {
    Epoch,
    Namespace,
    Descriptor(Role),
    Key(Role),
    Inventory,
    Partition,
    MissingReferenceMerge,
    Advice,
    Terminal,
    Results,
}

impl Display for PinError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "scoped fixture pin mismatch: {self:?}")
    }
}

impl Error for PinError {}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Roles<T> {
    pub base: T,
    pub node: T,
}

impl<T> Roles<T> {
    pub fn get(&self, role: Role) -> &T {
        match role {
            Role::Base => &self.base,
            Role::Node => &self.node,
        }
    }
}

pub fn base_row(suite: HashSuite) -> PipelineResult<RegistrationDescriptor> {
    Ok(rows::scoped_eth_block_for(
        Configuration::ALL_ON.with(Addon::Xbigint),
        suite,
    )?)
}

#[cfg(feature = "scoped-eth")]
fn scoped_rows(base: RegistrationDescriptor) -> PipelineResult<Roles<RegistrationDescriptor>> {
    Ok(Roles {
        base,
        node: rows::node()?,
    })
}

pub(crate) fn wire_error(code: u64) -> String {
    format!("fixture frame refused ({code})")
}

fn key_for_row(
    bytes: &[u8],
    row: &RegistrationDescriptor,
    scope: &Admission,
) -> PipelineResult<ProgramKey<WhirBits>> {
    Ok(ProgramKey::from_bytes_descriptor(
        &(),
        row.digest(),
        bytes,
        scope,
    )?)
}

pub(crate) fn chunk_path(index: u32, name: &str) -> String {
    format!("chunks/{index}/{name}")
}

#[cfg(feature = "scoped-eth")]
pub(crate) fn node_path(index: usize, name: &str) -> String {
    format!("nodes/{index}/{name}")
}

#[cfg(feature = "scoped-eth")]
pub(crate) fn expect_interval(receipt: &IntervalReceipt, interval: [u32; 2]) -> PipelineResult<()> {
    if [receipt.start, receipt.end] != interval {
        return Err(PinError::Partition.into());
    }
    Ok(())
}
