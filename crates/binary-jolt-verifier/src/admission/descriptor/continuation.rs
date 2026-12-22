pub(super) mod advice;

#[cfg(feature = "test-utils")]
use super::{rows, DescriptorPolicy, SHA3_HASH_SUITE};
#[cfg(feature = "test-utils")]
use crate::admission::{Admission, AdmissionError};
#[cfg(feature = "test-utils")]
use binary_jolt_arith::{Addon, Configuration};

#[cfg(feature = "test-utils")]
impl Admission {
    /// Admits the unlisted pure-RV64IM row for continuation benchmarks.
    pub fn experimental_rv64im_continuation() -> Result<Self, AdmissionError> {
        let fields = rows::advised_fields(Configuration::RV64I.with(Addon::M), SHA3_HASH_SUITE)?;
        Self::admit(DescriptorPolicy::experimental(), &fields.encode())
    }
}

#[cfg(test)]
mod tests;

pub(crate) mod profile;
