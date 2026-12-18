//! Admission checks shared by the recursion examples.

use binary_jolt_arith::Configuration;
use binary_jolt_recursion::PipelineResult;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DescriptorDigest, RegistrationDescriptor},
        Admission, CataloguePolicy, ContinuationPolicy, DescriptorPolicy,
    },
    join::union::NODE_TRACE_MAX_LOG,
};

/// The name the JSON records give a chunk admission policy.
pub fn policy_name(policy: DescriptorPolicy) -> String {
    if policy.catalogue != CataloguePolicy::RequireCoverage {
        return "experimental".into();
    }
    match policy.continuation {
        ContinuationPolicy::RequireCertified => "release".into(),
        ContinuationPolicy::Experimental { chunk_cap } => format!("continuations({chunk_cap})"),
    }
}

/// Checks that the admitted base row `digest` covers the requested configuration, trace
/// size and chunk cap under `policy`, and returns the Node row.
pub fn check_run(
    base: &Admission,
    digest: &DescriptorDigest,
    policy: DescriptorPolicy,
    configuration: Configuration,
    log_t: u8,
    chunk_cap: u32,
) -> PipelineResult<RegistrationDescriptor> {
    let fields = base.resolve_row(digest)?.fields();
    if fields.configuration != configuration
        || fields.sizes.trace_bits & (1_u64 << log_t) == 0
        || !(2..=fields.statement_caps.chunk_count_max).contains(&chunk_cap)
        || *base.policy() != policy
    {
        return Err("base descriptor does not admit the requested run".into());
    }
    // NodeScopes admits this descriptor under the release policy.
    let node = rows::node()?;
    if node.fields().sizes.trace_bits.checked_ilog2() != Some(u32::from(NODE_TRACE_MAX_LOG)) {
        return Err("Node registration has the wrong trace ceiling".into());
    }
    Ok(node)
}
