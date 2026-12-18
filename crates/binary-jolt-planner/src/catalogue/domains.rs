//! Structural domain coverage of the production descriptor. This is a
//! generator-only analysis of descriptor fields.

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::admission::descriptor::{
    rows, ContinuationScope, RegistrationDescriptor, SizeMasks, INTEGER_SLOT,
};
use num::{BigUint, ToPrimitive};

use super::stage::Outcome;
use super::CatalogueError;

fn check_axes(sizes: &SizeMasks) -> Result<(), String> {
    for (name, mask) in [
        ("trace", sizes.trace_bits),
        ("ram", sizes.ram_bits),
        ("bytecode", sizes.bytecode_bits),
        ("image", sizes.image_bits),
        ("static_rows", sizes.static_row_bits),
        ("committed_rows", sizes.committed_row_bits),
    ] {
        if mask == 0 {
            return Err(format!("{name} admits no exponent"));
        }
    }
    Ok(())
}

fn m_classes(row: &RegistrationDescriptor) -> usize {
    row.fields()
        .record_domains
        .iter()
        .filter(|domain| domain.key.component_slot == INTEGER_SLOT && !domain.key.is_bigint())
        .count()
}

/// Rebuilds the row from its fields and bytes and verifies its nonempty domain.
pub fn validate(row: &RegistrationDescriptor) -> Result<(), CatalogueError> {
    let fields = row.fields();
    let defect = |message: String| CatalogueError::Defect {
        family: "production domain",
        key: format!("{}: {message}", fields.configuration),
    };
    if RegistrationDescriptor::new(fields.clone()).as_ref() != Ok(row) {
        return Err(defect("its fields do not rebuild the same row".to_owned()));
    }
    if RegistrationDescriptor::decode(&row.encode()).as_ref() != Ok(row) {
        return Err(defect(
            "its canonical bytes do not decode to the row".to_owned(),
        ));
    }
    check_axes(&fields.sizes).map_err(defect)?;
    if let Some(domain) = fields
        .record_domains
        .iter()
        .find(|domain| domain.present_log_rows == 0)
    {
        return Err(defect(format!("record domain {:?} is empty", domain.key)));
    }
    if fields.continuation_scope != ContinuationScope::Advised {
        return Err(defect("its continuation scope is not advised".to_owned()));
    }
    Ok(())
}

/// The admitted production block row after structural validation.
pub fn production() -> Result<RegistrationDescriptor, CatalogueError> {
    let row =
        rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).map_err(|error| {
            CatalogueError::Defect {
                family: "production domain",
                key: format!("rows::scoped_eth_block failed: {error:?}"),
            }
        })?;
    validate(&row)?;
    Ok(row)
}

/// `binomial(total + classes, classes)`: nonnegative count vectors over `classes`
/// coordinates whose sum is at most `total`.
pub fn simplex_size(total: u64, classes: u64) -> BigUint {
    (1..=classes).fold(BigUint::from(1_u8), |acc, i| {
        acc * BigUint::from(total + i) / BigUint::from(i)
    })
}

/// Formats `value` as a mantissa rounded to three decimals with a power of ten, and as a
/// power of two.
pub fn magnitude(value: &BigUint) -> (String, String) {
    let digits = value.to_string();
    let decimal = match digits.get(..5).and_then(|lead| lead.parse::<u32>().ok()) {
        Some(lead) => {
            let (mantissa, exponent) = match (lead + 5) / 10 {
                10_000 => (1_000, digits.len()),
                rounded => (rounded, digits.len() - 1),
            };
            format!("{}.{:03}e{exponent}", mantissa / 1_000, mantissa % 1_000)
        }
        None => digits,
    };
    let bits = value.bits();
    let shift = bits.saturating_sub(64);
    let top = (value >> shift).to_f64().unwrap_or(0.0);
    (decimal, format!("2^{:.2}", shift as f64 + top.log2()))
}

/// The prefilter count-space estimate for M in the canonical production configuration.
pub fn count_space(row: &RegistrationDescriptor) -> Result<Outcome, CatalogueError> {
    if !row.fields().configuration.m() {
        return Err(CatalogueError::Defect {
            family: "production domain",
            key: "production row lacks M".to_owned(),
        });
    }
    let trace_max = row.fields().sizes.trace_bits.ilog2() as u8;
    let m_records = row
        .record_limits(trace_max)
        .map_err(|error| CatalogueError::Defect {
            family: "production domain",
            key: format!("record_limits failed: {error:?}"),
        })?
        .m_records;
    let classes = m_classes(row) as u64;
    let (decimal, binary) = magnitude(&simplex_size(m_records, classes));
    Ok(Outcome::passed(format!(
        "{}: binomial({m_records} + {classes}, {classes}) = {decimal} = {binary} nonnegative M \
         count vectors before any other admission filter. The catalogue never sweeps count \
         vectors: each recipe is keyed by its structural factors, and exact counts stay \
         typed residual operands of the single online operation",
        row.fields().configuration,
    )))
}
