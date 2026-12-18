use binary_jolt_arith::Configuration;

pub(crate) fn keyed_exponents(configuration: Configuration) -> impl Iterator<Item = u16> {
    configuration
        .family_slots()
        .filter(|kind| !matches!(kind, 3 | 6))
}
