use crate::error::BinaryJoltKernelError;
use crate::round::{coefficients_from_nodes, RoundError};
use jolt_field::F128;
use jolt_poly::lagrange::interpolate_nodes_to_coeffs;
use jolt_sumcheck::SumcheckError;

pub fn coefficients_from_address_nodes(
    degree: usize,
    at_zero: F128,
    leading: F128,
    at_one: F128,
    values: &[F128],
) -> Result<Vec<F128>, SumcheckError<F128>> {
    if degree <= 9 {
        return coefficients_from_nodes(degree, at_zero, leading, at_one, values)
            .map_err(BinaryJoltKernelError::from)
            .map_err(Into::into);
    }
    if values.len() != degree - 2 {
        return Err(BinaryJoltKernelError::from(RoundError::Nodes {
            expected: degree - 2,
            actual: values.len(),
        })
        .into());
    }
    let nodes = (0..degree)
        .map(|node| F128::from_raw(node as u128))
        .collect::<Vec<_>>();
    let residuals = [at_zero, at_one]
        .into_iter()
        .chain(values.iter().copied())
        .zip(&nodes)
        .map(|(value, &node)| value + (0..degree).fold(leading, |power, _| power * node))
        .collect::<Vec<_>>();
    let mut coefficients =
        interpolate_nodes_to_coeffs(&nodes, &residuals).map_err(SumcheckError::backend)?;
    coefficients.push(leading);
    Ok(coefficients)
}
