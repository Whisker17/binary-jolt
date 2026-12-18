use binary_jolt_kernels::round::eq::eq_table;
use jolt_field::F128;

use crate::error::CudaError;

/// Checked numerical image aperture and bounded factor lookup tables. Coordinates
/// are low-variable first; the caller obtains them from its checked relation.
pub struct ImageRequest {
    pub(crate) offset: usize,
    pub(crate) split: usize,
    pub(crate) factors: Vec<u128>,
}

impl ImageRequest {
    pub fn new(m: usize, start: u64, a_ram: &[F128], r_bit: &[F128]) -> Result<Self, CudaError> {
        if !(2..=26).contains(&m) || !(m..=26).contains(&a_ram.len()) || r_bit.len() != 6 {
            return Err(CudaError::LaunchGeometry);
        }
        let words = 1_u64 << m;
        if start
            .checked_add(words)
            .is_none_or(|end| end > 1_u64 << a_ram.len())
        {
            return Err(CudaError::LaunchGeometry);
        }
        let split = m.div_ceil(2);
        let mut factors = host_factors(&a_ram[..m], split);
        let block = start >> m;
        factors.push(basis(&a_ram[m..], block).to_raw());
        factors.push(basis(&a_ram[m..], block + u64::from(start & (words - 1) != 0)).to_raw());
        let weights = eq_table(r_bit, None);
        for byte in 0..8 {
            for value in 0..256 {
                let mut lift = F128::from_raw(0);
                for bit in 0..8 {
                    if value >> bit & 1 != 0 {
                        lift += weights[8 * byte + bit];
                    }
                }
                factors.push(lift.to_raw());
            }
        }
        Ok(Self {
            offset: (start & (words - 1)) as usize,
            split,
            factors,
        })
    }
}

pub(crate) fn host_factors(point: &[F128], split: usize) -> Vec<u128> {
    eq_table(&point[..split], None)
        .into_iter()
        .chain(eq_table(&point[split..], None))
        .map(|value| value.to_raw())
        .collect()
}

fn basis(point: &[F128], index: u64) -> F128 {
    point
        .iter()
        .enumerate()
        .fold(F128::from_raw(1), |weight, (bit, &coordinate)| {
            weight * (coordinate + F128::from_raw(u128::from(index >> bit & 1 == 0)))
        })
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "checked arithmetic fixtures fail the test on refusal"
)]
mod tests {
    use super::ImageRequest;
    use jolt_field::F128;

    #[test]
    fn large_image_and_ram_points_use_bounded_split_tables() {
        let zero = F128::from_raw(0);
        for ram in [20, 21, 26] {
            for m in [2, 20, ram] {
                let request =
                    ImageRequest::new(m, (1 << ram) - (1 << m), &vec![zero; ram], &[zero; 6])
                        .unwrap();
                assert_eq!(request.split, m.div_ceil(2));
                assert_eq!(
                    request.factors.len(),
                    (1 << m.div_ceil(2)) + (1 << (m / 2)) + 2050
                );
            }
        }
        assert!(ImageRequest::new(27, 0, &[zero; 27], &[zero; 6]).is_err());
        assert!(ImageRequest::new(2, 0, &[zero; 27], &[zero; 6]).is_err());
        assert!(ImageRequest::new(20, (1 << 26) - (1 << 20) + 1, &[zero; 26], &[zero; 6]).is_err());
    }
}
