use super::{KeccakDescriptorError, KeccakRecordShape};
use jolt_field::F128;

impl KeccakRecordShape {
    /// Permutes GKR coordinates from (instance[k], lane[5], segment[1], bit[6])
    /// to (bit[6], lane[5], instance[k], segment[1]).
    /// The segment coordinate stays separate when splitting checkpoint claims.
    pub fn boundary_permutation(&self) -> Vec<usize> {
        (self.records + 6..self.records + 12)
            .chain(self.records..self.records + 5)
            .chain(0..self.records)
            .chain([self.records + 5])
            .collect()
    }
    /// The GKR coordinate order is (instance[k],lane[5],bit[6]).
    pub fn output_permutation(&self) -> Vec<usize> {
        (self.records + 5..self.records + 11)
            .chain(self.records..self.records + 5)
            .chain(0..self.records)
            .collect()
    }
    pub fn permute_output(&self, point: &[F128]) -> Result<Vec<F128>, KeccakDescriptorError> {
        if point.len() != self.records + 11 {
            return Err(KeccakDescriptorError::Dimension {
                expected: self.records + 11,
                actual: point.len(),
            });
        }
        self.output_permutation()
            .iter()
            .map(|&coordinate| {
                point
                    .get(coordinate)
                    .copied()
                    .ok_or(KeccakDescriptorError::Dimension {
                        expected: coordinate + 1,
                        actual: point.len(),
                    })
            })
            .collect()
    }
    /// Separate checkpoint selector plus the global (bit,lane,group) point.
    pub fn permute_boundary(
        &self,
        point: &[F128],
    ) -> Result<(Vec<F128>, F128), KeccakDescriptorError> {
        if point.len() != self.records + 12 {
            return Err(KeccakDescriptorError::Dimension {
                expected: self.records + 12,
                actual: point.len(),
            });
        }
        let mut output = self
            .boundary_permutation()
            .iter()
            .map(|&coordinate| {
                point
                    .get(coordinate)
                    .copied()
                    .ok_or(KeccakDescriptorError::Dimension {
                        expected: coordinate + 1,
                        actual: point.len(),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let segment = output.pop().ok_or(KeccakDescriptorError::Dimension {
            expected: 1,
            actual: 0,
        })?;
        Ok((output, segment))
    }
}
