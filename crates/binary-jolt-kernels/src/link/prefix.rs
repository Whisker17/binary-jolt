use super::{SERIAL_ROWS, ZERO};
use jolt_field::F128;
use rayon::prelude::*;

pub(super) enum SharedPrefix {
    Dense(Vec<F128>),
    Indexed { indices: Vec<u8>, lookup: Vec<F128> },
}
pub(super) fn fold_pair([low, high]: [F128; 2], challenge: F128) -> F128 {
    low + challenge * (low + high)
}

impl SharedPrefix {
    pub(super) fn is_zero(&self) -> bool {
        match self {
            Self::Dense(values) => values.iter().all(|&value| value == ZERO),
            Self::Indexed { indices, lookup } => {
                lookup.iter().all(|&value| value == ZERO)
                    || indices
                        .iter()
                        .all(|&index| lookup[usize::from(index)] == ZERO)
            }
        }
    }

    pub(super) fn fold(&self, challenge: F128, period: &[F128]) -> Self {
        if let Some(indexed) = self.fold_indexed(challenge) {
            return indexed;
        }
        let at = |row| {
            self.get(row)
                .unwrap_or_else(|| period[row & (period.len() - 1)])
        };
        let pair = |row: usize| fold_pair([at(2 * row), at(2 * row + 1)], challenge);
        let rows = self.len().div_ceil(2);
        Self::Dense(if rows < SERIAL_ROWS {
            (0..rows).map(pair).collect()
        } else {
            (0..rows).into_par_iter().map(pair).collect()
        })
    }
    fn fold_indexed(&self, challenge: F128) -> Option<Self> {
        let Self::Indexed { indices, lookup } = self else {
            return None;
        };
        if indices.is_empty() {
            return Some(Self::Dense(Vec::new()));
        }
        if !indices.len().is_multiple_of(2) {
            return None;
        }
        let mut pairs = vec![None; lookup.len() * lookup.len()];
        let mut values = Vec::new();
        let mut folded = Vec::with_capacity(indices.len() / 2);
        for pair in indices.as_chunks::<2>().0 {
            let low = usize::from(pair[0]);
            let high = usize::from(pair[1]);
            let cached = &mut pairs[low * lookup.len() + high];
            let index = if let Some(index) = *cached {
                index
            } else {
                let index = u8::try_from(values.len()).ok()?;
                values.push(fold_pair([lookup[low], lookup[high]], challenge));
                *cached = Some(index);
                index
            };
            folded.push(index);
        }
        Some(Self::Indexed {
            indices: folded,
            lookup: values,
        })
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Dense(values) => values.len(),
            Self::Indexed { indices, .. } => indices.len(),
        }
    }
    #[inline]
    pub(super) fn get(&self, row: usize) -> Option<F128> {
        match self {
            Self::Dense(values) => values.get(row).copied(),
            Self::Indexed { indices, lookup } => {
                indices.get(row).map(|&index| lookup[index as usize])
            }
        }
    }
}
