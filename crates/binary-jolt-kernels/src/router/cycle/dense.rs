use crate::fold::{DenseFoldError, DenseFoldPlan};
use crate::round::bind_pair;
use jolt_field::F128;

/// Physical chunk stride and live prefix of one full-domain source bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceLayout {
    Strided { stride: usize, prefix: usize },
    Dense,
}

/// One checked layout transition shared by the native and attached source banks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseRoundPlan {
    fold: DenseFoldPlan,
    chunk_pairs: usize,
    compact: bool,
    next: SourceLayout,
}

impl DenseRoundPlan {
    pub fn new<const BIND: bool>(
        storage_len: usize,
        pairs: usize,
        dense_chunk_pairs: usize,
        layout: SourceLayout,
    ) -> Result<Self, DenseFoldError> {
        let inputs = if BIND { 4 } else { 2 };
        let (stride, prefix) = match layout {
            SourceLayout::Strided { stride, prefix } => (stride, prefix),
            SourceLayout::Dense => {
                let width = dense_chunk_pairs.checked_mul(inputs).unwrap_or(0);
                (width, width)
            }
        };
        let fold = DenseFoldPlan::new(storage_len, stride, prefix, 1)?;
        let chunk_pairs = prefix / inputs;
        if chunk_pairs == 0 || fold.chunks().checked_mul(chunk_pairs) != Some(pairs) {
            return Err(DenseFoldError::Geometry {
                storage_len,
                stride,
                prefix,
                lanes: inputs / 2,
            });
        }
        let (compact, next) = if BIND {
            match layout {
                SourceLayout::Strided { stride, prefix } if prefix > 4 => (
                    false,
                    SourceLayout::Strided {
                        stride,
                        prefix: prefix / 2,
                    },
                ),
                SourceLayout::Strided { .. } | SourceLayout::Dense => (true, SourceLayout::Dense),
            }
        } else {
            (false, layout)
        };
        Ok(Self {
            fold,
            chunk_pairs,
            compact,
            next,
        })
    }

    pub fn stride(self) -> usize {
        self.fold.chunk_stride()
    }

    pub fn prefix(self) -> usize {
        self.fold.active_prefix()
    }

    pub fn chunk_pairs(self) -> usize {
        self.chunk_pairs
    }

    pub fn chunks(self) -> usize {
        self.fold.chunks()
    }

    pub fn next_layout(self) -> SourceLayout {
        self.next
    }

    /// The same bind plan, but compacting this round into the dense layout
    /// instead of keeping the stride. Only a bind plan may be converted, since
    /// compaction gathers each chunk's bound half.
    pub(super) fn compact_now(self) -> Self {
        Self {
            compact: true,
            next: SourceLayout::Dense,
            ..self
        }
    }

    pub(super) fn compact(self, source: &mut Vec<F128>) -> Result<(), DenseFoldError> {
        if self.compact {
            self.fold.compact(source)?;
        }
        Ok(())
    }

    /// The caller supplies an active chunk checked by this round's plan.
    #[inline]
    pub(super) fn pair<const BIND: bool>(
        values: &mut [F128],
        pair: usize,
        challenge: F128,
    ) -> [F128; 2] {
        if BIND {
            let start = 4 * pair;
            let lo = bind_pair(values[start], values[start + 1], challenge);
            let hi = bind_pair(values[start + 2], values[start + 3], challenge);
            values[2 * pair] = lo;
            values[2 * pair + 1] = hi;
            [lo, hi]
        } else {
            [values[2 * pair], values[2 * pair + 1]]
        }
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "fixed valid fold geometry")]
    use super::{DenseRoundPlan, SourceLayout};
    use crate::round::bind_pair;
    use jolt_field::F128;

    #[test]
    fn distinct_banks_follow_one_strided_dense_and_scalar_schedule() {
        let mut banks: [Vec<_>; 2] = std::array::from_fn(|bank| {
            (0..128)
                .map(|i| F128::from_raw(13 * i + 509 * bank as u128))
                .collect()
        });
        let mut expected = banks.clone();
        let capacities = banks.each_ref().map(Vec::capacity);
        let mut layout = SourceLayout::Strided {
            stride: 32,
            prefix: 32,
        };
        let first = DenseRoundPlan::new::<false>(128, 64, 16, layout).unwrap();
        for bank in &mut banks {
            for chunk in bank.chunks_exact_mut(first.stride()) {
                for pair in 0..first.chunk_pairs() {
                    let actual = DenseRoundPlan::pair::<false>(chunk, pair, F128::from_raw(19));
                    assert_eq!(actual, [chunk[2 * pair], chunk[2 * pair + 1]]);
                }
            }
            first.compact(bank).unwrap();
        }
        assert_eq!(banks, expected);
        for round in 1..7 {
            let challenge = F128::from_raw(19 + round as u128);
            for table in &mut expected {
                *table = table
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| pair[0] * (F128::from_raw(1) + challenge) + pair[1] * challenge)
                    .collect();
            }
            let pairs = expected[0].len() / 2;
            let plan = DenseRoundPlan::new::<true>(banks[0].len(), pairs, 1, layout).unwrap();
            for (bank, reference) in banks.iter_mut().zip(&expected) {
                for chunk in bank.chunks_exact_mut(plan.stride()) {
                    for pair in 0..plan.chunk_pairs() {
                        let _ = DenseRoundPlan::pair::<true>(
                            &mut chunk[..plan.prefix()],
                            pair,
                            challenge,
                        );
                    }
                }
                plan.compact(bank).unwrap();
                let (stride, prefix) = match plan.next_layout() {
                    SourceLayout::Strided { stride, prefix } => (stride, prefix),
                    SourceLayout::Dense => (bank.len(), bank.len()),
                };
                let actual: Vec<_> = bank
                    .chunks_exact(stride)
                    .flat_map(|chunk| chunk[..prefix].iter().copied())
                    .collect();
                assert_eq!(&actual, reference);
            }
            layout = plan.next_layout();
        }
        for (bank, capacity) in banks.iter().zip(capacities) {
            assert_eq!(bank.capacity(), capacity);
        }
        for (bank, reference) in banks.iter().zip(&expected) {
            let challenge = F128::from_raw(101);
            assert_eq!(
                bind_pair(bank[0], bank[1], challenge),
                reference[0] * (F128::from_raw(1) + challenge) + reference[1] * challenge
            );
        }
    }
}
