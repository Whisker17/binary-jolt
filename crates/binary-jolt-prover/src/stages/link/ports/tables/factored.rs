//! Factored `PortColumn::Pushed` table expansion into `O(2^{m/2})` [`FactorInput`]s.

use super::{port_error, TableKey};
use crate::stages::link::ports::engine::FactorInput;
use crate::stages::link::ports::weights::FactoredPortWeights;
use crate::stages::link::ports::PortWitness;
use crate::stages::link::RecordPrepareError;
use binary_jolt_kernels::link::FamilyFactor;
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_verifier::stages::reduce::ports::PortColumn;
use jolt_field::{Zero, F128};
use std::collections::BTreeMap;
use std::ops::Range;

impl PortWitness<'_> {
    pub(super) fn build_factored_pushed(
        &self,
        key: &TableKey,
        weights: &FactoredPortWeights,
        factors: &mut Vec<FactorInput>,
        tables: &mut Vec<Vec<usize>>,
        eq_cache: &mut BTreeMap<(usize, usize, Vec<u128>), usize>,
        zero_table: &mut Option<usize>,
    ) -> Result<Vec<usize>, RecordPrepareError> {
        let PortColumn::Pushed { port, view } = key.column else {
            return Err(port_error("non-pushed key in factored pushed builder"));
        };
        let lanes = self.family.lane_bits();
        let records = self.family.records;
        let end = lanes + records;
        if key.slots != lanes {
            return Err(port_error("factored pushed column slot width mismatch"));
        }
        let lane_shift = key.lanes.0;
        let lane_low_mask = (1usize << lane_shift) - 1;
        let lane_width = key.width();
        let lane_count = 1usize << lane_width;

        type GroupKey = (usize, usize, usize, Vec<u128>);
        let mut groups: BTreeMap<GroupKey, (Vec<F128>, Vec<F128>)> = BTreeMap::new();
        for entry in weights.lane_weights() {
            if entry.port != port || !view.includes(entry.source) {
                continue;
            }
            if (entry.lane & lane_low_mask) != 0 {
                continue;
            }
            let lane_idx = entry.lane >> lane_shift;
            if lane_idx >= lane_count {
                continue;
            }
            for tensor in &entry.tensors {
                if tensor.local_log > records || tensor.low_log > tensor.local_log {
                    return Err(port_error("factored tensor geometry out of bounds"));
                }
                let raw_point: Vec<u128> = tensor
                    .high_point
                    .iter()
                    .copied()
                    .map(F128::to_raw)
                    .collect();
                let gkey = (tensor.start, tensor.local_log, tensor.low_log, raw_point);
                let low_size = 1usize << tensor.low_log;
                let (vals, _) = groups.entry(gkey).or_insert_with(|| {
                    (
                        vec![F128::zero(); low_size << lane_width],
                        tensor.high_point.clone(),
                    )
                });
                for (low_rec, &w) in tensor.folded.iter().enumerate().take(low_size) {
                    vals[(low_rec << lane_width) | lane_idx] += w;
                }
            }
        }

        let mut eq_factor = |factors: &mut Vec<FactorInput>, range: Range<usize>, pt: &[F128]| {
            let cache_key = (
                range.start,
                range.end,
                pt.iter().copied().map(F128::to_raw).collect(),
            );
            *eq_cache.entry(cache_key).or_insert_with(|| {
                let idx = factors.len();
                factors.push(FactorInput::Dense(FamilyFactor {
                    low: range,
                    high: end..end,
                    values: eq_table(pt, None),
                    tail: Vec::new(),
                }));
                idx
            })
        };

        let mut expanded = Vec::new();
        for ((start, local_log, low_log, _), (values, high_point)) in groups {
            if values.iter().all(F128::is_zero) {
                continue;
            }
            let split_a = lanes + low_log;
            let f1 = factors.len();
            factors.push(FactorInput::Dense(FamilyFactor {
                low: key.lane_range(),
                high: if low_log > 0 {
                    lanes..split_a
                } else {
                    end..end
                },
                values,
                tail: Vec::new(),
            }));
            let remaining = records - low_log;
            let mut factor_ids = vec![f1];
            if remaining > 0 {
                let mut q = Vec::with_capacity(remaining);
                q.extend_from_slice(&high_point);
                for bit in local_log..records {
                    q.push(F128::from_raw(((start >> bit) & 1) as u128));
                }
                let half = remaining / 2;
                let split_b = split_a + half;
                if half > 0 {
                    factor_ids.push(eq_factor(factors, split_a..split_b, &q[..half]));
                }
                factor_ids.push(eq_factor(factors, split_b..end, &q[half..]));
            }
            let table_idx = tables.len();
            tables.push(factor_ids);
            expanded.push(table_idx);
        }

        if expanded.is_empty() {
            let z = *zero_table.get_or_insert_with(|| {
                let f = factors.len();
                factors.push(FactorInput::Dense(FamilyFactor {
                    low: 0..0,
                    high: 0..0,
                    values: vec![F128::zero()],
                    tail: Vec::new(),
                }));
                let t = tables.len();
                tables.push(vec![f]);
                t
            });
            expanded.push(z);
        }
        Ok(expanded)
    }
}
