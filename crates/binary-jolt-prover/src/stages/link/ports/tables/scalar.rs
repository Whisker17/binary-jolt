//! Scalar load and store tables at the common word-bit point.

use super::super::FactoredTensor;
use super::{
    port_error, FactoredPortWeights, PortRecord, PortWitness, RecordPrepareError, TableKey,
};
use binary_jolt_kernels::link::FamilyFactor;
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_verifier::stages::reduce::ports::{PortColumn, Selector, WordForm, WordSource};
use jolt_field::{One, Zero, F128};

pub(super) fn word<'a>(record: &'a PortRecord, form: &WordForm) -> Option<&'a [u64]> {
    let entry = match form.source {
        WordSource::Delta(_) => record
            .words
            .first()
            .filter(|(source, _)| *source == form.source),
        WordSource::Increment(_) => record
            .words
            .iter()
            .find(|(source, _)| *source == form.source),
    };
    entry.and_then(|(_, words)| words.get(form.first..))
}

impl PortWitness<'_> {
    /// Stream the disjoint windows of one trace weight or both RAM lanes
    /// into one factor. No product or buffer is replicated per scalar class.
    pub(super) fn scalar_factor(
        &self,
        key: &TableKey,
        live: usize,
        factored: Option<&FactoredPortWeights>,
    ) -> Result<Option<FamilyFactor>, RecordPrepareError> {
        let Some(kind) = self.family.lowering.straddle_family() else {
            return Ok(None);
        };
        let Selector::Tiles(tiles) = &self.family.selector else {
            return Err(port_error("missing scalar class tiles"));
        };
        let lanes = self.family.lane_bits();
        let width = 1 << key.width();
        let outside = || port_error("scalar weight outside the public record table");
        let active = tiles.live() as usize;
        if active > live {
            return Err(outside());
        }
        let accumulate = |values: &mut [F128], lane: usize, tensor: &FactoredTensor| {
            let end = tensor
                .start
                .checked_add(1 << tensor.local_log)
                .filter(|&n| n <= active)
                .ok_or_else(outside)?;
            for g in tensor.start..end {
                values[g * width + lane] += tensor.at_record(g);
            }
            Ok::<_, RecordPrepareError>(())
        };
        let mut values = match key.column {
            PortColumn::JointTile { class } => {
                if class != tiles.class() || width != 1 || key.point.len() != self.family.records {
                    return Err(outside());
                }
                let point: Vec<_> = key.point.iter().copied().map(F128::from_raw).collect();
                let (lo, hi) = point.split_at(point.len() / 2);
                let lo = eq_table(lo, None);
                let hi = eq_table(hi, None);
                let mut values = vec![F128::zero(); live];
                for (g, value) in values.iter_mut().take(active).enumerate() {
                    *value = lo[g % lo.len()] * hi[g / lo.len()];
                }
                values
            }
            PortColumn::TraceWeight => {
                let mut values = vec![F128::zero(); live];
                if let Some(weight) = self
                    .points
                    .straddle
                    .as_ref()
                    .and_then(|p| p.trace_weight(kind))
                {
                    for tensor in weight.table_tensors() {
                        let fold = FactoredTensor::from_tensor(
                            tensor,
                            &self.points.r_bit,
                            F128::one(),
                            self.family.records,
                        )
                        .map_err(|_| outside())?;
                        accumulate(&mut values, 0, &fold)?;
                    }
                }
                values
            }
            PortColumn::Pushed { port, view } => {
                let Some(weights) = factored else {
                    return Ok(None);
                };
                if width != 2 || port != 0 {
                    return Err(outside());
                }
                let mut values = vec![F128::zero(); live * width];
                for entry in weights
                    .lane_weights()
                    .filter(|entry| entry.port == port && view.includes(entry.source))
                {
                    for tensor in &entry.tensors {
                        accumulate(&mut values, entry.lane, tensor)?;
                    }
                }
                values
            }
            _ => return Ok(None),
        };
        let tail = if self.family.records == 0 {
            values.resize(width, F128::zero());
            Vec::new()
        } else {
            vec![F128::zero(); width]
        };
        Ok(Some(FamilyFactor {
            low: key.lane_range(),
            high: lanes..lanes + self.family.records,
            values,
            tail,
        }))
    }
}

// keep: (b) mixed and single-class reductions use one trace and two RAM cells per rank.
#[cfg(test)]
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed valid scalar fixture"
)]
fn straddle_weight_storage_is_independent_of_class_count() {
    use super::FactorInput;
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    use binary_jolt_arith::straddle::Family;
    use binary_jolt_arith::Layout;
    use binary_jolt_verifier::bitz::bridge::claims::SourceId;
    use binary_jolt_verifier::bitz::bridge::ports::{PortLaneWeight, PortView};
    use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor};
    use binary_jolt_verifier::stages::link::pointer::PointerLayout;
    use binary_jolt_verifier::stages::reduce::ports::{
        straddle_family, PortPoints, StraddlePoints, TileTable,
    };

    for kind in Family::ALL {
        for classes in [1usize, 8] {
            let ranks = 8 / classes;
            let entries = RecordEntries::new(kind.pairs().iter().take(classes).map(|&pair| {
                let n = ranks as u32;
                RecordEntry::new(RecordType::straddle(pair).unwrap(), n, Some(n)).unwrap()
            }))
            .unwrap();
            let family = straddle_family(
                kind,
                3,
                PointerLayout::affine(6, 3).unwrap(),
                PointerLayout::affine(8, 4).unwrap(),
                &Layout::new(1, 8, 0).unwrap(),
                TileTable::straddle(&entries, kind).unwrap(),
            )
            .unwrap();
            assert_eq!(family.lowering.active().count(), 1);
            assert_eq!(family.lowering.flags(), 0);
            assert_eq!(
                family.segments.words.len(),
                usize::from(kind == Family::StraddleStore)
            );
            let bits = [F128::from_raw(13); 6];
            let omega = Omega::tensors(
                (0..classes)
                    .map(|i| {
                        OmegaTensor::word_window(
                            i * ranks,
                            vec![F128::from_raw(5); ranks.ilog2() as usize],
                            &bits,
                        )
                        .unwrap()
                    })
                    .collect(),
            )
            .unwrap();
            let points = PortPoints {
                a_ram: vec![],
                r_3: None,
                r_bit: bits.to_vec(),
                r_4: vec![],
                r_5: vec![],
                straddle: Some(StraddlePoints {
                    r_3: vec![],
                    links: [None, None],
                    trace: Family::ALL.map(|k| (k == kind).then(|| omega.clone())),
                }),
            };
            let lanes = [0, 1].map(|lane| PortLaneWeight {
                source: SourceId::RamPre,
                port: 0,
                lane,
                coefficient: F128::from_raw(1 + lane as u128),
                omega: &omega,
            });
            let weights = FactoredPortWeights::from_lanes(1, 1, 3, &bits, &lanes).unwrap();
            let witness = PortWitness {
                family: &family,
                points: &points,
                records: &[],
                mirror: None,
                pushed: &|_, _, _| F128::zero(),
            };
            let trace = TableKey {
                column: PortColumn::TraceWeight,
                slots: 0,
                lanes: (0, 0),
                records: true,
                point: vec![],
            };
            let ram = TableKey {
                column: PortColumn::Pushed {
                    port: 0,
                    view: PortView::In,
                },
                lanes: (0, 1),
                slots: 1,
                ..trace.clone()
            };
            let (factors, tables) = witness
                .build(&[&trace, &ram], None, Some(&weights))
                .unwrap();
            assert_eq!(tables, [vec![0], vec![1]]);
            assert_eq!(factors.len(), 2);
            let cells: usize = factors
                .iter()
                .map(|factor| match factor {
                    FactorInput::Dense(f) => f.values.len(),
                    FactorInput::Dict { .. } => 0,
                })
                .sum();
            assert_eq!(cells, 3 * 8);
            for g in 0..8 {
                let row = super::super::lane_point(3, g);
                assert_eq!(factors[0].at(g), omega.evaluate(&row, &bits).unwrap());
                for index in [2 * g, 2 * g + 1] {
                    assert_eq!(
                        factors[1].at(index),
                        weights.evaluate_row(0, PortView::In, index)
                    );
                }
            }
        }
    }
}
