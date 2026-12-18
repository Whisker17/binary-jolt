//! The prover's view of the bridge: the native source columns, the committed
//! columns the sources read, the records' pointers, and the public weights
//! evaluated over the record space.

use super::failure;
#[cfg(test)]
use binary_jolt_kernels::router::lift::RetainedWordLifts;
#[cfg(test)]
use binary_jolt_verifier::bitz::bridge::claims::SourceShape;
use binary_jolt_verifier::bitz::bridge::claims::{SourceGather, SourceId};
use binary_jolt_verifier::bitz::bridge::reads::Read;
use binary_jolt_verifier::bitz::bridge::weights::Omega;
#[cfg(test)]
use binary_jolt_verifier::bitz::bridge::weights::{OmegaTensor, TableBits, WORD_BITS};
#[cfg(test)]
use binary_jolt_verifier::points::equality_table;
use jolt_field::F128;
#[cfg(test)]
use jolt_field::{One, Zero};
#[cfg(test)]
use jolt_poly::PointRef;
use jolt_poly::TensorEqTable;
use jolt_verifier::VerifierError;
#[cfg(test)]
use rayon::prelude::*;
use std::{collections::HashMap, ops::Range, sync::Arc};

use projection::{Projection, Request};

/// Records below this many run on one thread.
#[cfg(test)]
const MIN_PARALLEL_RECORDS: usize = 1 << 10;

mod columns;
pub(crate) mod projection;
pub use columns::{ColumnValues, CycleColumnSpec, Fetched, NativeAffine, NativeKind, NativeRead};
use projection::cycle::{EndpointPlan, RankRead, Weights};

/// One native source's value at every cycle: the 64-bit word, or `0`/`1` for
/// a scalar source, whose value is the same at every word-bit vertex.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceColumn {
    pub source: SourceId,
    pub values: ColumnValues,
}

#[cfg(test)]
impl SourceColumn {
    /// `S(t, r_bit)` at every cycle.
    pub(super) fn lifted(&self, r_bit: &[F128]) -> Result<Vec<F128>, VerifierError> {
        Ok(match self.source.shape() {
            SourceShape::Word => lift_words(r_bit, &self.values)?,
            SourceShape::Scalar => scalars(&self.values),
        })
    }
}

/// Each word lifted at the six-coordinate `r_bit` through the router's
/// [`RetainedWordLifts`] byte tables.
#[cfg(test)]
pub(super) fn lift_words(r_bit: &[F128], words: &[u64]) -> Result<Vec<F128>, VerifierError> {
    RetainedWordLifts::lift_columns(r_bit, &[words])
        .map_err(|error| failure(error.to_string()))?
        .into_word(0)
        .ok_or_else(|| failure("missing lifted column"))
}

#[cfg(test)]
fn scalars(values: &[u64]) -> Vec<F128> {
    values
        .par_iter()
        .with_min_len(MIN_PARALLEL_RECORDS)
        .map(|&value| {
            if value & 1 == 1 {
                F128::one()
            } else {
                F128::zero()
            }
        })
        .collect()
}

/// A committed column a source reads at `r_3` (`binary_jolt_verifier::bitz::bridge::reads`):
/// the increment word, or one bit column as `0`/`1`, at every cycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadColumn {
    pub read: Read,
    pub values: ColumnValues,
}

/// Unique trace columns and the canonical output order, which may repeat a read.
#[derive(Clone, Default)]
pub(crate) struct ReadColumns {
    pub columns: Vec<ReadColumn>,
    pub order: Vec<usize>,
}

/// The dense cycle index used by the parallel G1 push.
#[cfg(test)]
struct PushIndex {
    order: Vec<usize>,
    starts: Vec<usize>,
}

/// Live record pointers. G2 shares only their record-sized cycle map; G1
/// additionally builds a dense index for its parallel push kernel.
pub(crate) struct Pointers {
    cycles: Arc<Vec<usize>>,
    trace: usize,
    #[cfg(test)]
    index: Option<PushIndex>,
}

impl Pointers {
    /// Validates the cycle map without allocating a trace-sized index.
    pub fn sparse(cycles: Vec<usize>, trace: usize) -> Result<Self, VerifierError> {
        if cycles.iter().any(|&cycle| cycle >= trace) {
            return Err(failure("a record points outside the trace"));
        }
        Ok(Self {
            cycles: Arc::new(cycles),
            trace,
            #[cfg(test)]
            index: None,
        })
    }

    pub(crate) fn shared_cycles(&self) -> Arc<Vec<usize>> {
        Arc::clone(&self.cycles)
    }

    /// Builds G1's dense index after validating every live pointer.
    #[cfg(test)]
    pub fn new(cycles: Vec<usize>, trace: usize) -> Result<Self, VerifierError> {
        let mut pointers = Self::sparse(cycles, trace)?;
        let mut starts = vec![0; trace + 1];
        for &cycle in pointers.cycles.iter() {
            starts[cycle + 1] += 1;
        }
        for t in 0..trace {
            starts[t + 1] += starts[t];
        }
        let mut next = starts.clone();
        let mut order = vec![0; pointers.cycles.len()];
        for (record, &cycle) in pointers.cycles.iter().enumerate() {
            order[next[cycle]] = record;
            next[cycle] += 1;
        }
        pointers.index = Some(PushIndex { order, starts });
        Ok(pointers)
    }

    /// The cycle a record points at; dead records point at cycle zero.
    pub fn cycle(&self, record: usize) -> usize {
        self.cycles.get(record).copied().unwrap_or(0)
    }

    pub(super) fn log_trace(&self) -> usize {
        self.trace.ilog2() as usize
    }

    pub fn live(&self) -> usize {
        self.cycles.len()
    }

    pub(super) fn cycle_indices(&self) -> &[usize] {
        &self.cycles
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.cycles.capacity() * size_of::<usize>()
    }

    pub(super) fn contributions(
        &self,
        weights: &[F128],
        coefficient: F128,
    ) -> Result<Vec<(usize, F128)>, VerifierError> {
        if weights.len() < self.live() {
            return Err(failure("a pushed weight is shorter than its live records"));
        }
        Ok(self
            .cycles
            .iter()
            .zip(weights)
            .map(|(&cycle, &weight)| (cycle, coefficient * weight))
            .collect())
    }

    /// Retains only live record weights, sharing their immutable cycle map.
    pub(super) fn read(&self, mut weights: Vec<F128>) -> Result<PushedRead, VerifierError> {
        if weights.len() < self.cycles.len() {
            return Err(failure("a pushed read is shorter than its live records"));
        }
        weights.truncate(self.cycles.len());
        Ok(PushedRead {
            cycles: Arc::clone(&self.cycles),
            spans: vec![WeightSpan { start: 0, weights }],
            factored: None,
        })
    }

    /// `W(t) = Σ_{i live, σ_i = t} weight(i)` at every cycle.
    #[cfg(test)]
    pub fn push(&self, weight: &[F128]) -> Vec<F128> {
        if let Some(index) = &self.index {
            index
                .starts
                .par_windows(2)
                .with_min_len(MIN_PARALLEL_RECORDS)
                .map(|range| {
                    index.order[range[0]..range[1]]
                        .iter()
                        .map(|&record| weight[record])
                        .sum()
                })
                .collect()
        } else {
            let mut output = vec![F128::zero(); self.trace];
            for (record, &cycle) in self.cycles.iter().enumerate() {
                output[cycle] += weight[record];
            }
            output
        }
    }
}

/// A gather's weights on its supported record ranks, over the shared cycle map.
pub struct PushedRead {
    cycles: Arc<Vec<usize>>,
    spans: Vec<WeightSpan>,
    factored: Option<RankRead>,
}

struct WeightSpan {
    start: usize,
    weights: Vec<F128>,
}

impl WeightSpan {
    fn range(&self) -> Range<usize> {
        self.start..self.start + self.weights.len()
    }

    fn local(&self, range: &Range<usize>) -> Option<Range<usize>> {
        (range.start >= self.start && range.end <= self.range().end)
            .then(|| range.start - self.start..range.end - self.start)
    }
}

impl PushedRead {
    pub(super) fn is_factored(&self) -> bool {
        self.factored.is_some()
    }

    /// Shared live-record cycle indices in record order.
    pub fn cycles(&self) -> &[usize] {
        &self.cycles
    }

    /// Starting record index and weights of each nonzero window.
    pub fn spans(&self) -> impl ExactSizeIterator<Item = (usize, &[F128])> {
        let spans = match &self.factored {
            Some(read) => read.device_spans(),
            None => &self.spans,
        };
        spans
            .iter()
            .map(|span| (span.start, span.weights.as_slice()))
    }

    pub fn retained_bytes(&self) -> usize {
        let spans = self
            .factored
            .as_ref()
            .and_then(RankRead::cached_spans)
            .unwrap_or(&self.spans);
        spans.capacity() * size_of::<WeightSpan>()
            + spans
                .iter()
                .map(|span| span.weights.capacity() * size_of::<F128>())
                .sum::<usize>()
    }
    pub fn evaluate_tensor(&self, equality: &TensorEqTable<F128>) -> Result<F128, VerifierError> {
        EndpointPlan::read(self, equality)
    }
}

/// `ω(i, r_bit)` at every one of `2^log_records` records, accumulated from
/// each term's window equality table (a sparse scatter onto its window).
pub fn record_weights(
    omega: &Omega,
    log_records: usize,
    r_bit: &[F128],
) -> Result<Vec<F128>, VerifierError> {
    Weights::new(&[omega], log_records, r_bit)?.values(None)
}

pub(super) fn prefix_weights(
    omega: &Omega,
    log_records: usize,
    r_bit: &[F128],
    live: usize,
) -> Result<Vec<F128>, VerifierError> {
    Weights::new(&[omega], log_records, r_bit)?.values(Some(live))
}

/// One hosted gather's ordered bit-factor and record-sum pairs.
pub type GatherTables = Vec<[Vec<F128>; 2]>;

/// Challenge-ready source gathers, in wire order.
pub struct GatherBatch<'a> {
    plan: Projection<'a>,
    columns: Vec<&'a SourceColumn>,
    pointers: &'a Pointers,
}

impl<'a> GatherBatch<'a> {
    pub(super) fn checked(
        gathers: &'a [SourceGather],
        columns: &'a [SourceColumn],
        remap: &[usize],
        pointers: &'a Pointers,
    ) -> Result<Self, VerifierError> {
        if gathers.len() != remap.len() {
            return Err(failure("a gather batch has the wrong source count"));
        }
        let mut unique: Vec<&SourceColumn> = Vec::new();
        let mut requests = Vec::with_capacity(gathers.len());
        let mut compact = vec![None; columns.len()];
        for (gather, &position) in gathers.iter().zip(remap) {
            let column = columns
                .get(position)
                .filter(|c| c.source == gather.source)
                .ok_or_else(|| failure("a gather does not name its source column"))?;
            let slot = *compact[position].get_or_insert_with(|| {
                let slot = unique.len();
                unique.push(column);
                slot
            });
            requests.push(Request {
                source: slot,
                shape: column.source.shape(),
                omega: &gather.omega,
            });
        }
        Ok(Self {
            plan: Projection::new(pointers.live(), &requests)?,
            columns: unique,
            pointers,
        })
    }

    /// Projects each supported record once per source and preserves gather order.
    pub fn tables(&self) -> Result<Vec<GatherTables>, VerifierError> {
        let mut groups: Vec<(_, Vec<_>)> = Vec::new();
        let mut by_pairs = HashMap::new();
        let mut reflected = vec![None; self.columns.len()];
        for (slot, column) in self.columns.iter().enumerate() {
            if let Some((pairs, field)) = column.values.reflected() {
                let group = *by_pairs.entry(Arc::as_ptr(pairs)).or_insert_with(|| {
                    groups.push((pairs, Vec::new()));
                    groups.len() - 1
                });
                groups[group].1.push((slot, field));
                reflected[slot] = Some(group);
            }
        }
        self.plan.gather_columns(|source, range, tile| {
            let column = &self.columns[source].values;
            let cycles = &self.pointers.cycles[range.clone()];
            if column.len() < self.pointers.trace
                && cycles.iter().any(|&cycle| cycle >= column.len())
            {
                return Err(failure("a gather record points outside its source column"));
            }
            if let Some(group) = reflected[source] {
                let (pairs, fields) = &groups[group];
                tile.project(fields, range, cycles.iter().map(|&cycle| pairs.row(cycle)));
            } else {
                column.gather(cycles, tile.column(source, range));
            }
            Ok(())
        })
    }
}

/// The ordered six-variable tables of an individual gather.
pub(crate) fn gather_tables(
    gather: &SourceGather,
    column: &SourceColumn,
    pointers: &Pointers,
) -> Result<GatherTables, VerifierError> {
    let mut tables = GatherBatch::checked(
        std::slice::from_ref(gather),
        std::slice::from_ref(column),
        &[0],
        pointers,
    )?
    .tables()?;
    tables
        .pop()
        .ok_or_else(|| failure("missing individual gather"))
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "tests assert successful setup and use fixed fixture dimensions"
    )]

    use super::*;
    use binary_jolt_verifier::points::eq_index;

    // keep: (c) repeated gathers share only the same physical column and reject a stale remap
    #[test]
    fn gather_remap_preserves_column_identity() {
        let columns = [SourceId::Rs1Value, SourceId::Rs2Value, SourceId::Rs1Value].map(|source| {
            SourceColumn {
                source,
                values: vec![1, 2].into(),
            }
        });
        let pointers = Pointers::sparse(vec![0, 1], 2).unwrap();
        let slots = [2, 1, 2, 0];
        let gathers = slots.map(|i| SourceGather {
            source: columns[i].source,
            omega: omega(true),
            value: F128::zero(),
        });
        let batch = GatherBatch::checked(&gathers, &columns, &slots, &pointers).unwrap();
        assert_eq!(batch.columns.len(), 3);
        for (slot, actual) in [2, 1, 0].into_iter().zip(&batch.columns) {
            assert!(std::ptr::eq(&raw const columns[slot], *actual));
        }
        for bad in [[2, 0, 2, 0], [2, 1, 2, 3]] {
            assert!(GatherBatch::checked(&gathers, &columns, &bad, &pointers).is_err());
        }
    }

    // keep: (c) reflected gathers share the cycle map even across overlapping record windows
    #[test]
    fn reflected_gathers_match_dense_columns() {
        use crate::bitz::bridge::native::NativeColumns;
        use crate::plane::{PrecompileCycles, WitnessTrace};
        use crate::witness_fixtures::support;
        use binary_jolt_isa::GfPairWords;

        let (_, _, mut witness) = support::counting_loop();
        let mut replay = PrecompileCycles::default();
        let mut dense = vec![[0; 3]; witness.cycle_count()];
        for cycle in [0, 3, 7] {
            let row = [cycle as u64, (cycle as u64) << 61, 0];
            dense[cycle] = row;
            replay.record_gf_words(GfPairWords {
                cycle: cycle as u64,
                rs1_hi: row[0],
                rs2_hi: row[1],
                rd_hi_pre: row[2],
                rd_hi_post: 0,
            });
        }
        let slot = match &mut witness.trace {
            WitnessTrace::Narrow(w) => &mut w.precompile_cycles,
            WitnessTrace::Wide(w) => &mut w.precompile_cycles,
        };
        *slot = Some(Arc::new(replay));
        let ids = [SourceId::Rs1Hi, SourceId::Rs2Hi, SourceId::RdPreHi];
        let native = NativeColumns::new(&witness, 3, &ids, &[]).unwrap();
        let gathers = ids.map(|source| SourceGather {
            source,
            omega: omega(true),
            value: F128::zero(),
        });
        let pointers = Pointers::sparse(vec![7, 2, 0, 7, 3, 1, 3], 8).unwrap();
        let columns = native.sources;
        let tables = GatherBatch::checked(&gathers, &columns, &[0, 1, 2], &pointers)
            .unwrap()
            .tables()
            .unwrap();
        for (field, gather) in gathers.iter().enumerate() {
            let column = SourceColumn {
                source: gather.source,
                values: dense.iter().map(|row| row[field]).collect(),
            };
            assert_eq!(
                tables[field],
                gather_tables(gather, &column, &pointers).unwrap()
            );
            assert_eq!(columns[field].values.retained_bytes(), 0);
        }
    }

    #[test]
    fn gather_checks_source_bounds_only_in_supported_windows() {
        let column = SourceColumn {
            source: SourceId::Rs1Value,
            values: vec![1].into(),
        };
        let pointers = Pointers::sparse(vec![0, 3], 4).unwrap();
        let gather = |start| SourceGather {
            source: column.source,
            omega: Omega::tensors(vec![OmegaTensor::word_window(
                start,
                Vec::new(),
                &[F128::one(); WORD_BITS],
            )
            .unwrap()])
            .unwrap(),
            value: F128::zero(),
        };
        let tables = gather_tables(&gather(0), &column, &pointers).unwrap();
        assert_eq!(tables[0][1][0], F128::one());
        assert!(gather_tables(&gather(1), &column, &pointers).is_err());
    }

    const LOG_RECORDS: usize = 3;

    fn element(seed: u64) -> F128 {
        F128::from_raw(
            u128::from(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835) ^ 0x77,
        )
    }

    fn vertex(index: usize, length: usize) -> Vec<F128> {
        (0..length)
            .map(|bit| {
                if (index >> bit) & 1 == 1 {
                    F128::one()
                } else {
                    F128::zero()
                }
            })
            .collect()
    }

    /// Two window tensors, the second on the upper half of the records, on
    /// word rows when `word` and otherwise on the bit-zero selector.
    fn omega(word: bool) -> Omega {
        let term = |seed: u64, start: usize, width: usize| {
            let point = (0..width as u64).map(|k| element(seed + 1 + k)).collect();
            let bits = std::array::from_fn(|k| element(seed + 20 + k as u64));
            let tensor = if word {
                OmegaTensor::word_window(start, point, &bits)
            } else {
                OmegaTensor::scalar_window(start, point)
            };
            tensor.unwrap().scaled(element(seed))
        };
        Omega::tensors(vec![term(1, 0, LOG_RECORDS), term(40, 4, LOG_RECORDS - 1)]).unwrap()
    }

    /// `Σ_{i live} Σ_b ω(i, b) S(σ_i, b)` at the vertices, the gathered value.
    fn defining_sum(omega: &Omega, column: &SourceColumn, pointers: &[usize]) -> F128 {
        let mut sum = F128::zero();
        for (record, &cycle) in pointers.iter().enumerate() {
            let value = column.values[cycle];
            for bit in 0..1 << WORD_BITS {
                let set = match column.source.shape() {
                    SourceShape::Word => (value >> bit) & 1 == 1,
                    SourceShape::Scalar => value & 1 == 1,
                };
                if set {
                    sum += omega
                        .evaluate(&vertex(record, LOG_RECORDS), &vertex(bit, WORD_BITS))
                        .unwrap();
                }
            }
        }
        sum
    }

    /// The gather tables sum to the defining sum over the word bits, and the
    /// pushed weights carry the same claim onto the cycles at `r_bit`, for
    /// words and for a scalar source on the bit-zero selector, with records
    /// sharing a cycle and dead records left out.
    #[test]
    fn gathers_and_pushes_preserve_the_defining_sum() {
        let cycles = vec![3, 1, 3, 7, 0, 3];
        let pointers = Pointers::new(cycles.clone(), 8).unwrap();
        let r_bit = (0..WORD_BITS as u64)
            .map(|k| element(90 + k))
            .collect::<Vec<_>>();
        let words = SourceColumn {
            source: SourceId::Rs1Value,
            values: (0..8_u64)
                .map(|t| t.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55)
                .collect(),
        };
        let scalars = SourceColumn {
            source: SourceId::Branch,
            values: vec![1, 0, 0, 1, 0, 1, 1, 0].into(),
        };
        for (column, omega) in [(words, omega(true)), (scalars, omega(false))] {
            let value = defining_sum(&omega, &column, &cycles);
            let gather = SourceGather {
                source: column.source,
                omega: omega.clone(),
                value,
            };
            let gathered = gather_tables(&gather, &column, &pointers)
                .unwrap()
                .iter()
                .map(|[bits, sums]| bits.iter().zip(sums).map(|(&b, &u)| b * u).sum::<F128>())
                .sum::<F128>();
            assert_eq!(gathered, value);

            let weight = record_weights(&omega, LOG_RECORDS, &r_bit).unwrap();
            let pushed = pointers
                .push(&weight)
                .iter()
                .zip(column.lifted(&r_bit).unwrap())
                .map(|(&w, s)| w * s)
                .sum::<F128>();
            let recorded = cycles
                .iter()
                .enumerate()
                .map(|(record, &cycle)| {
                    omega
                        .evaluate(&vertex(record, LOG_RECORDS), &r_bit)
                        .unwrap()
                        * column.lifted(&r_bit).unwrap()[cycle]
                })
                .sum::<F128>();
            assert_eq!(pushed, recorded);
        }
    }

    #[test]
    fn compact_gathers_and_pushes_match_explicit_source_tables_with_padding() {
        const START: usize = 8;
        const LOW_RECORDS: usize = 4;
        const LOG_RECORDS: usize = 5;
        let cycles: Vec<_> = (0..14).map(|record| (3 * record + 1) % 8).collect();
        let pointers = Pointers::new(cycles.clone(), 8).unwrap();
        let r_bit: Vec<_> = (0..WORD_BITS)
            .map(|bit| element(700 + bit as u64))
            .collect();
        let bit_eq = equality_table(&r_bit).unwrap();
        let high_point = vec![element(501)];
        let high_eq = equality_table(&high_point).unwrap();
        for (source, bits) in [
            (SourceId::Rs1Value, TableBits::Word),
            (SourceId::ShouldBranch, TableBits::Scalar),
        ] {
            let table: Vec<_> = (0..LOW_RECORDS * bits.width())
                .map(|entry| element(600 + entry as u64))
                .collect();
            let mut tensor =
                OmegaTensor::new(START, high_point.clone(), bits, table.clone()).unwrap();
            let coefficient = element(777);
            tensor.coefficient = coefficient;
            let omega = Omega::tensors(vec![tensor]).unwrap();
            let column = SourceColumn {
                source,
                values: (0..8_u64)
                    .map(|cycle| match bits {
                        TableBits::Word => cycle.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55,
                        TableBits::Scalar => cycle % 2,
                    })
                    .collect(),
            };
            let mut expected_gather = F128::zero();
            let mut expected_push = F128::zero();
            let mut expected_weights = vec![F128::zero(); 1 << LOG_RECORDS];
            for local in 0..LOW_RECORDS * high_eq.len() {
                let record = START + local;
                let mut weight = F128::zero();
                for bit in 0..bits.width() {
                    let public = coefficient
                        * table[bit + bits.width() * (local % LOW_RECORDS)]
                        * high_eq[local / LOW_RECORDS];
                    weight += public * bit_eq[bit];
                    if let Some(&cycle) = cycles.get(record) {
                        let value = column.values[cycle];
                        if (value >> bit) & 1 == 1 {
                            expected_gather += public;
                        }
                    }
                }
                expected_weights[record] = weight;
                if let Some(&cycle) = cycles.get(record) {
                    let value = column.values[cycle];
                    let source_value = match bits {
                        TableBits::Word => (0..1 << WORD_BITS)
                            .filter(|&bit| (value >> bit) & 1 == 1)
                            .map(|bit| bit_eq[bit])
                            .sum::<F128>(),
                        TableBits::Scalar => F128::from_raw(u128::from(value & 1)),
                    };
                    expected_push += weight * source_value;
                }
            }
            assert_eq!(
                record_weights(&omega, LOG_RECORDS, &r_bit).unwrap(),
                expected_weights
            );
            let gather = SourceGather {
                source,
                omega: omega.clone(),
                value: expected_gather,
            };
            let tables = gather_tables(&gather, &column, &pointers).unwrap();
            let actual_gather = tables
                .iter()
                .map(|[bits, values]| {
                    bits.iter()
                        .zip(values)
                        .map(|(&bit, &value)| bit * value)
                        .sum::<F128>()
                })
                .sum::<F128>();
            assert_eq!(actual_gather, expected_gather);
            let pushed = pointers.push(&record_weights(&omega, LOG_RECORDS, &r_bit).unwrap());
            let actual_push = pushed
                .iter()
                .zip(column.lifted(&r_bit).unwrap())
                .map(|(&weight, value)| weight * value)
                .sum::<F128>();
            assert_eq!(actual_push, expected_push);
            let mut wrong = column.clone();
            wrong.source = match bits {
                TableBits::Word => SourceId::ShouldBranch,
                TableBits::Scalar => SourceId::Rs1Value,
            };
            let wrong_gather = SourceGather {
                source: wrong.source,
                omega,
                value: expected_gather,
            };
            assert!(gather_tables(&wrong_gather, &wrong, &pointers).is_err());
        }
    }

    #[test]
    fn supplied_sparse_column_mutation_reaches_cycle_sources() {
        let mut column = ColumnValues::sparse(4, vec![(1, 1)]);
        column[3] = 1;
        assert_eq!(
            (0..4).map(|cycle| column.word(cycle)).collect::<Vec<_>>(),
            vec![0, 1, 0, 1]
        );
        assert!(column.sparse_entries().is_none());
    }

    #[test]
    fn folded_cycle_weights_keep_the_individual_endpoint_reads() {
        let first = Pointers::new(vec![3, 1, 3], 8).unwrap();
        let second = Pointers::sparse(vec![1, 7], 8).unwrap();
        let weights_a = vec![element(1), element(2), element(3), element(99)];
        let weights_b = vec![element(4), element(5)];
        let alpha = element(20);
        let beta = element(21);
        use binary_jolt_kernels::router::cycle::SparseCycleColumn;
        let mut entries = first.contributions(&weights_a, alpha).unwrap();
        entries.extend(second.contributions(&weights_b, beta).unwrap());
        let mut folded = SparseCycleColumn::new(3, entries).unwrap();
        let point = vec![element(31), element(32), element(33)];
        let equality = TensorEqTable::new(&PointRef::low_to_high(&point));
        let expected = |cycles: &[usize], weights: &[F128]| {
            cycles
                .iter()
                .zip(weights)
                .map(|(&cycle, &weight)| weight * eq_index(&point, cycle).unwrap())
                .sum::<F128>()
        };
        let pushed_sparse = second.push(&weights_b);
        assert_eq!(pushed_sparse[1], weights_b[0]);
        assert_eq!(pushed_sparse[7], weights_b[1]);
        assert!(Pointers::sparse(vec![8], 8).is_err());
        let a = expected(&[3, 1, 3], &weights_a);
        let b = expected(&[1, 7], &weights_b);
        assert_eq!(
            first
                .read(weights_a)
                .unwrap()
                .evaluate_tensor(&equality)
                .unwrap(),
            a
        );
        assert_eq!(
            second
                .read(weights_b)
                .unwrap()
                .evaluate_tensor(&equality)
                .unwrap(),
            b
        );
        for &challenge in &point {
            folded.bind(challenge).unwrap();
        }
        assert_eq!(folded.value().unwrap(), alpha * a + beta * b);
        assert!(first.read(vec![F128::zero(); 2]).is_err());
        assert!(first.contributions(&[], alpha).is_err());
    }
}
