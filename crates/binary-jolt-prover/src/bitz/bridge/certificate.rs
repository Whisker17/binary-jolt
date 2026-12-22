//! Tables for the canonical P7 certificate, read from the original committed rows.

use super::failure;
use super::sources::projection::cycle::Weights;
use crate::stages::hosted::device::CertificateFactor as CertificateTable;
use binary_jolt_arith::family::pointer::packed::RecordSpan;
use binary_jolt_arith::BitsRow;
use binary_jolt_verifier::bitz::bridge::certificate::PointerCertificate;
use binary_jolt_verifier::bitz::bridge::coverage::RecordReduction;
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::stages::link::record::ProductTerm;
use jolt_field::{Zero, F128};
use jolt_utils::unsafe_allocate_zero_vec;
use jolt_verifier::VerifierError;
use rayon::prelude::*;
use std::ops::Range;

/// Direct and mirrored digits, padding, then record weight. Trailing zero
/// indicators contribute only the read constants. Equality and liveness are
/// public factors.
pub(super) struct CertificateTables {
    pub tables: Vec<CertificateTable>,
    pub terms: Vec<ProductTerm>,
}

impl CertificateTables {
    pub fn new(reduction: &RecordReduction, rows: &[BitsRow]) -> Result<Self, VerifierError> {
        Self::from_pointer(
            reduction.certificate(),
            reduction.record_weight(),
            reduction.r_bit(),
            reduction.coverage_coefficient(),
            rows,
        )
    }

    pub(super) fn from_pointer(
        certificate: &PointerCertificate,
        weight: &Omega,
        bits: &[F128],
        coverage: F128,
        rows: &[BitsRow],
    ) -> Result<Self, VerifierError> {
        let plan = CertificatePlan::new(certificate, weight, bits, coverage)?;
        let committed = plan.spans.iter().map(|span| span.records().end).max();
        let committed = usize::try_from(committed.unwrap_or_default())
            .map_err(|_| failure("P7 committed ranks do not fit the record index"))?;
        // A present, entirely dead table still folds to one terminal value per read.
        let stored = plan.stored_records(rows, committed)?.max(1);
        let mut tables = plan
            .defaults
            .iter()
            .map(|&default| CertificateTable {
                values: unsafe_allocate_zero_vec(stored),
                default,
            })
            .collect::<Vec<_>>();
        let outputs = tables
            .iter_mut()
            .map(|table| table.values.as_mut_slice())
            .collect();
        // Leave several tiles per worker for uneven indicator densities.
        let per_job = stored.div_ceil(4 * rayon::current_num_threads());
        plan.accumulate(rows, 0, outputs, per_job.max(RECORD_CHUNK))?;
        Ok(Self {
            tables,
            terms: certificate.terms(),
        })
    }
}

const RECORD_CHUNK: usize = 1 << 10;

struct CertificatePlan<'a> {
    spans: &'a [RecordSpan],
    supports: Vec<Vec<(usize, F128)>>,
    /// Each table's value beyond its contributions: the read constants, then zero weight.
    defaults: Vec<F128>,
    weights: Weights<'a>,
    live: usize,
    coverage: F128,
}

fn indicator_supports(
    certificate: &PointerCertificate,
) -> Result<Vec<Vec<(usize, F128)>>, VerifierError> {
    let mut supports = Vec::new();
    let relation = certificate.relation();
    for (index, read) in relation.reads().enumerate() {
        let weights = relation.indicator_weights(read)?;
        supports.resize(weights.len(), Vec::new());
        for (support, &coefficient) in supports.iter_mut().zip(weights) {
            if !coefficient.is_zero() {
                support.push((index, coefficient));
            }
        }
    }
    Ok(supports)
}

impl<'a> CertificatePlan<'a> {
    fn new(
        certificate: &'a PointerCertificate,
        weight: &'a Omega,
        bits: &[F128],
        coverage: F128,
    ) -> Result<Self, VerifierError> {
        Ok(Self {
            spans: certificate.spans(),
            supports: indicator_supports(certificate)?,
            defaults: certificate
                .relation()
                .reads()
                .map(|read| read.constant())
                .chain(std::iter::once(F128::zero()))
                .collect(),
            weights: Weights::new(&[weight], certificate.tau().len(), bits)?,
            live: certificate.live(),
            coverage,
        })
    }

    fn stored_records(&self, rows: &[BitsRow], committed: usize) -> Result<usize, VerifierError> {
        // Keep honest padding implicit. A nonzero indicator must reach the
        // round check, even when its rank has zero record weight.
        let padding = committed.saturating_sub(self.live);
        let chunk = padding
            .div_ceil(rayon::current_num_threads())
            .max(RECORD_CHUNK);
        (0..padding.div_ceil(chunk))
            .into_par_iter()
            .map(|index| {
                let first = self.live + index * chunk;
                let last = first + (committed - first).min(chunk);
                let mut stored = self.live;
                self.scan_indicators(rows, first..last, |span, index, set| {
                    if let Some(bit) = set.checked_ilog2() {
                        let (record, _) = Self::split(span, index + u64::from(bit));
                        stored = stored.max(record + 1);
                    }
                    Ok(())
                })?;
                Ok(stored)
            })
            .try_reduce(|| self.live, |left, right| Ok(left.max(right)))
    }

    fn accumulate(
        &self,
        rows: &[BitsRow],
        first: usize,
        mut outputs: Vec<&mut [F128]>,
        per_job: usize,
    ) -> Result<(), VerifierError> {
        let records = outputs.first().map_or(0, |table| table.len());
        if records > per_job {
            let middle = records.div_ceil(RECORD_CHUNK) / 2 * RECORD_CHUNK;
            let mut left = Vec::with_capacity(outputs.len());
            let mut right = Vec::with_capacity(outputs.len());
            for output in outputs {
                let (low, high) = output.split_at_mut(middle);
                left.push(low);
                right.push(high);
            }
            let (left, right) = rayon::join(
                || self.accumulate(rows, first, left, per_job),
                || self.accumulate(rows, first + middle, right, per_job),
            );
            left?;
            return right;
        }
        let mut chunk = Vec::with_capacity(outputs.len());
        for offset in (0..records).step_by(RECORD_CHUNK) {
            let take = RECORD_CHUNK.min(records - offset);
            chunk.clear();
            for output in &mut outputs {
                chunk.push(
                    output
                        .split_off_mut(..take)
                        .ok_or_else(|| failure("P7 certificate chunk leaves its output"))?,
                );
            }
            self.fill(rows, first + offset, &mut chunk)?;
        }
        Ok(())
    }

    fn fill(
        &self,
        rows: &[BitsRow],
        first: usize,
        outputs: &mut [&mut [F128]],
    ) -> Result<(), VerifierError> {
        // Tables start zeroed; writing defaults per chunk touches each page once.
        for (output, default) in outputs.iter_mut().zip(&self.defaults) {
            if !default.is_zero() {
                output.fill(*default);
            }
        }
        let (weight, reads) = outputs
            .split_last_mut()
            .ok_or_else(|| failure("P7 certificate has no record weights"))?;
        let (weight, _) = weight.split_at_mut(self.live.saturating_sub(first).min(weight.len()));
        self.weights.fill(first, weight)?;
        for value in weight.iter_mut() {
            *value += self.coverage;
        }
        self.accumulate_indicators(rows, first, reads)
    }

    fn accumulate_indicators(
        &self,
        rows: &[BitsRow],
        first: usize,
        outputs: &mut [&mut [F128]],
    ) -> Result<(), VerifierError> {
        let records = outputs.first().map_or(0, |table| table.len());
        self.scan_indicators(rows, first..first + records, |span, index, mut set| {
            while set != 0 {
                let local = index + u64::from(set.trailing_zeros());
                let (record, offset) = Self::split(span, local);
                let record = record - first;
                let support = self
                    .supports
                    .get(offset)
                    .ok_or_else(|| failure("P7 indicator support is outside its block"))?;
                for &(read, coefficient) in support {
                    let target = outputs
                        .get_mut(read)
                        .and_then(|table| table.get_mut(record))
                        .ok_or_else(|| failure("P7 certificate output leaves its chunk"))?;
                    *target += coefficient;
                }
                set &= set - 1;
            }
            Ok(())
        })
    }

    /// The record and record-local indicator offset of span cell `local`.
    fn split(span: &RecordSpan, local: u64) -> (usize, usize) {
        (
            (span.first + (local >> span.log_width)) as usize,
            (span.offset + (local & ((1 << span.log_width) - 1))) as usize,
        )
    }

    /// Visits each span's cells of `records` a word run at a time.
    fn scan_indicators(
        &self,
        rows: &[BitsRow],
        records: Range<usize>,
        mut visit: impl FnMut(&RecordSpan, u64, u64) -> Result<(), VerifierError>,
    ) -> Result<(), VerifierError> {
        for span in self.spans {
            let ranks = span.records();
            let (first, last) = (
                ranks.start.max(records.start as u64),
                ranks.end.min(records.end as u64),
            );
            if first >= last {
                continue;
            }
            let mut index = (first - span.first) << span.log_width;
            let end = (last - span.first) << span.log_width;
            let columns = 1u64 << span.rect.log_columns;
            while index < end {
                let (column, row) = span.rect.cell(index);
                let shift = column % u64::BITS as usize;
                let take = (end - index)
                    .min(u64::from(u64::BITS) - shift as u64)
                    .min(columns - (index & (columns - 1)));
                let word = rows
                    .get(row as usize)
                    .and_then(|row| row.get(column / u64::BITS as usize))
                    .ok_or_else(|| failure("P7 indicator cell is outside the committed rows"))?;
                visit(
                    span,
                    index,
                    (word >> shift) & (u64::MAX >> (u64::from(u64::BITS) - take)),
                )?;
                index += take;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "tests inspect complete admitted certificate tables"
    )]

    use super::CertificateTables;
    use crate::bitz::bridge::coverage::advice_values;
    use binary_jolt_arith::integer::placement::RecordPlacement;
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_arith::{Addon, BitsRow, Configuration, Layout};
    use binary_jolt_verifier::bitz::bridge::coverage::{
        check_coverage, membership_phase, pointer_phase, RecordReduction, RegisteredCoverage,
    };
    use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
    use binary_jolt_verifier::stages::hosted::HostedMember;
    use binary_jolt_verifier::transcript::recorded_fixture;
    use jolt_field::{One, Zero, F128};
    use rayon::ThreadPoolBuilder;

    fn fixture(mul: u64, div: u64) -> (RecordPlacement, RecordReduction) {
        let layout =
            Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
        let counts = MOpcode::ALL.map(|opcode| match opcode {
            MOpcode::MUL => mul,
            MOpcode::DIV => div,
            _ => 0,
        });
        let placement = RecordPlacement::new(&layout, 12, &counts, &[]).unwrap();
        let reduction = reduction(&placement);
        (placement, reduction)
    }

    fn reduction(placement: &RecordPlacement) -> RecordReduction {
        let mut transcript = recorded_fixture(b"certificate-projection-tiles");
        let plan = PhaseTable::for_phases(membership_phase(placement)).unwrap();
        let mut membership = VectorProver::for_statement(plan.planned_phases());
        let registered =
            RegisteredCoverage::register(placement, &[], (&mut transcript, &mut membership))
                .unwrap();
        let mut vectors = VectorProver::for_statement(
            PhaseTable::for_phases(pointer_phase(placement, registered.gathers().len()))
                .unwrap()
                .planned_phases(),
        );
        let bound = check_coverage(
            placement,
            &[F128::zero()],
            (&advice_values(F128::zero()), None),
            &mut transcript,
        )
        .unwrap();
        let mut reductions = registered
            .prepare(
                &vec![F128::zero(); registered.gathers().len()],
                bound,
                &(17..23).map(F128::from_raw).collect::<Vec<_>>(),
                &(31..31 + u128::from(placement.log_t()))
                    .map(F128::from_raw)
                    .collect::<Vec<_>>(),
                (&mut transcript, &mut vectors),
            )
            .unwrap();
        reductions.pop().unwrap()
    }

    // keep: (b) one wide record keeps the word-only pointer instead of the all-wide one.
    #[test]
    fn wide_opcode_tiles_keep_the_word_only_certificate_tables() {
        let layout = Layout::new_with_configuration(20, 20, 0, Configuration::RV64I.with(Addon::M))
            .unwrap()
            .with_read_address_counts(12, 12)
            .unwrap();
        assert_eq!(layout.used_columns(), 137);
        let census = |wide| {
            MOpcode::ALL.map(|opcode| match opcode {
                MOpcode::MULW => 60 - wide,
                MOpcode::MUL => wide,
                _ => 0,
            })
        };
        for (wide, table_count) in [(0, 4), (1, 4), (60, 6)] {
            let placement = RecordPlacement::new(&layout, 6, &census(wide), &[]).unwrap();
            let rows = vec![BitsRow::default(); 64];
            let tables = CertificateTables::new(&reduction(&placement), &rows)
                .unwrap()
                .tables;
            assert_eq!(tables.len(), table_count);
            assert!(tables.iter().all(|table| table.values.len() == 60));
        }
    }

    // keep: (b) a mostly empty aggregate bucket stores only the live record prefix.
    #[test]
    fn certificate_tables_omit_the_long_default_suffix() {
        let (placement, reduction) = fixture(1024, 1);
        let rows = vec![BitsRow::default(); 1 << placement.geometry().log_rows()];
        let tables = CertificateTables::new(&reduction, &rows).unwrap().tables;
        assert_eq!(1 << reduction.shape().log_records(), 2048);
        assert_eq!(tables.len(), reduction.certificate().read_count() + 1);
        assert!(tables.iter().all(|table| table.values.len() == 1025));
    }

    // keep: (e) the record certificate rejects a set pointer bit in a bucket's dead padding.
    #[test]
    fn certificate_rejects_dead_bucket_padding() {
        let (ceiling, _) = fixture(4_096, 0);
        let counts = MOpcode::ALL.map(|op| if op == MOpcode::MUL { 2_049 } else { 0 });
        let placement = ceiling.with_live_counts(&counts).unwrap();
        let reduction = reduction(&placement);
        let dead_rank = 4_095;
        let (_, rects) = placement.record_rects().unwrap();
        let (column, row) = rects.cell(dead_rank, 0).unwrap();
        let mut rows = vec![BitsRow::default(); 1 << placement.geometry().log_rows()];
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let terminal = |rows: &[BitsRow]| {
            let tables = pool.install(|| CertificateTables::new(&reduction, rows).unwrap());
            let reads = tables
                .tables
                .iter()
                .take(reduction.certificate().read_count())
                .map(|table| {
                    table
                        .values
                        .get(dead_rank as usize)
                        .copied()
                        .unwrap_or(table.default)
                })
                .collect();
            reduction
                .member(reads)
                .unwrap()
                .expected_final_claim(&[F128::one(); 12])
                .unwrap()
        };
        assert!(terminal(&rows).is_zero());
        rows[row as usize][column / 64] |= 1 << (column % 64);
        assert!(!terminal(&rows).is_zero());
    }

    // keep: (c) compare packed spans to individual indicators across complete and partial tiles.
    #[test]
    fn certificate_tiles_read_committed_indicators_and_keep_dummy_weights() {
        for live in [3, 1023, 1024, 1025, 3073] {
            let (placement, reduction) = fixture(live, 0);
            let certificate = reduction.certificate();
            let (_, rects) = placement.record_rects().unwrap();
            let log_records = placement.log_records().unwrap();
            let rows = (0..1usize << placement.geometry().log_rows())
                .map(|row| {
                    std::array::from_fn(|word| {
                        (row as u64 + 1)
                            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                            .rotate_left(13 * word as u32)
                    })
                })
                .collect::<Vec<_>>();
            let result = CertificateTables::new(&reduction, &rows).unwrap();
            let reads = certificate.relation().reads().collect::<Vec<_>>();
            assert_eq!(result.tables.len(), reads.len() + 1);
            for record in 0..1usize << log_records {
                let at = |index: usize| {
                    let table = &result.tables[index];
                    table.values.get(record).copied().unwrap_or(table.default)
                };
                for (index, read) in reads.iter().enumerate() {
                    let mut expected = read.constant();
                    for (offset, &coefficient) in certificate
                        .relation()
                        .indicator_weights(read)
                        .unwrap()
                        .iter()
                        .enumerate()
                    {
                        if rects
                            .cell(record as u64, offset as u64)
                            .is_ok_and(|(column, row)| {
                                rows[row as usize][column / 64] >> (column % 64) & 1 != 0
                            })
                        {
                            expected += coefficient;
                        }
                    }
                    assert_eq!(at(index), expected);
                }
                let point = (0..log_records)
                    .map(|bit| F128::from_raw(((record >> bit) & 1) as u128))
                    .collect::<Vec<_>>();
                assert_eq!(at(reads.len()), reduction.weight(&point).unwrap());
            }
        }
    }
}
