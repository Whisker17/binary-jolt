use super::cpu::{CpuReductionTables, STREAMED_BINDS};
use super::map::Plan;
use super::packed::PackedG;
use super::tables::g_pass_digits;
use super::{
    column_sheets, ColumnMap, PendingReductionFinish, PendingReductionRound, ReductionEngine,
    ReductionError, ReductionFinish, ReductionLeg, ReductionRound,
};
use crate::column_pass::ColumnPassPlan;
use crate::error::BinaryJoltKernelError;
use crate::par::CycleChunks;
use crate::round::RoundError;
use crate::source::{CycleSource, ValidatedTrace};
use binary_jolt_arith::{BitsRow, SHEET_COLUMNS};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use std::error::Error as StdError;
use std::sync::Arc;

const ZERO: F128 = F128::from_raw(0);

/// Live grouped Bits maps: the r3 functionals and the r5 increment functional.
pub const BITS_LEGS: usize = 2;

/// The verifier's five functionals: variant, positions 0 and 1, branch,
/// and increment. The first four share one cycle point; increment uses the
/// other. `pos_zero` supplies the two omitted-zero corrections.
pub struct BitsReductionInputs<'a> {
    pub columns: usize,
    pub supports: &'a [Vec<(usize, F128)>; 5],
    pub coefficients: [F128; 5],
    pub claims: [F128; 5],
    pub pos_zero: [F128; 2],
    pub points: [Vec<F128>; BITS_LEGS],
}

/// Two combined numerical G weights and corrected claims. Sparse supports and
/// omitted-zero constants come from the relation; no layout formula is decoded here.
pub struct BitsReductionPlan {
    weights: [Vec<F128>; BITS_LEGS],
    points: [Vec<F128>; BITS_LEGS],
    claims: [F128; BITS_LEGS],
    cycles: usize,
    sheets: usize,
    rows: usize,
}

impl BitsReductionPlan {
    /// Validate all sparse indices, even for zero coefficients, and preserve
    /// both admitted sheet widths. Claims must be the defining input functionals.
    pub fn new(inputs: BitsReductionInputs<'_>) -> Result<Self, ReductionError> {
        let sheets = column_sheets(inputs.columns).ok_or(ReductionError::WeightLength {
            weight: 0,
            actual: inputs.columns,
        })?;
        let rounds = inputs.points[0].len();
        let cycles = CycleChunks::new(rounds, 0)?.len();
        if rounds == 0 {
            return Err(RoundError::EmptyPoint.into());
        }
        for (leg, point) in inputs.points.iter().enumerate() {
            if point.len() != rounds {
                return Err(ReductionError::LegPoint {
                    leg,
                    actual: point.len(),
                    expected: rounds,
                });
            }
        }
        let rows = cycles
            .checked_mul(sheets)
            .ok_or(ReductionError::PackedGeometry { cycles, sheets })?;
        let mut weights = std::array::from_fn(|_| vec![ZERO; inputs.columns]);
        let mut claims = [ZERO; BITS_LEGS];
        let mut corrected = inputs.claims;
        corrected[1] += inputs.pos_zero[0];
        corrected[2] += inputs.pos_zero[1];
        for (functional, ((support, coefficient), claim)) in inputs
            .supports
            .iter()
            .zip(inputs.coefficients)
            .zip(corrected)
            .enumerate()
        {
            let leg = usize::from(functional == 4);
            for &(column, weight) in support {
                let value = weights[leg]
                    .get_mut(column)
                    .ok_or(ReductionError::WeightColumn {
                        functional,
                        column,
                        columns: inputs.columns,
                    })?;
                *value += coefficient * weight;
            }
            claims[leg] += coefficient * claim;
        }
        Ok(Self {
            weights,
            points: inputs.points,
            claims,
            cycles,
            sheets,
            rows,
        })
    }

    pub fn points(&self) -> &[Vec<F128>; BITS_LEGS] {
        &self.points
    }

    pub fn weights(&self) -> &[Vec<F128>; BITS_LEGS] {
        &self.weights
    }
}

/// One terminal operation: bind the two G banks and extract every packed
/// column, sheet-major. A backend that retains both workspaces through batch
/// completion must charge their simultaneous live storage.
pub struct BitsFinish<'a> {
    point: &'a [F128],
    reduction: &'a ReductionFinish,
    equality: &'a ColumnPassPlan,
    sheets: usize,
}

impl BitsFinish<'_> {
    /// The complete low-first cycle bind point of this terminal request.
    pub fn point(&self) -> &[F128] {
        self.point
    }
    pub fn reduction(&self) -> &ReductionFinish {
        self.reduction
    }
    pub fn equality(&self) -> &ColumnPassPlan {
        self.equality
    }
    pub fn sheets(&self) -> usize {
        self.sheets
    }
}

/// Provisional numerical terminal reply; both scalar counts are checked before
/// any columns become observable through the engine.
pub struct BitsFinishValues {
    pub tables: Vec<F128>,
    pub columns: Vec<F128>,
}

/// Bits-specific numerical recipe around the shared reduction bookkeeping.
/// It records accepted binds once and publishes C only after the single terminal.
pub struct BitsReductionEngine {
    reduction: ReductionEngine,
    initial_claim: F128,
    point: Vec<F128>,
    cycles: usize,
    sheets: usize,
    columns: Option<Vec<F128>>,
}

impl BitsReductionEngine {
    pub fn new(plan: BitsReductionPlan) -> Result<Self, ReductionError> {
        let legs = plan
            .points
            .into_iter()
            .zip(plan.claims)
            .enumerate()
            .map(|(table, (point, claim))| ReductionLeg {
                table,
                point,
                coefficient: F128::from_raw(1),
                claim,
            })
            .collect();
        let reduction = ReductionEngine::new(BITS_LEGS, plan.cycles, legs)?;
        let point = Vec::with_capacity(reduction.num_rounds());
        Ok(Self {
            reduction,
            initial_claim: plan.claims.into_iter().sum(),
            point,
            cycles: plan.cycles,
            sheets: plan.sheets,
            columns: None,
        })
    }

    pub fn num_rounds(&self) -> usize {
        self.reduction.num_rounds()
    }

    pub fn prove_round<E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
        evaluate: impl FnOnce(&ReductionRound<'_>) -> Result<Vec<F128>, E>,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let pending = self.start_round(bind, round, previous_claim)?;
        let reply = evaluate(&pending.request()).map_err(SumcheckError::backend)?;
        pending.complete(reply)
    }

    pub fn start_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<PendingBitsRound<'_>, SumcheckError<F128>> {
        if round == 0 && previous_claim != self.initial_claim {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual: self.initial_claim,
            });
        }
        let reduction = self.reduction.start_round(bind, round, previous_claim)?;
        Ok(PendingBitsRound {
            reduction,
            point: &mut self.point,
            bind,
        })
    }

    /// A callback error or either malformed scalar count prevents publication
    /// and cannot be retried. Unsupported columns are still required in C.
    pub fn finish_rounds<E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: F128,
        evaluate: impl FnOnce(&BitsFinish<'_>) -> Result<BitsFinishValues, E>,
    ) -> Result<(), SumcheckError<F128>> {
        let pending = self.start_finish(bind)?;
        let values = evaluate(&pending.request()).map_err(SumcheckError::backend)?;
        pending.complete(values)
    }

    pub fn start_finish(
        &mut self,
        bind: F128,
    ) -> Result<PendingBitsFinish<'_>, SumcheckError<F128>> {
        let mut point = self.point.clone();
        point.push(bind);
        let equality =
            ColumnPassPlan::new(self.cycles, &point).map_err(BinaryJoltKernelError::from)?;
        let reduction = self.reduction.start_finish(bind)?;
        let request = reduction.request();
        Ok(PendingBitsFinish {
            reduction,
            request,
            point,
            equality,
            sheets: self.sheets,
            columns: &mut self.columns,
        })
    }

    pub fn columns(&self) -> Result<&[F128], ReductionError> {
        self.columns.as_deref().ok_or(ReductionError::Unfinished)
    }
}

/// Two-leg pending round with the shared reduction engine's failure semantics.
pub struct PendingBitsRound<'a> {
    reduction: PendingReductionRound<'a>,
    point: &'a mut Vec<F128>,
    bind: Option<F128>,
}
impl PendingBitsRound<'_> {
    pub fn request(&self) -> ReductionRound<'_> {
        self.reduction.request()
    }
    pub fn complete(self, reply: Vec<F128>) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let message = self.reduction.complete(reply)?;
        self.point.extend(self.bind);
        Ok(message)
    }
}

/// One provisional terminal operation, including all packed columns.
pub struct PendingBitsFinish<'a> {
    reduction: PendingReductionFinish<'a>,
    request: ReductionFinish,
    point: Vec<F128>,
    equality: ColumnPassPlan,
    sheets: usize,
    columns: &'a mut Option<Vec<F128>>,
}
impl PendingBitsFinish<'_> {
    pub fn request(&self) -> BitsFinish<'_> {
        BitsFinish {
            point: &self.point,
            reduction: &self.request,
            equality: &self.equality,
            sheets: self.sheets,
        }
    }
    pub fn complete(self, values: BitsFinishValues) -> Result<(), SumcheckError<F128>> {
        let expected = self.sheets * SHEET_COLUMNS;
        if values.columns.len() != expected {
            return Err(BinaryJoltKernelError::from(ReductionError::Reply {
                expected,
                actual: values.columns.len(),
            })
            .into());
        }
        self.reduction.complete(values.tables)?;
        *self.columns = Some(values.columns);
        Ok(())
    }
}

/// CPU table rounds and byte-bucket column arithmetic for the Bits recipe.
/// Packed rows must define the same two G tables supplied by the caller;
/// source shape is checked here; the verifier checks weighted consistency in its
/// final batched relation, not each table independently.
pub struct BitsReductionCore {
    engine: BitsReductionEngine,
    tables: CpuReductionTables,
    generated: Option<GeneratedTables>,
    bits: Arc<[BitsRow]>,
}

enum GeneratedTables {
    Initial(PackedG),
    Moments(PackedG, [(F128, F128); BITS_LEGS]),
    Materialize(PackedG, F128),
}

impl BitsReductionCore {
    pub fn new(
        tables: Vec<Vec<F128>>,
        plan: BitsReductionPlan,
        bits: Arc<[BitsRow]>,
    ) -> Result<Self, ReductionError> {
        if tables.len() != BITS_LEGS {
            return Err(ReductionError::TableCount {
                expected: BITS_LEGS,
                actual: tables.len(),
            });
        }
        let cycles = CpuReductionTables::check(&tables)?;
        if cycles != plan.cycles {
            return Err(ReductionError::TableLength {
                table: 0,
                actual: cycles,
                expected: Some(plan.cycles),
            });
        }
        let expected = plan.rows;
        if bits.len() != expected {
            return Err(ReductionError::PackedRows {
                expected,
                actual: bits.len(),
            });
        }
        let engine = BitsReductionEngine::new(plan)?;
        let tables = CpuReductionTables::new(tables, engine.num_rounds(), BITS_LEGS)?;
        Ok(Self {
            engine,
            tables,
            generated: None,
            bits,
        })
    }

    /// Retains `backing` and evaluates only the native rows required by `plan`.
    /// Additional rows may hold family segments and do not contribute columns.
    pub fn new_prefix(
        tables: Vec<Vec<F128>>,
        plan: BitsReductionPlan,
        backing: Arc<[BitsRow]>,
    ) -> Result<Self, ReductionError> {
        if tables.len() != BITS_LEGS {
            return Err(ReductionError::TableCount {
                expected: BITS_LEGS,
                actual: tables.len(),
            });
        }
        let cycles = CpuReductionTables::check(&tables)?;
        if cycles != plan.cycles {
            return Err(ReductionError::TableLength {
                table: 0,
                actual: cycles,
                expected: Some(plan.cycles),
            });
        }
        let expected = plan.rows;
        if backing.len() < expected {
            return Err(ReductionError::PackedRows {
                expected,
                actual: backing.len(),
            });
        }
        let engine = BitsReductionEngine::new(plan)?;
        let tables = CpuReductionTables::new(tables, engine.num_rounds(), BITS_LEGS)?;
        Ok(Self {
            engine,
            tables,
            generated: None,
            bits: backing,
        })
    }

    /// Checks the trace map, then streams the two messages from the packed
    /// rows. As with `new_prefix`, these must encode the same native columns.
    /// The third round writes the already twice-bound G tables directly.
    pub fn new_from_trace<S: CycleSource>(
        trace: Arc<ValidatedTrace<S>>,
        map: &[ColumnMap],
        plan: BitsReductionPlan,
        backing: Arc<[BitsRow]>,
        bit_rows: usize,
    ) -> Result<Self, ReductionError> {
        let cycles = trace.source().cycles();
        if cycles != plan.cycles {
            return Err(ReductionError::TableLength {
                table: 0,
                actual: cycles,
                expected: Some(plan.cycles),
            });
        }
        let actual = backing.len();
        if bit_rows > actual || actual < plan.rows || (bit_rows == actual && actual != plan.rows) {
            return Err(ReductionError::PackedRows {
                expected: plan.rows,
                actual,
            });
        }
        if cycles.ilog2() as usize <= STREAMED_BINDS {
            let tables = g_pass_digits(&trace, map, plan.weights())?;
            return Self::new_prefix(tables, plan, backing);
        }
        let _ = Plan::validate(trace.source().as_ref(), map, plan.weights())?;
        let source = PackedG::new(cycles, plan.weights());
        let engine = BitsReductionEngine::new(plan)?;
        let tables = CpuReductionTables::empty(cycles, engine.num_rounds(), BITS_LEGS)?;
        Ok(Self {
            engine,
            tables,
            generated: Some(GeneratedTables::Initial(source)),
            bits: backing,
        })
    }

    pub fn columns(&self) -> Result<&[F128], ReductionError> {
        self.engine.columns()
    }
}

impl ProveRounds<F128> for BitsReductionCore {
    fn num_rounds(&self) -> usize {
        self.engine.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.engine
            .prove_round(bind, round, previous_claim, |request| {
                match (self.generated.take(), request.bind()) {
                    (None, _) => self.tables.round(request),
                    (Some(GeneratedTables::Initial(source)), None) => {
                        let (sums, moments) =
                            CpuReductionTables::generate_bits_moments(request, &source, &self.bits);
                        self.generated = Some(GeneratedTables::Moments(source, moments));
                        Ok(sums)
                    }
                    (Some(GeneratedTables::Moments(source, moments)), Some(r0)) => {
                        self.generated = Some(GeneratedTables::Materialize(source, r0));
                        Ok(moments.into_iter().map(|(m1, m2)| m1 + r0 * m2).collect())
                    }
                    (Some(GeneratedTables::Materialize(source, r0)), Some(r1)) => Ok(self
                        .tables
                        .generate_bits(request, &source, &self.bits, r0, r1)),
                    _ => unreachable!("the engine checks bind presence before evaluation"),
                }
            })
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.engine.finish_rounds(bind, |request| {
            let tables = self.tables.finish(request.reduction());
            let bits = std::mem::take(&mut self.bits);
            let mut columns = Vec::with_capacity(request.sheets() * SHEET_COLUMNS);
            for sheet in bits
                .chunks_exact(request.equality().rows())
                .take(request.sheets())
            {
                columns.extend(
                    request
                        .equality()
                        .evaluate(sheet)
                        .map_err(BinaryJoltKernelError::from)?,
                );
            }
            Ok::<_, BinaryJoltKernelError>(BitsFinishValues { tables, columns })
        })
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests use checked small fixtures and literal expected columns"
)]
mod tests {
    use super::*;

    fn plan(sheets: usize) -> BitsReductionPlan {
        BitsReductionPlan::new(BitsReductionInputs {
            columns: sheets * SHEET_COLUMNS,
            supports: &std::array::from_fn(|_| Vec::new()),
            coefficients: [ZERO; 5],
            claims: [ZERO; 5],
            pos_zero: [ZERO; 2],
            points: [vec![F128::from_raw(3)], vec![F128::from_raw(5)]],
        })
        .unwrap()
    }

    fn tables() -> Vec<Vec<F128>> {
        vec![vec![ZERO; 2]; BITS_LEGS]
    }

    #[test]
    fn strict_constructor_rejects_oversized_backing() {
        assert!(matches!(
            BitsReductionCore::new(tables(), plan(1), vec![[0; 4]; 4].into()),
            Err(ReductionError::PackedRows {
                expected: 2,
                actual: 4,
            })
        ));
    }

    #[test]
    fn prefix_constructor_rejects_short_backing() {
        assert!(matches!(
            BitsReductionCore::new_prefix(tables(), plan(1), vec![[0; 4]; 1].into()),
            Err(ReductionError::PackedRows {
                expected: 2,
                actual: 1,
            })
        ));
    }

    #[test]
    fn prefix_constructor_retains_backing_identity() {
        let backing: Arc<[BitsRow]> = vec![[0; 4]; 4].into();
        let core = BitsReductionCore::new_prefix(tables(), plan(1), Arc::clone(&backing)).unwrap();
        assert!(Arc::ptr_eq(&backing, &core.bits));
        assert_eq!(Arc::strong_count(&backing), 2);
        drop(core);
        assert_eq!(Arc::strong_count(&backing), 1);
    }

    #[test]
    fn prefix_terminal_ignores_nonzero_suffix() {
        for sheets in [1, 2] {
            let mut rows: Vec<BitsRow> = (0..2 * sheets).map(|row| [1 << row, 0, 0, 0]).collect();
            rows.extend([[u64::MAX; 4]; 3]);
            let backing: Arc<[BitsRow]> = rows.into();
            let mut core =
                BitsReductionCore::new_prefix(tables(), plan(sheets), Arc::clone(&backing))
                    .unwrap();
            let _ = core.prove_round(None, 0, ZERO).unwrap();
            let bind = F128::from_raw(7);
            core.finish_rounds(bind).unwrap();
            let mut expected = vec![ZERO; sheets * SHEET_COLUMNS];
            for sheet in 0..sheets {
                expected[sheet * SHEET_COLUMNS + 2 * sheet] = F128::from_raw(1) + bind;
                expected[sheet * SHEET_COLUMNS + 2 * sheet + 1] = bind;
            }
            assert_eq!(core.columns().unwrap(), expected);
            assert_eq!(Arc::strong_count(&backing), 1);
        }
    }

    // keep: (c) both packed maps agree with bit selection across a sheet boundary.
    #[test]
    fn packed_tile_spans_two_sheets() {
        let weights: [Vec<F128>; BITS_LEGS] = std::array::from_fn(|leg| {
            (0..2 * SHEET_COLUMNS)
                .map(|i| F128::from_raw(((i + 1) as u128).pow(3 + leg as u32)))
                .collect()
        });
        let rows: Vec<BitsRow> = (0..16)
            .map(|i| std::array::from_fn(|j| (0x0123_4567_89ab_cdef_u64).rotate_left(i + j as u32)))
            .collect();
        let mut tile = [[F128::from_raw(1); 256]; BITS_LEGS];
        for active in [[true, true], [true, false], [false, true], [false, false]] {
            let mut weights = weights.clone();
            for (leg, live) in weights.iter_mut().zip(active) {
                if !live {
                    leg[..64].fill(ZERO);
                }
            }
            PackedG::new(8, &weights).tile(&rows, 3, 5, &mut tile);
            for (column, weights) in tile.iter().zip(weights) {
                for (cycle, &value) in (3..8).zip(column) {
                    let expected: F128 = weights
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &w)| {
                            let word = rows[cycle + 8 * (i / SHEET_COLUMNS)][(i / 64) % 4];
                            (word >> (i % 64) & 1 != 0).then_some(w)
                        })
                        .sum();
                    assert_eq!(value, expected);
                }
            }
        }
    }

    // keep: (c) streamed R0+R1 symbolic moments and R2 fused materialization match dense g_pass_digits across all rounds
    #[test]
    fn streamed_moments_match_dense_reduction_across_all_rounds() {
        use crate::round::eq::eq_table;
        use crate::source::{CycleSource, ValidatedTrace};

        struct DummySource {
            words: Vec<[u64; 2]>,
        }
        impl CycleSource for DummySource {
            fn cycles(&self) -> usize {
                self.words.len()
            }
            fn bytecode_rows(&self) -> usize {
                1
            }
            fn trace_words(&self) -> usize {
                2
            }
            fn bytecode_words(&self) -> usize {
                0
            }
            fn trace_word(&self, word: usize, cycle: usize) -> u64 {
                self.words[cycle][word]
            }
            fn bytecode_word(&self, _: usize, _: usize) -> u64 {
                0
            }
            fn bytecode_index(&self, _: usize) -> usize {
                0
            }
            fn digit_columns(&self) -> usize {
                0
            }
            fn bits(&self, _: usize) -> usize {
                0
            }
            fn by_row(&self, _: usize) -> bool {
                false
            }
            fn digit(&self, _: usize, _: usize) -> Option<usize> {
                None
            }
            fn row_digit(&self, _: usize, _: usize) -> Option<usize> {
                None
            }
        }

        let eval = |table: &[F128], point: &[F128]| -> F128 {
            eq_table(point, None)
                .iter()
                .zip(table)
                .map(|(&w, &v)| w * v)
                .sum()
        };
        let log_t = 5;
        let cycles = 1 << log_t;
        let words: Vec<[u64; 2]> = (0..cycles)
            .map(|c| {
                let x = (c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                [x ^ (x >> 17), x.rotate_left(23)]
            })
            .collect();
        let rows: Arc<[BitsRow]> = words.iter().map(|&[a, b]| [a, b, 0, 0]).collect();
        let trace = Arc::new(ValidatedTrace::new(Arc::new(DummySource { words })).unwrap());
        let map = [
            ColumnMap::Word {
                start: 0,
                trace_word: 0,
            },
            ColumnMap::Word {
                start: 64,
                trace_word: 1,
            },
        ];
        let supports = [
            vec![(0, F128::from_raw(11)), (17, F128::from_raw(29))],
            vec![(64, F128::from_raw(37))],
            vec![(79, F128::from_raw(41))],
            vec![(127, F128::from_raw(53))],
            vec![(5, F128::from_raw(61)), (99, F128::from_raw(71))],
        ];
        let points = [
            vec![
                F128::from_raw(0),
                F128::from_raw(1),
                F128::from_raw(13),
                F128::from_raw(19),
                F128::from_raw(23),
            ],
            vec![
                F128::from_raw(31),
                F128::from_raw(0),
                F128::from_raw(43),
                F128::from_raw(47),
                F128::from_raw(59),
            ],
        ];
        let dummy_plan = BitsReductionPlan::new(BitsReductionInputs {
            columns: SHEET_COLUMNS,
            supports: &supports,
            coefficients: [F128::from_raw(1); 5],
            claims: [ZERO; 5],
            pos_zero: [ZERO; 2],
            points: points.clone(),
        })
        .unwrap();
        let dense_tables = g_pass_digits(&trace, &map, dummy_plan.weights()).unwrap();
        let claims = [
            eval(&dense_tables[0], &points[0]),
            ZERO,
            ZERO,
            ZERO,
            eval(&dense_tables[1], &points[1]),
        ];
        let make_plan = || {
            BitsReductionPlan::new(BitsReductionInputs {
                columns: SHEET_COLUMNS,
                supports: &supports,
                coefficients: [F128::from_raw(1); 5],
                claims,
                pos_zero: [ZERO; 2],
                points: points.clone(),
            })
            .unwrap()
        };
        let mut dense =
            BitsReductionCore::new(dense_tables, make_plan(), Arc::clone(&rows)).unwrap();
        let mut streamed = BitsReductionCore::new_from_trace(
            trace,
            &map,
            make_plan(),
            Arc::clone(&rows),
            rows.len(),
        )
        .unwrap();
        let challenges = [7, 1, 0, 89, 101].map(F128::from_raw);
        let mut claim = claims[0] + claims[4];
        for (round, &r) in challenges.iter().enumerate() {
            let bind = round.checked_sub(1).map(|i| challenges[i]);
            let expected = dense.prove_round(bind, round, claim).unwrap();
            let actual = streamed.prove_round(bind, round, claim).unwrap();
            assert_eq!(actual, expected, "round {round}");
            claim = expected.evaluate(r);
        }
        dense.finish_rounds(challenges[log_t - 1]).unwrap();
        streamed.finish_rounds(challenges[log_t - 1]).unwrap();
        assert_eq!(streamed.columns().unwrap(), dense.columns().unwrap());
    }
}
