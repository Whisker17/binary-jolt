mod affine_bridge;
mod rounds;
use super::engine::QueryWitness;
use super::schedule::{BridgeDraws, Nonce, WindowKind};
use super::static_open::StaticBridge;
use super::*;
use crate::backend::{AffineLevelInput, LevelZeroFold};
use crate::levels::{JoinTail, JoinedLevels, LevelEncode, LevelInduction, LevelSamples};
use crate::query::QueryReadback;
use crate::rounds::{AffineLevel, AffineResponse, ScalarLevel};
use affine_bridge::{FirstAffine, OverflowCarry, FUSED_AFFINE_MIN_ROWS};
use binary_jolt_transcript::schedule::{ProducerInputs, RunRecords, ValueRange};
use binary_jolt_verifier::whir::{challenge::project_positions, join::EntranceProof};

pub(super) struct Source<'a> {
    pub(super) context: OracleContext,
    pub(super) suite: HashSuite,
    pub(super) oracle: Current<'a>,
    pub(super) bridge: Bridge<'a>,
}

pub(super) enum Bridge<'a> {
    Trace {
        rows: OpeningRows<'a>,
        point: Vec<F128>,
        samples: Vec<F128>,
    },
    Static(StaticBridge<'a>),
    Snapshot {
        rows: OpeningRows<'a>,
        points: [Vec<F128>; 2],
        samples: Vec<F128>,
    },
}

enum Fold<'a> {
    First(FirstRound, OpeningRows<'a>),
    FirstAffine(FirstAffine, OpeningRows<'a>),
    Scalar(ScalarLevel<F128>),
    Affine(AffineLevel<F128>),
    Pending(AffineLevelInput),
    Closing,
    /// Rounds on the backend's rows, with the rounds left.
    Backend(usize),
    Idle,
}

pub(super) enum OpeningRows<'a> {
    Shared(Arc<[[u64; 4]]>),
    Readback(Vec<[u64; 4]>),
    Borrowed(&'a [[u64; 4]]),
    /// The backend holds this many rows and folds level 0 from them.
    Backend(usize),
}

impl From<Arc<[[u64; 4]]>> for OpeningRows<'_> {
    fn from(rows: Arc<[[u64; 4]]>) -> Self {
        Self::Shared(rows)
    }
}

impl AsRef<[[u64; 4]]> for OpeningRows<'_> {
    fn as_ref(&self) -> &[[u64; 4]] {
        match self {
            Self::Shared(rows) => rows,
            Self::Readback(rows) => rows,
            Self::Borrowed(rows) => rows,
            Self::Backend(_) => &[],
        }
    }
}

/// What a backend that folds the trace's level 0 may keep after it.
pub(super) enum Kept<'j> {
    /// Every later level of the trace opening.
    Levels,
    StaticEntrance {
        entrance: usize,
        query_count: usize,
    },
    /// A committed join's trace levels through `entrance`, then its joined
    /// oracle and tail.
    Join {
        entrance: usize,
        query_count: usize,
        statics: &'j Level,
        tail: &'j Schedule,
    },
}

struct OpenedLevel {
    rounds: Vec<RoundRecord>,
    round_nonces: Vec<Option<u32>>,
    batch_nonce: Option<u32>,
    message: WhirLevelMessage,
    nonce: Option<u32>,
    witness: QueryWitness,
}

fn resolve_levels(
    levels: Vec<OpenedLevel>,
    replies: &mut [Option<QueryReadback>],
) -> Result<Vec<WhirLevelProof>, WhirError> {
    levels
        .into_iter()
        .map(|level| {
            let (leaves, digests) = level.witness.resolve(replies)?;
            Ok(WhirLevelProof {
                rounds: level.rounds,
                round_nonces: level.round_nonces,
                batch_nonce: level.batch_nonce,
                message: level.message,
                nonce: level.nonce,
                leaves,
                digests,
            })
        })
        .collect()
}

pub(super) struct Body<'a> {
    pub(super) context: OracleContext,
    suite: HashSuite,
    table: DomainTable,
    pub(super) numeric: Option<HostNumeric>,
    pub(super) oracle: Option<Current<'a>>,
    fold: Fold<'a>,
    record: Option<RoundRecord>,
    level: usize,
    rounds: Vec<RoundRecord>,
    nonces: Vec<Option<u32>>,
    bridge_nonce: Option<u32>,
    batch_nonce: Option<u32>,
    overflow: Vec<F128>,
    carry_overflow: Option<OverflowCarry>,
    next_oracle: Option<Oracle<'a>>,
    values: Vec<F128>,
    points: Vec<F128>,
    positions: Vec<usize>,
    levels: Vec<OpenedLevel>,
    closes: bool,
    closing_rounds: Vec<[F128; 2]>,
    closing_nonces: Vec<Option<u32>>,
    later_rounds: bool,
    kept: Option<KeptPrefix>,
    /// A kept level's encoded oracle: its root and binding.
    next_level: Option<([u8; 32], OracleBinding)>,
    batch_windows: bool,
}

#[derive(Clone, Copy)]
struct KeptPrefix {
    last_level: usize,
    entrance_queries: Option<usize>,
    keep_entrance: bool,
}

impl<'a> Body<'a> {
    pub(super) fn new(
        context: OracleContext,
        suite: HashSuite,
        oracle: Current<'a>,
        table: DomainTable,
    ) -> Self {
        Self {
            context,
            suite,
            table,
            oracle: Some(oracle),
            numeric: None,
            fold: Fold::Idle,
            record: None,
            level: 0,
            rounds: Vec::new(),
            nonces: Vec::new(),
            bridge_nonce: None,
            batch_nonce: None,
            overflow: Vec::new(),
            carry_overflow: None,
            next_oracle: None,
            values: Vec::new(),
            points: Vec::new(),
            positions: Vec::new(),
            levels: Vec::new(),
            closes: true,
            closing_rounds: Vec::new(),
            closing_nonces: Vec::new(),
            later_rounds: false,
            kept: None,
            next_level: None,
            batch_windows: false,
        }
    }

    pub(super) fn bridge<E>(
        source: Source<'a>,
        kept: Option<Kept<'_>>,
        batch_windows: bool,
        draws: BridgeDraws,
        inputs: Inputs<'_>,
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<Self, PcsExecutionError<E>> {
        let table = measure::run(observer, Phase::BridgeTables, || {
            opening_table(source.context.schedule())
        })?;
        let mut body = Self::new(source.context, source.suite, source.oracle, table);
        body.batch_windows = batch_windows;
        body.closes = matches!(kept, Some(Kept::Levels));
        body.bridge_nonce = nonce(inputs, draws.nonce)?;
        let challenges = bridge_challenges(inputs, draws)?;
        let [alpha, alpha_right, lambda] = challenges;
        let level = body.level()?;
        let affine = level.kind.fold_form() == FoldForm::Affine;
        let mu = body.context.schedule().mu();
        match source.bridge {
            Bridge::Trace {
                rows,
                point,
                samples,
            } => {
                if let OpeningRows::Backend(rows) = rows {
                    let gamma = sample_gamma(inputs, &samples, draws.gamma)?;
                    if level.k != 0 {
                        body.kept = body.plan_kept(kept, engine)?;
                    }
                    body.fold_backend(
                        (&point, alpha),
                        None,
                        (&samples, gamma),
                        rows,
                        engine,
                        observer,
                    )?;
                } else {
                    let weights = weights(inputs, &samples, draws.gamma, mu)?;
                    if level.k == 0 {
                        let rows = rows.as_ref();
                        let folded = zero_fold_bridge(
                            rows.try_into().map_err(|_| WhirError::Shape {
                                part: WhirPart::Rows,
                                expected: 2,
                                actual: rows.len(),
                            })?,
                            &point,
                            alpha,
                            &weights,
                        )?;
                        body.numeric = Some(HostNumeric::new(folded)?);
                        return Ok(body);
                    }
                    let tables = measure::run(observer, Phase::BridgeTables, || {
                        let _site = measure::site("bridge_tables", 0, None);
                        BridgeTables::new(&point, alpha)
                    })?;
                    if affine && rows.as_ref().len() >= FUSED_AFFINE_MIN_ROWS {
                        let (c, k) = (level.c, level.k);
                        let expected_len =
                            LevelFold::new(&body.table, body.context.schedule(), 0, 0)?.input_len();
                        let first = measure::run(observer, Phase::BridgeFirstPass, || {
                            let _site = measure::site("bridge_pass", 0, None);
                            FirstAffine::from_bridge(
                                tables,
                                rows.as_ref(),
                                &weights,
                                c,
                                k,
                                expected_len,
                            )
                        })?;
                        body.first_affine(first, rows, observer);
                    } else if affine {
                        let folded = measure::run(observer, Phase::BridgeFirstPass, || {
                            let _site = measure::site("bridge_pass", 0, None);
                            tables.dense(rows.as_ref(), &weights)
                        })?;
                        body.numeric = Some(HostNumeric::new(folded)?);
                    } else {
                        if !weights.is_empty() {
                            return Err(invalid(0).into());
                        }
                        let first = measure::run(observer, Phase::BridgeFirstPass, || {
                            let _site = measure::site("bridge_pass", 0, None);
                            tables.first_round(rows.as_ref())
                        })?;
                        body.first(first, rows, observer);
                    }
                }
            }
            Bridge::Static(statics) => {
                let (first, rows) = statics.first_round(challenges, observer)?;
                body.first(first, OpeningRows::Borrowed(rows), observer);
            }
            Bridge::Snapshot {
                rows,
                points: [left, right],
                samples,
            } => {
                if let OpeningRows::Backend(rows) = rows {
                    let gamma = sample_gamma(inputs, &samples, draws.gamma)?;
                    if level.k != 0 {
                        body.kept = body.plan_kept(kept, engine)?;
                    }
                    body.fold_backend(
                        (&left, alpha),
                        Some((&right, alpha_right, lambda)),
                        (&samples, gamma),
                        rows,
                        engine,
                        observer,
                    )?;
                    return Ok(body);
                }
                let weights = weights(inputs, &samples, draws.gamma, mu)?;
                let (left, right) =
                    bridge_tables(&left, &right, alpha, alpha_right, lambda, observer)?;
                if affine && level.k > 0 && rows.as_ref().len() >= FUSED_AFFINE_MIN_ROWS {
                    let (c, k) = (level.c, level.k);
                    let expected_len =
                        LevelFold::new(&body.table, body.context.schedule(), 0, 0)?.input_len();
                    let first = measure::run(observer, Phase::BridgeFirstPass, || {
                        FirstAffine::from_shared_bridges(
                            left,
                            right,
                            rows.as_ref(),
                            &weights,
                            c,
                            k,
                            expected_len,
                        )
                    })?;
                    body.first_affine(first, rows, observer);
                } else if affine {
                    let folded = measure::run(observer, Phase::BridgeFirstPass, || {
                        BridgeTables::dense_shared(left, right, rows.as_ref(), &weights)
                    })?;
                    body.numeric = Some(HostNumeric::new(folded)?);
                } else {
                    let first = measure::run(observer, Phase::BridgeFirstPass, || {
                        BridgeTables::first_round_shared(left, right, rows.as_ref())
                    })?;
                    body.first(first, rows, observer);
                }
            }
        }
        Ok(body)
    }

    /// The backend's level 0 after its last round, checked against the level.
    fn finish_backend<E>(
        &mut self,
        engine: &mut HostEngine<'a, E>,
    ) -> Result<(), PcsExecutionError<E>> {
        if self.keeps_level() {
            return self.finish_kept(engine);
        }
        let level = self.level()?;
        let request = LevelFold::new(&self.table, self.context.schedule(), self.level, level.k)?;
        let len = request.input_len();
        let schedule = self.context.schedule();
        if self.closes && self.level + 1 == schedule.levels().len() {
            if let Some(terminal) = engine.finish_terminal(schedule.res(), self.batch_windows)? {
                if terminal.message.len() != len || terminal.overflow.len() != level.overflow_len()
                {
                    return Err(invalid(self.level).into());
                }
                if let Some(record) = terminal.record {
                    self.record = Some(RoundRecord::Scalar(record));
                } else if self.batch_windows {
                    self.fold = Fold::Closing;
                } else {
                    return Err(invalid(self.level).into());
                }
                self.values = terminal.message;
                self.overflow = terminal.overflow;
                return Ok(());
            }
        }
        let folds = engine.finish_level_zero()?;
        for (part, expected, actual) in [
            (WhirPart::FinalValues, len, folds.message.len()),
            (WhirPart::LaneValues, len, folds.weight.len()),
            (
                WhirPart::Overflow,
                level.overflow_len(),
                folds.overflow.len(),
            ),
        ] {
            if actual != expected {
                return Err(WhirError::Shape {
                    part,
                    expected,
                    actual,
                }
                .into());
            }
        }
        self.numeric = Some(HostNumeric::new(FoldedBridge {
            message: folds.message,
            weight: folds.weight,
        })?);
        self.overflow = folds.overflow;
        Ok(())
    }

    pub(super) fn finish_folds<E>(
        &mut self,
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), PcsExecutionError<E>> {
        let level = self.level;
        if let Fold::Backend(remaining) = self.fold {
            if remaining != 0 {
                return Err(invalid(level).into());
            }
            self.fold = Fold::Idle;
            self.finish_backend(engine)?;
        }
        if self.numeric.is_none()
            && (self.keeps_level() || self.record.is_some() || self.pending_closing())
        {
            return self.end_folds(observer);
        }
        let numeric = self.numeric.as_mut().ok_or_else(|| invalid(level))?;
        let buffers = match std::mem::replace(&mut self.fold, Fold::Idle) {
            Fold::Scalar(fold) => fold.finish(&mut numeric.dense),
            Fold::Affine(fold) => {
                let (mut overflow, buffers) = fold.finish(&mut numeric.dense);
                if let Some(carry) = self.carry_overflow.take() {
                    overflow = carry.combine(overflow);
                }
                self.overflow = overflow;
                buffers
            }
            Fold::Idle => None,
            Fold::First(_, _)
            | Fold::FirstAffine(_, _)
            | Fold::Closing
            | Fold::Pending(_)
            | Fold::Backend(_) => return Err(invalid(level).into()),
        };
        if let Some(buffers) = buffers {
            numeric.keep(level, buffers);
        }
        self.end_folds(observer)
    }

    fn end_folds<E>(
        &mut self,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), PcsExecutionError<E>> {
        if std::mem::take(&mut self.later_rounds) {
            observer(Event::End(Phase::LaterRounds));
        }
        observer(Event::Released(ReleasePoint::LevelFold(self.level)));
        Ok(())
    }

    pub(super) fn encode<E>(
        &mut self,
        index: usize,
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), PcsExecutionError<E>> {
        let level = self
            .context
            .schedule()
            .levels()
            .get(index)
            .ok_or_else(|| invalid(index))?;
        let encoder = Encoder::new(&self.table, level.c, level.d, level.lanes()?)?
            .with_hash_suite(self.suite);
        if let Some(kept) = self.kept.filter(|_| self.numeric.is_none()) {
            let capacity = match kept.entrance_queries.filter(|_| index == kept.last_level) {
                Some(count) => LevelZeroQueryCapacity::selected(level, count)?,
                None => LevelZeroQueryCapacity::new(level)?,
            };
            let binding = OracleBinding::later(index, encoder.code_positions(), capacity);
            let request = LevelEncode::new(binding.clone(), index, encoder)?;
            let root = {
                let _site = measure::site("encode", index, None);
                engine.encode_level(request)?
            };
            self.next_level = Some((root, binding));
            observer(Event::Released(ReleasePoint::NextOracle(index)));
            return Ok(());
        }
        self.next_oracle = Some(
            self.numeric
                .as_mut()
                .ok_or_else(|| invalid(index))?
                .encode_next(encoder, index, observer)?,
        );
        observer(Event::Released(ReleasePoint::NextOracle(index)));
        Ok(())
    }

    pub(super) fn has_next_oracle(&self) -> bool {
        self.next_oracle.is_some() || self.next_level.is_some()
    }

    pub(super) fn root(&self) -> Result<[u8; 32], WhirError> {
        if let Some((root, _)) = &self.next_level {
            return Ok(*root);
        }
        self.next_oracle
            .as_ref()
            .map(|oracle| *oracle.tree.as_ref().root())
            .ok_or_else(|| invalid(self.level))
    }

    pub(super) fn samples<E>(
        &mut self,
        points: &[F128],
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), PcsExecutionError<E>> {
        self.points.clear();
        self.points.extend_from_slice(points);
        if self.numeric.is_none() && self.kept.is_some() {
            if points.len() != self.context.schedule().samples_after(self.level) {
                return Err(invalid(self.level).into());
            }
            if points.is_empty() {
                self.values.clear();
                return Ok(());
            }
            let request = LevelSamples::new(self.level + 1, points, self.level()?.c)?;
            let _site = measure::site("samples", self.level + 1, None);
            self.values = engine.level_samples(request)?;
            return Ok(());
        }
        let numeric = self.numeric.as_ref().ok_or_else(|| invalid(self.level))?;
        self.values = measure::run(observer, Phase::EqualityAndSamples, || {
            let _site = measure::site("samples", self.level + 1, None);
            numeric.samples(points)
        })?;
        Ok(())
    }

    pub(super) fn final_values(&mut self) -> Result<(), WhirError> {
        let _site = measure::site("final_values", self.level, None);
        if let Some(numeric) = &self.numeric {
            TailExport::new(self.context.schedule())?.check(&numeric.dense)?;
            self.values = numeric.dense.message.clone();
        } else if !self.pending_closing() && self.record.is_none()
            || self.values.len() != power(WhirPart::FinalValues, self.context.schedule().res())?
        {
            return Err(invalid(self.level));
        }
        Ok(())
    }

    pub(super) fn overflow(&self) -> &[F128] {
        &self.overflow
    }

    pub(super) fn query<E>(
        &mut self,
        words: &[F128],
        nonce: Option<u32>,
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), PcsExecutionError<E>> {
        let index = self.level;
        observer(Event::Start(Phase::Queries));
        let level = self
            .context
            .schedule()
            .levels()
            .get(index)
            .ok_or_else(|| invalid(index))?;
        let positions = {
            let _site = measure::site("query_plan", index, None);
            positions(level, words)?
        };
        let capacity = LevelZeroQueryCapacity::new(level)?;
        let oracle = self.oracle.take().ok_or_else(|| invalid(index))?;
        let QueriedOracle { witness, old } =
            engine.gather(oracle, self.suite, level, index, &positions, capacity)?;
        let overflow = std::mem::take(&mut self.overflow);
        let values = std::mem::take(&mut self.values);
        let message = if let Some((root, oracle_binding)) = self.next_level.take() {
            self.oracle = Some(Current::BackendOracle { oracle_binding });
            drop(old);
            self.positions = positions;
            WhirLevelMessage::Intermediate {
                root,
                overflow,
                values,
            }
        } else if let Some(next) = self.next_oracle.take() {
            let numeric = self.numeric.as_mut().ok_or_else(|| invalid(index))?;
            let root = *next.tree.as_ref().root();
            self.oracle = Some(Current::Host(next));
            if let Some(Oracle { values, tree }) = old {
                drop(tree);
                if index + 2 < self.context.schedule().levels().len() {
                    numeric.recycle_old(values);
                }
            }
            self.positions = positions;
            WhirLevelMessage::Intermediate {
                root,
                overflow,
                values,
            }
        } else {
            drop(old);
            if let Some(numeric) = &mut self.numeric {
                numeric.release_buffers();
            } else if !self.pending_closing() && self.record.is_none() {
                return Err(invalid(index).into());
            }
            WhirLevelMessage::Final { overflow, values }
        };
        self.levels.push(OpenedLevel {
            rounds: std::mem::take(&mut self.rounds),
            round_nonces: std::mem::take(&mut self.nonces),
            batch_nonce: self.batch_nonce.take(),
            message,
            nonce,
            witness,
        });
        observer(Event::End(Phase::Queries));
        observer(Event::Released(ReleasePoint::OldOracle(index)));
        Ok(())
    }

    pub(super) fn take_query(&mut self) -> Option<QueryWitness> {
        self.levels.pop().map(|opened| opened.witness)
    }

    pub(super) fn level(&self) -> Result<&Level, WhirError> {
        self.context
            .schedule()
            .levels()
            .get(self.level)
            .ok_or_else(|| invalid(self.level))
    }

    pub(super) fn authenticate<E>(
        &mut self,
        positions: Vec<usize>,
        count: usize,
        engine: &mut HostEngine<'a, E>,
    ) -> Result<PendingEntrance, PcsExecutionError<E>> {
        let index = self.level;
        let oracle = self.oracle.take().ok_or_else(|| invalid(index))?;
        let level = self.level()?;
        let capacity = LevelZeroQueryCapacity::selected(level, count)?;
        let QueriedOracle { witness, old } =
            engine.gather(oracle, self.suite, level, index, &positions, capacity)?;
        self.positions = positions;
        drop(old);
        Ok(PendingEntrance {
            levels: std::mem::take(&mut self.levels),
            witness,
            rounds: std::mem::take(&mut self.rounds),
            round_nonces: std::mem::take(&mut self.nonces),
            overflow: std::mem::take(&mut self.overflow),
            batch_nonce: self.batch_nonce.take(),
        })
    }

    pub(super) fn entrance_positions(&self) -> &[usize] {
        &self.positions
    }

    pub(super) fn bridge_nonce(&self) -> Option<u32> {
        self.bridge_nonce
    }

    pub(super) fn message(&self) -> &[F128] {
        &self.values
    }

    pub(super) fn proof(
        self,
        replies: &mut [Option<QueryReadback>],
    ) -> Result<WhirOpeningProof, WhirError> {
        Ok(WhirOpeningProof {
            parameters: self.context.parameters(),
            bridge_nonce: self.bridge_nonce,
            levels: resolve_levels(self.levels, replies)?,
            closing_rounds: self.closing_rounds,
            closing_nonces: self.closing_nonces,
        })
    }
}

pub(super) struct PendingEntrance {
    levels: Vec<OpenedLevel>,
    witness: QueryWitness,
    rounds: Vec<RoundRecord>,
    round_nonces: Vec<Option<u32>>,
    overflow: Vec<F128>,
    batch_nonce: Option<u32>,
}

impl PendingEntrance {
    pub(super) fn into_query(self) -> QueryWitness {
        self.witness
    }

    pub(super) fn resolve(
        self,
        replies: &mut [Option<QueryReadback>],
    ) -> Result<EntranceProof, WhirError> {
        let prefix = resolve_levels(self.levels, replies)?;
        let (leaves, digests) = self.witness.resolve(replies)?;
        Ok(EntranceProof {
            prefix,
            rounds: self.rounds,
            round_nonces: self.round_nonces,
            overflow: self.overflow,
            batch_nonce: self.batch_nonce,
            leaves,
            digests,
        })
    }
}

pub(super) fn bridge_tables(
    left: &[F128],
    right: &[F128],
    alpha: F128,
    alpha_right: F128,
    lambda: F128,
    observer: &mut impl FnMut(Event),
) -> Result<(BridgeTables, BridgeTables), WhirError> {
    measure::run(observer, Phase::BridgeTables, || {
        let _site = measure::site("bridge_tables", 0, None);
        Ok((
            BridgeTables::new(left, alpha)?,
            BridgeTables::new_scaled(right, alpha_right, lambda)?,
        ))
    })
}

pub(super) fn invalid(level: usize) -> WhirError {
    WhirError::InvalidSchedule { level }
}

#[derive(Clone, Copy)]
pub(super) struct Inputs<'a> {
    pub(super) draws: ProducerInputs<'a>,
    pub(super) nonce_base: usize,
}

pub(super) fn bridge_challenges(
    inputs: Inputs<'_>,
    draws: BridgeDraws,
) -> Result<[F128; 3], WhirError> {
    let alpha = value(inputs, draws.alpha)?;
    let (alpha_right, lambda) = if let Some((alpha, lambda)) = draws.other {
        (value(inputs, alpha)?, value(inputs, lambda)?)
    } else {
        (F128::zero(), F128::zero())
    };
    Ok([alpha, alpha_right, lambda])
}

pub(super) fn value(inputs: Inputs<'_>, slot: u32) -> Result<F128, WhirError> {
    inputs
        .draws
        .values
        .read_field(slot)
        .map_err(|_| WhirError::Transcript)
}

pub(super) fn values(inputs: Inputs<'_>, range: ValueRange) -> Result<&[F128], WhirError> {
    inputs
        .draws
        .values
        .read(range)
        .map_err(|_| WhirError::Transcript)
}

pub(super) fn nonce(inputs: Inputs<'_>, slot: Nonce) -> Result<Option<u32>, WhirError> {
    slot.map(|slot| {
        let slot = (slot as usize)
            .checked_sub(inputs.nonce_base)
            .ok_or(WhirError::Transcript)?;
        inputs
            .draws
            .recorded
            .nonces
            .get(slot)
            .copied()
            .flatten()
            .and_then(|nonce| u32::try_from(nonce).ok())
            .ok_or(WhirError::Transcript)
    })
    .transpose()
}

pub(super) fn weights(
    inputs: Inputs<'_>,
    points: &[F128],
    gamma: Option<u32>,
    dim: usize,
) -> Result<Vec<SampleWeight>, WhirError> {
    SampleWeight::batch(points, sample_gamma(inputs, points, gamma)?, dim)
}

fn sample_gamma(
    inputs: Inputs<'_>,
    points: &[F128],
    gamma: Option<u32>,
) -> Result<F128, WhirError> {
    match gamma {
        Some(gamma) => value(inputs, gamma),
        None if points.is_empty() => Ok(F128::zero()),
        None => Err(invalid(0)),
    }
}

pub(super) fn positions(level: &Level, words: &[F128]) -> Result<Vec<usize>, WhirError> {
    project_positions(level, words.iter().map(|word| word.to_raw() as u32))
}

mod resident;
