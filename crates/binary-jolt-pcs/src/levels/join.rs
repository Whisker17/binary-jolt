//! Requests of a committed join whose backend keeps the whole opening after
//! level 0's fold ([`LevelZeroQueries::keeps_joined_levels`]): the trace's
//! levels `1..=e` up to its entrance `e`, the joined oracle and every tail
//! level. PCS draws every challenge. A resident static prefix supplies its
//! binding in place of the host entrance vectors.
//!
//! [`LevelZeroQueries::keeps_joined_levels`]: crate::backend::LevelZeroQueries::keeps_joined_levels

use super::flat_bases;
use crate::backend::OracleBinding;
use crate::ntt::Encoder;
use crate::query::LevelZeroQueryCapacity;
use crate::sample::{SampleTables, SampleWeight};
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::fold::FoldForm;
use binary_jolt_verifier::whir::params::{Level, Schedule};
use jolt_field::F128;

/// The shapes a backend plans before level 0's fold of a joined opening.
pub struct JoinedLevels<'a> {
    trace: &'a Schedule,
    entrance: usize,
    capacity: LevelZeroQueryCapacity,
    static_log: usize,
    static_induction: (usize, usize),
    tail: &'a Schedule,
}

impl<'a> JoinedLevels<'a> {
    /// `None` unless every level the backend would fold after the trace's
    /// level 0 folds affinely with at least one round.
    pub fn new(
        trace: &'a Schedule,
        entrance: usize,
        query_count: usize,
        static_entrance: &Level,
        tail: &'a Schedule,
    ) -> Result<Option<Self>, WhirError> {
        Self::checked(trace, entrance, query_count, static_entrance, tail, false)
    }

    /// Plans a resident join including scalar rounds on either prefix or the tail.
    pub fn new_resident(
        trace: &'a Schedule,
        entrance: usize,
        query_count: usize,
        static_entrance: &Level,
        tail: &'a Schedule,
    ) -> Result<Option<Self>, WhirError> {
        Self::checked(trace, entrance, query_count, static_entrance, tail, true)
    }

    fn checked(
        trace: &'a Schedule,
        entrance: usize,
        query_count: usize,
        static_entrance: &Level,
        tail: &'a Schedule,
        scalar: bool,
    ) -> Result<Option<Self>, WhirError> {
        let entered = trace
            .levels()
            .get(entrance)
            .ok_or(WhirError::JoinFormatMismatch)?;
        let supported =
            |level: &Level| (scalar || level.kind.fold_form() == FoldForm::Affine) && level.k > 0;
        let kept = trace.levels()[1..=entrance]
            .iter()
            .chain(tail.levels())
            .all(supported);
        let static_capacity = LevelZeroQueryCapacity::selected(static_entrance, query_count)?;
        Ok(kept.then_some(Self {
            capacity: LevelZeroQueryCapacity::selected(entered, query_count)?,
            trace,
            entrance,
            static_log: static_entrance.c,
            static_induction: (static_entrance.d, static_capacity.queries()),
            tail,
        }))
    }

    /// The trace schedule the join enters.
    pub fn trace(&self) -> &Schedule {
        self.trace
    }

    /// `e`: the trace level whose folded message enters the join.
    pub fn entrance(&self) -> usize {
        self.entrance
    }

    /// The query bound of the entrance oracle at the join's common positions.
    pub fn entrance_capacity(&self) -> LevelZeroQueryCapacity {
        self.capacity
    }

    /// `log2` of the static entrance’s folded message.
    pub fn static_log(&self) -> usize {
        self.static_log
    }

    /// The static entrance's code log and maximum number of queried positions.
    pub fn static_induction(&self) -> (usize, usize) {
        self.static_induction
    }

    /// The tail schedule, whose level 0 folds the joined message.
    pub fn tail(&self) -> &Schedule {
        self.tail
    }
}

pub(crate) enum Entrance {
    Host(Vec<F128>),
    Resident(OracleBinding, usize),
}

impl Entrance {
    fn len(&self) -> usize {
        match self {
            Self::Host(values) => values.len(),
            Self::Resident(_, len) => *len,
        }
    }

    fn host(&self) -> &[F128] {
        match self {
            Self::Host(values) => values,
            Self::Resident(..) => &[],
        }
    }

    fn binding(&self) -> Option<&OracleBinding> {
        match self {
            Self::Host(_) => None,
            Self::Resident(binding, _) => Some(binding),
        }
    }
}

/// The joined oracle: value `2z` of its message is the held trace entrance
/// message's value `z`, value `2z + 1` is [`Self::statics`]'s, and every
/// value past either is zero. The backend encodes it with
/// [`Self::encoder`], builds the tree and returns the root; the tail's
/// level-0 queries then name [`Self::oracle_binding`]. Not `Clone`.
pub struct JoinEncode<'a> {
    oracle_binding: OracleBinding,
    encoder: Encoder<'a>,
    bases: Vec<F128>,
    statics: Entrance,
}

impl<'a> JoinEncode<'a> {
    pub(crate) fn new(
        level: &Level,
        encoder: Encoder<'a>,
        statics: Entrance,
    ) -> Result<Self, WhirError> {
        let half = encoder.message_len() / 2;
        if !statics.len().is_power_of_two() || statics.len() > half {
            return Err(WhirError::JoinFormatMismatch);
        }
        Ok(Self {
            oracle_binding: OracleBinding::later(
                0,
                encoder.code_positions(),
                LevelZeroQueryCapacity::new(level)?,
            ),
            bases: flat_bases(&encoder)?,
            encoder,
            statics,
        })
    }

    pub fn oracle_binding(&self) -> &OracleBinding {
        &self.oracle_binding
    }

    /// The tail's level-0 encoder: `2^c` message positions of `lanes` lanes.
    pub fn encoder(&self) -> &Encoder<'a> {
        &self.encoder
    }

    /// The encoder's [`Encoder::layer_bases`], flattened layer by layer.
    pub fn bases(&self) -> &[F128] {
        &self.bases
    }

    /// The static entrance's folded message.
    pub fn statics(&self) -> &[F128] {
        self.statics.host()
    }

    pub fn static_binding(&self) -> Option<&OracleBinding> {
        self.statics.binding()
    }
}

/// A join source's sparse transpose over a one-lane encoding domain.
pub struct JoinInduction {
    scale: F128,
    positions: Vec<u64>,
    coefficients: Vec<F128>,
    code_log: usize,
    message_log: usize,
    bases: Vec<F128>,
}

impl JoinInduction {
    pub(crate) fn new(
        (encoder, positions, coefficients): (Encoder<'_>, Vec<u64>, Vec<F128>),
    ) -> Result<Self, WhirError> {
        if encoder.lanes() != 1 || positions.len() != coefficients.len() {
            return Err(WhirError::JoinFormatMismatch);
        }
        Ok(Self {
            scale: F128::from_raw(1),
            bases: flat_bases(&encoder)?,
            code_log: encoder.code_log(),
            message_log: encoder.message_log(),
            positions,
            coefficients,
        })
    }

    pub(crate) fn scaled(mut self, scale: F128) -> Self {
        self.scale = scale;
        self
    }

    pub fn scale(&self) -> F128 {
        self.scale
    }

    /// The source entrance's sorted, distinct query positions.
    pub fn positions(&self) -> &[u64] {
        &self.positions
    }

    /// One coefficient per position, continuing the join's `λ` powers.
    pub fn coefficients(&self) -> &[F128] {
        &self.coefficients
    }

    /// `log2` of the source's one-lane transpose domain.
    pub fn code_log(&self) -> usize {
        self.code_log
    }

    /// `log2` of the source's folded entrance weight.
    pub fn message_log(&self) -> usize {
        self.message_log
    }

    /// The source's one-lane [`Encoder::layer_bases`], flattened.
    pub fn bases(&self) -> &[F128] {
        &self.bases
    }
}

/// The joined weight and the start of the tail's level zero. The backend
/// induces each requested source, interleaves the weights, adds the sample
/// weights, and returns the first affine record.
pub struct JoinTail {
    trace: JoinInduction,
    static_induction: Option<JoinInduction>,
    statics: Entrance,
    samples: SampleTables,
    rounds: usize,
    fold_log: usize,
}

impl JoinTail {
    pub(crate) fn new(
        trace: JoinInduction,
        statics: Entrance,
        static_induction: Option<JoinInduction>,
        samples: &[SampleWeight],
        level: &Level,
    ) -> Result<Self, WhirError> {
        let samples = SampleTables::new(samples)?;
        let joined =
            1_usize
                .checked_shl((level.c + level.k) as u32)
                .ok_or(WhirError::LengthOverflow {
                    part: WhirPart::FinalValues,
                })?;
        if level.k == 0
            || trace.message_log >= level.c + level.k
            || 2 * statics.len() > joined
            || static_induction
                .as_ref()
                .is_some_and(|induced| statics.len() != 1 << induced.message_log)
            || (!samples.is_empty() && samples.len() != joined)
        {
            return Err(WhirError::JoinFormatMismatch);
        }
        Ok(Self {
            trace,
            static_induction,
            statics,
            samples,
            rounds: level.k,
            fold_log: level.c,
        })
    }

    pub fn positions(&self) -> &[u64] {
        self.trace.positions()
    }

    pub fn coefficients(&self) -> &[F128] {
        self.trace.coefficients()
    }

    pub fn code_log(&self) -> usize {
        self.trace.code_log()
    }

    pub fn message_log(&self) -> usize {
        self.trace.message_log()
    }

    pub fn bases(&self) -> &[F128] {
        self.trace.bases()
    }

    /// The static entrance's remaining induction, if the backend requested it.
    pub fn static_induction(&self) -> Option<&JoinInduction> {
        self.static_induction.as_ref()
    }

    /// The scaled static weight, including its query source when
    /// [`Self::static_induction`] is absent.
    pub fn statics(&self) -> &[F128] {
        self.statics.host()
    }

    pub fn static_binding(&self) -> Option<&OracleBinding> {
        self.statics.binding()
    }

    /// The scaled join sample weights' split tables; empty without samples.
    pub fn samples(&self) -> &SampleTables {
        &self.samples
    }

    /// The tail level 0's affine rounds.
    pub fn rounds(&self) -> usize {
        self.rounds
    }

    /// `c`: the joined weight has `2^c` rows of `2^rounds` lanes.
    pub fn fold_log(&self) -> usize {
        self.fold_log
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests use certified join schedules")]
mod tests {
    use super::*;
    use binary_jolt_verifier::commitment::{BitsGeometry, StaticGeometry};
    use binary_jolt_verifier::whir::join_schedule::Selection;
    use binary_jolt_verifier::whir::params::ParameterSet;

    fn joined(log_rows: usize, bytecode_log: usize) -> Option<(usize, usize, usize)> {
        let statics = StaticGeometry::new(bytecode_log, 2).unwrap();
        let join =
            Selection::force_join(BitsGeometry { log_rows }, statics, ParameterSet::default())
                .unwrap()
                .unwrap();
        let schedule = Schedule::static_opening(statics).unwrap();
        let entrance = join.trace_count - 1;
        let static_entrance = &schedule.levels()[join.static_count - 1];
        let levels = JoinedLevels::new(
            &join.trace,
            entrance,
            join.query_count,
            static_entrance,
            &join.tail,
        )
        .unwrap()?;
        let capacity =
            LevelZeroQueryCapacity::selected(&join.trace.levels()[entrance], join.query_count)
                .unwrap();
        assert_eq!(levels.entrance_capacity(), capacity);
        assert_eq!(levels.static_log(), static_entrance.c);
        Some((
            levels.entrance(),
            levels.tail().levels().len(),
            levels.static_log(),
        ))
    }

    // keep: (c) a join is kept only when every level after the trace's level 0 folds affinely
    #[test]
    fn joined_levels_require_affine_folds_after_level_zero() {
        assert!(matches!(joined(16, 13), Some((1, 1, _))));
        assert!(matches!(joined(19, 1), Some((0, 2, _))));
        // Both tails fold their first level by scalar rounds.
        assert_eq!(joined(16, 15), None);
        assert_eq!(joined(12, 1), None);
    }
}
