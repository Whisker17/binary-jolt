//! The public selection of a committed-mode opening,
//! `docs/book/src/02-commitment.md`: two recursions or a slice join
//! on a trace source and the Johnson static schedule, read from the generated
//! table.

use super::error::WhirError;
use super::join::JoinContext;
use super::params::{ParameterSet, Queries, Schedule, SetRole};
use crate::commitment::{BitsGeometry, StaticGeometry};
use crate::grinding::GrindBits;

#[path = "committed_record.rs"]
mod committed_record;
use committed_record::{CommittedChoice, CommittedRecord, JohnsonJoin, FIRST_STATIC_ROW};

/// An admitted entrance pair and its ordinary WHIR tail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoinSchedule {
    /// The trace schedule the join enters: its source, a public trace
    /// schedule compatible with the configured commitment.
    pub trace: Schedule,
    /// `g_J`: the joint bridge site, ground before both entrances.
    pub bridge: Option<GrindBits>,
    pub trace_count: usize,
    pub static_count: usize,
    pub tail: Schedule,
    pub gq: Option<GrindBits>,
    pub gb: Option<GrindBits>,
    /// Common number of sampled position words; 0 when both entrances open
    /// every position.
    pub query_count: usize,
    pub m: usize,
}

/// Deterministic opening format, fixed before any opening challenge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selection {
    /// The trace opening, then the static body behind the same bridge site,
    /// which grinds the trace's bridge bits `g_J`.
    TwoRecursions,
    Join(JoinSchedule),
}

impl Selection {
    /// The committed selection of a `geometry` trace under `parameters` with
    /// a `static_geometry` static table, and the schedule of its trace
    /// source: a public trace schedule of a compatible parameter set that opens the
    /// configured commitment. Both forms grind the source's bridge
    /// bits at the joint bridge site.
    fn sourced(
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        parameters: ParameterSet,
    ) -> Result<(Self, Schedule, CommittedRecord), WhirError> {
        let (record, source) =
            CommittedRecord::lookup(geometry, static_geometry.log_rows(), parameters)?;
        let selection = match record.choice {
            CommittedChoice::TwoRecursions(_) => Self::TwoRecursions,
            CommittedChoice::Join(join) => {
                Self::Join(JoinSchedule::new(source.clone(), record.bridge, join)?)
            }
        };
        Ok((selection, source, record))
    }

    /// The committed selection of a `geometry` trace under `parameters` with
    /// a `static_geometry` static table, without its source.
    pub fn new(
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        parameters: ParameterSet,
    ) -> Result<Self, WhirError> {
        Self::sourced(geometry, static_geometry, parameters).map(|(selection, _, _)| selection)
    }

    /// The committed selection and its trace source.
    pub fn committed(context: JoinContext) -> Result<(Self, Schedule), WhirError> {
        Self::sourced(
            context.geometry,
            context.static_geometry,
            context.parameters,
        )
        .map(|(selection, schedule, _)| (selection, schedule))
    }

    /// Certified trace and optional tail parameter-set identities for offline reports.
    #[cfg(feature = "test-utils")]
    pub fn committed_with_source(
        context: JoinContext,
    ) -> Result<(Self, Schedule, ParameterSet, Option<ParameterSet>), WhirError> {
        Self::sourced(
            context.geometry,
            context.static_geometry,
            context.parameters,
        )
        .map(|(selection, schedule, record)| {
            let tail = match record.choice {
                CommittedChoice::Join(row) => Some(row.tail),
                CommittedChoice::TwoRecursions(_) => None,
            };
            (selection, schedule, record.source, tail)
        })
    }

    /// `g_J`, the bits of the one joint bridge site: the trace
    /// schedule's bridge bits for two recursions and the record's for a
    /// join, which the record lookup checks equal its source's.
    pub fn bridge_grind_bits(&self, trace: &Schedule) -> Option<GrindBits> {
        match self {
            Self::TwoRecursions => trace.parameters().bridge_grind_bits,
            Self::Join(join) => join.bridge,
        }
    }

    /// Maximum level-0 query count of any committed opening of a `geometry`
    /// trace under `parameters`, across admitted static geometries: each
    /// source's level-0 count, and the common positions of every join,
    /// including the test-selected ones, that enters at level 0. Commit-time
    /// resident allocation must cover these. An auxiliary set has no committed opening.
    pub fn level_zero_query_bound(
        geometry: BitsGeometry,
        parameters: ParameterSet,
    ) -> Result<usize, WhirError> {
        let mut bound = match parameters.role() {
            SetRole::Trace => Self::trace_query_bound(geometry, parameters, 0)?,
            SetRole::Auxiliary => 0,
        };
        let schedule = Schedule::public_trace(geometry, parameters)?;
        if let Queries::Count(count) = schedule.validate_geometry(geometry)?.queries {
            bound = bound.max(usize::try_from(count).unwrap_or(usize::MAX));
        }
        Ok(bound)
    }

    /// Maximum query count for one trace level across admitted sources and
    /// static geometries, including feasible test-selected joins.
    pub fn trace_query_bound(
        geometry: BitsGeometry,
        parameters: ParameterSet,
        index: usize,
    ) -> Result<usize, WhirError> {
        let mut bound = 0;
        for b_s in FIRST_STATIC_ROW..=StaticGeometry::MAX_SCHEDULED_LOG_ROWS {
            let (record, source) = CommittedRecord::lookup(geometry, b_s, parameters)?;
            if let Some(level) = source.levels().get(index) {
                if let Queries::Count(count) = level.queries {
                    bound = bound.max(usize::try_from(count).unwrap_or(usize::MAX));
                }
            }
            let join = match record.choice {
                CommittedChoice::Join(join) | CommittedChoice::TwoRecursions(Some(join)) => join,
                CommittedChoice::TwoRecursions(None) => continue,
            };
            if join.trace_count.checked_sub(1) == Some(index) {
                bound = bound.max(join.positions.map_or(0, |positions| positions.count));
            }
        }
        Ok(bound)
    }

    /// The least certified join for completeness tests when the public
    /// choice is two recursions. It enters the same source as the public
    /// choice.
    #[cfg(feature = "test-utils")]
    pub fn force_join(
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        parameters: ParameterSet,
    ) -> Result<Option<JoinSchedule>, WhirError> {
        let (record, source) =
            CommittedRecord::lookup(geometry, static_geometry.log_rows(), parameters)?;
        match record.choice {
            CommittedChoice::Join(join) | CommittedChoice::TwoRecursions(Some(join)) => {
                JoinSchedule::new(source, record.bridge, join).map(Some)
            }
            CommittedChoice::TwoRecursions(None) => Ok(None),
        }
    }
}

impl JoinSchedule {
    /// The tail is the tail set's schedule at `t = M`, on the join root's
    /// `M + 1` variables; `trace` is the source the join enters.
    fn new(
        trace: Schedule,
        bridge: Option<GrindBits>,
        join: JohnsonJoin,
    ) -> Result<Self, WhirError> {
        let tail =
            Schedule::public_trace(BitsGeometry { log_rows: join.m }, join.tail)?.into_body();
        Ok(Self {
            trace,
            bridge,
            trace_count: join.trace_count,
            static_count: join.static_count,
            tail,
            gq: join.positions.and_then(|positions| positions.grind_bits),
            gb: join.batch_grind_bits,
            query_count: join.positions.map_or(0, |positions| positions.count),
            m: join.m,
        })
    }
}
