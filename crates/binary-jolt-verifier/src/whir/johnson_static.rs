//! The Johnson static and snapshot schedules of
//! `docs/book/src/02-commitment.md` and `docs/book/src/06-continuations.md`, as
//! `crates/binary-jolt-planner` certifies them in
//! `scripts/binary_jolt_johnson_schedules.json` and emits them into
//! `static_johnson.rs` and `snapshot_johnson.rs`. A static schedule keeps the
//! static key's level 0 as a static0 level; a snapshot's level 0 is exact for
//! `s ≤ 11` and Johnson from `s = 12`.

use super::johnson::OPENED_LEVEL_ZERO;
use super::{LevelKind, Schedule};
use crate::whir::error::WhirError;

#[path = "snapshot_johnson.rs"]
mod snapshot_johnson;
#[path = "static_johnson.rs"]
mod static_johnson;
use snapshot_johnson::SNAPSHOT_JOHNSON;
use static_johnson::STATIC_JOHNSON;

/// The least static row exponent `b_s` of the static table.
const FIRST_STATIC_ROW: usize = 2;
/// The least snapshot exponent `s` of the snapshot table.
const FIRST_SNAPSHOT: usize = 3;

impl Schedule {
    /// The Johnson opening of a static table with `b_s` row variables, for
    /// `b_s` in `2..=29`.
    pub(crate) fn static_johnson(b_s: usize) -> Result<Self, WhirError> {
        let record = b_s
            .checked_sub(FIRST_STATIC_ROW)
            .and_then(|index| STATIC_JOHNSON.get(index))
            .ok_or(WhirError::UnsupportedGeometry { log_rows: b_s })?;
        Self::decode(b_s + 1, record, &[LevelKind::Static0])
    }

    /// The Johnson opening of a snapshot with `s = n − 2` row variables, for
    /// `s` in `3..=29`, a function of `s` alone. Its use
    /// in an execution still requires the continuation profile gate.
    pub fn snapshot(s: usize) -> Result<Self, WhirError> {
        let record = s
            .checked_sub(FIRST_SNAPSHOT)
            .and_then(|index| SNAPSHOT_JOHNSON.get(index))
            .ok_or(WhirError::UnsupportedGeometry { log_rows: s })?;
        Self::decode(s + 1, record, &OPENED_LEVEL_ZERO)
    }
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests compare against the certified manifest"
)]
mod tests {
    use super::super::johnson::tests::{assert_row, int, manifest};
    use super::*;
    use crate::commitment::StaticGeometry;
    use crate::grinding::GrindBits;

    /// One manifest section against its decoder, row by row in increasing
    /// exponent.
    fn assert_section(
        section: &str,
        exponent: &str,
        first: usize,
        decode: fn(usize) -> Result<Schedule, WhirError>,
    ) -> usize {
        let manifest = manifest();
        let rows = manifest[section].as_array().unwrap();
        for (index, row) in rows.iter().enumerate() {
            let x = int(row, exponent);
            assert_eq!(x, first + index);
            let schedule = decode(x).unwrap();
            let label = format!("{section} {exponent}={x}");
            assert_row(&schedule, row, &label);
            assert_eq!(
                schedule.parameters().closing_grind_bits.last(),
                Some(&GrindBits::new(4)),
                "{label}"
            );
        }
        assert_eq!(
            decode(first - 1),
            Err(WhirError::UnsupportedGeometry {
                log_rows: first - 1
            })
        );
        let past = first + rows.len();
        assert_eq!(
            decode(past),
            Err(WhirError::UnsupportedGeometry { log_rows: past })
        );
        rows.len()
    }

    /// Every static row of the planner manifest, the independent record of
    /// the certified decisions, matches the emitted table. Its level 0 is
    /// the static key's committed level, so it has the `(k, c, d)` of
    /// [`Schedule::static_table`] wherever a static geometry exists.
    // keep: (d) Static schedules match the independent planner manifest
    #[test]
    fn every_static_row_matches_the_manifest() {
        let rows = assert_section("statics", "b_s", FIRST_STATIC_ROW, Schedule::static_johnson);
        assert_eq!(rows, 28);
        for b_s in 2..=25 {
            let geometry = StaticGeometry::new(1, b_s + 1).unwrap();
            assert_eq!(geometry.log_rows(), b_s);
            let schedule = Schedule::static_johnson(b_s).unwrap();
            let table = Schedule::static_table(geometry).unwrap();
            assert_eq!(schedule.levels()[0].kind, LevelKind::Static0);
            assert_eq!(schedule.level_zero_shape(), table.level_zero_shape());
            assert_eq!(schedule.commit_samples(), 0);
        }
    }

    /// Every snapshot row of the planner manifest matches the emitted table:
    /// an exact level 0 below `s = 12` and a Johnson one with its commit
    /// samples from `s = 12` on.
    // keep: (d) Snapshot schedules match the independent planner manifest
    #[test]
    fn every_snapshot_row_matches_the_manifest() {
        let rows = assert_section("snapshots", "s", FIRST_SNAPSHOT, Schedule::snapshot);
        assert_eq!(rows, 27);
        for s in 3..=29 {
            let schedule = Schedule::snapshot(s).unwrap();
            let (kind, samples) = if s >= 12 {
                (LevelKind::Johnson, 2)
            } else {
                (LevelKind::Exact, 0)
            };
            assert_eq!(schedule.levels()[0].kind, kind, "s={s}");
            assert_eq!(schedule.commit_samples(), samples, "s={s}");
        }
    }

    /// A record whose level-0 kind its table does not admit is rejected: a
    /// static record read as a snapshot, and a snapshot read as a static.
    // keep: (e) Static and snapshot tables reject the wrong level-zero kind
    #[test]
    fn a_level_zero_of_the_wrong_kind_is_rejected() {
        let invalid = Err(WhirError::InvalidSchedule { level: 0 });
        assert_eq!(
            Schedule::decode(21, STATIC_JOHNSON[18], &OPENED_LEVEL_ZERO),
            invalid
        );
        assert_eq!(
            Schedule::decode(21, SNAPSHOT_JOHNSON[17], &[LevelKind::Static0]),
            invalid
        );
    }
}
