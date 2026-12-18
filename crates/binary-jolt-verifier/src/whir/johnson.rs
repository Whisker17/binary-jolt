//! The Johnson trace schedules of `docs/book/src/02-commitment.md`: an
//! exact level 0 for small traces and Johnson levels everywhere else, as
//! `crates/binary-jolt-planner` certifies them in
//! `scripts/binary_jolt_johnson_schedules.json` and emits them into
//! `trace_johnson.rs`.

use super::trace_johnson::JOHNSON_ROWS;
use super::{schedule_grind_bits, LevelKind, LevelParameters, ParameterSet, Queries, Schedule};
use crate::commitment::BitsGeometry;
use crate::whir::error::WhirError;

/// Reads one generated schedule record: the bridge bits and the level count;
/// per level its kind (0 exact, 1 Johnson, 2 static0), `k`, `c` and `d`, a
/// static0 level's flag (1 when it opens every position), a sampled level's
/// query count (high byte first) and query bits, the next level's batching
/// bits and the `k` fold bits; then the closing bits.
struct Record(&'static [u8]);

impl Record {
    fn byte(&mut self) -> Option<u8> {
        let (&byte, rest) = self.0.split_first()?;
        self.0 = rest;
        Some(byte)
    }

    fn take(&mut self, len: usize) -> Option<&'static [u8]> {
        let (head, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(head)
    }

    fn level(&mut self) -> Option<(LevelKind, LevelParameters)> {
        let kind = LevelKind::from_code(self.byte()?)?;
        let [k, c, d] = [self.byte()?, self.byte()?, self.byte()?].map(usize::from);
        let sampled = match kind {
            LevelKind::Johnson => true,
            LevelKind::Static0 => match self.byte()? {
                0 => true,
                1 => false,
                _ => return None,
            },
            LevelKind::Exact => false,
        };
        let (queries, grind_bits) = if sampled {
            let count = u16::from_be_bytes([self.byte()?, self.byte()?]);
            let bits = schedule_grind_bits(self.byte()?).ok()?;
            (Queries::Count(u32::from(count)), bits)
        } else {
            (Queries::All, None)
        };
        let next_batch_bits = self.byte()?;
        let fold_bits = self.take(k)?;
        let level = LevelParameters {
            k,
            c,
            d,
            queries,
            grind_bits,
            fold_bits,
            next_batch_bits,
        };
        Some((kind, level))
    }
}

/// The level-0 kinds of a trace or snapshot schedule, whose level 0 is a
/// committed oracle that the prover made.
pub(super) const OPENED_LEVEL_ZERO: [LevelKind; 2] = [LevelKind::Johnson, LevelKind::Exact];

impl Schedule {
    /// The public trace opening schedule of a row exponent in `1..=32`.
    pub fn public_trace(geometry: BitsGeometry, set: ParameterSet) -> Result<Self, WhirError> {
        let record = Self::public_trace_record(geometry, set)?;
        Self::decode(geometry.log_rows + 1, record, &OPENED_LEVEL_ZERO)
    }

    pub(crate) fn public_trace_commit_samples(
        geometry: BitsGeometry,
        set: ParameterSet,
    ) -> Result<usize, WhirError> {
        let mut reader = Record(Self::public_trace_record(geometry, set)?);
        let _header = reader
            .take(2)
            .ok_or(WhirError::InvalidSchedule { level: 0 })?;
        let (kind, _) = reader
            .level()
            .ok_or(WhirError::InvalidSchedule { level: 0 })?;
        if !OPENED_LEVEL_ZERO.contains(&kind) {
            return Err(WhirError::InvalidSchedule { level: 0 });
        }
        Ok(Self::samples_for_kind(kind))
    }

    fn public_trace_record(
        geometry: BitsGeometry,
        set: ParameterSet,
    ) -> Result<&'static [u8], WhirError> {
        let t = geometry.log_rows;
        if !(1..=32).contains(&t) {
            return Err(WhirError::UnsupportedGeometry { log_rows: t });
        }
        JOHNSON_ROWS
            .iter()
            .find(|(id, _)| *id == set.id())
            .and_then(|(_, rows)| rows.get(t - 1).copied())
            .filter(|record| !record.is_empty())
            .ok_or(WhirError::MissingParameters {
                log_rows: t,
                parameter_set: set.id(),
            })
    }

    /// One record of a generated Johnson table whose level 0 has a kind in
    /// `level_zero`.
    pub(super) fn decode(
        mu: usize,
        record: &'static [u8],
        level_zero: &[LevelKind],
    ) -> Result<Self, WhirError> {
        let mut reader = Record(record);
        let (Some(bridge_bits), Some(count)) = (reader.byte(), reader.byte()) else {
            return Err(WhirError::InvalidSchedule { level: 0 });
        };
        let mut levels = Vec::with_capacity(usize::from(count));
        for level in 0..usize::from(count) {
            levels.push(reader.level().ok_or(WhirError::InvalidSchedule { level })?);
        }
        if !levels
            .first()
            .is_some_and(|(kind, _)| level_zero.contains(kind))
        {
            return Err(WhirError::InvalidSchedule { level: 0 });
        }
        Self::from_rows(
            mu,
            levels.iter().map(|(kind, level)| (*kind, level)),
            bridge_bits,
            reader.0,
        )
    }

    /// Level 0's `(k, c, d)`, which fixes the committed oracle.
    #[cfg(test)]
    pub(crate) fn level_zero_shape(&self) -> Option<(usize, usize, usize)> {
        self.levels()
            .first()
            .map(|level| (level.k, level.c, level.d))
    }
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests compare against the certified manifest"
)]
pub(super) mod tests {
    use super::super::{SetRole, OOD_SAMPLES, PARAMETER_SETS};
    use super::*;
    use crate::grinding::GrindBits;
    use crate::whir::params::Queries;
    use serde_json::Value;
    use std::collections::BTreeMap;

    pub(crate) fn int(value: &Value, key: &str) -> usize {
        value[key].as_u64().unwrap().try_into().unwrap()
    }

    fn ints(value: &Value, key: &str) -> Vec<usize> {
        value[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap().try_into().unwrap())
            .collect()
    }

    fn bits(bits: Option<GrindBits>) -> usize {
        usize::from(bits.map_or(0, GrindBits::get))
    }

    pub(crate) fn manifest() -> Value {
        serde_json::from_str(include_str!(
            "../../../../scripts/binary_jolt_johnson_schedules.json"
        ))
        .unwrap()
    }

    /// A decoded schedule must match its certified manifest row.
    pub(crate) fn assert_row(schedule: &Schedule, row: &Value, label: &str) {
        assert_eq!(schedule.mu(), int(row, "mu"), "{label}");
        assert_eq!(
            16 * schedule.commit_samples(),
            int(row, "commit_sample_bytes"),
            "{label}"
        );
        let levels = row["levels"].as_array().unwrap();
        assert_eq!(schedule.levels().len(), levels.len(), "{label}");
        for (i, (level, expected)) in schedule.levels().iter().zip(levels).enumerate() {
            let kind = LevelKind::from_name(expected["kind"].as_str().unwrap()).unwrap();
            assert_eq!(level.kind, kind, "{label} level {i}");
            assert_eq!(
                (level.k, level.c, level.d),
                (int(expected, "k"), int(expected, "c"), int(expected, "d")),
                "{label} level {i}"
            );
            let queries = if expected["all"].as_bool().unwrap() {
                Queries::All
            } else {
                Queries::Count(int(expected, "Q").try_into().unwrap())
            };
            assert_eq!(level.queries, queries, "{label} level {i}");
            assert_eq!(
                bits(level.grind_bits),
                int(expected, "gq"),
                "{label} level {i}"
            );
            let fold: Vec<_> = level.fold_grind_bits.iter().map(|g| bits(*g)).collect();
            assert_eq!(fold, ints(expected, "gf"), "{label} level {i}");
            if let Some(previous) = i.checked_sub(1) {
                let samples = if kind == LevelKind::Johnson {
                    OOD_SAMPLES
                } else {
                    0
                };
                assert_eq!(schedule.samples_after(previous), samples, "{label}");
            }
        }
        assert_eq!(schedule.samples_after(levels.len() - 1), 0);
        let closing: Vec<_> = schedule
            .parameters()
            .closing_grind_bits
            .iter()
            .map(|g| bits(*g))
            .collect();
        assert_eq!(closing, ints(row, "closing_g"), "{label}");
    }

    // keep: (e) Trace and auxiliary schedules reject geometry beyond the manifest
    #[test]
    fn every_trace_and_auxiliary_row_matches_the_manifest() {
        let manifest = manifest();
        let mut rows = BTreeMap::new();
        for row in manifest["traces"]
            .as_array()
            .unwrap()
            .iter()
            .chain(manifest["auxiliary"].as_array().unwrap())
        {
            assert!(rows
                .insert((int(row, "t"), int(row, "set_id")), row)
                .is_none());
        }
        for parameters in PARAMETER_SETS {
            let set = ParameterSet::new(parameters.id).unwrap();
            let last = match set.role() {
                SetRole::Trace => 32,
                SetRole::Auxiliary => (36 - usize::from(set.log_inverse_rate())).min(32),
            };
            for t in 1..=32 {
                let actual = Schedule::public_trace(BitsGeometry { log_rows: t }, set);
                let row = rows.remove(&(t, usize::from(set.id())));
                assert_eq!(row.is_some(), t <= last, "t={t} {}", set.name());
                if let Some(row) = row {
                    let schedule = actual.unwrap();
                    assert_eq!(set.name(), row["set"].as_str().unwrap());
                    assert_row(&schedule, row, &format!("t={t} {}", set.name()));
                    let first = &schedule.levels()[0];
                    assert_eq!(first.d - first.c, usize::from(set.log_inverse_rate()));
                } else {
                    assert!(actual.is_err());
                }
            }
        }
        assert!(rows.is_empty());
    }
}
