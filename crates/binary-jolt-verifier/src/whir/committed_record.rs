//! The committed selection (`docs/book/src/implementation/planners.md`) on
//! the Johnson tables, as `crates/binary-jolt-planner --join` selects it and
//! emits it into `committed_johnson.rs`: for each `(parameter set, t, b_s)`,
//! two recursions or a slice join, with the joint bridge bits and the trace
//! source the opening reads.

use crate::commitment::BitsGeometry;
use crate::grinding::GrindBits;
use crate::whir::error::WhirError;
use crate::whir::params::{
    schedule_grind_bits, CommitmentDescriptor, ParameterSet, Queries, Schedule,
};

#[path = "committed_johnson.rs"]
mod committed_johnson;
use committed_johnson::COMMITTED_JOHNSON;

/// The least static row exponent `b_s` of the selection table.
pub(super) const FIRST_STATIC_ROW: usize = 2;

/// The common position draw of a join whose entrances do not both open every
/// position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CommonPositions {
    pub(super) count: usize,
    pub(super) grind_bits: Option<GrindBits>,
}

/// A slice join entering the trace and the static table after
/// `trace_count` and `static_count` levels, with a tail of parameter set
/// `tail` on the join root's `m + 1` variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JohnsonJoin {
    pub(super) trace_count: usize,
    pub(super) static_count: usize,
    pub(super) tail: ParameterSet,
    pub(super) m: usize,
    pub(super) positions: Option<CommonPositions>,
    pub(super) batch_grind_bits: Option<GrindBits>,
}

/// The selected committed opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CommittedChoice {
    /// Two recursions, with the least admitted join when every phase of it is
    /// certified, for tests that force a join.
    TwoRecursions(Option<JohnsonJoin>),
    Join(JohnsonJoin),
}

/// One record of the committed selection table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CommittedRecord {
    /// `g_J`: the joint bridge site that both committed forms grind first,
    /// the source's bridge bits.
    pub(super) bridge: Option<GrindBits>,
    /// The trace source of the choice and of its forced join.
    pub(super) source: ParameterSet,
    pub(super) choice: CommittedChoice,
}

/// Reads one generated record: the choice (0 two recursions, 1 two
/// recursions with a forced join, 2 slice join), `g_J`, the source's
/// parameter set id; then, for a join, the entrance level counts,
/// the tail set id, `M`, the common query count (high byte first, 0 when
/// both entrances open every position), its bits and the join batching bits.
struct Reader<'a>(&'a [u8]);

const INVALID: WhirError = WhirError::InvalidSchedule { level: 0 };

impl Reader<'_> {
    fn byte(&mut self) -> Result<u8, WhirError> {
        let (&byte, rest) = self.0.split_first().ok_or(INVALID)?;
        self.0 = rest;
        Ok(byte)
    }

    /// Grinding bits, with 0 for an unground site.
    fn bits(&mut self) -> Result<Option<GrindBits>, WhirError> {
        schedule_grind_bits(self.byte()?)
    }
}

impl CommittedRecord {
    /// The selection of a committed opening of a `geometry` trace under
    /// `set` with a static table of `b_s` row variables, `b_s` in `2..=29`,
    /// and the schedule of its trace source.
    pub(super) fn lookup(
        geometry: BitsGeometry,
        b_s: usize,
        set: ParameterSet,
    ) -> Result<(Self, Schedule), WhirError> {
        let t = geometry.log_rows;
        let record = COMMITTED_JOHNSON
            .iter()
            .find(|(id, _)| *id == set.id())
            .and_then(|(_, rows)| rows.get(t.checked_sub(1)?))
            .and_then(|row| row.get(b_s.checked_sub(FIRST_STATIC_ROW)?))
            .ok_or(WhirError::MissingParameters {
                log_rows: t,
                parameter_set: set.id(),
            })?;
        Self::decode(record, geometry, b_s, set)
    }

    /// The trace source must open the configured commitment. A join's
    /// entrances and `M` must match the schedules it enters.
    fn decode(
        record: &[u8],
        geometry: BitsGeometry,
        b_s: usize,
        set: ParameterSet,
    ) -> Result<(Self, Schedule), WhirError> {
        let mut reader = Reader(record);
        let tag = reader.byte()?;
        let bridge = reader.bits()?;
        let source = ParameterSet::trace(reader.byte()?)?;
        let trace = Schedule::nonterminal_trace(geometry, source)?;
        if source != set {
            let configured = Schedule::public_trace(geometry, set)?;
            if !CommitmentDescriptor::try_from(&trace)?
                .compatible_with(&CommitmentDescriptor::try_from(&configured)?)
            {
                return Err(WhirError::IncompatibleTraceSource {
                    parameter_set: source.id(),
                });
            }
        }
        if bridge != trace.parameters().bridge_grind_bits {
            return Err(INVALID);
        }
        let choice = match tag {
            0 => CommittedChoice::TwoRecursions(None),
            1 => CommittedChoice::TwoRecursions(Some(Self::join(&mut reader, &trace, b_s)?)),
            2 => CommittedChoice::Join(Self::join(&mut reader, &trace, b_s)?),
            _ => return Err(INVALID),
        };
        if !reader.0.is_empty() {
            return Err(INVALID);
        }
        Ok((
            Self {
                bridge,
                source,
                choice,
            },
            trace,
        ))
    }

    fn join(reader: &mut Reader, trace: &Schedule, b_s: usize) -> Result<JohnsonJoin, WhirError> {
        let [trace_count, static_count, tail, m] = [
            reader.byte()?,
            reader.byte()?,
            reader.byte()?,
            reader.byte()?,
        ];
        let count = u16::from_be_bytes([reader.byte()?, reader.byte()?]);
        let gq = reader.bits()?;
        let batch_grind_bits = reader.bits()?;
        let statics = Schedule::static_johnson(b_s)?;
        let [trace_count, static_count, m] = [trace_count, static_count, m].map(usize::from);
        let entrances = trace_count
            .checked_sub(1)
            .and_then(|i| trace.levels().get(i))
            .zip(
                static_count
                    .checked_sub(1)
                    .and_then(|i| statics.levels().get(i)),
            )
            .ok_or(INVALID)?;
        let sampled = [entrances.0, entrances.1]
            .iter()
            .any(|level| level.queries != Queries::All);
        let positions = match (count, sampled) {
            (0, false) if gq.is_none() => None,
            (1.., true) => Some(CommonPositions {
                count: usize::from(count),
                grind_bits: gq,
            }),
            _ => return Err(INVALID),
        };
        if m != entrances.0.c.max(entrances.1.c) {
            return Err(INVALID);
        }
        Ok(JohnsonJoin {
            trace_count,
            static_count,
            tail: ParameterSet::trace(tail)?,
            m,
            positions,
            batch_grind_bits,
        })
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "tests compare against a fixed table of committed-mode choices"
)]
mod tests {
    use super::{CommittedChoice, CommittedRecord, COMMITTED_JOHNSON, INVALID};
    use crate::commitment::BitsGeometry;
    use crate::whir::error::WhirError;
    use crate::whir::params::{ParameterSet, Schedule};

    fn set(id: u8) -> ParameterSet {
        ParameterSet::new(id).unwrap()
    }

    fn lookup(t: usize, b_s: usize, set: ParameterSet) -> CommittedRecord {
        CommittedRecord::lookup(BitsGeometry { log_rows: t }, b_s, set)
            .unwrap()
            .0
    }

    // keep: (d) Committed lookup matches the Python selector for trace- and static-dominant joins
    #[test]
    fn committed_selection_anchors() {
        let r1_s1 = set(1);
        let record = lookup(16, 16, r1_s1);
        assert!(matches!(record.choice, CommittedChoice::TwoRecursions(_)));
        assert_eq!(record.source, r1_s1);
        for (t, b_s, m) in [(22, 21, 17), (32, 21, 23), (32, 29, 25)] {
            let record = lookup(t, b_s, r1_s1);
            let CommittedChoice::Join(join) = record.choice else {
                panic!("({t}, {b_s}) selects a slice join")
            };
            assert_eq!(record.source, r1_s1, "({t}, {b_s})");
            assert_eq!((join.trace_count, join.static_count, join.m), (2, 1, m));
        }
    }

    /// The table holds one record per parameter set, `t = 1..=32` and
    /// `b_s = 2..=29`, every one decodes against its source and static
    /// schedules, and 1,234 of the 5,376 select a slice join.
    // keep: (e) Committed table lookup rejects geometry outside its domain
    #[test]
    fn every_committed_record_decodes() {
        let (mut records, mut joins) = (0, 0);
        for (id, _) in &COMMITTED_JOHNSON {
            for t in 1..=32 {
                for b_s in 2..=29 {
                    records += 1;
                    if let CommittedChoice::Join(join) = lookup(t, b_s, set(*id)).choice {
                        joins += 1;
                        let tail = BitsGeometry { log_rows: join.m };
                        assert!(Schedule::public_trace(tail, join.tail).is_ok());
                    }
                }
            }
        }
        assert_eq!((records, joins), (5_376, 1_234));
        assert!(CommittedRecord::lookup(BitsGeometry { log_rows: 22 }, 30, set(1)).is_err());
        assert!(CommittedRecord::lookup(BitsGeometry { log_rows: 33 }, 21, set(1)).is_err());
    }

    fn r1_s1_t20_join() -> Vec<u8> {
        COMMITTED_JOHNSON[0].1[19][19].to_vec()
    }

    fn decode(record: &[u8]) -> Result<CommittedRecord, WhirError> {
        CommittedRecord::decode(record, BitsGeometry { log_rows: 20 }, 21, set(1))
            .map(|(record, _)| record)
    }

    /// A compatible alternate set supplies its own opening schedule:
    /// `r1-s2` keeps `r1-s1`'s level-0 oracle but opens it with its own
    /// queries.
    // keep: (d) Compatible sources retain their own opening schedules
    #[test]
    fn a_source_opens_the_configured_oracle_on_its_own_schedule() {
        let geometry = BitsGeometry { log_rows: 20 };
        let (_, source) = CommittedRecord::decode(&[0, 9, 5], geometry, 21, set(1)).unwrap();
        let configured = Schedule::nonterminal_trace(geometry, set(1)).unwrap();
        assert_eq!(
            source,
            Schedule::nonterminal_trace(geometry, set(5)).unwrap()
        );
        let shape = |s: &Schedule| s.level_zero_shape();
        assert_eq!(shape(&source), shape(&configured));
        assert_ne!(source, configured);
    }

    /// `r1-s1` and `r2-s1` differ in rate, so `r2-s1`'s level 0 has a
    /// different code length and root: it cannot open an `r1-s1` commitment.
    // keep: (e) Committed opening rejects an incompatible source root
    #[test]
    fn rejects_a_source_with_another_root() {
        let mut record = r1_s1_t20_join();
        record[2] = 2;
        assert_eq!(
            decode(&record),
            Err(WhirError::IncompatibleTraceSource { parameter_set: 2 })
        );
    }

    // keep: (e) Committed records reject unknown sources and trailing bytes
    #[test]
    fn rejects_a_nonexistent_source_set_or_trailing_byte() {
        let mut record = r1_s1_t20_join();
        record[2] = 9;
        assert_eq!(
            decode(&record),
            Err(WhirError::UnsupportedParameterSet { id: 9 })
        );
        let mut record = r1_s1_t20_join();
        record.push(200);
        assert_eq!(decode(&record), Err(INVALID));
    }

    /// A record must name the source's bridge bits, entrances within its
    /// levels and the `M` its entrances fix.
    // keep: (e) Committed records reject inconsistent bridge and entrance geometry
    #[test]
    fn rejects_a_wrong_bridge_entrance_or_m() {
        for (index, value) in [(1, 0), (3, 99), (4, 0), (6, 16), (6, 18), (9, 21), (10, 21)] {
            let mut record = r1_s1_t20_join();
            assert_ne!(record[index], value);
            record[index] = value;
            assert_eq!(decode(&record), Err(INVALID), "byte {index} = {value}");
        }
    }
}
