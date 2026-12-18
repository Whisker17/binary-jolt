//! Checked local-cycle RAM occurrences shared by replay and the numerical RAM members.

use binary_jolt_arith::{straddle::Family, BitLinearMap};
use jolt_field::F128;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::Arc;
use thiserror::Error;

mod expansion;
mod validate;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RamPortId {
    pub family: usize,
    pub record: usize,
    pub port: usize,
    pub lane: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamPortAccess {
    Read { old: Option<u64> },
    Write { old: Option<u64>, delta: u64 },
}

impl RamPortAccess {
    pub fn old(self) -> Option<u64> {
        match self {
            Self::Read { old } | Self::Write { old, .. } => old,
        }
    }

    pub fn delta(self) -> Option<u64> {
        match self {
            Self::Read { .. } => None,
            Self::Write { delta, .. } => Some(delta),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamPortWord {
    pub id: RamPortId,
    pub address: usize,
    pub access: RamPortAccess,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RamPortError {
    #[error("RAM port cycle {cycle} is outside {cycles} cycles or precedes the previous cycle")]
    Cycle { cycle: usize, cycles: usize },
    #[error("RAM port word {address} is outside {words} words")]
    Address { address: usize, words: usize },
    #[error("RAM port occurrence {0:?} appears more than once")]
    Duplicate(RamPortId),
    #[error("RAM port occurrence {id:?} is at cycle {found}, expected record cycle {expected}")]
    RecordCycle {
        id: RamPortId,
        expected: usize,
        found: usize,
    },
    #[error("RAM port occurrence {id:?} has word {address} below its lane offset")]
    LaneBase { id: RamPortId, address: usize },
    #[error("RAM port occurrence {id:?} has base {found}, expected {expected}")]
    PortBase {
        id: RamPortId,
        expected: usize,
        found: usize,
    },
    #[error("multiple RAM port writers at cycle {cycle}, address {address}")]
    Writers { cycle: usize, address: usize },
    #[error("RAM port stream exceeds the u32 entry capacity")]
    Capacity,
    #[error("RAM port stream was recorded for a different cycle or address domain")]
    Shape,
    #[error("RAM port occurrence {0:?} has no old word")]
    Old(RamPortId),
    #[error("malformed two-word straddle at cycle {cycle}")]
    Straddle { cycle: usize },
}

/// The fewest occupied words one projection job handles.
const PROJECT_GRAIN: usize = 4096;

#[derive(Debug)]
struct Occupied {
    shape: (usize, usize),
    /// (Local cycle, first occurrence). The next offset delimits the slice.
    starts: Vec<(usize, usize)>,
    words: Vec<RamPortWord>,
}

/// The bridge's keyed word weight before the RAM fold.
pub type RamVirtualWord = ((usize, usize, usize, usize), F128);

type LaneColumns<'a> = BTreeMap<(usize, usize, usize), Vec<&'a [RamVirtualWord]>>;

/// Scalar families emit pairs per record. Bigint and Keccak gathers emit one
/// column per (family, port, lane), possibly several times for the same lane.
pub struct RamVirtualReads<'a> {
    straddles: [&'a [[RamVirtualWord; 2]]; 2],
    columns: LaneColumns<'a>,
    fold: F128,
    others: Vec<(RamPortId, F128)>,
}

impl<'a> RamVirtualReads<'a> {
    pub fn new(words: &'a [RamVirtualWord], fold: F128) -> Result<Self, RamPortError> {
        let mut straddles: [&[[RamVirtualWord; 2]]; 2] = [&[], &[]];
        let mut columns = LaneColumns::new();
        let mut others = Vec::new();
        // A single lane can span millions of records. Split the boundary
        // search across workers even when all words belong to one lane.
        let ends: Vec<_> = words
            .par_windows(2)
            .with_min_len(PROJECT_GRAIN)
            .enumerate()
            .filter_map(|(i, pair)| {
                let ((f, r, p, l), _) = pair[0];
                let ((family, next, port, lane), _) = pair[1];
                let same = f == family
                    && (Self::slot(f).is_some()
                        || (p == port && l == lane && r.checked_add(1) == Some(next)));
                (!same).then_some(i + 1)
            })
            .collect();
        let mut start = 0;
        for end in ends
            .into_iter()
            .chain((!words.is_empty()).then_some(words.len()))
        {
            let run = &words[start..end];
            start = end;
            let ((id, first, port, lane), _) = run[0];
            if let Some(slot) = Self::slot(id) {
                let (pairs, tail) = run.as_chunks::<2>();
                if !tail.is_empty()
                    || !straddles[slot].is_empty()
                    || run.par_iter().with_min_len(PROJECT_GRAIN).enumerate().any(
                        |(i, &((_, record, port, lane), _))| {
                            (record, port, lane) != (i / 2, 0, i % 2)
                        },
                    )
                {
                    return Err(RamPortError::Shape);
                }
                straddles[slot] = pairs;
            } else if first == 0 && run.len() > 1 {
                columns.entry((id, port, lane)).or_default().push(run);
            } else {
                // Arbitrary sparse or permuted inputs still use exact ID lookup.
                others.extend(run.iter().map(|&((family, record, port, lane), weight)| {
                    (
                        RamPortId {
                            family,
                            record,
                            port,
                            lane,
                        },
                        weight,
                    )
                }));
            }
        }
        for gathers in columns.values_mut() {
            gathers.sort_unstable_by_key(|column| Reverse(column.len()));
        }
        others.par_sort_unstable_by_key(|&(id, _)| id);
        Ok(Self {
            straddles,
            columns,
            fold,
            others,
        })
    }

    fn slot(family: usize) -> Option<usize> {
        Family::ALL
            .into_iter()
            .position(|f| f.ram_port_id() == family)
    }

    fn weight(&self, id: RamPortId) -> F128 {
        let weight = if let Some(slot) = Self::slot(id.family) {
            self.straddles[slot]
                .get(id.record)
                .and_then(|pair| pair.get(id.lane))
                .filter(|_| id.port == 0)
                .map_or(F128::from_raw(0), |&(_, weight)| weight)
        } else {
            let mut sum = sum_exact(&self.others, id);
            if let Some(gathers) = self.columns.get(&(id.family, id.port, id.lane)) {
                for column in gathers {
                    let Some(&(_, value)) = column.get(id.record) else {
                        break;
                    };
                    sum += value;
                }
            }
            sum
        };
        self.fold * weight
    }
}

fn sum_exact(reads: &[(RamPortId, F128)], id: RamPortId) -> F128 {
    let first = reads.partition_point(|&(read, _)| read < id);
    reads[first..]
        .iter()
        .take_while(|&&(read, _)| read == id)
        .fold(F128::from_raw(0), |sum, &(_, weight)| sum + weight)
}

/// Cleared backing buffers reclaimed from [`RamPortEvents`].
#[derive(Debug, Default)]
pub struct RamPortBuffers {
    pub starts: Vec<(usize, usize)>,
    pub words: Vec<RamPortWord>,
}

/// The checked port occurrences, grouped by cycle.
#[derive(Debug, Default, Clone)]
pub struct RamPortEvents(Option<Arc<Occupied>>);

impl RamPortEvents {
    pub const EMPTY: Self = Self(None);

    /// Inputs are in local-cycle order, with one cycle per family record and
    /// addresses equal to port base plus lane offset. Separate reads may alias
    /// a writer. At most one occurrence supplies the XOR at a word in a cycle.
    pub fn new(
        cycles: usize,
        words: usize,
        events: impl IntoIterator<Item = (usize, RamPortWord)>,
    ) -> Result<Self, RamPortError> {
        validate::build_events(cycles, words, events)
    }

    /// The one-record-per-cycle stream of fused scalar straddles. A record's
    /// lanes occupy adjacent words, and each family numbers its records from
    /// zero. Together these checks rule out duplicate IDs and same-cycle writers.
    pub fn new_straddles(
        cycles: usize,
        words: usize,
        events: impl IntoIterator<Item = (usize, RamPortWord)>,
    ) -> Result<Self, RamPortError> {
        let mut data = Occupied::new(cycles, words);
        let mut loads = 0;
        let mut stores = 0;
        let mut events = events.into_iter();
        while let Some((cycle, low)) = events.next() {
            data.check_word(cycle, low)?;
            let invalid = RamPortError::Straddle { cycle };
            let (high_cycle, high) = events.next().ok_or(RamPortError::Straddle { cycle })?;
            let (ordinal, writes) = if low.id.family == Family::StraddleLoad.ram_port_id() {
                (&mut loads, false)
            } else if low.id.family == Family::StraddleStore.ram_port_id() {
                (&mut stores, true)
            } else {
                return Err(invalid);
            };
            if data.starts.last().is_some_and(|&(last, _)| last == cycle)
                || high_cycle != cycle
                || (low.id.record, low.id.port, low.id.lane) != (*ordinal, 0, 0)
                || high.id != (RamPortId { lane: 1, ..low.id })
                || low.address.checked_add(1) != Some(high.address)
                || [low, high].into_iter().any(|word| {
                    word.access.old().is_none() || word.access.delta().is_some() != writes
                })
            {
                return Err(invalid);
            }
            data.starts.push((cycle, data.words.len()));
            data.words.push(low);
            data.check_word(cycle, high)?;
            data.words.push(high);
            // The word capacity check bounds each ordinal by half of u32::MAX.
            *ordinal += 1;
        }
        Ok(Self((!data.words.is_empty()).then(|| Arc::new(data))))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    pub fn record_count(&self) -> usize {
        self.0.as_ref().map_or(0, |data| data.starts.len())
    }

    pub fn word_count(&self) -> usize {
        self.0.as_ref().map_or(0, |data| data.words.len())
    }

    /// Reclaims the cleared backing vectors when this handle holds the unique reference.
    pub fn try_into_buffers(self) -> Option<RamPortBuffers> {
        let mut data = Arc::try_unwrap(self.0?).ok()?;
        data.starts.clear();
        data.words.clear();
        Some(RamPortBuffers {
            starts: data.starts,
            words: data.words,
        })
    }

    /// Whether both handles refer to the same replayed event source.
    pub fn shares_source(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            (None, None) => true,
            _ => false,
        }
    }

    pub fn validate_shape(&self, cycles: usize, words: usize) -> Result<(), RamPortError> {
        if self
            .0
            .as_ref()
            .is_some_and(|data| data.shape != (cycles, words))
        {
            return Err(RamPortError::Shape);
        }
        Ok(())
    }

    #[inline]
    pub fn at(&self, cycle: usize) -> &[RamPortWord] {
        let Some(data) = &self.0 else { return &[] };
        let Ok(i) = data.starts.binary_search_by_key(&cycle, |&(j, _)| j) else {
            return &[];
        };
        data.group(i)
    }

    /// Seek once to `start`, then visit each occupied group at most once.
    /// Call the cursor in strictly increasing cycle order.
    pub fn cursor<'a>(&'a self, start: usize) -> impl FnMut(usize) -> &'a [RamPortWord] + 'a {
        let data = self.0.as_deref();
        let mut next = data.map_or(0, |data| {
            data.starts.partition_point(|&(cycle, _)| cycle < start)
        });
        move |cycle| -> &[RamPortWord] {
            let Some(data) = data else { return &[] };
            while let Some(&(occupied, _)) = data.starts.get(next) {
                if occupied > cycle {
                    break;
                }
                let group = next;
                next += 1;
                if occupied == cycle {
                    return data.group(group);
                }
            }
            &[]
        }
    }

    /// Each occupied cycle with its contiguous words, in cycle order.
    pub fn records(&self) -> impl Iterator<Item = (usize, &[RamPortWord])> {
        self.0.iter().flat_map(|data| {
            (data.starts.iter().enumerate()).map(|(i, &(cycle, _))| (cycle, data.group(i)))
        })
    }

    /// Occupied cycle and words at group `index`, if within `self.record_count()`.
    pub fn record_at(&self, index: usize) -> Option<(usize, &[RamPortWord])> {
        let data = self.0.as_deref()?;
        let &(cycle, _) = data.starts.get(index)?;
        Some((cycle, data.group(index)))
    }

    pub(crate) fn project_with_memory(
        &self,
        lift: &BitLinearMap<F128>,
        memory: Option<&RamVirtualReads<'_>>,
    ) -> RamPortProjection {
        let Some(data) = &self.0 else {
            return RamPortProjection::default();
        };
        let mut entries = Vec::new();
        // Each job seeks its first word's group once, then walks its words in order.
        (data.words.par_iter().enumerate())
            .with_min_len(PROJECT_GRAIN)
            .map_init(
                || None,
                |group: &mut Option<usize>, (position, word)| {
                    let cycle = data.starts[data.advance(group, position)].0;
                    RamPortEntry {
                        cycle,
                        address: word.address,
                        family: word.id.family,
                        read: memory.map_or(F128::from_raw(0), |m| m.weight(word.id)),
                        write: word.access.delta().map(|delta| lift.evaluate(delta)),
                    }
                },
            )
            .collect_into_vec(&mut entries);
        RamPortProjection { entries }
    }
}

impl Occupied {
    fn new(cycles: usize, words: usize) -> Self {
        Self {
            shape: (cycles, words),
            starts: Vec::new(),
            words: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn check_word_after(
        &self,
        last_cycle: Option<usize>,
        cycle: usize,
        word: RamPortWord,
    ) -> Result<(), RamPortError> {
        let (cycles, words) = self.shape;
        if cycle >= cycles || last_cycle.is_some_and(|last| last > cycle) {
            return Err(RamPortError::Cycle { cycle, cycles });
        }
        if word.address >= words {
            return Err(RamPortError::Address {
                address: word.address,
                words,
            });
        }
        if self.words.len() >= u32::MAX as usize
            || u32::try_from(cycle).is_err()
            || u32::try_from(word.address).is_err()
        {
            return Err(RamPortError::Capacity);
        }
        Ok(())
    }

    #[inline]
    fn check_word(&self, cycle: usize, word: RamPortWord) -> Result<(), RamPortError> {
        self.check_word_after(self.starts.last().map(|&(last, _)| last), cycle, word)
    }

    /// The group holding word `position`, moving `group` forward from its
    /// previous value or seeking it on first use.
    fn advance(&self, group: &mut Option<usize>, position: usize) -> usize {
        let mut next = group
            .unwrap_or_else(|| self.starts.partition_point(|&(_, first)| first <= position) - 1);
        while (self.starts.get(next + 1)).is_some_and(|&(_, first)| first <= position) {
            next += 1;
        }
        *group = Some(next);
        next
    }

    fn group(&self, i: usize) -> &[RamPortWord] {
        let end = self
            .starts
            .get(i + 1)
            .map_or(self.words.len(), |&(_, offset)| offset);
        &self.words[self.starts[i].1..end]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RamPortEntry {
    pub cycle: usize,
    pub address: usize,
    pub family: usize,
    pub read: F128,
    pub write: Option<F128>,
}

#[derive(Debug, Default)]
pub struct RamPortProjection {
    entries: Vec<RamPortEntry>,
}

impl RamPortProjection {
    pub fn entries(&self) -> &[RamPortEntry] {
        &self.entries
    }
    pub fn has_writers(&self) -> bool {
        self.entries.iter().any(|e| e.write.is_some())
    }
}

#[cfg(test)]
mod expansion_tests {
    use super::{
        RamPortAccess, RamPortError, RamPortEvents, RamPortId, RamPortWord, RamVirtualReads,
    };
    use binary_jolt_arith::{straddle::Family, BitLinearMap};
    use jolt_field::F128;

    // keep: (c) overlapping lane columns and sparse weights sum by exact record ID.
    #[test]
    fn lane_columns_include_sparse_contributions() -> Result<(), RamPortError> {
        let words = [0, 1, 0, 1, 2, 3, 2, 5]
            .map(|record| ((17, record, 3, 7), F128::from_raw(5 + record as u128)));
        let fold = F128::from_raw(9);
        let memory = RamVirtualReads::new(&words, fold)?;
        assert_eq!(memory.others.len(), 2);
        for (record, expected) in [0, 0, 0, 8, 0, 10, 0].into_iter().enumerate() {
            let id = RamPortId {
                family: 17,
                record,
                port: 3,
                lane: 7,
            };
            assert_eq!(memory.weight(id), fold * F128::from_raw(expected));
        }
        Ok(())
    }

    // keep: (b) only non-scalar keys need sorting, even when their contributions overlap
    #[test]
    fn straddle_projection_borrows_pairs_and_sums_other_providers() -> Result<(), RamPortError> {
        let [load, store] = Family::ALL.map(Family::ram_port_id);
        let fold = F128::from_raw(123);
        let mut words = Vec::new();
        for family in [load, 17, store] {
            for record in 0..4 {
                for lane in 0..2 {
                    let key = (family, record, 0, lane);
                    words.push((key, F128::from_raw((family + 2 * record + lane) as u128)));
                    if family == 17 {
                        words.push((key, F128::from_raw(23)));
                    }
                }
            }
        }
        let memory = RamVirtualReads::new(&words, fold)?;
        assert_eq!(memory.others.len(), 16);
        assert_eq!(memory.straddles[0].as_flattened().as_ptr(), words.as_ptr());
        assert_eq!(
            memory.straddles[1].as_flattened().as_ptr(),
            words[24..].as_ptr()
        );
        let rows = (0..12).flat_map(|cycle| {
            let family = [store, load, 17][cycle % 3];
            (0..2).map(move |lane| {
                (
                    cycle,
                    RamPortWord {
                        id: RamPortId {
                            family,
                            record: cycle / 3,
                            port: 0,
                            lane,
                        },
                        address: lane,
                        access: RamPortAccess::Read { old: Some(0) },
                    },
                )
            })
        });
        let events = RamPortEvents::new(16, 2, rows)?;
        let lift = BitLinearMap::new(&[F128::from_raw(1); 64]);
        let projected = events.project_with_memory(&lift, Some(&memory));
        assert_eq!(projected.entries().len(), 24);
        for (index, entry) in projected.entries().iter().enumerate() {
            let (cycle, lane) = (index / 2, index % 2);
            let family = [store, load, 17][cycle % 3];
            assert_eq!(
                (entry.family, entry.cycle, entry.address),
                (family, cycle, lane)
            );
            let word = family + 2 * (cycle / 3) + lane;
            let bonus = if family == 17 { 23 } else { 0 };
            assert_eq!(entry.read, fold * F128::from_raw((word ^ bonus) as u128));
        }
        words.swap(1, 2);
        assert!(matches!(
            RamVirtualReads::new(&words, fold),
            Err(RamPortError::Shape)
        ));
        Ok(())
    }

    // keep: (c) executable port geometry either forms a readable group or returns an error.
    #[test]
    fn expanded_port_geometry_is_checked() {
        let word = RamPortWord {
            id: RamPortId {
                family: 0,
                record: 0,
                port: 0,
                lane: 0,
            },
            address: 0,
            access: RamPortAccess::Read { old: Some(3) },
        };
        for cycle in [0, 1, usize::MAX] {
            for address in [0, 1, usize::MAX] {
                for start in [0, 1, usize::MAX] {
                    let word = RamPortWord { address, ..word };
                    let starts = vec![(cycle, start)];
                    let events = RamPortEvents::from_expansion(1, 1, starts, vec![word]);
                    assert_eq!(
                        events.map(|events| events.at(cycle) == [word]).ok(),
                        (cycle == 0 && address == 0 && start == 0).then_some(true)
                    );
                }
            }
        }
        for starts in [[(0, 0), (1, 0)], [(1, 0), (0, 1)], [(0, 0), (1, 2)]] {
            assert!(RamPortEvents::from_expansion(2, 1, starts.to_vec(), vec![word; 2]).is_err());
        }
        if let Some(wide) = (u32::MAX as usize).checked_add(1) {
            let span = wide + 1;
            assert!(RamPortEvents::from_expansion(span, 1, vec![(wide, 0)], vec![word]).is_err());
            let word = RamPortWord {
                address: wide,
                ..word
            };
            assert!(RamPortEvents::from_expansion(1, span, vec![(0, 0)], vec![word]).is_err());
        }
    }
}
