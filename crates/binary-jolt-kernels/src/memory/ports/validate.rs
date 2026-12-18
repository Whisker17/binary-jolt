use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{Occupied, RamPortError, RamPortEvents, RamPortId, RamPortWord};

/// Linear scan threshold before a cycle with unsorted writers spills to a hash set.
const LINEAR_WRITERS_LIMIT: usize = 64;

/// Maximum distinct families tracked on the zero-allocation canonical fast path.
const MAX_FAST_FAMILIES: usize = 64;

/// Cap on `size_hint`-driven preallocation on the first accepted word (~256 KiB).
const INITIAL_RESERVE_CAP: usize = 4096;

struct CycleWriters {
    addresses: Vec<usize>,
    /// True while `addresses` is strictly increasing.
    sorted: bool,
    overflow: Option<HashSet<usize>>,
}

impl CycleWriters {
    fn new() -> Self {
        Self {
            addresses: Vec::new(),
            sorted: true,
            overflow: None,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.addresses.clear();
        self.sorted = true;
        self.overflow = None;
    }

    #[inline]
    fn insert(&mut self, address: usize) -> bool {
        if let Some(set) = &mut self.overflow {
            return set.insert(address);
        }
        if self.sorted {
            match self.addresses.last() {
                None => {
                    self.addresses.push(address);
                    return true;
                }
                Some(&last) if address > last => {
                    self.addresses.push(address);
                    return true;
                }
                Some(&last) if address == last => return false,
                Some(_) => {
                    if self.addresses.binary_search(&address).is_ok() {
                        return false;
                    }
                }
            }
        } else if self.addresses.contains(&address) {
            return false;
        }
        if self.addresses.len() >= LINEAR_WRITERS_LIMIT {
            let mut set = HashSet::with_capacity(self.addresses.len() + 1);
            set.extend(self.addresses.iter().copied());
            let _ = set.insert(address);
            self.overflow = Some(set);
        } else {
            self.sorted = false;
            self.addresses.push(address);
        }
        true
    }
}

#[derive(Clone, Copy)]
struct OpenRecord {
    cycle: usize,
    family: usize,
    /// Slot of `family` in `CanonicalTracker::families`; holds `record` as its max.
    family_slot: usize,
    record: usize,
    port: usize,
    base: usize,
    max_lane: usize,
}

enum FastStep {
    SamePort,
    NextPort,
    FreshRecord(Option<usize>),
    Fallback,
}

/// Certifies `Duplicate`, `RecordCycle`, and `PortBase` in O(1) when records
/// arrive in contiguous strictly-increasing `(record, port, lane)` runs per family.
struct CanonicalTracker {
    families: Vec<(usize, usize)>,
    open: Option<OpenRecord>,
}

impl CanonicalTracker {
    fn new() -> Self {
        Self {
            families: Vec::new(),
            open: None,
        }
    }

    #[inline]
    fn check(&self, cycle: usize, id: RamPortId) -> FastStep {
        if let Some(open) = self.open {
            if id.family == open.family {
                if id.record == open.record {
                    if cycle != open.cycle {
                        return FastStep::Fallback;
                    }
                    if id.port == open.port {
                        return if id.lane > open.max_lane {
                            FastStep::SamePort
                        } else {
                            FastStep::Fallback
                        };
                    }
                    return if id.port > open.port {
                        FastStep::NextPort
                    } else {
                        FastStep::Fallback
                    };
                }
                if id.record > open.record {
                    return FastStep::FreshRecord(Some(open.family_slot));
                }
                return FastStep::Fallback;
            }
        }
        if let Some((slot, &(_, max_record))) = self
            .families
            .iter()
            .enumerate()
            .find(|&(_, &(family, _))| family == id.family)
        {
            if id.record > max_record {
                FastStep::FreshRecord(Some(slot))
            } else {
                FastStep::Fallback
            }
        } else if self.families.len() < MAX_FAST_FAMILIES {
            FastStep::FreshRecord(None)
        } else {
            FastStep::Fallback
        }
    }

    #[inline]
    fn open_base(&self) -> usize {
        self.open.map_or(0, |open| open.base)
    }

    #[inline]
    fn advance_lane(&mut self, lane: usize) {
        if let Some(open) = &mut self.open {
            open.max_lane = lane;
        }
    }

    #[inline]
    fn advance_port(&mut self, port: usize, base: usize, lane: usize) {
        if let Some(open) = &mut self.open {
            open.port = port;
            open.base = base;
            open.max_lane = lane;
        }
    }

    #[inline]
    fn open_fresh(&mut self, slot: Option<usize>, cycle: usize, id: RamPortId, base: usize) {
        let family_slot = if let Some(slot) = slot {
            self.families[slot].1 = id.record;
            slot
        } else {
            let slot = self.families.len();
            self.families.push((id.family, id.record));
            slot
        };
        self.open = Some(OpenRecord {
            cycle,
            family: id.family,
            family_slot,
            record: id.record,
            port: id.port,
            base,
            max_lane: id.lane,
        });
    }
}

pub(super) fn build_events(
    cycles: usize,
    words: usize,
    events: impl IntoIterator<Item = (usize, RamPortWord)>,
) -> Result<RamPortEvents, RamPortError> {
    let mut data = Occupied::new(cycles, words);
    build_occupied(&mut data, events)?;
    Ok(RamPortEvents(
        (!data.words.is_empty()).then(|| Arc::new(data)),
    ))
}

fn build_occupied(
    data: &mut Occupied,
    events: impl IntoIterator<Item = (usize, RamPortWord)>,
) -> Result<(), RamPortError> {
    let mut events = events.into_iter();
    let mut writers = CycleWriters::new();
    let mut tracker = CanonicalTracker::new();
    let mut last_cycle: Option<usize> = None;

    while let Some((cycle, word)) = events.next() {
        data.check_word_after(last_cycle, cycle, word)?;
        let id = word.id;
        match tracker.check(cycle, id) {
            FastStep::SamePort => {
                let base = word
                    .address
                    .checked_sub(id.lane)
                    .ok_or(RamPortError::LaneBase {
                        id,
                        address: word.address,
                    })?;
                let expected = tracker.open_base();
                if expected != base {
                    return Err(RamPortError::PortBase {
                        id,
                        expected,
                        found: base,
                    });
                }
                tracker.advance_lane(id.lane);
            }
            FastStep::NextPort => {
                let base = word
                    .address
                    .checked_sub(id.lane)
                    .ok_or(RamPortError::LaneBase {
                        id,
                        address: word.address,
                    })?;
                tracker.advance_port(id.port, base, id.lane);
            }
            FastStep::FreshRecord(slot) => {
                let base = word
                    .address
                    .checked_sub(id.lane)
                    .ok_or(RamPortError::LaneBase {
                        id,
                        address: word.address,
                    })?;
                tracker.open_fresh(slot, cycle, id, base);
                if last_cycle != Some(cycle) {
                    data.starts.push((cycle, data.words.len()));
                    last_cycle = Some(cycle);
                    writers.clear();
                }
            }
            FastStep::Fallback => {
                return finish_general(data, writers, last_cycle, (cycle, word), events);
            }
        }
        if word.access.delta().is_some() && !writers.insert(word.address) {
            return Err(RamPortError::Writers {
                cycle,
                address: word.address,
            });
        }
        if data.words.is_empty() {
            let remaining = events.size_hint().0;
            if remaining > 0 {
                data.words
                    .reserve(remaining.saturating_add(1).min(INITIAL_RESERVE_CAP));
            }
        }
        data.words.push(word);
    }

    Ok(())
}

/// Streaming fallback for streams that deviate from canonical record order.
/// Seeds O(1) hash tables from the already-accepted canonical prefix and validates
/// remaining items one by one so invalid or infinite streams fail immediately.
fn finish_general(
    data: &mut Occupied,
    mut writers: CycleWriters,
    mut last_cycle: Option<usize>,
    first: (usize, RamPortWord),
    rest: impl Iterator<Item = (usize, RamPortWord)>,
) -> Result<(), RamPortError> {
    let mut ids = HashSet::with_capacity(data.words.len() + 1);
    let mut record_cycles = HashMap::with_capacity(data.starts.len() + 1);
    let mut port_bases = HashMap::with_capacity(data.starts.len() + 1);

    for (group_idx, &(cycle, start)) in data.starts.iter().enumerate() {
        let end = data
            .starts
            .get(group_idx + 1)
            .map_or(data.words.len(), |&(_, next)| next);
        for word in &data.words[start..end] {
            let id = word.id;
            let _ = ids.insert((id.family, id.record, id.port, id.lane));
            let _ = record_cycles.entry((id.family, id.record)).or_insert(cycle);
            let _ = port_bases
                .entry((id.family, id.record, id.port))
                .or_insert(word.address - id.lane);
        }
    }

    let mut push_checked =
        |cycle: usize, word: RamPortWord, checked: bool| -> Result<(), RamPortError> {
            if !checked {
                data.check_word_after(last_cycle, cycle, word)?;
            }
            let id = word.id;
            if !ids.insert((id.family, id.record, id.port, id.lane)) {
                return Err(RamPortError::Duplicate(id));
            }
            let expected = *record_cycles.entry((id.family, id.record)).or_insert(cycle);
            if expected != cycle {
                return Err(RamPortError::RecordCycle {
                    id,
                    expected,
                    found: cycle,
                });
            }
            let base = word
                .address
                .checked_sub(id.lane)
                .ok_or(RamPortError::LaneBase {
                    id,
                    address: word.address,
                })?;
            let expected = *port_bases
                .entry((id.family, id.record, id.port))
                .or_insert(base);
            if expected != base {
                return Err(RamPortError::PortBase {
                    id,
                    expected,
                    found: base,
                });
            }
            if last_cycle != Some(cycle) {
                data.starts.push((cycle, data.words.len()));
                last_cycle = Some(cycle);
                writers.clear();
            }
            if word.access.delta().is_some() && !writers.insert(word.address) {
                return Err(RamPortError::Writers {
                    cycle,
                    address: word.address,
                });
            }
            data.words.push(word);
            Ok(())
        };

    push_checked(first.0, first.1, true)?;
    for (cycle, word) in rest {
        push_checked(cycle, word, false)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        build_events, build_occupied, INITIAL_RESERVE_CAP, LINEAR_WRITERS_LIMIT, MAX_FAST_FAMILIES,
    };
    use crate::memory::ports::{
        Occupied, RamPortAccess, RamPortError, RamPortEvents, RamPortId, RamPortWord,
    };
    use std::collections::{BTreeMap, BTreeSet};
    use std::mem::size_of;
    use std::sync::Arc;

    fn reference_build(
        cycles: usize,
        words: usize,
        events: &[(usize, RamPortWord)],
    ) -> Result<RamPortEvents, RamPortError> {
        let mut data = Occupied::new(cycles, words);
        let mut ids = BTreeSet::new();
        let mut record_cycles = BTreeMap::new();
        let mut port_bases = BTreeMap::new();
        let mut writers = BTreeSet::new();
        for &(cycle, word) in events {
            let previous = data.starts.last().map(|&(j, _)| j);
            data.check_word(cycle, word)?;
            if !ids.insert(word.id) {
                return Err(RamPortError::Duplicate(word.id));
            }
            let id = word.id;
            let expected = *record_cycles.entry((id.family, id.record)).or_insert(cycle);
            if expected != cycle {
                return Err(RamPortError::RecordCycle {
                    id,
                    expected,
                    found: cycle,
                });
            }
            let base = word
                .address
                .checked_sub(id.lane)
                .ok_or(RamPortError::LaneBase {
                    id,
                    address: word.address,
                })?;
            let expected = *port_bases
                .entry((id.family, id.record, id.port))
                .or_insert(base);
            if expected != base {
                return Err(RamPortError::PortBase {
                    id,
                    expected,
                    found: base,
                });
            }
            if previous != Some(cycle) {
                data.starts.push((cycle, data.words.len()));
                writers.clear();
            }
            if word.access.delta().is_some() && !writers.insert(word.address) {
                return Err(RamPortError::Writers {
                    cycle,
                    address: word.address,
                });
            }
            data.words.push(word);
        }
        Ok(RamPortEvents(
            (!data.words.is_empty()).then(|| Arc::new(data)),
        ))
    }

    fn assert_matches_reference(cycles: usize, words: usize, events: &[(usize, RamPortWord)]) {
        let expected = reference_build(cycles, words, events);
        let actual = build_events(cycles, words, events.iter().copied());
        assert_eq!(actual.is_ok(), expected.is_ok(), "ok/err mismatch");
        match (actual, expected) {
            (Err(a), Err(e)) => assert_eq!(a, e),
            (Ok(a), Ok(e)) => {
                assert_eq!(a.0.is_some(), e.0.is_some(), "empty/non-empty mismatch");
                if let (Some(a), Some(e)) = (&a.0, &e.0) {
                    assert_eq!(a.shape, e.shape);
                    assert_eq!(a.starts, e.starts);
                    assert_eq!(a.words, e.words);
                }
            }
            _ => unreachable!(),
        }
    }

    fn word(
        family: usize,
        record: usize,
        port: usize,
        lane: usize,
        address: usize,
        write: bool,
    ) -> RamPortWord {
        RamPortWord {
            id: RamPortId {
                family,
                record,
                port,
                lane,
            },
            address,
            access: if write {
                RamPortAccess::Write {
                    old: Some(1),
                    delta: 2,
                }
            } else {
                RamPortAccess::Read { old: Some(1) }
            },
        }
    }

    // keep: (c) fast-path and fallback validation match the B-tree reference on all error precedences and non-canonical streams
    #[test]
    fn parity_with_reference_across_precedence_boundaries_and_fuzz() {
        let cases: &[&[(usize, RamPortWord)]] = &[
            &[],
            // Reversed lanes, reversed ports, decreasing records, interleaved families in one cycle.
            &[
                (0, word(0, 0, 0, 1, 11, true)),
                (0, word(0, 0, 0, 0, 10, true)),
            ],
            &[
                (0, word(0, 0, 1, 0, 20, false)),
                (0, word(0, 0, 0, 0, 10, true)),
            ],
            &[
                (0, word(0, 5, 0, 0, 10, false)),
                (1, word(0, 2, 0, 0, 10, false)),
            ],
            &[
                (0, word(0, 0, 0, 0, 10, false)),
                (0, word(1, 0, 0, 0, 20, false)),
                (0, word(0, 0, 0, 1, 11, false)),
            ],
            // Precedence: Duplicate beats RecordCycle, LaneBase, PortBase, Writers, and later Cycle/Address.
            &[
                (0, word(0, 0, 0, 1, 11, true)),
                (0, word(0, 0, 0, 1, 0, true)),
            ],
            &[
                (0, word(0, 0, 0, 1, 11, true)),
                (1, word(0, 0, 0, 1, 0, true)),
            ],
            &[
                (0, word(0, 0, 0, 0, 10, true)),
                (0, word(0, 0, 0, 0, 10, true)),
                (99, word(0, 1, 0, 0, 10, false)),
            ],
            // Precedence: RecordCycle beats LaneBase; LaneBase beats PortBase and Writers; PortBase beats Writers.
            &[
                (0, word(0, 0, 0, 0, 10, false)),
                (1, word(0, 0, 0, 1, 0, false)),
            ],
            &[
                (0, word(0, 0, 0, 0, 10, true)),
                (0, word(0, 0, 0, 2, 1, true)),
            ],
            &[
                (0, word(0, 0, 0, 0, 10, true)),
                (0, word(0, 0, 0, 1, 10, true)),
            ],
            // Earlier index error beats higher-priority error at a later index.
            &[
                (0, word(0, 0, 0, 0, 10, false)),
                (0, word(0, 0, 0, 1, 12, false)),
                (0, word(0, 0, 0, 0, 10, false)),
            ],
            // Reversed lanes with mismatched base preserve first-seen expected base.
            &[
                (0, word(0, 0, 0, 1, 16, false)),
                (0, word(0, 0, 0, 0, 14, false)),
            ],
        ];
        for case in cases {
            assert_matches_reference(8, 64, case);
        }

        // Exercise > MAX_FAST_FAMILIES fallback and > LINEAR_WRITERS_LIMIT sorted + unsorted + duplicate writers.
        let many_families: Vec<_> = (0..=MAX_FAST_FAMILIES + 4)
            .map(|f| (0, word(f, 0, 0, 0, f, false)))
            .collect();
        assert_matches_reference(4, 256, &many_families);

        let mut unsorted_writers: Vec<_> = (0..=LINEAR_WRITERS_LIMIT + 10)
            .rev()
            .enumerate()
            .map(|(i, addr)| (0, word(0, i, 0, 0, addr, true)))
            .collect();
        assert_matches_reference(4, 256, &unsorted_writers);
        unsorted_writers.push((0, word(0, unsorted_writers.len(), 0, 0, 5, true)));
        assert_matches_reference(4, 256, &unsorted_writers);

        // Deterministic seeded fuzzing over mixed valid and multi-error streams.
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        for _ in 0..400 {
            let len = next() % 20;
            let mut cycle = 0;
            let mut stream = Vec::with_capacity(len);
            for _ in 0..len {
                if next() % 3 == 0 {
                    cycle += next() % 3;
                } else if next() % 23 == 0 && cycle > 0 {
                    cycle -= 1;
                }
                let lane = next() % 4;
                let base = next() % 12;
                let address = if next() % 19 == 0 { 0 } else { base + lane };
                stream.push((
                    cycle,
                    word(
                        next() % 3,
                        next() % 4,
                        next() % 3,
                        lane,
                        address,
                        next() % 2 == 0,
                    ),
                ));
            }
            assert_matches_reference(10, 20, &stream);
        }
    }

    // keep: (b) streaming fallback rejects infinite and huge-hint invalid streams with bounded allocation
    #[test]
    fn duplicate_stream_rejects_immediately_without_buffering() {
        let repeated = word(0, 0, 0, 0, 10, false);

        // Item #1 fails Cycle before any buffer allocation despite a 16M size_hint.
        let mut rejected_first = Occupied::new(1, 32);
        assert_eq!(
            build_occupied(
                &mut rejected_first,
                std::iter::repeat_n((1, repeated), 1 << 24)
            ),
            Err(RamPortError::Cycle {
                cycle: 1,
                cycles: 1,
            }),
        );
        assert_eq!(rejected_first.words.capacity(), 0);
        assert_eq!(rejected_first.starts.capacity(), 0);

        // Item #2 fails Duplicate with preallocation capped at INITIAL_RESERVE_CAP (<= 256 KiB).
        let mut rejected_repeat_n = Occupied::new(1, 32);
        assert_eq!(
            build_occupied(
                &mut rejected_repeat_n,
                std::iter::repeat_n((0, repeated), 1 << 24)
            ),
            Err(RamPortError::Duplicate(repeated.id)),
        );
        assert!(rejected_repeat_n.words.capacity() <= INITIAL_RESERVE_CAP);
        assert!(rejected_repeat_n.words.capacity() * size_of::<RamPortWord>() <= 256 * 1024);

        let mut pulled = 0_usize;
        let mut rejected_infinite = Occupied::new(1, 32);
        let counted = std::iter::repeat((0, repeated)).inspect(|_| pulled += 1);
        assert_eq!(
            build_occupied(&mut rejected_infinite, counted),
            Err(RamPortError::Duplicate(repeated.id)),
        );
        assert_eq!(pulled, 2);
        assert!(rejected_infinite.words.capacity() <= INITIAL_RESERVE_CAP);
        assert!(rejected_infinite.words.capacity() * size_of::<RamPortWord>() <= 256 * 1024);
    }
}
