use super::Group;
use jolt_field::F128;
use rayon::prelude::*;
use std::ops::Range;

/// One phase's grouping: the groups with entries and, group-major, the
/// entries and stores of each group in each cycle range.
pub(super) struct Plan {
    /// The first address bit above the phase; a group is `address >> shift`.
    pub(super) shift: usize,
    pub(super) groups: Vec<Group>,
    /// The position in `groups` of each group number, `u32::MAX` if empty.
    slots: Vec<u32>,
    /// The entry and store starts of interval `(group, range)` at
    /// `group * ranges + range`, followed by the totals.
    starts: Vec<[usize; 2]>,
    ranges: usize,
}
impl Plan {
    /// `counts[range * numbers + number]` holds the entries and stores of
    /// group `number` in `range`.
    pub(super) fn new(shift: usize, ranges: usize, counts: &[[u32; 2]]) -> Self {
        let numbers = counts.len() / ranges;
        let totals: Vec<[usize; 2]> = (0..numbers)
            .into_par_iter()
            .map(|number| {
                (0..ranges).fold([0, 0], |[entries, stores], range| {
                    let [e, s] = counts[range * numbers + number];
                    [entries + e as usize, stores + s as usize]
                })
            })
            .collect();
        let mut slots = vec![u32::MAX; numbers];
        let mut groups = Vec::new();
        let mut starts = Vec::new();
        let mut offset = [0, 0];
        for (number, total) in totals.into_iter().enumerate() {
            if total[0] == 0 {
                continue;
            }
            slots[number] = groups.len() as u32;
            groups.push(Group {
                number,
                entries: offset[0]..offset[0] + total[0],
                stores: offset[1]..offset[1] + total[1],
            });
            for range in 0..ranges {
                starts.push(offset);
                let [entries, stores] = counts[range * numbers + number];
                offset = [offset[0] + entries as usize, offset[1] + stores as usize];
            }
        }
        starts.push(offset);
        Self {
            shift,
            groups,
            slots,
            starts,
            ranges,
        }
    }

    pub(super) fn ranges(&self) -> usize {
        self.ranges
    }

    pub(super) fn totals(&self) -> [usize; 2] {
        self.starts[self.starts.len() - 1]
    }

    /// The position in `groups` of a group with entries.
    #[inline]
    pub(super) fn slot(&self, number: usize) -> usize {
        self.slots[number] as usize
    }

    pub(super) fn interval(&self, group: usize, range: usize) -> (Range<usize>, Range<usize>) {
        let index = group * self.ranges + range;
        let [entries, stores] = self.starts[index];
        let [entries_end, stores_end] = self.starts[index + 1];
        (entries..entries_end, stores..stores_end)
    }

    /// Every interval, group-major.
    pub(super) fn intervals(&self) -> impl Iterator<Item = (Range<usize>, Range<usize>)> + '_ {
        self.starts
            .windows(2)
            .map(|pair| (pair[0][0]..pair[1][0], pair[0][1]..pair[1][1]))
    }
}

/// The columns of one `(range, group)` interval; `routes` and `store_routes`
/// hold `later` routes per entry and per store.
pub(super) struct Sink<'a> {
    pub(super) weights: &'a mut [F128],
    pub(super) addresses: &'a mut [u32],
    pub(super) stores: &'a mut [u8],
    pub(super) routes: &'a mut [u32],
    pub(super) increments: &'a mut [F128],
    pub(super) store_routes: &'a mut [u32],
    pub(super) cursor: usize,
    pub(super) store_cursor: usize,
}
impl Sink<'_> {
    pub(super) fn split(self, entries: usize, stores: usize, later: usize) -> (Self, Self) {
        let (weights, weights_tail) = self.weights.split_at_mut(entries);
        let (addresses, addresses_tail) = self.addresses.split_at_mut(entries);
        let (flags, flags_tail) = self.stores.split_at_mut(entries);
        let (routes, routes_tail) = self.routes.split_at_mut(entries * later);
        let (increments, increments_tail) = self.increments.split_at_mut(stores);
        let (store_routes, store_routes_tail) = self.store_routes.split_at_mut(stores * later);
        (
            Self {
                weights,
                addresses,
                stores: flags,
                routes,
                increments,
                store_routes,
                cursor: 0,
                store_cursor: 0,
            },
            Self {
                weights: weights_tail,
                addresses: addresses_tail,
                stores: flags_tail,
                routes: routes_tail,
                increments: increments_tail,
                store_routes: store_routes_tail,
                cursor: 0,
                store_cursor: 0,
            },
        )
    }

    /// Appends an entry when there is exactly one later phase with one group,
    /// using register-resident entry and store counters instead of `Cursors`.
    #[inline(always)]
    pub(super) fn push_single_final(
        &mut self,
        address: usize,
        weight: F128,
        increment: Option<F128>,
        next_entry: &mut u32,
        next_store: &mut u32,
    ) {
        let slot = self.cursor;
        self.cursor = slot + 1;
        self.weights[slot] = weight;
        self.addresses[slot] = address as u32;
        let route = *next_entry;
        *next_entry = route.wrapping_add(1);
        self.routes[slot] = route;
        if let Some(increment) = increment {
            let store_slot = self.store_cursor;
            self.store_cursor = store_slot + 1;
            self.stores[slot] = 1;
            self.increments[store_slot] = increment;
            let store_route = *next_store;
            *next_store = store_route.wrapping_add(1);
            self.store_routes[store_slot] = store_route;
        } else {
            self.stores[slot] = 0;
        }
    }

    /// Appends an entry in cycle order and routes it, and its increment if
    /// any, to the next free slot of its group in each later phase.
    #[inline(always)]
    pub(super) fn push(
        &mut self,
        address: usize,
        weight: F128,
        increment: Option<F128>,
        later: &mut [Cursors],
    ) {
        let slot = self.cursor;
        self.cursor = slot + 1;
        self.weights[slot] = weight;
        self.addresses[slot] = address as u32;
        if let Some(increment) = increment {
            let store_slot = self.store_cursor;
            self.store_cursor = store_slot + 1;
            self.stores[slot] = 1;
            self.increments[store_slot] = increment;
            match later {
                [] => {}
                [c0] => {
                    let next = &mut c0.counts[address >> c0.shift];
                    self.routes[slot] = next[0];
                    next[0] = next[0].wrapping_add(1);
                    self.store_routes[store_slot] = next[1];
                    next[1] = next[1].wrapping_add(1);
                }
                [c0, c1] => {
                    let n0 = &mut c0.counts[address >> c0.shift];
                    let n1 = &mut c1.counts[address >> c1.shift];
                    self.routes[2 * slot] = n0[0];
                    self.routes[2 * slot + 1] = n1[0];
                    n0[0] = n0[0].wrapping_add(1);
                    n1[0] = n1[0].wrapping_add(1);
                    self.store_routes[2 * store_slot] = n0[1];
                    self.store_routes[2 * store_slot + 1] = n1[1];
                    n0[1] = n0[1].wrapping_add(1);
                    n1[1] = n1[1].wrapping_add(1);
                }
                _ => {
                    let count = later.len();
                    for (phase, cursors) in later.iter_mut().enumerate() {
                        let next = &mut cursors.counts[address >> cursors.shift];
                        self.routes[slot * count + phase] = next[0];
                        next[0] = next[0].wrapping_add(1);
                        self.store_routes[store_slot * count + phase] = next[1];
                        next[1] = next[1].wrapping_add(1);
                    }
                }
            }
        } else {
            self.stores[slot] = 0;
            match later {
                [] => {}
                [c0] => {
                    let next = &mut c0.counts[address >> c0.shift];
                    self.routes[slot] = next[0];
                    next[0] = next[0].wrapping_add(1);
                }
                [c0, c1] => {
                    let n0 = &mut c0.counts[address >> c0.shift];
                    let n1 = &mut c1.counts[address >> c1.shift];
                    self.routes[2 * slot] = n0[0];
                    self.routes[2 * slot + 1] = n1[0];
                    n0[0] = n0[0].wrapping_add(1);
                    n1[0] = n1[0].wrapping_add(1);
                }
                _ => {
                    let count = later.len();
                    for (phase, cursors) in later.iter_mut().enumerate() {
                        let next = &mut cursors.counts[address >> cursors.shift];
                        self.routes[slot * count + phase] = next[0];
                        next[0] = next[0].wrapping_add(1);
                    }
                }
            }
        }
    }
}

/// One range's next free entry and store slot in each group of a later phase.
pub(super) struct Cursors {
    pub(super) shift: usize,
    pub(super) counts: Vec<[u32; 2]>,
}
