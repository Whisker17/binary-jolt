//! Honest straddle origins and the records replayed against the key's initial RAM.

use super::harness::Key;
use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
use binary_jolt_arith::straddle::{Family, Pair};
use binary_jolt_arith::AccessKind;
use binary_jolt_prover::stages::link::ports::{straddle_record, PortRecord};
use binary_jolt_verifier::stages::reduce::ports::{
    delta_words, result_word, TileTable, WordSource,
};

/// The load pairs exercised: every width class, a sign-extending kind and a discard kind.
pub const LOADS: [usize; 5] = [0, 4, 12, 20, 25];
/// The store pairs exercised: SH at 7, SW at 6 and SD at 1.
pub const STORES: [usize; 3] = [0, 2, 4];
/// The first store word. Words 28–31 are writable: outside the key's
/// protected words and its I/O words.
const STORE_BASE: usize = 28;

#[derive(Clone, Debug)]
pub struct Scenario {
    pub origins: [Vec<Origin>; 2],
    /// Per family in `Family::ALL` order, its records when occupied.
    pub records: [Option<Vec<PortRecord>>; 2],
    /// `m_P` per family.
    pub bits: [usize; 2],
    pub zero_live: Option<(Family, usize)>,
    /// The RAM after the accesses so far, in access order.
    ram: Vec<u64>,
}

#[derive(Clone, Copy, Debug)]
pub struct Origin {
    pub cycle: usize,
    pub kind: AccessKind,
    pub address: u64,
    pub register: u64,
    pub old: [u64; 2],
}

impl Scenario {
    /// A fixture with the default accesses of each occupied family.
    pub fn new(key: &Key, occupancy: [bool; 2]) -> Self {
        let checked = key.checked();
        let mut ram = vec![0; 1 << checked.log_K_ram()];
        for (word, value) in key.initial_ram() {
            ram[word as usize] = value;
        }
        let mut scenario = Self {
            origins: [Vec::new(), Vec::new()],
            records: occupancy.map(|occupied| occupied.then(Vec::new)),
            bits: [3, 3],
            zero_live: None,
            ram,
        };
        if occupancy[0] {
            for (call, &pair) in LOADS.iter().enumerate() {
                scenario.access(Family::StraddleLoad, pair, 1 + 2 * call, 1 + 2 * call, 0);
            }
        }
        if occupancy[1] {
            for (call, &pair) in STORES.iter().enumerate() {
                scenario.access(
                    Family::StraddleStore,
                    pair,
                    2 + 2 * call,
                    STORE_BASE + call,
                    0x0123_4567_89ab_cdef ^ call as u64,
                );
            }
        }
        scenario
    }

    /// The two words at word index `base` now; a word past RAM reads zero.
    pub fn old(&self, base: usize) -> [u64; 2] {
        [0, 1].map(|lane| self.ram.get(base + lane).copied().unwrap_or_default())
    }

    /// Appends the record of `family`'s pair `pair` at `cycle` and word
    /// `base`, and writes its trace row: a load's register gets the loaded
    /// value, a store's source register holds `source` and its native
    /// increment is zero. A store's increments update the RAM.
    pub fn access(&mut self, family: Family, pair: usize, cycle: usize, base: usize, source: u64) {
        let index = Family::ALL
            .iter()
            .position(|&other| other == family)
            .unwrap();
        let old = self.old(base);
        let record = straddle_record(family, pair, cycle, base, old, source);
        if family == Family::StraddleStore {
            for (lane, delta) in increments(&record).into_iter().enumerate() {
                self.ram[base + lane] ^= delta;
            }
        }
        self.records[index].as_mut().unwrap().push(record);
        let access = family.pairs()[pair];
        let address = 8 * base as u64 + u64::from(access.offset);
        let register = match family {
            Family::StraddleLoad => result_word(access, old),
            Family::StraddleStore => source,
        };
        self.origins[index].push(Origin {
            cycle,
            kind: access.kind,
            address,
            register,
            old,
        });
    }

    pub fn placed(&self, family: Family) -> (TileTable, Vec<PortRecord>) {
        let records = self.records[family as usize].as_ref().unwrap();
        let mut by_class = vec![Vec::new(); family.pairs().len()];
        for record in records {
            by_class[record.flavour.unwrap()].push(record);
        }
        let spare = (1 << self.bits[family as usize]) - records.len() as u32;
        let entries =
            family
                .pairs()
                .iter()
                .zip(&by_class)
                .enumerate()
                .filter_map(|(h, (&pair, rows))| {
                    let count = rows.len() as u32;
                    let capacity = count + if h == 0 { spare } else { 0 };
                    let live = if self.zero_live == Some((family, h)) {
                        0
                    } else {
                        count
                    };
                    (capacity > 0).then(|| {
                        RecordEntry::new(RecordType::straddle(pair).unwrap(), capacity, Some(live))
                            .unwrap()
                    })
                });
        let entries = RecordEntries::new(entries).unwrap();
        let tiles = TileTable::straddle(&entries, family).unwrap();
        let kind = RecordType::straddle(family.pairs()[0]).unwrap().family();
        let mut ordered = Vec::with_capacity(records.len());
        for tile in entries.class_tiles(kind).unwrap().tiles() {
            let (RecordType::StraddleLoad(h) | RecordType::StraddleStore(h)) = tile.class_id else {
                panic!("unexpected scalar class")
            };
            let start = tile.local_start as usize;
            let rows = &by_class[usize::from(h)][start..start + (1 << tile.log_size)];
            ordered.extend(rows.iter().copied().cloned());
        }
        if let Some((kind, pair)) = self.zero_live {
            if kind == family {
                ordered.extend(by_class[pair].iter().copied().cloned());
            }
        }
        (tiles, ordered)
    }

    pub fn stores(&mut self) -> &mut Vec<PortRecord> {
        self.records[1].as_mut().unwrap()
    }
}

impl Origin {
    pub fn expected_delta(self) -> [u64; 2] {
        let pair = Pair {
            kind: self.kind,
            offset: (self.address % 8) as u8,
        };
        delta_words(pair, self.old, self.register)
    }
}

/// The two increments supplied to the RAM replay.
pub fn increments(record: &PortRecord) -> [u64; 2] {
    let [(WordSource::Delta(0), delta)] = record.words.as_slice() else {
        panic!("store must commit exactly its two increments")
    };
    [delta[0], delta[1]]
}
