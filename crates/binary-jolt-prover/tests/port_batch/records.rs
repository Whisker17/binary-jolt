//! Fixture records for each family and the bound values the RAM batches would
//! send for them, from RAM semantics: addresses, words before and after each
//! call, cycles and selectors.

use binary_jolt_prover::stages::link::ports::PortRecord;
use binary_jolt_verifier::points::{equality_table, lift};
use binary_jolt_verifier::stages::reduce::ports::{
    PortFamily, PortPoints, PushedWeight, Selector, VirtualView, WordSource,
};
use jolt_field::{Zero, F128};

pub fn random_fields(mut state: u128) -> impl Iterator<Item = F128> {
    std::iter::from_fn(move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        Some(F128::from_raw(state))
    })
}

/// The RAM word at `address` before any call.
fn before(address: usize) -> u64 {
    (address as u64 ^ 0x9e37_79b9).wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn output(call: usize, lane: usize) -> u64 {
    ((call * 64 + lane) as u64 ^ 0x51ed).wrapping_mul(0xd6e8_feb8_6659_fd93)
}

/// The RAM word a Keccak record's write leaves at `address`.
fn written(address: usize) -> u64 {
    (address as u64 ^ 0x51ed_0000).wrapping_mul(0xd6e8_feb8_6659_fd93)
}

/// The RAM word a record's write leaves at `address` for lane `lane`.
pub type After = fn(usize, usize, usize) -> u64;

fn out(call: usize, words: usize) -> Vec<u64> {
    (0..words).map(|lane| output(call, lane)).collect()
}

/// Two records over one partition, valued against the RAM before any call.
pub fn keccak() -> (Vec<PortRecord>, After) {
    (
        [keccak_record(0), keccak_record(1)].into(),
        |_, _, address| written(address),
    )
}

fn keccak_record(flavour: usize) -> PortRecord {
    let (bases, port, width) = match flavour {
        0 => (vec![7, 0], 0, 25),
        1 => (vec![5, 10], 0, 25),
        2 => (vec![1, 9, 20], 2, 4),
        3 => (vec![3, 12, 28], 2, 4),
        _ => unreachable!("fixture flavour"),
    };
    let base = bases[port];
    let delta: Vec<_> = (base..base + width)
        .map(|address| before(address) ^ written(address))
        .collect();
    PortRecord {
        flavour: Some(flavour % 2),
        cycle: flavour + 1,
        bases,
        words: vec![(WordSource::Increment(port), delta.into())],
    }
}

/// One Keccak flavour alone, as record 0.
pub fn single(flavour: usize) -> (Vec<PortRecord>, After) {
    (vec![keccak_record(flavour)], |_, _, address| {
        written(address)
    })
}

/// `live` `MULMOD` records over a RAM of at least 32 words.
pub fn mulmod(live: usize) -> (Vec<PortRecord>, After) {
    let records = ([[5, 9, 27], [0, 4, 28], [14, 12, 20]]
        .into_iter()
        .enumerate())
    .take(live)
    .map(|(call, bases)| PortRecord {
        flavour: Some(0),
        cycle: 1 + 2 * call,
        bases: bases.to_vec(),
        words: vec![(WordSource::Increment(2), out(call, 4).into())],
    })
    .collect();
    (records, |call, lane, address| {
        before(address) ^ output(call, lane)
    })
}

/// The draws of earlier batches a family's members read.
pub struct Earlier {
    pub points: PortPoints,
    pub virtual_fold: F128,
    /// `ω_{P,π}` is `eq(pushed[π], ·)` over the lane and record cube.
    pub pushed: Vec<Vec<F128>>,
}

/// The values the RAM batches bind for a family.
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    pub access: F128,
    pub written: Option<F128>,
    pub protected: Option<F128>,
    pub residual: Option<F128>,
}

/// The RAM batch points shared by every family of a statement.
pub fn points((log_T, log_K_ram): (usize, usize), seed: u128) -> PortPoints {
    let mut random = random_fields(seed);
    let mut take = |n| random.by_ref().take(n).collect::<Vec<_>>();
    PortPoints {
        straddle: None,
        a_ram: take(log_K_ram),
        r_bit: take(6),
        r_4: take(log_T),
        r_5: take(log_T),
        r_3: None,
    }
}

impl Earlier {
    pub fn new(family: &PortFamily, points: PortPoints, seed: u128) -> Self {
        let mut random = random_fields(seed);
        let mut take = |n| random.by_ref().take(n).collect::<Vec<_>>();
        let width = family.lane_bits() + family.records;
        let virtual_fold = take(1)[0];
        let pushed = (0..family.lowering.ports()).map(|_| take(width)).collect();
        Self {
            points,
            virtual_fold,
            pushed,
        }
    }

    pub fn pushed_tables(&self) -> Vec<Vec<F128>> {
        self.pushed
            .iter()
            .map(|point| equality_table(point).unwrap())
            .collect()
    }

    pub fn view<'a>(&self, pushed: &'a dyn PushedWeight) -> VirtualView<'a> {
        VirtualView {
            fold: self.virtual_fold,
            pushed,
        }
    }

    /// Computes the read and write shares directly from `records`.
    pub fn bind(
        &self,
        family: &PortFamily,
        records: &[PortRecord],
        after: After,
        protected: bool,
    ) -> Bound {
        let points = &self.points;
        let [ram, r_4, r_5] =
            [&points.a_ram, &points.r_4, &points.r_5].map(|p| equality_table(p).unwrap());
        let pushed = self.pushed_tables();
        let mut access = F128::zero();
        let (mut written, mut held, mut residual) = (F128::zero(), F128::zero(), F128::zero());
        for (call, record) in records.iter().enumerate() {
            for (flavour, port, lowering) in family.lowering.active() {
                let selected = match &family.selector {
                    Selector::Flags => record.flavour == Some(flavour),
                    Selector::Tiles(tiles) => tiles.selects(tiles.class(), call),
                };
                if !selected {
                    continue;
                }
                for lane in 0..lowering.words {
                    let row = lane + (call << family.lane_bits());
                    let address = record.bases[port] + lane;
                    let delta =
                        lift(before(address) ^ after(call, lane, address), &points.r_bit).unwrap();
                    let weight = self.virtual_fold * pushed[port][row];
                    access += weight * ram[address] * r_4[record.cycle];
                    if lowering.increment.is_some() {
                        written += delta * ram[address] * r_5[record.cycle];
                        held += delta * ram[address] * r_4[record.cycle];
                        if lowering.output.is_some() {
                            residual += delta * pushed[port][row];
                        }
                    }
                }
            }
        }
        let writes = family.lowering.writes();
        Bound {
            access,
            written: writes.then_some(written),
            protected: (writes && protected).then_some(held),
            residual: family.lowering.increment_residual().then_some(residual),
        }
    }
}
