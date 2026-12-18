//! Composed soundness of the trace schedules with the binary-jolt front end: version 1
//! (public program) and version 2 (committed program, width 8) of
//! `scripts/binary_jolt_composition_bound.py`, reduced to the minimum average security
//! level, the largest `F_V`, and the most phases and grinding phases per parameter set.

mod cell;
#[cfg(feature = "test-utils")]
pub(crate) use cell::floor;
pub use cell::{certify_cell, CellBound, CellError, CellInventory, SegmentEnvelope};

use std::ops::Range;

use binary_jolt_arith::layout::{MAX_LOG_K_RAM, MIN_LOG_K_RAM};
use binary_jolt_arith::{Configuration, LOG_T_MAX};
use binary_jolt_verifier::grinding::phase::loss;
use binary_jolt_verifier::grinding::{GrindBits, PhaseTable, PlanEntry, RoundBatch};
use binary_jolt_verifier::whir::params::ParameterSet;
use num::bigint::BigUint;
use num::{Integer, One};
use rayon::prelude::*;

use crate::exact::{Dyadic, FIELD_BITS};
use crate::phases::Phase;
use crate::row::{Row, RowId};

/// Image exponents `m` of the committed program's memory image.
pub(crate) const IMAGE_EXPONENTS: Range<u32> = 2..27;

/// A phase sequence's error terms: `eta = max e / 2^g`, and `F_V`, the sum of each error
/// over 2 to the bits from its phase on; `k` phases, `g` of them grinding, `bits` bits.
#[derive(Clone, Debug)]
pub struct Bound {
    pub eta: Dyadic,
    pub fv: Dyadic,
    pub k: usize,
    pub g: usize,
    pub bits: u64,
}

impl Bound {
    pub(crate) fn of(phases: &[(u32, Dyadic)]) -> Self {
        Self::of_iter(phases.iter().cloned())
    }

    pub(crate) fn of_iter(phases: impl DoubleEndedIterator<Item = (u32, Dyadic)>) -> Self {
        let mut bound = Self {
            eta: Dyadic::zero(),
            fv: Dyadic::zero(),
            k: 0,
            g: 0,
            bits: 0,
        };
        for (bits, error) in phases.rev() {
            bound.k += 1;
            bound.g += usize::from(bits != 0);
            bound.eta = bound.eta.max(error.shr(u64::from(bits)));
            bound.bits += u64::from(bits);
            bound.fv = &bound.fv + &error.shr(bound.bits);
        }
        bound
    }

    /// The bound of this sequence followed by `next`: later grinding filters every
    /// earlier error.
    pub(crate) fn then(&self, next: &Self) -> Self {
        Self {
            eta: self.eta.clone().max(next.eta.clone()),
            fv: &self.fv.shr(next.bits) + &next.fv,
            k: self.k + next.k,
            g: self.g + next.g,
            bits: self.bits + next.bits,
        }
    }

    /// Componentwise maxima of `eta`, `F_V`, `k` and `g`.
    fn widen(&mut self, other: &Self) {
        if other.eta > self.eta {
            self.eta.clone_from(&other.eta);
        }
        if other.fv > self.fv {
            self.fv.clone_from(&other.fv);
        }
        self.k = self.k.max(other.k);
        self.g = self.g.max(other.g);
    }

    pub(crate) fn enclose(&mut self, other: &Self) {
        self.widen(other);
        self.bits = self.bits.min(other.bits);
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn repeated(bits: u32, error: Dyadic, count: usize) -> Self {
        if count == 0 {
            return Self::of(&[]);
        }
        let total_bits = u64::from(bits) * count as u64;
        let eta = error.shr(u64::from(bits));
        let fv = if count == 1 {
            eta.clone()
        } else if bits == 0 {
            Dyadic::new(error.num() * count, error.exp())
        } else {
            // The geometric sum is integral before dividing by 2^total_bits.
            let series =
                ((BigUint::one() << total_bits) - 1u32) / ((BigUint::one() << bits) - 1u32);
            Dyadic::new(error.num() * series, error.exp() + total_bits)
        };
        Self {
            eta,
            fv,
            k: count,
            g: usize::from(bits != 0) * count,
            bits: total_bits,
        }
    }

    pub fn of_phases(phases: &[Phase]) -> Self {
        Self::of(
            &phases
                .iter()
                .map(|p| (p.bits, p.error.clone()))
                .collect::<Vec<_>>(),
        )
    }

    fn empty() -> Self {
        Self::of(&[])
    }
}

fn h() -> Dyadic {
    Dyadic::units(1u32)
}

fn layouts() -> impl Iterator<Item = (usize, usize)> {
    (1..=Configuration::RV64I.max_log_bytecode())
        .flat_map(|b| (MIN_LOG_K_RAM..=MAX_LOG_K_RAM).map(move |a| (b, a)))
}

type PricedPhase = (u32, u64);

fn field_bound(phases: Vec<PricedPhase>) -> Bound {
    Bound::of(
        &phases
            .into_iter()
            .map(|(bits, loss)| (bits, Dyadic::units(loss)))
            .collect::<Vec<_>>(),
    )
}

fn bit_count(bits: Option<GrindBits>) -> u32 {
    bits.map_or(0, |bits| u32::from(bits.get()))
}

/// The common front end before and after the insertion point for `memory.image`.
/// On width-8 committed routes the column points share the following coefficient draws.
#[expect(clippy::expect_used, reason = "the native composition domain is valid")]
fn front_end_segments(t: u32, (b, a): (usize, usize), committed: bool) -> [Vec<PricedPhase>; 2] {
    let table = PhaseTable::new(t as usize, b, a, None).expect("native composition layout");
    let mut segments = [Vec::new(), Vec::new()];
    let mut side = 0;
    for entry in table.entries() {
        if committed
            && matches!(
                entry,
                PlanEntry::Rounds {
                    batch: RoundBatch::Value,
                    ..
                }
            )
        {
            side = 1;
        }
        price_native_entry(entry, &mut segments[side], None);
    }
    segments[side].push((0, 1));
    segments
}

fn price_native_entry(
    entry: &PlanEntry,
    segment: &mut Vec<PricedPhase>,
    mixing: Option<&mut Vec<PricedPhase>>,
) {
    match entry {
        PlanEntry::Phase { groups, bits, .. } => segment.push((bit_count(*bits), loss(groups))),
        PlanEntry::Rounds {
            batch,
            first,
            count,
            degree,
            bits,
        } => {
            if *first == 0 {
                let prelude = mixing.unwrap_or(segment);
                if matches!(
                    batch,
                    RoundBatch::Slots
                        | RoundBatch::Value
                        | RoundBatch::Bytecode
                        | RoundBatch::Reduction
                ) {
                    prelude.push((0, 1));
                }
                if *batch == RoundBatch::Value {
                    segment.push((0, 1));
                } else {
                    prelude.push((0, 1));
                }
            }
            segment.extend(std::iter::repeat_n(
                (bit_count(*bits), *degree as u64),
                *count,
            ));
        }
    }
}

#[cfg(feature = "test-utils")]
mod native;
#[cfg(feature = "test-utils")]
pub(crate) use native::{Native, Span};

/// The memory-image batch is independent of the trace layout.
#[expect(
    clippy::expect_used,
    reason = "the committed composition domain includes memory.image"
)]
fn image_phases(m: u32) -> Vec<PricedPhase> {
    let table = PhaseTable::new(1, 1, MIN_LOG_K_RAM, Some(m as usize)).expect("image geometry");
    let (count, degree, bits) = table
        .entries()
        .iter()
        .find_map(|entry| match *entry {
            PlanEntry::Rounds {
                batch: RoundBatch::Image,
                count,
                degree,
                bits,
                ..
            } => Some((count, degree, bits)),
            _ => None,
        })
        .expect("memory.image rounds");
    let mut phases = vec![(0, 1)];
    phases.extend(std::iter::repeat_n((bit_count(bits), degree as u64), count));
    phases
}

pub(crate) fn image_bounds() -> Vec<Bound> {
    IMAGE_EXPONENTS.map(image_phases).map(field_bound).collect()
}

/// The `traces` rows at an admitted execution exponent `1..=LOG_T_MAX`; auxiliary-set
/// rows and physical-only row exponents get no native front end.
pub(crate) fn execution_rows(rows: &[Row]) -> impl Iterator<Item = &Row> {
    rows.iter().filter(|row| {
        row.id.section() == "traces"
            && matches!(row.id, RowId::Trace { t, .. } if (1..=u32::from(LOG_T_MAX)).contains(&t))
    })
}

/// The version-1 front ends of a trace row: one per width-8 layout.
pub(crate) fn public_front_ends(t: u32) -> Vec<Bound> {
    layouts()
        .map(|layout| {
            let [all, _] = front_end_segments(t, layout, false);
            field_bound(all)
        })
        .collect()
}

/// The public program's average-case floor, `floor(1000 kappa_avg)` at `v = 2^21`
/// (`NATIVE_KAPPA['public']` of `scripts/binary_jolt_composition_bound.py`).
pub(crate) const PUBLIC_KAPPA_MILLI: u64 = COMMITTED_KAPPA_MILLI;

/// The committed program's average-case floor, `floor(1000 kappa_avg)` at `v = 2^30`
/// (`NATIVE_KAPPA['committed']` of `scripts/binary_jolt_composition_bound.py`).
pub(crate) const COMMITTED_KAPPA_MILLI: u64 = 127_133;

/// Whether a trace row composes with every public front end to `eta = 2^-128` and
/// `floor(1000 kappa_avg) >= PUBLIC_KAPPA_MILLI` at `v = 2^21`, with that floor.
pub(crate) fn public_floor(row: &Row, front_ends: &[Bound]) -> (bool, u64) {
    let bound = compose_public(row, front_ends);
    let milli = kappa_avg(&bound, 1 << 21).as_ref().map_or(0, milli_log2);
    (bound.eta == h() && milli >= PUBLIC_KAPPA_MILLI, milli)
}

pub(crate) struct Extremes<const N: usize> {
    pub bound: Bound,
    pub arg: [usize; N],
    pub k_arg: [usize; N],
    pub g_arg: [usize; N],
}

impl<const N: usize> Extremes<N> {
    fn new() -> Self {
        Self {
            bound: Bound::empty(),
            arg: [0; N],
            k_arg: [0; N],
            g_arg: [0; N],
        }
    }

    fn include(&mut self, next: Bound, arg: [usize; N]) {
        if next.fv > self.bound.fv {
            self.arg = arg;
        }
        if next.k > self.bound.k {
            self.k_arg = arg;
        }
        if next.g > self.bound.g {
            self.g_arg = arg;
        }
        self.bound.widen(&next);
    }
}

pub(crate) fn public_extremes(
    row: &Row,
    fronts: impl Iterator<Item = ((usize, usize), Bound)>,
) -> Extremes<2> {
    let commit = Bound::of_phases(&row.commit_phases());
    let opening = Bound::of_phases(&row.opening_phases(false));
    let mut out = Extremes::new();
    for ((b, a), front) in fronts {
        out.include(commit.then(&front).then(&opening), [b, a]);
    }
    out
}

fn compose_public(row: &Row, front_ends: &[Bound]) -> Bound {
    public_extremes(row, layouts().zip(front_ends.iter().cloned())).bound
}

pub(crate) fn committed_extremes<'a>(
    fronts: impl Iterator<Item = ((usize, usize), &'a Bound, &'a Bound)>,
    statics: &[(Bound, Bound)],
    images: &[Bound],
) -> Extremes<4> {
    let mut out = Extremes::new();
    for ((b, a), before, after) in fronts {
        for m in IMAGE_EXPONENTS.start..IMAGE_EXPONENTS.end.min(a as u32) {
            let b_s = 1 + b.max((m - 2) as usize);
            let image = &images[(m - IMAGE_EXPONENTS.start) as usize];
            let (commit, opening) = &statics[b_s - 2];
            out.include(
                commit.then(before).then(image).then(after).then(opening),
                [b, a, m as usize, b_s],
            );
        }
    }
    out
}

fn compose_committed(t: u32, statics: &[(Bound, Bound)], images: &[Bound]) -> Bound {
    let fronts: Vec<_> = layouts()
        .map(|layout| {
            let [before, after] = front_end_segments(t, layout, true).map(field_bound);
            (layout, before, after)
        })
        .collect();
    committed_extremes(
        fronts
            .iter()
            .map(|(layout, before, after)| (*layout, before, after)),
        statics,
        images,
    )
    .bound
}

/// The average-case security level of `(eta, F_V)` at `v` verifier queries, as the
/// greatest `q` (by 256 bisection steps between 1 and `2^140`) with `q B(1) <= 1` and
/// `B(q) <= 1`, where `B(q) = eta q + F_V + c (q + v)^2` and `c = 3/2^257 + 1/2^504`.
/// `3/2^257` is the Merkle term `c_r/2^256` with `c_r = 3/2`, which holds when at most
/// three Merkle roots end in one 128-byte rate block; the prover's e2e `roots` tests
/// measure three in every session kind and continuation role.
/// Returns `None` when even one query exceeds the bound.
fn kappa_avg(bound: &Bound, v: u64) -> Option<Dyadic> {
    security_level(bound, v, true)
}

pub(crate) fn security_level(bound: &Bound, v: u64, average: bool) -> Option<Dyadic> {
    solve(bound, v, 10, average).map(|(q, _, _)| q)
}

/// Return the feasible query budget and both left sides
/// Q B(1), B(Q) at the largest complete squeeze in the profile.
#[cfg(feature = "test-utils")]
pub(crate) fn endpoints(bound: &Bound, v: u64, blocks: u64) -> Option<(Dyadic, Dyadic, Dyadic)> {
    solve(bound, v, blocks, true)
}

fn solve(bound: &Bound, v: u64, blocks: u64, average: bool) -> Option<(Dyadic, Dyadic, Dyadic)> {
    let capacity = if blocks <= 10 {
        Dyadic::new(BigUint::one(), 504)
    } else {
        Dyadic::new(BigUint::from(blocks).pow(2), 511)
    };
    let c = &Dyadic::new(3u32.into(), 257) + &capacity;
    let v = Dyadic::new(v.into(), 0);
    let one = Dyadic::new(BigUint::one(), 0);
    let at = |q: &Dyadic| {
        let shifted = q + &v;
        &(&(&bound.eta * q) + &bound.fv) + &(&c * &(&shifted * &shifted))
    };
    let at_one = at(&one);
    let ok = |q: &Dyadic| {
        if average {
            q * &at_one <= one && at(q) <= one
        } else {
            q * &at(q) <= one
        }
    };
    let (mut lo, mut hi) = (one.clone(), Dyadic::new(BigUint::one() << 140, 0));
    if !ok(&lo) {
        return None;
    }
    assert!(!ok(&hi), "the security level is below 140 bits");
    for _ in 0..256 {
        let mid = (&lo + &hi).shr(1);
        if ok(&mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let small = &lo * &at_one;
    let large = at(&lo);
    Some((lo, small, large))
}

/// `floor(1000 log2(x))` for `x >= 1`, exactly: `floor(log2(num^1000)) - 1000 exp`.
pub(crate) fn milli_log2(x: &Dyadic) -> u64 {
    num::pow::pow(x.num().clone(), 1000).bits() - 1 - 1000 * x.exp()
}

/// `floor(1000 log2(x)) / 1000` for `x >= 1`.
pub(crate) fn trunc3_log2(x: &Dyadic) -> String {
    let scaled = milli_log2(x);
    format!("{}.{:03}", scaled / 1000, scaled % 1000)
}

/// `2^128 F_V` rounded half to even at `places` decimals.
pub(crate) fn scaled_decimals(fv: &Dyadic, places: u32) -> String {
    let scale = BigUint::from(10_u32).pow(places);
    let n = fv.num() * &scale;
    let field = u64::from(FIELD_BITS);
    let rounded = if fv.exp() <= field {
        n << (field - fv.exp())
    } else {
        let shift = fv.exp() - field;
        let whole = &n >> shift;
        let rest = &n - (&whole << shift);
        let half = BigUint::one() << (shift - 1);
        if rest > half || rest == half && whole.bit(0) {
            whole + 1u32
        } else {
            whole
        }
    };
    let (int, frac) = rounded.div_rem(&scale);
    format!("{int}.{frac:0>width$}", width = places as usize)
}

/// `2^128 F_V` rounded half to even at six decimals.
pub fn scaled_six(fv: &Dyadic) -> String {
    scaled_decimals(fv, 6)
}

/// One report line per parameter set.
pub struct ComposeRow {
    pub set: ParameterSet,
    pub public: (Dyadic, u32),
    pub committed: (Dyadic, u32),
    pub public_eta: Dyadic,
    pub committed_eta: Dyadic,
    pub fv: Dyadic,
    pub k: usize,
    pub g: usize,
}

/// Composes every Johnson trace row (`traces`, one per `(t, set)`) with the front end.
/// `statics(row)` gives, at `b_s = 2..=29`, the commit bound of the trace source of the
/// row's committed-mode opening and the opening's bound.
#[expect(clippy::expect_used, reason = "every set has trace rows")]
pub fn compose(
    traces: &[&Row],
    statics: impl Fn(&Row) -> Vec<(Bound, Bound)> + Sync,
    sets: &[ParameterSet],
) -> Vec<ComposeRow> {
    let images = image_bounds();
    // Per row: version 1 (public program) and version 2 (committed program) extremes.
    let rows: Vec<(u32, ParameterSet, [Bound; 2])> = traces
        .par_iter()
        .with_max_len(1)
        .map(|row| {
            let RowId::Trace { t, set, .. } = row.id else {
                unreachable!("trace rows")
            };
            let public = compose_public(row, &public_front_ends(t));
            let committed = compose_committed(t, &statics(row), &images);
            (t, set, [public, committed])
        })
        .collect();
    sets.iter()
        .map(|&set| {
            let mine: Vec<_> = rows.iter().filter(|r| r.1 == set).collect();
            let least = |version: usize, v: u64| {
                mine.iter()
                    .map(|r| {
                        let queries = kappa_avg(&r.2[version], v)
                            .expect("native composition allows at least one query");
                        (queries, r.0)
                    })
                    .min()
                    .expect("every set has trace rows")
            };
            let max_eta = |version: usize| {
                mine.iter()
                    .map(|r| r.2[version].eta.clone())
                    .max()
                    .expect("every set has trace rows")
            };
            let mut widest = Bound::empty();
            for bound in mine.iter().flat_map(|r| &r.2) {
                widest.widen(bound);
            }
            ComposeRow {
                set,
                public: least(0, 1 << 21),
                committed: least(1, 1 << 30),
                public_eta: max_eta(0),
                committed_eta: max_eta(1),
                fv: widest.fv,
                k: widest.k,
                g: widest.g,
            }
        })
        .collect()
}

impl ComposeRow {
    /// `| set | public | at log T | committed | at log T | max 2^128 F_V | K | |G| |`.
    pub fn line(&self) -> String {
        format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            self.set.name(),
            trunc3_log2(&self.public.0),
            self.public.1,
            trunc3_log2(&self.committed.0),
            self.committed.1,
            scaled_six(&self.fv),
            self.k,
            self.g
        )
    }
}

pub const COMPOSE_HEADER: &str = "| set | public min k_avg (v=2^21) | at log T | committed min k_avg (v=2^30) | at log T | max 2^128 F_V | K | |G| |\n|:--|--:|--:|--:|--:|--:|--:|--:|";

#[cfg(test)]
mod parity_tests {
    use binary_jolt_arith::layout::chunk_counts;
    use binary_jolt_arith::Layout;
    use binary_jolt_verifier::grinding::{FrontEndSite, PhaseTable, RoundBatch};
    use binary_jolt_verifier::proof::geometry_for_layout;

    // keep: (c) the independent composition oracle follows the native front-end ledger
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "every sampled width-eight layout is admitted"
    )]
    fn native_rounds_match_phase_table() {
        let batches = [
            RoundBatch::Outer,
            RoundBatch::Slots,
            RoundBatch::Cycles,
            RoundBatch::Read,
            RoundBatch::Value,
            RoundBatch::Bytecode,
            RoundBatch::Reduction,
        ];
        for (t, b, a, image) in [(4, 4, 5, None), (12, 20, 20, Some(4)), (22, 20, 17, None)] {
            let (db, da) = chunk_counts(b, a).unwrap();
            let expected = [
                (6 + t, 3),
                (17, 2),
                (t, 5),
                (a + t, 3),
                (t, 4),
                (b, 2),
                (t, (db + 1).max(da + 1).max(3)),
            ];
            let layout = Layout::new(b, a, 0).unwrap();
            let geometry = geometry_for_layout(t, &layout, image).unwrap();
            let table = PhaseTable::new(t, b, a, image).unwrap();
            for (batch, (count, degree)) in batches.into_iter().zip(expected) {
                let (_, native) = geometry.hosts().find(|&(owner, _)| owner == batch).unwrap();
                assert!(native
                    .degree_schedule()
                    .degrees()
                    .eq(std::iter::repeat_n(degree, count)));
                let bits = table
                    .nonce_sites()
                    .filter(|&(site, _)| {
                        matches!(site, FrontEndSite::Round { batch: owner, .. } if owner == batch)
                    })
                    .map(|(_, bits)| u32::from(bits.get()));
                assert!(bits.eq(std::iter::repeat_n((degree - 1).bit_width(), count)));
            }
        }
    }
}
