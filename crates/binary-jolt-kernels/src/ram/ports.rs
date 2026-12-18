use super::entries::CycleEq;
use super::protection::Protection;
use super::{bind_pair, eq_round, zeroed, RamError, ZERO};
use crate::memory::ports::{RamPortEntry, RamPortProjection, RamVirtualReads};
use crate::memory::{AddressWeights, MemoryTrace, RamPortEvents, MAX_ADDRESS_BITS};
use crate::par::piece_len;
use crate::round::RoundError;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::BitLinearMap;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::{eq_index, GruenSplitEqPolynomial, PointRef};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;

const ONE: F128 = F128::from_raw(1);

/// Scoped RAM occurrences and read targets from one replayed trace.
pub struct RamReadPorts<'a> {
    pub events: &'a RamPortEvents,
    pub memory: Option<RamVirtualReads<'a>>,
    pub protection: Option<&'a RamPortProtection<'a>>,
    /// Low-coordinate-first address separation point, required for protected port writes.
    pub q: Option<&'a [F128]>,
}

/// The union of checked RAM intervals and its protected read coefficient.
pub struct RamPortProtection<'a> {
    address_bits: usize,
    ranges: Cow<'a, [Range<u64>]>,
    gamma: F128,
}

impl<'a> RamPortProtection<'a> {
    /// Rejects reversed and out-of-domain intervals. Adjacent and overlapping
    /// intervals are merged so each protected word contributes exactly once.
    pub fn new(
        address_bits: usize,
        ranges: &'a [Range<u64>],
        gamma: F128,
    ) -> Result<Self, RamError> {
        if !(1..=MAX_ADDRESS_BITS).contains(&address_bits) {
            return Err(RamError::AddressBits {
                bits: address_bits,
                supported: MAX_ADDRESS_BITS,
            });
        }
        let bound = 1_u64 << address_bits;
        for range in ranges {
            if range.start > range.end || range.end > bound {
                return Err(RamError::ProtectionRange {
                    start: range.start,
                    end: range.end,
                    bound,
                });
            }
        }
        let ranges = if ranges.iter().all(|range| !range.is_empty())
            && ranges.windows(2).all(|pair| pair[0].end < pair[1].start)
        {
            Cow::Borrowed(ranges)
        } else {
            let mut sorted: Vec<_> = ranges
                .iter()
                .filter(|range| !range.is_empty())
                .cloned()
                .collect();
            sorted.sort_unstable_by_key(|range| range.start);
            let mut merged: Vec<Range<u64>> = Vec::with_capacity(sorted.len());
            for range in sorted {
                if let Some(previous) = merged
                    .last_mut()
                    .filter(|previous| range.start <= previous.end)
                {
                    previous.end = previous.end.max(range.end);
                } else {
                    merged.push(range);
                }
            }
            Cow::Owned(merged)
        };
        Ok(Self {
            address_bits,
            ranges,
            gamma,
        })
    }

    pub fn parameters(&self) -> (&[Range<u64>], F128) {
        (&self.ranges, self.gamma)
    }
}

impl<'a> RamReadPorts<'a> {
    /// Checks the projection domain and the separation point.
    pub fn project(
        self,
        cycles: usize,
        address_bits: usize,
        lift: &BitLinearMap<F128>,
    ) -> Result<(RamPortProjection, Option<&'a [F128]>), RamError> {
        if let Some(protection) = self.protection {
            if protection.address_bits != address_bits {
                return Err(RamError::ProtectionDomain {
                    expected: address_bits,
                    actual: protection.address_bits,
                });
            }
        }
        if !self.events.is_empty() {
            let words = u32::try_from(address_bits)
                .ok()
                .and_then(|bits| 1_usize.checked_shl(bits))
                .ok_or(RamError::AddressBits {
                    bits: address_bits,
                    supported: usize::BITS as usize - 1,
                })?;
            self.events.validate_shape(cycles, words)?;
        }
        let projection = self.events.project_with_memory(lift, self.memory.as_ref());
        let q = check_port_q(
            self.q,
            address_bits,
            self.protection.is_some() && projection.has_writers(),
        )?;
        Ok((projection, q))
    }

    /// Projects checked host replay rows for a chronological RAM read. A lift at
    /// a singular bit point cannot establish that a native increment was zero.
    pub fn project_with_native(
        self,
        memory: &MemoryTrace,
        native_inc: &[u64],
        lift: &BitLinearMap<F128>,
    ) -> Result<(RamPortProjection, Option<&'a [F128]>), RamError> {
        let cycles = memory.cycles();
        if native_inc.len() != cycles {
            return Err(RamError::IncLength {
                expected: cycles,
                actual: native_inc.len(),
            });
        }
        self.project_native_checked(memory, native_inc, lift)
    }

    pub(super) fn project_native_checked(
        self,
        memory: &MemoryTrace,
        native_inc: &[u64],
        lift: &BitLinearMap<F128>,
    ) -> Result<(RamPortProjection, Option<&'a [F128]>), RamError> {
        let (projection, q) = self.project(memory.cycles(), memory.address_bits(), lift)?;
        let native_store = projection
            .entries()
            .par_iter()
            .find_first(|row| memory.register_store.store(row.cycle) && native_inc[row.cycle] != 0);
        if let Some(row) = native_store {
            return Err(RamError::PortNativeStore { cycle: row.cycle });
        }
        Ok((projection, q))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct RamPortValues {
    pub family: usize,
    pub ra: F128,
    pub wa: Option<F128>,
}

/// Unbound per-cycle write increments after binding the read address and bit points.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct RamPortWriteColumn {
    pub family: usize,
    /// Increasing local cycles with their address-weighted increments.
    pub values: Vec<(usize, F128)>,
}

pub(super) fn port_rows<'a>(
    remaining: &mut &'a [RamPortEntry],
    cycle: usize,
) -> &'a [RamPortEntry] {
    let count = remaining
        .iter()
        .take_while(|row| row.cycle == cycle)
        .count();
    let (rows, tail) = remaining.split_at(count);
    *remaining = tail;
    rows
}

pub(super) fn port_reads(rows: &[RamPortEntry]) -> impl Iterator<Item = (usize, F128)> + '_ {
    rows.iter()
        .filter(|row| row.read != ZERO)
        .map(|row| (row.address, row.read))
}

pub(super) fn port_writes(rows: &[RamPortEntry]) -> impl Iterator<Item = (usize, F128)> + '_ {
    rows.iter()
        .filter_map(|row| Some((row.address, row.write?)))
}

pub(super) struct AddressPorts {
    projection: RamPortProjection,
    writers: Option<WriterProtection>,
}

struct WriterProtection {
    q: Vec<F128>,
    prefix: F128,
    // Address projection of WA weighted by the Boolean cycle equality.
    writes: Sparse,
}

impl AddressPorts {
    pub(super) fn new(projection: RamPortProjection, eq: &CycleEq, q: Option<&[F128]>) -> Self {
        let writers = q.map(|q| WriterProtection {
            q: q.to_vec(),
            prefix: ONE,
            writes: Sparse(sum_by_address(projection.entries(), |row| {
                Some((row.address, row.write? * eq.at(row.cycle)))
            })),
        });
        Self {
            projection,
            writers,
        }
    }

    pub(super) fn rows(&self) -> &[RamPortEntry] {
        self.projection.entries()
    }

    pub(super) fn bind(&mut self, round: usize, r: F128) {
        if let Some(writers) = &mut self.writers {
            let q = writers.q[round];
            writers.prefix *= ONE + q + r;
            writers.writes.bind(r);
        }
    }

    pub(super) fn message(&self, round: usize, protection: Option<&Protection>) -> [F128; 4] {
        let (Some(writers), Some(protection)) = (&self.writers, protection) else {
            return [ZERO; 4];
        };
        // The independently folded Eq, mask, and write factors multiply to a cubic.
        let q = ONE + writers.q[round];
        let suffix = PointRef::low_to_high(&writers.q[round + 1..]);
        let mut coefficients = [F128Accumulator::default(); 4];
        for (pair, wa) in writers.writes.pairs() {
            let mask_low = protection.mask.at_suffix((pair * 2) as u64);
            let mask_high = protection.mask.at_suffix((pair * 2 + 1) as u64);
            if mask_low == ZERO && mask_high == ZERO {
                continue;
            }
            let mask_diff = mask_low + mask_high;
            let scale = eq_index(&suffix, pair as u128);
            let eq_mask = [q * mask_low, mask_low + q * mask_diff, mask_diff];
            let wa_low = scale * wa[0];
            let wa_diff = scale * (wa[0] + wa[1]);
            for (power, term) in eq_mask.into_iter().enumerate() {
                coefficients[power].fmadd(term, wa_low);
                coefficients[power + 1].fmadd(term, wa_diff);
            }
        }
        let common = protection.gamma * writers.prefix;
        coefficients.map(|sum| common * sum.reduce())
    }

    pub(super) fn start_cycles(
        self,
        weights: &AddressWeights<'_>,
        protection: Option<F128>,
    ) -> (Sparse, CyclePorts) {
        let protection = self
            .writers
            .zip(protection)
            .map(|(q, mask)| q.prefix * mask);
        let rows = self.projection.entries();
        // Runs end at cycle boundaries, so no cycle's entries span two runs.
        let per_piece = piece_len(rows.len());
        let bounds: Vec<usize> = std::iter::successors(Some(0), |&start| {
            (start < rows.len()).then(|| {
                let end = (start + per_piece).min(rows.len());
                end + rows[end..].partition_point(|row| row.cycle == rows[end - 1].cycle)
            })
        })
        .collect();
        let runs: Vec<PortRun> = (bounds.par_windows(2))
            .map(|run| PortRun::of(&rows[run[0]..run[1]], weights))
            .collect();
        let (writes, families) = PortRun::concat(&runs);
        (
            writes,
            CyclePorts {
                families,
                protection,
            },
        )
    }
}

/// The port columns of a run of whole cycles, in cycle order.
struct PortRun {
    writes: Sparse,
    families: BTreeMap<usize, FamilyCycles>,
}

impl PortRun {
    fn of(rows: &[RamPortEntry], weights: &AddressWeights<'_>) -> Self {
        const CACHE_LEN: usize = 256;
        const CACHE_MASK: usize = CACHE_LEN - 1;
        const SMALL_FAMILIES: usize = 64;
        let mut writes = Sparse(Vec::with_capacity(rows.len()));
        let mut flat: Vec<(usize, FamilyCycles)> = Vec::new();
        let mut index_by_family: Option<BTreeMap<usize, usize>> = None;
        let mut last: Option<(usize, usize)> = None;
        let zero_weight = weights.at(0);
        let mut cache_addr = [0_usize; CACHE_LEN];
        let mut cache_val = [zero_weight; CACHE_LEN];
        for row in rows {
            let slot = match last {
                Some((family, slot)) if family == row.family => slot,
                _ => {
                    let index = if let Some(map) = &mut index_by_family {
                        *map.entry(row.family).or_insert_with(|| {
                            let next = flat.len();
                            flat.push((row.family, FamilyCycles::default()));
                            next
                        })
                    } else if let Some(index) =
                        flat.iter().position(|&(family, _)| family == row.family)
                    {
                        index
                    } else {
                        let next = flat.len();
                        flat.push((row.family, FamilyCycles::default()));
                        if flat.len() > SMALL_FAMILIES {
                            let map = flat
                                .iter()
                                .enumerate()
                                .map(|(slot, &(family, _))| (family, slot))
                                .collect();
                            index_by_family = Some(map);
                        }
                        next
                    };
                    last = Some((row.family, index));
                    index
                }
            };
            let family = &mut flat[slot].1;
            let address = if row.address == 0 {
                zero_weight
            } else {
                let cache_slot = (row.address ^ (row.address >> 10)) & CACHE_MASK;
                if cache_addr[cache_slot] == row.address {
                    cache_val[cache_slot]
                } else {
                    let computed = weights.at(row.address);
                    cache_addr[cache_slot] = row.address;
                    cache_val[cache_slot] = computed;
                    computed
                }
            };
            if row.read != ZERO {
                family.read.push(row.cycle, address * row.read);
            }
            if let Some(delta) = row.write {
                let delta = address * delta;
                writes.push(row.cycle, delta);
                family
                    .write
                    .get_or_insert_with(Sparse::default)
                    .push(row.cycle, delta);
            }
        }
        let families = flat.into_iter().collect();
        Self { writes, families }
    }

    /// The runs' columns joined in run order, each family's across the runs that hold it.
    fn concat(runs: &[Self]) -> (Sparse, BTreeMap<usize, FamilyCycles>) {
        let writes = Sparse::join(runs.iter().map(|run| &run.writes));
        let mut grouped = BTreeMap::<usize, Vec<&FamilyCycles>>::new();
        for run in runs {
            for (&family, columns) in &run.families {
                grouped.entry(family).or_default().push(columns);
            }
        }
        let families = grouped
            .into_par_iter()
            .map(|(family, columns)| {
                let writes: Vec<&Sparse> = (columns.iter())
                    .filter_map(|columns| columns.write.as_ref())
                    .collect();
                let columns = FamilyCycles {
                    read: Sparse::join(columns.iter().map(|columns| &columns.read)),
                    write: (!writes.is_empty()).then(|| Sparse::join(writes.into_iter())),
                    folded_write: None,
                };
                (family, columns)
            })
            .collect();
        (writes, families)
    }
}

/// The sums of `rows`' `(address, value)` writes by address, in address order.
/// Each job sums a run of rows; each address range then merges every run's
/// sums in that range, so no step visits all writes or addresses on one thread.
fn sum_by_address<T: Sync>(
    rows: &[T],
    write: impl Fn(&T) -> Option<(usize, F128)> + Sync,
) -> Vec<(usize, F128)> {
    let parts = 4 * rayon::current_num_threads();
    let runs: Vec<Vec<(usize, F128)>> = (rows.par_chunks(rows.len().div_ceil(parts).max(1)))
        .map(|rows| {
            let mut sums = BTreeMap::new();
            for (address, value) in rows.iter().filter_map(&write) {
                *sums.entry(address).or_insert(ZERO) += value;
            }
            sums.into_iter().collect()
        })
        .collect();
    // Range bounds at evenly spaced addresses of every run.
    let mut samples: Vec<usize> = (runs.iter())
        .flat_map(|run| (0..parts).filter_map(|i| run.get(i * run.len() / parts)))
        .map(|&(address, _)| address)
        .collect();
    samples.sort_unstable();
    let bounds: Vec<usize> = (1..parts)
        .filter_map(|i| samples.get(i * samples.len() / parts).copied())
        .collect();
    (0..=bounds.len())
        .into_par_iter()
        .map(|range| {
            let low = range.checked_sub(1).map_or(0, |range| bounds[range]);
            let high = bounds.get(range).copied().unwrap_or(usize::MAX);
            let mut sums: Vec<_> = (runs.iter())
                .flat_map(|run| {
                    let at = |bound| run.partition_point(|&(address, _)| address < bound);
                    &run[at(low)..at(high)]
                })
                .copied()
                .collect();
            sums.sort_unstable_by_key(|&(address, _)| address);
            sums.dedup_by(|next, kept| {
                let same = next.0 == kept.0;
                if same {
                    kept.1 += next.1;
                }
                same
            });
            sums
        })
        .flatten_iter()
        .collect()
}

/// `N` sums over sparse entries `(index, value)`, to which `add` adds each
/// entry on its own.
fn sum_entries<const N: usize>(
    entries: &[(usize, F128)],
    add: impl Fn(&mut [F128Accumulator; N], usize, F128) + Sync,
) -> [F128; N] {
    entries
        .par_iter()
        .with_min_len(4096)
        .fold(
            || [F128Accumulator::default(); N],
            |mut sums, &(index, value)| {
                add(&mut sums, index, value);
                sums
            },
        )
        .reduce(
            || [F128Accumulator::default(); N],
            |mut left, right| {
                for (left, right) in left.iter_mut().zip(right) {
                    left.merge(right);
                }
                left
            },
        )
        .map(Accumulator::reduce)
}

#[derive(Clone, Default)]
pub(crate) struct Sparse(Vec<(usize, F128)>);
impl Sparse {
    pub(crate) fn entries(&self) -> &[(usize, F128)] {
        &self.0
    }

    pub(crate) fn from_ordered(entries: Vec<(usize, F128)>, cycles: usize) -> Option<Self> {
        entries
            .iter()
            .map(|&(cycle, _)| cycle)
            .chain([cycles])
            .is_sorted_by(|left, right| left < right)
            .then_some(Self(entries))
    }

    /// Sums write columns by cycle, or `None` unless each column's cycles
    /// strictly increase below `cycles`.
    pub(crate) fn sum_columns(columns: &[RamPortWriteColumn], cycles: usize) -> Option<Self> {
        let mut entries = Vec::with_capacity(columns.iter().map(|c| c.values.len()).sum());
        for column in columns {
            let ordered = column
                .values
                .iter()
                .map(|&(cycle, _)| cycle)
                .chain([cycles]);
            if !ordered.is_sorted_by(|left, right| left < right) {
                return None;
            }
            entries.extend_from_slice(&column.values);
        }
        entries.sort_unstable_by_key(|&(cycle, _)| cycle);
        entries.dedup_by(|next, kept| {
            let same = next.0 == kept.0;
            if same {
                kept.1 += next.1;
            }
            same
        });
        Some(Self(entries))
    }

    /// `parts` joined in order, each part copied by its own task.
    fn join<'a>(parts: impl Iterator<Item = &'a Self>) -> Self {
        let parts: Vec<&[(usize, F128)]> = parts.map(|part| part.0.as_slice()).collect();
        let mut entries = zeroed(parts.iter().map(|part| part.len()).sum(), (0, ZERO));
        let mut rest = entries.as_mut_slice();
        let mut targets = Vec::with_capacity(parts.len());
        for part in &parts {
            let (target, tail) = rest.split_at_mut(part.len());
            targets.push(target);
            rest = tail;
        }
        (targets.into_par_iter().zip(parts))
            .for_each(|(target, part)| target.copy_from_slice(part));
        Self(entries)
    }

    fn push(&mut self, index: usize, value: F128) {
        if let Some((_, previous)) = self.0.last_mut().filter(|entry| entry.0 == index) {
            *previous += value;
        } else {
            self.0.push((index, value));
        }
    }

    pub(crate) fn bind(&mut self, r: F128) {
        let mut len = 0;
        let mut read = 0;
        let total = self.0.len();
        while read < total {
            let (index, value) = self.0[read];
            let pair = index >> 1;
            let bound = if index & 1 == 0 {
                if read + 1 < total && self.0[read + 1].0 == index + 1 {
                    let high = self.0[read + 1].1;
                    read += 2;
                    bind_pair([value, high], r)
                } else {
                    read += 1;
                    value + r * value
                }
            } else {
                read += 1;
                r * value
            };
            self.0[len] = (pair, bound);
            len += 1;
        }
        self.0.truncate(len);
    }

    pub(crate) fn pairs(&self) -> impl Iterator<Item = (usize, [F128; 2])> + '_ {
        let mut entries = self.0.iter().copied().peekable();
        std::iter::from_fn(move || {
            let (index, value) = entries.next()?;
            let pair = index >> 1;
            if index & 1 == 0 {
                let high = entries
                    .next_if(|(next, _)| *next == index + 1)
                    .map_or(ZERO, |(_, value)| value);
                Some((pair, [value, high]))
            } else {
                Some((pair, [ZERO, value]))
            }
        })
    }

    pub(crate) fn finish(&self, r: F128) -> F128 {
        self.pairs()
            .next()
            .map_or(ZERO, |(_, values)| bind_pair(values, r))
    }
}

#[derive(Default)]
struct FamilyCycles {
    read: Sparse,
    write: Option<Sparse>,
    folded_write: Option<Sparse>,
}

impl FamilyCycles {
    fn protected_write(&self) -> Option<&Sparse> {
        self.folded_write.as_ref().or(self.write.as_ref())
    }
}

pub(super) struct CyclePorts {
    families: BTreeMap<usize, FamilyCycles>,
    protection: Option<F128>,
}
impl CyclePorts {
    pub(super) fn bind(&mut self, r: F128) {
        let protection = self.protection;
        for family in self.families.values_mut() {
            family.read.bind(r);
            if let Some(write) = protection.and(family.write.as_ref()) {
                if let Some(folded) = &mut family.folded_write {
                    folded.bind(r);
                } else {
                    family.folded_write = Some(Sparse(bind_sparse_chunk(&write.0, r)));
                }
            }
        }
    }

    /// Port moments against the live RAM value column, `value(index)`. Each sparse
    /// entry adds to the moments on its own, so the pool sums the entries.
    pub(super) fn message(
        &self,
        eq: &GruenSplitEqPolynomial<F128>,
        value: impl Fn(usize) -> F128 + Sync,
    ) -> Result<[F128; 3], RoundError> {
        let inner = eq.e_in_current();
        let outer = eq.e_out_current();
        let inner_mask = inner.len() - 1;
        let inner_bits = inner.len().ilog2();
        let mut read = [ZERO; 3];
        let mut writes = [ZERO; 2];
        for family in self.families.values() {
            let sums = sum_entries(family.read.entries(), |sums: &mut [_; 3], index, ra| {
                let own = value(index);
                let partner = value(index ^ 1);
                sums[(index & 1) * 2].fmadd(ra, own);
                sums[1].fmadd(ra, partner);
            });
            read = std::array::from_fn(|i| read[i] + sums[i]);
            if let Some(write) = self.protection.and_then(|_| family.protected_write()) {
                let sums = sum_entries(write.entries(), |sums: &mut [_; 2], index, wa| {
                    let pair = index >> 1;
                    let eq = inner[pair & inner_mask] * outer[pair >> inner_bits];
                    sums[index & 1].fmadd(eq, wa);
                });
                writes = std::array::from_fn(|i| writes[i] + sums[i]);
            }
        }
        // Recover the slope products from the even, cross and odd sums.
        let [even, cross, odd] = read;
        let mut read = [even, cross, even + cross + odd];
        let writes = [writes[0], writes[0] + writes[1]];
        if let Some(protection) = self.protection {
            let (low, high) = eq_round(eq)?.linear_evals();
            let slope = low + high;
            read[0] += protection * low * writes[0];
            read[1] += protection * (low * writes[1] + slope * writes[0]);
            read[2] += protection * slope * writes[1];
        }
        Ok(read)
    }

    pub(super) fn finish(self, r: F128) -> (Vec<RamPortValues>, Vec<RamPortWriteColumn>) {
        let mut values = Vec::with_capacity(self.families.len());
        let mut writes = Vec::new();
        for (family, columns) in self.families {
            values.push(RamPortValues {
                family,
                ra: columns.read.finish(r),
                wa: self
                    .protection
                    .and_then(|_| columns.protected_write())
                    .map(|write| write.finish(r)),
            });
            if let Some(write) = columns.write {
                writes.push(RamPortWriteColumn {
                    family,
                    values: write.0,
                });
            }
        }
        (values, writes)
    }
}

fn bind_sparse_chunk(entries: &[(usize, F128)], r: F128) -> Vec<(usize, F128)> {
    let mut out = Vec::with_capacity(entries.len());
    let mut read = 0;
    let total = entries.len();
    while read < total {
        let (index, value) = entries[read];
        let pair = index >> 1;
        let bound = if index & 1 == 0 {
            if read + 1 < total && entries[read + 1].0 == index + 1 {
                let high = entries[read + 1].1;
                read += 2;
                bind_pair([value, high], r)
            } else {
                read += 1;
                value + r * value
            }
        } else {
            read += 1;
            r * value
        };
        out.push((pair, bound));
    }
    out
}

fn check_port_q(
    q: Option<&[F128]>,
    address_bits: usize,
    protected_writers: bool,
) -> Result<Option<&[F128]>, RamError> {
    if !protected_writers {
        return if q.is_some() {
            Err(RamError::UnexpectedPortProtectionPoint)
        } else {
            Ok(None)
        };
    }
    let q = q.ok_or(RamError::MissingPortProtectionPoint)?;
    if q.len() != address_bits {
        return Err(RamError::PortProtectionPointLength {
            expected: address_bits,
            actual: q.len(),
        });
    }
    Ok(Some(q))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test setup failures fail the test")]
mod tests {
    use super::{sum_by_address, FamilyCycles, PortRun, RamReadPorts, Sparse, ZERO};
    use crate::memory::ports::{
        RamPortAccess, RamPortEntry, RamPortEvents, RamPortId, RamPortWord,
    };
    use crate::memory::{AddressWeights, MemoryTrace};
    use crate::ram::{RamCore, RamOptions};
    use crate::source::{CycleSource, PrepareRequest, ValidatedTrace};
    use binary_jolt_arith::Configuration;
    use jolt_field::F128;
    use jolt_sumcheck::ProveRounds;
    use rayon::ThreadPoolBuilder;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    struct ZeroMemorySource {
        cycles: usize,
        address_bits: usize,
    }

    impl CycleSource for ZeroMemorySource {
        fn cycles(&self) -> usize {
            self.cycles
        }
        fn trace_words(&self) -> usize {
            0
        }
        fn trace_word(&self, _: usize, _: usize) -> u64 {
            0
        }
        fn bytecode_rows(&self) -> usize {
            1
        }
        fn bytecode_words(&self) -> usize {
            0
        }
        fn bytecode_word(&self, _: usize, _: usize) -> u64 {
            0
        }
        fn bytecode_index(&self, _: usize) -> usize {
            0
        }
        fn digit_columns(&self) -> usize {
            5
        }
        fn bits(&self, column: usize) -> usize {
            match column {
                0 => self.address_bits,
                1..=3 => Configuration::RV64I.log_register_count(),
                _ => 0,
            }
        }
        fn by_row(&self, _: usize) -> bool {
            true
        }
        fn digit(&self, column: usize, _: usize) -> Option<usize> {
            self.row_digit(column, 0)
        }
        fn row_digit(&self, column: usize, _: usize) -> Option<usize> {
            (column < 4).then_some(0)
        }
    }

    fn zero_memory(cycles: usize, address_bits: usize) -> Arc<MemoryTrace> {
        let source = Arc::new(ZeroMemorySource {
            cycles,
            address_bits,
        });
        let (_, mut groups) = ValidatedTrace::prepare(
            source,
            PrepareRequest {
                present: vec![vec![0], vec![1, 2, 3]],
                optional: vec![vec![4]],
            },
        )
        .unwrap();
        let registers = groups.present.pop().unwrap();
        let ram = groups.present.pop().unwrap();
        let store = groups.optional.pop().unwrap();
        Arc::new(MemoryTrace::new(Configuration::RV64I, ram, registers, store).unwrap())
    }

    fn assert_matches_reference(rows: &[RamPortEntry], weights: &AddressWeights<'_>) {
        let actual = PortRun::of(rows, weights);
        let mut expected_writes = Sparse::default();
        let mut expected_families = BTreeMap::<usize, FamilyCycles>::new();
        for row in rows {
            let family = expected_families.entry(row.family).or_default();
            let address = weights.at(row.address);
            if row.read != ZERO {
                family.read.push(row.cycle, address * row.read);
            }
            if let Some(delta) = row.write {
                let delta = address * delta;
                expected_writes.push(row.cycle, delta);
                family.write.get_or_insert_default().push(row.cycle, delta);
            }
        }
        assert_eq!(actual.writes.0, expected_writes.0);
        assert!(actual.families.keys().eq(expected_families.keys()));
        for (family, expected) in &expected_families {
            let got = &actual.families[family];
            assert_eq!(got.read.0, expected.read.0);
            assert_eq!(
                got.write.as_ref().map(|s| &s.0),
                expected.write.as_ref().map(|s| &s.0),
            );
        }
    }

    // keep: (b) the range merge sums writes by address as one serial pass does
    #[test]
    fn range_merge_matches_the_serial_sum_for_distinct_and_repeated_addresses() {
        let value = |index: u128| F128::from_raw(index.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let distinct = (0..20_000_u64).map(|i| ((i * 7_919) % 20_011) as usize);
        let repeated = (0..20_000_u64).map(|i| ((i * 31) % 97) as usize);
        let inputs: [Vec<(usize, F128)>; 4] = [
            distinct.zip((0..).map(value)).collect(),
            repeated.zip((0..).map(value)).collect(),
            vec![(5, value(1))],
            Vec::new(),
        ];
        for threads in [1, 8] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for writes in &inputs {
                let mut serial = BTreeMap::new();
                for &(address, value) in writes {
                    *serial.entry(address).or_insert(F128::from_raw(0)) += value;
                }
                let merged = pool.install(|| sum_by_address(writes, |&write| Some(write)));
                assert_eq!(merged, serial.into_iter().collect::<Vec<_>>());
            }
        }
    }

    fn entry(
        cycle: usize,
        address: usize,
        family: usize,
        read: u128,
        write: Option<u128>,
    ) -> RamPortEntry {
        RamPortEntry {
            cycle,
            address,
            family,
            read: F128::from_raw(read),
            write: write.map(F128::from_raw),
        }
    }

    // keep: (b) first row with family usize::MAX must not panic in PortRun::of or RamCore::new_with_ports
    #[test]
    fn port_run_and_ram_core_accept_max_family_id_on_first_row() {
        let memory = zero_memory(2, 1);
        let weights = AddressWeights::new(&memory, &[F128::from_raw(0x1234_5678)]).unwrap();
        let rows = [
            entry(0, 0, usize::MAX, 3, Some(5)),
            entry(0, 1, usize::MAX, 7, None),
            entry(1, 1, 0, 11, Some(13)),
        ];
        assert_matches_reference(&rows, &weights);

        let id = RamPortId {
            family: usize::MAX,
            record: 0,
            port: 0,
            lane: 0,
        };
        let word = RamPortWord {
            id,
            address: 0,
            access: RamPortAccess::Read { old: None },
        };
        let events = RamPortEvents::new(2, 2, [(0, word)]).unwrap();
        let ports = RamReadPorts {
            events: &events,
            memory: None,
            protection: None,
            q: None,
        };
        let mut core = RamCore::new_with_ports(
            memory,
            &[0, 0],
            &[],
            &[ZERO; 6],
            &[F128::from_raw(17)],
            RamOptions::default(),
            ports,
        )
        .unwrap();
        let (r0, r1) = (F128::from_raw(23), F128::from_raw(29));
        let m0 = core.prove_round(None, 0, ZERO).unwrap();
        let m1 = core.prove_round(Some(r0), 1, m0.evaluate(r0)).unwrap();
        core.finish_rounds(r1).unwrap();
        assert_eq!(m1.evaluate(r1), ZERO);
        let final_ports = core.port_final_values().unwrap();
        assert_eq!(final_ports.len(), 1);
        assert_eq!(final_ports[0].family, usize::MAX);
    }

    // keep: (b) >64 distinct interleaved families including usize::MAX match the BTreeMap oracle
    #[test]
    fn port_run_matches_map_reference_across_small_family_threshold() {
        let memory = zero_memory(4, 4);
        let point = [19, 37, 73, 149].map(F128::from_raw);
        let weights = AddressWeights::new(&memory, &point).unwrap();
        let mut family_ids: Vec<usize> = (0..127).map(|i| (i * 37) % 127 + 10).collect();
        family_ids.insert(0, usize::MAX);
        let mut rows: Vec<_> = family_ids
            .iter()
            .enumerate()
            .map(|(i, &f)| {
                entry(
                    0,
                    i % 16,
                    f,
                    i as u128 * 3 + 1,
                    (i % 3 == 0).then_some(i as u128 * 5 + 2),
                )
            })
            .collect();
        rows.extend(family_ids.iter().rev().enumerate().map(|(i, &f)| {
            entry(
                1 + i / 64,
                (i * 7) % 16,
                f,
                i as u128 * 11 + 4,
                (i % 4 == 1).then_some(i as u128 * 13 + 6),
            )
        }));
        assert_matches_reference(&rows, &weights);
    }
}
