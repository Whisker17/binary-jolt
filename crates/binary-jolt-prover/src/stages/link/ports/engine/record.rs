//! Record-round (`round >= lanes`) sumcheck pass for [`Group`].
//!
//! Resolves each factor to a flat direct, dictionary, or sub-range access,
//! evaluates chunk-constant high-bit factors once per aligned 256-pair chunk
//! to prune inactive span groups, checks dynamic round-constant factors before
//! computing `var_factors` linear products, and reuses per-worker scratch
//! buffers across chunks to eliminate per-chunk heap allocations.

use super::{
    add_nested, mul, poly_mul_linear, Factor, FactorStorage, Group, Window, ONE, RECORDS_PER_CHUNK,
    ZERO,
};
use binary_jolt_kernels::link::RecordKernelError;
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::ops::Range;

const PAIR_CHUNK_SHIFT: usize = 9;
const _: () = assert!(2 * RECORDS_PER_CHUNK == 1 << PAIR_CHUNK_SHIFT);

/// Access pattern for a factor during a record round (`round >= lanes`).
#[derive(Clone, Copy)]
enum RecFactorAccess<'a> {
    Const(F128),
    Direct {
        values: &'a [F128],
        tail: F128,
    },
    Dict {
        digits: &'a [u8],
        dict: &'a [F128],
        tail: F128,
    },
    SubLow {
        values: &'a [F128],
        mask: usize,
    },
    SubHigh {
        values: &'a [F128],
        shift: usize,
        mask: usize,
    },
    General(&'a Factor, Window, bool),
}

impl<'a> RecFactorAccess<'a> {
    fn new(factor: &'a Factor, round: usize, variables: usize) -> Self {
        let low_start = factor.low.start.max(round);
        let low_rem = factor.low.end.saturating_sub(low_start);
        let high_start = factor.high.start.max(round);
        let high_rem = factor.high.end.saturating_sub(high_start);
        if let FactorStorage::Dict {
            digits,
            dict,
            stride,
            ..
        } = &factor.storage
        {
            if low_rem == 0
                && high_start == round
                && high_start + high_rem == variables
                && *stride == 1
            {
                return Self::Dict {
                    digits,
                    dict,
                    tail: factor.tail.first().copied().unwrap_or(ZERO),
                };
            }
            return Self::General(factor, factor.window(round), factor.depends(round));
        }
        let FactorStorage::Dense(values) = &factor.storage else {
            unreachable!()
        };
        match (low_rem, high_rem) {
            (0, 0) => Self::Const(factor.at(0)),
            (0, rem) => Self::single(values, &factor.tail, high_start, rem, round, variables),
            (rem, 0) => Self::single(values, &factor.tail, low_start, rem, round, variables),
            _ => Self::General(factor, factor.window(round), factor.depends(round)),
        }
    }

    fn single(
        values: &'a [F128],
        tail: &[F128],
        start: usize,
        rem: usize,
        round: usize,
        variables: usize,
    ) -> Self {
        if start == round {
            if start + rem == variables {
                Self::Direct {
                    values,
                    tail: tail.first().copied().unwrap_or(ZERO),
                }
            } else {
                Self::SubLow {
                    values,
                    mask: (1usize << rem) - 1,
                }
            }
        } else {
            Self::SubHigh {
                values,
                shift: start - round,
                mask: (1usize << rem) - 1,
            }
        }
    }

    #[inline(always)]
    fn depends_round(self) -> bool {
        match self {
            Self::Const(_) | Self::SubHigh { .. } => false,
            Self::Direct { .. } | Self::Dict { .. } | Self::SubLow { .. } => true,
            Self::General(_, _, dep) => dep,
        }
    }

    #[inline(always)]
    fn chunk_const(self, start: usize) -> Option<F128> {
        match self {
            Self::Const(v) => Some(v),
            Self::SubHigh {
                values,
                shift,
                mask,
            } if shift >= PAIR_CHUNK_SHIFT => Some(values[((2 * start) >> shift) & mask]),
            _ => None,
        }
    }

    #[inline(always)]
    fn scalar_at(self, row: usize) -> F128 {
        match self {
            Self::Const(v) => v,
            Self::SubHigh {
                values,
                shift,
                mask,
            } => values[((2 * row) >> shift) & mask],
            Self::General(factor, window, _) => factor.at(window.index(2 * row)),
            Self::Direct { values, tail } => values.get(2 * row).copied().unwrap_or(tail),
            Self::Dict { digits, dict, tail } => {
                digits.get(2 * row).map_or(tail, |&d| dict[usize::from(d)])
            }
            Self::SubLow { values, mask } => values[(2 * row) & mask],
        }
    }

    #[inline(always)]
    fn pair_at(self, row: usize) -> (F128, F128) {
        match self {
            Self::Direct { values, tail } => {
                let i = 2 * row;
                let lo = values[i];
                let hi = if i + 1 < values.len() {
                    values[i + 1]
                } else {
                    tail
                };
                (lo, hi)
            }
            Self::Dict { digits, dict, tail } => {
                let i = 2 * row;
                let lo = dict[usize::from(digits[i])];
                let hi = if i + 1 < digits.len() {
                    dict[usize::from(digits[i + 1])]
                } else {
                    tail
                };
                (lo, hi)
            }
            Self::SubLow { values, mask } => {
                let idx = (2 * row) & mask;
                (values[idx], values[idx | 1])
            }
            Self::General(factor, window, true) => (
                factor.at(window.index(2 * row)),
                factor.at(window.index(2 * row + 1)),
            ),
            other => {
                let v = other.scalar_at(row);
                (v, v)
            }
        }
    }
}

struct CompiledRecTerm {
    member_slot: usize,
    coeff: F128,
    const_locals: Vec<usize>,
    var_factors: Vec<usize>,
}

type RecConstEntry = (F128, Vec<usize>);
type MemberEntries = Vec<(usize, Vec<RecConstEntry>)>;

struct VarGroup {
    var_factors: Vec<usize>,
    member_entries: MemberEntries,
    deg: usize,
}

/// All products using a factor in a chunk share its pair slice. Only indirect
/// and boundary windows need scratch. Equal endpoints throughout a chunk
/// contribute a single scalar to its product, even off the Boolean cube.
#[derive(Default)]
struct Column<'a> {
    direct: Option<&'a [[F128; 2]]>,
    scratch: Vec<[F128; 2]>,
    uniform: Option<F128>,
    loaded: bool,
}

impl<'a> Column<'a> {
    fn pairs(&self) -> &[[F128; 2]] {
        self.direct.unwrap_or(&self.scratch)
    }

    fn load(&mut self, source: RecFactorAccess<'a>, rows: Range<usize>) -> Option<F128> {
        if !self.loaded {
            let n = rows.len();
            self.direct = match source {
                RecFactorAccess::Direct { values, .. } => {
                    values.as_chunks::<2>().0.get(rows.clone())
                }
                RecFactorAccess::SubLow { values, mask } => {
                    let base = rows.start & (mask >> 1);
                    values.as_chunks::<2>().0.get(base..base + n)
                }
                _ => None,
            };
            if self.direct.is_none() {
                self.scratch.clear();
                self.scratch.extend(rows.map(|row| {
                    let (lo, hi) = source.pair_at(row);
                    [lo, hi]
                }));
            }
            let pairs = self.pairs();
            let [lo, hi] = pairs[0];
            self.uniform = (lo == hi && pairs.iter().all(|&pair| pair == [lo, lo])).then_some(lo);
            self.loaded = true;
        }
        self.uniform
    }
}

fn sum_fixed(
    rows: usize,
    factors: &[usize],
    columns: &[Column<'_>],
    poly: &mut [F128],
    sums: &mut [F128Accumulator],
) {
    match factors {
        [] => poly[0] = F128::from_raw((rows & 1) as u128),
        &[i] => {
            let mut even = ZERO;
            let mut odd = ZERO;
            for &[lo, hi] in columns[i].pairs() {
                even += lo;
                odd += hi;
            }
            poly.copy_from_slice(&[even, even + odd]);
        }
        &[i, j] => {
            let [mut even, mut odd, mut slope] = [F128Accumulator::default(); 3];
            for (&[a0, a1], &[b0, b1]) in columns[i].pairs().iter().zip(columns[j].pairs()) {
                even.fmadd(a0, b0);
                odd.fmadd(a1, b1);
                slope.fmadd(a0 + a1, b0 + b1);
            }
            let p0 = even.reduce();
            let p2 = slope.reduce();
            poly.copy_from_slice(&[p0, p0 + odd.reduce() + p2, p2]);
        }
        &[first, second, ref middle @ .., last] => {
            sums.fill(F128Accumulator::default());
            let ab = columns[first].pairs().iter().zip(columns[second].pairs());
            'rows: for (row, ((&[a0, a1], &[b0, b1]), &[lo, hi])) in
                ab.zip(columns[last].pairs()).enumerate()
            {
                if (a0 == ZERO && a1 == ZERO)
                    || (b0 == ZERO && b1 == ZERO)
                    || (lo == ZERO && hi == ZERO)
                {
                    continue;
                }
                poly[0] = a0 * b0;
                poly[2] = (a0 + a1) * (b0 + b1);
                poly[1] = poly[0] + a1 * b1 + poly[2];
                let mut len = 3;
                for &f in middle {
                    let [x, y] = columns[f].pairs()[row];
                    if x == ZERO && y == ZERO {
                        continue 'rows;
                    }
                    len = poly_mul_linear(poly, len, x, y);
                }
                for (k, &value) in poly[..len].iter().enumerate() {
                    sums[k].fmadd(value, lo);
                    sums[k + 1].fmadd(value, lo + hi);
                }
            }
            for (dst, &sum) in poly.iter_mut().zip(sums.iter()) {
                *dst = sum.reduce();
            }
        }
    }
}

struct ActiveDynEntry {
    coeff: F128,
    dyn_start: usize,
    dyn_end: usize,
}

struct ActiveRecMemberRef {
    slot: usize,
    fixed_scale: F128,
    entry_start: usize,
    entry_end: usize,
}

struct ActiveVarGroupRef {
    factors: Range<usize>,
    mem_start: usize,
    mem_end: usize,
}

struct RecWorker<'a> {
    columns: Vec<Column<'a>>,
    varying: Vec<usize>,
    accs: Vec<Vec<F128Accumulator>>,
    below: Vec<[F128; 2]>,
    chunk_consts: Vec<Option<F128>>,
    used_dyn: Vec<bool>,
    active_dyn_ids: Vec<usize>,
    const_vals: Vec<F128>,
    poly: Vec<F128>,
    products: Vec<F128Accumulator>,
    scalars: Vec<(usize, F128)>,
    dyn_pool: Vec<usize>,
    active_entries: Vec<ActiveDynEntry>,
    active_members: Vec<ActiveRecMemberRef>,
    active_groups: Vec<ActiveVarGroupRef>,
}

impl<'a> RecWorker<'a> {
    fn new(widths: &[usize], const_count: usize, varying_count: usize, max_deg: usize) -> Self {
        Self {
            columns: Vec::new(),
            varying: Vec::new(),
            accs: widths
                .iter()
                .map(|&w| vec![F128Accumulator::default(); w])
                .collect(),
            below: vec![[ZERO; 2]; varying_count],
            chunk_consts: vec![None; const_count],
            used_dyn: vec![false; const_count],
            active_dyn_ids: Vec::with_capacity(const_count),
            const_vals: vec![ZERO; const_count],
            poly: vec![ZERO; max_deg],
            products: vec![F128Accumulator::default(); max_deg],
            scalars: Vec::with_capacity(widths.len()),
            dyn_pool: Vec::new(),
            active_entries: Vec::new(),
            active_members: Vec::new(),
            active_groups: Vec::new(),
        }
    }

    fn eval_chunk(
        &mut self,
        range: Range<usize>,
        vgroups: &[VarGroup],
        accesses: &[RecFactorAccess<'a>],
        const_accesses: &[RecFactorAccess<'_>],
        varying_factors: &[&[usize]],
    ) {
        let start = range.start;
        if start.is_multiple_of(RECORDS_PER_CHUNK) {
            for (dst, acc) in self.chunk_consts.iter_mut().zip(const_accesses) {
                *dst = acc.chunk_const(start);
            }
        } else {
            self.chunk_consts.fill(None);
        }

        self.used_dyn.fill(false);
        self.dyn_pool.clear();
        self.active_entries.clear();
        self.active_members.clear();
        self.active_groups.clear();

        self.columns.resize_with(accesses.len(), Column::default);
        for column in &mut self.columns {
            column.loaded = false;
        }
        self.varying.clear();
        'groups: for group in vgroups {
            let mem_start = self.active_members.len();
            for (slot, entries) in &group.member_entries {
                let mut fixed_scale = ZERO;
                let entry_start = self.active_entries.len();
                for (coeff, locals) in entries {
                    let mut c = *coeff;
                    let dyn_start = self.dyn_pool.len();
                    let mut zero = false;
                    for &local in locals {
                        if let Some(cv) = self.chunk_consts[local] {
                            if cv == ZERO {
                                zero = true;
                                break;
                            }
                            c = mul(c, cv);
                        } else {
                            self.dyn_pool.push(local);
                        }
                    }
                    if !zero && c != ZERO {
                        let dyn_end = self.dyn_pool.len();
                        if dyn_start == dyn_end {
                            fixed_scale += c;
                        } else {
                            for &local in &self.dyn_pool[dyn_start..dyn_end] {
                                self.used_dyn[local] = true;
                            }
                            self.active_entries.push(ActiveDynEntry {
                                coeff: c,
                                dyn_start,
                                dyn_end,
                            });
                        }
                    } else {
                        self.dyn_pool.truncate(dyn_start);
                    }
                }
                let entry_end = self.active_entries.len();
                if fixed_scale != ZERO || entry_end > entry_start {
                    self.active_members.push(ActiveRecMemberRef {
                        slot: *slot,
                        fixed_scale,
                        entry_start,
                        entry_end,
                    });
                }
            }
            let mem_end = self.active_members.len();
            if mem_end > mem_start {
                let factor_start = self.varying.len();
                let mut scale = ONE;
                for &f in &group.var_factors {
                    match self.columns[f].load(accesses[f], range.clone()) {
                        Some(ZERO) => continue 'groups,
                        Some(value) => scale = mul(scale, value),
                        None => self.varying.push(f),
                    }
                }
                let factors = factor_start..self.varying.len();
                let members = &self.active_members[mem_start..mem_end];
                if members.iter().all(|m| m.entry_start == m.entry_end) {
                    let width = factors.len() + 1;
                    let sum = &mut self.poly[..width];
                    sum_fixed(
                        range.len(),
                        &self.varying[factors],
                        &self.columns,
                        sum,
                        &mut self.products[..width],
                    );
                    for member in members {
                        let weight = mul(scale, member.fixed_scale);
                        for (dst, &value) in self.accs[member.slot].iter_mut().zip(&*sum) {
                            dst.fmadd(weight, value);
                        }
                    }
                } else {
                    if scale != ONE {
                        for member in &mut self.active_members[mem_start..mem_end] {
                            member.fixed_scale = mul(scale, member.fixed_scale);
                            for entry in
                                &mut self.active_entries[member.entry_start..member.entry_end]
                            {
                                entry.coeff = mul(scale, entry.coeff);
                            }
                        }
                    }
                    self.active_groups.push(ActiveVarGroupRef {
                        factors,
                        mem_start,
                        mem_end,
                    });
                }
            }
        }

        if self.active_groups.is_empty() && varying_factors.is_empty() {
            return;
        }
        self.active_dyn_ids.clear();
        for (i, &u) in self.used_dyn.iter().enumerate() {
            if u {
                self.active_dyn_ids.push(i);
            }
        }

        for row in range {
            for &local in &self.active_dyn_ids {
                self.const_vals[local] = const_accesses[local].scalar_at(row);
            }
            for ag in &self.active_groups {
                self.scalars.clear();
                for m in &self.active_members[ag.mem_start..ag.mem_end] {
                    let mut scale = m.fixed_scale;
                    for e in &self.active_entries[m.entry_start..m.entry_end] {
                        let mut val = e.coeff;
                        for &local in &self.dyn_pool[e.dyn_start..e.dyn_end] {
                            let v = self.const_vals[local];
                            if v == ZERO {
                                val = ZERO;
                                break;
                            }
                            if v != ONE {
                                val *= v;
                            }
                        }
                        scale += val;
                    }
                    if scale != ZERO {
                        self.scalars.push((m.slot, scale));
                    }
                }
                if self.scalars.is_empty() {
                    continue;
                }

                let pair = |f: usize| self.columns[f].pairs()[row - start];
                let len = match &self.varying[ag.factors.clone()] {
                    [] => {
                        self.poly[0] = ONE;
                        1
                    }
                    &[f0] => {
                        let [lo, hi] = pair(f0);
                        if lo == ZERO && hi == ZERO {
                            continue;
                        }
                        self.poly[0] = lo;
                        self.poly[1] = lo + hi;
                        2
                    }
                    &[f0, f1] => {
                        let [a0, a1] = pair(f0);
                        if a0 == ZERO && a1 == ZERO {
                            continue;
                        }
                        let [b0, b1] = pair(f1);
                        if b0 == ZERO && b1 == ZERO {
                            continue;
                        }
                        let p0 = a0 * b0;
                        let p2 = (a0 + a1) * (b0 + b1);
                        let p1 = p0 + a1 * b1 + p2;
                        self.poly[0] = p0;
                        self.poly[1] = p1;
                        self.poly[2] = p2;
                        3
                    }
                    &[f0, f1, f2] => {
                        let [a0, a1] = pair(f0);
                        if a0 == ZERO && a1 == ZERO {
                            continue;
                        }
                        let [b0, b1] = pair(f1);
                        if b0 == ZERO && b1 == ZERO {
                            continue;
                        }
                        let [c0, c1] = pair(f2);
                        if c0 == ZERO && c1 == ZERO {
                            continue;
                        }
                        let p0 = a0 * b0;
                        let p2 = (a0 + a1) * (b0 + b1);
                        let p1 = p0 + a1 * b1 + p2;
                        let dc = c0 + c1;
                        self.poly[0] = p0 * c0;
                        self.poly[1] = p1 * c0 + p0 * dc;
                        self.poly[2] = p2 * c0 + p1 * dc;
                        self.poly[3] = p2 * dc;
                        4
                    }
                    many => {
                        let [lo0, hi0] = pair(many[0]);
                        if lo0 == ZERO && hi0 == ZERO {
                            continue;
                        }
                        self.poly[0] = lo0;
                        self.poly[1] = lo0 + hi0;
                        let mut len = if self.poly[1] == ZERO { 1 } else { 2 };
                        let mut zero = false;
                        for &f in &many[1..] {
                            let [lo, hi] = pair(f);
                            if lo == ZERO && hi == ZERO {
                                zero = true;
                                break;
                            }
                            len = poly_mul_linear(&mut self.poly, len, lo, hi);
                        }
                        if zero {
                            continue;
                        }
                        len
                    }
                };

                for &(slot, scale) in &self.scalars {
                    let dst = &mut self.accs[slot];
                    if scale == ONE {
                        for (acc, &p) in dst.iter_mut().zip(&self.poly[..len]) {
                            acc.add(p);
                        }
                    } else {
                        for (acc, &p) in dst.iter_mut().zip(&self.poly[..len]) {
                            if p != ZERO {
                                acc.fmadd(scale, p);
                            }
                        }
                    }
                }
            }

            for (sum, factors) in self.below.iter_mut().zip(varying_factors) {
                let mut lo = ONE;
                let mut hi = ONE;
                for &f in *factors {
                    let (a, b) = accesses[f].pair_at(row);
                    lo = mul(lo, a);
                    hi = mul(hi, b);
                }
                sum[0] += lo;
                sum[1] += hi;
            }
        }
    }

    fn finish(self) -> (Vec<Vec<F128>>, Vec<[F128; 2]>) {
        (
            self.accs
                .into_iter()
                .map(|row| row.into_iter().map(Accumulator::reduce).collect())
                .collect(),
            self.below,
        )
    }
}

impl Group {
    /// Flat record-round sumcheck pass for `round >= lanes`.
    pub(super) fn pass_record(
        &self,
        round: usize,
        pending: &[usize],
    ) -> Result<Vec<Vec<F128>>, RecordKernelError> {
        let _span = tracing::info_span!("mext.link.family.round").entered();
        let total_pairs = 1usize << (self.variables - round - 1);
        let pairs = self.live.div_ceil(2).min(total_pairs);
        let widths: Vec<usize> = pending.iter().map(|&i| self.members[i].width).collect();

        let mut varying: Vec<usize> = pending
            .iter()
            .flat_map(|&i| self.members[i].varying.iter().copied())
            .collect();
        varying.sort_unstable();
        varying.dedup();
        let need_tail = !varying.is_empty() && pairs < total_pairs;

        let accesses: Vec<RecFactorAccess<'_>> = self
            .factors
            .iter()
            .map(|f| RecFactorAccess::new(f, round, self.variables))
            .collect();

        let mut const_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut const_ids: Vec<usize> = Vec::new();
        let mut compiled = Vec::new();

        for (slot, &m_idx) in pending.iter().enumerate() {
            for term in &self.members[m_idx].terms {
                if term.coefficient == ZERO {
                    continue;
                }
                let mut coeff = term.coefficient;
                let mut const_locals = Vec::new();
                let mut var_factors = Vec::new();
                let mut zero = false;
                for &f_idx in &term.factors {
                    match accesses[f_idx] {
                        RecFactorAccess::Const(c) => {
                            if c == ZERO {
                                zero = true;
                                break;
                            }
                            coeff = mul(coeff, c);
                        }
                        acc if !acc.depends_round() => {
                            let local = *const_map.entry(f_idx).or_insert_with(|| {
                                let id = const_ids.len();
                                const_ids.push(f_idx);
                                id
                            });
                            const_locals.push(local);
                        }
                        _ => var_factors.push(f_idx),
                    }
                }
                if zero || coeff == ZERO {
                    continue;
                }
                var_factors.sort_unstable_by_key(|&f| {
                    (
                        !self.factors[f].is_indicator,
                        !self.factors[f].vanishes_tail,
                        f,
                    )
                });
                const_locals.sort_unstable_by_key(|&local| {
                    let f = const_ids[local];
                    (
                        !self.factors[f].is_indicator,
                        !self.factors[f].vanishes_tail,
                        f,
                    )
                });
                compiled.push(CompiledRecTerm {
                    member_slot: slot,
                    coeff,
                    const_locals,
                    var_factors,
                });
            }
        }

        let const_accesses: Vec<RecFactorAccess<'_>> =
            const_ids.iter().map(|&f| accesses[f]).collect();

        type RawGroup = (Vec<usize>, BTreeMap<usize, Vec<RecConstEntry>>);
        let mut vmap: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        let mut raw_groups: Vec<RawGroup> = Vec::new();
        for term in compiled {
            let g_idx = *vmap.entry(term.var_factors.clone()).or_insert_with(|| {
                let id = raw_groups.len();
                raw_groups.push((term.var_factors, BTreeMap::new()));
                id
            });
            raw_groups[g_idx]
                .1
                .entry(term.member_slot)
                .or_default()
                .push((term.coeff, term.const_locals));
        }
        let vgroups: Vec<VarGroup> = raw_groups
            .into_iter()
            .map(|(var_factors, by_member)| {
                let deg = var_factors.len() + 1;
                VarGroup {
                    var_factors,
                    member_entries: by_member.into_iter().collect(),
                    deg,
                }
            })
            .collect();

        let max_deg = vgroups.iter().map(|g| g.deg).max().unwrap_or(2).max(4);
        let varying_factors: Vec<&[usize]> = if need_tail {
            varying.iter().map(|&t| self.tables[t].as_slice()).collect()
        } else {
            Vec::new()
        };
        let chunks = pairs.div_ceil(RECORDS_PER_CHUNK);

        let (mut sums, below) = if chunks <= 1 {
            let mut worker = RecWorker::new(
                &widths,
                const_accesses.len(),
                varying_factors.len(),
                max_deg,
            );
            if pairs > 0 {
                worker.eval_chunk(
                    0..pairs,
                    &vgroups,
                    &accesses,
                    &const_accesses,
                    &varying_factors,
                );
            }
            worker.finish()
        } else {
            (0..chunks)
                .into_par_iter()
                .with_min_len(chunks.div_ceil(rayon::current_num_threads() * 4))
                .fold(
                    || {
                        RecWorker::new(
                            &widths,
                            const_accesses.len(),
                            varying_factors.len(),
                            max_deg,
                        )
                    },
                    |mut worker, chunk| {
                        let start = chunk * RECORDS_PER_CHUNK;
                        worker.eval_chunk(
                            start..(start + RECORDS_PER_CHUNK).min(pairs),
                            &vgroups,
                            &accesses,
                            &const_accesses,
                            &varying_factors,
                        );
                        worker
                    },
                )
                .map(RecWorker::finish)
                .reduce_with(|(a, mut ba), (b, bb)| {
                    for (x, y) in ba.iter_mut().zip(bb) {
                        x[0] += y[0];
                        x[1] += y[1];
                    }
                    (add_nested(a, b), ba)
                })
                .ok_or(RecordKernelError::SharedState)?
        };

        if need_tail {
            let past: Vec<[F128; 2]> = varying
                .iter()
                .zip(&below)
                .map(|(&table, below)| {
                    let mut totals = [ONE; 2];
                    let mut free = self.variables - round - 1;
                    for &factor_idx in &self.tables[table] {
                        let [even, odd] =
                            self.masses[factor_idx].ok_or(RecordKernelError::SharedState)?;
                        let factor = &self.factors[factor_idx];
                        let dep = factor.depends(round);
                        let [zero, one] = if dep { [even, odd] } else { [even + odd; 2] };
                        totals = [mul(totals[0], zero), mul(totals[1], one)];
                        free -= factor.remaining(round) - usize::from(dep);
                    }
                    if free > 0 {
                        totals = [ZERO; 2];
                    }
                    Ok([totals[0] + below[0], totals[1] + below[1]])
                })
                .collect::<Result<_, RecordKernelError>>()?;

            let tail_val = |table: usize| -> F128 {
                self.factors(table).fold(ONE, |acc, factor| {
                    let t = factor.tail.first().copied().unwrap_or_else(|| factor.at(0));
                    mul(acc, t)
                })
            };

            for (slot, &m_idx) in pending.iter().enumerate() {
                let dst = &mut sums[slot];
                for term in &self.members[m_idx].terms {
                    if term.vanishes || term.coefficient == ZERO {
                        continue;
                    }
                    let Some(var_table) = term.varying_table else {
                        continue;
                    };
                    let Ok(v_idx) = varying.binary_search(&var_table) else {
                        continue;
                    };
                    let mut scale = term.coefficient;
                    for &table in &term.tables {
                        if table != var_table {
                            scale = mul(scale, tail_val(table));
                        }
                    }
                    let [p0, p1] = past[v_idx];
                    dst[0] += mul(scale, p0);
                    dst[1] += mul(scale, p0 + p1);
                }
            }
        }

        for total in &mut sums {
            while total.len() > 2 && total.last() == Some(&ZERO) {
                let _ = total.pop();
            }
        }
        Ok(sums)
    }
}
