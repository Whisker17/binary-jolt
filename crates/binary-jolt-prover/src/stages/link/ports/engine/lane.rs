//! Lane-round (`round < lanes`) sumcheck pass for [`Group`].
//!
//! Splits lane-varying factors into record-independent (`const_lane`),
//! small-domain (`SmallLane`: dictionary-compressed pointer tables or factored
//! pushed weights with `high.len() <= 8`), and full-domain dense (`FullLane`).
//! Accumulates per-worker hoisted state across 256-record chunks without
//! per-chunk heap allocations, finalizing polynomial convolutions once per
//! worker thread.

mod access;
mod cache;

use super::{add_nested, mul, Group, ONE, RECORDS_PER_CHUNK, ZERO};
use access::{
    convolve_single, eval_pair_slices, eval_var_lane_multi, precompute_const_lane, ConstLanePoly,
    LaneFactorAccess, LaneRecAccess, SmallLaneAccess, CHUNK_LOG,
};
use binary_jolt_kernels::link::RecordKernelError;
pub(super) use cache::LaneCache;
use cache::{CachedGroup, CachedKind, MemberAccum, TouchedMask};
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::ops::Range;

const _: () = assert!(RECORDS_PER_CHUNK == 1 << CHUNK_LOG);
const MAX_PAIR_SMALL_BUCKETS: usize = 512;

struct RecTerm {
    member_slot: usize,
    term_idx: usize,
    coeff: F128,
    rec_locals: Vec<usize>,
}

enum LaneKind<'a> {
    ConstOnly {
        const_sum: Vec<F128>,
    },
    SingleSmall {
        small: SmallLaneAccess<'a>,
        const_polys: Vec<ConstLanePoly>,
    },
    PairSmall {
        a: SmallLaneAccess<'a>,
        b: SmallLaneAccess<'a>,
        const_polys: Vec<ConstLanePoly>,
    },
    SingleVar {
        var: LaneFactorAccess<'a>,
        const_polys: Vec<ConstLanePoly>,
    },
    FullAndSmall {
        full: LaneFactorAccess<'a>,
        small: SmallLaneAccess<'a>,
        const_polys: Vec<ConstLanePoly>,
    },
    MultiVar {
        vars: Vec<LaneFactorAccess<'a>>,
        const_polys: Vec<ConstLanePoly>,
    },
}

struct LaneGroup<'a> {
    kind: LaneKind<'a>,
    const_key: Vec<usize>,
    cached_kind: Option<CachedKind>,
    member_terms: Vec<(usize, Vec<RecTerm>)>,
    deg: usize,
}

impl MemberAccum {
    fn for_kind(kind: &LaneKind<'_>) -> Self {
        match kind {
            LaneKind::ConstOnly { .. } => Self::Scalar(ZERO),
            LaneKind::SingleSmall { small, .. } => Self::SmallScalars(vec![ZERO; small.radix]),
            LaneKind::PairSmall { a, b, .. } => Self::SmallScalars(vec![ZERO; a.radix * b.radix]),
            LaneKind::SingleVar { var, .. } => Self::Lane {
                acc: vec![F128Accumulator::default(); var.low.low_len],
                touched: false,
            },
            LaneKind::FullAndSmall { full, small, .. } => Self::FullAndSmall {
                acc: vec![F128Accumulator::default(); small.radix * full.low.low_len],
                touched: TouchedMask::default(),
            },
            LaneKind::MultiVar { .. } => Self::None,
        }
    }
}

struct ActiveTermRef {
    coeff: F128,
    dyn_start: usize,
    dyn_end: usize,
}

struct ActiveMemberRef {
    member_idx: usize,
    slot: usize,
    fixed: F128,
    terms: Range<usize>,
}

struct ActiveGroupRef {
    group_idx: usize,
    mem_start: usize,
    mem_end: usize,
}

/// Per-worker reusable state across 256-record chunks, finalized once per worker.
struct LaneWorker {
    accs: Vec<Vec<F128Accumulator>>,
    group_accums: Vec<Vec<MemberAccum>>,
    chunk_consts: Vec<Option<F128>>,
    used_dyn: Vec<bool>,
    active_dyn_ids: Vec<usize>,
    rec_vals: Vec<F128>,
    poly: Vec<F128>,
    scalars: Vec<(usize, F128)>,
    dyn_pool: Vec<usize>,
    active_terms: Vec<ActiveTermRef>,
    active_members: Vec<ActiveMemberRef>,
    active_groups: Vec<ActiveGroupRef>,
}

impl LaneWorker {
    fn new(groups: &[LaneGroup<'_>], widths: &[usize], rec_count: usize, max_deg: usize) -> Self {
        let group_accums = groups
            .iter()
            .map(|g| {
                g.member_terms
                    .iter()
                    .map(|_| MemberAccum::for_kind(&g.kind))
                    .collect()
            })
            .collect();
        Self {
            accs: widths
                .iter()
                .map(|&w| vec![F128Accumulator::default(); w])
                .collect(),
            group_accums,
            chunk_consts: vec![None; rec_count],
            used_dyn: vec![false; rec_count],
            active_dyn_ids: Vec::with_capacity(rec_count),
            rec_vals: vec![ZERO; rec_count],
            poly: vec![ZERO; max_deg],
            scalars: Vec::with_capacity(widths.len()),
            dyn_pool: Vec::new(),
            active_terms: Vec::new(),
            active_members: Vec::new(),
            active_groups: Vec::new(),
        }
    }

    fn eval_chunk(
        &mut self,
        range: Range<usize>,
        groups: &[LaneGroup<'_>],
        rec_accesses: &[LaneRecAccess<'_>],
    ) {
        let start = range.start;
        if start.is_multiple_of(RECORDS_PER_CHUNK) {
            for (dst, acc) in self.chunk_consts.iter_mut().zip(rec_accesses) {
                *dst = acc.chunk_const(start, range.end);
            }
        } else {
            self.chunk_consts.fill(None);
        }

        self.used_dyn.fill(false);
        self.dyn_pool.clear();
        self.active_terms.clear();
        self.active_members.clear();
        self.active_groups.clear();

        for (group_idx, group) in groups.iter().enumerate() {
            let mem_start = self.active_members.len();
            for (member_idx, (slot, terms)) in group.member_terms.iter().enumerate() {
                let term_start = self.active_terms.len();
                let mut fixed = ZERO;
                for term in terms {
                    let mut coeff = term.coeff;
                    let dyn_start = self.dyn_pool.len();
                    let mut zero = false;
                    for &local in &term.rec_locals {
                        if let Some(c) = self.chunk_consts[local] {
                            if c == ZERO {
                                zero = true;
                                break;
                            }
                            coeff = mul(coeff, c);
                        } else {
                            self.dyn_pool.push(local);
                        }
                    }
                    if !zero && coeff != ZERO {
                        let dyn_end = self.dyn_pool.len();
                        if dyn_end == dyn_start {
                            fixed += coeff;
                            continue;
                        }
                        for &local in &self.dyn_pool[dyn_start..dyn_end] {
                            self.used_dyn[local] = true;
                        }
                        self.active_terms.push(ActiveTermRef {
                            coeff,
                            dyn_start,
                            dyn_end,
                        });
                    } else {
                        self.dyn_pool.truncate(dyn_start);
                    }
                }
                let term_end = self.active_terms.len();
                if term_end == term_start {
                    if fixed == ZERO {
                        continue;
                    }
                    if let MemberAccum::Scalar(acc) = &mut self.group_accums[group_idx][member_idx]
                    {
                        if !range.len().is_multiple_of(2) {
                            *acc += fixed;
                        }
                        continue;
                    }
                }
                self.active_members.push(ActiveMemberRef {
                    member_idx,
                    slot: *slot,
                    fixed,
                    terms: term_start..term_end,
                });
            }
            let mem_end = self.active_members.len();
            if mem_end > mem_start {
                self.active_groups.push(ActiveGroupRef {
                    group_idx,
                    mem_start,
                    mem_end,
                });
            }
        }
        if self.active_groups.is_empty() {
            return;
        }
        self.active_dyn_ids.clear();
        for (i, &u) in self.used_dyn.iter().enumerate() {
            if u {
                self.active_dyn_ids.push(i);
            }
        }

        let eval_terms = |member: &ActiveMemberRef, rec_vals: &[F128]| {
            let mut sum = member.fixed;
            for t in &self.active_terms[member.terms.clone()] {
                let mut val = t.coeff;
                for &local in &self.dyn_pool[t.dyn_start..t.dyn_end] {
                    let fv = rec_vals[local];
                    if fv == ZERO {
                        val = ZERO;
                        break;
                    }
                    if fv != ONE {
                        val *= fv;
                    }
                }
                sum += val;
            }
            sum
        };

        for g in range {
            for &local in &self.active_dyn_ids {
                self.rec_vals[local] = rec_accesses[local].at(g);
            }
            for ag in &self.active_groups {
                let group = &groups[ag.group_idx];
                let members = &self.active_members[ag.mem_start..ag.mem_end];
                let m_accums = &mut self.group_accums[ag.group_idx];
                match &group.kind {
                    LaneKind::ConstOnly { .. } => {
                        for m in members {
                            let sum = eval_terms(m, &self.rec_vals);
                            if let MemberAccum::Scalar(acc) = &mut m_accums[m.member_idx] {
                                *acc += sum;
                            }
                        }
                    }
                    LaneKind::SingleSmall { small, .. } => {
                        let d = small.bucket(g);
                        for m in members {
                            let sum = eval_terms(m, &self.rec_vals);
                            if sum != ZERO {
                                if let MemberAccum::SmallScalars(acc) = &mut m_accums[m.member_idx]
                                {
                                    acc[d] += sum;
                                }
                            }
                        }
                    }
                    LaneKind::PairSmall { a, b, .. } => {
                        let d = a.bucket(g) * b.radix + b.bucket(g);
                        for m in members {
                            let sum = eval_terms(m, &self.rec_vals);
                            if sum != ZERO {
                                if let MemberAccum::SmallScalars(acc) = &mut m_accums[m.member_idx]
                                {
                                    acc[d] += sum;
                                }
                            }
                        }
                    }
                    LaneKind::SingleVar { var, .. } => {
                        let mut v_slice: Option<&[F128]> = None;
                        for m in members {
                            let sum = eval_terms(m, &self.rec_vals);
                            if sum == ZERO {
                                continue;
                            }
                            let slice = *v_slice.get_or_insert_with(|| var.record_slice(g));
                            if let MemberAccum::Lane { acc, touched } = &mut m_accums[m.member_idx]
                            {
                                *touched = true;
                                if sum == ONE {
                                    for (a, &v) in acc.iter_mut().zip(slice) {
                                        a.add(v);
                                    }
                                } else {
                                    for (a, &v) in acc.iter_mut().zip(slice) {
                                        if v != ZERO {
                                            a.fmadd(sum, v);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    LaneKind::FullAndSmall { full, small, .. } => {
                        let mut v_slice: Option<&[F128]> = None;
                        let d = small.bucket(g);
                        let low_len = full.low.low_len;
                        let base = d * low_len;
                        for m in members {
                            let sum = eval_terms(m, &self.rec_vals);
                            if sum == ZERO {
                                continue;
                            }
                            let slice = *v_slice.get_or_insert_with(|| full.record_slice(g));
                            if let MemberAccum::FullAndSmall { acc, touched } =
                                &mut m_accums[m.member_idx]
                            {
                                touched.set(d);
                                let dst = &mut acc[base..base + low_len];
                                if sum == ONE {
                                    for (a, &v) in dst.iter_mut().zip(slice) {
                                        a.add(v);
                                    }
                                } else {
                                    for (a, &v) in dst.iter_mut().zip(slice) {
                                        if v != ZERO {
                                            a.fmadd(sum, v);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    LaneKind::MultiVar { vars, const_polys } => {
                        self.scalars.clear();
                        for m in members {
                            let sum = eval_terms(m, &self.rec_vals);
                            if sum != ZERO {
                                self.scalars.push((m.slot, sum));
                            }
                        }
                        if self.scalars.is_empty() {
                            continue;
                        }
                        let len =
                            eval_var_lane_multi(vars, const_polys, g, &mut self.poly, group.deg);
                        for &(slot, scale) in &self.scalars {
                            let dst = &mut self.accs[slot];
                            for (acc, &p) in dst.iter_mut().zip(&self.poly[..len]) {
                                if p != ZERO {
                                    acc.fmadd(scale, p);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn finish(mut self, groups: &[LaneGroup<'_>]) -> Vec<Vec<F128>> {
        let mut v_reduced = Vec::new();
        for (group, m_accums) in groups.iter().zip(self.group_accums) {
            for ((slot, _), accum) in group.member_terms.iter().zip(m_accums) {
                let dst = &mut self.accs[*slot];
                match (&group.kind, accum) {
                    (LaneKind::ConstOnly { const_sum }, MemberAccum::Scalar(s)) => {
                        if s != ZERO {
                            for (acc, &c) in dst.iter_mut().zip(const_sum) {
                                if c != ZERO {
                                    acc.fmadd(s, c);
                                }
                            }
                        }
                    }
                    (
                        LaneKind::SingleSmall { small, const_polys },
                        MemberAccum::SmallScalars(buckets),
                    ) => {
                        let low_len = small.low.low_len;
                        v_reduced.clear();
                        v_reduced.resize(low_len, ZERO);
                        let mut any = false;
                        for (d, &scale) in buckets.iter().enumerate() {
                            if scale != ZERO {
                                any = true;
                                for (out, &v) in v_reduced.iter_mut().zip(small.bucket_slice(d)) {
                                    *out += mul(scale, v);
                                }
                            }
                        }
                        if any {
                            convolve_single(small.low, &v_reduced, const_polys, dst);
                        }
                    }
                    (
                        LaneKind::PairSmall { a, b, const_polys },
                        MemberAccum::SmallScalars(buckets),
                    ) => {
                        for (idx, &scale) in buckets.iter().enumerate() {
                            if scale == ZERO {
                                continue;
                            }
                            let da = idx / b.radix;
                            let db = idx % b.radix;
                            let len = eval_pair_slices(
                                a.low,
                                a.bucket_slice(da),
                                b.low,
                                b.bucket_slice(db),
                                const_polys,
                                &mut self.poly,
                                group.deg,
                            );
                            for (acc, &p) in dst.iter_mut().zip(&self.poly[..len]) {
                                if p != ZERO {
                                    acc.fmadd(scale, p);
                                }
                            }
                        }
                    }
                    (
                        LaneKind::SingleVar { var, const_polys },
                        MemberAccum::Lane { acc, touched },
                    ) => {
                        if !touched {
                            continue;
                        }
                        v_reduced.clear();
                        v_reduced.extend(acc.into_iter().map(Accumulator::reduce));
                        convolve_single(var.low, &v_reduced, const_polys, dst);
                    }
                    (
                        LaneKind::FullAndSmall {
                            full,
                            small,
                            const_polys,
                        },
                        MemberAccum::FullAndSmall { acc, touched },
                    ) => {
                        let low_len = full.low.low_len;
                        touched.for_each(|d| {
                            v_reduced.clear();
                            v_reduced.extend(
                                acc[d * low_len..(d + 1) * low_len]
                                    .iter()
                                    .copied()
                                    .map(Accumulator::reduce),
                            );
                            let len = eval_pair_slices(
                                full.low,
                                &v_reduced,
                                small.low,
                                small.bucket_slice(d),
                                const_polys,
                                &mut self.poly,
                                group.deg,
                            );
                            for (a, &p) in dst.iter_mut().zip(&self.poly[..len]) {
                                if p != ZERO {
                                    a.add(p);
                                }
                            }
                        });
                    }
                    _ => {}
                }
            }
        }
        self.accs
            .into_iter()
            .map(|row| row.into_iter().map(Accumulator::reduce).collect())
            .collect()
    }
}

impl Group {
    /// Record-outer / lane-inner sumcheck pass for `round < lanes`.
    pub(super) fn pass_lane(
        &mut self,
        round: usize,
        pending: &[usize],
    ) -> Result<Vec<Vec<F128>>, RecordKernelError> {
        let _span = tracing::info_span!("mext.link.family.round").entered();
        let widths: Vec<usize> = pending.iter().map(|&i| self.members[i].width).collect();
        let mut cached_prefix: Option<Vec<Vec<F128>>> = None;
        let mut only_terms: Option<Vec<(usize, usize)>> = None;
        if let Some(cache) = &self.lane_cache {
            if cache.members.as_slice() == pending {
                let eval = cache.eval(&self.factors, self.lanes, round, &widths)?;
                if cache.uncached_terms.is_empty() {
                    return Ok(eval);
                }
                cached_prefix = Some(eval);
                only_terms = Some(cache.uncached_terms.clone());
            } else {
                self.lane_cache = None;
            }
        }

        let rem_lanes = self.lanes - round;
        let lane_pairs = 1usize << (rem_lanes - 1);
        let live = self.live;
        let want_cache = cached_prefix.is_none() && round + 1 < self.lanes;

        let mut rec_factor_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut rec_factor_ids: Vec<usize> = Vec::new();
        type GroupKey = (Vec<usize>, Vec<usize>);
        let mut group_map: BTreeMap<GroupKey, usize> = BTreeMap::new();
        let mut group_keys: Vec<GroupKey> = Vec::new();
        let mut group_entries: Vec<Vec<RecTerm>> = Vec::new();

        for &m_idx in pending {
            if !self.members[m_idx].varying.is_empty() {
                return Err(RecordKernelError::SharedState);
            }
        }
        let mut classify_term = |slot: usize, term_idx: usize| {
            let term = &self.members[pending[slot]].terms[term_idx];
            if term.coefficient == ZERO {
                return;
            }
            let mut var_lane = Vec::new();
            let mut const_lane = Vec::new();
            let mut rec_locals = Vec::new();
            let mut coeff = term.coefficient;
            for &f_idx in &term.factors {
                let factor = &self.factors[f_idx];
                if factor.depends_in(round..self.lanes) {
                    if factor.high.is_empty() {
                        const_lane.push(f_idx);
                    } else {
                        var_lane.push(f_idx);
                    }
                } else if factor.remaining(round) == 0 {
                    let c = factor.at(0);
                    if c == ZERO {
                        return;
                    }
                    coeff = mul(coeff, c);
                } else {
                    let local = *rec_factor_map.entry(f_idx).or_insert_with(|| {
                        let id = rec_factor_ids.len();
                        rec_factor_ids.push(f_idx);
                        id
                    });
                    rec_locals.push(local);
                }
            }
            if coeff == ZERO {
                return;
            }
            var_lane.sort_unstable();
            const_lane.sort_unstable();
            rec_locals.sort_unstable_by_key(|&local| {
                let f = &self.factors[rec_factor_ids[local]];
                (!f.is_indicator, !f.vanishes_tail, rec_factor_ids[local])
            });
            let key = (var_lane, const_lane);
            let g_idx = *group_map.entry(key.clone()).or_insert_with(|| {
                let id = group_keys.len();
                group_keys.push(key);
                group_entries.push(Vec::new());
                id
            });
            group_entries[g_idx].push(RecTerm {
                member_slot: slot,
                term_idx,
                coeff,
                rec_locals,
            });
        };
        if let Some(terms) = &only_terms {
            for &(slot, term_idx) in terms {
                classify_term(slot, term_idx);
            }
        } else {
            for (slot, &m_idx) in pending.iter().enumerate() {
                for term_idx in 0..self.members[m_idx].terms.len() {
                    classify_term(slot, term_idx);
                }
            }
        }

        let rec_accesses: Vec<LaneRecAccess<'_>> = rec_factor_ids
            .iter()
            .map(|&f_idx| LaneRecAccess::new(&self.factors[f_idx], self.lanes, round))
            .collect();

        let mut groups: Vec<LaneGroup<'_>> = Vec::with_capacity(group_keys.len());
        let mut any_cacheable = false;
        let mut uncached_terms: Vec<(usize, usize)> = Vec::new();
        for ((var_key, const_key), terms) in group_keys.into_iter().zip(group_entries) {
            let const_accesses: Vec<LaneFactorAccess<'_>> = const_key
                .iter()
                .map(|&f_idx| LaneFactorAccess::new(&self.factors[f_idx], self.lanes, round))
                .collect();
            let (const_polys, const_sum) = precompute_const_lane(&const_accesses, lane_pairs);
            // A product of lane factors can vanish at every boolean pair in `round`
            // (e.g. `x_1 * (1 - x_1)` at round 0) yet become non-zero in later lane
            // rounds, so keep the group when populating `LaneCache`.
            if !want_cache && const_polys.is_empty() {
                continue;
            }
            let deg = var_key.len() + const_key.len() + 1;
            let (kind, cached_kind) = match var_key.as_slice() {
                [] => {
                    if !want_cache
                        && (const_sum.is_empty() || (const_sum.len() == 1 && const_sum[0] == ZERO))
                    {
                        continue;
                    }
                    (
                        LaneKind::ConstOnly { const_sum },
                        Some(CachedKind::ConstOnly),
                    )
                }
                &[f_idx] => {
                    if let Some(small) =
                        SmallLaneAccess::try_new(&self.factors[f_idx], self.lanes, round)
                    {
                        (
                            LaneKind::SingleSmall { small, const_polys },
                            Some(CachedKind::SingleSmall { small_idx: f_idx }),
                        )
                    } else {
                        (
                            LaneKind::SingleVar {
                                var: LaneFactorAccess::new(&self.factors[f_idx], self.lanes, round),
                                const_polys,
                            },
                            Some(CachedKind::SingleVar { var_idx: f_idx }),
                        )
                    }
                }
                &[f0, f1] => {
                    let s0 = SmallLaneAccess::try_new(&self.factors[f0], self.lanes, round);
                    let s1 = SmallLaneAccess::try_new(&self.factors[f1], self.lanes, round);
                    match (s0, s1) {
                        (Some(a), Some(b)) if a.radix * b.radix <= MAX_PAIR_SMALL_BUCKETS => (
                            LaneKind::PairSmall { a, b, const_polys },
                            Some(CachedKind::PairSmall {
                                a_idx: f0,
                                b_idx: f1,
                                b_radix: b.radix,
                            }),
                        ),
                        (Some(a), Some(b)) if b.radix < a.radix => (
                            LaneKind::FullAndSmall {
                                full: LaneFactorAccess::new(&self.factors[f0], self.lanes, round),
                                small: b,
                                const_polys,
                            },
                            Some(CachedKind::FullAndSmall {
                                full_idx: f0,
                                small_idx: f1,
                            }),
                        ),
                        (Some(small), _) => (
                            LaneKind::FullAndSmall {
                                full: LaneFactorAccess::new(&self.factors[f1], self.lanes, round),
                                small,
                                const_polys,
                            },
                            Some(CachedKind::FullAndSmall {
                                full_idx: f1,
                                small_idx: f0,
                            }),
                        ),
                        (None, Some(small)) => (
                            LaneKind::FullAndSmall {
                                full: LaneFactorAccess::new(&self.factors[f0], self.lanes, round),
                                small,
                                const_polys,
                            },
                            Some(CachedKind::FullAndSmall {
                                full_idx: f0,
                                small_idx: f1,
                            }),
                        ),
                        (None, None) => (
                            LaneKind::MultiVar {
                                vars: vec![
                                    LaneFactorAccess::new(&self.factors[f0], self.lanes, round),
                                    LaneFactorAccess::new(&self.factors[f1], self.lanes, round),
                                ],
                                const_polys,
                            },
                            None,
                        ),
                    }
                }
                many => (
                    LaneKind::MultiVar {
                        vars: many
                            .iter()
                            .map(|&f_idx| {
                                LaneFactorAccess::new(&self.factors[f_idx], self.lanes, round)
                            })
                            .collect(),
                        const_polys,
                    },
                    None,
                ),
            };
            if cached_kind.is_some() {
                any_cacheable = true;
            } else if want_cache {
                uncached_terms.extend(terms.iter().map(|t| (t.member_slot, t.term_idx)));
            }
            let mut by_member: BTreeMap<usize, Vec<RecTerm>> = BTreeMap::new();
            for term in terms {
                by_member.entry(term.member_slot).or_default().push(term);
            }
            groups.push(LaneGroup {
                kind,
                const_key,
                cached_kind,
                member_terms: by_member.into_iter().collect(),
                deg,
            });
        }

        let max_deg = groups.iter().map(|g| g.deg).max().unwrap_or(2).max(2);
        let rec_count = rec_accesses.len();
        let chunks = live.div_ceil(RECORDS_PER_CHUNK);

        if want_cache && any_cacheable {
            let group_low_lens: Vec<usize> = groups
                .iter()
                .map(|g| match &g.kind {
                    LaneKind::SingleVar { var, .. } => var.low.low_len,
                    LaneKind::FullAndSmall { full, .. } => full.low.low_len,
                    _ => 0,
                })
                .collect();
            let (merged_groups, multi_sums) = if chunks <= 1 {
                let mut worker = LaneWorker::new(&groups, &widths, rec_count, max_deg);
                if live > 0 {
                    worker.eval_chunk(0..live, &groups, &rec_accesses);
                }
                let multi: Vec<Vec<F128>> = worker
                    .accs
                    .into_iter()
                    .map(|row| row.into_iter().map(Accumulator::reduce).collect())
                    .collect();
                (worker.group_accums, multi)
            } else {
                (0..chunks)
                    .into_par_iter()
                    .with_min_len(chunks.div_ceil(rayon::current_num_threads() * 4))
                    .fold(
                        || LaneWorker::new(&groups, &widths, rec_count, max_deg),
                        |mut worker, chunk| {
                            let start = chunk * RECORDS_PER_CHUNK;
                            worker.eval_chunk(
                                start..(start + RECORDS_PER_CHUNK).min(live),
                                &groups,
                                &rec_accesses,
                            );
                            worker
                        },
                    )
                    .map(|worker| {
                        let multi: Vec<Vec<F128>> = worker
                            .accs
                            .into_iter()
                            .map(|row| row.into_iter().map(Accumulator::reduce).collect())
                            .collect();
                        (worker.group_accums, multi)
                    })
                    .reduce_with(|(mut lg_all, lm), (rg_all, rm)| {
                        for ((lg, rg), &low_len) in
                            lg_all.iter_mut().zip(rg_all).zip(&group_low_lens)
                        {
                            for (la, ra) in lg.iter_mut().zip(rg) {
                                la.merge(ra, low_len);
                            }
                        }
                        (lg_all, add_nested(lm, rm))
                    })
                    .ok_or(RecordKernelError::SharedState)?
            };
            let cached_groups = groups
                .into_iter()
                .zip(merged_groups)
                .zip(group_low_lens)
                .filter_map(|((g, accums), low_len)| {
                    let kind = g.cached_kind?;
                    Some(CachedGroup {
                        const_key: g.const_key,
                        deg: g.deg,
                        kind,
                        entries: g
                            .member_terms
                            .into_iter()
                            .zip(accums)
                            .map(|((slot, _), acc)| (slot, acc.into_cached(low_len)))
                            .collect(),
                    })
                })
                .collect();
            let cache = LaneCache {
                members: pending.to_vec(),
                groups: cached_groups,
                uncached_terms,
            };
            let mut sums = cache.eval(&self.factors, self.lanes, round, &widths)?;
            if !cache.uncached_terms.is_empty() {
                sums = add_nested(multi_sums, sums);
                for total in &mut sums {
                    while total.len() > 2 && total.last() == Some(&ZERO) {
                        let _ = total.pop();
                    }
                }
            }
            self.lane_cache = Some(cache);
            return Ok(sums);
        }

        let mut sums = if chunks <= 1 {
            let mut worker = LaneWorker::new(&groups, &widths, rec_count, max_deg);
            if live > 0 {
                worker.eval_chunk(0..live, &groups, &rec_accesses);
            }
            worker.finish(&groups)
        } else {
            (0..chunks)
                .into_par_iter()
                .fold(
                    || LaneWorker::new(&groups, &widths, rec_count, max_deg),
                    |mut worker, chunk| {
                        let start = chunk * RECORDS_PER_CHUNK;
                        worker.eval_chunk(
                            start..(start + RECORDS_PER_CHUNK).min(live),
                            &groups,
                            &rec_accesses,
                        );
                        worker
                    },
                )
                .map(|worker| worker.finish(&groups))
                .reduce_with(add_nested)
                .ok_or(RecordKernelError::SharedState)?
        };
        if let Some(prefix) = cached_prefix {
            sums = add_nested(sums, prefix);
        }
        for total in &mut sums {
            while total.len() > 2 && total.last() == Some(&ZERO) {
                let _ = total.pop();
            }
        }
        Ok(sums)
    }
}
