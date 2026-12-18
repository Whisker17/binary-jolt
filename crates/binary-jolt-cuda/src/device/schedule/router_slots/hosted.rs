use std::ffi::c_void;
use std::ops::Range;

use binary_jolt_prover::stages::hosted::device::BridgeGatherSpec;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::slots::GATHER_DEGREES;
use jolt_field::F128;

use super::super::outer::Slots;
use super::super::router_cycles::bridge::ResidentPrefixProvider;
use super::{ScheduleError, TableId, DEGREE, ROUTER_SLOTS};
use crate::device::{DeviceTable, ProofContext, Shape};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PrefixPlan {
    pub(super) members: usize,
    pub(super) rounds: usize,
    pub(super) shares: usize,
}

impl PrefixPlan {
    fn width(self) -> usize {
        1 << self.rounds
    }

    fn pair_stride(self) -> usize {
        2 + 2 * self.width()
    }

    fn ranges(self) -> usize {
        self.members * (1 + self.shares)
    }

    fn fields(self, pairs: usize) -> Result<usize, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if self.rounds >= usize::BITS as usize - 1 {
            return Err(refuse());
        }
        let ranges = self
            .shares
            .checked_add(1)
            .and_then(|width| self.members.checked_mul(width))
            .ok_or_else(refuse)?;
        pairs
            .checked_mul(self.pair_stride())
            .and_then(|fields| fields.checked_add(ranges))
            .ok_or_else(refuse)
    }
}

pub(crate) fn validate_gather(
    gather: &BridgeGatherSpec<'_>,
    rounds: usize,
) -> Result<(), ScheduleError> {
    let refuse = || ScheduleError::at(0, Failure::TableShape);
    let width = 1usize
        .checked_shl(u32::try_from(rounds).map_err(|_| refuse())?)
        .filter(|_| rounds > 0)
        .ok_or_else(refuse)?;
    let pairs = gather.pairs.len();
    if gather.coefficients.len() != pairs
        || gather.outputs.iter().any(|slot| slot / 2 >= pairs)
        || gather
            .exit_shares
            .iter()
            .any(|range| range.start > range.end || range.end > pairs)
        || gather
            .pairs
            .iter()
            .flatten()
            .any(|table| table.len() != width)
    {
        return Err(refuse());
    }
    Ok(())
}

/// Device-resident prefix gather tables bound to a declared `router.slots` prefix layout.
#[derive(Debug)]
pub struct ResidentPrefixTables {
    fields: DeviceTable<F128>,
    pairs: u32,
    members: usize,
    shares: usize,
}

impl ResidentPrefixTables {
    pub(crate) fn gather_fields(
        members: usize,
        shares: usize,
        pairs: usize,
    ) -> Result<usize, ScheduleError> {
        PrefixPlan {
            members,
            shares,
            rounds: GATHER_DEGREES.len(),
        }
        .fields(pairs)
    }

    pub fn new(
        fields: DeviceTable<F128>,
        pairs: u32,
        members: usize,
        shares: usize,
        rounds: usize,
    ) -> Result<Self, ScheduleError> {
        let plan = PrefixPlan {
            members,
            rounds,
            shares,
        };
        let expected = plan.fields(pairs as usize)?;
        if members == 0 || rounds == 0 || fields.len() != expected {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok(Self {
            fields,
            pairs,
            members,
            shares,
        })
    }

    pub fn members(&self) -> usize {
        self.members
    }

    pub fn shares(&self) -> usize {
        self.shares
    }

    pub fn pairs(&self) -> u32 {
        self.pairs
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn fields_table(&self) -> &DeviceTable<F128> {
        &self.fields
    }
}

#[derive(Debug)]
pub(super) struct GatherLayout {
    fields: TableId<F128>,
    receipt: TableId<F128>,
    pairs: u32,
    bytes: u64,
}

/// Validated member pair counts and disjoint exit-share ranges for a pre-built
/// device-resident prefix buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentGatherPlan {
    member_pairs: Vec<usize>,
    exit_shares: Vec<Vec<Range<usize>>>,
    total_pairs: usize,
    shares: usize,
}

impl ResidentGatherPlan {
    /// Validates per-member pair counts and share ranges before binding any
    /// device-resident gather table.
    pub fn new(
        member_pairs: Vec<usize>,
        exit_shares: Vec<Vec<Range<usize>>>,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if member_pairs.is_empty() || member_pairs.len() != exit_shares.len() {
            return Err(refuse());
        }
        let mut total_pairs = 0_usize;
        let mut shares = 0_usize;
        for (&count, member_shares) in member_pairs.iter().zip(&exit_shares) {
            total_pairs = total_pairs.checked_add(count).ok_or_else(refuse)?;
            shares = shares.max(member_shares.len());
            for range in member_shares {
                if range.start > range.end || range.end > count {
                    return Err(refuse());
                }
            }
        }
        Ok(Self {
            member_pairs,
            exit_shares,
            total_pairs,
            shares,
        })
    }

    /// Builds a validated resident gather plan from ordered prefix providers.
    pub fn from_providers(
        providers: &[&dyn ResidentPrefixProvider],
    ) -> Result<Self, ScheduleError> {
        let member_pairs = providers.iter().map(|p| p.pair_count()).collect();
        let exit_shares = providers
            .iter()
            .map(|p| p.exit_share_ranges().to_vec())
            .collect();
        Self::new(member_pairs, exit_shares)
    }

    pub fn total_pairs(&self) -> usize {
        self.total_pairs
    }

    pub fn member_count(&self) -> usize {
        self.member_pairs.len()
    }

    pub fn shares(&self) -> usize {
        self.shares
    }

    pub(super) fn member_pairs(&self) -> &[usize] {
        &self.member_pairs
    }

    /// Encodes the validated range header (`plan.ranges()` fields) for staging
    /// at the front of the resident gather buffer.
    pub(super) fn encoded_ranges(&self, plan: PrefixPlan) -> Result<Vec<F128>, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if self.member_pairs.len() != plan.members || self.shares != plan.shares {
            return Err(refuse());
        }
        let encoded =
            |start: usize, end: usize| F128::from_raw((start as u128) | ((end as u128) << 64));
        let mut header = Vec::with_capacity(plan.ranges());
        let mut first = 0_usize;
        for (&count, member_shares) in self.member_pairs.iter().zip(&self.exit_shares) {
            let end = first.checked_add(count).ok_or_else(refuse)?;
            header.push(encoded(first, end));
            for share in 0..plan.shares {
                let range = member_shares
                    .get(share)
                    .map_or(first..first, |r| (first + r.start)..(first + r.end));
                header.push(encoded(range.start, range.end));
            }
            first = end;
        }
        Ok(header)
    }
}

/// Validates every encoded range and every pair's member ID in a gather buffer
/// before any device kernel indexes member ranges, receipts or pairs.
pub fn validate_resident_gather_fields(
    fields: &[F128],
    members: usize,
    rounds: usize,
    shares: usize,
    pairs: usize,
) -> Result<(), ScheduleError> {
    let refuse = || ScheduleError::at(0, Failure::TableShape);
    if members == 0 || rounds == 0 || rounds >= usize::BITS as usize {
        return Err(refuse());
    }
    let plan = PrefixPlan {
        members,
        rounds,
        shares,
    };
    let expected = plan.fields(pairs)?;
    let ranges = plan.ranges();
    let stride = plan.pair_stride();
    if fields.len() < expected {
        return Err(refuse());
    }
    let mut expected_first = 0_u64;
    for member in 0..members {
        let base = member * (1 + shares);
        let total = fields[base].to_raw();
        let (m_start, m_end) = (total as u64, (total >> 64) as u64);
        if m_start != expected_first || m_start > m_end || m_end > pairs as u64 {
            return Err(refuse());
        }
        expected_first = m_end;
        for share in 1..=shares {
            let raw = fields[base + share].to_raw();
            let (s_start, s_end) = (raw as u64, (raw >> 64) as u64);
            if s_start > s_end || s_start < m_start || s_end > m_end {
                return Err(refuse());
            }
        }
        for pair in m_start as usize..m_end as usize {
            let raw = fields[ranges + pair * stride + 1].to_raw();
            let (member_id, hi) = (raw as u64, (raw >> 64) as u64);
            if hi != 0 || member_id != member as u64 {
                return Err(refuse());
            }
        }
    }
    if expected_first != pairs as u64 {
        return Err(refuse());
    }
    Ok(())
}

impl GatherLayout {
    pub(super) fn declare(
        shape: &mut Shape,
        plan: PrefixPlan,
        pairs: usize,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let fields = plan.fields(pairs)?;
        let pairs = u32::try_from(pairs).map_err(|_| refuse())?;
        let receipt_fields = DEGREE + 1 + plan.members;
        let bytes = fields
            .checked_add(receipt_fields)
            .and_then(|len| len.checked_mul(size_of::<F128>()))
            .ok_or_else(refuse)? as u64;
        Ok(Self {
            fields: shape.table::<F128>(fields, ROUTER_SLOTS..=ROUTER_SLOTS)?,
            receipt: shape.table::<F128>(receipt_fields, ROUTER_SLOTS..=ROUTER_SLOTS)?,
            pairs,
            bytes,
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(super) fn accepts(
        &self,
        plan: PrefixPlan,
        gathers: &[BridgeGatherSpec<'_>],
    ) -> Result<Option<usize>, ScheduleError> {
        for gather in gathers {
            validate_gather(gather, plan.rounds)?;
        }
        if gathers.len() != plan.members {
            return Ok(None);
        }
        let max_shares = gathers
            .iter()
            .map(|gather| gather.exit_shares.len())
            .max()
            .unwrap_or(0);
        if max_shares != plan.shares {
            return Ok(None);
        }
        Ok(gathers.iter().try_fold(0usize, |count, gather| {
            if !gather.outputs.is_empty() || gather.exit_shares.len() > plan.shares {
                return None;
            }
            count
                .checked_add(gather.pairs.len())
                .filter(|&count| count <= self.pairs as usize)
        }))
    }

    /// Binds pre-built device-resident gather pairs with a validated
    /// [`ResidentGatherPlan`], staging only the validated range header so no
    /// out-of-range member or pair index can reach CUDA kernels.
    pub(super) fn bind_resident(
        &self,
        ctx: &ProofContext,
        plan: PrefixPlan,
        fields: DeviceTable<F128>,
        resident: &ResidentGatherPlan,
    ) -> Result<GatherTables, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let pairs = resident.total_pairs();
        let expected = plan.fields(pairs)?;
        if pairs > self.pairs as usize
            || fields.len() < expected
            || fields.is_read_only()
            || !ctx.same_context(&fields.ctx)
        {
            return Err(refuse());
        }
        let header = resident.encoded_ranges(plan)?;
        let header_view = DeviceTable::<F128>::new(ctx.clone(), fields.lease.clone(), header.len());
        ctx.write_host(&header_view, &header)?;
        // Stamp each pair's authoritative member ID slot (`pair[1]`) from the
        // validated `ResidentGatherPlan` so pair IDs always match staged ranges.
        let mut pair_index = 0_usize;
        for (member, &count) in resident.member_pairs().iter().enumerate() {
            let member_field = [F128::from_raw(member as u128)];
            for _ in 0..count {
                let offset = plan.ranges() + pair_index * plan.pair_stride() + 1;
                ctx.write_host_at(&fields, offset, &member_field)?;
                pair_index += 1;
            }
        }
        Ok(GatherTables {
            fields,
            receipt: ctx.reserve(self.receipt, DEGREE + 1 + plan.members)?,
            pairs: u32::try_from(pairs).map_err(|_| refuse())?,
            plan,
        })
    }

    /// Streams range headers and gather pairs directly into `self.fields` via
    /// pinned upload slots (`ctx.stage_with`), avoiding any intermediate host
    /// `Vec<F128>` materialization.
    pub(super) fn stage_resident(
        &self,
        ctx: &ProofContext,
        plan: PrefixPlan,
        gathers: &[BridgeGatherSpec<'_>],
    ) -> Result<(DeviceTable<F128>, ResidentGatherPlan), ScheduleError> {
        let pairs = self
            .accepts(plan, gathers)?
            .ok_or(ScheduleError::Unsupported {
                op_index: 0,
                op: "hosted gathers outside the declared prefix capacity",
            })?;
        let resident = ResidentGatherPlan::new(
            gathers.iter().map(|g| g.pairs.len()).collect(),
            gathers.iter().map(|g| g.exit_shares.to_vec()).collect(),
        )?;
        let header = resident.encoded_ranges(plan)?;
        let ranges = plan.ranges();
        let stride = plan.pair_stride();
        let width = plan.width();
        let total = plan.fields(pairs)?;
        let mut pair_owner = Vec::with_capacity(pairs);
        for (member, gather) in gathers.iter().enumerate() {
            for local in 0..gather.pairs.len() {
                pair_owner.push((member, local));
            }
        }
        let table = ctx.reserve(self.fields, total)?;
        ctx.stage_with(&table, total, |first, dst: &mut [F128]| {
            for (offset, slot) in dst.iter_mut().enumerate() {
                let idx = first + offset;
                *slot = if idx < ranges {
                    header[idx]
                } else {
                    let rel = idx - ranges;
                    let pair_idx = rel / stride;
                    let lane = rel % stride;
                    let (member, local) = pair_owner[pair_idx];
                    let gather = &gathers[member];
                    if lane == 0 {
                        gather.coefficients[local]
                    } else if lane == 1 {
                        F128::from_raw(member as u128)
                    } else if lane < 2 + width {
                        gather.pairs[local][0][lane - 2]
                    } else {
                        gather.pairs[local][1][lane - 2 - width]
                    }
                };
            }
            Ok::<_, ScheduleError>(())
        })?;
        Ok((table, resident))
    }

    pub(super) fn prepare(
        &self,
        ctx: &ProofContext,
        plan: PrefixPlan,
        gathers: &[BridgeGatherSpec<'_>],
    ) -> Result<GatherTables, ScheduleError> {
        let (fields, resident) = self.stage_resident(ctx, plan, gathers)?;
        Ok(GatherTables {
            fields,
            receipt: ctx.reserve(self.receipt, DEGREE + 1 + plan.members)?,
            pairs: resident.total_pairs() as u32,
            plan,
        })
    }

    pub(super) fn prepare_resident(
        &self,
        ctx: &ProofContext,
        plan: PrefixPlan,
        resident: &ResidentPrefixTables,
    ) -> Result<GatherTables, ScheduleError> {
        let expected = plan.fields(resident.pairs as usize)?;
        if !resident.fields.ctx.same_context(ctx)
            || resident.members != plan.members
            || resident.shares != plan.shares
            || resident.pairs > self.pairs
            || resident.fields.len() != expected
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok(GatherTables {
            fields: resident.fields.clone(),
            receipt: ctx.reserve(self.receipt, DEGREE + 1 + plan.members)?,
            pairs: resident.pairs,
            plan,
        })
    }
}

pub(super) struct GatherTables {
    pub(super) fields: DeviceTable<F128>,
    pub(super) receipt: DeviceTable<F128>,
    pairs: u32,
    plan: PrefixPlan,
}

impl GatherTables {
    pub(super) fn output(&self) -> Result<Vec<F128>, ScheduleError> {
        let fields = self.receipt.to_host()?;
        Ok(fields.into_iter().skip(DEGREE + 1).collect())
    }

    pub(super) fn round<'a>(
        &'a self,
        step: &impl Slots<&'a DeviceTable<F128>>,
        round: usize,
        challenge: *const c_void,
        coefficient: *const c_void,
    ) -> Result<GatherRound, Failure> {
        Ok(GatherRound {
            pairs: step
                .input(&self.fields)?
                .wrapping_byte_add(self.plan.ranges() * size_of::<F128>()),
            receipt: step.input(&self.receipt)?,
            coefficient,
            challenge,
            out: step.destination().0.cast_const(),
            count: self.pairs,
            width: self.plan.width() as u32,
            round: round as u32,
            last: u32::from(round + 1 == self.plan.rounds),
            members: self.plan.members as u32,
            shares: self.plan.shares as u32,
        })
    }

    pub(super) fn exit<'a>(
        &'a self,
        step: &impl Slots<&'a DeviceTable<F128>>,
        first: usize,
        len: usize,
        bind: usize,
        coefficient: *const c_void,
    ) -> Result<GatherExit, Failure> {
        let ranges = step.input(&self.fields)?;
        Ok(GatherExit {
            pairs: ranges.wrapping_byte_add(self.plan.ranges() * size_of::<F128>()),
            ranges,
            receipt: step.input(&self.receipt)?,
            coefficient,
            challenge: step.draw(bind)?,
            out: step.destination().0.cast_const(),
            members: self.plan.members as u32,
            width: self.plan.width() as u32,
            shares: self.plan.shares as u32,
            first: first as u32,
            len: len as u32,
            pairs_count: self.pairs,
        })
    }
}

#[repr(C)]
pub(super) struct GatherRound {
    pairs: *const c_void,
    receipt: *const c_void,
    coefficient: *const c_void,
    challenge: *const c_void,
    out: *const c_void,
    count: u32,
    width: u32,
    round: u32,
    last: u32,
    members: u32,
    shares: u32,
}

#[repr(C)]
pub(super) struct GatherExit {
    pairs: *const c_void,
    ranges: *const c_void,
    receipt: *const c_void,
    coefficient: *const c_void,
    challenge: *const c_void,
    out: *const c_void,
    members: u32,
    width: u32,
    shares: u32,
    first: u32,
    len: u32,
    pairs_count: u32,
}

const _: () = assert!(size_of::<GatherRound>() == 5 * 8 + 6 * 4);
const _: () = assert!(size_of::<GatherExit>() == 6 * 8 + 6 * 4);
