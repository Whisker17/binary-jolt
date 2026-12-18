//! Production `ProjectionPlan` / `ResidentProjection` implementation for
//! all `Family::Port` groups inside `RecordBytecodeLayout` (`ram::batch::Batch`).

use std::cell::Cell;
use std::ffi::c_void;
use std::mem::size_of;
use std::ops::RangeInclusive;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::Family as StraddleFamily;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::backend::{MemoryBytecodeInputs, PortReplaySpec};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::stages::link::pointer::PointerLayout;
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::memory::read::ports::RamPortPlan;
use binary_jolt_verifier::stages::reduce::ports::{
    FamilyLowering, Functional, LateInputs, LinkDraws, OldWord, PortFamily, PortGeometry,
    PortPoints, PortReads, Selector, StraddlePoints,
};
use jolt_field::{Zero, F128};
use jolt_transcript::{protocol_tag, ProverState};

use super::super::super::bigint::view::ResidentBigintPortView;
use super::super::super::bytecode::projection::{
    CheckVisitor, Family, Group, Operation, PortChecks, ProjectionPlan, ResidentProjection,
    Sources, Step,
};
use super::super::super::ram::ports::history::HistoryIdentity;
use super::super::super::ram::ports::{
    compact_family_capacity, CompactPortHeaders, CompactPortIdentity, CompactPortKind,
    ValidatedCompactPortSlot,
};
use super::super::HostedRecordError;
use super::compact::{
    compact_eval_width, compact_partials_fields, launch_compact_port_dict_fold,
    launch_compact_port_family_round, launch_compact_port_materialize_fold2,
    launch_compact_port_pingpong_bind, launch_compact_port_pushed_prebank,
    launch_compact_port_sender_endpoint, meta_words, CompactBankLayout, CompactColDesc,
    CompactDictFoldArgs, CompactEndpointField, CompactFamilyRoundArgs, CompactFoldJob,
    CompactMaterializeFold2Args, CompactMemberProg, CompactMultiChunk, CompactPingPongBindArgs,
    CompactPushedPrebankArgs, CompactSenderEndpointArgs, CompactSplitEqDesc, PortHeaderKind,
    PortSourceDesc, COMPACT_FLAG_SKIP_SAMPLE_ONE, COMPACT_MAX_CHUNKS, COMPACT_MAX_CHUNK_RADIX,
    COMPACT_MAX_FUSED_MEMBERS, COMPACT_MAX_LANE_BITS, COMPACT_MAX_PORTS, COMPACT_MAX_RECORD_BITS,
    COMPACT_STATE_SPLIT_EQ_OFFSET, COMPACT_WORD_LUT_FIELDS,
};
use super::launch::round_blocks;
use super::lower::{CompactPortFamilyImage, RankLayout};
use super::{
    check_family_degrees, launch_port_reply, PortReplyArgs, COMPACT_PORT_MAX_BLOCKS,
    PORT_MAX_DEGREE, PORT_STRIDE,
};
use crate::device::ffi::SUCCESS;
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, GpuError, Shape, TableId};

fn invalid() -> ScheduleError {
    ScheduleError::at(0, Failure::TableShape)
}

fn device_err(msg: &'static str) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(msg.into())
}

fn scatter_layout(
    kind: CompactPortKind,
    family: usize,
) -> Result<(PortHeaderKind, u32, u32), BinaryJoltProverError> {
    let expected = match kind {
        CompactPortKind::KeccakSponge => RamPortPlan::keccak_family(KeccakPartition::Sponge),
        CompactPortKind::KeccakShort => RamPortPlan::keccak_family(KeccakPartition::Short),
        CompactPortKind::StraddleLoad => StraddleFamily::StraddleLoad.ram_port_id(),
        CompactPortKind::StraddleStore => StraddleFamily::StraddleStore.ram_port_id(),
    };
    if family != expected {
        return Err(device_err("compact scatter kind disagrees with family id"));
    }
    let header = if kind.is_crossing() {
        PortHeaderKind::Key64
    } else {
        PortHeaderKind::Call4
    };
    Ok((
        header,
        kind.max_local_flavours() as u32,
        kind.word_stride() as u32,
    ))
}

/// Exact count of active `(port, PortView)` virtual views (`P`) for `lowering`.
pub fn pushed_view_count(lowering: &FamilyLowering) -> usize {
    let mut count = 0usize;
    for port in 0..lowering.ports() {
        let has_in = lowering.active().any(|(_, p, l)| {
            p == port
                && matches!(
                    l.old_word(),
                    Some(OldWord::RouteInput | OldWord::RouteOutput)
                )
        });
        let has_out = lowering
            .active()
            .any(|(_, p, l)| p == port && l.output.is_some());
        count += usize::from(has_in) + usize::from(has_out);
    }
    count
}

/// Derives the canonical ordered `RecordRelation` list for `geometry` and `member_count`.
pub fn expected_port_relations(
    geometry: &PortGeometry,
    member_count: usize,
) -> Result<Vec<RecordRelation>, ScheduleError> {
    let mut relations = geometry.family.members();
    let extra = member_count
        .checked_sub(relations.len())
        .ok_or_else(invalid)?;
    match extra {
        0 => {}
        1 => relations.push(RecordRelation::LinkAddr),
        2 => {
            relations.push(RecordRelation::LinkAddr);
            relations.push(RecordRelation::LinkWeights);
        }
        _ => return Err(invalid()),
    }
    Ok(relations)
}

fn derive_port_words(lowering: &FamilyLowering) -> Result<[u16; COMPACT_MAX_PORTS], ScheduleError> {
    let mut out = [0u16; COMPACT_MAX_PORTS];
    for (_, port, pl) in lowering.active() {
        let slot = out.get_mut(port).ok_or_else(invalid)?;
        let words = u16::try_from(pl.words).map_err(|_| invalid())?;
        *slot = (*slot).max(words);
    }
    Ok(out)
}

/// Exact descriptor-derived `F128` capacities and bank strides for one `Family::Port` group.
/// Shared as the single size law by both `PortProjectionPlan` and compact port kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortProjectionCapacities {
    pub capacity: usize,
    pub witness_cols: usize,
    pub pushed_cols: usize,
    pub bank_a_witness_stride: usize,
    pub bank_a_pushed_stride: usize,
    pub bank_b_witness_stride: usize,
    pub bank_b_pushed_stride: usize,
    pub bank_a: usize,
    pub bank_b: usize,
    pub pub_tables: usize,
    pub fold_state: usize,
    pub meta: usize,
}

fn compile_family_fields(
    family: &PortFamily,
    linked: bool,
) -> Result<Vec<Vec<Functional>>, ScheduleError> {
    let zero = F128::zero();
    let cycle_bits = family.cycle.bits();
    let straddle = family.lowering.straddle_family().map(|kind| {
        let draw = LinkDraws {
            alpha: [zero; 2],
            u: vec![zero; family.records],
        };
        let links = [
            (kind == StraddleFamily::StraddleLoad).then(|| draw.clone()),
            (kind == StraddleFamily::StraddleStore).then_some(draw),
        ];
        StraddlePoints {
            r_3: vec![zero; cycle_bits],
            links,
            trace: [None, None],
        }
    });
    let points = PortPoints {
        straddle,
        a_ram: vec![zero; family.ram.log_K_ram()],
        r_bit: vec![zero; 6],
        r_4: vec![zero; cycle_bits],
        r_5: vec![zero; cycle_bits],
        r_3: linked.then(|| vec![zero; cycle_bits]),
    };
    let lane = vec![zero; family.lane_bits()];
    let reads = PortReads::compile(family, &points, &lane, None).map_err(|_| invalid())?;
    family.fields(&reads).map_err(|_| invalid())
}

fn carry_path_count(base: &PointerLayout, nu: usize) -> Result<usize, ScheduleError> {
    let chunks = base.chunks();
    let (mut s0, mut s1) = (1usize, 0usize);
    for (idx, chunk) in chunks.iter().enumerate() {
        let overlap = chunk
            .bits
            .end
            .min(nu)
            .saturating_sub(chunk.bits.start.min(nu));
        let sum = s0.checked_add(s1).ok_or_else(invalid)?;
        let is_last = idx + 1 == chunks.len();
        s0 = sum;
        if is_last {
            s1 = 0;
        } else if overlap > 0 {
            s1 = sum;
        }
    }
    Ok(s0)
}

impl PortProjectionCapacities {
    /// Computes exact transient capacities in `F128` elements from `geometry`, `group`, and `log_t`.
    pub fn for_family(
        geometry: &PortGeometry,
        group: &Group,
        log_t: usize,
    ) -> Result<Self, ScheduleError> {
        let nu = geometry.family.lane_bits();
        let m = geometry.family.records;
        let members = group.degrees.len();
        let fields = group.fields;
        if nu > COMPACT_MAX_LANE_BITS
            || m > COMPACT_MAX_RECORD_BITS
            || log_t == 0
            || log_t > COMPACT_MAX_RECORD_BITS
            || members == 0
            || members > COMPACT_MAX_FUSED_MEMBERS
            || fields == 0
        {
            return Err(invalid());
        }
        let lanes = 1usize << nu;
        let cap = compact_family_capacity(geometry, log_t as u32)?;
        let ports = geometry.family.lowering.ports();
        let pushed_cols = pushed_view_count(&geometry.family.lowering);
        let flavours = geometry.family.lowering.flags().max(1);

        // `EndpointPlan` merges aliased functionals (e.g. repeated `radix - 1` address carries or
        // 1-bit affine chunks), whereas symbolic lowering keeps one witness column per distinct
        // non-constant `Functional`.
        let mut grouped =
            compile_family_fields(&geometry.family, members > geometry.family.members().len())?;
        if grouped.len() < fields && matches!(geometry.family.selector, Selector::Tiles(_)) {
            grouped = compile_family_fields(&geometry.family, true)?;
        }
        let rank = RankLayout::for_family(&geometry.family, cap);
        let functional_cols = grouped.iter().map(Vec::len).sum::<usize>().max(fields);
        let witness_cols = functional_cols + rank.columns;

        let mut max_radix = 1usize;
        let mut max_chunks = 1usize;
        for layout in std::iter::once(&geometry.family.cycle).chain(&geometry.family.bases) {
            let chunks = layout.chunks();
            if chunks.len() > COMPACT_MAX_CHUNKS {
                return Err(invalid());
            }
            max_chunks = max_chunks.max(chunks.len());
            for chunk in chunks {
                let radix = layout.radix(chunk);
                if radix == 0 || radix > COMPACT_MAX_CHUNK_RADIX {
                    return Err(invalid());
                }
                max_radix = max_radix.max(radix);
            }
        }

        let bank_a =
            CompactBankLayout::bank_a(m, cap, witness_cols, pushed_cols).ok_or_else(invalid)?;
        let bank_b =
            CompactBankLayout::bank_b(m, cap, witness_cols, pushed_cols).ok_or_else(invalid)?;
        let (bank_a_witness_stride, bank_a_pushed_stride, bank_a) =
            (bank_a.witness_stride, bank_a.pushed_stride, bank_a.fields);
        let (bank_b_witness_stride, bank_b_pushed_stride, bank_b) =
            (bank_b.witness_stride, bank_b.pushed_stride, bank_b.fields);

        let mut base_paths = 0usize;
        let mut base_chunks = 0usize;
        let mut link_addr_per_flavour = 0usize;
        let mut foldable_dicts = 0usize;
        for base in &geometry.family.bases {
            let k = base.chunks().len();
            base_chunks = base_chunks.checked_add(k).ok_or_else(invalid)?;
            base_paths = base_paths
                .checked_add(carry_path_count(base, nu)?)
                .ok_or_else(invalid)?;
            let addr_monomials = 1usize
                .checked_add(k.checked_mul(k + 3).ok_or_else(invalid)? / 2)
                .ok_or_else(invalid)?;
            link_addr_per_flavour = link_addr_per_flavour
                .checked_add(addr_monomials)
                .ok_or_else(invalid)?;
            for chunk in base.chunks() {
                let overlap = chunk
                    .bits
                    .end
                    .min(nu)
                    .saturating_sub(chunk.bits.start.min(nu));
                if overlap > 0 {
                    let radix = base.radix(chunk);
                    let local_lanes = 1usize << overlap;
                    let entries = 4usize
                        .checked_mul(radix)
                        .and_then(|v| v.checked_mul(local_lanes))
                        .ok_or_else(invalid)?;
                    foldable_dicts = foldable_dicts.checked_add(entries).ok_or_else(invalid)?;
                }
            }
        }
        let cycle_chunks = geometry.family.cycle.chunks().len();
        let dag_terms = flavours
            .checked_mul(3 * base_paths + base_chunks + link_addr_per_flavour + 4 * ports + 6)
            .and_then(|v| v.checked_add(base_chunks + cycle_chunks + ports + members + 16))
            .ok_or_else(invalid)?;

        let half = m / 2;
        let hi_bits = m - half;
        let split_eq_fields = if m == 0 {
            0
        } else {
            let lo_pyr = (1usize << (half + 1)) - 1;
            let hi_pyr = (1usize << (hi_bits + 1)) - 1;
            members
                .checked_mul(m + lo_pyr + hi_pyr)
                .ok_or_else(invalid)?
        };
        let static_dicts = (functional_cols + (ports + 2) * max_chunks)
            .checked_mul(max_radix)
            .ok_or_else(invalid)?
            .saturating_add(ports + 2);
        let lane_consts = fields.checked_mul(lanes).ok_or_else(invalid)?;
        let dag_consts = dag_terms.saturating_add(flavours);
        let pub_tables = COMPACT_WORD_LUT_FIELDS
            .saturating_add(rank.public_fields)
            .saturating_add(split_eq_fields)
            .saturating_add(static_dicts)
            .saturating_add(lane_consts)
            .saturating_add(dag_consts)
            .saturating_add(64)
            .max(1);

        let foldable_const_lanes = (2 * members + 2 * flavours + 4)
            .checked_mul(lanes)
            .and_then(|v| v.checked_add(functional_cols))
            .ok_or_else(invalid)?;
        let claim_polys = members.checked_mul(PORT_STRIDE).ok_or_else(invalid)?;
        let fold_state = (COMPACT_STATE_SPLIT_EQ_OFFSET as usize)
            .saturating_add(members)
            .saturating_add(foldable_const_lanes)
            .saturating_add(foldable_dicts)
            .saturating_add(claim_polys)
            .saturating_add(64);

        let rounds = nu + m;
        let max_cols = witness_cols + pushed_cols + 2 * flavours + 2 * members + 8;
        let multi_chunk_words = meta_words::<CompactMultiChunk>() * (ports + 2) * max_chunks;
        let dag_op_words = dag_terms
            .checked_mul(2 * (max_chunks + cycle_chunks + 7))
            .ok_or_else(invalid)?
            .saturating_add(flavours + 64);
        let packed_words = multi_chunk_words
            .saturating_add(rank.meta_words)
            .saturating_add(meta_words::<CompactColDesc>() * max_cols)
            .saturating_add(witness_cols + pushed_cols)
            .saturating_add(meta_words::<CompactFoldJob>() * max_cols)
            .saturating_add(meta_words::<CompactSplitEqDesc>() * members)
            .saturating_add(meta_words::<CompactEndpointField>() * fields)
            .saturating_add(meta_words::<CompactMemberProg>() * rounds * members)
            .saturating_add(dag_op_words);
        let meta = packed_words.div_ceil(meta_words::<F128>()).max(1);

        Ok(Self {
            capacity: cap,
            witness_cols,
            pushed_cols,
            bank_a_witness_stride,
            bank_a_pushed_stride,
            bank_b_witness_stride,
            bank_b_pushed_stride,
            bank_a,
            bank_b,
            pub_tables,
            fold_state,
            meta,
        })
    }

    /// Checks a lowered [`CompactPortFamilyImage`] against every declared arena bound and
    /// derives its concrete Bank A and Bank B layouts from the shared law.
    pub fn check_image(
        &self,
        record_bits: usize,
        image: &CompactPortFamilyImage,
    ) -> Result<(CompactBankLayout, CompactBankLayout), HostedRecordError> {
        let w = image.num_witness_cols as usize;
        let p = image.num_pushed_cols as usize;
        let ba = CompactBankLayout::bank_a(record_bits, self.capacity, w, p).ok_or(
            HostedRecordError::Shape("compact port bank A layout overflow"),
        )?;
        let bb = CompactBankLayout::bank_b(record_bits, self.capacity, w, p).ok_or(
            HostedRecordError::Shape("compact port bank B layout overflow"),
        )?;
        let words = image.meta.len() * meta_words::<F128>();
        let fits = |at: u32, count: u32, width: usize| {
            (count as usize)
                .checked_mul(width)
                .and_then(|n| (at as usize).checked_add(n))
                .is_some_and(|end| end <= words)
        };
        if image.record_bits != record_bits
            || image.live > self.capacity
            || w + p > image.num_cols as usize
            || !fits(
                image.cols_at,
                image.num_cols,
                meta_words::<CompactColDesc>(),
            )
            || !fits(image.witness_cols_at, image.num_witness_cols, 1)
            || !fits(image.pushed_cols_at, image.num_pushed_cols, 1)
            || !fits(
                image.fold_jobs_at,
                image.fold_job_count,
                meta_words::<CompactFoldJob>(),
            )
            || !fits(
                image.split_eq_at,
                image.split_eq_count,
                meta_words::<CompactSplitEqDesc>(),
            )
            || !fits(
                image.fields_at,
                image.num_fields,
                meta_words::<CompactEndpointField>(),
            )
            || image.round_members.iter().any(|round| {
                !fits(
                    round.members_at,
                    round.num_members,
                    meta_words::<CompactMemberProg>(),
                )
            })
            || image.fold_state.len()
                < COMPACT_STATE_SPLIT_EQ_OFFSET as usize + image.split_eq_count as usize
            || (image.claim_poly_offset as usize)
                .checked_add(image.members.len() * PORT_STRIDE)
                .is_none_or(|end| end > image.fold_state.len())
            || ba.witness_stride != self.bank_a_witness_stride
            || ba.pushed_stride != self.bank_a_pushed_stride
            || bb.witness_stride != self.bank_b_witness_stride
            || bb.pushed_stride != self.bank_b_pushed_stride
            || w > self.witness_cols
            || p > self.pushed_cols
            || image.pub_tables.len() > self.pub_tables
            || image.fold_state.len() > self.fold_state
            || image.meta.len() > self.meta
            || ba.fields > self.bank_a
            || bb.fields > self.bank_b
        {
            return Err(HostedRecordError::Shape(
                "lowered compact port family exceeds declared arena capacities",
            ));
        }
        Ok((ba, bb))
    }
}

/// Validated, proof-scoped device record source bound to one `PortProjectionPlan`.
#[derive(Clone, Debug)]
pub enum PortSourceBinding {
    /// Host-source production stream (`port_emit` compact scatter for Sponge/Short/Load/Store).
    CompactScatter {
        slot: ValidatedCompactPortSlot,
        identity: CompactPortIdentity,
        prefix: Option<DeviceTable<F128>>,
    },
    /// Bigint class backed by Z2 `FamilyHistory::Bigint` or host-staged `staged_views`.
    Bigint {
        view: Box<ResidentBigintPortView>,
        expected_identity: HistoryIdentity,
        expected_invocation: u64,
        prefix: Option<DeviceTable<F128>>,
    },
}

impl PortSourceBinding {
    fn family_id(&self) -> usize {
        match self {
            Self::CompactScatter { slot, .. } => slot.family_id,
            Self::Bigint { view, .. } => view.family_id(),
        }
    }

    fn proof_scope(&self) -> ProofScope {
        match self {
            Self::CompactScatter { identity, .. } => identity.proof,
            Self::Bigint {
                expected_identity, ..
            } => expected_identity.proof,
        }
    }
}

struct ResolvedSource {
    live: usize,
    desc: PortSourceDesc,
    headers_ordered: Option<DeviceTable<F128>>,
    words_ordered: Option<DeviceTable<F128>>,
    prefix: Option<DeviceTable<F128>>,
}

#[cfg(all(test, feature = "test-utils"))]
#[derive(Clone)]
pub(crate) struct HostPortSource {
    pub(crate) header_kind: PortHeaderKind,
    pub(crate) live: usize,
    pub(crate) capacity: usize,
    pub(crate) flavour_base: u32,
    pub(crate) flavour_count: u32,
    pub(crate) word_stride: u32,
    pub(crate) word_offset: u32,
    pub(crate) word_count: u32,
    pub(crate) headers_u32: Option<Vec<u32>>,
    pub(crate) keys_u64: Option<Vec<u64>>,
    pub(crate) words_u64: Option<Vec<u64>>,
    pub(crate) prefix: Option<Vec<F128>>,
}

#[cfg(all(test, feature = "test-utils"))]
pub(crate) struct HostMirrorSession {
    driver: CompactPortDriver,
    source: HostPortSource,
    log_t: u32,
    address_bits: u32,
    ports: u32,
    prefix_slot: u32,
    port_words: [u16; COMPACT_MAX_PORTS],
    interpolation: Vec<F128>,
    fold_state: Vec<F128>,
    bank_a: Vec<F128>,
    bank_b: Vec<F128>,
    partials: Vec<F128>,
    fault: u32,
    max_blocks_used: u32,
}

#[cfg(all(test, feature = "test-utils"))]
impl HostMirrorSession {
    pub(crate) fn from_bound(
        plan: &PortProjectionPlan,
        members: &[Box<dyn HostedProver>],
        prefix_override: Option<&[F128]>,
    ) -> Result<Self, BinaryJoltProverError> {
        let binding = plan
            .bound_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .ok_or_else(|| device_err("missing bound port source for host mirror"))?;
        let source = match binding {
            PortSourceBinding::Bigint { view, prefix, .. } => {
                let h = view
                    .headers()
                    .to_host()
                    .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;
                let w = view
                    .deltas()
                    .to_host()
                    .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;
                let p = match prefix {
                    Some(t) => Some(
                        t.to_host()
                            .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?,
                    ),
                    None => prefix_override.map(<[F128]>::to_vec),
                };
                let words = view.words() as u32;
                HostPortSource {
                    header_kind: PortHeaderKind::Call4,
                    live: view.live(),
                    capacity: plan.caps.capacity,
                    flavour_base: u32::from(view.flavour().index()),
                    flavour_count: 1,
                    word_stride: words,
                    word_offset: 0,
                    word_count: words,
                    headers_u32: Some(h),
                    keys_u64: None,
                    words_u64: Some(w),
                    prefix: p,
                }
            }
            PortSourceBinding::CompactScatter { slot, prefix, .. } => {
                if slot.slot != plan.prefix_slot || slot.record_bits != plan.geometry.family.records
                {
                    return Err(device_err("host mirror compact slot mismatch"));
                }
                let (header_kind, flavour_count, word_stride) =
                    scatter_layout(slot.kind, plan.geometry.id)?;
                let (headers_u32, keys_u64) = match slot.headers {
                    Some(CompactPortHeaders::Keccak(t)) => (
                        Some(
                            t.to_host()
                                .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?,
                        ),
                        None,
                    ),
                    Some(CompactPortHeaders::Crossing(t)) => (
                        None,
                        Some(
                            t.to_host()
                                .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?,
                        ),
                    ),
                    None => (None, None),
                };
                let words_u64 = slot
                    .words
                    .map(|t| {
                        t.to_host()
                            .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))
                    })
                    .transpose()?;
                let p = match prefix {
                    Some(t) => Some(
                        t.to_host()
                            .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?,
                    ),
                    None => prefix_override.map(<[F128]>::to_vec),
                };
                HostPortSource {
                    header_kind,
                    live: slot.live,
                    capacity: slot.capacity.min(plan.caps.capacity),
                    flavour_base: 0,
                    flavour_count,
                    word_stride,
                    word_offset: 0,
                    word_count: word_stride,
                    headers_u32,
                    keys_u64,
                    words_u64,
                    prefix: p,
                }
            }
        };
        Self::from_host_source(plan, members, source)
    }

    pub(crate) fn from_host_source(
        plan: &PortProjectionPlan,
        members: &[Box<dyn HostedProver>],
        source: HostPortSource,
    ) -> Result<Self, BinaryJoltProverError> {
        use super::interpolation_table;

        let image = CompactPortFamilyImage::lower(
            members,
            &plan.group,
            &plan.expected_relations,
            &plan.geometry.family,
            source.live,
        )
        .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;
        let headers = match source.header_kind {
            PortHeaderKind::Call4 => source.headers_u32.as_ref().map_or(0, |h| h.len() / 4),
            PortHeaderKind::Key64 => source.keys_u64.as_ref().map_or(0, Vec::len),
        };
        if source.live > source.capacity
            || source.live > headers
            || source.words_u64.as_ref().map_or(0, Vec::len)
                < source.live.saturating_mul(source.word_stride as usize)
        {
            return Err(device_err("host mirror compact source too short"));
        }
        if image.num_pushed_cols > 0
            && source
                .prefix
                .as_ref()
                .is_none_or(|p| p.len() <= plan.prefix_slot)
        {
            return Err(device_err("host mirror missing Prefix for Pushed columns"));
        }
        let (ba, bb) = plan
            .caps
            .check_image(plan.geometry.family.records, &image)
            .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;
        let fold_state = image.fold_state.clone();
        let interpolation =
            interpolation_table().map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;
        let partials = vec![F128::zero(); plan.scratch_fields()];
        Ok(Self {
            driver: CompactPortDriver::new(
                image,
                plan.caps,
                ba.pushed_base as u64,
                bb.pushed_base as u64,
                0,
            ),
            source,
            log_t: plan.log_t as u32,
            address_bits: plan.geometry.family.ram.log_K_ram() as u32,
            ports: plan.geometry.family.lowering.ports() as u32,
            prefix_slot: plan.prefix_slot as u32,
            port_words: plan.port_words,
            interpolation,
            fold_state,
            bank_a: vec![F128::zero(); plan.caps.bank_a],
            bank_b: vec![F128::zero(); plan.caps.bank_b],
            partials,
            fault: 0,
            max_blocks_used: 0,
        })
    }

    fn build_source_desc(&self) -> PortSourceDesc {
        PortSourceDesc {
            headers_or_keys: match self.source.header_kind {
                PortHeaderKind::Call4 => self
                    .source
                    .headers_u32
                    .as_ref()
                    .map_or(ptr::null(), |h| h.as_ptr().cast()),
                PortHeaderKind::Key64 => self
                    .source
                    .keys_u64
                    .as_ref()
                    .map_or(ptr::null(), |k| k.as_ptr().cast()),
            },
            words: self
                .source
                .words_u64
                .as_ref()
                .map_or(ptr::null(), Vec::as_ptr),
            prefix: self
                .source
                .prefix
                .as_ref()
                .map_or(ptr::null(), |p| p.as_ptr().cast()),
            prefix_fields: self.source.prefix.as_ref().map_or(0, |p| p.len() as u64),
            header_kind: self.source.header_kind as u32,
            live: self.source.live as u32,
            capacity: self.source.capacity as u32,
            lane_bits: self.driver.image.lane_bits as u32,
            record_bits: self.driver.image.record_bits as u32,
            log_t: self.log_t,
            address_bits: self.address_bits,
            ports: self.ports,
            flavour_base: self.source.flavour_base,
            flavour_count: self.source.flavour_count,
            prefix_slot: self.prefix_slot,
            word_stride: self.source.word_stride,
            word_offset: self.source.word_offset,
            word_count: self.source.word_count,
            port_words: self.port_words,
            reserved: 0,
        }
    }

    pub(crate) fn prove_round(
        &mut self,
        member: usize,
        local_round: usize,
        challenges: &[F128],
        coefficient: F128,
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        let deg = self
            .driver
            .image
            .members
            .get(member)
            .and_then(|m| m.degrees.get(local_round))
            .copied()
            .ok_or_else(|| device_err("host mirror round out of bounds"))?;
        let mut wire = vec![F128::zero(); deg + 1];
        let source_desc = self.build_source_desc();
        let bufs = DriverBuffers {
            interpolation: self.interpolation.as_ptr().cast(),
            pub_tables: self.driver.image.pub_tables.as_ptr().cast(),
            meta: self.driver.image.meta.as_ptr().cast(),
            fold_state: self.fold_state.as_mut_ptr().cast(),
            bank_a: self.bank_a.as_mut_ptr().cast(),
            bank_b: self.bank_b.as_mut_ptr().cast(),
            fault: &raw mut self.fault,
        };
        let partials = (self.partials.as_mut_ptr().cast(), self.partials.len());
        let exec = HostMirrorExecutor {
            challenges,
            source: source_desc,
            coefficient,
        };
        let status = self
            .driver
            .enqueue(
                member,
                Operation::Round {
                    round: local_round,
                    degree: deg as u8,
                },
                &bufs,
                Some(partials),
                wire.as_mut_ptr().cast(),
                &exec,
            )
            .map_err(|_| device_err("host mirror compact port enqueue failed"))?;
        if status != SUCCESS || self.fault != 0 {
            return Err(device_err("host mirror compact port round faulted"));
        }
        self.max_blocks_used = self.max_blocks_used.max(self.driver.computed_blocks.get());
        Ok(wire)
    }

    pub(crate) fn finish_outputs(
        &mut self,
        challenges: &[F128],
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        use jolt_field::One;

        let fields = self.driver.image.num_fields as usize;
        let mut outputs = vec![F128::zero(); fields];
        let source_desc = self.build_source_desc();
        let bufs = DriverBuffers {
            interpolation: self.interpolation.as_ptr().cast(),
            pub_tables: self.driver.image.pub_tables.as_ptr().cast(),
            meta: self.driver.image.meta.as_ptr().cast(),
            fold_state: self.fold_state.as_mut_ptr().cast(),
            bank_a: self.bank_a.as_mut_ptr().cast(),
            bank_b: self.bank_b.as_mut_ptr().cast(),
            fault: &raw mut self.fault,
        };
        let exec = HostMirrorExecutor {
            challenges,
            source: source_desc,
            coefficient: F128::one(),
        };
        let status = self
            .driver
            .enqueue(
                0,
                Operation::Outputs { fields },
                &bufs,
                None,
                outputs.as_mut_ptr().cast(),
                &exec,
            )
            .map_err(|_| device_err("host mirror compact port outputs failed"))?;
        if status != SUCCESS || self.fault != 0 {
            return Err(device_err("host mirror compact port endpoint faulted"));
        }
        Ok(outputs)
    }

    pub(crate) fn eval_all(
        &mut self,
        point: &[F128],
    ) -> Result<HostMirrorResult, BinaryJoltProverError> {
        use jolt_field::One;

        let fam_rounds = self.driver.image.fam_rounds;
        if point.len() != fam_rounds {
            return Err(device_err("host mirror challenge point length mismatch"));
        }
        let mut member_wires: Vec<Vec<Vec<F128>>> = self
            .driver
            .image
            .members
            .iter()
            .map(|m| Vec::with_capacity(m.rounds))
            .collect();
        for r in 0..fam_rounds {
            for (mi, wires) in member_wires.iter_mut().enumerate() {
                let offset = self.driver.image.members[mi].offset;
                let rounds = self.driver.image.members[mi].rounds;
                let Some(local) = r.checked_sub(offset) else {
                    continue;
                };
                if local >= rounds {
                    continue;
                }
                wires.push(self.prove_round(mi, local, point, F128::one())?);
            }
        }
        let outputs = self.finish_outputs(point)?;
        Ok(HostMirrorResult {
            rounds: member_wires,
            outputs,
        })
    }

    pub(crate) fn max_blocks_used(&self) -> u32 {
        self.max_blocks_used
    }
}

#[cfg(all(test, feature = "test-utils"))]
pub(crate) struct HostMirrorResult {
    pub(crate) rounds: Vec<Vec<Vec<F128>>>,
    pub(crate) outputs: Vec<F128>,
}

/// Arena plan for one `Family::Port` group inside `RecordBytecodeLayout`.
#[derive(Debug)]
pub struct PortProjectionPlan {
    geometry: PortGeometry,
    group: Group,
    prefix_slot: usize,
    log_t: usize,
    expected_relations: Vec<RecordRelation>,
    port_words: [u16; COMPACT_MAX_PORTS],
    caps: PortProjectionCapacities,
    bank_a: TableId<F128>,
    bank_b: TableId<F128>,
    pub_tables: TableId<F128>,
    fold_state: TableId<F128>,
    meta: TableId<F128>,
    bound_source: Mutex<Option<PortSourceBinding>>,
}

impl PortProjectionPlan {
    /// Computes exact transient capacities for `geometry`, `group`, and `log_t`.
    pub fn capacities(
        geometry: &PortGeometry,
        group: &Group,
        log_t: usize,
    ) -> Result<PortProjectionCapacities, ScheduleError> {
        PortProjectionCapacities::for_family(geometry, group, log_t)
    }

    /// Declares transient `stage..=stage` tables in `shape` for one `Family::Port` group.
    pub fn declare(
        shape: &mut Shape,
        geometry: &PortGeometry,
        group: &Group,
        stage: u32,
        prefix_slot: usize,
    ) -> Result<Self, ScheduleError> {
        if group.family != (Family::Port { id: geometry.id })
            || group.sender != 0
            || group.fields == 0
            || group.degrees.is_empty()
        {
            return Err(invalid());
        }
        check_family_degrees(&geometry.family, &group.degrees).map_err(|_| invalid())?;
        let log_t = shape.log_t() as usize;
        let expected_relations = expected_port_relations(geometry, group.degrees.len())?;
        let port_words = derive_port_words(&geometry.family.lowering)?;
        let caps = Self::capacities(geometry, group, log_t)?;
        let live = RangeInclusive::new(stage, stage);
        shape.declaring(|shape| {
            Ok(Self {
                bank_a: shape.table(caps.bank_a, live.clone())?,
                bank_b: shape.table(caps.bank_b, live.clone())?,
                pub_tables: shape.table(caps.pub_tables, live.clone())?,
                fold_state: shape.table(caps.fold_state, live.clone())?,
                meta: shape.table(caps.meta, live)?,
                geometry: geometry.clone(),
                group: group.clone(),
                prefix_slot,
                log_t,
                expected_relations,
                port_words,
                caps,
                bound_source: Mutex::new(None),
            })
        })
    }

    pub fn family_id(&self) -> usize {
        self.geometry.id
    }

    pub fn geometry(&self) -> &PortGeometry {
        &self.geometry
    }

    pub fn group(&self) -> &Group {
        &self.group
    }

    pub fn prefix_slot(&self) -> usize {
        self.prefix_slot
    }

    pub fn expected_relations(&self) -> &[RecordRelation] {
        &self.expected_relations
    }

    pub fn declared_capacities(&self) -> PortProjectionCapacities {
        self.caps
    }

    /// Binds a validated proof-scoped record source for the upcoming `memory.bytecode` fold.
    pub fn bind_source(&self, source: PortSourceBinding) -> Result<(), ScheduleError> {
        if source.family_id() != self.geometry.id {
            return Err(invalid());
        }
        *self
            .bound_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(source);
        Ok(())
    }

    /// Drops any retained source lease so subsequent cuts can re-reserve arena slots.
    pub fn clear_source(&self) {
        *self
            .bound_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// A retained session may drop after another cut has rebound this plan.
    pub(crate) fn clear_bigint_source(&self, identity: HistoryIdentity, invocation: u64) {
        let mut source = self
            .bound_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if matches!(
            source.as_ref(),
            Some(PortSourceBinding::Bigint {
                expected_identity,
                expected_invocation,
                ..
            }) if *expected_identity == identity && *expected_invocation == invocation
        ) {
            *source = None;
        }
    }

    /// Returns `true` when a source is already bound for `expected_proof`.
    pub(crate) fn has_bound_source_for_proof(&self, expected_proof: ProofScope) -> bool {
        self.bound_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .is_some_and(|bound| bound.proof_scope() == expected_proof)
    }

    /// Checks that a source is bound for `expected_proof`.
    #[cfg(test)]
    pub(crate) fn check_bound_proof(
        &self,
        expected_proof: ProofScope,
    ) -> Result<(), ScheduleError> {
        if self.has_bound_source_for_proof(expected_proof) {
            Ok(())
        } else {
            Err(invalid())
        }
    }

    /// Evaluates every round polynomial (in verifier wire order with `c_1` last)
    /// and the sender endpoint outputs by driving the production `CompactPortDriver::enqueue`
    /// through the C++17 compact port host mirrors using the currently bound source.
    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn eval_host_mirror_for_test(
        &self,
        members: &[Box<dyn HostedProver>],
        point: &[F128],
        prefix_override: Option<&[F128]>,
    ) -> Result<HostMirrorResult, BinaryJoltProverError> {
        let mut session = HostMirrorSession::from_bound(self, members, prefix_override)?;
        session.eval_all(point)
    }

    fn resolve_source(
        &self,
        sources: Sources<'_>,
        binding: &PortSourceBinding,
    ) -> Result<ResolvedSource, BinaryJoltProverError> {
        let ctx = sources.context;
        let nu = self.geometry.family.lane_bits();
        let m = self.geometry.family.records;
        let max_cube = 1usize
            .checked_shl(m as u32)
            .ok_or_else(|| device_err("port record cube overflow"))?;
        let geom_cap = usize::try_from(
            self.geometry
                .capacity()
                .map_err(|_| device_err("invalid port geometry capacity"))?,
        )
        .map_err(|_| device_err("port geometry capacity overflow"))?;
        let addr_bits = self.geometry.family.ram.log_K_ram();
        let ports = self.geometry.family.lowering.ports();
        let check_live = |live: usize, source_cap: usize| -> Result<(), BinaryJoltProverError> {
            if live > geom_cap || live > max_cube || live > source_cap || live > self.caps.capacity
            {
                return Err(device_err(
                    "port source live count exceeds geometry capacity or record cube",
                ));
            }
            Ok(())
        };
        let check_prefix =
            |prefix: &Option<DeviceTable<F128>>| -> Result<Option<DeviceTable<F128>>, BinaryJoltProverError> {
                let selected = prefix.as_ref().or(sources.port_prefix);
                if let Some(p) = selected {
                    if !ctx.same_context(&p.ctx) {
                        return Err(device_err("port Prefix table belongs to foreign ProofContext"));
                    }
                    Ok(Some(p.clone()))
                } else {
                    Ok(None)
                }
            };

        let base_desc = |header_kind: PortHeaderKind,
                         live: usize,
                         capacity: usize,
                         flavour_base: u32,
                         flavour_count: u32,
                         word_stride: u32,
                         word_offset: u32,
                         word_count: u32,
                         prefix_fields: u64| {
            PortSourceDesc {
                headers_or_keys: ptr::null(),
                words: ptr::null(),
                prefix: ptr::null(),
                prefix_fields,
                header_kind: header_kind as u32,
                live: live as u32,
                capacity: capacity as u32,
                lane_bits: nu as u32,
                record_bits: m as u32,
                log_t: self.log_t as u32,
                address_bits: addr_bits as u32,
                ports: ports as u32,
                flavour_base,
                flavour_count,
                prefix_slot: self.prefix_slot as u32,
                word_stride,
                word_offset,
                word_count,
                port_words: self.port_words,
                reserved: 0,
            }
        };

        match binding {
            PortSourceBinding::CompactScatter {
                slot,
                identity,
                prefix,
            } => {
                if identity.check().is_err()
                    || slot.slot != self.prefix_slot
                    || slot.slot >= identity.families_count as usize
                    || slot.family_id != self.geometry.id
                    || slot.record_bits != m
                    || identity.proof != sources.proof
                    || identity.log_t as usize != self.log_t
                    || identity.address_bits as usize != addr_bits
                {
                    return Err(device_err("compact scatter source identity mismatch"));
                }
                check_live(slot.live, slot.capacity)?;
                let prefix = check_prefix(prefix)?;
                let (header_kind, flavour_count, word_stride) =
                    scatter_layout(slot.kind, self.geometry.id)?;
                let headers_ordered = match &slot.headers {
                    Some(h) => {
                        let expected_crossing = matches!(header_kind, PortHeaderKind::Key64);
                        let is_crossing = matches!(h, CompactPortHeaders::Crossing(_));
                        if is_crossing != expected_crossing || h.capacity_records() < slot.live {
                            return Err(device_err(
                                "compact scatter headers kind or capacity mismatch",
                            ));
                        }
                        let ordered = h.ordered_fields();
                        if !ctx.same_context(&ordered.ctx) {
                            return Err(device_err("compact scatter headers foreign ProofContext"));
                        }
                        Some(ordered)
                    }
                    None if slot.live == 0 => None,
                    None => {
                        return Err(device_err(
                            "missing compact scatter headers for live records",
                        ))
                    }
                };
                let words_ordered = match &slot.words {
                    Some(w) => {
                        if !ctx.same_context(&w.ctx)
                            || w.len() < slot.live.saturating_mul(word_stride as usize)
                        {
                            return Err(device_err(
                                "compact scatter words length or context mismatch",
                            ));
                        }
                        Some(w.ordered_fields())
                    }
                    None if slot.live == 0 => None,
                    None => {
                        return Err(device_err("missing compact scatter words for live records"))
                    }
                };
                let prefix_fields = prefix.as_ref().map_or(0, |p| p.len() as u64);
                let desc = base_desc(
                    header_kind,
                    slot.live,
                    slot.capacity.min(self.caps.capacity),
                    0,
                    flavour_count,
                    word_stride,
                    0,
                    word_stride,
                    prefix_fields,
                );
                Ok(ResolvedSource {
                    live: slot.live,
                    desc,
                    headers_ordered,
                    words_ordered,
                    prefix,
                })
            }
            PortSourceBinding::Bigint {
                view,
                expected_identity,
                expected_invocation,
                prefix,
            } => {
                if expected_identity.proof != sources.proof
                    || view.family_id() != self.geometry.id
                    || view.record_log() != m
                    || view.port_count() != ports
                    || expected_identity.log_t as usize != self.log_t
                    || expected_identity.address_bits as usize != addr_bits
                {
                    return Err(device_err("bigint port view identity or shape mismatch"));
                }
                view.verify_binding(*expected_identity, *expected_invocation)
                    .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;
                if !ctx.same_context(&view.headers().ctx) || !ctx.same_context(&view.deltas().ctx) {
                    return Err(device_err(
                        "bigint port view belongs to foreign ProofContext",
                    ));
                }
                if view.headers().len() < view.live().saturating_mul(4)
                    || view.deltas().len() < view.live().saturating_mul(view.words())
                {
                    return Err(device_err("bigint port view table length mismatch"));
                }
                check_live(view.live(), self.caps.capacity)?;
                let prefix = check_prefix(prefix)?;
                let prefix_fields = prefix.as_ref().map_or(0, |p| p.len() as u64);
                let words = view.words() as u32;
                let desc = base_desc(
                    PortHeaderKind::Call4,
                    view.live(),
                    self.caps.capacity,
                    u32::from(view.flavour().index()),
                    1,
                    words,
                    0,
                    words,
                    prefix_fields,
                );
                Ok(ResolvedSource {
                    live: view.live(),
                    desc,
                    headers_ordered: Some(view.headers().ordered_fields()),
                    words_ordered: Some(view.deltas().ordered_fields()),
                    prefix,
                })
            }
        }
    }
}

impl ProjectionPlan for PortProjectionPlan {
    fn scratch_fields(&self) -> usize {
        compact_partials_fields(self.group.degrees.len(), COMPACT_PORT_MAX_BLOCKS)
    }

    fn prepare<'a>(
        &'a self,
        sources: Sources<'a>,
        members: &'a [Box<dyn HostedProver>],
    ) -> Result<Box<dyn ResidentProjection + 'a>, BinaryJoltProverError> {
        let interpolation = sources
            .port_interpolation
            .ok_or_else(|| device_err("missing shared port interpolation table in Sources"))?;
        let fault = sources
            .port_fault
            .ok_or_else(|| device_err("missing shared port fault latch in Sources"))?;
        let ctx = sources.context;
        if !ctx.same_context(&interpolation.ctx) || !ctx.same_context(&fault.ctx) {
            return Err(device_err(
                "shared port interpolation or fault latch belongs to foreign ProofContext",
            ));
        }
        let binding = self
            .bound_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .ok_or_else(|| device_err("port projection requires a bound device source"))?;
        let resolved = self.resolve_source(sources, &binding)?;
        let image = CompactPortFamilyImage::lower(
            members,
            &self.group,
            &self.expected_relations,
            &self.geometry.family,
            resolved.live,
        )
        .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;

        if image.num_pushed_cols > 0
            && resolved
                .prefix
                .as_ref()
                .is_none_or(|p| p.len() <= self.prefix_slot)
        {
            return Err(device_err(
                "port family with Pushed columns requires a validated Prefix table",
            ));
        }
        let (ba, bb) = self
            .caps
            .check_image(self.geometry.family.records, &image)
            .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;

        let to_err = |e: GpuError| BinaryJoltProverError::Device(Box::new(e));
        let pub_tables = DeviceTable::from_host(ctx, self.pub_tables, &image.pub_tables)
            .map_err(to_err)?
            .into_read_only();
        let fold_state =
            DeviceTable::from_host(ctx, self.fold_state, &image.fold_state).map_err(to_err)?;
        let meta = DeviceTable::from_host(ctx, self.meta, &image.meta)
            .map_err(to_err)?
            .into_read_only();
        let bank_a = ctx.reserve(self.bank_a, self.caps.bank_a).map_err(to_err)?;
        let bank_b = ctx.reserve(self.bank_b, self.caps.bank_b).map_err(to_err)?;

        Ok(Box::new(ResidentPortProjection {
            sources,
            driver: CompactPortDriver::new(
                image,
                self.caps,
                ba.pushed_base as u64,
                bb.pushed_base as u64,
                ctx.device().multiprocessors,
            ),
            source_template: resolved.desc,
            interpolation: interpolation.clone(),
            fault_ordered: fault.ordered_fields(),
            headers_ordered: resolved.headers_ordered,
            words_ordered: resolved.words_ordered,
            prefix: resolved.prefix,
            pub_tables,
            fold_state,
            meta,
            bank_a,
            bank_b,
        }))
    }
}

impl ProjectionPlan for Arc<PortProjectionPlan> {
    fn scratch_fields(&self) -> usize {
        self.as_ref().scratch_fields()
    }

    fn prepare<'a>(
        &'a self,
        sources: Sources<'a>,
        members: &'a [Box<dyn HostedProver>],
    ) -> Result<Box<dyn ResidentProjection + 'a>, BinaryJoltProverError> {
        self.as_ref().prepare(sources, members)
    }
}

trait CompactPortExecutor {
    fn challenge(&self, round: usize) -> Result<*const c_void, Failure>;
    fn previous_challenge(&self, fam_round: usize) -> Result<*const c_void, Failure>;
    fn source_desc(&self) -> Result<PortSourceDesc, Failure>;
    fn coefficient(&self) -> Result<*const c_void, Failure>;
    fn dict_fold(&self, args: &CompactDictFoldArgs) -> i32;
    fn pushed_prebank(&self, args: &CompactPushedPrebankArgs) -> i32;
    fn materialize_fold2(&self, args: &CompactMaterializeFold2Args) -> i32;
    fn pingpong_bind(&self, args: &CompactPingPongBindArgs) -> i32;
    fn family_round(&self, args: &CompactFamilyRoundArgs) -> i32;
    fn port_reply(&self, args: &PortReplyArgs) -> i32;
    fn sender_endpoint(&self, args: &CompactSenderEndpointArgs) -> i32;
}

struct DriverBuffers {
    interpolation: *const c_void,
    pub_tables: *const c_void,
    meta: *const c_void,
    fold_state: *mut c_void,
    bank_a: *mut c_void,
    bank_b: *mut c_void,
    fault: *mut u32,
}

// Widths above 16 require a full-warp output row. Keep contiguous programs
// together so both the metadata and the per-member partial rows stay in order.
pub(super) fn launch_record_groups(
    args: &CompactFamilyRoundArgs,
    active_slot: &[Option<(usize, u32)>],
    mut launch: impl FnMut(&CompactFamilyRoundArgs) -> i32,
) -> Result<i32, Failure> {
    let skip_one = (args.max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE) != 0;
    let eval_max = compact_eval_width(args.max_width, skip_one);
    let boundary = if eval_max > 16 { 16 } else { 8 };

    let mut widths = [0u32; COMPACT_MAX_FUSED_MEMBERS];
    let active = widths
        .get_mut(..args.num_members as usize)
        .ok_or(Failure::TableShape)?;
    let mut count = 0;
    for &(slot, width) in active_slot.iter().flatten() {
        if slot != count || width == 0 || width > args.max_width {
            return Err(Failure::TableShape);
        }
        *active.get_mut(slot).ok_or(Failure::TableShape)? = width;
        count += 1;
    }
    if count != active.len() || count == 0 {
        return Err(Failure::TableShape);
    }

    let same_tile = |a: &u32, b: &u32| {
        (compact_eval_width(*a, skip_one) > boundary)
            == (compact_eval_width(*b, skip_one) > boundary)
    };
    // Avoid repeatedly decoding the same records on heavily interleaved shapes.
    if active.chunk_by(same_tile).count() > 3 {
        return Ok(launch(args));
    }
    let mut first = 0;
    for group in active.chunk_by(same_tile) {
        let offset = compact_partials_fields(first, args.blocks as usize) * size_of::<F128>();
        let words = first * meta_words::<CompactMemberProg>();
        let batch = CompactFamilyRoundArgs {
            partials: args.partials.wrapping_byte_add(offset),
            members_at: args
                .members_at
                .checked_add(words as u32)
                .ok_or(Failure::TableShape)?,
            num_members: group.len() as u32,
            max_width: *group.iter().max().ok_or(Failure::RoundWidth)?,
            ..*args
        };
        let status = launch(&batch);
        if status != SUCCESS {
            return Ok(status);
        }
        first += group.len();
    }
    Ok(SUCCESS)
}

struct CompactPortDriver {
    image: CompactPortFamilyImage,
    caps: PortProjectionCapacities,
    ba_pushed_base: u64,
    bb_pushed_base: u64,
    multiprocessors: u32,
    pushed_start_r: Option<usize>,
    folded_rounds: Cell<usize>,
    computed_round: Cell<Option<usize>>,
    computed_blocks: Cell<u32>,
}

fn compute_pushed_start_r(
    image: &CompactPortFamilyImage,
    caps: &PortProjectionCapacities,
) -> Option<usize> {
    let p = image.num_pushed_cols as usize;
    if p == 0 || !image.all_pushed_full_lane || image.record_bits < 2 {
        return None;
    }
    let nu = image.lane_bits;
    let total_bits = nu + image.record_bits;
    // Keep small cubes on the direct path to avoid additional graph nodes.
    if total_bits < 15 {
        return None;
    }
    for sr in 0..=nu {
        let rows_a = 1usize.checked_shl((total_bits - sr) as u32)?;
        let rows_b = 1usize.checked_shl((total_bits - sr - 1) as u32)?;
        if p.checked_mul(rows_a).is_some_and(|n| n <= caps.bank_a)
            && p.checked_mul(rows_b).is_some_and(|n| n <= caps.bank_b)
        {
            return Some(sr);
        }
    }
    None
}

impl CompactPortDriver {
    fn new(
        image: CompactPortFamilyImage,
        caps: PortProjectionCapacities,
        ba_pushed_base: u64,
        bb_pushed_base: u64,
        multiprocessors: u32,
    ) -> Self {
        let pushed_start_r = compute_pushed_start_r(&image, &caps);
        Self {
            image,
            caps,
            ba_pushed_base,
            bb_pushed_base,
            multiprocessors,
            pushed_start_r,
            folded_rounds: Cell::new(0),
            computed_round: Cell::new(None),
            computed_blocks: Cell::new(0),
        }
    }

    fn materialize_pushed_src(&self, bufs: &DriverBuffers) -> (*const c_void, u64, u32) {
        let Some(sr) = self.pushed_start_r else {
            return (ptr::null(), 0, 0);
        };
        let nu = self.image.lane_bits;
        let m = self.image.record_bits;
        // Materialization overwrites A. B still holds either k = 0 or k = 1.
        if (nu + 1 - sr).is_multiple_of(2) {
            (bufs.bank_b.cast_const(), 1u64 << m, 2)
        } else {
            (bufs.bank_b.cast_const(), 1u64 << (m - 1), 1)
        }
    }

    fn bind_round(
        &self,
        prev: usize,
        bufs: &DriverBuffers,
        exec: &impl CompactPortExecutor,
    ) -> Result<i32, Failure> {
        let nu = self.image.lane_bits;
        let m = self.image.record_bits;
        if prev <= nu {
            let args = CompactDictFoldArgs {
                pub_tables: bufs.pub_tables,
                meta: bufs.meta,
                fold_state: bufs.fold_state,
                challenge: exec.challenge(prev)?,
                fault: bufs.fault,
                round: prev as u32,
                lane_bits: nu as u32,
                record_bits: m as u32,
                fold_jobs_at: self.image.fold_jobs_at,
                fold_job_count: self.image.fold_job_count,
                split_eq_at: self.image.split_eq_at,
                split_eq_count: self.image.split_eq_count,
                has_tile: self.image.has_tile,
            };
            let status = exec.dict_fold(&args);
            if status != SUCCESS {
                return Ok(status);
            }
            if let Some(sr) = self.pushed_start_r {
                if prev >= sr {
                    let step = prev - sr;
                    let (src_bank, dst_bank) = if step.is_multiple_of(2) {
                        (bufs.bank_a.cast_const(), bufs.bank_b)
                    } else {
                        (bufs.bank_b.cast_const(), bufs.bank_a)
                    };
                    let dst_stride = 1u64 << (self.image.fam_rounds - 1 - prev);
                    let pre_args = CompactPushedPrebankArgs {
                        source: exec.source_desc()?,
                        meta: bufs.meta,
                        fold_state: ptr::null(),
                        src_bank,
                        dst_bank,
                        challenge: exec.challenge(prev)?,
                        fault: bufs.fault,
                        src_stride: dst_stride << 1,
                        dst_stride,
                        cols_at: self.image.cols_at,
                        num_cols: self.image.num_cols,
                        pushed_cols_at: self.image.pushed_cols_at,
                        num_pushed_cols: self.image.num_pushed_cols,
                        round: prev as u32,
                        is_fold: 1,
                    };
                    return Ok(exec.pushed_prebank(&pre_args));
                }
            }
            return Ok(SUCCESS);
        }
        if prev == nu + 1 {
            let (src_pushed_bank, src_pushed_stride, src_pushed_steps) =
                self.materialize_pushed_src(bufs);
            let args = CompactMaterializeFold2Args {
                source: exec.source_desc()?,
                pub_tables: bufs.pub_tables,
                meta: bufs.meta,
                fold_state: bufs.fold_state,
                dst_bank: bufs.bank_a,
                c0: exec.challenge(nu)?,
                c1: exec.challenge(nu + 1)?,
                src_pushed_bank,
                fault: bufs.fault,
                dst_witness_stride: self.caps.bank_a_witness_stride as u64,
                dst_pushed_base: self.ba_pushed_base,
                dst_pushed_stride: self.caps.bank_a_pushed_stride as u64,
                src_pushed_stride,
                fold_steps: 2,
                cols_at: self.image.cols_at,
                num_cols: self.image.num_cols,
                witness_cols_at: self.image.witness_cols_at,
                num_witness_cols: self.image.num_witness_cols,
                pushed_cols_at: self.image.pushed_cols_at,
                num_pushed_cols: self.image.num_pushed_cols,
                split_eq_at: self.image.split_eq_at,
                split_eq_count: self.image.split_eq_count,
                has_tile: self.image.has_tile,
                word_lut_offset: self.image.word_lut_offset,
                src_pushed_steps,
            };
            return Ok(exec.materialize_fold2(&args));
        }
        let k = prev - nu;
        let src_is_a = k.is_multiple_of(2);
        let (src_bank, dst_bank, sw, dw, spb, sps, dpb, dps) = if src_is_a {
            (
                bufs.bank_a.cast_const(),
                bufs.bank_b,
                self.caps.bank_a_witness_stride as u64,
                self.caps.bank_b_witness_stride as u64,
                self.ba_pushed_base,
                self.caps.bank_a_pushed_stride as u64,
                self.bb_pushed_base,
                self.caps.bank_b_pushed_stride as u64,
            )
        } else {
            (
                bufs.bank_b.cast_const(),
                bufs.bank_a,
                self.caps.bank_b_witness_stride as u64,
                self.caps.bank_a_witness_stride as u64,
                self.bb_pushed_base,
                self.caps.bank_b_pushed_stride as u64,
                self.ba_pushed_base,
                self.caps.bank_a_pushed_stride as u64,
            )
        };
        let args = CompactPingPongBindArgs {
            pub_tables: bufs.pub_tables,
            meta: bufs.meta,
            fold_state: bufs.fold_state,
            src_bank,
            dst_bank,
            challenge: exec.challenge(prev)?,
            fault: bufs.fault,
            src_witness_stride: sw,
            dst_witness_stride: dw,
            src_pushed_base: spb,
            src_pushed_stride: sps,
            dst_pushed_base: dpb,
            dst_pushed_stride: dps,
            record_round: k as u32,
            record_bits: m as u32,
            live: self.image.live as u32,
            cols_at: self.image.cols_at,
            num_cols: self.image.num_cols,
            witness_cols_at: self.image.witness_cols_at,
            num_witness_cols: self.image.num_witness_cols,
            num_pushed_cols: self.image.num_pushed_cols,
            split_eq_at: self.image.split_eq_at,
            split_eq_count: self.image.split_eq_count,
            has_tile: self.image.has_tile,
            reserved: 0,
        };
        Ok(exec.pingpong_bind(&args))
    }

    fn enqueue(
        &self,
        member: usize,
        operation: Operation,
        bufs: &DriverBuffers,
        scratch: Option<(*mut c_void, usize)>,
        destination: *mut c_void,
        exec: &impl CompactPortExecutor,
    ) -> Result<i32, Failure> {
        match operation {
            Operation::Round { round, degree } => {
                let m_img = self.image.members.get(member).ok_or(Failure::TableShape)?;
                let deg = usize::from(degree);
                if round >= m_img.rounds || deg != m_img.degrees[round] || deg > PORT_MAX_DEGREE {
                    return Err(Failure::RoundWidth);
                }
                let fam_round = m_img.offset + round;
                let round_info = self
                    .image
                    .round_members
                    .get(fam_round)
                    .ok_or(Failure::TableShape)?;
                let (partials, partials_cap) = scratch.ok_or(Failure::TableShape)?;

                if self.computed_round.get() != Some(fam_round) {
                    if member != 0 {
                        return Err(Failure::TableShape);
                    }
                    if fam_round > 0 {
                        if self.folded_rounds.get() + 1 != fam_round {
                            return Err(Failure::TableShape);
                        }
                        let status = self.bind_round(fam_round - 1, bufs, exec)?;
                        if status != SUCCESS {
                            return Ok(status);
                        }
                        self.folded_rounds.set(fam_round);
                    }
                    if self.pushed_start_r == Some(fam_round) {
                        let dst_stride = 1u64 << (self.image.fam_rounds - fam_round);
                        let pre_args = CompactPushedPrebankArgs {
                            source: exec.source_desc()?,
                            meta: bufs.meta,
                            fold_state: bufs.fold_state.cast_const(),
                            src_bank: ptr::null(),
                            dst_bank: bufs.bank_a,
                            challenge: ptr::null(),
                            fault: bufs.fault,
                            src_stride: 0,
                            dst_stride,
                            cols_at: self.image.cols_at,
                            num_cols: self.image.num_cols,
                            pushed_cols_at: self.image.pushed_cols_at,
                            num_pushed_cols: self.image.num_pushed_cols,
                            round: fam_round as u32,
                            is_fold: 0,
                        };
                        let status = exec.pushed_prebank(&pre_args);
                        if status != SUCCESS {
                            return Ok(status);
                        }
                    }
                    let pairs = 1u64 << (self.image.fam_rounds - 1 - fam_round);
                    let blocks = round_blocks(
                        pairs,
                        round_info.num_members as usize,
                        partials_cap,
                        self.multiprocessors,
                    )
                    .ok_or(Failure::TableShape)?;
                    let nu = self.image.lane_bits;
                    let (active_bank, bw, bpb, bps) = if fam_round >= nu + 2 {
                        let k = fam_round - nu;
                        if k.is_multiple_of(2) {
                            (
                                bufs.bank_a.cast_const(),
                                self.caps.bank_a_witness_stride as u64,
                                self.ba_pushed_base,
                                self.caps.bank_a_pushed_stride as u64,
                            )
                        } else {
                            (
                                bufs.bank_b.cast_const(),
                                self.caps.bank_b_witness_stride as u64,
                                self.bb_pushed_base,
                                self.caps.bank_b_pushed_stride as u64,
                            )
                        }
                    } else if let Some(sr) = self.pushed_start_r {
                        if fam_round >= sr {
                            let bank = if (fam_round - sr).is_multiple_of(2) {
                                bufs.bank_a.cast_const()
                            } else {
                                bufs.bank_b.cast_const()
                            };
                            (bank, 0, 0, pairs << 1)
                        } else {
                            (ptr::null(), 0, 0, 0)
                        }
                    } else {
                        (ptr::null(), 0, 0, 0)
                    };
                    let record_c0 = if fam_round == nu + 1 {
                        exec.challenge(nu)?
                    } else {
                        ptr::null()
                    };
                    let round_args = CompactFamilyRoundArgs {
                        source: exec.source_desc()?,
                        pub_tables: bufs.pub_tables,
                        meta: bufs.meta,
                        fold_state: bufs.fold_state.cast_const(),
                        active_bank,
                        record_c0,
                        partials,
                        fault: bufs.fault,
                        pairs,
                        bank_witness_stride: bw,
                        bank_pushed_base: bpb,
                        bank_pushed_stride: bps,
                        round: fam_round as u32,
                        cols_at: self.image.cols_at,
                        num_cols: self.image.num_cols,
                        members_at: round_info.members_at,
                        num_members: round_info.num_members,
                        max_width: round_info.max_width,
                        blocks: blocks as u32,
                        word_lut_offset: self.image.word_lut_offset,
                        max_slots: round_info.max_slots,
                        max_active_cols: round_info.max_active_cols,
                    };
                    let skip_one = (round_info.max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE) != 0;
                    let eval_max_width = compact_eval_width(round_info.max_width, skip_one);
                    let status = if fam_round >= nu && pairs >= 8192 && eval_max_width > 8 {
                        launch_record_groups(&round_args, &round_info.active_slot, |batch| {
                            exec.family_round(batch)
                        })?
                    } else {
                        exec.family_round(&round_args)
                    };
                    if status != SUCCESS {
                        return Ok(status);
                    }
                    self.computed_round.set(Some(fam_round));
                    self.computed_blocks.set(blocks as u32);
                }

                let (active_mi, width) = round_info
                    .active_slot
                    .get(member)
                    .copied()
                    .flatten()
                    .ok_or(Failure::TableShape)?;
                let blocks = self.computed_blocks.get();
                if compact_partials_fields(active_mi + 1, blocks as usize) > partials_cap {
                    return Err(Failure::TableShape);
                }
                let member_partials = partials.wrapping_byte_add(
                    compact_partials_fields(active_mi, blocks as usize) * size_of::<F128>(),
                );
                let matrix = bufs.interpolation.wrapping_byte_add(
                    (width as usize - 1) * PORT_STRIDE * PORT_STRIDE * size_of::<F128>(),
                );
                let skip_one = (round_info.max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE) != 0;
                let claim_poly_fields =
                    self.image.claim_poly_offset as usize + member * PORT_STRIDE;
                let claim_poly = bufs
                    .fold_state
                    .wrapping_byte_add(claim_poly_fields * size_of::<F128>());
                let (prev_challenge, prev_width) = if skip_one && round > 0 {
                    (
                        exec.previous_challenge(fam_round)?,
                        m_img.round_widths[round - 1],
                    )
                } else {
                    (ptr::null(), 0)
                };
                let reply_args = PortReplyArgs {
                    partials: member_partials.cast_const(),
                    interpolation: matrix,
                    coefficient: exec.coefficient()?,
                    out: destination.cast_const(),
                    claim_poly,
                    prev_challenge,
                    blocks,
                    width,
                    degree: u32::from(degree),
                    prev_width,
                    skip_sample_one: u32::from(skip_one),
                    reserved: 0,
                };
                Ok(exec.port_reply(&reply_args))
            }
            Operation::Outputs { fields } => {
                if member != 0 || fields != self.image.num_fields as usize {
                    return Err(Failure::TableShape);
                }
                let nu = self.image.lane_bits;
                let m = self.image.record_bits;
                let fam_rounds = self.image.fam_rounds;
                if fam_rounds > 0 && self.folded_rounds.get() + 1 != fam_rounds {
                    return Err(Failure::TableShape);
                }
                let (final_bank, fw, fpb, fps) = if m == 0 {
                    if nu > 0 {
                        let status = self.bind_round(nu - 1, bufs, exec)?;
                        if status != SUCCESS {
                            return Ok(status);
                        }
                    }
                    let args = CompactMaterializeFold2Args {
                        source: exec.source_desc()?,
                        pub_tables: bufs.pub_tables,
                        meta: bufs.meta,
                        fold_state: bufs.fold_state,
                        dst_bank: bufs.bank_a,
                        c0: ptr::null(),
                        c1: ptr::null(),
                        src_pushed_bank: ptr::null(),
                        fault: bufs.fault,
                        dst_witness_stride: self.caps.bank_a_witness_stride as u64,
                        dst_pushed_base: self.ba_pushed_base,
                        dst_pushed_stride: self.caps.bank_a_pushed_stride as u64,
                        src_pushed_stride: 0,
                        fold_steps: 0,
                        cols_at: self.image.cols_at,
                        num_cols: self.image.num_cols,
                        witness_cols_at: self.image.witness_cols_at,
                        num_witness_cols: self.image.num_witness_cols,
                        pushed_cols_at: self.image.pushed_cols_at,
                        num_pushed_cols: self.image.num_pushed_cols,
                        split_eq_at: self.image.split_eq_at,
                        split_eq_count: self.image.split_eq_count,
                        has_tile: self.image.has_tile,
                        word_lut_offset: self.image.word_lut_offset,
                        src_pushed_steps: 0,
                    };
                    let status = exec.materialize_fold2(&args);
                    if status != SUCCESS {
                        return Ok(status);
                    }
                    (
                        bufs.bank_a.cast_const(),
                        self.caps.bank_a_witness_stride as u64,
                        self.ba_pushed_base,
                        self.caps.bank_a_pushed_stride as u64,
                    )
                } else if m <= 2 {
                    let (src_pushed_bank, src_pushed_stride, src_pushed_steps) =
                        self.materialize_pushed_src(bufs);
                    let args = CompactMaterializeFold2Args {
                        source: exec.source_desc()?,
                        pub_tables: bufs.pub_tables,
                        meta: bufs.meta,
                        fold_state: bufs.fold_state,
                        dst_bank: bufs.bank_a,
                        c0: exec.challenge(nu)?,
                        c1: if m == 2 {
                            exec.challenge(nu + 1)?
                        } else {
                            ptr::null()
                        },
                        src_pushed_bank,
                        fault: bufs.fault,
                        dst_witness_stride: self.caps.bank_a_witness_stride as u64,
                        dst_pushed_base: self.ba_pushed_base,
                        dst_pushed_stride: self.caps.bank_a_pushed_stride as u64,
                        src_pushed_stride,
                        fold_steps: m as u32,
                        cols_at: self.image.cols_at,
                        num_cols: self.image.num_cols,
                        witness_cols_at: self.image.witness_cols_at,
                        num_witness_cols: self.image.num_witness_cols,
                        pushed_cols_at: self.image.pushed_cols_at,
                        num_pushed_cols: self.image.num_pushed_cols,
                        split_eq_at: self.image.split_eq_at,
                        split_eq_count: self.image.split_eq_count,
                        has_tile: self.image.has_tile,
                        word_lut_offset: self.image.word_lut_offset,
                        src_pushed_steps,
                    };
                    let status = exec.materialize_fold2(&args);
                    if status != SUCCESS {
                        return Ok(status);
                    }
                    (
                        bufs.bank_a.cast_const(),
                        self.caps.bank_a_witness_stride as u64,
                        self.ba_pushed_base,
                        self.caps.bank_a_pushed_stride as u64,
                    )
                } else {
                    let k = m - 1;
                    let status = self.bind_round(nu + k, bufs, exec)?;
                    if status != SUCCESS {
                        return Ok(status);
                    }
                    if k.is_multiple_of(2) {
                        (
                            bufs.bank_b.cast_const(),
                            self.caps.bank_b_witness_stride as u64,
                            self.bb_pushed_base,
                            self.caps.bank_b_pushed_stride as u64,
                        )
                    } else {
                        (
                            bufs.bank_a.cast_const(),
                            self.caps.bank_a_witness_stride as u64,
                            self.ba_pushed_base,
                            self.caps.bank_a_pushed_stride as u64,
                        )
                    }
                };
                self.folded_rounds.set(fam_rounds);

                let ep_args = CompactSenderEndpointArgs {
                    pub_tables: bufs.pub_tables,
                    meta: bufs.meta,
                    fold_state: bufs.fold_state.cast_const(),
                    final_bank,
                    out: destination,
                    fault: bufs.fault,
                    bank_witness_stride: fw,
                    bank_pushed_base: fpb,
                    bank_pushed_stride: fps,
                    lane_bits: nu as u32,
                    live: self.image.live as u32,
                    cols_at: self.image.cols_at,
                    num_cols: self.image.num_cols,
                    fields_at: self.image.fields_at,
                    num_fields: fields as u32,
                };
                Ok(exec.sender_endpoint(&ep_args))
            }
        }
    }
}

#[cfg(all(test, feature = "test-utils"))]
struct HostMirrorExecutor<'a> {
    challenges: &'a [F128],
    source: PortSourceDesc,
    coefficient: F128,
}

#[cfg(all(test, feature = "test-utils"))]
unsafe fn host_port_reply(args: &PortReplyArgs) -> i32 {
    let partials = args.partials.cast::<F128>();
    let interp = args.interpolation.cast::<F128>();
    // SAFETY: `coefficient` points to one live `F128` scalar.
    let coeff = unsafe { *args.coefficient.cast::<F128>() };
    let out = args.out.cast_mut().cast::<F128>();
    let width = args.width as usize;
    let blocks = args.blocks as usize;
    let degree = args.degree as usize;
    let skip_one = args.skip_sample_one != 0;
    let eval_width = compact_eval_width(args.width, skip_one) as usize;
    let mut raw = [F128::zero(); PORT_STRIDE];
    for (k, slot) in raw.iter_mut().enumerate().take(eval_width) {
        let mut total = F128::zero();
        for b in 0..blocks {
            // SAFETY: `partials` holds at least `blocks * PORT_STRIDE` fields.
            total += unsafe { *partials.add(b * PORT_STRIDE + k) };
        }
        *slot = total;
    }
    let mut samples = [F128::zero(); PORT_STRIDE];
    if skip_one && width >= 2 {
        let claim_poly = args.claim_poly.cast::<F128>();
        let claim = if args.prev_challenge.is_null() {
            // SAFETY: `claim_poly` holds `PORT_STRIDE` fields for this member.
            unsafe { *claim_poly }
        } else {
            // SAFETY: `prev_challenge` points to one live `F128` scalar.
            let r = unsafe { *args.prev_challenge.cast::<F128>() };
            let pw = args.prev_width as usize;
            // SAFETY: `claim_poly` holds `PORT_STRIDE >= pw >= 1` fields.
            let mut acc = unsafe { *claim_poly.add(pw - 1) };
            for idx in (1..pw).rev() {
                // SAFETY: `idx - 1 < pw <= PORT_STRIDE`.
                acc = acc * r + unsafe { *claim_poly.add(idx - 1) };
            }
            acc
        };
        samples[0] = raw[0];
        samples[1] = claim + raw[0];
        samples[2..width].copy_from_slice(&raw[1..width - 1]);
    } else {
        samples[..width].copy_from_slice(&raw[..width]);
    }
    for j in 0..=degree {
        let from = if j == 0 {
            0
        } else if j == degree {
            1
        } else {
            j + 1
        };
        let mut unscaled = F128::zero();
        if from < width {
            for (i, &sample) in samples.iter().enumerate().take(width) {
                // SAFETY: `interp` holds `PORT_STRIDE * PORT_STRIDE` fields for `width`.
                unscaled += sample * unsafe { *interp.add(i * PORT_STRIDE + from) };
            }
        }
        if skip_one {
            // SAFETY: `claim_poly` holds `PORT_STRIDE` fields and `from <= degree < PORT_STRIDE`.
            unsafe { *args.claim_poly.cast::<F128>().add(from) = unscaled };
        }
        // SAFETY: `out` holds `degree + 1` fields.
        unsafe {
            *out.add(j) = if from < width {
                unscaled * coeff
            } else {
                F128::zero()
            };
        }
    }
    SUCCESS
}

#[cfg(all(test, feature = "test-utils"))]
impl CompactPortExecutor for HostMirrorExecutor<'_> {
    fn challenge(&self, round: usize) -> Result<*const c_void, Failure> {
        self.challenges
            .get(round)
            .map(|c| ptr::from_ref::<F128>(c).cast())
            .ok_or(Failure::TableShape)
    }

    fn previous_challenge(&self, fam_round: usize) -> Result<*const c_void, Failure> {
        fam_round
            .checked_sub(1)
            .and_then(|r| self.challenges.get(r))
            .map(|c| ptr::from_ref::<F128>(c).cast())
            .ok_or(Failure::TableShape)
    }

    fn source_desc(&self) -> Result<PortSourceDesc, Failure> {
        Ok(self.source)
    }

    fn coefficient(&self) -> Result<*const c_void, Failure> {
        Ok((&raw const self.coefficient).cast())
    }

    fn dict_fold(&self, args: &CompactDictFoldArgs) -> i32 {
        // SAFETY: all host slices remain live for the synchronous host call.
        unsafe { super::compact::compact_port_dict_fold_host(args) }
    }

    fn pushed_prebank(&self, args: &CompactPushedPrebankArgs) -> i32 {
        // SAFETY: all host slices remain live for the synchronous host call.
        unsafe { super::compact::compact_port_pushed_prebank_host(args) }
    }

    fn materialize_fold2(&self, args: &CompactMaterializeFold2Args) -> i32 {
        // SAFETY: all host slices remain live for the synchronous host call.
        unsafe { super::compact::compact_port_materialize_fold2_host(args) }
    }

    fn pingpong_bind(&self, args: &CompactPingPongBindArgs) -> i32 {
        // SAFETY: all host slices remain live for the synchronous host call.
        unsafe { super::compact::compact_port_pingpong_bind_host(args) }
    }

    fn family_round(&self, args: &CompactFamilyRoundArgs) -> i32 {
        // SAFETY: all host slices remain live for the synchronous host call.
        unsafe { super::compact::compact_port_family_round_host(args) }
    }

    fn port_reply(&self, args: &PortReplyArgs) -> i32 {
        // SAFETY: all host slices remain live for the synchronous host call.
        unsafe { host_port_reply(args) }
    }

    fn sender_endpoint(&self, args: &CompactSenderEndpointArgs) -> i32 {
        // SAFETY: all host slices remain live for the synchronous host call.
        unsafe { super::compact::compact_port_sender_endpoint_host(args) }
    }
}

struct DeviceExecutor<'a, 'p, 'b> {
    proj: &'a ResidentPortProjection<'p>,
    step: &'a Step<'b>,
}

impl CompactPortExecutor for DeviceExecutor<'_, '_, '_> {
    fn challenge(&self, round: usize) -> Result<*const c_void, Failure> {
        self.step.challenge(round)
    }

    fn previous_challenge(&self, _fam_round: usize) -> Result<*const c_void, Failure> {
        self.step.previous_challenge().ok_or(Failure::UnsetValue)
    }

    fn source_desc(&self) -> Result<PortSourceDesc, Failure> {
        self.proj.resolve_source_desc(self.step)
    }

    fn coefficient(&self) -> Result<*const c_void, Failure> {
        self.step.coefficient()
    }

    fn dict_fold(&self, args: &CompactDictFoldArgs) -> i32 {
        // SAFETY: all tables are leased by `step.slots` for `step.stream`.
        unsafe { launch_compact_port_dict_fold(args, self.step.stream) }
    }

    fn pushed_prebank(&self, args: &CompactPushedPrebankArgs) -> i32 {
        // SAFETY: all tables are leased by `step.slots` for `step.stream`.
        unsafe { launch_compact_port_pushed_prebank(args, self.step.stream) }
    }

    fn materialize_fold2(&self, args: &CompactMaterializeFold2Args) -> i32 {
        // SAFETY: all tables are leased by `step.slots` for `step.stream`.
        unsafe { launch_compact_port_materialize_fold2(args, self.step.stream) }
    }

    fn pingpong_bind(&self, args: &CompactPingPongBindArgs) -> i32 {
        // SAFETY: all tables are leased by `step.slots` for `step.stream`.
        unsafe { launch_compact_port_pingpong_bind(args, self.step.stream) }
    }

    fn family_round(&self, args: &CompactFamilyRoundArgs) -> i32 {
        // SAFETY: all tables and `step.scratch` are leased on `step.stream`.
        unsafe { launch_compact_port_family_round(args, self.step.stream) }
    }

    fn port_reply(&self, args: &PortReplyArgs) -> i32 {
        // SAFETY: `member_partials`, `matrix`, `coefficient`, and `destination` are live.
        unsafe { launch_port_reply(args, self.step.stream) }
    }

    fn sender_endpoint(&self, args: &CompactSenderEndpointArgs) -> i32 {
        // SAFETY: all tables and `step.destination` are leased on `step.stream`.
        unsafe { launch_compact_port_sender_endpoint(args, self.step.stream) }
    }
}

/// Live device-resident `Family::Port` projection driven directly by `RecordBytecodeLayout`.
pub struct ResidentPortProjection<'a> {
    sources: Sources<'a>,
    driver: CompactPortDriver,
    source_template: PortSourceDesc,
    interpolation: DeviceTable<F128>,
    fault_ordered: DeviceTable<F128>,
    headers_ordered: Option<DeviceTable<F128>>,
    words_ordered: Option<DeviceTable<F128>>,
    prefix: Option<DeviceTable<F128>>,
    pub_tables: DeviceTable<F128>,
    fold_state: DeviceTable<F128>,
    meta: DeviceTable<F128>,
    bank_a: DeviceTable<F128>,
    bank_b: DeviceTable<F128>,
}

impl ResidentPortProjection<'_> {
    fn resolve_source_desc(&self, step: &Step<'_>) -> Result<PortSourceDesc, Failure> {
        let mut desc = self.source_template;
        desc.headers_or_keys = match &self.headers_ordered {
            Some(t) => step.input(t)?,
            None => ptr::null(),
        };
        desc.words = match &self.words_ordered {
            Some(t) => step.input(t)?.cast(),
            None => ptr::null(),
        };
        desc.prefix = match &self.prefix {
            Some(t) => step.input(t)?,
            None => ptr::null(),
        };
        Ok(desc)
    }
}

impl ResidentProjection for ResidentPortProjection<'_> {
    fn inputs(&self) -> Vec<&DeviceTable<F128>> {
        let mut out = vec![
            &self.interpolation,
            &self.pub_tables,
            &self.meta,
            &self.fold_state,
            &self.bank_a,
            &self.bank_b,
            &self.fault_ordered,
        ];
        if let Some(t) = &self.headers_ordered {
            out.push(t);
        }
        if let Some(t) = &self.words_ordered {
            out.push(t);
        }
        if let Some(t) = &self.prefix {
            out.push(t);
        }
        out
    }

    fn enqueue(&self, member: usize, step: Step<'_>) -> Result<i32, Failure> {
        let bufs = DriverBuffers {
            interpolation: step.input(&self.interpolation)?,
            pub_tables: step.input(&self.pub_tables)?,
            meta: step.input(&self.meta)?,
            fold_state: step.input(&self.fold_state)?.cast_mut(),
            bank_a: step.input(&self.bank_a)?.cast_mut(),
            bank_b: step.input(&self.bank_b)?.cast_mut(),
            fault: step.input(&self.fault_ordered)?.cast_mut().cast::<u32>(),
        };
        let exec = DeviceExecutor {
            proj: self,
            step: &step,
        };
        self.driver.enqueue(
            member,
            step.operation,
            &bufs,
            step.scratch,
            step.destination,
            &exec,
        )
    }

    fn with_checks(
        &self,
        wires: &[&[F128]],
        visit: &mut CheckVisitor<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        if self.sources.port_replay.is_some() {
            return self.sources.verify_port_suffix(wires, visit);
        }
        let replay = self
            .driver
            .image
            .replay
            .as_ref()
            .ok_or_else(|| device_err("port projection missing replay metadata"))?;
        verify_port_wires(
            self.sources.ports,
            self.sources.upstream,
            replay,
            wires,
            visit,
        )
    }
}

/// Replays verifier-owned `prepare_ports` on `wires` from `replay`, passing the
/// resulting `HostedMember` checks into `visit`.
pub(crate) fn verify_port_wires(
    ports: &dyn PortChecks,
    upstream: &MemoryBytecodeInputs<'_>,
    replay: &PortReplaySpec,
    wires: &[&[F128]],
    visit: &mut CheckVisitor<'_>,
) -> Result<(), BinaryJoltProverError> {
    if replay.has_prefix {
        return Err(device_err(
            "virtual-view port prefix replay is not yet wired in hosted Bytecode",
        ));
    }
    let tag = const { protocol_tag(b"ports replay") };
    let mut transcript = ProverState::<LaneKeccak>::new_with_seed(&tag.into(), &0_u64, [0; 32]);
    transcript.duplex_sponge_state = replay.before_ports.clone();
    let late = LateInputs {
        draws: &upstream.router_cycles.ports,
        values: &replay.late_values,
        r_3: upstream.router_cycles.r_3(),
        keccak_addresses: &replay.keccak_addresses,
    };
    ports.verify_ports_prover(upstream, None, late, &mut transcript, wires, visit)
}
