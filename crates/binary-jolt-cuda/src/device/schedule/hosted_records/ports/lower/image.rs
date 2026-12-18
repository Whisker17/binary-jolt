//! Symbolic lowering from `SymbolicPortSpec` into `CompactPortFamilyImage` (`pub_tables`,
//! initial `fold_state`, `meta`, and per-round fused member programs).

use binary_jolt_arith::family::capacity::tile_charge;
use binary_jolt_arith::straddle::{Family as StraddleFamily, WORDS};
use binary_jolt_kernels::link::RecordProductNode;
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_prover::stages::hosted::device::{
    HostedDeviceSpec, PortReplaySpec, PortSendSpec, SymbolicPortFactor, SymbolicPortSpec,
    SymbolicPortTable,
};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_verifier::bitz::bridge::ports::PortView;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::reduce::ports::{
    Functional, Pointer, PortFamily, PortReads, Selector, WordSource,
};
use jolt_field::{One, Zero, F128};

use super::super::super::lower::check_span;
use super::super::compact::{
    compact_eval_width, meta_words, CompactColDesc, CompactEndpointField, CompactFactorClass,
    CompactFoldJob, CompactMultiChunk, CompactOpcode, CompactSplitEqDesc, CompactWordKind,
    COMPACT_ACTIVE_COLS_MASK, COMPACT_FLAG_SKIP_SAMPLE_ONE, COMPACT_LANE_DEP_COLS_SHIFT,
    COMPACT_LANE_MEMBERS, COMPACT_LANE_SAMPLES, COMPACT_MAX_CHUNKS, COMPACT_MAX_CHUNK_RADIX,
    COMPACT_MAX_FUSED_MEMBERS, COMPACT_MAX_LANE_BITS, COMPACT_MAX_PORTS, COMPACT_MAX_RECORD_BITS,
    COMPACT_NIBBLE_PATTERNS, COMPACT_NONE, COMPACT_REMAP_COLS, COMPACT_STATE_EQ_LANE_OFFSET,
    COMPACT_STATE_SPLIT_EQ_OFFSET, COMPACT_STATE_TILE_B_OFFSET, COMPACT_STATE_TILE_META_OFFSET,
    COMPACT_VARY_COLS_SHIFT, COMPACT_WORD_LUT_FIELDS, COMPACT_WORD_NIBBLES,
};
use super::super::{HostedRecordError, PORT_MAX_DEGREE, PORT_STRIDE};
use super::schedule::{schedule_member_dag, ScheduledMemberDag};
use super::{lane_point, offset, Meta};
use crate::device::schedule::bytecode::projection::Group;

const ZERO: F128 = F128::from_raw(0);
const REMAP_WORDS: usize = COMPACT_REMAP_COLS.div_ceil(u64::BITS as usize);

/// One restricted equality and one disjoint trace gather per scalar family.
/// Each directory entry indexes a contracted coefficient followed by its point.
#[derive(Default)]
pub(crate) struct RankLayout {
    pub columns: usize,
    trace_windows: usize,
    pub meta_words: usize,
    pub public_fields: usize,
}

impl RankLayout {
    pub fn for_family(family: &PortFamily, capacity: usize) -> Self {
        let Some(kind) = family.lowering.straddle_family() else {
            return Self::default();
        };
        let tiles = kind.pairs().len() * tile_charge(capacity as u32) as usize;
        let windows = 1 + capacity.min(tiles);
        let half = family.records / 2;
        let joint_split = (1usize << half) + (1usize << (family.records - half));
        Self {
            columns: 2,
            trace_windows: windows - 1,
            meta_words: windows * meta_words::<RankWindow>(),
            public_fields: windows * (1 + family.records) + joint_split,
        }
    }
}

type RankWindow = [u32; 4];

fn rank_column(
    factor: &SymbolicPortFactor,
    send: &PortSendSpec<'_>,
    live: usize,
    bank_col: u32,
    find_split_eq: impl Fn(&[F128]) -> Option<(u32, u32)>,
    meta: &mut Meta,
    public: &mut Vec<F128>,
) -> Result<CompactColDesc, HostedRecordError> {
    let invalid = || HostedRecordError::Shape("invalid scalar port weight");
    let kind = send.family.lowering.straddle_family().ok_or_else(invalid)?;
    let m = send.family.records;
    let points = send.points.straddle.as_ref().ok_or_else(invalid)?;
    if let SymbolicPortFactor::JointTile {
        record_point,
        live: n,
    } = factor
    {
        if *n != live
            || record_point.len() != m
            || points.link(kind).is_none_or(|p| p.u != *record_point)
        {
            return Err(invalid());
        }
        let half = m / 2;
        let (lo_off, hi_off) = if let Some(pair) = find_split_eq(record_point) {
            pair
        } else {
            let lo = offset(public.len())?;
            public.extend_from_slice(&eq_table(&record_point[..half], None));
            let hi = offset(public.len())?;
            public.extend_from_slice(&eq_table(&record_point[half..], None));
            (lo, hi)
        };
        return Ok(CompactColDesc {
            kind: CompactFactorClass::RankWeight as u32,
            lane_window: 0,
            bank_col,
            data_offset: lo_off,
            aux1: hi_off,
            aux2: ((half as u32) << 1) | 1,
            aux3: offset(live)?,
            reserved: 0,
        });
    }
    let data_offset = meta.at()?;
    let mut previous_end = 0;
    let mut append = |start: usize, end: usize, scale: F128, point: &[F128]| {
        if start < previous_end || end > live || point.len() > m {
            return Err(invalid());
        }
        let window: RankWindow = [
            offset(start)?,
            offset(end)?,
            offset(public.len())?,
            offset(point.len())?,
        ];
        meta.extend(window);
        public.push(scale);
        public.extend_from_slice(point);
        previous_end = end;
        Ok(())
    };
    let count = match factor {
        SymbolicPortFactor::TraceWeight {
            weight,
            r_bit,
            records,
        } => {
            if *records != m
                || *r_bit != send.points.r_bit
                || !weight.fits(m)
                || points
                    .trace_weight(kind)
                    .map_or_else(|| weight.term_count() != 0, |expected| expected != weight)
                || weight.term_count() > RankLayout::for_family(send.family, live).trace_windows
            {
                return Err(invalid());
            }
            for tensor in weight.table_tensors() {
                // The verifier emits one word row per public dyadic tile.
                if tensor.low_log() != 0 {
                    return Err(invalid());
                }
                let rows = tensor.fold_bits(r_bit).map_err(|_| invalid())?;
                let [scale] = rows.as_slice() else {
                    return Err(invalid());
                };
                let start = tensor.start();
                let end = start
                    .checked_add(1usize << tensor.local_log())
                    .ok_or_else(invalid)?;
                append(start, end, *scale, tensor.point())?;
            }
            offset(weight.term_count())?
        }
        _ => return Err(invalid()),
    };
    Ok(CompactColDesc {
        kind: CompactFactorClass::RankWeight as u32,
        lane_window: 0,
        bank_col,
        data_offset,
        aux1: count,
        aux2: 0,
        aux3: 0,
        reserved: 0,
    })
}

/// Per-member metadata inside a lowered [`CompactPortFamilyImage`].
#[derive(Clone, Debug)]
pub struct CompactPortMemberImage {
    pub offset: usize,
    pub rounds: usize,
    pub degrees: Vec<usize>,
    pub round_widths: Vec<u32>,
    pub schedule: ScheduledMemberDag,
}

/// Per-family-round fused member table in `meta`.
#[derive(Clone, Debug)]
pub struct CompactRoundMembers {
    pub members_at: u32,
    pub num_members: u32,
    pub max_width: u32,
    pub max_slots: u32,
    pub max_active_cols: u32,
    /// Indexed by family member index `0..M`: `Some((active_mi, width))` if active at this round.
    pub active_slot: Vec<Option<(usize, u32)>>,
}

/// Compact factored device image for one `Family::Port` group.
/// No host table is expanded over the record cube.
#[derive(Clone, Debug)]
pub struct CompactPortFamilyImage {
    pub pub_tables: Vec<F128>,
    pub fold_state: Vec<F128>,
    pub meta: Vec<F128>,
    pub lane_bits: usize,
    pub record_bits: usize,
    pub fam_rounds: usize,
    pub live: usize,
    pub cols_at: u32,
    pub num_cols: u32,
    pub witness_cols_at: u32,
    pub num_witness_cols: u32,
    pub pushed_cols_at: u32,
    pub num_pushed_cols: u32,
    pub all_pushed_full_lane: bool,
    pub fold_jobs_at: u32,
    pub fold_job_count: u32,
    pub split_eq_at: u32,
    pub split_eq_count: u32,
    pub has_tile: u32,
    pub fields_at: u32,
    pub num_fields: u32,
    pub word_lut_offset: u32,
    pub claim_poly_offset: u32,
    pub members: Vec<CompactPortMemberImage>,
    pub round_members: Vec<CompactRoundMembers>,
    pub peak_slots: usize,
    pub total_products: usize,
    pub replay: Option<PortReplaySpec>,
}

const _: () = assert!(COMPACT_WORD_NIBBLES * COMPACT_NIBBLE_PATTERNS == COMPACT_WORD_LUT_FIELDS);

fn build_nibble_lut(r_bit: &[F128]) -> Result<Vec<F128>, HostedRecordError> {
    if r_bit.len() != 6 {
        return Err(HostedRecordError::Shape("r_bit must have 6 coordinates"));
    }
    let weights = equality_table(r_bit)
        .map_err(|_| HostedRecordError::Shape("failed to derive r_bit equality table"))?;
    let mut lut = Vec::with_capacity(COMPACT_WORD_LUT_FIELDS);
    for nibble in 0..COMPACT_WORD_NIBBLES {
        for pat in 0..COMPACT_NIBBLE_PATTERNS {
            let mut acc = ZERO;
            for b in 0..4 {
                if (pat >> b) & 1 == 1 {
                    acc += weights[nibble * 4 + b];
                }
            }
            lut.push(acc);
        }
    }
    Ok(lut)
}

fn build_suffix_pyramid(coords: &[F128], out: &mut Vec<F128>) {
    for k in 0..=coords.len() {
        out.extend_from_slice(&eq_table(&coords[k..], None));
    }
}

fn table_varies_mask(table: &SymbolicPortTable, nu: usize, m: usize) -> u64 {
    let mut mask = 0u64;
    let lane_varies = match &table.factor {
        SymbolicPortFactor::ConstOne
        | SymbolicPortFactor::Tile { .. }
        | SymbolicPortFactor::JointTile { .. }
        | SymbolicPortFactor::TraceWeight { .. }
        | SymbolicPortFactor::Flag { .. } => false,
        SymbolicPortFactor::SplitEq { lane_weights, .. } => lane_weights.is_some(),
        SymbolicPortFactor::ConstLane { .. }
        | SymbolicPortFactor::Pushed { .. }
        | SymbolicPortFactor::DictPtr { .. }
        | SymbolicPortFactor::MultiPtr { .. }
        | SymbolicPortFactor::Word { .. } => true,
    };
    if lane_varies {
        for r in table.lane_start..table.lane_end {
            mask |= 1u64 << r;
        }
    }
    if table.records {
        for r in nu..nu + m {
            mask |= 1u64 << r;
        }
    }
    mask
}

/// Computes exact per-round evaluation widths (`needed_deg + 1`, bounded by `deg + 1`)
/// for one member DAG and rejects any round exceeding declared or stride-32 degrees.
fn check_symbolic_dag_degrees(
    nodes: &[RecordProductNode],
    terms: &[(F128, usize)],
    col_varies: &[u64],
    member_offset: usize,
    degrees: &[usize],
) -> Result<Vec<u32>, HostedRecordError> {
    let mut widths = Vec::with_capacity(degrees.len());
    for (local_round, &degree) in degrees.iter().enumerate() {
        if degree == 0 || degree > PORT_MAX_DEGREE {
            return Err(HostedRecordError::Degree {
                round: local_round,
                needed: degree,
                degree: PORT_MAX_DEGREE,
            });
        }
        let family_round = member_offset + local_round;
        let mut node_deg = vec![0usize; nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            node_deg[i] = match node {
                RecordProductNode::Column(col) => {
                    let &varies = col_varies
                        .get(*col)
                        .ok_or(HostedRecordError::Shape("port DAG column out of bounds"))?;
                    usize::from((varies >> family_round) & 1 != 0)
                }
                RecordProductNode::Sum(inputs) => {
                    let mut d = 0usize;
                    for &inp in inputs {
                        if inp >= i {
                            return Err(HostedRecordError::Shape("non-topological port DAG"));
                        }
                        d = d.max(node_deg[inp]);
                    }
                    d
                }
                RecordProductNode::Product2(a, b) => {
                    if *a >= i || *b >= i {
                        return Err(HostedRecordError::Shape("non-topological port DAG"));
                    }
                    node_deg[*a] + node_deg[*b]
                }
                RecordProductNode::Product(inputs) => {
                    let mut d = 0usize;
                    for &inp in inputs {
                        if inp >= i {
                            return Err(HostedRecordError::Shape("non-topological port DAG"));
                        }
                        d += node_deg[inp];
                    }
                    d
                }
            };
        }
        let mut needed = 0usize;
        for &(coeff, node) in terms {
            if coeff.is_zero() {
                continue;
            }
            let &d = node_deg
                .get(node)
                .ok_or(HostedRecordError::Shape("port term node out of bounds"))?;
            needed = needed.max(d);
        }
        if needed > degree {
            return Err(HostedRecordError::Degree {
                round: local_round,
                needed,
                degree,
            });
        }
        widths.push(offset((needed + 1).min(degree + 1))?);
    }
    Ok(widths)
}

fn lower_sender_fields(
    send: &PortSendSpec<'_>,
    lanes_bits: usize,
    base_cols: usize,
    pub_tables: &mut Vec<F128>,
) -> Result<Vec<CompactEndpointField>, HostedRecordError> {
    let family = send.family;
    let lane_count = 1usize
        .checked_shl(lanes_bits as u32)
        .ok_or(HostedRecordError::Shape("lane count overflow"))?;
    let mut lane_reads = Vec::with_capacity(lane_count);
    for l in 0..lane_count {
        let pt = lane_point(lanes_bits, l);
        let compiled = PortReads::compile(family, send.points, &pt, Some(send.mirror))
            .map_err(|_| HostedRecordError::Shape("failed to compile verifier PortReads"))?;
        lane_reads.push(compiled);
    }
    let zero_lane = vec![ZERO; lanes_bits];
    let fields = family
        .endpoint(&lane_reads[0], send.points, &zero_lane)
        .map_err(|_| HostedRecordError::Shape("failed to derive verifier PortFamily::endpoint"))?;
    let mut out = Vec::with_capacity(fields.len());
    for field in &fields {
        let (functional, &table) = field
            .functionals
            .iter()
            .find_map(|(f, _)| Some((*f, send.opened.get(f)?)))
            .ok_or(HostedRecordError::Shape(
                "sent port field without opened table",
            ))?;
        if table >= base_cols {
            return Err(HostedRecordError::Shape(
                "port sender table index out of bounds",
            ));
        }
        let mut consts = Vec::with_capacity(lane_count);
        for reads in &lane_reads {
            let c = match functional {
                Functional::Word(_) | Functional::Flag(_) => ZERO,
                _ => reads
                    .read(family, functional)
                    .map_err(|_| HostedRecordError::Shape("missing verifier functional read"))?
                    .map_or(ZERO, |aux| aux.constant()),
            };
            consts.push(c);
        }
        let const_offset = if consts.iter().all(|c| c.is_zero()) {
            COMPACT_NONE
        } else {
            let off = offset(pub_tables.len())?;
            pub_tables.extend_from_slice(&consts);
            off
        };
        out.push(CompactEndpointField {
            col_idx: offset(table)?,
            const_offset,
        });
    }
    Ok(out)
}

impl CompactPortFamilyImage {
    /// Validates queued `PortCarrier` members (group key, relation order, sender placement,
    /// geometry identity, and degrees) and lowers their `SymbolicPortSpec` into compact
    /// device tables for authoritative record occupancy `live`.
    pub fn lower(
        queued: &[Box<dyn HostedProver>],
        group: &Group,
        expected_relations: &[RecordRelation],
        expected_family: &PortFamily,
        live: usize,
    ) -> Result<Self, HostedRecordError> {
        let invalid = || HostedRecordError::Shape("compact port family lowering mismatch");
        if queued.is_empty()
            || queued.len() != group.degrees.len()
            || queued.len() != expected_relations.len()
            || queued.len() > COMPACT_MAX_FUSED_MEMBERS
            || group.sender != 0
        {
            return Err(invalid());
        }
        let first = queued.first().ok_or_else(invalid)?;
        let group_key = first.serial_group().ok_or_else(invalid)?;
        let mut specs = Vec::with_capacity(queued.len());
        let mut send_spec: Option<PortSendSpec<'_>> = None;
        for (i, ((member, degrees), &expected_rel)) in queued
            .iter()
            .zip(&group.degrees)
            .zip(expected_relations)
            .enumerate()
        {
            if member.serial_group() != Some(group_key) || member.degrees() != degrees.as_slice() {
                return Err(HostedRecordError::Shape(
                    "port member serial group or degrees mismatch",
                ));
            }
            let Some(HostedDeviceSpec::PortCarrier(carrier)) = member.device_spec() else {
                return Err(HostedRecordError::Unsupported);
            };
            if carrier.relation != expected_rel {
                return Err(HostedRecordError::Shape(
                    "port member relation order disagrees with plan",
                ));
            }
            if carrier.send.is_some() != (i == 0) {
                return Err(HostedRecordError::Shape(
                    "port sender PortSendSpec must appear on member 0 only",
                ));
            }
            let sym = carrier.symbolic.ok_or(HostedRecordError::Unsupported)?;
            if sym.identity != group_key || sym.member != i {
                return Err(HostedRecordError::Shape(
                    "symbolic port member identity or index mismatch",
                ));
            }
            if let Some(send) = carrier.send {
                if send.family != expected_family {
                    return Err(HostedRecordError::Shape(
                        "port sender family disagrees with plan geometry",
                    ));
                }
                send_spec = Some(send);
            }
            specs.push(sym);
        }
        let send = send_spec.ok_or_else(invalid)?;
        let initial_claims: Vec<F128> = queued.iter().map(|m| m.input_claim()).collect();
        Self::lower_symbolic(
            &specs,
            &send,
            &group.degrees,
            &initial_claims,
            group.fields,
            live,
        )
    }

    /// Lowers validated `SymbolicPortSpec` slices and `PortSendSpec` into compact device tables.
    pub fn lower_symbolic(
        specs: &[SymbolicPortSpec<'_>],
        send: &PortSendSpec<'_>,
        degrees: &[Vec<usize>],
        initial_claims: &[F128],
        expected_fields: usize,
        live: usize,
    ) -> Result<Self, HostedRecordError> {
        let invalid = || HostedRecordError::Shape("invalid symbolic port specification");
        if specs.is_empty()
            || specs.len() != degrees.len()
            || specs.len() != initial_claims.len()
            || specs.len() > COMPACT_MAX_FUSED_MEMBERS
        {
            return Err(invalid());
        }
        let first = specs[0];
        let nu = first.lanes;
        let m = first.records;
        let fam_rounds = nu + m;
        if nu > COMPACT_MAX_LANE_BITS || m > COMPACT_MAX_RECORD_BITS || first.offset != 0 {
            return Err(invalid());
        }
        let max_cube = 1usize.checked_shl(m as u32).ok_or_else(invalid)?;
        if nu != send.family.lane_bits() || m != send.family.records {
            return Err(invalid());
        }
        if let Selector::Tiles(tiles) = &send.family.selector {
            if tiles.live() != live as u64 {
                return Err(HostedRecordError::Shape(
                    "Tile column live count disagrees with authoritative source",
                ));
            }
        }
        if live > max_cube {
            return Err(HostedRecordError::Shape(
                "live record count exceeds record cube",
            ));
        }
        let ports = send.family.lowering.ports();
        if ports == 0 || ports > COMPACT_MAX_PORTS {
            return Err(invalid());
        }
        if send.opened != first.opened || send.tables.len() > first.tables.len() {
            return Err(HostedRecordError::Shape(
                "symbolic tables disagree with PortSendSpec",
            ));
        }
        for (i, (&sym, deg)) in specs.iter().zip(degrees).enumerate() {
            if sym.identity != first.identity
                || sym.member != i
                || sym.lanes != nu
                || sym.records != m
                || sym.offset + deg.len() != fam_rounds
                || sym.tables.len() != first.tables.len()
                || sym.nodes.len() != first.nodes.len()
            {
                return Err(HostedRecordError::Shape(
                    "sibling symbolic port specs disagree",
                ));
            }
        }

        let mut pub_tables: Vec<F128> = Vec::new();
        let mut meta = Meta::default();

        // 1. Word nibble LUT (256 F128s) if any Word column exists.
        let has_word = first
            .tables
            .iter()
            .any(|t| matches!(t.factor, SymbolicPortFactor::Word { .. }));
        let word_lut_offset = if has_word {
            let off = offset(pub_tables.len())?;
            pub_tables.extend_from_slice(&build_nibble_lut(&send.points.r_bit)?);
            off
        } else {
            COMPACT_NONE
        };

        // 2. Deduplicate SplitEq record points and build suffix pyramids in `pub_tables`.
        struct SplitEqEntry {
            point: Vec<F128>,
            u_point_offset: u32,
            lo_pyr_offset: u32,
            hi_pyr_offset: u32,
        }
        let mut split_eqs: Vec<SplitEqEntry> = Vec::new();
        for table in first.tables {
            if let SymbolicPortFactor::SplitEq { record_point, .. } = &table.factor {
                if m == 0 || record_point.len() != m {
                    return Err(HostedRecordError::Shape(
                        "SplitEq record point disagrees with family records",
                    ));
                }
                if !split_eqs.iter().any(|e| e.point == *record_point) {
                    if split_eqs.len() >= 256 {
                        return Err(HostedRecordError::Shape("too many SplitEq points"));
                    }
                    let u_point_offset = offset(pub_tables.len())?;
                    pub_tables.extend_from_slice(record_point);
                    let half = m / 2;
                    let lo_pyr_offset = offset(pub_tables.len())?;
                    build_suffix_pyramid(&record_point[..half], &mut pub_tables);
                    let hi_pyr_offset = offset(pub_tables.len())?;
                    build_suffix_pyramid(&record_point[half..], &mut pub_tables);
                    split_eqs.push(SplitEqEntry {
                        point: record_point.clone(),
                        u_point_offset,
                        lo_pyr_offset,
                        hi_pyr_offset,
                    });
                }
            }
        }

        // 3. Initialize `fold_state` header `[0..39 + num_split_eq]`.
        let mut fold_state = vec![ZERO; COMPACT_STATE_SPLIT_EQ_OFFSET as usize + split_eqs.len()];
        fold_state[COMPACT_STATE_EQ_LANE_OFFSET as usize] = F128::one();
        fold_state[COMPACT_STATE_TILE_B_OFFSET as usize] =
            if live > 0 { F128::one() } else { ZERO };
        fold_state[COMPACT_STATE_TILE_META_OFFSET as usize] = F128::from_raw(live as u128);
        for s in 0..split_eqs.len() {
            fold_state[COMPACT_STATE_SPLIT_EQ_OFFSET as usize + s] = F128::one();
        }

        // 4. Lower all logical tables into `CompactColDesc`, auxiliary `ConstLane` mask
        //    columns for masked `SplitEq`, `CompactMultiChunk` arrays, and `CompactFoldJob`s.
        let base_cols = first.tables.len();
        let mut cols: Vec<CompactColDesc> = Vec::with_capacity(base_cols + 4);
        let mut aux_mask_cols: Vec<CompactColDesc> = Vec::new();
        let mut fold_jobs: Vec<CompactFoldJob> = Vec::new();
        let mut witness_cols: Vec<u32> = Vec::new();
        let mut pushed_cols: Vec<u32> = Vec::new();
        let mut all_pushed_full_lane = true;
        let mut has_tile = false;
        let mut joint = false;
        let mut trace = false;
        let scalar = send.family.lowering.straddle_family();
        let mut col_varies: Vec<u64> = Vec::with_capacity(base_cols);

        for (col_idx, table) in first.tables.iter().enumerate() {
            if table.lane_start > table.lane_end || table.lane_end > nu {
                return Err(HostedRecordError::Shape(
                    "symbolic port table lane window out of bounds",
                ));
            }
            let ls = table.lane_start as u8;
            let le = table.lane_end as u8;
            let w_lo = table.lane_end - table.lane_start;
            let local_lanes = 1usize << w_lo;
            col_varies.push(table_varies_mask(table, nu, m));

            let desc = match &table.factor {
                SymbolicPortFactor::ConstOne => CompactColDesc {
                    kind: CompactFactorClass::ConstOne as u32,
                    lane_window: 0,
                    bank_col: COMPACT_NONE,
                    data_offset: 0,
                    aux1: 0,
                    aux2: 0,
                    aux3: 0,
                    reserved: 0,
                },
                SymbolicPortFactor::ConstLane { values } => {
                    if values.len() != local_lanes {
                        return Err(HostedRecordError::Shape("ConstLane length mismatch"));
                    }
                    let state_off = offset(fold_state.len())?;
                    fold_state.extend_from_slice(values);
                    if w_lo > 0 {
                        fold_jobs.push(CompactFoldJob {
                            state_offset: state_off,
                            radix: 1,
                            lane_start: u32::from(ls),
                            lane_end: u32::from(le),
                        });
                    }
                    CompactColDesc {
                        kind: CompactFactorClass::ConstLane as u32,
                        lane_window: CompactColDesc::pack_lane_window(ls, le, 0),
                        bank_col: COMPACT_NONE,
                        data_offset: state_off,
                        aux1: 0,
                        aux2: 0,
                        aux3: 0,
                        reserved: 0,
                    }
                }
                SymbolicPortFactor::SplitEq {
                    record_point,
                    lane_weights,
                } => {
                    let split_id = split_eqs
                        .iter()
                        .position(|e| e.point == *record_point)
                        .ok_or_else(invalid)?;
                    let entry = &split_eqs[split_id];
                    let half = (m / 2) as u16;
                    let mask_col_idx = if let Some(weights) = lane_weights {
                        if weights.len() != local_lanes {
                            return Err(HostedRecordError::Shape(
                                "SplitEq lane_weights length mismatch",
                            ));
                        }
                        let state_off = offset(fold_state.len())?;
                        fold_state.extend_from_slice(weights);
                        if w_lo > 0 {
                            fold_jobs.push(CompactFoldJob {
                                state_offset: state_off,
                                radix: 1,
                                lane_start: u32::from(ls),
                                lane_end: u32::from(le),
                            });
                        }
                        let aux_idx = offset(base_cols + aux_mask_cols.len())?;
                        aux_mask_cols.push(CompactColDesc {
                            kind: CompactFactorClass::ConstLane as u32,
                            lane_window: CompactColDesc::pack_lane_window(ls, le, 0),
                            bank_col: COMPACT_NONE,
                            data_offset: state_off,
                            aux1: 0,
                            aux2: 0,
                            aux3: 0,
                            reserved: 0,
                        });
                        aux_idx
                    } else {
                        COMPACT_NONE
                    };
                    let u_point_tag = entry
                        .u_point_offset
                        .checked_add(1)
                        .ok_or(HostedRecordError::Shape("port metadata offset exceeds u32"))?;
                    CompactColDesc {
                        kind: CompactFactorClass::SplitEq as u32,
                        lane_window: CompactColDesc::pack_lane_window(
                            ls,
                            le,
                            (split_id as u16) | (half << 8),
                        ),
                        bank_col: COMPACT_NONE,
                        data_offset: u_point_tag,
                        aux1: entry.lo_pyr_offset,
                        aux2: entry.hi_pyr_offset,
                        aux3: mask_col_idx,
                        reserved: 0,
                    }
                }
                SymbolicPortFactor::JointTile { .. } | SymbolicPortFactor::TraceWeight { .. } => {
                    let seen = if matches!(table.factor, SymbolicPortFactor::JointTile { .. }) {
                        &mut joint
                    } else {
                        &mut trace
                    };
                    if *seen || ls != 0 || le != 0 || table.slots != 0 || table.records != (m != 0)
                    {
                        return Err(invalid());
                    }
                    let desc = rank_column(
                        &table.factor,
                        send,
                        live,
                        offset(witness_cols.len())?,
                        |pt| {
                            split_eqs
                                .iter()
                                .find(|e| e.point == pt)
                                .map(|e| (e.lo_pyr_offset, e.hi_pyr_offset))
                        },
                        &mut meta,
                        &mut pub_tables,
                    )?;
                    witness_cols.push(offset(col_idx)?);
                    *seen = true;
                    desc
                }
                SymbolicPortFactor::Tile {
                    live: tile_live, ..
                } => {
                    if ls != 0 || le != 0 || *tile_live != live {
                        return Err(invalid());
                    }
                    has_tile = true;
                    CompactColDesc {
                        kind: CompactFactorClass::Tile as u32,
                        lane_window: 0,
                        bank_col: COMPACT_NONE,
                        data_offset: 0,
                        aux1: 0,
                        aux2: 0,
                        aux3: 0,
                        reserved: 0,
                    }
                }
                SymbolicPortFactor::Pushed { port, view } => {
                    if table.slots != nu
                        || *port >= ports
                        || (scalar.is_some()
                            && (*view != PortView::In || ls != 0 || local_lanes != WORDS))
                    {
                        return Err(HostedRecordError::Shape(
                            "Pushed column slots or port out of bounds",
                        ));
                    }
                    let is_output: u16 = match view {
                        PortView::In => 0,
                        PortView::Out => 1,
                    };
                    if ls != 0 || usize::from(le) != nu {
                        all_pushed_full_lane = false;
                    }
                    let bank_col = offset(pushed_cols.len())?;
                    pushed_cols.push(offset(col_idx)?);
                    CompactColDesc {
                        kind: CompactFactorClass::Pushed as u32,
                        lane_window: CompactColDesc::pack_lane_window(
                            ls,
                            le,
                            (*port as u16) | (is_output << 8),
                        ),
                        bank_col,
                        data_offset: 0,
                        aux1: 0,
                        aux2: 0,
                        aux3: 0,
                        reserved: 0,
                    }
                }
                SymbolicPortFactor::DictPtr {
                    pointer,
                    shift,
                    mask,
                    radix,
                    dict,
                    ..
                } => {
                    if *radix == 0
                        || *radix > COMPACT_MAX_CHUNK_RADIX
                        || *mask != radix - 1
                        || *shift > usize::from(u8::MAX)
                        || dict.len() != radix * local_lanes
                    {
                        return Err(HostedRecordError::Shape("invalid DictPtr chunk parameters"));
                    }
                    let ptr_kind = encode_pointer(*pointer, ports)?;
                    let bank_col = offset(witness_cols.len())?;
                    witness_cols.push(offset(col_idx)?);
                    let data_offset = if w_lo == 0 {
                        let off = offset(pub_tables.len())?;
                        pub_tables.extend_from_slice(dict);
                        off
                    } else {
                        let off = offset(fold_state.len())?;
                        fold_state.extend_from_slice(dict);
                        fold_jobs.push(CompactFoldJob {
                            state_offset: off,
                            radix: *radix as u32,
                            lane_start: u32::from(ls),
                            lane_end: u32::from(le),
                        });
                        off
                    };
                    CompactColDesc {
                        kind: CompactFactorClass::DictPtr as u32,
                        lane_window: CompactColDesc::pack_lane_window(
                            ls,
                            le,
                            u16::from(ptr_kind) | ((*shift as u16) << 8),
                        ),
                        bank_col,
                        data_offset,
                        aux1: *mask as u32,
                        aux2: *radix as u32,
                        aux3: 0,
                        reserved: 0,
                    }
                }
                SymbolicPortFactor::MultiPtr {
                    pointer, chunks, ..
                } => {
                    if chunks.len() < 2 || chunks.len() > COMPACT_MAX_CHUNKS {
                        return Err(HostedRecordError::Shape("invalid MultiPtr chunk count"));
                    }
                    let ptr_kind = encode_pointer(*pointer, ports)?;
                    let bank_col = offset(witness_cols.len())?;
                    witness_cols.push(offset(col_idx)?);
                    let chunks_at = meta.at()?;
                    let mut static_tail = ZERO;
                    for chunk in chunks {
                        if chunk.radix == 0
                            || chunk.radix > COMPACT_MAX_CHUNK_RADIX
                            || chunk.mask != chunk.radix - 1
                            || chunk.shift > usize::from(u8::MAX)
                            || chunk.dict.len() != chunk.radix * local_lanes
                        {
                            return Err(HostedRecordError::Shape(
                                "invalid MultiPtr chunk parameters",
                            ));
                        }
                        let (in_state, dict_off) = if w_lo == 0 {
                            static_tail += chunk.dict[0];
                            let off = offset(pub_tables.len())?;
                            pub_tables.extend_from_slice(&chunk.dict);
                            (false, off)
                        } else {
                            let off = offset(fold_state.len())?;
                            fold_state.extend_from_slice(&chunk.dict);
                            fold_jobs.push(CompactFoldJob {
                                state_offset: off,
                                radix: chunk.radix as u32,
                                lane_start: u32::from(ls),
                                lane_end: u32::from(le),
                            });
                            (true, off)
                        };
                        let encoded = CompactMultiChunk::new(
                            chunk.shift as u8,
                            chunk.mask as u8,
                            in_state,
                            dict_off,
                        );
                        meta.extend(encoded.to_words());
                    }
                    let tail_off = if w_lo == 0 {
                        let off = offset(pub_tables.len())?;
                        pub_tables.push(static_tail);
                        off
                    } else {
                        COMPACT_NONE
                    };
                    CompactColDesc {
                        kind: CompactFactorClass::MultiPtr as u32,
                        lane_window: CompactColDesc::pack_lane_window(
                            ls,
                            le,
                            u16::from(ptr_kind) | ((chunks.len() as u16) << 8),
                        ),
                        bank_col,
                        data_offset: chunks_at,
                        aux1: tail_off,
                        aux2: 0,
                        aux3: 0,
                        reserved: 0,
                    }
                }
                SymbolicPortFactor::Flag { flavour } => {
                    if ls != 0 || le != 0 || *flavour > usize::from(u16::MAX) {
                        return Err(HostedRecordError::Shape("invalid Flag column"));
                    }
                    let bank_col = offset(witness_cols.len())?;
                    witness_cols.push(offset(col_idx)?);
                    CompactColDesc {
                        kind: CompactFactorClass::Flag as u32,
                        lane_window: CompactColDesc::pack_lane_window(0, 0, *flavour as u16),
                        bank_col,
                        data_offset: 0,
                        aux1: 0,
                        aux2: 0,
                        aux3: 0,
                        reserved: 0,
                    }
                }
                SymbolicPortFactor::Word { form } => {
                    if form.first > usize::from(u8::MAX) {
                        return Err(HostedRecordError::Shape("Word form first exceeds u8"));
                    }
                    let (wkind, aux1) = match form.source {
                        WordSource::Increment(port) => {
                            if scalar.is_some() || port >= ports {
                                return Err(HostedRecordError::Shape(
                                    "Word Increment port out of bounds",
                                ));
                            }
                            (CompactWordKind::Increment, offset(form.words)?)
                        }
                        WordSource::Delta(0)
                            if scalar == Some(StraddleFamily::StraddleStore)
                                && form.first == 0
                                && form.words == WORDS
                                && ls == 0
                                && local_lanes == WORDS =>
                        {
                            (CompactWordKind::Delta, offset(WORDS)?)
                        }
                        WordSource::Delta(_) => return Err(HostedRecordError::Unsupported),
                    };
                    let bank_col = offset(witness_cols.len())?;
                    witness_cols.push(offset(col_idx)?);
                    CompactColDesc {
                        kind: CompactFactorClass::Word as u32,
                        lane_window: CompactColDesc::pack_lane_window(
                            ls,
                            le,
                            (wkind as u16) | ((form.first as u16) << 8),
                        ),
                        bank_col,
                        data_offset: 0,
                        aux1,
                        aux2: 0,
                        aux3: 0,
                        reserved: 0,
                    }
                }
            };
            cols.push(desc);
        }
        if joint != scalar.is_some()
            || trace != scalar.is_some()
            || (scalar.is_some() && pushed_cols.len() != 1)
            || (scalar == Some(StraddleFamily::StraddleStore) && !has_word)
        {
            return Err(invalid());
        }
        cols.extend(aux_mask_cols);

        // 5. Serialize column descriptors, lists, fold jobs, SplitEq descs, endpoint fields.
        let cols_at = meta.at()?;
        for col in &cols {
            meta.extend(col.to_words());
        }
        let witness_cols_at = meta.at()?;
        meta.extend(witness_cols.iter().copied());
        let pushed_cols_at = meta.at()?;
        meta.extend(pushed_cols.iter().copied());
        let fold_jobs_at = meta.at()?;
        for job in &fold_jobs {
            meta.extend(job.to_words());
        }
        let split_eq_at = meta.at()?;
        for entry in &split_eqs {
            let desc = CompactSplitEqDesc {
                u_point_offset: entry.u_point_offset,
                reserved: 0,
            };
            meta.extend(desc.to_words());
        }

        let endpoint_fields = lower_sender_fields(send, nu, base_cols, &mut pub_tables)?;
        if endpoint_fields.len() != expected_fields {
            return Err(HostedRecordError::Shape(
                "port sender field count disagrees with group",
            ));
        }
        let fields_at = meta.at()?;
        for field in &endpoint_fields {
            meta.extend(field.to_words());
        }

        // 6. Check per-round degrees and compile register-bounded bytecode DAG per member.
        let mut members = Vec::with_capacity(specs.len());
        let mut peak_slots = 0usize;
        let mut total_products = 0usize;
        for (sym, deg) in specs.iter().zip(degrees) {
            let round_widths =
                check_symbolic_dag_degrees(sym.nodes, sym.terms, &col_varies, sym.offset, deg)?;
            let schedule =
                schedule_member_dag(sym.nodes, sym.terms, sym.tables, &mut meta, &mut pub_tables)?;
            peak_slots = peak_slots.max(schedule.peak_slots);
            total_products = total_products.saturating_add(schedule.product_count);
            members.push(CompactPortMemberImage {
                offset: sym.offset,
                rounds: deg.len(),
                degrees: deg.clone(),
                round_widths,
                schedule,
            });
        }

        // 7. Emit per-family-round active `CompactMemberProg` arrays.
        let col_is_lane_dep = |col_idx: usize, r: usize| -> bool {
            let Some(col) = cols.get(col_idx) else {
                return true;
            };
            let kind = col.kind;
            if kind == CompactFactorClass::ConstOne as u32
                || kind == CompactFactorClass::Tile as u32
                || kind == CompactFactorClass::Flag as u32
                || kind == CompactFactorClass::RankWeight as u32
            {
                return false;
            }
            if kind == CompactFactorClass::SplitEq as u32 {
                if col.aux3 == COMPACT_NONE {
                    return false;
                }
                let Some(mcol) = cols.get(col.aux3 as usize) else {
                    return false;
                };
                let mls = mcol.lane_window & 0xff;
                let mle = (mcol.lane_window >> 8) & 0xff;
                return mle > mls && (r as u32) < mle;
            }
            let ls = col.lane_window & 0xff;
            let le = (col.lane_window >> 8) & 0xff;
            le > ls && (r as u32) < le
        };
        let member_col_bits: Vec<[u64; REMAP_WORDS]> = members
            .iter()
            .map(|m_img| {
                let mut bits = [0u64; REMAP_WORDS];
                let mut touch = |col: u32| {
                    if (col as usize) < COMPACT_REMAP_COLS {
                        bits[(col >> 6) as usize] |= 1u64 << (col & 0x3f);
                    }
                };
                let base = m_img.schedule.ops_at as usize;
                for pc in 0..m_img.schedule.num_ops as usize {
                    let w0 = meta.words[base + 2 * pc];
                    let imm = meta.words[base + 2 * pc + 1];
                    let op = w0 & 0xff;
                    if op == CompactOpcode::LoadCol as u32
                        || op == CompactOpcode::AddCol as u32
                        || op == CompactOpcode::MulCol as u32
                        || op == CompactOpcode::SkipIfColZero as u32
                    {
                        touch(imm);
                    } else if op == CompactOpcode::GroupFlagsPrefix as u32 {
                        let count = (w0 >> 24) & 0xff;
                        let pay = imm as usize;
                        let eq_col = meta.words[pay];
                        if eq_col != COMPACT_NONE {
                            touch(eq_col);
                        }
                        for i in 0..count as usize {
                            touch(meta.words[pay + 2 + i]);
                        }
                    }
                }
                bits
            })
            .collect();
        // Reconstructing p(1) = claim ^ p(0) relies on the caller's initial claims; evaluate
        // x = 1 directly when all initial claims are zero.
        let use_skip_one = initial_claims.iter().any(|c| !c.is_zero());
        let mut round_members = Vec::with_capacity(fam_rounds);
        for r in 0..fam_rounds {
            let members_at = meta.at()?;
            let mut active_slot = vec![None; members.len()];
            let mut active_mi = 0usize;
            let mut max_width = 0u32;
            let mut max_slots = 0usize;
            let mut round_bits = [0u64; REMAP_WORDS];
            for (member_idx, m_img) in members.iter().enumerate() {
                let Some(local) = r.checked_sub(m_img.offset) else {
                    continue;
                };
                if local >= m_img.rounds {
                    continue;
                }
                let width = m_img.round_widths[local];
                max_width = max_width.max(width);
                max_slots = max_slots.max(m_img.schedule.peak_slots);
                for (dst, &src) in round_bits.iter_mut().zip(&member_col_bits[member_idx]) {
                    *dst |= src;
                }
                meta.extend(m_img.schedule.program(width).to_words());
                active_slot[member_idx] = Some((active_mi, width));
                active_mi += 1;
            }
            if active_mi == 0 || max_width == 0 {
                return Err(HostedRecordError::Shape(
                    "port family round has no active members",
                ));
            }
            let eval_max_width = compact_eval_width(max_width, use_skip_one);
            let is_lane_tile = r < nu
                && active_mi <= COMPACT_LANE_MEMBERS
                && eval_max_width as usize <= COMPACT_LANE_SAMPLES;
            let active_cols: u32 = round_bits.iter().map(|bits| bits.count_ones()).sum();
            let packed_cols = if is_lane_tile && active_cols <= COMPACT_ACTIVE_COLS_MASK {
                let mut vary_cols = 0u32;
                let mut lane_dep_cols = 0u32;
                for (word_idx, &word) in round_bits.iter().enumerate() {
                    let mut mask = word;
                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let col_idx = (word_idx << 6) + bit;
                        if col_is_lane_dep(col_idx, r) {
                            lane_dep_cols += 1;
                            if col_varies
                                .get(col_idx)
                                .is_some_and(|&v| ((v >> r) & 1) != 0)
                            {
                                vary_cols += 1;
                            }
                        }
                    }
                }
                let vary_enc = (vary_cols + 1).min(COMPACT_ACTIVE_COLS_MASK);
                let lane_dep_enc = (lane_dep_cols + 1).min(COMPACT_ACTIVE_COLS_MASK);
                active_cols
                    | (vary_enc << COMPACT_VARY_COLS_SHIFT)
                    | (lane_dep_enc << COMPACT_LANE_DEP_COLS_SHIFT)
            } else {
                active_cols.min(COMPACT_ACTIVE_COLS_MASK)
            };
            let max_active_cols = if use_skip_one {
                packed_cols | COMPACT_FLAG_SKIP_SAMPLE_ONE
            } else {
                packed_cols
            };
            round_members.push(CompactRoundMembers {
                members_at,
                num_members: offset(active_mi)?,
                max_width,
                max_slots: offset(max_slots)?,
                max_active_cols,
                active_slot,
            });
        }

        // 8. Append per-member running claim polynomial slots (`PORT_STRIDE` F128s each)
        //    to `fold_state`, initialized with each member's unscaled input claim at index 0.
        let claim_poly_offset = offset(fold_state.len())?;
        fold_state.resize(fold_state.len() + members.len() * PORT_STRIDE, ZERO);
        for (mi, &claim) in initial_claims.iter().enumerate() {
            fold_state[claim_poly_offset as usize + mi * PORT_STRIDE] = claim;
        }

        if pub_tables.is_empty() {
            pub_tables.push(ZERO);
        }
        check_span(meta.words.len(), 0)?;
        let _ = offset(pub_tables.len())?;
        let _ = offset(fold_state.len())?;

        Ok(Self {
            pub_tables,
            fold_state,
            meta: meta.fields(),
            lane_bits: nu,
            record_bits: m,
            fam_rounds,
            live,
            cols_at,
            num_cols: offset(cols.len())?,
            witness_cols_at,
            num_witness_cols: offset(witness_cols.len())?,
            pushed_cols_at,
            num_pushed_cols: offset(pushed_cols.len())?,
            all_pushed_full_lane,
            fold_jobs_at,
            fold_job_count: offset(fold_jobs.len())?,
            split_eq_at,
            split_eq_count: offset(split_eqs.len())?,
            has_tile: u32::from(has_tile),
            fields_at,
            num_fields: offset(endpoint_fields.len())?,
            word_lut_offset,
            claim_poly_offset,
            members,
            round_members,
            peak_slots,
            total_products,
            replay: send.replay.cloned(),
        })
    }
}

fn encode_pointer(pointer: Pointer, ports: usize) -> Result<u8, HostedRecordError> {
    match pointer {
        Pointer::Cycle => Ok(0),
        Pointer::Base(port) => {
            if port >= ports {
                return Err(HostedRecordError::Shape("pointer base port out of bounds"));
            }
            Ok((port + 1) as u8)
        }
    }
}
