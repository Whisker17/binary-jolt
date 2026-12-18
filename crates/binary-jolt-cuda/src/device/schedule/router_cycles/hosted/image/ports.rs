//! Degree-2 quadratic straddle and port cycle links sharing the factored
//! split-equality weight representation in `router_cycles/hosted.cuh`.

use binary_jolt_arith::straddle::{kind_code, Family};
use binary_jolt_arith::{
    BitLinearMap, BytecodeRow, Chunk, Configuration, Layout, LOG_T_MAX, SHEET_COLUMNS,
};
use binary_jolt_kernels::router::cycle::CycleSupport;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::bitz::bridge::sources::{Fetched, NativeKind};
use binary_jolt_prover::stages::hosted::device::LinkGroup;
use binary_jolt_verifier::claims::router_cycle::ports::{
    ClassLink, ClassLinkDraw, FlagLink, FlagLinkDraw, LinkOutput, LinkSource, LinkTerm,
    PortRegister,
};
use binary_jolt_verifier::stages::router::cycles::straddle::LinkDraws;
use jolt_field::{One, Zero, F128};
use rayon::prelude::*;
use std::borrow::Cow;

use super::super::{
    equality, equality_fields, packed, shape_error, Geometry, HostedCyclesCapacity,
    HostedCyclesProgram, Relation,
};
use super::{
    bucket_count, bucket_fields, buckets, descriptor, narrow, Builder, CycleList, Source, BUCKETED,
    CONST_ONE, EMBED, LANES, LIFT, META_FIELDS, SOURCE_ENDPOINT, STRADDLE_ADDRESS, STRADDLE_CODE,
    UNIT_WEIGHTS,
};
use crate::device::schedule::ScheduleError;

const PER_FIELD: usize = 64;
const MAX_FLAVOURS: usize = 4;
const PARALLEL_ENTRIES: usize = 4096;

fn factored_record_fields(
    log_t: usize,
    records: usize,
    flavours: usize,
    columns: usize,
    wire_fields: usize,
    extra_fields: usize,
) -> Result<HostedCyclesCapacity, ScheduleError> {
    if !(1..=LOG_T_MAX as usize).contains(&log_t)
        || !records.is_power_of_two()
        || records > 1 << log_t
        || !(1..=MAX_FLAVOURS).contains(&flavours)
        || columns == 0
        || wire_fields == 0
    {
        return Err(shape_error());
    }
    let bucket_fields = bucket_fields(1 << log_t, records);
    let weight_descriptors = columns + flavours;
    let factored_fields = META_FIELDS
        + 8 * 256
        + records.div_ceil(LANES)
        + bucket_fields
        + records.div_ceil(PER_FIELD)
        + equality_fields(records.ilog2() as usize)
        + weight_descriptors * (1 + flavours)
        + 2 * columns
        + wire_fields
        + extra_fields;
    let per_sparse_support = records.div_ceil(LANES) + bucket_fields;
    let grouped_sparse_fields = META_FIELDS
        + 8 * 256
        + extra_fields
        + columns
            .checked_mul(records + per_sparse_support)
            .ok_or_else(shape_error)?
        + (flavours + 1)
            .checked_mul(per_sparse_support)
            .ok_or_else(shape_error)?
        + 2 * records
        + 2 * columns
        + wire_fields;
    let input_fields = factored_fields.max(grouped_sparse_fields);
    let _ = narrow(input_fields)?;
    Ok(HostedCyclesCapacity {
        columns,
        input_fields,
        wire_fields,
        resident_wire_fields: 0,
    })
}

fn validate_calls(
    calls: &[(usize, u8)],
    cycles: usize,
    records: usize,
    flavours: usize,
) -> Result<(), ScheduleError> {
    if calls.len() > records
        || calls
            .par_iter()
            .any(|&(cycle, flavour)| cycle >= cycles || usize::from(flavour) >= flavours)
        || calls.par_windows(2).any(|pair| pair[0].0 >= pair[1].0)
    {
        return Err(shape_error());
    }
    Ok(())
}

/// Packs sorted `(cycle, flavour)` records and the split equality table of
/// `point` into `image`, returning `(indices_offset, flags, meta_field)`.
fn pack_factored_records(
    image: &mut Builder<'_>,
    cycles: usize,
    point: &[F128],
    calls: &[(usize, u8)],
) -> Result<(u32, u32, F128), ScheduleError> {
    let pack = |width: usize, bits: usize, value: fn((usize, u8)) -> u128| {
        let fields: Vec<_> = calls
            .par_chunks(width)
            .map(|chunk| {
                F128::from_raw(
                    chunk
                        .iter()
                        .enumerate()
                        .fold(0, |acc, (i, &entry)| acc | value(entry) << (bits * i)),
                )
            })
            .collect();
        Source::Fields(fields.into())
    };
    let indices = narrow(image.push(pack(LANES, 32, |(cycle, _)| cycle as u128)))?;
    let offsets = buckets(bucket_count(cycles, calls.len()), |first| {
        calls.partition_point(|&(cycle, _)| cycle < first)
    });
    let flags = if offsets.is_empty() { 0 } else { BUCKETED };
    let _ = image.push(Source::Fields(offsets.into()));
    let flavours = narrow(image.push(pack(PER_FIELD, 2, |(_, f)| u128::from(f))))?;
    let low = point.len() / 2;
    let eq = image.push(Source::Fields(equality(&point[..low]).into()));
    let _ = image.push(Source::Fields(equality(&point[low..]).into()));
    let meta = packed(low as u64 | (u64::from(flavours) << 32), eq as u64);
    Ok((indices, flags, meta))
}

fn push_factored_weight(
    image: &mut Builder<'_>,
    calls_len: usize,
    indices: u32,
    flags: u32,
    meta: F128,
    coeffs: &[F128],
) -> Result<F128, ScheduleError> {
    let mut fields = Vec::with_capacity(1 + coeffs.len());
    fields.push(meta);
    fields.extend_from_slice(coeffs);
    let at = image.push(Source::Fields(fields.into()));
    Builder::weighted(calls_len, indices, at, flags)
}

impl HostedCyclesProgram<'_> {
    pub(crate) fn straddle_codes(
        configuration: Configuration,
        bytecode: &[BytecodeRow],
    ) -> Vec<F128> {
        bytecode
            .chunks(16)
            .map(|chunk| {
                let mut raw = [0_u8; 16];
                for (byte, row) in raw.iter_mut().zip(chunk) {
                    *byte = row
                        .variant
                        .and_then(|variant| variant.line_for(configuration).access)
                        .and_then(|access| access.kind)
                        .and_then(kind_code)
                        .unwrap_or(0);
                }
                F128::from_raw(u128::from_le_bytes(raw))
            })
            .collect()
    }
}

fn pack_straddle_codes<'a>(
    image: &mut Builder<'a>,
    configuration: Configuration,
    bytecode: &[BytecodeRow],
    prepared: Option<&'a [F128]>,
) -> F128 {
    let fields = match prepared {
        Some(fields) => Cow::Borrowed(fields),
        None => Cow::Owned(HostedCyclesProgram::straddle_codes(configuration, bytecode)),
    };
    let offset = image.push(Source::Fields(fields)) as u64;
    descriptor(STRADDLE_CODE, 0, offset)
}

fn pack_chunk(image: &mut Builder<'_>, chunk: Chunk) -> Result<u32, ScheduleError> {
    let bits = u32::from(chunk.bits());
    let start = usize::from(chunk.start());
    let indicators = chunk.indicators();
    if bits == 0 || bits > 6 || (start % SHEET_COLUMNS) + indicators > SHEET_COLUMNS {
        return Err(shape_error());
    }
    image.sheets = image
        .sheets
        .max((start + indicators - 1) / SHEET_COLUMNS + 1);
    Ok(u32::from(chunk.start()) | (bits << 16))
}

fn pack_straddle_address(image: &mut Builder<'_>, layout: &Layout) -> Result<F128, ScheduleError> {
    let [pos, _] = layout.pos_ra();
    if pos.bits() != 3 {
        return Err(shape_error());
    }
    let ram = layout.ram_ra();
    let mut words = Vec::with_capacity(2 + ram.len());
    words.push(pack_chunk(image, pos)?);
    words.push(narrow(ram.len())?);
    for &chunk in ram {
        words.push(pack_chunk(image, chunk)?);
    }
    let fields: Vec<F128> = words
        .chunks(4)
        .map(|chunk| {
            let mut raw = 0_u128;
            for (i, &w) in chunk.iter().enumerate() {
                raw |= u128::from(w) << (32 * i);
            }
            F128::from_raw(raw)
        })
        .collect();
    let offset = image.push(Source::Fields(fields.into())) as u64;
    Ok(descriptor(STRADDLE_ADDRESS | LIFT, 0, offset))
}

fn link_source_descriptor(
    image: &mut Builder<'_>,
    source: Option<LinkSource>,
    straddle_cells: Option<(F128, F128)>,
) -> Result<F128, ScheduleError> {
    match source {
        None => Ok(descriptor(CONST_ONE | EMBED, 0, 0)),
        Some(LinkSource::Register(PortRegister::Rs1)) => {
            image.native(NativeKind::Word(TraceLayout::rs1_value()), LIFT)
        }
        Some(LinkSource::Register(PortRegister::Rs2)) => {
            image.native(NativeKind::Word(TraceLayout::rs2_value()), LIFT)
        }
        Some(LinkSource::Register(PortRegister::RdPre)) => {
            image.native(NativeKind::Word(TraceLayout::rd_pre_value()), LIFT)
        }
        Some(LinkSource::Inc) => image.native(NativeKind::Word(TraceLayout::inc_word()), LIFT),
        Some(LinkSource::Advice) => image.native(NativeKind::Fetched(Fetched::Advice), EMBED),
        Some(LinkSource::Imm) => image.native(NativeKind::Fetched(Fetched::Imm), LIFT),
        Some(LinkSource::Code) => straddle_cells.map(|(code, _)| code).ok_or_else(shape_error),
        Some(LinkSource::Address) => straddle_cells.map(|(_, addr)| addr).ok_or_else(shape_error),
    }
}

struct LinkSpec<'a, 'b> {
    log_t: usize,
    bytecode: &'a [BytecodeRow],
    r_bit: &'b [F128],
    point: &'b [F128],
    flavours: usize,
    calls: &'b [(usize, u8)],
    terms: &'b [LinkTerm],
    outputs: &'b [LinkOutput],
    straddle_layout: Option<&'b Layout>,
    relation: Relation,
    straddle_load: bool,
}

/// Groups verifier `LinkTerm`s by distinct source so each distinct source gets
/// one quadratic column paired with a per-flavour factored weight vector.
fn compile_link_terms<'a>(
    spec: LinkSpec<'a, '_>,
) -> Result<HostedCyclesProgram<'a>, ScheduleError> {
    let LinkSpec {
        log_t,
        bytecode,
        r_bit,
        point,
        flavours,
        calls,
        terms,
        outputs,
        straddle_layout,
        relation,
        straddle_load,
    } = spec;
    if point.len() > LOG_T_MAX as usize || r_bit.len() != 6 || bytecode.is_empty() {
        return Err(shape_error());
    }
    let cycles = 1_usize << log_t;
    let records = 1_usize << point.len();
    validate_calls(calls, cycles, records, flavours)?;

    let weights: [F128; 64] = equality(r_bit).try_into().map_err(|_| shape_error())?;
    let lift = BitLinearMap::new(&weights).tables().as_flattened().to_vec();
    let mut image = Builder::new(cycles, lift, bytecode.len());
    let straddle_cells = match straddle_layout {
        Some(layout) => Some((
            pack_straddle_codes(&mut image, layout.configuration(), bytecode, None),
            pack_straddle_address(&mut image, layout)?,
        )),
        None => None,
    };
    let (indices, flags, meta) = pack_factored_records(&mut image, cycles, point, calls)?;

    // Preserve first-appearance order of distinct sources and sum coefficients per flavour.
    let mut grouped: Vec<(Option<LinkSource>, Vec<F128>)> = Vec::new();
    for term in terms {
        if term.weight >= flavours {
            return Err(shape_error());
        }
        if let Some((_, coeffs)) = grouped.iter_mut().find(|(src, _)| *src == term.source) {
            coeffs[term.weight] += term.coefficient;
        } else {
            let mut coeffs = vec![F128::zero(); flavours];
            coeffs[term.weight] = term.coefficient;
            grouped.push((term.source, coeffs));
        }
    }
    if grouped.is_empty() {
        return Err(shape_error());
    }

    let mut projections = Vec::with_capacity(2 * grouped.len());
    let mut source_slots: Vec<(Option<LinkSource>, u32)> = Vec::with_capacity(grouped.len());
    for (source, coeffs) in &grouped {
        let slot = narrow(projections.len())?;
        source_slots.push((*source, slot));
        projections.push(link_source_descriptor(&mut image, *source, straddle_cells)?);
        projections.push(push_factored_weight(
            &mut image,
            calls.len(),
            indices,
            flags,
            meta,
            coeffs,
        )?);
    }

    let mut endpoints = Vec::with_capacity(outputs.len());
    for &output in outputs {
        let desc = match output {
            LinkOutput::Weight(slot) if slot < flavours => {
                let mut unit = vec![F128::zero(); flavours];
                unit[slot] = F128::one();
                push_factored_weight(&mut image, calls.len(), indices, flags, meta, &unit)?
            }
            // Flag links use `Weight(flavours)` for `count_P(r_3) = Σ_{g live} eq(r_3, σ(g))`.
            LinkOutput::Weight(slot) if slot == flavours => {
                descriptor(UNIT_WEIGHTS, narrow(calls.len())?, u64::from(indices))
            }
            LinkOutput::Weight(_) => return Err(shape_error()),
            LinkOutput::Source(source) => {
                if let Some(&(_, slot)) = source_slots.iter().find(|(s, _)| *s == Some(source)) {
                    descriptor(SOURCE_ENDPOINT, slot, 0)
                } else {
                    link_source_descriptor(&mut image, Some(source), straddle_cells)?
                }
            }
        };
        endpoints.push(desc);
    }

    let wire_fields = endpoints.len();
    let geometry = Geometry {
        log_t,
        columns: grouped.len(),
        before_last: wire_fields,
        wire_fields,
        coverage: 0,
        words: image.words,
        sheets: image.sheets,
        relation,
        wire_completion: true,
        straddle_load,
    };
    let image = image.finish(projections, endpoints, wire_fields);
    Ok(HostedCyclesProgram {
        image,
        bytecode,
        geometry,
    })
}

impl HostedCyclesCapacity {
    /// Arena capacity for one occupied Zicclsm straddle link member.
    pub fn straddle(
        log_t: usize,
        bytecode_rows: usize,
        records: usize,
        _family: Family,
        first: bool,
        ram_chunks: usize,
    ) -> Result<Self, ScheduleError> {
        if bytecode_rows == 0 {
            return Err(shape_error());
        }
        let columns = 2;
        let wire_fields = LinkDraws::output_slots(first).len();
        let extra = bytecode_rows.div_ceil(16) + (2 + ram_chunks).div_ceil(4);
        factored_record_fields(log_t, records, 1, columns, wire_fields, extra)
    }

    /// Arena capacity for one occupied advice port flag link member (`LinkCycle_P`).
    pub fn port_flag(
        log_t: usize,
        bytecode_rows: usize,
        records: usize,
        link: &FlagLink,
    ) -> Result<Self, ScheduleError> {
        if bytecode_rows == 0 {
            return Err(shape_error());
        }
        let columns = link.registers().len() + 4;
        let wire_fields = link.output_slots().len();
        factored_record_fields(log_t, records, link.flavours.len(), columns, wire_fields, 0)
    }
}

impl<'a> HostedCyclesProgram<'a> {
    /// Compiles one occupied Zicclsm straddle link member directly from
    /// verifier-owned `LinkDraws::terms` and `LinkDraws::output_slots`.
    pub fn straddle(
        log_t: usize,
        (layout, bytecode): (&Layout, &'a [BytecodeRow]),
        r_bit: &[F128],
        (_family, draw, first): (Family, &LinkDraws, bool),
        cycles: &[usize],
    ) -> Result<Self, ScheduleError> {
        let calls: Vec<(usize, u8)> = cycles.iter().map(|&c| (c, 0)).collect();
        let terms = draw.terms();
        let outputs = LinkDraws::output_slots(first);
        compile_link_terms(LinkSpec {
            log_t,
            bytecode,
            r_bit,
            point: &draw.u,
            flavours: 1,
            calls: &calls,
            terms: &terms,
            outputs: &outputs,
            straddle_layout: Some(layout),
            relation: Relation::Straddle,
            straddle_load: false,
        })
    }

    /// Compiles one occupied advice port flag link member (`LinkCycle_P`)
    /// directly from verifier-owned `FlagLink::{codes, terms, output_slots}`.
    pub fn port_flag(
        log_t: usize,
        bytecode: &'a [BytecodeRow],
        r_bit: &[F128],
        link: &FlagLink,
        draw: &FlagLinkDraw,
        calls: &[(usize, u8)],
    ) -> Result<Self, ScheduleError> {
        let codes = link.codes(r_bit).map_err(|_| shape_error())?;
        let terms = link.terms(draw, &codes).map_err(|_| shape_error())?;
        let outputs = link.output_slots();
        compile_link_terms(LinkSpec {
            log_t,
            bytecode,
            r_bit,
            point: &draw.r_link,
            flavours: link.flavours.len(),
            calls,
            terms: &terms,
            outputs: &outputs,
            straddle_layout: None,
            relation: Relation::PortLink,
            straddle_load: false,
        })
    }

    /// Compiles one occupied Xbigint class link member (`LinkCycle_{B,c}`)
    /// directly from verifier-owned `ClassLink::{terms, output_slots}`.
    pub fn port_class(
        log_t: usize,
        bytecode: &'a [BytecodeRow],
        r_bit: &[F128],
        link: &ClassLink,
        draw: &ClassLinkDraw,
        cycles: &[usize],
    ) -> Result<Self, ScheduleError> {
        let calls: Vec<(usize, u8)> = cycles.iter().map(|&c| (c, 0)).collect();
        let terms = link.terms(draw).map_err(|_| shape_error())?;
        let outputs = link.output_slots();
        compile_link_terms(LinkSpec {
            log_t,
            bytecode,
            r_bit,
            point: &draw.r_link,
            flavours: 1,
            calls: &calls,
            terms: &terms,
            outputs: &outputs,
            straddle_layout: None,
            relation: Relation::PortLink,
            straddle_load: false,
        })
    }

    /// Compiles an attached `LinkGroup` (port flag, port class, or straddle link)
    /// into a quadratic hosted program using the group's sparse cycle supports.
    pub(crate) fn from_link_group(
        log_t: usize,
        (layout, bytecode): (&Layout, &'a [BytecodeRow]),
        r_bit: &[F128],
        group: &'a LinkGroup,
        codes: Option<&'a [F128]>,
    ) -> Result<Self, ScheduleError> {
        if !(1..=LOG_T_MAX as usize).contains(&log_t) || r_bit.len() != 6 || bytecode.is_empty() {
            return Err(shape_error());
        }
        let cycles = 1_usize << log_t;
        let weights: [F128; 64] = equality(r_bit).try_into().map_err(|_| shape_error())?;
        let lift = BitLinearMap::new(&weights).tables().as_flattened().to_vec();
        let mut image = Builder::new(cycles, lift, bytecode.len());
        let needs_straddle = group.straddle.is_some()
            || group
                .terms
                .iter()
                .any(|t| matches!(t.source, Some(LinkSource::Code | LinkSource::Address)))
            || group.outputs.iter().any(|o| {
                matches!(
                    o,
                    LinkOutput::Source(LinkSource::Code | LinkSource::Address)
                )
            });
        let straddle_cells = if needs_straddle {
            Some((
                pack_straddle_codes(&mut image, layout.configuration(), bytecode, codes),
                pack_straddle_address(&mut image, layout)?,
            ))
        } else {
            None
        };

        let push_support = |image: &mut Builder<'a>,
                            support_idx: usize,
                            scale: F128|
         -> Result<F128, ScheduleError> {
            let support = group.weights.get(support_idx).ok_or_else(shape_error)?;
            let indices = CycleList::new(support.segments().map(|(idx, _)| idx));
            let len = indices.len;
            let _ = narrow(len)?;
            let (cycles_at, flags) = image.sorted_indices(indices)?;
            let values_at = image.len;
            for (_, vals) in support.segments() {
                let source = if scale == F128::one() {
                    Source::Fields(vals.into())
                } else {
                    Source::Scaled(vals, scale)
                };
                let _ = image.push(source);
            }
            Builder::weighted(len, cycles_at, values_at, flags)
        };

        let push_merged = |image: &mut Builder<'a>,
                           cycles: &[u32],
                           vals: Vec<F128>|
         -> Result<F128, ScheduleError> {
            let len = cycles.len();
            let _ = narrow(len)?;
            let pack_chunk = |chunk: &[u32]| {
                F128::from_raw(
                    chunk
                        .iter()
                        .enumerate()
                        .fold(0_u128, |acc, (i, &c)| acc | (u128::from(c) << (32 * i))),
                )
            };
            let packed_indices: Vec<F128> = if len >= PARALLEL_ENTRIES {
                cycles.par_chunks(LANES).map(pack_chunk).collect()
            } else {
                cycles.chunks(LANES).map(pack_chunk).collect()
            };
            let cycles_at = narrow(image.push(Source::Fields(packed_indices.into())))?;
            let offsets = buckets(bucket_count(image.cycles, len), |first| {
                cycles.partition_point(|&cycle| (cycle as usize) < first)
            });
            let flags = if offsets.is_empty() { 0 } else { BUCKETED };
            let _ = image.push(Source::Fields(offsets.into()));
            let values_at = image.push(Source::Fields(vals.into()));
            Builder::weighted(len, cycles_at, values_at, flags)
        };

        // Preserve the source slot even if every term in it cancels.
        let mut distinct_sources: Vec<Option<LinkSource>> = Vec::new();
        for term in &group.terms {
            if !distinct_sources.contains(&term.source) {
                distinct_sources.push(term.source);
            }
        }
        if distinct_sources.is_empty() {
            return Err(shape_error());
        }

        let mut projections = Vec::with_capacity(2 * distinct_sources.len());
        let mut source_slots: Vec<(Option<LinkSource>, u32)> =
            Vec::with_capacity(distinct_sources.len());
        for source in distinct_sources {
            let mut active_terms: Vec<(usize, F128)> = Vec::new();
            for term in group.terms.iter().filter(|t| t.source == source) {
                if term.coefficient == F128::zero() {
                    continue;
                }
                if term.weight >= group.weights.len() {
                    return Err(shape_error());
                }
                if let Some((_, coeff)) = active_terms
                    .iter_mut()
                    .find(|(weight, _)| *weight == term.weight)
                {
                    *coeff += term.coefficient;
                } else {
                    active_terms.push((term.weight, term.coefficient));
                }
            }
            active_terms.retain(|&(_, coeff)| coeff != F128::zero());
            let slot = narrow(projections.len())?;
            source_slots.push((source, slot));
            projections.push(link_source_descriptor(&mut image, source, straddle_cells)?);
            let weight_desc = match active_terms.as_slice() {
                [] => push_merged(&mut image, &[], Vec::new())?,
                [(support_idx, coeff)] => push_support(&mut image, *support_idx, *coeff)?,
                terms => {
                    let mut cycles = Vec::new();
                    let mut vals = Vec::new();
                    for &(support_idx, coeff) in terms {
                        let support = group.weights.get(support_idx).ok_or_else(shape_error)?;
                        (cycles, vals) = merge_support(&cycles, &vals, support, coeff);
                    }
                    push_merged(&mut image, &cycles, vals)?
                }
            };
            projections.push(weight_desc);
        }
        let columns = projections.len() / 2;

        let mut endpoints = Vec::with_capacity(group.outputs.len());
        for &output in &group.outputs {
            let desc = match output {
                LinkOutput::Weight(slot) => push_support(&mut image, slot, F128::one())?,
                LinkOutput::Source(source) => {
                    if let Some(&(_, slot)) = source_slots.iter().find(|(s, _)| *s == Some(source))
                    {
                        descriptor(SOURCE_ENDPOINT, slot, 0)
                    } else {
                        link_source_descriptor(&mut image, Some(source), straddle_cells)?
                    }
                }
            };
            endpoints.push(desc);
        }
        let wire_fields = endpoints.len();
        let geometry = Geometry {
            log_t,
            columns,
            before_last: wire_fields,
            wire_fields,
            coverage: 0,
            words: image.words,
            sheets: image.sheets,
            relation: Relation::Link,
            wire_completion: true,
            straddle_load: false,
        };
        let image = image.finish(projections, endpoints, wire_fields);
        Ok(Self {
            image,
            bytecode,
            geometry,
        })
    }
}

fn merge_support(
    left_cycles: &[u32],
    left_vals: &[F128],
    support: &CycleSupport,
    scale: F128,
) -> (Vec<u32>, Vec<F128>) {
    let right_len: usize = support.segments().map(|(cycles, _)| cycles.len()).sum();
    let mut cycles = Vec::with_capacity(left_cycles.len() + right_len);
    let mut vals = Vec::with_capacity(left_vals.len() + right_len);
    let mut li = 0_usize;
    for (r_cycles, r_vals) in support.segments() {
        for (&rc, &raw_v) in r_cycles.iter().zip(r_vals) {
            let rv = scale * raw_v;
            while li < left_cycles.len() && left_cycles[li] < rc {
                cycles.push(left_cycles[li]);
                vals.push(left_vals[li]);
                li += 1;
            }
            if li < left_cycles.len() && left_cycles[li] == rc {
                let sum = left_vals[li] + rv;
                if sum != F128::zero() {
                    cycles.push(rc);
                    vals.push(sum);
                }
                li += 1;
            } else if rv != F128::zero() {
                cycles.push(rc);
                vals.push(rv);
            }
        }
    }
    if li < left_cycles.len() {
        cycles.extend_from_slice(&left_cycles[li..]);
        vals.extend_from_slice(&left_vals[li..]);
    }
    (cycles, vals)
}

#[cfg(test)]
mod tests {
    use binary_jolt_kernels::router::cycle::CycleSupport;
    use jolt_field::{One, F128};

    use super::merge_support;

    // keep: (c) linear support merge interleaves cycles, sums overlaps, and drops cancellations
    #[test]
    #[expect(clippy::unwrap_used, reason = "valid sorted cycle fixture")]
    fn merge_support_interleaves_and_drops_zero_cancellations() {
        let a = F128::from_raw(3);
        let b = F128::from_raw(5);
        let c = F128::from_raw(7);
        let scale = F128::from_raw(11);
        let support = CycleSupport::from_entries(vec![(1, b), (4, a), (6, c)]).unwrap();
        let (cycles, vals) = merge_support(&[1, 3, 4, 9], &[a, b, scale * a, c], &support, scale);
        assert_eq!(cycles, vec![1, 3, 6, 9]);
        assert_eq!(vals, vec![a + scale * b, b, scale * c, c]);
        let unit = CycleSupport::from_entries(vec![(2, F128::one())]).unwrap();
        let (empty_cycles, empty_vals) = merge_support(&[], &[], &unit, scale);
        assert_eq!(empty_cycles, vec![2]);
        assert_eq!(empty_vals, vec![scale]);
    }
}
