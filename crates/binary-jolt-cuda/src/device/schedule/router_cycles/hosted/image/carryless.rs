//! Fixtures for the packed binary images used by device arithmetic tests.

use binary_jolt_arith::{BitLinearMap, BytecodeRow, FamilyKind, Mode, LOG_T_MAX};
use binary_jolt_isa::GfPairWords;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::bitz::bridge::sources::{Fetched, NativeKind};
use binary_jolt_verifier::points::WordLift;
use jolt_field::{Zero, F128};
use rayon::prelude::*;

use super::super::{
    equality, equality_fields, packed, shape_error, Geometry, HostedCyclesCapacity,
    HostedCyclesProgram, Relation,
};
use super::{
    bucket_count, bucket_fields, buckets, descriptor, narrow, Builder, Source, BUCKETED, EMBED,
    LANES, LIFT, META_FIELDS, SOURCE_ENDPOINT, SPARSE_WORD, UNIT_WEIGHTS,
};
use crate::device::schedule::ScheduleError;
use crate::error::CudaError;

pub(crate) struct BinaryImageWeights {
    pub(crate) alpha: Vec<F128>,
    pub(crate) r_link: Vec<F128>,
}

/// A trace word the cycle links lift with `eq(r_bit, bit)`, in column order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum LinkWord {
    Rs1,
    Rs2,
    RdPre,
    Inc,
    Advice,
    Imm,
}

type GfCoefficients = ([[F128; 6]; 3], [[F128; 3]; 3]);

/// Coefficients in the order of the six shared cycle words. The immediate
/// cancels the flavour code only at the matching ADVICE instruction.
fn carryless_coefficients(r_bit: &[F128], alpha: &[F128]) -> Result<[[F128; 6]; 3], CudaError> {
    let &[left, right, output, lane, code] = alpha else {
        return Err(CudaError::LaunchGeometry);
    };
    let lift = WordLift::new(r_bit).map_err(|_| CudaError::LaunchGeometry)?;
    Ok(std::array::from_fn(|flavour| {
        let mode = Mode::Cl(flavour as u8);
        let tag = lift.evaluate(u64::from(mode.code()));
        [left, right, output, output, lane + code * tag, code]
    }))
}

/// Low 6-word and high 3-word per-flavour coefficients for GF.
fn gf_coefficients(r_bit: &[F128], alpha: &[F128]) -> Result<GfCoefficients, CudaError> {
    let &[a, b, c, lane, code, a5, a6, a7] = alpha else {
        return Err(CudaError::LaunchGeometry);
    };
    let lift = WordLift::new(r_bit).map_err(|_| CudaError::LaunchGeometry)?;
    let low = std::array::from_fn(|flavour| {
        let tag = lift.evaluate(u64::from(Mode::Gf(flavour as u8).code()));
        let advice = lane + code * tag;
        match flavour {
            0 => [a, b, c, c, advice, code],
            1 => [a, b, F128::zero(), c, advice, code],
            _ => [b, c, a + c, c, advice, code],
        }
    });
    let high = [[a5, a6, a7], [a5, a6, a7], [a6, a7, a5]];
    Ok((low, high))
}

/// Upper bound in bytes for private binary-link fold banks at levels `depth` and `depth + 1`.
/// Accounts for sparse parent key bytes whenever a level can remain strictly below full density
/// (`live <= 2^log_t - 2^level`), even when `live >= 2^(log_t - level)`.
pub(super) fn private_link_bank_bytes(
    log_t: usize,
    kind: FamilyKind,
    live: usize,
    depth: usize,
) -> Result<u64, CudaError> {
    let cols = match kind {
        FamilyKind::GfMultiply => 7usize,
        FamilyKind::CarrylessMultiply => 4usize,
        _ => return Err(CudaError::LaunchGeometry),
    };
    if log_t > LOG_T_MAX as usize || depth == 0 {
        return Err(CudaError::LaunchGeometry);
    }
    let cycles = 1usize << log_t;
    if live > cycles {
        return Err(CudaError::LaunchGeometry);
    }
    if log_t <= depth || live == 0 {
        return Ok(0);
    }
    let level_bytes = |level: usize| -> Option<usize> {
        if level > log_t {
            return Some(0);
        }
        let block = 1usize << level;
        let capacity = 1usize << (log_t - level);
        let dense = if live >= capacity {
            capacity.checked_mul(16usize.checked_mul(cols)?)?
        } else {
            0
        };
        let sparse = if capacity > 1 && live <= cycles - block {
            live.min(capacity - 1)
                .checked_mul(16usize.checked_mul(cols)?.checked_add(4)?)?
        } else {
            0
        };
        Some(dense.max(sparse))
    };
    let h0 = level_bytes(depth).ok_or(CudaError::LaunchGeometry)?;
    let h1 = level_bytes(depth + 1).ok_or(CudaError::LaunchGeometry)?;
    h0.checked_add(h1)
        .map(|bytes| bytes as u64)
        .ok_or(CudaError::LaunchGeometry)
}

const WORDS: [LinkWord; 6] = [
    LinkWord::Rs1,
    LinkWord::Rs2,
    LinkWord::RdPre,
    LinkWord::Inc,
    LinkWord::Advice,
    LinkWord::Imm,
];

const FLAVOURS: usize = 3;
const PER_FIELD: usize = 64;
const CL_COLUMNS: usize = WORDS.len();
const CL_WIRE: usize = FLAVOURS + 2;
const GF_HIGH_WORDS: usize = 3;
const GF_COLUMNS: usize = WORDS.len() + GF_HIGH_WORDS;
const GF_WIRE: usize = FLAVOURS + 1 + GF_HIGH_WORDS + 1;

fn binary_capacity(
    log_t: usize,
    bytecode_rows: usize,
    records: usize,
    columns: usize,
    wire_fields: usize,
    sparse_high_words: usize,
) -> Result<HostedCyclesCapacity, ScheduleError> {
    if !(1..=LOG_T_MAX as usize).contains(&log_t)
        || bytecode_rows == 0
        || !records.is_power_of_two()
        || records > 1 << log_t
    {
        return Err(shape_error());
    }
    let bucket_fields = bucket_fields(1 << log_t, records);
    let high_fields = sparse_high_words
        .checked_mul(records.checked_add(bucket_fields).ok_or_else(shape_error)?)
        .ok_or_else(shape_error)?;
    let input_fields = META_FIELDS
        + 8 * 256
        + records.div_ceil(LANES)
        + bucket_fields
        + records.div_ceil(PER_FIELD)
        + equality_fields(records.ilog2() as usize)
        + high_fields
        + (columns + FLAVOURS) * (1 + FLAVOURS)
        + 2 * columns
        + wire_fields;
    let _ = narrow(input_fields)?;
    Ok(HostedCyclesCapacity {
        columns,
        input_fields,
        wire_fields,
        resident_wire_fields: 0,
    })
}

impl HostedCyclesCapacity {
    pub(crate) fn carryless(
        log_t: usize,
        bytecode_rows: usize,
        records: usize,
    ) -> Result<Self, ScheduleError> {
        binary_capacity(log_t, bytecode_rows, records, CL_COLUMNS, CL_WIRE, 0)
    }

    pub(crate) fn gf(
        log_t: usize,
        bytecode_rows: usize,
        records: usize,
    ) -> Result<Self, ScheduleError> {
        binary_capacity(
            log_t,
            bytecode_rows,
            records,
            GF_COLUMNS,
            GF_WIRE,
            GF_HIGH_WORDS,
        )
    }
}

struct BinaryLinkBase {
    indices: u32,
    flags: u32,
    meta: F128,
}

fn push_binary_base<'a>(
    log_t: usize,
    bytecode_rows: usize,
    r_bit: &[F128],
    point: &[F128],
    calls: &[(usize, u8)],
) -> Result<(Builder<'a>, BinaryLinkBase), ScheduleError> {
    if point.len() > LOG_T_MAX as usize || r_bit.len() != 6 {
        return Err(shape_error());
    }
    let records = 1 << point.len();
    let cycles = 1 << log_t;
    if calls.len() > records
        || calls
            .par_iter()
            .any(|&(cycle, flavour)| cycle >= cycles || usize::from(flavour) >= FLAVOURS)
        || calls.par_windows(2).any(|pair| pair[0].0 >= pair[1].0)
    {
        return Err(shape_error());
    }
    let weights = equality(r_bit).try_into().map_err(|_| shape_error())?;
    let lift = BitLinearMap::new(&weights).tables().as_flattened().to_vec();
    let mut image = Builder::new(cycles, lift, bytecode_rows);
    let pack = |width: usize, bits: usize, value: fn((usize, u8)) -> u128| {
        let fields: Vec<_> = calls
            .par_chunks(width)
            .map(|chunk| {
                F128::from_raw(
                    chunk
                        .iter()
                        .enumerate()
                        .fold(0, |packed, (i, &entry)| packed | value(entry) << (bits * i)),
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
    Ok((
        image,
        BinaryLinkBase {
            indices,
            flags,
            meta,
        },
    ))
}

fn push_weighted(
    image: &mut Builder<'_>,
    base: &BinaryLinkBase,
    live: usize,
    values: [F128; FLAVOURS],
) -> Result<F128, ScheduleError> {
    let at = image.push(Source::Fields([&[base.meta], &values[..]].concat().into()));
    Builder::weighted(live, base.indices, at, base.flags)
}

fn push_low_words(
    image: &mut Builder<'_>,
    base: &BinaryLinkBase,
    live: usize,
    coefficients: &[[F128; CL_COLUMNS]; FLAVOURS],
    projections: &mut Vec<F128>,
    endpoints: &mut Vec<F128>,
) -> Result<(), ScheduleError> {
    for (i, word) in WORDS.into_iter().enumerate() {
        let kind = match word {
            LinkWord::Rs1 => NativeKind::Word(TraceLayout::rs1_value()),
            LinkWord::Rs2 => NativeKind::Word(TraceLayout::rs2_value()),
            LinkWord::RdPre => NativeKind::Word(TraceLayout::rd_pre_value()),
            LinkWord::Inc => {
                endpoints.push(descriptor(SOURCE_ENDPOINT, narrow(projections.len())?, 0));
                NativeKind::Word(TraceLayout::inc_word())
            }
            LinkWord::Advice => NativeKind::Fetched(Fetched::Advice),
            LinkWord::Imm => NativeKind::Fetched(Fetched::Imm),
        };
        let lift = if word == LinkWord::Advice {
            EMBED
        } else {
            LIFT
        };
        projections.push(image.native(kind, lift)?);
        projections.push(push_weighted(
            image,
            base,
            live,
            coefficients.map(|row| row[i]),
        )?);
    }
    Ok(())
}

impl<'a> HostedCyclesProgram<'a> {
    pub(crate) fn carryless(
        log_t: usize,
        bytecode: &'a [BytecodeRow],
        r_bit: &[F128],
        challenges: &BinaryImageWeights,
        calls: &[(usize, u8)],
    ) -> Result<Self, ScheduleError> {
        let point = &challenges.r_link;
        let records = 1usize
            .checked_shl(u32::try_from(point.len()).map_err(|_| shape_error())?)
            .ok_or_else(shape_error)?;
        let capacity = HostedCyclesCapacity::carryless(log_t, bytecode.len(), records)?;
        let coefficients =
            carryless_coefficients(r_bit, &challenges.alpha).map_err(|_| shape_error())?;
        let (mut image, base) = push_binary_base(log_t, bytecode.len(), r_bit, point, calls)?;
        let mut projections = Vec::with_capacity(2 * CL_COLUMNS);
        let mut endpoints = Vec::with_capacity(CL_WIRE);
        for f in 0..FLAVOURS {
            endpoints.push(push_weighted(
                &mut image,
                &base,
                calls.len(),
                std::array::from_fn(|i| F128::from_raw(u128::from(i == f))),
            )?);
        }
        push_low_words(
            &mut image,
            &base,
            calls.len(),
            &coefficients,
            &mut projections,
            &mut endpoints,
        )?;
        endpoints.push(descriptor(
            UNIT_WEIGHTS,
            narrow(calls.len())?,
            u64::from(base.indices),
        ));
        let geometry = Geometry {
            log_t,
            columns: capacity.columns,
            before_last: capacity.wire_fields,
            wire_fields: capacity.wire_fields,
            coverage: 0,
            words: image.words,
            sheets: image.sheets,
            relation: Relation::Carryless,
            wire_completion: true,
            straddle_load: false,
        };
        let image = image.finish(projections, endpoints, CL_WIRE);
        if image.len() > capacity.input_fields {
            return Err(shape_error());
        }
        Ok(Self {
            image,
            bytecode,
            geometry,
        })
    }

    pub(crate) fn gf(
        log_t: usize,
        bytecode: &'a [BytecodeRow],
        r_bit: &[F128],
        challenges: &BinaryImageWeights,
        calls: &[(usize, u8)],
        pairs: &[GfPairWords],
    ) -> Result<Self, ScheduleError> {
        let point = &challenges.r_link;
        let records = 1usize
            .checked_shl(u32::try_from(point.len()).map_err(|_| shape_error())?)
            .ok_or_else(shape_error)?;
        let capacity = HostedCyclesCapacity::gf(log_t, bytecode.len(), records)?;
        if calls.len() != pairs.len()
            || calls
                .iter()
                .zip(pairs)
                .any(|(&(cycle, _), pair)| pair.cycle as usize != cycle)
        {
            return Err(shape_error());
        }
        let (low_coeffs, high_coeffs) =
            gf_coefficients(r_bit, &challenges.alpha).map_err(|_| shape_error())?;
        let (mut image, base) = push_binary_base(log_t, bytecode.len(), r_bit, point, calls)?;
        let cycles = 1usize << log_t;
        let mut projections = Vec::with_capacity(2 * GF_COLUMNS);
        let mut endpoints = Vec::with_capacity(GF_WIRE);
        for f in 0..FLAVOURS {
            endpoints.push(push_weighted(
                &mut image,
                &base,
                calls.len(),
                std::array::from_fn(|i| F128::from_raw(u128::from(i == f))),
            )?);
        }
        push_low_words(
            &mut image,
            &base,
            calls.len(),
            &low_coeffs,
            &mut projections,
            &mut endpoints,
        )?;
        let extractors: [fn(&GfPairWords) -> u64; GF_HIGH_WORDS] = [
            |pair| pair.rs1_hi,
            |pair| pair.rs2_hi,
            |pair| pair.rd_hi_pre,
        ];
        for (i, extract) in extractors.into_iter().enumerate() {
            let entries: Vec<(usize, u64)> = pairs
                .iter()
                .filter_map(|pair| {
                    let word = extract(pair);
                    (word != 0).then_some((pair.cycle as usize, word))
                })
                .collect();
            let len = narrow(entries.len())?;
            let packed_entries: Vec<F128> = entries
                .iter()
                .map(|&(cycle, word)| packed(cycle as u64, word))
                .collect();
            let start = image.push(Source::Fields(packed_entries.into())) as u64;
            let offsets = buckets(bucket_count(cycles, entries.len()), |first| {
                entries.partition_point(|&(cycle, _)| cycle < first)
            });
            let layout = if offsets.is_empty() { 0 } else { BUCKETED };
            let _ = image.push(Source::Fields(offsets.into()));
            let slot = narrow(projections.len())?;
            projections.push(descriptor(SPARSE_WORD | LIFT | layout, len, start));
            projections.push(push_weighted(
                &mut image,
                &base,
                calls.len(),
                high_coeffs.map(|row| row[i]),
            )?);
            endpoints.push(descriptor(SOURCE_ENDPOINT, slot, 0));
        }
        endpoints.push(descriptor(
            UNIT_WEIGHTS,
            narrow(calls.len())?,
            u64::from(base.indices),
        ));
        let geometry = Geometry {
            log_t,
            columns: capacity.columns,
            before_last: capacity.wire_fields,
            wire_fields: capacity.wire_fields,
            coverage: 0,
            words: image.words,
            sheets: image.sheets,
            relation: Relation::Carryless,
            wire_completion: true,
            straddle_load: false,
        };
        let image = image.finish(projections, endpoints, GF_WIRE);
        if image.len() > capacity.input_fields {
            return Err(shape_error());
        }
        Ok(Self {
            image,
            bytecode,
            geometry,
        })
    }
}
