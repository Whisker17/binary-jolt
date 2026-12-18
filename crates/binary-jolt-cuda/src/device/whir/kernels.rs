//! Mirrors of the `cuda/whir/*.cu` argument structs. The field types match
//! `src/runtime/whir.rs`'s declarations of the same launchers.

use super::launch::{ScalarPass, PHI_ELEMENTS};
use super::{ArenaLaunch, DIGEST_BYTES, OOD_SAMPLES, REGENERATE_GROUP};
use crate::device::ffi::{Handle, Status, SUCCESS};
use crate::device::whir::nonce_search::GRIND_BATCH;

#[repr(C)]
struct WhirTransformArgs {
    codeword: u64,
    bases: u64,
    message: u64,
    message_len: u64,
    code_len: u64,
    bases_len: u64,
    code_log: u32,
    lanes_log: u32,
    stride: u32,
    high: u32,
    count: u32,
    blocks: u32,
}

#[repr(C)]
struct WhirTransformMerkleArgs {
    codeword: u64,
    bases: u64,
    message: u64,
    nodes: u64,
    message_len: u64,
    code_len: u64,
    bases_len: u64,
    nodes_len: u64,
    leaves: u64,
    code_log: u32,
    lanes_log: u32,
    stride: u32,
    high: u32,
    count: u32,
    digest_pad: u32,
    blocks: u32,
    reserved: u32,
}

#[repr(C)]
struct WhirMerkleBottomArgs {
    codeword: u64,
    nodes: u64,
    code_len: u64,
    nodes_len: u64,
    leaves: u64,
    blocks: u32,
    leaf_words: u32,
    digest_pad: u32,
    reserved: u32,
}

#[repr(C)]
struct WhirMerkleBandArgs {
    nodes: u64,
    nodes_len: u64,
    children: u64,
    blocks: u32,
    digest_pad: u32,
}

#[repr(C)]
struct WhirGatherArgs {
    source: u64,
    indices: u64,
    output: u64,
    source_len: u64,
    indices_len: u64,
    output_len: u64,
    index_offset: u64,
    output_offset: u64,
    count: u64,
    blocks: u32,
    item_words: u32,
}

#[repr(C)]
struct WhirOpeningArgs {
    banks: [u64; 6],
    offsets: [u64; 6],
    len: u64,
    low_len: u64,
    high_len: u64,
    blocks: u32,
    reserved: u32,
}

#[repr(C)]
struct WhirRegenerateArgs {
    message: u64,
    tables: u64,
    table_bytes: u64,
    steps: u64,
    positions: u64,
    leaves: u64,
    domain: u64,
    log_positions: u32,
    queries: u32,
    slabs: u32,
    blocks: u32,
}

const _: () = assert!(size_of::<WhirTransformMerkleArgs>() == 13 * 8);
const _: () = assert!(size_of::<WhirMerkleBottomArgs>() == 7 * 8);
const _: () = assert!(size_of::<WhirMerkleBandArgs>() == 4 * 8);
const _: () = assert!(size_of::<WhirRegenerateArgs>() == 9 * 8);

#[repr(C)]
struct WhirGrindArgs {
    predicate: u64,
    control: u64,
    bound: u64,
    mask: u64,
    nonce_word: u32,
    count_hashes: u32,
    blocks: u32,
    batch: u32,
}

const _: () = assert!(size_of::<WhirGrindArgs>() == 48);

#[repr(C)]
struct WhirBridgeArgs {
    phi: u64,
    low: u64,
    high: u64,
    samples: u64,
    weight: u64,
    pairs: u64,
    low_len: u64,
    sample_low: u64,
    sample_high: u64,
    point_stride: u64,
    samples_count: u32,
    blocks: u32,
}

#[repr(C)]
struct WhirExpandSampleArgs {
    factors: u64,
    high_tables: u64,
    lower: u64,
    upper: u64,
    samples: u32,
    blocks: u32,
}

/// The message, weight, overflow, folded message, weight and overflow,
/// partials, record, params and draws; a bank the kernel does not touch is null.
#[repr(C)]
struct WhirAffineArgs {
    banks: [u64; 10],
    lanes: u64,
    held: u64,
    overflow_len: u64,
    log_rows: u32,
    blocks: u32,
}

#[repr(C)]
struct WhirZeroArgs {
    domain: u64,
    domain_len: u64,
    blocks: u32,
    reserved: u32,
}

#[repr(C)]
struct WhirScatterArgs {
    domain: u64,
    positions: u64,
    coefficients: u64,
    bases: u64,
    domain_len: u64,
    count: u64,
    bases_len: u64,
    code_log: u32,
    stride: u32,
    layers: u32,
    blocks: u32,
}

#[repr(C)]
struct WhirMergeArgs {
    scale: [u64; 2],
    domain: u64,
    weight: u64,
    domain_len: u64,
    message_len: u64,
    blocks: u32,
    reserved: u32,
}

#[repr(C)]
struct WhirInterleaveArgs {
    target: u64,
    even: u64,
    odd: u64,
    even_len: u64,
    odd_len: u64,
    half: u64,
    blocks: u32,
    reserved: u32,
}

#[repr(C)]
struct WhirSampleWeightArgs {
    samples: u64,
    weight: u64,
    len: u64,
    sample_low: u64,
    sample_high: u64,
    samples_count: u32,
    blocks: u32,
}

const _: () = assert!(size_of::<WhirZeroArgs>() == 3 * 8);
const _: () = assert!(size_of::<WhirScatterArgs>() == 9 * 8);
const _: () = assert!(size_of::<WhirMergeArgs>() == 7 * 8);
const _: () = assert!(size_of::<WhirInterleaveArgs>() == 7 * 8);
const _: () = assert!(size_of::<WhirSampleWeightArgs>() == 6 * 8);
const _: () = assert!(size_of::<WhirBridgeArgs>() == 11 * 8);
const _: () = assert!(size_of::<WhirExpandSampleArgs>() == 5 * 8);
const _: () = assert!(size_of::<WhirAffineArgs>() == 14 * 8);

extern "C" {
    fn binary_jolt_launch_whir_transform(stream: Handle, args: *const WhirTransformArgs) -> Status;
    fn binary_jolt_launch_whir_transform_merkle(
        stream: Handle,
        args: *const WhirTransformMerkleArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_merkle_bottom(
        stream: Handle,
        args: *const WhirMerkleBottomArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_merkle_band(
        stream: Handle,
        args: *const WhirMerkleBandArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_digest_gather(stream: Handle, args: *const WhirGatherArgs)
        -> Status;
    fn binary_jolt_launch_whir_sample_answers(
        stream: Handle,
        args: *const WhirOpeningArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_reduce(stream: Handle, args: *const WhirOpeningArgs) -> Status;
    fn binary_jolt_launch_whir_coefficients(stream: Handle, args: *const WhirOpeningArgs)
        -> Status;
    fn binary_jolt_launch_whir_scalar_bridge_coefficients(
        stream: Handle,
        args: *const WhirOpeningArgs,
        bridge: *const WhirBridgeArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_dense_fold(stream: Handle, args: *const WhirOpeningArgs) -> Status;
    fn binary_jolt_launch_whir_dense_fold_coefficients(
        stream: Handle,
        args: *const WhirOpeningArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_regenerate(
        stream: Handle,
        args: *const WhirRegenerateArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_grind(stream: Handle, args: *const WhirGrindArgs) -> Status;
    fn binary_jolt_launch_whir_bridge_tables(
        stream: Handle,
        inputs: u64,
        tables: u64,
        log_rows: u32,
        points: u32,
    ) -> Status;
    fn binary_jolt_launch_whir_bridge_weight(stream: Handle, args: *const WhirBridgeArgs)
        -> Status;
    fn binary_jolt_launch_whir_bridge_coefficients(
        stream: Handle,
        args: *const WhirAffineArgs,
        bridge: *const WhirBridgeArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_expand_samples(
        stream: Handle,
        args: *const WhirExpandSampleArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_affine_coefficients(
        stream: Handle,
        args: *const WhirAffineArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_affine_fold(stream: Handle, args: *const WhirAffineArgs) -> Status;
    fn binary_jolt_launch_whir_oracle_gather(
        stream: Handle,
        leaves: *const WhirGatherArgs,
        digests: *const WhirGatherArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_zero(stream: Handle, args: *const WhirZeroArgs) -> Status;
    fn binary_jolt_launch_whir_scatter(stream: Handle, args: *const WhirScatterArgs) -> Status;
    fn binary_jolt_launch_whir_transpose(stream: Handle, args: *const WhirTransformArgs) -> Status;
    fn binary_jolt_launch_whir_merge(stream: Handle, args: *const WhirMergeArgs) -> Status;
    fn binary_jolt_launch_whir_interleave(
        stream: Handle,
        args: *const WhirInterleaveArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_sample_weight(
        stream: Handle,
        args: *const WhirSampleWeightArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_sample_coefficients(
        stream: Handle,
        args: *const WhirAffineArgs,
        samples: *const WhirSampleWeightArgs,
    ) -> Status;
    fn binary_jolt_launch_whir_affine_fold_coefficients(
        stream: Handle,
        args: *const WhirAffineArgs,
    ) -> Status;
}

fn opening(
    banks: &[u64],
    len: u64,
    (low_len, high_len): (u64, u64),
    blocks: u32,
) -> WhirOpeningArgs {
    let mut all = [0; 6];
    all[..banks.len()].copy_from_slice(banks);
    WhirOpeningArgs {
        banks: all,
        offsets: [0; 6],
        len,
        low_len,
        high_len,
        blocks,
        reserved: 0,
    }
}

const INVALID_VALUE: Status = 1;
pub(super) const BRIDGE_COEFFICIENTS: &str = "binary_jolt_launch_whir_bridge_coefficients";

fn bridge_args(base: u64, launch: &ArenaLaunch) -> Option<WhirBridgeArgs> {
    let at = |offset| base + offset;
    let ArenaLaunch::BridgeWeight {
        tables,
        weight,
        pairs,
        low_len,
        two_points,
        sample_low,
        sample_high,
        samples,
        blocks,
    } = *launch
    else {
        return None;
    };
    let low = at(tables) + PHI_ELEMENTS * 16;
    let high = low + low_len * 16;
    let point_stride = PHI_ELEMENTS + low_len + pairs / low_len;
    Some(WhirBridgeArgs {
        phi: at(tables),
        low,
        high,
        samples: if samples == 0 {
            0
        } else {
            at(tables) + (1 + u64::from(two_points)) * point_stride * 16
        },
        weight: at(weight),
        pairs,
        low_len,
        sample_low,
        sample_high,
        point_stride: if two_points { point_stride } else { 0 },
        samples_count: samples,
        blocks,
    })
}

fn sample_args(base: u64, launch: &ArenaLaunch) -> Option<WhirSampleWeightArgs> {
    let at = |offset| base + offset;
    let ArenaLaunch::SampleWeight {
        tables,
        weight,
        len,
        sample_low,
        sample_high,
        samples,
        blocks,
    } = *launch
    else {
        return None;
    };
    Some(WhirSampleWeightArgs {
        samples: at(tables),
        weight: at(weight),
        len,
        sample_low,
        sample_high,
        samples_count: samples,
        blocks,
    })
}

/// Enqueues `launch` with every offset rebased on the arena at `base`.
pub(super) fn enqueue(base: u64, launch: &ArenaLaunch, stream: Handle) -> Status {
    enqueue_pass(base, launch, stream, None, None)
}

pub(super) fn coefficient_pair(weight: &ArenaLaunch, coefficients: &ArenaLaunch) -> bool {
    matches!(
        (weight, coefficients),
        (
            ArenaLaunch::BridgeWeight { .. },
            ArenaLaunch::Scalar {
                from_rows: true,
                pass: ScalarPass::Coefficients { .. },
                ..
            }
        ) | (
            ArenaLaunch::BridgeWeight { .. },
            ArenaLaunch::Affine {
                from_rows: true,
                folded: None,
                record: Some(_),
                ..
            },
        ) | (
            ArenaLaunch::SampleWeight { .. },
            ArenaLaunch::Affine {
                from_rows: false,
                folded: None,
                record: Some(_),
                ..
            },
        )
    )
}

pub(super) fn enqueue_prefix(
    base: u64,
    setup: &[ArenaLaunch],
    coefficients: &ArenaLaunch,
    stream: Handle,
) -> Status {
    let (setup, weight) = match setup.split_last() {
        Some((weight, before)) if coefficient_pair(weight, coefficients) => (before, Some(weight)),
        _ => (setup, None),
    };
    for launch in setup {
        let status = enqueue(base, launch, stream);
        if status != SUCCESS {
            return status;
        }
    }
    enqueue_pass(base, coefficients, stream, weight, None)
}

pub(super) fn enqueue_bind(base: u64, launch: &ArenaLaunch, stream: Handle, draws: u64) -> Status {
    enqueue_pass(base, launch, stream, None, Some(draws))
}

fn enqueue_pass(
    base: u64,
    launch: &ArenaLaunch,
    stream: Handle,
    weight_pass: Option<&ArenaLaunch>,
    draws: Option<u64>,
) -> Status {
    let bridge = weight_pass.and_then(|pass| bridge_args(base, pass));
    let samples = weight_pass.and_then(|pass| sample_args(base, pass));
    let name = if bridge.is_some() && matches!(launch, ArenaLaunch::Scalar { .. }) {
        "binary_jolt_launch_whir_scalar_bridge_coefficients"
    } else if bridge.is_some() {
        BRIDGE_COEFFICIENTS
    } else if samples.is_some() {
        "binary_jolt_launch_whir_sample_coefficients"
    } else {
        launch.name()
    };
    crate::device::telemetry::called(name);
    let at = |offset: u64| base + offset;
    // SAFETY: `WhirArena::admit` checked the workspace ranges. Scheduled records
    // and challenges use checked slots in the separately leased schedule table.
    // Each launcher copies its arguments and checks their dimensions before returning.
    unsafe {
        match *launch {
            ArenaLaunch::Transform {
                codeword,
                bases,
                message,
                message_len,
                code_len,
                bases_len,
                code_log,
                lanes_log,
                high,
                count,
                blocks,
            } => {
                let args = WhirTransformArgs {
                    codeword: at(codeword),
                    bases: at(bases),
                    message: at(message),
                    message_len,
                    code_len,
                    bases_len,
                    code_log,
                    lanes_log,
                    stride: code_log - 1,
                    high,
                    count,
                    blocks,
                };
                binary_jolt_launch_whir_transform(stream, &raw const args)
            }
            ArenaLaunch::TransformMerkle {
                codeword,
                bases,
                message,
                nodes,
                message_len,
                code_len,
                bases_len,
                leaves,
                code_log,
                lanes_log,
                high,
                count,
                blocks,
                suite,
            } => {
                let args = WhirTransformMerkleArgs {
                    codeword: at(codeword),
                    bases: at(bases),
                    message: at(message),
                    nodes: at(nodes),
                    message_len,
                    code_len,
                    bases_len,
                    nodes_len: 2 * leaves - 1,
                    leaves,
                    code_log,
                    lanes_log,
                    stride: code_log - 1,
                    high,
                    count,
                    digest_pad: u32::from(suite.domain_pad()),
                    blocks,
                    reserved: 0,
                };
                binary_jolt_launch_whir_transform_merkle(stream, &raw const args)
            }
            ArenaLaunch::MerkleBottom {
                codeword,
                nodes,
                leaves,
                leaf_words,
                blocks,
                suite,
            } => {
                let args = WhirMerkleBottomArgs {
                    codeword: at(codeword),
                    nodes: at(nodes),
                    code_len: leaves * (leaf_words / 2),
                    nodes_len: 2 * leaves - 1,
                    leaves,
                    blocks,
                    leaf_words: leaf_words as u32,
                    digest_pad: u32::from(suite.domain_pad()),
                    reserved: 0,
                };
                binary_jolt_launch_whir_merkle_bottom(stream, &raw const args)
            }
            ArenaLaunch::MerkleBand {
                nodes,
                nodes_len,
                children,
                blocks,
                suite,
            } => {
                let args = WhirMerkleBandArgs {
                    nodes: at(nodes),
                    nodes_len,
                    children,
                    blocks,
                    digest_pad: u32::from(suite.domain_pad()),
                };
                binary_jolt_launch_whir_merkle_band(stream, &raw const args)
            }
            ArenaLaunch::Samples {
                message,
                tables,
                partials,
                len,
                low_len,
                high_len,
                blocks,
            } => {
                let banks = [at(message), at(tables), at(partials)];
                let args = opening(&banks, len, (low_len, high_len), blocks);
                binary_jolt_launch_whir_sample_answers(stream, &raw const args)
            }
            ArenaLaunch::Reduce {
                partials,
                answers,
                len,
            } => {
                let args = opening(&[at(partials), at(answers)], len, (0, 0), 1);
                binary_jolt_launch_whir_reduce(stream, &raw const args)
            }
            ArenaLaunch::ScalarReduce {
                partials,
                record,
                blocks,
            } => {
                let args = opening(&[at(partials), at(record)], u64::from(blocks), (0, 0), 1);
                binary_jolt_launch_whir_reduce(stream, &raw const args)
            }
            ArenaLaunch::Regenerate {
                message,
                tables,
                steps,
                positions,
                leaves,
                domain,
                log_positions,
                queries,
                slabs,
            } => {
                let args = WhirRegenerateArgs {
                    message: at(message),
                    tables: at(tables.offset),
                    table_bytes: tables.bytes,
                    steps: at(steps),
                    positions: at(positions),
                    leaves: at(leaves),
                    domain,
                    log_positions,
                    queries,
                    slabs,
                    blocks: queries.div_ceil(REGENERATE_GROUP) * slabs,
                };
                binary_jolt_launch_whir_regenerate(stream, &raw const args)
            }
            ArenaLaunch::Digests {
                nodes,
                nodes_len,
                indices,
                indices_len,
                output,
                first,
                count,
                blocks,
            } => {
                let words = DIGEST_BYTES / 8;
                let args = WhirGatherArgs {
                    source: at(nodes),
                    indices: at(indices),
                    output: at(output),
                    source_len: nodes_len * words,
                    indices_len,
                    output_len: count * words,
                    index_offset: first,
                    output_offset: 0,
                    count,
                    blocks,
                    item_words: words as u32,
                };
                binary_jolt_launch_whir_digest_gather(stream, &raw const args)
            }
            ArenaLaunch::Grind {
                predicate,
                control,
                bound,
                mask,
                nonce_word,
                blocks,
            } => {
                // Keep per-warp claim spans small at low/medium difficulty so warps
                // cover contiguous nonces in one parallel step without an 8-step serial tail.
                // Every choice divides `GRIND_BATCH`, preserving `grind_cursor_bound`.
                let batch = match mask.trailing_ones() {
                    0..=16 => 1,
                    17..=19 => 2,
                    20..=21 => 4,
                    _ => GRIND_BATCH,
                };
                let args = WhirGrindArgs {
                    predicate: at(predicate),
                    control: at(control),
                    bound,
                    mask,
                    nonce_word,
                    count_hashes: 1,
                    blocks,
                    batch,
                };
                binary_jolt_launch_whir_grind(stream, &raw const args)
            }
            ArenaLaunch::BridgeTables {
                inputs,
                tables,
                log_rows,
                points,
            } => binary_jolt_launch_whir_bridge_tables(
                stream,
                at(inputs),
                at(tables),
                log_rows,
                points,
            ),
            ArenaLaunch::BridgeWeight { .. } => {
                let Some(args) = bridge_args(base, launch) else {
                    return INVALID_VALUE;
                };
                binary_jolt_launch_whir_bridge_weight(stream, &raw const args)
            }
            ArenaLaunch::Affine {
                message,
                weight,
                folded,
                record,
                params,
                lanes,
                held,
                overflow_len,
                log_rows,
                blocks,
                ..
            } => {
                let output = folded.map_or([0; 4], |output| {
                    [
                        output.overflow,
                        output.message,
                        output.weight,
                        output.folded_overflow,
                    ]
                    .map(at)
                });
                let partials = record.and_then(|record| record.partials).map_or(0, at);
                let args = WhirAffineArgs {
                    banks: [
                        at(message),
                        at(weight),
                        output[0],
                        output[1],
                        output[2],
                        output[3],
                        partials,
                        record.map_or(0, |record| record.target.address(base)),
                        at(params),
                        draws.unwrap_or_else(|| at(params)),
                    ],
                    lanes,
                    held,
                    overflow_len,
                    log_rows,
                    blocks,
                };
                if let Some(bridge) = &bridge {
                    return binary_jolt_launch_whir_bridge_coefficients(
                        stream,
                        &raw const args,
                        bridge,
                    );
                }
                if let Some(samples) = &samples {
                    return binary_jolt_launch_whir_sample_coefficients(
                        stream,
                        &raw const args,
                        samples,
                    );
                }
                let launcher = match (folded, record) {
                    (None, _) => binary_jolt_launch_whir_affine_coefficients,
                    (Some(_), None) => binary_jolt_launch_whir_affine_fold,
                    (Some(_), Some(_)) => binary_jolt_launch_whir_affine_fold_coefficients,
                };
                launcher(stream, &raw const args)
            }
            ArenaLaunch::Scalar {
                message,
                weight,
                pass,
                len,
                blocks,
                ..
            } => match pass {
                ScalarPass::Coefficients { partials } => {
                    let banks = [at(message), at(weight), at(partials)];
                    let args = opening(&banks, len, (0, 0), blocks);
                    if let Some(bridge) = bridge {
                        binary_jolt_launch_whir_scalar_bridge_coefficients(
                            stream,
                            &raw const args,
                            &raw const bridge,
                        )
                    } else {
                        binary_jolt_launch_whir_coefficients(stream, &raw const args)
                    }
                }
                ScalarPass::Fold {
                    output,
                    challenge,
                    partials,
                } => {
                    let mut banks = [
                        at(message),
                        at(weight),
                        at(output.0),
                        at(output.1),
                        at(challenge),
                        0,
                    ];
                    if let Some(partials) = partials {
                        banks[5] = at(partials);
                        let args = opening(&banks, len, (0, 0), blocks);
                        binary_jolt_launch_whir_dense_fold_coefficients(stream, &raw const args)
                    } else {
                        let args = opening(&banks[..5], len, (0, 0), blocks);
                        binary_jolt_launch_whir_dense_fold(stream, &raw const args)
                    }
                }
            },
            ArenaLaunch::ExpandSamples {
                factors,
                high_tables,
                lower,
                upper,
                samples,
                blocks,
            } => {
                let args = WhirExpandSampleArgs {
                    factors: at(factors),
                    high_tables: at(high_tables),
                    lower,
                    upper,
                    samples,
                    blocks,
                };
                binary_jolt_launch_whir_expand_samples(stream, &raw const args)
            }
            ArenaLaunch::GatherOracle {
                codeword,
                code_words,
                tree,
                nodes,
                indices,
                leaf_output,
                digest_output,
                queries,
                siblings,
                leaf_words,
                blocks,
            } => {
                let indices_len = queries + siblings;
                let leaves = WhirGatherArgs {
                    source: at(codeword),
                    indices: at(indices),
                    output: at(leaf_output),
                    source_len: code_words,
                    indices_len,
                    output_len: queries * u64::from(leaf_words),
                    index_offset: 0,
                    output_offset: 0,
                    count: queries,
                    blocks,
                    item_words: leaf_words,
                };
                let digest_words = DIGEST_BYTES / 8;
                let digests = WhirGatherArgs {
                    source: at(tree),
                    indices: at(indices),
                    output: at(digest_output),
                    source_len: nodes * digest_words,
                    indices_len,
                    output_len: siblings * digest_words,
                    index_offset: queries,
                    output_offset: 0,
                    count: siblings,
                    blocks,
                    item_words: digest_words as u32,
                };
                binary_jolt_launch_whir_oracle_gather(stream, &raw const leaves, &raw const digests)
            }
            ArenaLaunch::Zero {
                domain,
                domain_len,
                blocks,
            } => {
                let args = WhirZeroArgs {
                    domain: at(domain),
                    domain_len,
                    blocks,
                    reserved: 0,
                };
                binary_jolt_launch_whir_zero(stream, &raw const args)
            }
            ArenaLaunch::Scatter {
                domain,
                positions,
                coefficients,
                bases,
                domain_len,
                count,
                bases_len,
                code_log,
                layers,
                blocks,
            } => {
                let args = WhirScatterArgs {
                    domain: at(domain),
                    positions: at(positions),
                    coefficients: at(coefficients),
                    bases: at(bases),
                    domain_len,
                    count,
                    bases_len,
                    code_log,
                    stride: code_log - 1,
                    layers,
                    blocks,
                };
                binary_jolt_launch_whir_scatter(stream, &raw const args)
            }
            ArenaLaunch::Transpose {
                domain,
                bases,
                domain_len,
                bases_len,
                code_log,
                high,
                count,
                blocks,
            } => {
                let args = WhirTransformArgs {
                    codeword: at(domain),
                    bases: at(bases),
                    message: at(domain),
                    message_len: domain_len,
                    code_len: domain_len,
                    bases_len,
                    code_log,
                    lanes_log: 0,
                    stride: code_log - 1,
                    high,
                    count,
                    blocks,
                };
                binary_jolt_launch_whir_transpose(stream, &raw const args)
            }
            ArenaLaunch::Merge {
                scale,
                domain,
                weight,
                domain_len,
                message_len,
                blocks,
            } => {
                let args = WhirMergeArgs {
                    scale: scale.unwrap_or([1, 0]),
                    domain: at(domain),
                    weight: at(weight),
                    domain_len,
                    message_len,
                    blocks,
                    reserved: 0,
                };
                binary_jolt_launch_whir_merge(stream, &raw const args)
            }
            ArenaLaunch::Interleave {
                source: _,
                target,
                even,
                odd,
                even_len,
                odd_len,
                half,
                blocks,
            } => {
                let args = WhirInterleaveArgs {
                    target: at(target),
                    even: at(even),
                    odd: at(odd),
                    even_len,
                    odd_len,
                    half,
                    blocks,
                    reserved: 0,
                };
                binary_jolt_launch_whir_interleave(stream, &raw const args)
            }
            ArenaLaunch::SampleWeight { .. } => {
                let Some(args) = sample_args(base, launch) else {
                    return INVALID_VALUE;
                };
                binary_jolt_launch_whir_sample_weight(stream, &raw const args)
            }
        }
    }
}

const _: () = assert!(OOD_SAMPLES == 2);

#[cfg(all(test, feature = "test-utils"))]
mod grind_tests;
