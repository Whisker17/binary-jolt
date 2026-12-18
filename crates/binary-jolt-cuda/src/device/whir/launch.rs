//! The kernels of the folded arena and the region each argument may reach.

use std::num::NonZeroU64;

use binary_jolt_verifier::hash_suite::HashSuite;

use super::grind::{GRIND_CONTROL_WORDS, GRIND_INPUT_WORDS};
use super::{Span, DIGEST_BYTES, LEAF_BYTES, OOD_SAMPLES};

/// The region, or part of the "WHIR open" region, assigned to a kernel argument.
#[derive(Clone, Copy, Debug)]
pub(super) enum Bank {
    Rows,
    Codeword,
    CommitSamples,
    Tree,
    Groups,
    OpenIndices,
    OpenSteps,
    OpenDigests,
    OpenGrind,
    OpenTables,
    OpenFold,
    StaticMessage,
    StaticWeight,
    OpenAffine,
    Scratch,
}

/// One operation over arena byte offsets. Each launcher in `cuda/whir/*.cu` checks its
/// dimensions again.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(any(feature = "cuda", test)),
    expect(dead_code, reason = "read by the CUDA launch and the host model")
)]
pub(super) enum ArenaLaunch {
    Transform {
        codeword: u64,
        bases: u64,
        message: u64,
        message_len: u64,
        code_len: u64,
        bases_len: u64,
        code_log: u32,
        lanes_log: u32,
        high: u32,
        count: u32,
        blocks: u32,
    },
    TransformMerkle {
        codeword: u64,
        bases: u64,
        message: u64,
        nodes: u64,
        message_len: u64,
        code_len: u64,
        bases_len: u64,
        leaves: u64,
        code_log: u32,
        lanes_log: u32,
        high: u32,
        count: u32,
        blocks: u32,
        suite: HashSuite,
    },
    MerkleBottom {
        codeword: u64,
        nodes: u64,
        leaves: u64,
        leaf_words: u64,
        blocks: u32,
        suite: HashSuite,
    },
    MerkleBand {
        nodes: u64,
        nodes_len: u64,
        children: u64,
        blocks: u32,
        suite: HashSuite,
    },
    Samples {
        message: u64,
        tables: u64,
        partials: u64,
        len: u64,
        low_len: u64,
        high_len: u64,
        blocks: u32,
    },
    Reduce {
        partials: u64,
        answers: u64,
        len: u64,
    },
    Regenerate {
        message: u64,
        tables: Span,
        steps: u64,
        positions: u64,
        leaves: u64,
        domain: u64,
        log_positions: u32,
        queries: u32,
        slabs: u32,
    },
    Digests {
        nodes: u64,
        nodes_len: u64,
        indices: u64,
        indices_len: u64,
        output: u64,
        first: u64,
        count: u64,
        blocks: u32,
    },
    /// The least nonce in `[control[0], bound)` whose Keccak-f check word has
    /// `mask`'s low bits clear; see `cuda/whir/grind.cu`.
    Grind {
        predicate: u64,
        control: u64,
        bound: u64,
        mask: u64,
        nonce_word: u32,
        blocks: u32,
    },
    BridgeTables {
        inputs: u64,
        tables: u64,
        log_rows: u32,
        points: u32,
    },
    /// Level 0's bridge weight of `pairs` row pairs into `2 * pairs` elements.
    /// `tables` holds the 128 Φ column pairs, the low and high equality tables,
    /// then the sample tables (`cuda/whir/open.cu`'s `WhirBridgeArgs`).
    BridgeWeight {
        tables: u64,
        weight: u64,
        pairs: u64,
        low_len: u64,
        two_points: bool,
        sample_low: u64,
        sample_high: u64,
        samples: u32,
        blocks: u32,
    },
    ExpandSamples {
        factors: u64,
        high_tables: u64,
        lower: u64,
        upper: u64,
        samples: u32,
        blocks: u32,
    },
    /// One affine pass over `2^log_rows` rows of `lanes` lanes: the record
    /// only, the fold only, or the fold and the next round's record
    /// (`cuda/whir/open.cu`'s `WhirAffineArgs`). The first round reads the
    /// committed rows as its message.
    Affine {
        message: u64,
        from_rows: bool,
        weight: u64,
        folded: Option<AffineOutput>,
        record: Option<AffineRecord>,
        params: u64,
        lanes: u64,
        held: u64,
        overflow_len: u64,
        log_rows: u32,
        blocks: u32,
    },
    /// A scalar pass over one dense message and weight.
    Scalar {
        message: u64,
        from_rows: bool,
        weight: u64,
        pass: ScalarPass,
        len: u64,
        blocks: u32,
    },
    /// Reduces the scalar pass's pairs of coefficients.
    ScalarReduce {
        partials: u64,
        record: u64,
        blocks: u32,
    },
    /// Gather the first `queries` indices from the codeword and the rest from
    /// the tree, preserving order in each output (`cuda/whir/gather.cu`).
    GatherOracle {
        codeword: u64,
        code_words: u64,
        tree: u64,
        nodes: u64,
        indices: u64,
        leaf_output: u64,
        digest_output: u64,
        queries: u64,
        siblings: u64,
        leaf_words: u32,
        blocks: u32,
    },
    /// Clears a one-lane induction domain (`cuda/whir/ntt.cu`).
    Zero {
        domain: u64,
        domain_len: u64,
        blocks: u32,
    },
    /// Writes the coefficients at their sorted positions and runs the first
    /// `layers` adjoint layers of each occupied run.
    Scatter {
        domain: u64,
        positions: u64,
        coefficients: u64,
        bases: u64,
        domain_len: u64,
        count: u64,
        bases_len: u64,
        code_log: u32,
        layers: u32,
        blocks: u32,
    },
    /// Adjoint layers `high - count + 1 ..= high` of a one-lane domain, in place.
    Transpose {
        domain: u64,
        bases: u64,
        domain_len: u64,
        bases_len: u64,
        code_log: u32,
        high: u32,
        count: u32,
        blocks: u32,
    },
    /// Adds every coset of the domain to the weight.
    Merge {
        scale: Option<[u64; 2]>,
        domain: u64,
        weight: u64,
        domain_len: u64,
        message_len: u64,
        blocks: u32,
    },
    /// Writes `even[z]` to `target[2z]` and `odd[z]` to `target[2z + 1]` for
    /// `z < half`, with zero past either source.
    Interleave {
        source: Bank,
        target: u64,
        even: u64,
        odd: u64,
        even_len: u64,
        odd_len: u64,
        half: u64,
        blocks: u32,
    },
    /// Adds the split sample tables' weights to the weight (`cuda/whir/open.cu`).
    SampleWeight {
        tables: u64,
        weight: u64,
        len: u64,
        sample_low: u64,
        sample_high: u64,
        samples: u32,
        blocks: u32,
    },
}

/// The banks an affine fold reads its held overflow from and writes into.
#[derive(Clone, Copy, Debug)]
pub(super) struct AffineOutput {
    pub(super) overflow: u64,
    pub(super) message: u64,
    pub(super) weight: u64,
    pub(super) folded_overflow: u64,
}

/// Where an affine pass reduces its round record; `partials` holds one
/// record per block when the grid has more than one.
#[derive(Clone, Copy, Debug)]
pub(super) struct AffineRecord {
    pub(super) target: AffineRecordTarget,
    pub(super) partials: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum AffineRecordTarget {
    Workspace(u64),
    Schedule(NonZeroU64),
}

impl AffineRecordTarget {
    pub(super) fn address(self, base: u64) -> u64 {
        match self {
            Self::Workspace(offset) => base + offset,
            Self::Schedule(address) => address.get(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ScalarPass {
    Coefficients {
        partials: u64,
    },
    Fold {
        output: (u64, u64),
        challenge: u64,
        partials: Option<u64>,
    },
}

impl ScalarPass {
    pub(super) fn partials(self) -> Option<u64> {
        match self {
            Self::Coefficients { partials } => Some(partials),
            Self::Fold { partials, .. } => partials,
        }
    }
}

/// Elements of the affine params bank before `κ̄_1`: `a`, `b` and the counter.
pub(super) const AFFINE_PARAMS: u64 = 3;
/// Bytes of one round record or one block's partial record.
pub(super) const RECORD_BYTES: u64 = 64;
/// Bytes of a scalar round record or one scalar partial record.
pub(super) const SCALAR_RECORD_BYTES: u64 = 32;
/// The Φ column pairs of a bridge weight's tables.
pub(super) const PHI_ELEMENTS: u64 = 256;

impl ArenaLaunch {
    pub(super) fn name(&self) -> &'static str {
        match self {
            Self::Transform { .. } => "binary_jolt_launch_whir_transform",
            Self::TransformMerkle { .. } => "binary_jolt_launch_whir_transform_merkle",
            Self::MerkleBottom { .. } => "binary_jolt_launch_whir_merkle_bottom",
            Self::MerkleBand { .. } => "binary_jolt_launch_whir_merkle_band",
            Self::Samples { .. } => "binary_jolt_launch_whir_sample_answers",
            Self::Reduce { .. } => "binary_jolt_launch_whir_reduce",
            Self::Regenerate { .. } => "binary_jolt_launch_whir_regenerate",
            Self::Digests { .. } => "binary_jolt_launch_whir_digest_gather",
            Self::Grind { .. } => "binary_jolt_launch_whir_grind",
            Self::BridgeTables { .. } => "binary_jolt_launch_whir_bridge_tables",
            Self::BridgeWeight { .. } => "binary_jolt_launch_whir_bridge_weight",
            Self::ExpandSamples { .. } => "binary_jolt_launch_whir_expand_samples",
            Self::Affine { folded: None, .. } => "binary_jolt_launch_whir_affine_coefficients",
            Self::Affine { record: None, .. } => "binary_jolt_launch_whir_affine_fold",
            Self::Affine { .. } => "binary_jolt_launch_whir_affine_fold_coefficients",
            Self::Scalar {
                pass: ScalarPass::Coefficients { .. },
                ..
            } => "binary_jolt_launch_whir_coefficients",
            Self::Scalar {
                pass: ScalarPass::Fold { partials: None, .. },
                ..
            } => "binary_jolt_launch_whir_dense_fold",
            Self::Scalar { .. } => "binary_jolt_launch_whir_dense_fold_coefficients",
            Self::ScalarReduce { .. } => "binary_jolt_launch_whir_reduce",
            Self::GatherOracle { .. } => "binary_jolt_launch_whir_oracle_gather",
            Self::Zero { .. } => "binary_jolt_launch_whir_zero",
            Self::Scatter { .. } => "binary_jolt_launch_whir_scatter",
            Self::Transpose { .. } => "binary_jolt_launch_whir_transpose",
            Self::Merge { .. } => "binary_jolt_launch_whir_merge",
            Self::Interleave { .. } => "binary_jolt_launch_whir_interleave",
            Self::SampleWeight { .. } => "binary_jolt_launch_whir_sample_weight",
        }
    }

    /// Every WHIR range the kernel reads or writes, as its assigned region and
    /// `(offset, bytes)`. The first transform pass, whose highest layer is the top
    /// of the `message_log` message, reads the rows; later passes read the codeword.
    /// Commitment samples run after the tree and use the dead codeword region.
    /// The schedule admits its record slots separately.
    pub(super) fn spans(&self, message_log: u32) -> Vec<(Bank, u64, u64)> {
        let samples = OOD_SAMPLES as u64 * 16;
        match *self {
            Self::Transform {
                codeword,
                bases,
                message,
                message_len,
                code_len,
                bases_len,
                high,
                ..
            } => {
                let source = if high + 1 == message_log {
                    Bank::Rows
                } else {
                    Bank::Codeword
                };
                vec![
                    (Bank::Codeword, codeword, code_len * 16),
                    (Bank::Scratch, bases, bases_len * 16),
                    (source, message, message_len * 16),
                ]
            }
            Self::TransformMerkle {
                codeword,
                bases,
                message,
                nodes,
                message_len,
                code_len,
                bases_len,
                leaves,
                high,
                ..
            } => {
                let source = if high + 1 == message_log {
                    Bank::Rows
                } else {
                    Bank::Codeword
                };
                vec![
                    (Bank::Codeword, codeword, code_len * 16),
                    (Bank::Scratch, bases, bases_len * 16),
                    (source, message, message_len * 16),
                    (Bank::Tree, nodes, (2 * leaves - 1) * DIGEST_BYTES),
                ]
            }
            Self::MerkleBottom {
                codeword,
                nodes,
                leaves,
                leaf_words,
                ..
            } => vec![
                (Bank::Codeword, codeword, leaves * leaf_words * 8),
                (Bank::Tree, nodes, (2 * leaves - 1) * DIGEST_BYTES),
            ],
            Self::MerkleBand {
                nodes, nodes_len, ..
            } => vec![(Bank::Tree, nodes, nodes_len * DIGEST_BYTES)],
            Self::Samples {
                message,
                tables,
                partials,
                len,
                low_len,
                high_len,
                blocks,
            } => vec![
                (Bank::Rows, message, len * 16),
                (Bank::Codeword, tables, (low_len + high_len) * samples),
                (Bank::Codeword, partials, u64::from(blocks) * samples),
            ],
            Self::Reduce {
                partials,
                answers,
                len,
            } => vec![
                (Bank::Codeword, partials, len * samples),
                (Bank::Codeword, answers, samples),
            ],
            Self::Regenerate {
                message,
                tables,
                steps,
                positions,
                leaves,
                log_positions,
                queries,
                ..
            } => vec![
                (Bank::Rows, message, LEAF_BYTES << log_positions),
                (Bank::OpenTables, tables.offset, tables.bytes),
                (
                    Bank::OpenSteps,
                    steps,
                    u64::from(log_positions.max(2) - 1) * 16,
                ),
                (Bank::OpenIndices, positions, u64::from(queries) * 8),
                (Bank::Groups, leaves, u64::from(queries) * LEAF_BYTES),
            ],
            Self::Digests {
                nodes,
                nodes_len,
                indices,
                indices_len,
                output,
                count,
                ..
            } => vec![
                (Bank::Tree, nodes, nodes_len * DIGEST_BYTES),
                (Bank::OpenIndices, indices, indices_len * 8),
                (Bank::OpenDigests, output, count * DIGEST_BYTES),
            ],
            Self::Grind {
                predicate, control, ..
            } => vec![
                (Bank::OpenGrind, predicate, GRIND_INPUT_WORDS as u64 * 8),
                (Bank::OpenGrind, control, GRIND_CONTROL_WORDS as u64 * 8),
            ],
            Self::BridgeTables {
                inputs,
                tables,
                log_rows,
                points,
            } => {
                let bytes = u64::from(points) * 16;
                let split = (1_u64 << (log_rows / 2)) + (1_u64 << log_rows.div_ceil(2));
                vec![
                    (Bank::OpenAffine, inputs, bytes * (u64::from(log_rows) + 3)),
                    (Bank::OpenTables, tables, bytes * (PHI_ELEMENTS + split)),
                ]
            }
            Self::BridgeWeight {
                tables,
                weight,
                pairs,
                low_len,
                two_points,
                sample_low,
                sample_high,
                samples,
                ..
            } => {
                let sampled = u64::from(samples) * (sample_low + sample_high);
                let entries = (1 + u64::from(two_points))
                    * (PHI_ELEMENTS + low_len + pairs / low_len.max(1))
                    + sampled;
                vec![
                    (Bank::OpenTables, tables, entries * 16),
                    (Bank::OpenFold, weight, 2 * pairs * 16),
                ]
            }
            Self::ExpandSamples {
                factors,
                high_tables,
                lower,
                upper,
                samples,
                ..
            } => {
                let samples = u64::from(samples) * 16;
                vec![
                    (Bank::OpenFold, factors, samples * (lower + upper)),
                    (Bank::OpenTables, high_tables, samples * lower * upper),
                ]
            }
            Self::Affine {
                message,
                from_rows,
                weight,
                folded,
                record,
                params,
                lanes,
                held,
                log_rows,
                blocks,
                ..
            } => {
                let bytes = (lanes << log_rows) * 16;
                let source = if from_rows {
                    Bank::Rows
                } else {
                    Bank::OpenFold
                };
                let mut spans = vec![
                    (source, message, bytes),
                    (Bank::OpenFold, weight, bytes),
                    (
                        Bank::OpenAffine,
                        params,
                        (AFFINE_PARAMS + u64::from(log_rows)) * 16,
                    ),
                ];
                if let Some(output) = folded {
                    spans.extend([
                        (Bank::OpenAffine, output.overflow, held * lanes * 16),
                        (Bank::OpenFold, output.message, bytes / 2),
                        (Bank::OpenFold, output.weight, bytes / 2),
                        (
                            Bank::OpenAffine,
                            output.folded_overflow,
                            (held + 1) * (lanes / 2) * 16,
                        ),
                    ]);
                }
                if let Some(record) = record {
                    if matches!(record.target, AffineRecordTarget::Workspace(_)) {
                        spans.push((Bank::OpenAffine, record.target.address(0), RECORD_BYTES));
                    }
                    if let Some(partials) = record.partials {
                        spans.push((Bank::OpenAffine, partials, u64::from(blocks) * RECORD_BYTES));
                    }
                }
                spans
            }
            Self::Scalar {
                message,
                from_rows,
                weight,
                pass,
                len,
                blocks,
            } => {
                let bytes = len * 16;
                let source = if from_rows {
                    Bank::Rows
                } else {
                    Bank::OpenFold
                };
                let mut spans = vec![(source, message, bytes), (Bank::OpenFold, weight, bytes)];
                if let ScalarPass::Fold {
                    output, challenge, ..
                } = pass
                {
                    spans.extend([
                        (Bank::OpenFold, output.0, bytes / 2),
                        (Bank::OpenFold, output.1, bytes / 2),
                        (Bank::OpenAffine, challenge, 16),
                    ]);
                }
                if let Some(partials) = pass.partials() {
                    spans.push((
                        Bank::OpenAffine,
                        partials,
                        u64::from(blocks) * SCALAR_RECORD_BYTES,
                    ));
                }
                spans
            }
            Self::ScalarReduce {
                partials,
                record,
                blocks,
            } => vec![
                (
                    Bank::OpenAffine,
                    partials,
                    u64::from(blocks) * SCALAR_RECORD_BYTES,
                ),
                (Bank::OpenAffine, record, SCALAR_RECORD_BYTES),
            ],
            Self::GatherOracle {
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
                ..
            } => vec![
                (Bank::Codeword, codeword, code_words * 8),
                (Bank::Tree, tree, nodes * DIGEST_BYTES),
                (Bank::OpenIndices, indices, (queries + siblings) * 8),
                (
                    Bank::Groups,
                    leaf_output,
                    queries * u64::from(leaf_words) * 8,
                ),
                (Bank::OpenDigests, digest_output, siblings * DIGEST_BYTES),
            ],
            Self::Zero {
                domain, domain_len, ..
            } => vec![(Bank::OpenFold, domain, domain_len * 16)],
            Self::Scatter {
                domain,
                positions,
                coefficients,
                bases,
                domain_len,
                count,
                bases_len,
                ..
            } => vec![
                (Bank::OpenFold, domain, domain_len * 16),
                (Bank::OpenTables, positions, count * 8),
                (Bank::OpenTables, coefficients, count * 16),
                (Bank::OpenTables, bases, bases_len * 16),
            ],
            Self::Transpose {
                domain,
                bases,
                domain_len,
                bases_len,
                ..
            } => vec![
                (Bank::OpenFold, domain, domain_len * 16),
                (Bank::OpenTables, bases, bases_len * 16),
            ],
            Self::Merge {
                scale,
                domain,
                weight,
                domain_len,
                message_len,
                ..
            } => vec![
                (Bank::OpenFold, domain, domain_len * 16),
                (
                    if scale.is_some() {
                        Bank::StaticWeight
                    } else {
                        Bank::OpenFold
                    },
                    weight,
                    message_len * 16,
                ),
            ],
            Self::Interleave {
                source,
                target,
                even,
                odd,
                even_len,
                odd_len,
                half,
                ..
            } => vec![
                (Bank::OpenFold, target, half * 32),
                (Bank::OpenFold, even, even_len * 16),
                (source, odd, odd_len * 16),
            ],
            Self::SampleWeight {
                tables,
                weight,
                len,
                sample_low,
                sample_high,
                samples,
                ..
            } => vec![
                (
                    Bank::OpenTables,
                    tables,
                    u64::from(samples) * (sample_low + sample_high) * 16,
                ),
                (Bank::OpenFold, weight, len * 16),
            ],
        }
    }

    /// Whether the operation requires pairwise disjoint argument ranges.
    pub(super) fn disjoint(&self) -> bool {
        matches!(
            self,
            Self::BridgeTables { .. }
                | Self::Regenerate { .. }
                | Self::BridgeWeight { .. }
                | Self::ExpandSamples { .. }
                | Self::Affine { .. }
                | Self::Scalar { .. }
                | Self::ScalarReduce { .. }
                | Self::GatherOracle { .. }
                | Self::Merge { .. }
                | Self::Interleave { .. }
                | Self::SampleWeight { .. }
        )
    }
}
