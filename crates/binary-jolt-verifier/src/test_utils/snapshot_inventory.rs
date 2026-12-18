use crate::{
    continuation::{Role, CHUNK_SEAL_FIELDS},
    snapshot::SnapshotIdentity,
    whir::{
        error::WhirError,
        merkle::sibling_bound,
        params::{LevelKind, Queries, Schedule},
    },
};
use binary_jolt_transcript::LANE_RATE_BYTES;
use jolt_field::{CanonicalBytes, F128};

/// Transcript work from snapshot-specific fields and phases.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotDuplex {
    pub roots: usize,
    pub absorb_bytes: usize,
    pub squeeze_bytes: usize,
    pub squeeze_phases: usize,
    pub squeeze_blocks: usize,
    pub max_phase_blocks: usize,
}

impl SnapshotDuplex {
    pub fn absorbed_blocks_upper_bound(&self) -> usize {
        // Each squeeze can terminate one absorb run and introduce lane padding.
        self.absorb_bytes.div_ceil(LANE_RATE_BYTES) + self.squeeze_phases
    }

    fn squeeze(&mut self, bytes: usize) {
        let blocks = bytes.div_ceil(LANE_RATE_BYTES);
        self.squeeze_bytes += bytes;
        self.squeeze_phases += 1;
        self.squeeze_blocks += blocks;
        self.max_phase_blocks = self.max_phase_blocks.max(blocks);
    }
}

pub fn chunk_seal_inventory() -> SnapshotDuplex {
    let mut work = SnapshotDuplex {
        ..SnapshotDuplex::default()
    };
    work.squeeze(CHUNK_SEAL_FIELDS * F128::NUM_BYTES);
    work
}

/// Snapshot contributions to the chunk transcript. The outgoing column draw
/// shares a squeeze phase with the value batch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotChunkContributions {
    pub roots: usize,
    pub absorb_bytes: usize,
    pub column_squeeze_bytes: usize,
    pub seal_squeeze_bytes: usize,
}

/// Counts for one chunk and its incoming cut, if present. Both endpoints use
/// exponent `s`; for different exponents, price each endpoint at its own size.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotInventory {
    pub chunk: SnapshotChunkContributions,
    /// One canonical session evaluation, including the verifier's replay.
    pub commit: SnapshotDuplex,
    pub certificate: SnapshotDuplex,
    pub commit_samples: usize,
    pub later_samples: usize,
    pub chunk_sample_bytes: usize,
    pub certificate_sample_bytes: usize,
    pub sample_weight_coordinates: usize,
    pub position_words: usize,
    pub exhaustive_leaf_reads: usize,
    pub leaf_hashes: usize,
    pub node_hashes: usize,
    pub sibling_digests: usize,
    pub merkle_permutations: usize,
}

/// Admitted snapshot schedules through the endpoint cap, including smaller endpoints.
pub fn snapshot_inventories(
    role: Role,
    maximum_exponent: u8,
) -> impl Iterator<Item = Result<SnapshotInventory, WhirError>> {
    (0..=maximum_exponent)
        .filter_map(|n| SnapshotIdentity::geometry_of(n).ok())
        .map(move |geometry| snapshot_inventory(role, geometry.log_rows))
}

/// Counts each root occurrence and bounds completed verifier work before
/// deduplication of repeated sessions. For whole-run registration, charge the
/// canonical session once per distinct geometry and root.
pub fn snapshot_inventory(role: Role, s: usize) -> Result<SnapshotInventory, WhirError> {
    let schedule = Schedule::snapshot(s)?;
    let mut work = SnapshotInventory::default();
    let endpoints = usize::from(role.has_input()) + usize::from(role.has_output());
    let sample_bytes = 16 * schedule.commit_samples();
    work.chunk.roots = endpoints;
    work.chunk_sample_bytes = endpoints * sample_bytes;
    work.chunk.absorb_bytes = endpoints * (8 + 32 + sample_bytes + 16 * 256);
    work.chunk.column_squeeze_bytes = endpoints * 16 * 8;
    if endpoints != 0 {
        let seal = chunk_seal_inventory();
        work.chunk.absorb_bytes += seal.absorb_bytes;
        work.chunk.seal_squeeze_bytes = seal.squeeze_bytes;
    }
    if !role.has_input() {
        return Ok(work);
    }

    work.commit.roots = 1;
    work.commit.absorb_bytes = 32 + 8 + 32 + sample_bytes;
    work.commit_samples = schedule.commit_samples();
    if sample_bytes != 0 {
        work.commit.squeeze(sample_bytes);
    }
    let cert = &mut work.certificate;
    cert.roots = schedule.levels().len();
    // ID, key, cut, exponent, root, samples, ordered requests, seals.
    cert.absorb_bytes = 176 + sample_bytes + 2 * 16 * (s + 257);
    work.certificate_sample_bytes = sample_bytes;
    work.sample_weight_coordinates = schedule.mu() * work.commit_samples;
    cert.absorb_bytes += 8;
    if sample_bytes == 0 {
        cert.squeeze(8 + 3 * 16);
    } else {
        cert.squeeze(8 + 4 * 16);
    }

    for (i, level) in schedule.levels().iter().enumerate() {
        let johnson = level.kind == LevelKind::Johnson;
        if let Some(previous) = i.checked_sub(1).and_then(|p| schedule.levels().get(p)) {
            let nonce = 8 * usize::from(previous.next_batch_grind_bits.is_some());
            cert.absorb_bytes += nonce;
            cert.squeeze(nonce + 16 * (1 + usize::from(johnson)));
        }
        for grind in &level.fold_grind_bits {
            let nonce = 8 * usize::from(grind.is_some());
            cert.absorb_bytes += 32 * (1 + usize::from(johnson)) + nonce;
            cert.squeeze(nonce + 16 * (1 + usize::from(johnson)));
        }
        cert.absorb_bytes += if i + 1 == schedule.levels().len() {
            16 * (1 << schedule.res())
        } else {
            32
        } + 16 * level.overflow_len();

        let samples = schedule.samples_after(i);
        if samples != 0 {
            work.later_samples += samples;
            work.certificate_sample_bytes += 16 * samples;
            work.sample_weight_coordinates += samples * level.c;
            cert.squeeze(16 * samples);
            cert.absorb_bytes += 16 * samples;
        }
        let domain = 1 << level.d;
        let leaves = match level.queries {
            Queries::All => {
                work.exhaustive_leaf_reads += domain;
                domain
            }
            Queries::Count(count) => {
                let count = count as usize;
                work.position_words += count;
                let nonce = 8 * usize::from(level.grind_bits.is_some());
                cert.absorb_bytes += nonce;
                cert.squeeze(nonce + 16 * count.div_ceil(4));
                work.sibling_digests += sibling_bound(level.d, count.min(domain / 2))
                    .ok_or(WhirError::InvalidSchedule { level: i })?;
                count.min(domain)
            }
        };
        // The active parents at height h number at most min(leaves, 2^(d-h)).
        let nodes: usize = (0..level.d).map(|h| leaves.min(1 << h)).sum();
        work.leaf_hashes += leaves;
        work.node_hashes += nodes;
        // SHA3-256 pads even an exact multiple of its 136-byte rate.
        work.merkle_permutations +=
            leaves * crate::hash_suite::digest_blocks(level.leaf_bytes) + nodes;
    }
    for grind in &schedule.parameters().closing_grind_bits {
        let nonce = 8 * usize::from(grind.is_some());
        cert.absorb_bytes += 32 + nonce;
        cert.squeeze(16 + nonce);
    }
    Ok(work)
}

#[cfg(test)]
mod tests {
    use super::*;

    // roots, later samples, sample bytes, weight coordinates, position words,
    // exhaustive reads, leaf hashes, node hashes, siblings, SHA3 blocks,
    // absorb bytes, squeeze bytes, squeeze phases, squeeze blocks, max phase blocks.
    const CERTIFICATES: [[usize; 15]; 27] = [
        [1, 0, 0, 0, 0, 8, 8, 7, 0, 15, 8728, 152, 5, 5, 1],
        [1, 0, 0, 0, 0, 8, 8, 7, 0, 15, 8800, 176, 6, 6, 1],
        [1, 0, 0, 0, 0, 16, 16, 15, 0, 31, 8936, 200, 7, 7, 1],
        [1, 0, 0, 0, 0, 16, 16, 15, 0, 47, 9008, 224, 8, 8, 1],
        [1, 0, 0, 0, 0, 16, 16, 15, 0, 79, 9080, 248, 9, 9, 1],
        [1, 0, 0, 0, 0, 32, 32, 31, 0, 159, 9280, 272, 10, 10, 1],
        [1, 0, 0, 0, 0, 64, 64, 63, 0, 319, 9608, 296, 11, 11, 1],
        [1, 0, 0, 0, 0, 128, 128, 127, 0, 639, 10192, 320, 12, 12, 1],
        [1, 0, 0, 0, 0, 256, 256, 255, 0, 1279, 11288, 344, 13, 13, 1],
        [
            1, 0, 32, 26, 252, 0, 252, 507, 256, 1515, 13688, 1480, 15, 22, 8,
        ],
        [
            1, 0, 32, 28, 238, 0, 238, 731, 494, 1683, 17856, 1456, 16, 23, 8,
        ],
        [
            1, 0, 32, 30, 229, 0, 229, 942, 714, 1858, 26120, 1448, 17, 24, 8,
        ],
        [
            2, 2, 64, 54, 301, 0, 301, 1586, 1287, 2562, 14128, 1888, 21, 30, 8,
        ],
        [
            2, 2, 64, 58, 297, 0, 297, 1867, 1572, 2830, 18296, 1896, 22, 31, 8,
        ],
        [
            2, 2, 64, 62, 296, 0, 296, 2083, 1789, 3117, 18416, 1936, 23, 32, 8,
        ],
        [
            3, 4, 96, 88, 340, 0, 340, 2825, 2488, 3828, 14568, 2264, 27, 37, 8,
        ],
        [
            3, 4, 96, 94, 337, 0, 337, 3141, 2807, 4132, 18736, 2272, 28, 37, 7,
        ],
        [
            3, 4, 96, 98, 330, 0, 330, 3303, 2976, 4399, 14808, 2296, 29, 38, 7,
        ],
        [
            3, 4, 96, 104, 329, 0, 329, 3624, 3298, 4718, 18976, 2320, 30, 39, 7,
        ],
        [
            4, 6, 128, 130, 355, 0, 355, 4243, 3892, 5359, 13128, 2584, 34, 43, 7,
        ],
        [
            4, 6, 128, 138, 352, 0, 352, 4565, 4217, 5703, 13248, 2624, 35, 44, 7,
        ],
        [
            4, 6, 128, 146, 352, 0, 352, 4917, 4569, 6055, 15368, 2648, 36, 45, 7,
        ],
        [
            4, 6, 128, 154, 352, 0, 352, 5269, 4921, 6407, 19536, 2672, 37, 46, 7,
        ],
        [
            5, 8, 160, 182, 373, 0, 373, 5925, 5557, 7084, 13688, 2920, 41, 50, 7,
        ],
        [
            5, 8, 160, 192, 371, 0, 371, 6270, 5904, 7446, 13808, 2944, 42, 51, 7,
        ],
        [
            5, 8, 160, 202, 371, 0, 371, 6641, 6275, 7817, 15928, 2968, 43, 52, 7,
        ],
        [
            5, 8, 160, 212, 371, 0, 371, 7012, 6646, 8188, 20096, 2992, 44, 53, 7,
        ],
    ];

    // keep: (c) The resource envelope is pinned for every snapshot size and role
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "all rows have admitted snapshot dimensions"
    )]
    fn u4_snapshot_resource_counts_are_pinned() {
        for (s, row) in (3..=29).zip(CERTIFICATES) {
            let samples = if s >= 12 { 2 } else { 0 };
            for (role, endpoints, incoming) in [
                (Role::Single, 0, false),
                (Role::First, 1, false),
                (Role::Middle, 2, true),
                (Role::Last, 1, true),
            ] {
                let label = format!("{role:?} s={s}");
                let inventory = snapshot_inventory(role, s).unwrap();
                let seal = usize::from(endpoints != 0);
                assert_eq!(
                    inventory.chunk,
                    SnapshotChunkContributions {
                        roots: endpoints,
                        absorb_bytes: endpoints * (4136 + 16 * samples),
                        column_squeeze_bytes: 128 * endpoints,
                        seal_squeeze_bytes: 32 * seal,
                    },
                    "{label}"
                );
                assert_eq!(
                    inventory.chunk_sample_bytes,
                    endpoints * 16 * samples,
                    "{label}"
                );
                let expected_commit = if incoming {
                    SnapshotDuplex {
                        roots: 1,
                        absorb_bytes: 72 + 16 * samples,
                        squeeze_bytes: 16 * samples,
                        squeeze_phases: samples / 2,
                        squeeze_blocks: samples / 2,
                        max_phase_blocks: samples / 2,
                    }
                } else {
                    SnapshotDuplex::default()
                };
                assert_eq!(inventory.commit, expected_commit, "{label}");
                assert_eq!(
                    inventory.commit_samples,
                    usize::from(incoming) * samples,
                    "{label}"
                );
                let cert = &inventory.certificate;
                let actual = [
                    cert.roots,
                    inventory.later_samples,
                    inventory.certificate_sample_bytes,
                    inventory.sample_weight_coordinates,
                    inventory.position_words,
                    inventory.exhaustive_leaf_reads,
                    inventory.leaf_hashes,
                    inventory.node_hashes,
                    inventory.sibling_digests,
                    inventory.merkle_permutations,
                    cert.absorb_bytes,
                    cert.squeeze_bytes,
                    cert.squeeze_phases,
                    cert.squeeze_blocks,
                    cert.max_phase_blocks,
                ];
                assert_eq!(actual, if incoming { row } else { [0; 15] }, "{label}");
            }
        }
    }
}
