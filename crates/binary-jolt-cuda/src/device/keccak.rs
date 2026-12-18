//! The device planner and the GKR kernels use the same block packing and buffer offsets.

use binary_jolt_verifier::chains::Chains;
use binary_jolt_verifier::statement::{FamilyDescriptor, KeccakPortFamily};

use super::Refusal;

pub(crate) const LANES: usize = 25;
pub(crate) const BLOCK: usize = 512;
pub(crate) const BLOCK_WORDS: usize = 8;
pub(crate) const FIELD_BYTES: usize = 16;
pub(crate) const SKIP: usize = 4;
pub(crate) const BITS: usize = 1600;
pub(crate) const POINTS: usize = 81;

/// Prefix lengths in each half of a logical block domain. One extra block
/// represents every omitted group in a segment.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Groups {
    pub blocks: u32,
    pub first: u32,
    pub second: u32,
    pub stored: u32,
}

#[cfg_attr(
    not(any(feature = "cuda", feature = "test-utils")),
    expect(dead_code, reason = "planning needs only the final extent")
)]
/// Preallocated device buffers, by role.
pub(crate) struct Buffers {
    pub extent: u64,
    pub embed: u64,
    pub point: u64,
    pub weights: u64,
    pub constants: u64,
    pub powers: u64,
    pub nibbles: u64,
    pub eq: u64,
    pub out: u64,
    pub sums: u64,
    pub rows: [u64; 2],
    pub opening_point: u64,
    pub opening_eq: u64,
    pub opening: u64,
}

impl Groups {
    fn new(blocks: u32, first: u32, second: u32) -> Self {
        let live = first + second;
        Self {
            blocks,
            first,
            second,
            stored: live + u32::from(live < blocks),
        }
    }

    pub(crate) fn folded(self) -> Self {
        if self.blocks <= 2 {
            // From here on pairs may cross segment boundaries. No two
            // segments share a padding state.
            Self::new(1, 1, 0)
        } else {
            Self::new(
                self.blocks / 2,
                self.first.div_ceil(2),
                self.second.div_ceil(2),
            )
        }
    }

    pub(crate) fn for_counts(n: usize, counts: [usize; 2]) -> Option<Self> {
        let blocks = n / BLOCK;
        if counts[0] > (n / 2).max(BLOCK) || counts[1] > blocks / 2 * BLOCK {
            return None;
        }
        Some(Self::new(
            u32::try_from(blocks).ok()?,
            u32::try_from(counts[0].div_ceil(BLOCK)).ok()?,
            u32::try_from(counts[1].div_ceil(BLOCK)).ok()?,
        ))
    }

    pub(crate) fn single(n: usize, count: usize) -> [usize; 2] {
        let first = count.min((n / 2).max(BLOCK));
        [first, count - first]
    }

    pub(crate) fn layout(
        self,
        base: u64,
        n_log: usize,
        segments: usize,
        y_vars: usize,
    ) -> Result<(Buffers, usize), usize> {
        let a = 2 * self.stored as usize * segments;
        let b = if self.blocks == 1 {
            segments
        } else {
            2 * self.folded().stored as usize * segments
        };
        let mut bytes = 0usize;
        let mut region = |fields: usize| {
            let address = base.checked_add(bytes as u64).ok_or(bytes)?;
            bytes = fields
                .checked_mul(FIELD_BYTES)
                .and_then(|n| bytes.checked_add(n))
                .ok_or(fields)?;
            Ok::<_, usize>(address)
        };
        let stored = self.stored as usize;
        let buffers = Buffers {
            extent: region(
                segments * stored * BITS * BLOCK_WORDS * size_of::<u64>() / FIELD_BYTES,
            )?,
            rows: [region(a * BITS)?, region(b * BITS)?],
            embed: region(512 * size_of::<u32>() / FIELD_BYTES)?,
            point: region(y_vars)?,
            weights: region(BITS)?,
            constants: region(BITS)?,
            powers: region(6 * 256)?,
            nibbles: region(64 * 16)?,
            eq: region((1 << (y_vars - SKIP + 1)) - 1)?,
            out: region(POINTS)?,
            sums: region(3)?,
            opening_point: region(n_log)?,
            opening_eq: region(stored * BLOCK_WORDS)?,
            opening: region(16 * 64 * LANES * segments)?,
        };
        let _end = base.checked_add(bytes as u64).ok_or(bytes)?;
        Ok((buffers, bytes))
    }
}

pub(super) fn capacity(
    chains: Chains<'_>,
    families: &FamilyDescriptor,
) -> Result<Option<usize>, Refusal> {
    let Some(shape) = chains.keccak_shape() else {
        return Ok(None);
    };
    // Execution trims each partition to its live prefix. The declared capacity
    // bounds that prefix even when the next dispatch has more live records.
    let count = |port: &KeccakPortFamily| {
        usize::try_from(port.shape.capacity()).map_err(|_| Refusal::Overflow)
    };
    let n = shape.n();
    let counts = match families.keccak_ports() {
        [single] => Groups::single(n, count(single)?),
        // The two 256-row corners share one transpose block.
        [_, _] if n == BLOCK => [BLOCK, 0],
        [a, b] => [count(a)?, count(b)?],
        _ => return Err(Refusal::Overflow),
    };
    let groups = Groups::for_counts(n, counts).ok_or(Refusal::Overflow)?;
    let (_, bytes) = groups
        .layout(0, shape.n_log(), shape.segments(), shape.y_vars())
        .map_err(|_| Refusal::Overflow)?;
    Ok(Some(bytes))
}
