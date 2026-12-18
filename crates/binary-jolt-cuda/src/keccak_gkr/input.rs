//! Map a joint domain to two block-aligned prefixes without materializing the gap.

use binary_jolt_keccak::{Shape, Witness};
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use jolt_field::F128;

#[cfg(feature = "cuda")]
use super::CudaDriver;
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use super::HostDriver;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use super::KeccakGkrBackend;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use crate::device::DeviceTable;

use super::launch::{Address, Driver};
use super::{Groups, KeccakGkrError, KeccakGkrInputs, BLOCK, LANES};

type State = [u64; LANES];

pub(super) fn partition_counts(
    shape: Shape,
    short: Option<usize>,
    sponge: Option<usize>,
) -> Result<[usize; 2], KeccakGkrError> {
    match (short, sponge) {
        (Some(a), Some(b)) if shape.n() >= 2 * BLOCK => Ok([a, b]),
        (Some(n), None) | (None, Some(n)) => Ok(Groups::single(shape.n(), n)),
        _ => Err(KeccakGkrError::Partitions),
    }
}

enum Source<'a> {
    Committed(&'a Witness),
    Slices([&'a [State]; 2]),
}

pub(super) struct Lanes<'a> {
    pub shape: Shape,
    pub counts: [usize; 2],
    source: Source<'a>,
}

impl<'a> Lanes<'a> {
    pub(super) fn new(inputs: KeccakGkrInputs<'a>) -> Result<Self, KeccakGkrError> {
        match inputs {
            KeccakGkrInputs::Witness(witness) => {
                let shape = witness.shape();
                let width = (shape.n() / 2).max(BLOCK);
                let mut counts = [0; 2];
                for (i, word) in witness.committed().take(LANES * shape.n()).enumerate() {
                    if word != 0 {
                        let index = i % shape.n();
                        let count = &mut counts[index / width];
                        *count = (*count).max(index % width + 1);
                    }
                }
                Ok(Self {
                    shape,
                    counts,
                    source: Source::Committed(witness),
                })
            }
            KeccakGkrInputs::Permutations { shape, inputs } => Self::single(shape, inputs),
            KeccakGkrInputs::Partitions {
                shape,
                short,
                sponge,
            } => match (short, sponge) {
                (Some(a), Some(b)) => Ok(Self {
                    shape,
                    counts: partition_counts(shape, Some(a.len()), Some(b.len()))?,
                    source: Source::Slices([a, b]),
                }),
                (Some(inputs), None) | (None, Some(inputs)) => Self::single(shape, inputs),
                (None, None) => Err(KeccakGkrError::Partitions),
            },
        }
    }

    fn single(shape: Shape, inputs: &'a [State]) -> Result<Self, KeccakGkrError> {
        let counts = partition_counts(shape, Some(inputs.len()), None)?;
        let (a, b) = inputs.split_at(counts[0]);
        Ok(Self {
            shape,
            counts,
            source: Source::Slices([a, b]),
        })
    }

    pub(super) fn upload(
        &self,
        driver: &mut dyn Driver,
        mut dst: Address,
    ) -> Result<(), KeccakGkrError> {
        // Bound the driver's retained host copies even for multi-GiB uploads.
        const CHUNK: usize = 64 * BLOCK;
        let mut bytes = Vec::new();
        for (half, count) in self.counts.into_iter().enumerate() {
            for start in (0..count).step_by(CHUNK) {
                let n = (count - start).min(CHUNK);
                bytes.clear();
                match &self.source {
                    Source::Slices(parts) => bytes.extend(
                        parts[half][start..start + n]
                            .iter()
                            .flatten()
                            .flat_map(|w| w.to_le_bytes()),
                    ),
                    Source::Committed(witness) => {
                        bytes.resize(n * size_of::<State>(), 0);
                        for lane in 0..LANES {
                            let offset =
                                lane * self.shape.n() + half * (self.shape.n() / 2) + start;
                            for (i, word) in witness.committed().skip(offset).take(n).enumerate() {
                                let index = (i * LANES + lane) * 8;
                                bytes[index..index + 8].copy_from_slice(&word.to_le_bytes());
                            }
                        }
                    }
                }
                driver.upload(dst + (start * size_of::<State>()) as u64, &bytes)?;
                driver.synchronize()?;
            }
            dst += (count.div_ceil(BLOCK) * BLOCK * size_of::<State>()) as u64;
        }
        Ok(())
    }
}

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
impl KeccakGkrBackend {
    /// Seed the joint table and open the final permutation lanes at the low routing point.
    pub(crate) fn shared(
        ordinal: i32,
        shape: Shape,
        inputs: &[&[State]],
        point: &[F128],
        arena: Option<DeviceTable<u8>>,
    ) -> Result<(Self, Vec<[F128; LANES]>), KeccakGkrError> {
        if !(1..=2).contains(&inputs.len())
            || point.len() != shape.n_log() - (inputs.len() - 1)
            || inputs.iter().any(|part| part.len() > 1 << point.len())
        {
            return Err(KeccakGkrError::Partitions);
        }
        let mut packed;
        let source = match inputs {
            [single] => KeccakGkrInputs::Permutations {
                shape,
                inputs: single,
            },
            [short, sponge] if shape.n() == BLOCK => {
                // Both 256-row corners share one transpose block.
                packed = short.to_vec();
                packed.resize(BLOCK / 2, [0; LANES]);
                packed.extend_from_slice(sponge);
                KeccakGkrInputs::Permutations {
                    shape,
                    inputs: &packed,
                }
            }
            [short, sponge] => KeccakGkrInputs::Partitions {
                shape,
                short: Some(short),
                sponge: Some(sponge),
            },
            _ => return Err(KeccakGkrError::Partitions),
        };
        #[cfg(feature = "cuda")]
        let driver = Box::new(match arena {
            Some(table) => CudaDriver::in_arena(table),
            None => CudaDriver::open(ordinal)?,
        });
        #[cfg(not(feature = "cuda"))]
        let driver = {
            let _ = ordinal;
            Box::new(HostDriver::new(arena)?)
        };
        let mut backend = Self::seed(driver, source, Some(point))?;
        let outputs = backend.download_field(
            backend.buffers.opening + size_of::<[F128; LANES]>() as u64,
            LANES * inputs.len(),
        )?;
        Ok((backend, outputs.as_chunks::<LANES>().0.to_vec()))
    }
}
