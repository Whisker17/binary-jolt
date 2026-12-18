//! Each exponent round sends its coefficients and then the nonce protecting
//! its challenge. The admitted schedule fixes both widths.

use super::{batch::Batch, BitzError};
#[cfg(any(test, feature = "test-utils"))]
use crate::bitz::proof::wire::Reader;
use crate::bitz::proof::wire::{write_nonce, write_values, WireBound};
use crate::{bitz::plan::Levels, chains::Chains, error::ProofDecodeError, grinding::GrindBits};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;

const VALUE_BYTES: usize = 16;

/// Checks the independent exponent fixture, leaving the following message alone.
#[cfg(any(test, feature = "test-utils"))]
pub fn read_prefix<T: FieldTranscript<F128>>(
    bytes: &[u8],
    levels: &Levels,
) -> Result<usize, ProofDecodeError> {
    use super::batch::ARITY;

    let batch = Batch::new(levels);
    let mut input = Reader::new(bytes);
    let checked = |bits: Result<u32, BitzError>| bits.map_err(|_| ProofDecodeError::ProofShape);
    if batch.column_log() != 0 {
        let _read = input.nonce(checked(batch.root_grind_bits::<T>())?)?;
    }
    let _read = input.take(batch.asserted_root_count() * VALUE_BYTES)?;
    if batch.slot_log() != 0 {
        let _read = input.nonce(checked(batch.slot_grind_bits::<T>())?)?;
    }
    for layer in batch.layers() {
        for round in 0..layer.parent_vars() {
            let _read = input.take(ARITY * VALUE_BYTES)?;
            let _read = input.nonce(checked(layer.round_grind_bits::<T>(round))?)?;
        }
        let _read = input.take(ARITY * VALUE_BYTES)?;
        let _read = input.nonce(checked(layer.child_grind_bits::<T>())?)?;
    }
    let _read = input.take(batch.forest_count() * VALUE_BYTES)?;
    Ok(input.position())
}

/// Fixed field width and bounded nonce groups for the admitted exponent levels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireShape {
    value_bytes: usize,
    nonces: Vec<(GrindBits, usize)>,
}

impl WireShape {
    pub(crate) fn new<T: FieldTranscript<F128>>(levels: &Levels) -> Result<Self, ProofDecodeError> {
        Self::with_ticks::<T>(levels, Chains::new(None, None))
    }

    pub(crate) fn with_ticks<T: FieldTranscript<F128>>(
        levels: &Levels,
        plan: Chains<'_>,
    ) -> Result<Self, ProofDecodeError> {
        let batch = Batch::new(levels);
        let values = usize::try_from(batch.sent_values_with_ticks(plan))
            .map_err(|_| ProofDecodeError::ProofShape)?;
        let sites = batch
            .grind_sites_with_ticks::<T>(plan)
            .map_err(|_| ProofDecodeError::ProofShape)?;
        Self::from_widths(
            values,
            sites.into_iter().map(|(_, bits, count)| (bits, count)),
        )
    }

    pub(crate) fn shared_rounds<T: FieldTranscript<F128>>(
        plan: Chains<'_>,
    ) -> Result<Self, ProofDecodeError> {
        let mut values = 0;
        let mut widths = Vec::new();
        for round in plan.ticks().flat_map(|tick| tick.shared_rounds::<T>()) {
            let (degree, bits) = round.map_err(|_| ProofDecodeError::ProofShape)?;
            values += degree;
            widths.push((bits, 1));
        }
        Self::from_widths(values, widths)
    }

    fn from_widths(
        values: usize,
        widths: impl IntoIterator<Item = (u32, usize)>,
    ) -> Result<Self, ProofDecodeError> {
        let value_bytes = values
            .checked_mul(VALUE_BYTES)
            .ok_or(ProofDecodeError::ProofShape)?;
        let mut nonces = Vec::new();
        for (bits, count) in widths {
            if bits != 0 {
                let bounded =
                    GrindBits::new(bits).ok_or(ProofDecodeError::GrindingDifficulty { bits })?;
                nonces.push((bounded, count));
            }
        }
        Ok(Self {
            value_bytes,
            nonces,
        })
    }

    /// Materializes the exponent wire schedule selected by the trusted image build.
    pub fn from_schedule(
        value_bytes: usize,
        groups: &[(u8, usize)],
    ) -> Result<Self, ProofDecodeError> {
        let nonces = groups
            .iter()
            .map(|&(bits, count)| {
                let bits = u32::from(bits);
                GrindBits::new(bits)
                    .map(|width| (width, count))
                    .ok_or(ProofDecodeError::GrindingDifficulty { bits })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            value_bytes,
            nonces,
        })
    }

    #[cfg(any(feature = "test-utils", not(target_os = "zkvm")))]
    pub(crate) fn image_source(&self) -> String {
        let groups: Vec<_> = self
            .nonces
            .iter()
            .map(|(width, count)| (width.get(), count))
            .collect();
        format!(
            "exponent::proof::WireShape::from_schedule({}, &{groups:?}).map_err(|_| plan::PlanError::Overflow)?",
            self.value_bytes,
        )
    }

    pub(crate) fn nonce_count(&self) -> Result<usize, ProofDecodeError> {
        self.nonces.iter().try_fold(0usize, |sum, &(_, count)| {
            sum.checked_add(count).ok_or(ProofDecodeError::Length)
        })
    }

    pub(crate) fn wire_bound(&self) -> Result<u64, ProofDecodeError> {
        let mut bound = WireBound::default();
        bound.append(u64::try_from(self.value_bytes).map_err(|_| ProofDecodeError::Length)?)?;
        bound.append(
            u64::try_from(self.nonce_count()?)
                .ok()
                .and_then(|n| n.checked_mul(size_of::<u64>() as u64))
                .ok_or(ProofDecodeError::Length)?,
        )?;
        Ok(bound.bytes())
    }

    pub(crate) fn value_count(&self) -> usize {
        self.value_bytes / VALUE_BYTES
    }

    pub(crate) fn read_prefix(&self, bytes: &[u8]) -> Result<usize, ProofDecodeError> {
        let len = usize::try_from(self.wire_bound()?).map_err(|_| ProofDecodeError::Length)?;
        let _read = bytes.get(..len).ok_or(ProofDecodeError::Truncated)?;
        Ok(len)
    }
}

#[derive(Default)]
pub struct ProofWriter(Vec<u8>);

impl ProofWriter {
    pub fn values(&mut self, values: &[F128]) {
        write_values(&mut self.0, values);
    }

    pub fn nonce(&mut self, bits: u32, nonce: Option<u64>) -> Result<(), BitzError> {
        write_nonce(&mut self.0, bits, nonce).map_err(|_| BitzError::Grind)
    }

    pub fn finish(self) -> Vec<u8> {
        self.0
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "codec fixtures and assertions fail by panicking"
)]
mod tests {
    use super::{read_prefix, ProofWriter, WireShape};
    use crate::{
        bitz::{
            exponent::batch::Batch,
            plan::{BitzVersion, Levels, R_LOG_LIMIT},
        },
        chains::Chains,
        error::ProofDecodeError,
        transcript::BinaryJoltTranscript,
    };
    use binary_jolt_keccak::Shape;
    use jolt_field::F128;

    // keep: (d) Shared widths and both native wire omissions implement the shared-round wire saving.
    #[test]
    fn shared_round_wire_savings_match_schedule() {
        let saving = |n: usize, y: usize| -> isize {
            let (n, y) = (n as isize, y as isize);
            if n <= y + 11 {
                2 * n - y
            } else {
                2 * y + 33 - n
            }
        };
        for k in Shape::MIN_LOG_INSTANCES..=Shape::MAX_LOG_INSTANCES {
            let shape = Shape::new(k, 12).unwrap();
            let y = shape.y_vars();
            for n in 1..=BitzVersion::DEFAULT.log_n_max {
                for r in 1..=n.min(R_LOG_LIMIT) {
                    let levels = Levels::checked(n, &[r], &BitzVersion::DEFAULT).unwrap();
                    let plan = Chains::new(Some(&levels), Some(shape));
                    let alone = WireShape::new::<BinaryJoltTranscript>(&levels).unwrap();
                    let bitz =
                        WireShape::with_ticks::<BinaryJoltTranscript>(&levels, plan).unwrap();
                    let shared = WireShape::shared_rounds::<BinaryJoltTranscript>(plan).unwrap();
                    let mut expected = 0;
                    for tick in plan.ticks() {
                        if let (Some(bitz), Some(keccak)) = (tick.bitz, tick.keccak) {
                            let n = bitz.parent_vars();
                            let before = 4 * n + shape.proof_len();
                            let after = tick.shared_degrees().sum::<usize>()
                                + shape.proof_len_with_ticks(1 << keccak);
                            assert_eq!(before as isize - after as isize, saving(n, y));
                            expected += saving(n, y);
                        }
                    }
                    let before = alone.value_count() + shape.proof_len();
                    let after = bitz.value_count()
                        + shape.proof_len_with_ticks(plan.ticked_keccak())
                        + shared.value_count();
                    assert_eq!(before as isize - after as isize, expected);
                }
            }
        }
        let y = Shape::new(24, 12).unwrap().y_vars();
        let largest = (0..=y + 11)
            .map(|first| (0..12).map(|j| saving(first + 2 * j, y)).sum::<isize>())
            .max();
        assert_eq!(largest, Some(420));
    }

    // keep: (e) Exponent prefixes reject truncation and noncanonical nonces
    #[test]
    fn prefix_checks_nonce_and_preserves_the_next_message() {
        let levels = Levels::checked(2, &[2], &BitzVersion::DEFAULT).unwrap();
        let batch = Batch::new(&levels);
        let layer = batch.layers().next().unwrap();
        assert_eq!(layer.parent_vars(), 0);
        let bits = layer.child_grind_bits::<BinaryJoltTranscript>().unwrap();
        assert_eq!(bits, 1);
        let mut writer = ProofWriter::default();
        writer.values(&[0, 1, 2, 3].map(F128::from_raw));
        writer.nonce(bits, Some(0)).unwrap();
        writer.values(&[F128::from_raw(4)]);
        let bytes = writer.finish();
        let with_next_message = [bytes.as_slice(), &[0x42, 0x33]].concat();
        assert_eq!(
            read_prefix::<BinaryJoltTranscript>(&with_next_message, &levels),
            Ok(bytes.len())
        );
        for end in 0..bytes.len() {
            assert_eq!(
                read_prefix::<BinaryJoltTranscript>(&bytes[..end], &levels),
                Err(ProofDecodeError::Truncated),
                "prefix {end}"
            );
        }
        for nonce in [1u64 << (bits + 7), 1 << 32, 1 << 63] {
            let mut malformed = bytes.clone();
            malformed[64..72].copy_from_slice(&nonce.to_le_bytes());
            assert_eq!(
                read_prefix::<BinaryJoltTranscript>(&malformed, &levels),
                Err(ProofDecodeError::ProofShape)
            );
        }
        assert_eq!(
            read_prefix::<BinaryJoltTranscript>(&[0x80], &Levels::absent()),
            Ok(0)
        );
    }
}
