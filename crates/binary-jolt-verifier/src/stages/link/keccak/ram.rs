//! The virtual input and written-lane equations of a Keccak partition.

use super::failure;
use crate::bitz::bridge::claims::SourceId;
use crate::bitz::bridge::ports::{OffsetWeight, PortGatherEndpoint, PortProvider};
use crate::bitz::bridge::weights::{Omega, OmegaTensor, WORD_BITS};
use crate::error::BinaryJoltVerifierError;
use crate::points::{eq_index, equality_table, WordLift};
use binary_jolt_arith::keccak::{KeccakCallExt, KeccakPartition};
use binary_jolt_arith::records::KeccakRecord;
use binary_jolt_isa::{CallPort, PortAccess};
use jolt_field::{One, Zero, F128};

/// Each port reserves the writer's width, including narrower read ports.
pub fn weight_offset(writer_words: usize, port: usize, lane: usize) -> Option<usize> {
    port.checked_mul(writer_words)?.checked_add(lane)
}

/// The local record, lane and word coordinates of a virtual RAM read.
pub struct RamGatherPoint<'a> {
    partition: KeccakPartition,
    lanes: Vec<F128>,
    bits: &'a [F128; WORD_BITS],
    tensor: OmegaTensor,
    ports: Vec<CallPort>,
    writer: usize,
    words: usize,
}

impl<'a> RamGatherPoint<'a> {
    pub fn new(
        partition: KeccakPartition,
        record: &[F128],
        lane: &[F128],
        bits: &'a [F128; WORD_BITS],
    ) -> Result<Self, BinaryJoltVerifierError> {
        if lane.len() != 5 {
            return Err(failure("Keccak RAM point needs five lane coordinates"));
        }
        let ports = partition.ports().collect();
        let (writer, port) = partition
            .writer()
            .ok_or_else(|| failure("Keccak partition without a written port"))?;
        let words = port.words;
        Ok(Self {
            partition,
            lanes: equality_table(lane).map_err(failure)?,
            bits,
            tensor: OmegaTensor::word_window(0, record.to_vec(), bits)?,
            ports,
            writer,
            words,
        })
    }

    fn weight(
        &self,
        port: usize,
        lane: usize,
        factor: F128,
    ) -> Result<OffsetWeight, BinaryJoltVerifierError> {
        Ok(OffsetWeight {
            provider: PortProvider::Keccak(self.partition),
            offset: weight_offset(self.words, port, lane)
                .ok_or_else(|| failure("Keccak RAM weight offset overflow"))?,
            omega: Omega::tensors(vec![self.tensor.clone().scaled(factor)])?,
        })
    }

    /// Add this partition to one opening's RamPre equation. The input target is
    /// joint, so every term carries the top and zero-extension factors.
    pub fn add_input(
        &self,
        endpoint: &mut PortGatherEndpoint,
        top: F128,
        extension: F128,
        flags: [F128; 2],
    ) -> Result<(), BinaryJoltVerifierError> {
        if endpoint.source != SourceId::RamPre {
            return Err(failure("input endpoint needs RamPre"));
        }
        let factor = top * extension;
        if self.partition == KeccakPartition::Short {
            let lift = WordLift::new(self.bits).map_err(failure)?;
            for (call, flag) in self.partition.flavours().into_iter().zip(flags) {
                let constant: F128 = (self.lanes.iter().enumerate())
                    .map(|(lane, &weight)| {
                        weight * lift.evaluate(call.initialization_constant(lane))
                    })
                    .sum();
                endpoint.value += factor * flag * constant;
            }
        }
        for (port, abi) in self.ports.iter().enumerate() {
            if matches!(abi.access, PortAccess::Write(_)) {
                continue;
            }
            let weights = self
                .lanes
                .get(abi.record_first_word..)
                .filter(|weights| weights.len() >= abi.words)
                .ok_or_else(|| failure("Keccak input port outside the lane cube"))?;
            for (lane, &weight) in weights.iter().take(abi.words).enumerate() {
                endpoint
                    .weights
                    .push(self.weight(port, lane, factor * weight)?);
            }
        }
        Ok(())
    }

    /// The output target is per partition, so its weight carries only the
    /// zero-extension factor. The bit point is the native fixed word tail.
    pub fn output(
        &self,
        extension: F128,
        flags: [F128; 2],
        outputs: &[F128; 25],
    ) -> Result<PortGatherEndpoint, BinaryJoltVerifierError> {
        let padding = F128::one() + extension * flags.into_iter().sum::<F128>();
        let word_scale = eq_index(self.bits, 0).map_err(failure)?;
        let mut endpoint = PortGatherEndpoint {
            source: SourceId::RamPost,
            value: F128::zero(),
            weights: Vec::with_capacity(self.words),
        };
        let lanes = self
            .lanes
            .iter()
            .zip(outputs)
            .zip(KeccakRecord::DEAD_OUTPUT);
        for (lane, ((&weight, &output), pad)) in lanes.take(self.words).enumerate() {
            endpoint.value +=
                word_scale * weight * (output + padding * F128::from_raw(u128::from(pad)));
            endpoint
                .weights
                .push(self.weight(self.writer, lane, extension * weight)?);
        }
        Ok(endpoint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::points::eq;

    // keep: (c) Keccak input and output keys differ by the top factor even on an RW port.
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixed RAM endpoint geometry")]
    fn keccak_ram_gather_weights_and_values() {
        let field = F128::from_raw;
        let (top, extension) = (field(19), field(37));
        let lane = [field(2); 5];
        let bits = [field(11); WORD_BITS];
        let record = [field(13)];
        let flags = [field(3), field(7)];
        let outputs = [field(29); 25];
        for (partition, pre_count, post_count) in [
            (KeccakPartition::Short, 8, 4),
            (KeccakPartition::Sponge, 42, 25),
        ] {
            let point = RamGatherPoint::new(partition, &record, &lane, &bits).unwrap();
            let mut pre = PortGatherEndpoint {
                source: SourceId::RamPre,
                value: field(71),
                weights: Vec::new(),
            };
            point.add_input(&mut pre, top, extension, flags).unwrap();
            let post = point.output(extension, flags, &outputs).unwrap();
            assert_eq!(pre.weights.len(), pre_count);
            assert_eq!(post.weights.len(), post_count);
            let lane_zero = eq_index(&lane, 0).unwrap();
            let evaluation = |endpoint: &PortGatherEndpoint| {
                let key = endpoint.weights.first().unwrap();
                assert_eq!(key.omega.term_count(), 1);
                key.omega.evaluate(&record, &bits).unwrap()
            };
            let common = eq(&record, &record).unwrap() * eq(&bits, &bits).unwrap();
            assert_eq!(evaluation(&pre), common * top * extension * lane_zero);
            assert_eq!(evaluation(&post), common * extension * lane_zero);

            let word_scale = eq_index(&bits, 0).unwrap();
            let [sha3, keccak] = flags;
            let density = extension * (sha3 + keccak);
            let expected: F128 = outputs
                .iter()
                .zip(KeccakRecord::DEAD_OUTPUT)
                .take(post_count)
                .enumerate()
                .map(|(lane_index, (&output, pad))| {
                    let weight = eq_index(&lane, lane_index).unwrap();
                    weight * (output + (F128::one() + density) * field(pad.into()))
                })
                .sum();
            assert_eq!(post.value, word_scale * expected);
            if partition == KeccakPartition::Short {
                let mut dead = KeccakRecord::DEAD_OUTPUT
                    .first_chunk::<25>()
                    .unwrap()
                    .map(|word| field(word.into()));
                let gather = |lanes: &[F128; 25]| {
                    point
                        .output(extension, [F128::zero(); 2], lanes)
                        .unwrap()
                        .value
                };
                assert_eq!(gather(&dead), F128::zero());
                let [_, _, _, _, hidden, ..] = &mut dead;
                *hidden += F128::one();
                assert_eq!(gather(&dead), F128::zero());
                let [first, ..] = &mut dead;
                *first += F128::one();
                assert_ne!(gather(&dead), F128::zero());
            }

            let init = |word, lane_index| {
                eq_index(&lane, lane_index).unwrap() * crate::points::lift(word, &bits).unwrap()
            };
            let expected_init = if partition == KeccakPartition::Short {
                sha3 * init(6, 8) + keccak * init(1, 8) + (sha3 + keccak) * init(1 << 63, 16)
            } else {
                F128::zero()
            };
            assert_eq!(pre.value, field(71) + top * extension * expected_init);
        }
    }
}
