//! The Keccak extension's wire shape, which the family descriptor fixes.

use super::*;
use crate::bitz::bridge::ports::prefix::field_count;
use crate::bitz::{exponent::proof::WireShape, plan::Levels};
use crate::chains::Chains;
use crate::stages::link::keccak::SplitTargets;
use crate::stages::link::keccak_port::KeccakPortShape;
use crate::transcript::BinaryJoltTranscript;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_keccak::EventSchedule;
use std::sync::Arc;

pub(super) struct KeccakWire {
    pub(super) outputs: usize,
    pub(super) partition_outputs: Vec<usize>,
    pub(super) native_shape: KeccakShape,
    ticked: u32,
    pub(super) ticks: Option<WireShape>,
    pub(super) nonce_bits: Arc<[GrindBits]>,
    split_elements: usize,
    sends_prefix_exit: bool,
}

impl KeccakWire {
    pub(super) fn with_levels(
        descriptor: &FamilyDescriptor,
        levels: Option<&Levels>,
    ) -> Result<Option<Self>, ProofDecodeError> {
        let tables = descriptor.keccak_ports();
        if tables.is_empty() {
            return Ok(None);
        }
        Self::of_shapes(
            tables.iter().map(|table| &table.shape),
            descriptor.occupied_bigint().is_none(),
            levels,
        )
        .map(Some)
    }

    fn of_shapes<'a>(
        shapes: impl ExactSizeIterator<Item = &'a KeccakPortShape>,
        sends_prefix_exit: bool,
        levels: Option<&Levels>,
    ) -> Result<Self, ProofDecodeError> {
        let mut slots = [None; KeccakPartition::ALL.len()];
        if !(1..=slots.len()).contains(&shapes.len()) {
            return Err(ProofDecodeError::ProofShape);
        }
        let mut partition_outputs = Vec::with_capacity(shapes.len());
        for shape in shapes {
            let partition = shape.partition();
            let slot = slots
                .get_mut(partition.index())
                .ok_or(ProofDecodeError::ProofShape)?;
            if slot.is_some() {
                return Err(ProofDecodeError::ProofShape);
            }
            *slot =
                Some(u8::try_from(shape.record_bits()).map_err(|_| ProofDecodeError::ProofShape)?);
            partition_outputs.push(shape.link_output_iter().count());
        }
        let chains = Chains::of_exponents(levels, slots)?;
        let ticked = chains.ticked_keccak();
        let (native_shape, nonce_bits) = native(chains)?;
        let ticks = chains
            .has_shared_ticks()
            .then(|| WireShape::shared_rounds::<BinaryJoltTranscript>(chains))
            .transpose()?;
        let short = slots.first().is_some_and(Option::is_some);
        let split_elements = SplitTargets::field_count(partition_outputs.len(), short)
            .ok_or(ProofDecodeError::ProofShape)?;
        Ok(Self {
            outputs: partition_outputs.iter().sum(),
            partition_outputs,
            native_shape,
            ticked,
            ticks,
            nonce_bits,
            sends_prefix_exit,
            split_elements,
        })
    }

    pub(super) fn has_shared_ticks(wire: Option<&Self>) -> bool {
        wire.is_some_and(|wire| wire.ticks.is_some())
    }

    pub(super) fn record_elements(&self) -> usize {
        self.outputs + self.partition_outputs.len()
    }

    pub(super) fn native_elements(&self) -> usize {
        27 * self.partition_outputs.len() + self.gkr_elements() + self.split_elements
    }
    fn gkr_elements(&self) -> usize {
        self.native_shape.proof_len_with_ticks(self.ticked)
    }
    pub(super) fn prefix_elements(&self) -> usize {
        if self.sends_prefix_exit {
            1 + field_count(self.partition_outputs.len())
        } else {
            0
        }
    }
}
/// The native shape and its nonce widths at the declared record exponent.
fn native(chains: Chains<'_>) -> Result<(KeccakShape, Arc<[GrindBits]>), ProofDecodeError> {
    let shape = chains.keccak_shape().ok_or(ProofDecodeError::ProofShape)?;
    let schedule = EventSchedule::shared(shape, chains.ticked_keccak())
        .map_err(|_| ProofDecodeError::ProofShape)?;
    let nonce_bits = schedule
        .nonce_bits()
        .map_err(|_| ProofDecodeError::ProofShape)?;
    Ok((schedule.shape(), nonce_bits))
}

#[cfg(feature = "test-utils")]
impl SplitTargets {
    /// Read one complete native split from the device's proof buffer.
    pub fn from_bytes(
        partitions: usize,
        short: bool,
        bytes: &[u8],
    ) -> Result<Self, ProofDecodeError> {
        use super::stream::Stream;
        use crate::stages::link::keccak::BoundaryTargets;

        if Self::field_count(partitions, short).map(|n| n * 16) != Some(bytes.len()) {
            return Err(ProofDecodeError::ProofShape);
        }
        let mut stream = Stream::new(bytes, 0);
        let mut boundary = || {
            let [input] = stream.values()?;
            Ok::<_, BinaryJoltVerifierError>(BoundaryTargets {
                input,
                checkpoints: stream.vector(partitions)?,
            })
        };
        Ok(Self {
            middle: boundary().map_err(|_| ProofDecodeError::ProofShape)?,
            inputs: boundary().map_err(|_| ProofDecodeError::ProofShape)?,
            input_short_flags: short
                .then(|| stream.values())
                .transpose()
                .map_err(|_| ProofDecodeError::ProofShape)?,
        })
    }
}

// keep: (d) shared ticks replace native rounds without changing partition openings
#[cfg(test)]
#[test]
#[expect(clippy::unwrap_used, reason = "fixed admitted GKR and BitZ dimensions")]
fn keccak_wire_matches_hosted_partitions_with_and_without_ticks() {
    use crate::bitz::plan::BitzVersion;
    use crate::hosting::Hosting;
    use crate::stages::link::keccak::Routing;
    use binary_jolt_arith::keccak::KeccakNative;
    use binary_jolt_arith::Layout;
    use std::num::NonZeroU32;

    let layout = Layout::new(8, 12, 0).unwrap();
    let levels = Levels::checked(32, &[10, 12, 11, 10, 10], &BitzVersion::DEFAULT).unwrap();
    for sizes in [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
        [18, 18],
        [13, 511],
        [256, 256],
        [256, 257],
    ] {
        let capacities = sizes.map(NonZeroU32::new);
        let shapes = KeccakPartition::ALL
            .into_iter()
            .zip(capacities)
            .filter_map(|(p, b)| Some(KeccakPortShape::with_capacity(p, b?, 12, &layout).unwrap()))
            .collect::<Vec<_>>();
        let mut hosting = Hosting::native();
        hosting.set_keccak_phases(shapes.iter());
        let Some(native) = KeccakNative::new(capacities) else {
            assert_eq!(hosting.keccak_native.len(), 0);
            assert!(!Chains::of_exponents(Some(&levels), [None; 2])
                .unwrap()
                .has_shared_ticks());
            continue;
        };
        assert_eq!(hosting.keccak_native, Routing::native_phases(native));
        let direct = KeccakWire::of_shapes(shapes.iter(), true, None).unwrap();
        let shared = KeccakWire::of_shapes(shapes.iter(), true, Some(&levels)).unwrap();
        assert_eq!(direct.native_shape.n_log(), usize::from(native.n()));
        assert_eq!(direct.native_shape, shared.native_shape);
        assert_eq!(direct.record_elements(), shared.record_elements());
        assert_eq!(direct.ticked, 0);
        assert!(direct.ticks.is_none());
        assert_ne!(shared.ticked, 0);
        assert!(shared.ticks.as_ref().unwrap().nonce_count().unwrap() > 0);
        assert_eq!(
            direct.native_elements() - shared.native_elements(),
            direct.native_shape.proof_len()
                - shared.native_shape.proof_len_with_ticks(shared.ticked)
        );
        assert_eq!(
            direct.partition_outputs,
            shapes
                .iter()
                .map(|s| s.link_outputs().len())
                .collect::<Vec<_>>()
        );
    }
}
