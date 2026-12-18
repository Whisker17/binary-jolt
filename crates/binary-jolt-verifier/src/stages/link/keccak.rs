//! Keccak: authenticate every native obligation through the shared cycle member.

pub mod framework;
#[cfg(feature = "keccak-precompile")]
pub mod hash;
pub mod ram;
pub(crate) mod stream;
pub use stream::verify_reduction_stream;

use self::ram::RamGatherPoint;
use crate::bitz::bridge::claims::SourceId;
use crate::bitz::bridge::ports::{register_port_gathers, OffsetGather, PortGatherEndpoint};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::{GroupKind, PhaseGroups, PhaseSite, VectorChallenges};
use crate::points::{eq_index, equality_table, WordLift};
use crate::stages::link::binary::descriptor::KeccakRecordShape;
use crate::stages::reduce::cycles::family::{RecordPieces, TensorClaim, Window};
use crate::stages::reduce::ports::{DeferredPortFamily, PortGeometry, WordSegment};
use binary_jolt_arith::family::capacity::spans;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::family::segments::MAX_LOG_ROWS;
use binary_jolt_arith::keccak::{KeccakNative, KeccakPartition};
use binary_jolt_arith::records::KeccakRecord;
use binary_jolt_keccak::{
    Claims, OutputClaim, PermutationStatement, Proof as ReductionProof, Shape,
};
use jolt_field::{One, Zero, F128};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;
use std::sync::Arc;

fn failure(reason: impl ToString) -> BinaryJoltVerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "reduce.families:Keccak".to_owned(),
        reason: reason.to_string(),
    }
    .into()
}

/// One split of a native opening into a virtual input and local checkpoints.
#[derive(Clone, Debug)]
pub struct BoundaryTargets {
    pub input: F128,
    pub checkpoints: Vec<F128>,
}

impl BoundaryTargets {
    pub fn values(&self) -> impl Iterator<Item = &F128> {
        std::iter::once(&self.input).chain(&self.checkpoints)
    }
}

#[derive(Clone, Debug)]
pub struct SplitTargets {
    pub middle: BoundaryTargets,
    pub inputs: BoundaryTargets,
    pub input_short_flags: Option<[F128; 2]>,
}

impl SplitTargets {
    /// Each native boundary contributes one input and one checkpoint per
    /// partition. Only the short partition sends two additional input flags.
    pub fn field_count(partitions: usize, short: bool) -> Option<usize> {
        match (partitions, short) {
            (1, _) | (2, true) => Some(2 * (1 + partitions + usize::from(short))),
            _ => None,
        }
    }

    pub fn values(&self) -> impl Iterator<Item = &F128> {
        self.middle
            .values()
            .chain(self.inputs.values())
            .chain(self.input_short_flags.iter().flatten())
    }
}

#[derive(Clone, Debug)]
pub struct Proof {
    pub output_lanes: Vec<[F128; 25]>,
    pub output_flags: Vec<[F128; 2]>,
    pub reduction: ReductionProof,
    pub split: SplitTargets,
}

/// Only a completed router can construct this bundle. Register it with
/// `FamilyClaims::extend_keccak` before drawing the cycle-member coefficients.
#[must_use = "register all Keccak obligations before reduce.cycles"]
pub struct RoutedClaims {
    pub(crate) claims: Vec<TensorClaim>,
    pub(crate) ram: Vec<PortGatherEndpoint>,
    pub(crate) deferred_ports: Vec<DeferredPortFamily>,
}

impl RoutedClaims {
    #[cfg(feature = "test-utils")]
    pub fn ram_endpoints(&self) -> &[PortGatherEndpoint] {
        &self.ram
    }

    pub fn prepend_record_claims(&mut self, mut records: Vec<TensorClaim>) {
        records.append(&mut self.claims);
        self.claims = records;
    }

    pub fn register_ram(
        &mut self,
        transcript: &mut impl FieldTranscript<F128>,
    ) -> Result<[OffsetGather; 2], BinaryJoltVerifierError> {
        if self.ram.is_empty() {
            return Err(failure("Keccak RAM endpoints already registered"));
        }
        register_port_gathers(&std::mem::take(&mut self.ram), transcript)
    }
}

/// Routes the GKR openings at a fresh point drawn after the trace root.
pub struct Routing {
    partitions: Vec<Partition>,
    instance: Vec<F128>,
    low_bits: usize,
    shape: Shape,
}

struct Partition {
    geometry: PartitionGeometry,
    records: KeccakRecordShape,
}

pub struct PartitionGeometry {
    pub(super) kind: KeccakPartition,
    pub(super) flags: Vec<Rect>,
    pub(super) checkpoint: Vec<Rect>,
    pub(super) lanes: Vec<WordSegment>,
    pub(super) capacity: u64,
    pub(super) cycle_bits: usize,
}

impl Routing {
    pub fn native_phases(native: KeccakNative) -> Vec<PhaseGroups> {
        let low_bits = usize::from(native.low());
        let mut low = PhaseGroups::new(PhaseSite::KeccakLow);
        low.push(GroupKind::DoublePoint { len: low_bits }, 0);
        let mut phases = vec![low];
        if native.m() != 0 {
            let mut top = PhaseGroups::new(PhaseSite::KeccakTop);
            top.push(GroupKind::DoublePoint { len: 1 }, 0);
            phases.push(top);
        }
        phases
    }

    pub fn work_shape(native: KeccakNative) -> Result<Shape, ProofDecodeError> {
        Shape::new(usize::from(native.n()), KeccakRecordShape::GKR_DEPTH)
            .map_err(|_| ProofDecodeError::ProofShape)
    }

    pub fn native_shape(&self) -> Shape {
        self.shape
    }

    pub fn instance(&self) -> &[F128] {
        &self.instance
    }

    pub fn records(&self) -> impl ExactSizeIterator<Item = &KeccakRecordShape> {
        self.partitions.iter().map(|partition| &partition.records)
    }

    pub fn native_statement<T: FieldTranscript<F128>>(
        &mut self,
        outputs: &[[F128; 25]],
        flags: &[[F128; 2]],
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<PermutationStatement, BinaryJoltVerifierError> {
        if outputs.len() != self.partitions.len()
            || flags.len() != self.partitions.len()
            || self.instance.len() != self.low_bits
        {
            return Err(failure("Keccak output partition inventory"));
        }
        for (lanes, flags) in outputs.iter().zip(flags) {
            for value in lanes.iter().chain(flags) {
                transcript.append(value);
            }
        }
        if self.partitions.len() == 2 {
            self.instance
                .extend(vectors.phase(transcript, PhaseSite::KeccakTop, |draws| {
                    draws.vector(GroupKind::DoublePoint { len: 1 })
                })?);
        }
        let mut lanes = [F128::zero(); 25];
        for (corner, (partition, values)) in self.partitions.iter().zip(outputs).enumerate() {
            let (top, _) = self.factors(&self.instance, partition, corner)?;
            for (out, value) in lanes.iter_mut().zip(values) {
                *out += top * value;
            }
        }
        PermutationStatement::new(
            self.shape,
            OutputClaim {
                instance: self.instance.clone(),
                lanes,
            },
        )
        .map_err(failure)
    }

    // Two checkpoints and two output flags per partition. Only the short
    // partition also authenticates input flags.
    pub fn terminal_count(kind: KeccakPartition) -> usize {
        match kind {
            KeccakPartition::Short => 6,
            KeccakPartition::Sponge => 4,
        }
    }

    fn flag_claims(
        partition: &Partition,
        point: &[F128],
        flags: [F128; 2],
    ) -> Result<[TensorClaim; 2], BinaryJoltVerifierError> {
        let geometry = &partition.geometry;
        let invalid = || failure("Keccak flag pieces");
        let pieces = RecordPieces::new(geometry.capacity, point.to_vec(), &geometry.flags)
            .ok_or_else(invalid)?;
        let claim = |weights, value| {
            let mut reads = Vec::with_capacity(pieces.len());
            let mut windows = Vec::with_capacity(2);
            windows.push(Window::Table(weights));
            pieces
                .append(&mut reads, 0, windows, 0)
                .ok_or_else(invalid)?;
            Ok::<_, BinaryJoltVerifierError>(TensorClaim { reads, value })
        };
        let [first, second] = flags;
        Ok([
            claim(vec![F128::one(), F128::zero()], first)?,
            claim(vec![F128::zero(), F128::one()], second)?,
        ])
    }

    fn factors(
        &self,
        instance: &[F128],
        partition: &Partition,
        corner: usize,
    ) -> Result<(F128, F128), BinaryJoltVerifierError> {
        let (low, top) = instance
            .split_at_checked(self.low_bits)
            .ok_or_else(|| failure("Keccak joint instance point"))?;
        let extra = low
            .get(partition.records.records()..)
            .ok_or_else(|| failure("Keccak partition instance point"))?;
        Ok((
            eq_index(top, corner).map_err(failure)?,
            eq_index(extra, 0).map_err(failure)?,
        ))
    }

    pub fn input_factor(
        &self,
        corner: usize,
        point: &[F128],
    ) -> Result<F128, BinaryJoltVerifierError> {
        let partition = self
            .partitions
            .get(corner)
            .ok_or_else(|| failure("Keccak corner outside the joint domain"))?;
        let (top, extension) = self.factors(
            point
                .get(..self.shape.n_log())
                .ok_or_else(|| failure("Keccak instance point"))?,
            partition,
            corner,
        )?;
        Ok(top * extension)
    }

    pub fn partition_point(
        &self,
        records: &KeccakRecordShape,
        opening: &[F128],
    ) -> Result<Vec<F128>, BinaryJoltVerifierError> {
        let low = opening
            .get(..records.records())
            .ok_or_else(|| failure("Keccak local point"))?;
        let rest = opening
            .get(self.native_shape().n_log()..)
            .ok_or_else(|| failure("Keccak opening point"))?;
        Ok([low, rest].concat())
    }

    fn checkpoint_claim(
        partition: &Partition,
        bit: &[F128],
        lane_weights: &[F128],
        record: &[F128],
        value: F128,
        padding: F128,
    ) -> Result<TensorClaim, BinaryJoltVerifierError> {
        let geometry = &partition.geometry;
        let invalid = || failure("Keccak checkpoint pieces");
        let pieces = RecordPieces::new(geometry.capacity, record.to_vec(), &geometry.checkpoint)
            .ok_or_else(invalid)?;
        let mut reads = Vec::with_capacity(geometry.checkpoint.len());
        let bits = Arc::new(bit.to_vec());
        let lane_weights = Arc::new(lane_weights.to_vec());
        let extra = usize::from(pieces.len() > 1);
        for (column, segment) in geometry.lanes.iter().enumerate() {
            let end = segment.first_lane + (1 << segment.lane_bits);
            let mut windows = Vec::with_capacity(3 + extra);
            windows.push(Window::SharedEq(Arc::clone(&bits)));
            windows.push(
                Window::shared_table(&lane_weights, segment.first_lane..end)
                    .ok_or_else(|| failure("Keccak checkpoint lane span"))?,
            );
            pieces
                .append(&mut reads, column, windows, 1)
                .ok_or_else(invalid)?;
        }
        // The GKR includes the dead state at every unallocated local rank.
        Ok(TensorClaim {
            reads,
            value: value + pieces.suffix_mass() * padding,
        })
    }

    pub fn finish<T: FieldTranscript<F128>>(
        self,
        claims: &Claims,
        outputs: &[[F128; 25]],
        flags: &[[F128; 2]],
        split: &SplitTargets,
        transcript: &mut T,
    ) -> Result<RoutedClaims, BinaryJoltVerifierError> {
        let middle = claims
            .middle
            .as_ref()
            .ok_or_else(|| failure("depth-12 Keccak needs its middle obligation"))?;
        let short = self
            .partitions
            .iter()
            .any(|partition| partition.geometry.kind == KeccakPartition::Short);
        if [
            outputs.len(),
            flags.len(),
            split.middle.checkpoints.len(),
            split.inputs.checkpoints.len(),
        ]
        .iter()
        .any(|&len| len != self.partitions.len())
            || split.input_short_flags.is_some() != short
        {
            return Err(failure("Keccak split partition inventory"));
        }
        for value in split.values() {
            transcript.append(value);
        }
        let mut routed = Vec::with_capacity(self.partitions.len() * 4 + 2 * usize::from(short));
        let mut ram = Vec::with_capacity(2 + self.partitions.len());
        let whole = self.native_shape().n_log();
        for (is_middle, opening, targets) in [
            (true, middle, &split.middle),
            (false, &claims.inputs, &split.inputs),
        ] {
            let instance = opening
                .point
                .get(..whole)
                .ok_or_else(|| failure("Keccak opening point"))?;
            let tail = opening
                .point
                .get(whole..)
                .ok_or_else(|| failure("Keccak opening tail"))?;
            let (lane, tail) = tail
                .split_at_checked(5)
                .ok_or_else(|| failure("Keccak lane point"))?;
            let (selector, bit) = tail
                .split_first()
                .ok_or_else(|| failure("Keccak segment point"))?;
            let bit = <&[F128; 6]>::try_from(bit).map_err(failure)?;
            let lift = WordLift::new(bit).map_err(failure)?;
            let lanes = equality_table(lane).map_err(failure)?;
            let padding: F128 = lanes
                .iter()
                .zip(KeccakRecord::DEAD.s12)
                .map(|(&weight, word)| weight * lift.evaluate(word))
                .sum();
            let mut checkpoint = F128::zero();
            let mut pre = PortGatherEndpoint {
                source: SourceId::RamPre,
                value: targets.input,
                weights: Vec::new(),
            };
            for (corner, ((partition, &value), &output_flags)) in self
                .partitions
                .iter()
                .zip(&targets.checkpoints)
                .zip(flags)
                .enumerate()
            {
                let (top, extend) = self.factors(instance, partition, corner)?;
                let record = instance
                    .get(..partition.records.records())
                    .ok_or_else(|| failure("Keccak record point"))?;
                let gather = RamGatherPoint::new(partition.geometry.kind, record, lane, bit)?;
                let input_flags = if is_middle {
                    output_flags
                } else if partition.geometry.kind == KeccakPartition::Short {
                    let flags = split
                        .input_short_flags
                        .ok_or_else(|| failure("Keccak input flags"))?;
                    routed.extend(Self::flag_claims(partition, record, flags)?);
                    flags
                } else {
                    [F128::zero(); 2]
                };
                gather.add_input(&mut pre, top, extend, input_flags)?;
                checkpoint += top * (extend * value + (F128::one() + extend) * padding);
                routed.push(Self::checkpoint_claim(
                    partition, bit, &lanes, record, value, padding,
                )?);
            }
            if opening.value != (F128::one() + *selector) * targets.input + *selector * checkpoint {
                return Err(failure("Keccak boundary split"));
            }
            ram.push(pre);
        }
        for (corner, ((partition, lanes), &flags)) in
            self.partitions.iter().zip(outputs).zip(flags).enumerate()
        {
            let local = self.partition_point(&partition.records, &claims.output.point)?;
            let point = partition.records.permute_output(&local).map_err(failure)?;
            let bit = point
                .first_chunk::<6>()
                .ok_or_else(|| failure("Keccak word point"))?;
            let record = point
                .get(11..)
                .ok_or_else(|| failure("Keccak record point"))?;
            let (_, extension) = self.factors(&self.instance, partition, corner)?;
            let gather =
                RamGatherPoint::new(partition.geometry.kind, record, claims.lane_point(), bit)?;
            ram.push(gather.output(extension, flags, lanes)?);
            routed.extend(Self::flag_claims(partition, record, flags)?);
        }
        Ok(RoutedClaims {
            claims: routed,
            ram,
            deferred_ports: Vec::new(),
        })
    }

    /// Constructs test routing with independently chosen checkpoint rectangles.
    #[cfg(test)]
    pub(crate) fn port(
        states: [Rect; 3],
        records: usize,
        cycle_bits: usize,
        instance: Vec<F128>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let _ = KeccakRecordShape::new(records, cycle_bits).map_err(failure)?;
        let flags = Rect {
            column: 0,
            row: 0,
            log_columns: 1,
            log_rows: records as u32,
        };
        Self::new(
            [PartitionGeometry {
                kind: KeccakPartition::Short,
                flags: vec![flags],
                checkpoint: states.into(),
                lanes: [(0, 4), (16, 3), (24, 0)]
                    .into_iter()
                    .enumerate()
                    .map(|(segment, (first_lane, lane_bits))| WordSegment {
                        segment,
                        first_lane,
                        lane_bits,
                    })
                    .collect(),
                capacity: 1u64 << records,
                cycle_bits,
            }],
            |_| Ok(instance),
        )
    }

    pub fn joint<T: FieldTranscript<F128>>(
        tables: impl IntoIterator<Item = PartitionGeometry>,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Self, BinaryJoltVerifierError> {
        Self::new(tables, |len| {
            Ok(vectors.phase(transcript, PhaseSite::KeccakLow, |draws| {
                draws.vector(GroupKind::DoublePoint { len })
            })?)
        })
    }

    fn new(
        tables: impl IntoIterator<Item = PartitionGeometry>,
        draw: impl FnOnce(usize) -> Result<Vec<F128>, BinaryJoltVerifierError>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let mut logs = [None; 2];
        let mut partitions = Vec::with_capacity(2);
        let mut next = 0;
        for table in tables {
            let index = table.kind.index();
            if index < next {
                return Err(failure("Keccak partition order"));
            }
            next = index + 1;
            let partition = Self::partition(table)?;
            *logs
                .get_mut(index)
                .ok_or_else(|| failure("Keccak partition index"))? =
                Some(partition.records.records() as u8);
            partitions.push(partition);
        }
        let native = KeccakNative::from_local_logs(logs)
            .ok_or_else(|| failure("absent Keccak partitions"))?;
        let shape = Self::work_shape(native).map_err(failure)?;
        let low_bits = usize::from(native.low());
        let instance = draw(low_bits)?;
        if instance.len() != low_bits {
            return Err(failure("Keccak joint routing geometry"));
        }
        Ok(Self {
            partitions,
            instance,
            low_bits,
            shape,
        })
    }

    fn partition(geometry: PartitionGeometry) -> Result<Partition, BinaryJoltVerifierError> {
        let records = geometry
            .capacity
            .checked_sub(1)
            .ok_or_else(|| failure("empty Keccak partition"))?
            .bit_width() as usize;
        let record_shape = KeccakRecordShape::new(records, geometry.cycle_bits).map_err(failure)?;
        let count = geometry.capacity.count_ones() as usize;
        let fits = |rects: &[Rect], width| {
            rects.len() == count
                && rects
                    .iter()
                    .zip(spans(geometry.capacity))
                    .all(|(rect, log)| {
                        rect.log_columns.checked_add(rect.log_rows) == Some(width + log)
                            && PortGeometry::aligned(rect)
                            && rect.row + (1u64 << rect.log_rows) <= 1u64 << MAX_LOG_ROWS
                    })
        };
        if !fits(&geometry.flags, 1)
            || geometry.checkpoint.len() != count * geometry.lanes.len()
            || !geometry
                .checkpoint
                .chunks_exact(count)
                .zip(&geometry.lanes)
                .all(|(rects, word)| fits(rects, 6 + word.lane_bits as u32))
        {
            return Err(failure("Keccak rectangle exponent"));
        }
        Ok(Partition {
            geometry,
            records: record_shape,
        })
    }

    pub fn verify<T: FieldTranscript<F128>>(
        mut self,
        proof: &Proof,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<RoutedClaims, BinaryJoltVerifierError> {
        let statement = self.native_statement(
            &proof.output_lanes,
            &proof.output_flags,
            (transcript, vectors),
        )?;
        let claims = binary_jolt_keccak::verify(transcript, &statement, &proof.reduction)
            .map_err(failure)?;
        self.finish(
            &claims,
            &proof.output_lanes,
            &proof.output_flags,
            &proof.split,
            transcript,
        )
    }
}
