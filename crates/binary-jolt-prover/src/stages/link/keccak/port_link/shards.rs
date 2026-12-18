//! The shard protocol on the Keccak port record views.

use super::super::native::RecordEvaluations;
use super::super::{failure, KeccakProverError};
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::{keccak::KeccakPartition, records::KeccakRecord};
use binary_jolt_keccak::{
    BackendError, BackendProofError, BoundaryView, Claims, CpuBackend, Error as ReductionError,
    PermutationStatement, Proof as ReductionProof, ProveError, ProverBackend, ProvingClaim, Shape,
    Witness,
};
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{VectorChallenges, VectorProver};
use binary_jolt_verifier::stages::link::keccak::{
    BoundaryTargets, Proof, RoutedClaims, Routing, SplitTargets,
};
use binary_jolt_verifier::stages::link::keccak_port::link::LinkGeometry;
use binary_jolt_verifier::stages::link::keccak_port::{KeccakPortRecord, KeccakPortShape};
use jolt_field::{Zero, F128};
use jolt_transcript::{FieldTranscript, ProverTranscript};
use std::ops::Range;

/// The checked geometry and record data for one present partition.
#[derive(Clone, Copy)]
pub struct PortPartition<'a> {
    pub shape: &'a KeccakPortShape,
    pub geometry: &'a LinkGeometry,
    pub records: &'a [KeccakPortRecord],
}

pub(crate) type CpuClaim<'a, 'b, 'c> = ProvingClaim<'a, CpuBackend<'b, RecordBoundary<'c>>>;

type BoundaryTable<'a> = (&'a [KeccakPortRecord], &'a [[u64; 25]]);

pub(crate) struct RecordBoundary<'a> {
    tables: [BoundaryTable<'a>; KeccakPartition::ALL.len()],
    local_size: usize,
    dead: &'a KeccakPortRecord,
    live: [Range<usize>; KeccakPartition::ALL.len()],
}

impl<'a> RecordBoundary<'a> {
    fn new(
        tables: impl IntoIterator<Item = BoundaryTable<'a>>,
        dead: &'a KeccakPortRecord,
        low_bits: usize,
    ) -> Self {
        let local_size = 1usize << low_bits;
        let mut tables = tables.into_iter();
        let mut live = std::array::from_fn(|_| 0..0);
        let mut ranges = 0;
        // Routing admits at most one table per partition. A pair of short
        // halves shares one GKR block, even when the first half is empty.
        let tables = std::array::from_fn(|corner| {
            let table = tables.next().unwrap_or((&[], &[]));
            if !table.1.is_empty() {
                let start = corner * local_size;
                let end = start + table.1.len();
                if low_bits < Shape::MIN_LOG_INSTANCES {
                    live[0] = 0..end;
                } else {
                    live[ranges] = start..end;
                    ranges += 1;
                }
            }
            table
        });
        Self {
            tables,
            local_size,
            dead,
            live,
        }
    }
}

impl BoundaryView for RecordBoundary<'_> {
    fn input_ranges(&self) -> Option<&[Range<usize>]> {
        Some(&self.live[..self.live.partition_point(|range| !range.is_empty())])
    }

    fn word(&self, _: Shape, slot: usize, instance: usize) -> u64 {
        let group = instance % self.local_size;
        let table = self.tables.get(instance / self.local_size);
        match slot {
            0..=24 => table
                .and_then(|(_, native)| native.get(group))
                .map_or(0, |input| input[slot]),
            32..=56 => {
                table
                    .and_then(|(records, _)| records.get(group))
                    .unwrap_or(self.dead)
                    .s12[slot - 32]
            }
            _ => 0,
        }
    }
    fn state(&self, _: Shape, segment: usize, instance: usize) -> [u64; 25] {
        let group = instance % self.local_size;
        let table = self.tables.get(instance / self.local_size);
        if segment == 0 {
            return table
                .and_then(|(_, inputs)| inputs.get(group))
                .copied()
                .unwrap_or_default();
        }
        let record = table
            .and_then(|(records, _)| records.get(group))
            .unwrap_or(self.dead);
        std::array::from_fn(|lane| record.s12[lane])
    }
}

/// Proves all present partitions with one native reduction.
pub fn prove_link_shards<T>(
    partitions: &[PortPartition<'_>],
    events: &RamPortEvents,
    (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
) -> Result<(Proof, RoutedClaims), KeccakProverError>
where
    T: ProverTranscript + FieldTranscript<F128>,
{
    prove_shards(
        partitions,
        events,
        (transcript, ShardDraws::Component(vectors)),
        CpuShards,
    )
}

/// Write the routed lanes, native reduction and split to one enclosing proof.
pub fn prove_link_shards_stream<T>(
    partitions: &[PortPartition<'_>],
    events: &RamPortEvents,
    (transcript, vectors): (&mut T, &mut VectorProver),
    wire: &mut Output,
) -> Result<(Proof, RoutedClaims), KeccakProverError>
where
    T: ProverTranscript + FieldTranscript<F128>,
{
    prove_shards(
        partitions,
        events,
        (
            transcript,
            ShardDraws::<VectorProver>::Stream(vectors, wire),
        ),
        CpuShards,
    )
}

/// Run the ordinary native reduction with the same device kernels as the ticked envelope.
pub fn prove_device_shards<T, B>(
    partitions: &[PortPartition<'_>],
    events: &RamPortEvents,
    channels: (&mut T, ShardDraws<'_, impl VectorChallenges<T>>),
    seed: impl FnOnce(Shape, &[&[[u64; 25]]], &[F128]) -> Result<(B, Vec<Lanes>), BinaryJoltProverError>,
) -> Result<(Proof, RoutedClaims), KeccakProverError>
where
    T: ProverTranscript + FieldTranscript<F128>,
    B: ProverBackend<Error = ProveError>,
{
    prove_shards(partitions, events, channels, DeviceShards(seed))
}

fn prove_shards<T>(
    partitions: &[PortPartition<'_>],
    events: &RamPortEvents,
    channels: (&mut T, ShardDraws<'_, impl VectorChallenges<T>>),
    shards: impl ShardBackend,
) -> Result<(Proof, RoutedClaims), KeccakProverError>
where
    T: ProverTranscript + FieldTranscript<F128>,
{
    let (proof, claims, ()) = prove_link_shards_with(
        partitions,
        events,
        channels,
        shards,
        |transcript, statement, backend, wire| {
            let (proof, claims) =
                binary_jolt_keccak::prove_with_backend_stream(transcript, statement, backend, wire)
                    .map_err(|error| match error {
                        BackendError::Backend(BackendProofError::Wrapper(error)) => error,
                        BackendError::Prove(error)
                        | BackendError::Backend(BackendProofError::Backend(error)) => {
                            binary_jolt_keccak::cpu_error(BackendError::Prove(error))
                        }
                    })?;
            Ok((proof, claims, ()))
        },
    )?;
    Ok((proof, claims))
}

pub enum ShardDraws<'a, V> {
    Component(&'a mut V),
    Stream(&'a mut VectorProver, &'a mut Output),
}

type Lanes = [F128; 25];

pub(crate) trait ShardBackend {
    type Kernel<'a>: ProverBackend<Error = ProveError>;

    fn prepare<'a>(
        self,
        witness: &'a Witness<RecordBoundary<'a>>,
        evaluations: &[RecordEvaluations<'_>],
        point: &[F128],
    ) -> Result<(Self::Kernel<'a>, Vec<Lanes>), KeccakProverError>;
}

pub(crate) struct CpuShards;

impl ShardBackend for CpuShards {
    type Kernel<'a> = CpuBackend<'a, RecordBoundary<'a>>;

    fn prepare<'a>(
        self,
        witness: &'a Witness<RecordBoundary<'a>>,
        evaluations: &[RecordEvaluations<'_>],
        point: &[F128],
    ) -> Result<(Self::Kernel<'a>, Vec<Lanes>), KeccakProverError> {
        let backend = witness.cpu_backend().map_err(ReductionError::Prove)?;
        let local_size = 1 << point.len();
        let outputs = evaluations
            .iter()
            .enumerate()
            .map(|(corner, evaluation)| {
                let mut lanes =
                    evaluation.output_lanes(|i| backend.final_state(corner * local_size + i))?;
                let extension = evaluation.extension(point)?;
                for (lane, pad) in lanes.iter_mut().zip(KeccakRecord::DEAD_OUTPUT) {
                    let pad = F128::from_raw(u128::from(pad));
                    *lane = pad + extension * (*lane + pad);
                }
                Ok::<_, KeccakProverError>(lanes)
            })
            .collect::<Result<_, _>>()?;
        Ok((backend, outputs))
    }
}

pub(crate) struct DeviceShards<F>(pub F);

impl<B, F> ShardBackend for DeviceShards<F>
where
    B: ProverBackend<Error = ProveError>,
    F: FnOnce(Shape, &[&[[u64; 25]]], &[F128]) -> Result<(B, Vec<Lanes>), BinaryJoltProverError>,
{
    type Kernel<'a> = B;

    fn prepare<'a>(
        self,
        witness: &'a Witness<RecordBoundary<'a>>,
        evaluations: &[RecordEvaluations<'_>],
        point: &[F128],
    ) -> Result<(B, Vec<Lanes>), KeccakProverError> {
        let inputs = evaluations
            .iter()
            .map(|e| e.inputs.as_slice())
            .collect::<Vec<_>>();
        let (backend, mut outputs) = (self.0)(witness.shape(), &inputs, point)?;
        if outputs.len() != inputs.len() || backend.shape() != witness.shape() {
            return Err(failure("device Keccak shard shape mismatch").into());
        }
        for (lanes, evaluation) in outputs.iter_mut().zip(evaluations) {
            evaluation.bind_ram_output(lanes, evaluation.extension(point)?);
        }
        Ok((backend, outputs))
    }
}

pub(crate) fn prove_link_shards_with<T, R, B: ShardBackend>(
    partitions: &[PortPartition<'_>],
    events: &RamPortEvents,
    (transcript, mut draws): (&mut T, ShardDraws<'_, impl VectorChallenges<T>>),
    shards: B,
    prove: impl FnOnce(
        &mut T,
        &PermutationStatement,
        &mut B::Kernel<'_>,
        Option<&mut Output>,
    ) -> Result<(ReductionProof, Claims, R), KeccakProverError>,
) -> Result<(Proof, RoutedClaims, R), KeccakProverError>
where
    T: ProverTranscript + FieldTranscript<F128>,
{
    let tables = partitions
        .iter()
        .map(|table| table.geometry.routing(table.shape))
        .collect::<Result<Vec<_>, _>>()
        .map_err(BinaryJoltVerifierError::from)?;
    let mut routing = match &mut draws {
        ShardDraws::Component(vectors) => Routing::joint(tables, (transcript, *vectors))?,
        ShardDraws::Stream(vectors, out) => {
            let mut phases =
                vectors.writing(|nonce| out.append("keccak.low", "nonce", &nonce.to_le_bytes()));
            Routing::joint(tables, (transcript, &mut phases))?
        }
    };
    let first = partitions
        .first()
        .ok_or_else(|| failure("absent Keccak partitions"))?;
    let point = routing.instance().to_vec();
    let evaluations = partitions
        .iter()
        .map(|partition| {
            RecordEvaluations::read(
                partition.shape.partition(),
                partition.records,
                events,
                &point[..partition.shape.record_bits()],
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let boundary = RecordBoundary::new(
        evaluations
            .iter()
            .zip(partitions)
            .map(|(evaluation, partition)| (partition.records, evaluation.inputs.as_slice())),
        first.shape.dead(),
        point.len(),
    );
    let witness =
        Witness::from_boundary(routing.native_shape(), boundary).map_err(ReductionError::Prove)?;
    let (mut backend, output_lanes) = shards.prepare(&witness, &evaluations, &point)?;
    let output_flags = partitions
        .iter()
        .zip(&evaluations)
        .map(|(partition, eval)| eval.flags(&point[..partition.shape.record_bits()]))
        .collect::<Result<Vec<_>, _>>()?;
    let (statement, mut wire) = match draws {
        ShardDraws::Component(vectors) => (
            routing.native_statement(&output_lanes, &output_flags, (transcript, vectors))?,
            None,
        ),
        ShardDraws::Stream(vectors, out) => {
            for (lanes, flags) in output_lanes.iter().zip(&output_flags) {
                out.fields("keccak.output_lanes", lanes);
                out.fields("keccak.output_flags", flags);
            }
            let statement = {
                let mut phases = vectors
                    .writing(|nonce| out.append("keccak.top", "nonce", &nonce.to_le_bytes()));
                routing.native_statement(&output_lanes, &output_flags, (transcript, &mut phases))?
            };
            (statement, Some(out))
        }
    };
    let (reduction, claims, result) =
        prove(transcript, &statement, &mut backend, wire.as_deref_mut())?;
    drop(backend);
    let middle = claims
        .middle
        .as_ref()
        .ok_or_else(|| failure("depth-12 Keccak needs its middle obligation"))?;
    let evaluate = |point: &[F128]| {
        let mut input = F128::zero();
        let mut checkpoints = Vec::with_capacity(partitions.len());
        for (corner, (eval, shape)) in evaluations.iter().zip(routing.records()).enumerate() {
            let local = routing.partition_point(shape, point)?;
            let [first, checkpoint] = eval.boundary(shape, &local)?;
            input += routing.input_factor(corner, point)? * first;
            checkpoints.push(checkpoint);
        }
        Ok::<_, KeccakProverError>(BoundaryTargets { input, checkpoints })
    };
    let split = SplitTargets {
        middle: evaluate(&middle.point)?,
        inputs: evaluate(&claims.inputs.point)?,
        input_short_flags: partitions
            .iter()
            .zip(&evaluations)
            .find(|(table, _)| table.shape.partition() == KeccakPartition::Short)
            .map(|(table, eval)| eval.flags(&claims.inputs.point[..table.shape.record_bits()]))
            .transpose()?,
    };
    if let Some(out) = wire {
        for value in split.values() {
            out.fields("keccak.split", std::slice::from_ref(value));
        }
    }
    let claims = routing.finish(&claims, &output_lanes, &output_flags, &split, transcript)?;
    Ok((
        Proof {
            output_lanes,
            output_flags,
            reduction,
            split,
        },
        claims,
        result,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_arith::{keccak::KeccakNative, Layout};
    use binary_jolt_isa::{KeccakCall, PortCall, PortCycle, PortWords};
    use binary_jolt_keccak::ProveError;
    use binary_jolt_verifier::stages::link::binary::descriptor::KeccakRecordShape;
    use sha3::{Digest, Keccak256};
    use std::num::NonZeroU32;

    // keep: (b) reject short owned storage; (d) implicit and explicit padding give the owned witness words.
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "the fixed shard fixture must be admitted"
    )]
    fn shard_boundary_matches_generated_words() {
        let layout = Layout::new(8, 10, 0).unwrap();
        let shape = KeccakPortShape::new(KeccakPartition::Short, 1, 9, &layout)
            .unwrap()
            .unwrap();
        let digest = Keccak256::digest([1; 64]);
        let words = |first_address, word, xor_deltas| PortWords {
            first_address,
            pre_words: vec![word; 4],
            xor_deltas,
        };
        let message = u64::from_le_bytes([1; 8]);
        let digest = digest
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes);
        let call = PortCycle {
            cycle: 0,
            call: PortCall::Keccak(KeccakCall::Keccak256_64),
            ports: vec![
                words(0, message, None),
                words(32, message, None),
                words(64, 0, Some(digest.collect())),
            ],
        };
        let input = KeccakRecord::input_from_ports(KeccakCall::Keccak256_64, &call.ports);
        let records = shape.records(&[call], &layout).unwrap();
        let point = [F128::from_raw(17); 9];
        let empty = RecordEvaluations::new(&[], Vec::new(), &point).unwrap();
        assert_eq!(empty.flags(&point).unwrap(), [F128::zero(); 2]);
        assert_eq!(
            empty.output_lanes(|_| None).unwrap(),
            KeccakRecord::DEAD_OUTPUT
                .first_chunk::<25>()
                .unwrap()
                .map(|word| F128::from_raw(u128::from(word)))
        );
        let single = KeccakNative::new([NonZeroU32::new(1), None]).unwrap();
        let native = Shape::new(single.n() as usize, KeccakRecordShape::GKR_DEPTH).unwrap();
        let inputs = [*input.first_chunk::<25>().unwrap()];
        let owned = Witness::generate(native, &inputs).unwrap();
        assert!(matches!(
            Witness::from_boundary(native, Vec::new()),
            Err(ProveError::InputLength)
        ));
        for records in [&records[..1], &records[..]] {
            let boundary = RecordBoundary::new(
                [(records, inputs.as_slice())],
                shape.dead(),
                single.low() as usize,
            );
            let view = Witness::from_boundary(native, boundary).unwrap();
            assert!(view.committed().eq(owned.committed()));
        }

        let mixed = KeccakNative::new([NonZeroU32::new(1), NonZeroU32::new(18)]).unwrap();
        let native = Shape::new(mixed.n() as usize, KeccakRecordShape::GKR_DEPTH).unwrap();
        let boundary = RecordBoundary::new(
            [(&[][..], &[][..]), (&records[..1], inputs.as_slice())],
            shape.dead(),
            mixed.low() as usize,
        );
        assert_eq!(
            boundary.input_ranges(),
            Some(std::slice::from_ref(&(0..257)))
        );
        assert_eq!(boundary.state(native, 0, 0), [0; 25]);
        assert_eq!(boundary.state(native, 0, 256), inputs[0]);
        let mut padded = vec![[0; 25]; 257];
        padded[256] = inputs[0];
        let owned = Witness::generate(native, &padded).unwrap();
        let view = Witness::from_boundary(native, boundary).unwrap();
        assert!(view.committed().eq(owned.committed()));

        let both = RecordBoundary::new(
            [(&records[..1], inputs.as_slice()); 2],
            shape.dead(),
            mixed.low() as usize,
        );
        padded[0] = inputs[0];
        let owned = Witness::generate(native, &padded).unwrap();
        let view = Witness::from_boundary(native, both).unwrap();
        assert!(view.committed().eq(owned.committed()));
    }

    // keep: (d, e) native Keccak consumes exactly its inline grinds and fields before the split
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "the minimum depth-12 fixture admits every scheduled draw"
    )]
    fn native_keccak_stream_matches_component_and_leaves_split_unread() {
        use binary_jolt_keccak::{prove_with_backend_stream, OutputClaim};
        use binary_jolt_transcript::LaneKeccak;
        use binary_jolt_verifier::{
            error::ProofDecodeError, proof::stream::Stream,
            stages::link::keccak::verify_reduction_stream,
        };
        use jolt_transcript::{prover_transcript, verifier_transcript};

        let shape = Shape::new(9, 12).unwrap();
        let inputs = [[0x00ab_cdef_u64; 25]];
        let witness = Witness::generate(shape, &inputs).unwrap();
        let point = (1..=9).map(F128::from_raw).collect();
        let output = OutputClaim::of_inputs(shape, &inputs, point).unwrap();
        let statement = PermutationStatement::new(shape, output).unwrap();
        let mut wire = Output::logged();
        let mut prover = prover_transcript::<LaneKeccak>(&[0x19; 32], &12_u64);
        let (component, claims) = prove_with_backend_stream(
            &mut prover,
            &statement,
            &mut witness.cpu_backend().unwrap(),
            Some(&mut wire),
        )
        .unwrap();
        let verify = || verifier_transcript::<LaneKeccak>(&[0x19; 32], &12_u64, &[]);
        assert_eq!(
            binary_jolt_keccak::verify(&mut verify(), &statement, &component).unwrap(),
            claims
        );
        let mut end = 0;
        for item in wire.items() {
            assert_eq!(item.range.start, end);
            end = item.range.end;
        }
        assert_eq!(end, component.messages.len() * 16 + component.nonces.len());
        let mut bytes = wire.into_bytes();
        assert_eq!(bytes.len(), end);
        bytes.extend(21u64.to_le_bytes());
        let mut verifier = verify();
        let mut stream = Stream::new(&bytes, 64);
        assert_eq!(
            verify_reduction_stream(&mut verifier, &statement, &mut stream).unwrap(),
            claims
        );
        assert_eq!(stream.position(), 64 + end);
        assert_eq!(stream.word().unwrap(), 21);
        stream.finish().unwrap();
        let expected: F128 = prover.challenge().unwrap();
        let observed: F128 = verifier.challenge().unwrap();
        assert_eq!(expected, observed);

        for (at, error) in [
            (0, ProofDecodeError::ProofShape),
            (end - 8, ProofDecodeError::Truncated),
        ] {
            let mut bad = bytes[..at + 7].to_vec();
            if at == 0 {
                bad = u64::MAX.to_le_bytes().to_vec();
            }
            let result =
                verify_reduction_stream(&mut verify(), &statement, &mut Stream::new(&bad, 64));
            assert!(
                matches!(result, Err(BinaryJoltVerifierError::Wire { at: offset, error: cause })
                if offset == 64 + at && cause == error)
            );
        }
    }
}
