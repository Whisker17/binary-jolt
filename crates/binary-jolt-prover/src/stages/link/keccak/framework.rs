//! Shared shard declarations and CPU orchestration for Keccak port records and native shard reductions.

use super::port_link::{
    address_share, drawn_provers, finish_link, open_link_stream, prove_link_shards_with,
    resident_link_provers, CpuShards, DeviceShards, PortPartition, ShardBackend, ShardDraws,
};
use super::{failure, KeccakProverError};
use crate::bitz::exponent::Messages;
use crate::error::BinaryJoltProverError;
use crate::plane::{BinaryJoltPlane, DigitWord};
use crate::prover::ProvingBackend;
use crate::state::{BinaryProofState, HostMembers, MemberGroup, TakeHostedOutcomes};
use binary_jolt_keccak::{ProveError, ProverBackend, ProvingClaim, Shape};
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::bitz::bridge::ports::{OffsetGather, PortGeometry};
use binary_jolt_verifier::bitz::{exponent::proof::ProofWriter, front::FrontError};
use binary_jolt_verifier::chains::Chains;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{VectorChallenges, VectorProver};
use binary_jolt_verifier::stages::link::binary::descriptor::KeccakRecordShape;
use binary_jolt_verifier::stages::link::keccak::{Proof, RoutedClaims};
use binary_jolt_verifier::stages::link::keccak_port::link::{
    late_link, EarlyLink, KeccakPortLinkDraw, KeccakPortProof, KeccakPortRecordProof,
    LINK_MEMBER_COUNT,
};
use binary_jolt_verifier::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use jolt_field::F128;
use jolt_kernels::KernelContext;
use jolt_transcript::FieldTranscript;

use binary_jolt_arith::keccak::KeccakNative;
use binary_jolt_isa::PortCall;
use binary_jolt_verifier::stages::link::keccak_port::{link::LinkGeometry, KeccakPortShape};

/// A placed slot can have no live calls. Only an absent slot drops its
/// transcript, member and terminal obligations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardPlan {
    slots: [u8; 2],
    live: [usize; 2],
}

impl ShardPlan {
    pub fn check_shape(
        shape: &KeccakPortShape,
        geometry: &LinkGeometry,
    ) -> Result<(), BinaryJoltProverError> {
        let family = &geometry.port().family;
        if family.records != shape.record_bits()
            || &family.cycle != shape.cycle_layout()
            || shape.check_layout(&family.ram).is_err()
            || shape.link_geometry(geometry.port()).is_err()
            || !family
                .lowering
                .flavours()
                .iter()
                .map(|f| f.call)
                .eq(shape.partition().flavours().map(PortCall::Keccak))
        {
            return Err(failure("Keccak partition does not match placed geometry"));
        }
        Ok(())
    }

    pub fn new(slots: [u8; 2], live: [usize; 2]) -> Result<Self, BinaryJoltProverError> {
        let bounds = KeccakRecordShape::MIN_RECORDS..=KeccakRecordShape::MAX_RECORDS;
        for (slot, count) in slots.into_iter().zip(live) {
            if slot
                .checked_sub(1)
                .is_some_and(|n| !bounds.contains(&usize::from(n)))
                || count
                    .checked_sub(1)
                    .is_some_and(|i| i.bit_width() >= u32::from(slot))
            {
                return Err(failure("Keccak calls outside placed domain"));
            }
        }
        Ok(Self { slots, live })
    }

    pub fn native(self) -> Option<KeccakNative> {
        KeccakNative::from_slots(self.slots)
    }

    pub fn exponent(self) -> Option<u8> {
        self.native().map(KeccakNative::n)
    }

    pub fn corners(self) -> [Option<(u8, usize)>; 2] {
        std::array::from_fn(|i| self.slots[i].checked_sub(1).map(|k| (k, self.live[i])))
    }
}

struct HostDraw {
    draw: KeccakPortLinkDraw,
    address: F128,
}

struct PartitionHost<'a> {
    partition: PortPartition<'a>,
    draw: Option<HostDraw>,
    completed: Option<(KeccakPortRecordProof, Vec<TensorClaim>)>,
}

/// Stateful driver for the 12 Keccak GKR layers inside `KeccakChain::prove_ticked_resident`.
///
/// Advances both unshared layers (`prove_layer`) and shared ticked layers
/// (`tick_prologue` / `tick_round` / `bind_tick_terminal` / `tick_terminals` / `tick_beta`)
/// so `prove_ticked_tail` always receives a completed depth-12 claim.
pub trait SharedKeccakDriver {
    fn wire(&mut self) -> Option<&mut Output> {
        None
    }
    fn plan(&self) -> Chains<'_>;
    fn layer(&self) -> usize;
    fn depth(&self) -> usize;
    fn prove_layer(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), BinaryJoltProverError>;
    fn tick_prologue(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<(F128, [F128; 2]), BinaryJoltProverError>;
    #[expect(
        clippy::type_complexity,
        reason = "mirrors Keccak ProvingClaim::tick_round output"
    )]
    fn tick_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<([F128; 4], Option<(F128, F128)>), BinaryJoltProverError>;
    fn bind_tick_terminal(&mut self, rho: F128) -> Result<(), BinaryJoltProverError>;
    fn tick_terminals(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), BinaryJoltProverError>;
    fn tick_beta(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), BinaryJoltProverError>;
    fn write_tick_values(&mut self, values: &[F128]);
    fn write_tick_nonce(
        &mut self,
        bits: u32,
        nonce: Option<u64>,
    ) -> Result<(), BinaryJoltProverError>;
    /// Lend the pending chain once, after the BitZ forest head has been bound.
    fn with_deferred_chain(
        &mut self,
        _run: &mut dyn FnMut(&mut KeccakChain<'_>) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(), BinaryJoltProverError> {
        Err(failure("shared Keccak ticked envelope already entered"))
    }
    fn with_ticked_envelope(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
        wire: &mut Output,
        body: &mut dyn FnMut(
            &mut BinaryJoltTranscript,
            &mut dyn SharedKeccakDriver,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(), BinaryJoltProverError>;
}

struct SharedKeccakStep<'p, 'c, 'a, B: ProverBackend> {
    plan: Chains<'p>,
    depth: usize,
    claim: &'c mut ProvingClaim<'a, B>,
    ticks: &'c mut ProofWriter,
}

impl<B: ProverBackend<Error = ProveError>> SharedKeccakDriver for SharedKeccakStep<'_, '_, '_, B> {
    fn wire(&mut self) -> Option<&mut Output> {
        self.claim.wire()
    }

    fn plan(&self) -> Chains<'_> {
        self.plan
    }

    fn layer(&self) -> usize {
        self.claim.layer()
    }

    fn depth(&self) -> usize {
        self.depth
    }

    fn prove_layer(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), BinaryJoltProverError> {
        Ok(self
            .claim
            .prove_layer(transcript)
            .map_err(binary_jolt_keccak::cpu_error)?)
    }

    fn tick_prologue(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<(F128, [F128; 2]), BinaryJoltProverError> {
        Ok(self
            .claim
            .tick_prologue(transcript)
            .map_err(binary_jolt_keccak::cpu_error)?)
    }

    fn tick_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<([F128; 4], Option<(F128, F128)>), BinaryJoltProverError> {
        Ok(self
            .claim
            .tick_round(bind, round)
            .map_err(binary_jolt_keccak::cpu_error)?)
    }

    fn bind_tick_terminal(&mut self, rho: F128) -> Result<(), BinaryJoltProverError> {
        Ok(self
            .claim
            .bind_tick_terminal(rho)
            .map_err(binary_jolt_keccak::cpu_error)?)
    }

    fn tick_terminals(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), BinaryJoltProverError> {
        Ok(self
            .claim
            .tick_terminals(transcript)
            .map_err(binary_jolt_keccak::cpu_error)?)
    }

    fn tick_beta(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), BinaryJoltProverError> {
        Ok(self
            .claim
            .tick_beta(transcript)
            .map_err(binary_jolt_keccak::cpu_error)?)
    }

    fn write_tick_values(&mut self, values: &[F128]) {
        Messages::new(self.ticks, self.claim.wire()).fields("bitz.keccak.round", values);
    }

    fn write_tick_nonce(
        &mut self,
        bits: u32,
        nonce: Option<u64>,
    ) -> Result<(), BinaryJoltProverError> {
        Messages::new(self.ticks, self.claim.wire())
            .nonce(bits, nonce)
            .map_err(|error| BinaryJoltVerifierError::from(FrontError::from(error)))?;
        Ok(())
    }

    fn with_ticked_envelope(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
        _vectors: &mut VectorProver,
        _wire: &mut Output,
        body: &mut dyn FnMut(
            &mut BinaryJoltTranscript,
            &mut dyn SharedKeccakDriver,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(), BinaryJoltProverError> {
        body(transcript, self)
    }
}

struct DeferredKeccakDriver<'a, 'c> {
    chain: &'a mut KeccakChain<'c>,
    entered: bool,
}

impl SharedKeccakDriver for DeferredKeccakDriver<'_, '_> {
    fn plan(&self) -> Chains<'_> {
        self.chain.plan
    }

    fn layer(&self) -> usize {
        if self.entered {
            self.depth()
        } else {
            0
        }
    }

    fn depth(&self) -> usize {
        self.chain.plan.keccak_shape().map_or(0, |s| s.depth())
    }

    fn prove_layer(
        &mut self,
        _transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), BinaryJoltProverError> {
        Err(failure("shared Keccak ticked envelope not entered"))
    }

    fn tick_prologue(
        &mut self,
        _transcript: &mut BinaryJoltTranscript,
    ) -> Result<(F128, [F128; 2]), BinaryJoltProverError> {
        Err(failure("shared Keccak ticked envelope not entered"))
    }

    fn tick_round(
        &mut self,
        _bind: Option<F128>,
        _round: usize,
    ) -> Result<([F128; 4], Option<(F128, F128)>), BinaryJoltProverError> {
        Err(failure("shared Keccak ticked envelope not entered"))
    }

    fn bind_tick_terminal(&mut self, _rho: F128) -> Result<(), BinaryJoltProverError> {
        Err(failure("shared Keccak ticked envelope not entered"))
    }

    fn tick_terminals(
        &mut self,
        _transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), BinaryJoltProverError> {
        Err(failure("shared Keccak ticked envelope not entered"))
    }

    fn tick_beta(
        &mut self,
        _transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), BinaryJoltProverError> {
        Err(failure("shared Keccak ticked envelope not entered"))
    }

    fn write_tick_values(&mut self, _values: &[F128]) {}

    fn write_tick_nonce(
        &mut self,
        _bits: u32,
        _nonce: Option<u64>,
    ) -> Result<(), BinaryJoltProverError> {
        Err(failure("shared Keccak ticked envelope not entered"))
    }

    fn with_deferred_chain(
        &mut self,
        run: &mut dyn FnMut(&mut KeccakChain<'_>) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(), BinaryJoltProverError> {
        if self.entered {
            return Err(failure("shared Keccak ticked envelope already entered"));
        }
        self.entered = true;
        run(self.chain)
    }

    fn with_ticked_envelope(
        &mut self,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
        wire: &mut Output,
        body: &mut dyn FnMut(
            &mut BinaryJoltTranscript,
            &mut dyn SharedKeccakDriver,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(), BinaryJoltProverError> {
        self.with_deferred_chain(&mut |chain| {
            chain.prove_ticked_resident((transcript, vectors), Some(wire), |transcript, step| {
                body(transcript, step)
            })
        })
    }
}

pub struct KeccakChain<'a> {
    partitions: Vec<PartitionHost<'a>>,
    native: Option<(Proof, RoutedClaims)>,
    ticks: Vec<u8>,
    events: &'a RamPortEvents,
    plan: Chains<'a>,
}

impl<'a> KeccakChain<'a> {
    /// `memory.bytecode` runs the early members.
    pub fn port<T: PreparedTranscript>(
        partitions: Vec<PortPartition<'a>>,
        events: &'a RamPortEvents,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
        proving: &impl ProvingBackend,
    ) -> Result<Self, BinaryJoltProverError> {
        let mut chain = Self::new(partitions, events, Chains::new(None, None))?;
        chain.prove_native((transcript, vectors), proving)?;
        Ok(chain)
    }

    pub(crate) fn new(
        partitions: Vec<PortPartition<'a>>,
        events: &'a RamPortEvents,
        plan: Chains<'a>,
    ) -> Result<Self, BinaryJoltProverError> {
        let partitions = partitions
            .into_iter()
            .map(|partition| PartitionHost {
                partition,
                draw: None,
                completed: None,
            })
            .collect();
        Ok(Self {
            partitions,
            native: None,
            events,
            plan,
            ticks: Vec::new(),
        })
    }

    pub(crate) fn has_shared_ticks(&self) -> bool {
        self.plan.has_shared_ticks()
    }

    pub(crate) fn split_field_count(&self) -> Option<usize> {
        self.native
            .as_ref()
            .map(|(proof, _)| proof.split.values().count())
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn test_splits(&self) -> Option<Vec<F128>> {
        self.native
            .as_ref()
            .map(|(proof, _)| proof.split.values().copied().collect())
    }

    pub(crate) fn prove_native<T: PreparedTranscript>(
        &mut self,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
        proving: &impl ProvingBackend,
    ) -> Result<(), BinaryJoltProverError> {
        if self.native.is_none() {
            let partitions = self
                .partitions
                .iter()
                .map(|host| host.partition)
                .collect::<Vec<_>>();
            self.native = Some(proving.keccak_port_shards(
                &partitions,
                self.events,
                (transcript, vectors),
            )?);
        }
        Ok(())
    }

    pub fn prove_native_stream<T: PreparedTranscript>(
        &mut self,
        channels: (&mut T, &mut VectorProver),
        proving: &impl ProvingBackend,
        wire: &mut Output,
    ) -> Result<(), BinaryJoltProverError> {
        if self.native.is_none() {
            let partitions = self
                .partitions
                .iter()
                .map(|host| host.partition)
                .collect::<Vec<_>>();
            self.native = Some(proving.keccak_port_shards_stream(
                &partitions,
                self.events,
                channels,
                wire,
            )?);
        }
        Ok(())
    }

    pub(crate) fn prove_ticked<T: PreparedTranscript, R, S: ShardBackend>(
        &mut self,
        (transcript, vectors): (&mut T, &mut VectorProver),
        output: Option<&mut Output>,
        shards: S,
        run: impl FnOnce(
            &mut T,
            Chains<'_>,
            &mut ProvingClaim<'_, S::Kernel<'_>>,
            &mut ProofWriter,
            usize,
        ) -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        let partitions = self
            .partitions
            .iter()
            .map(|host| host.partition)
            .collect::<Vec<_>>();
        let plan = self.plan;
        let mut ticks = ProofWriter::default();
        let (proof, claims, result) = prove_link_shards_with(
            &partitions,
            self.events,
            (
                transcript,
                match output {
                    Some(out) => ShardDraws::Stream(vectors, out),
                    None => ShardDraws::Component(vectors),
                },
            ),
            shards,
            |transcript, statement, backend, wire| {
                let schedule = binary_jolt_keccak::gkr_schedule_with_ticks(
                    backend.shape(),
                    plan.ticked_keccak(),
                )?;
                let depth = backend.shape().depth();
                let mut claim =
                    statement.prove_ticked_head_stream(transcript, &schedule, backend, wire)?;
                let result = run(transcript, plan, &mut claim, &mut ticks, depth)?;
                let (proof, claims) =
                    binary_jolt_keccak::prove_ticked_tail(transcript, &schedule, claim)?;
                Ok((proof, claims, result))
            },
        )?;
        self.native = Some((proof, claims));
        self.ticks = ticks.finish();
        Ok(result)
    }

    /// Runs a resident bigint arithmetic closure inside the shared-Keccak ticked
    /// head/tail envelope, stepping all remaining unshared layers and verifying
    /// depth-12 completion before `prove_ticked_tail` so K6 split values and
    /// vector draws are recorded before Xbigint registration.
    pub(crate) fn prove_ticked_resident<T: PreparedTranscript, R>(
        &mut self,
        channels: (&mut T, &mut VectorProver),
        output: Option<&mut Output>,
        run: impl FnOnce(&mut T, &mut dyn SharedKeccakDriver) -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        self.resident_layers(channels, output, CpuShards, run)
    }

    /// Use the supplied device kernels for both the shared and the standalone layers.
    pub fn prove_ticked_device<B: ProverBackend<Error = ProveError>, R>(
        &mut self,
        channels: (&mut BinaryJoltTranscript, &mut VectorProver),
        output: &mut Output,
        seed: impl FnOnce(
            Shape,
            &[&[[u64; 25]]],
            &[F128],
        ) -> Result<(B, Vec<[F128; 25]>), BinaryJoltProverError>,
        run: impl FnOnce(
            &mut BinaryJoltTranscript,
            &mut dyn SharedKeccakDriver,
        ) -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        self.resident_layers(channels, Some(output), DeviceShards(seed), run)
    }

    fn resident_layers<T: PreparedTranscript, R, S: ShardBackend>(
        &mut self,
        channels: (&mut T, &mut VectorProver),
        output: Option<&mut Output>,
        shards: S,
        run: impl FnOnce(&mut T, &mut dyn SharedKeccakDriver) -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        self.prove_ticked(
            channels,
            output,
            shards,
            |transcript, plan, claim, ticks, depth| {
                let ticked = plan.ticked_keccak();
                let result = run(
                    transcript,
                    &mut SharedKeccakStep {
                        plan,
                        depth,
                        claim,
                        ticks,
                    },
                )?;
                while claim.layer() < depth && (ticked & (1u32 << claim.layer())) == 0 {
                    claim
                        .prove_layer(transcript)
                        .map_err(binary_jolt_keccak::cpu_error)?;
                }
                if claim.layer() != depth {
                    return Err(failure("shared Keccak GKR layers incomplete before tail"));
                }
                Ok(result)
            },
        )
    }

    /// Defers `Routing::joint` + `prove_ticked_head` until the resident BitZ
    /// prover finishes `forest_head` and enters the shared envelope,
    /// matching the verifier's exact `prime -> fq_piop -> aux -> forest_head ->
    /// Routing::joint + prove_ticked_head -> ticks -> forest_tail -> prove_ticked_tail` order.
    pub(crate) fn prove_ticked_resident_deferred<T: PreparedTranscript, R>(
        &mut self,
        (transcript, vectors): (&mut T, &mut VectorProver),
        run: impl FnOnce(
            &mut T,
            &mut VectorProver,
            &mut dyn SharedKeccakDriver,
        ) -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        let mut driver = DeferredKeccakDriver {
            chain: self,
            entered: false,
        };
        let result = run(transcript, vectors, &mut driver)?;
        if !driver.entered || driver.chain.native.is_none() {
            return Err(failure("shared Keccak GKR layers incomplete before tail"));
        }
        Ok(result)
    }

    pub(crate) fn register_ram(
        &mut self,
        transcript: &mut impl FieldTranscript<F128>,
    ) -> Result<[OffsetGather; 2], BinaryJoltProverError> {
        let (_, native) = self
            .native
            .as_mut()
            .ok_or_else(|| failure("Keccak GKR proof missing"))?;
        Ok(native.register_ram(transcript)?)
    }

    pub(crate) fn gather_providers(&self) -> impl Iterator<Item = (PortGeometry, Vec<usize>)> + '_ {
        self.partitions.iter().map(|host| {
            let partition = host.partition;
            let calls = partition
                .records
                .iter()
                .take_while(|record| record.flags.into_iter().any(|flag| flag))
                .map(|record| record.cycle)
                .collect();
            (partition.shape.gather_geometry(), calls)
        })
    }

    pub fn prepare_host<T: FieldTranscript<F128>, B: ?Sized, D: DigitWord>(
        &mut self,
        links: &[EarlyLink<'_>],
        r_bit: &[F128],
        r_3: &[F128],
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        self.prepare_host_with(links, (r_bit, r_3), None, kernels, |shape, address| {
            shape.open_link(address, transcript, vectors)
        })
    }

    /// Each partition binds its address before the next record phase.
    pub fn prepare_host_stream<T: PreparedTranscript, B: ?Sized, D: DigitWord>(
        &mut self,
        links: &[EarlyLink<'_>],
        (r_bit, r_3): (&[F128], &[F128]),
        resident: Option<&[(F128, usize)]>,
        (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut Output),
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        self.prepare_host_with(links, (r_bit, r_3), resident, kernels, |shape, address| {
            open_link_stream(shape, address, transcript, vectors, wire)
        })
    }

    fn prepare_host_with<B: ?Sized, D: DigitWord>(
        &mut self,
        links: &[EarlyLink<'_>],
        (r_bit, r_3): (&[F128], &[F128]),
        resident: Option<&[(F128, usize)]>,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        mut open: impl FnMut(
            &KeccakPortShape,
            F128,
        ) -> Result<KeccakPortLinkDraw, BinaryJoltVerifierError>,
    ) -> Result<(), BinaryJoltProverError> {
        if self.partitions.len() != links.len()
            || resident.is_some_and(|shares| shares.len() != links.len())
        {
            return Err(failure("Keccak early link inventory"));
        }
        let mut members = Vec::new();
        for (index, (host, link)) in self.partitions.iter_mut().zip(links).enumerate() {
            if host.draw.is_some() {
                return Err(failure("Keccak record host prepared twice"));
            }
            if link.r_bit != r_bit || link.r_3 != r_3 {
                return Err(failure("Keccak early link at other points"));
            }
            let PortPartition {
                shape,
                geometry,
                records,
            } = host.partition;
            let address = if let Some(shares) = resident {
                let (address, live) = shares[index];
                if live > 1usize << shape.record_bits() {
                    return Err(failure("Keccak live population exceeds the record cube"));
                }
                address
            } else {
                let family = &geometry.port().family;
                let late = late_link(family, link.draw).map_err(BinaryJoltVerifierError::from)?;
                address_share(family, records, &late, r_bit)?
            };
            let draw = open(shape, address)?;
            let partition_members = if resident.is_some() {
                resident_link_provers(shape, link, address, &draw)?
            } else {
                drawn_provers(shape, records, link, &draw)?
            };
            host.draw = Some(HostDraw { draw, address });
            members.extend(partition_members);
        }
        kernels.apply_state(HostMembers {
            group: MemberGroup::Keccak,
            members,
        });
        Ok(())
    }

    /// The address shares bound so far, in partition order.
    pub(crate) fn bound_addresses(&self) -> Vec<F128> {
        self.partitions
            .iter()
            .filter_map(|host| host.draw.as_ref())
            .map(|draw| draw.address)
            .collect()
    }

    /// The early Keccak link draws bound so far, in partition order.
    pub(crate) fn bound_draws(&self) -> Vec<KeccakPortLinkDraw> {
        self.partitions
            .iter()
            .filter_map(|host| host.draw.as_ref())
            .map(|draw| draw.draw.clone())
            .collect()
    }

    /// Packed `[cycle_flags, bases[0], bases[1], bases[2]]` headers for every
    /// live Keccak record, grouped by partition in canonical order.
    pub(crate) fn bound_headers(&self) -> Vec<Vec<[u32; 4]>> {
        self.partitions
            .iter()
            .map(|host| {
                host.partition
                    .records
                    .iter()
                    .filter_map(|r| {
                        let cycle_flags = r.header_cycle_flags()?;
                        Some([
                            cycle_flags,
                            r.bases[0] as u32,
                            r.bases[1] as u32,
                            r.bases[2] as u32,
                        ])
                    })
                    .collect()
            })
            .collect()
    }

    pub fn finish_host<B: ?Sized, D: DigitWord>(
        &mut self,
        r_3: &[F128],
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::Keccak));
        let (partitions, remainder) = outcomes.as_chunks::<LINK_MEMBER_COUNT>();
        if !remainder.is_empty() || partitions.len() != self.partitions.len() {
            return Err(failure("Keccak hosted outcome count"));
        }
        for (host, outcomes) in self.partitions.iter_mut().zip(partitions) {
            let draw = host
                .draw
                .as_ref()
                .ok_or_else(|| failure("Keccak host draw missing"))?;
            let (outputs, endpoint) = finish_link(
                host.partition.shape,
                host.partition.geometry,
                r_3,
                &draw.draw,
                outcomes,
            )?;
            host.completed = Some((
                KeccakPortRecordProof {
                    address: draw.address,
                    outputs,
                },
                endpoint,
            ));
        }
        Ok(())
    }

    pub fn finish(self) -> Result<(KeccakPortProof, RoutedClaims), KeccakProverError> {
        let (native, mut claims) = self
            .native
            .ok_or_else(|| failure("Keccak GKR proof missing"))?;
        let mut records = Vec::with_capacity(self.partitions.len());
        let mut record_claims = Vec::new();
        for host in self.partitions {
            let (record, endpoint) = host
                .completed
                .ok_or_else(|| failure("Keccak record proof missing"))?;
            records.push(record);
            record_claims.extend(endpoint);
        }
        claims.prepend_record_claims(record_claims);
        Ok((
            KeccakPortProof {
                program_shape: None,
                prefix_exit: None,
                records,
                native,
                ticks: self.ticks,
            },
            claims,
        ))
    }
}
