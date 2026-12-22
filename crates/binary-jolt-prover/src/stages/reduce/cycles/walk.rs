//! The CPU cycle walk's round group: the bytecode product (slot 0), the RAM
//! product (slot 1) and the mirror test (slot 3) proved together
//! over the source's bytecode, RAM and Pos groups.
//!
//! The product preparations register their inputs here. The mirror
//! preparation forms the walk when both are registered and its chunks match
//! the certified product digits followed by Pos. Otherwise each member proves alone.

mod blocks;
pub(crate) mod rounds;
#[cfg(test)]
mod tests;

use self::blocks::{Dictionary, Repeated};
use self::rounds::{lock, Acknowledgement, GroupRounds, Receipt};
use crate::plane::DigitWord;
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::{Chunk, Layout};
use binary_jolt_kernels::chunk_product::{
    BytecodeLane, ChunkCycleWalk, MirrorLane, RamLane, WalkMessages, WalkValues,
};
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::stages::reduce::cycles::ChunkMirror;
use jolt_field::F128;
use jolt_kernel_algorithms::lazy_ra::RetainedMemoryPolicy;
use jolt_kernels::{
    BoxedSumcheckGroup, KernelError, LifecycleViolation, SumcheckGroup, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    GroupMemberInput, GroupedRounds, RoundGroupKey, RoundGroupMember, SumcheckError,
};
use std::sync::{Arc, Mutex};

/// A product's weight and chunk reads at the final point.
pub(crate) type ProductValues = (F128, Vec<F128>);
/// The mirror's cycle weight, chunk reads and flipped reads at the final point.
pub(crate) type MirrorValues = (F128, Vec<F128>, Vec<F128>);

enum Lane<P, V> {
    Pending(P),
    Grouped {
        acknowledgement: Acknowledgement,
        values: Option<V>,
    },
    Released,
}

type Shared<P, V> = Arc<Mutex<Lane<P, V>>>;

/// A walk member's side: its inputs until the walk takes them or the member
/// proves alone, then its acknowledgements and final values.
pub(crate) struct WalkMember<P, V> {
    lane: Shared<P, V>,
    rounds: usize,
}

impl<P, V: Clone> WalkMember<P, V> {
    pub(crate) fn rounds(&self) -> usize {
        self.rounds
    }

    /// The inputs of a member no walk took, which then proves alone.
    pub(crate) fn release(&self) -> Option<P> {
        let mut lane = lock(&self.lane);
        if !matches!(*lane, Lane::Pending(_)) {
            return None;
        }
        match std::mem::replace(&mut *lane, Lane::Released) {
            Lane::Pending(inputs) => Some(inputs),
            Lane::Grouped { .. } | Lane::Released => None,
        }
    }

    pub(crate) fn round_group(&self) -> Option<RoundGroupMember> {
        match &*lock(&self.lane) {
            Lane::Grouped {
                acknowledgement, ..
            } => Some(acknowledgement.member()),
            Lane::Pending(_) | Lane::Released => None,
        }
    }

    pub(crate) fn accept_round(
        &self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        match &mut *lock(&self.lane) {
            Lane::Grouped {
                acknowledgement, ..
            } => acknowledgement.accept_round(bind, round),
            Lane::Pending(_) | Lane::Released => {
                Err(SumcheckError::UnsupportedGroupAcknowledgement)
            }
        }
    }

    pub(crate) fn accept_finish(&self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &mut *lock(&self.lane) {
            Lane::Grouped {
                acknowledgement, ..
            } => acknowledgement.accept_finish(bind),
            Lane::Pending(_) | Lane::Released => {
                Err(SumcheckError::UnsupportedGroupAcknowledgement)
            }
        }
    }

    pub(crate) fn values(&self) -> Result<V, SumcheckKernelError<F128>> {
        match &*lock(&self.lane) {
            Lane::Grouped {
                values: Some(values),
                ..
            } => Ok(values.clone()),
            _ => Err(SumcheckKernelError::InvariantViolation {
                reason: "the cycle walk has not finished",
            }),
        }
    }
}

/// The pending inputs of both products, taken together.
pub struct CycleWalkLanes {
    pub bytecode: BytecodeLane,
    pub ram: RamLane,
}

/// A registered product: its lane and its chunk descriptors.
struct Registered<P> {
    lane: Shared<P, ProductValues>,
    chunks: Vec<Chunk>,
}

/// The products registered for the walk, which stay registered once their
/// inputs leave, and the walk once formed, until a member transfers it.
#[derive(Default)]
pub(crate) struct CycleWalkState {
    bytecode: Option<Registered<BytecodeLane>>,
    ram: Option<Registered<RamLane>>,
    owner: Option<CycleWalkGroup>,
}

impl CycleWalkState {
    fn register<P>(
        lane: P,
        relation: &[(Chunk, Vec<F128>)],
        rounds: usize,
    ) -> (Registered<P>, WalkMember<P, ProductValues>) {
        let lane = Arc::new(Mutex::new(Lane::Pending(lane)));
        let registered = Registered {
            lane: Arc::clone(&lane),
            chunks: relation.iter().map(|(chunk, _)| *chunk).collect(),
        };
        (registered, WalkMember { lane, rounds })
    }

    pub(crate) fn bytecode(
        &mut self,
        lane: BytecodeLane,
        relation: &[(Chunk, Vec<F128>)],
    ) -> WalkMember<BytecodeLane, ProductValues> {
        let rounds = lane.group.cycles().ilog2() as usize;
        let (registered, member) = Self::register(lane, relation, rounds);
        self.bytecode = Some(registered);
        member
    }

    pub(crate) fn ram(
        &mut self,
        lane: RamLane,
        relation: &[(Chunk, Vec<F128>)],
    ) -> WalkMember<RamLane, ProductValues> {
        let rounds = lane.group.cycles().ilog2() as usize;
        let (registered, member) = Self::register(lane, relation, rounds);
        self.ram = Some(registered);
        member
    }

    /// Moves both products' pending inputs out, or neither. `Unwritten` means a
    /// product is not registered; `AlreadyTaken` means a walk, a member or an
    /// earlier call has its inputs.
    pub(crate) fn take_lanes(&mut self) -> Result<CycleWalkLanes, KernelError<F128>> {
        let refuse = |violation| KernelError::Lifecycle {
            resource: "cycle walk lanes",
            violation,
        };
        let (Some(bytecode), Some(ram)) = (&self.bytecode, &self.ram) else {
            return Err(refuse(LifecycleViolation::Unwritten));
        };
        let (mut bytecode, mut ram) = (lock(&bytecode.lane), lock(&ram.lane));
        if !matches!((&*bytecode, &*ram), (Lane::Pending(_), Lane::Pending(_))) {
            return Err(refuse(LifecycleViolation::AlreadyTaken));
        }
        match (
            std::mem::replace(&mut *bytecode, Lane::Released),
            std::mem::replace(&mut *ram, Lane::Released),
        ) {
            (Lane::Pending(bytecode), Lane::Pending(ram)) => Ok(CycleWalkLanes { bytecode, ram }),
            _ => Err(refuse(LifecycleViolation::AlreadyTaken)),
        }
    }

    /// The formed walk, to the first member that asks.
    pub(crate) fn take_owner<D: DigitWord>(
        &mut self,
    ) -> Option<BoxedSumcheckGroup<F128, BinaryProofState<D>>> {
        self.owner
            .take()
            .map(|owner| Box::new(owner) as BoxedSumcheckGroup<F128, BinaryProofState<D>>)
    }
}

/// Forms the walk for the mirror relation when both products are pending
/// at its certified address points and the source holds the Pos group
/// for the rest. `None` leaves every member to prove alone.
pub(crate) fn form<D: DigitWord>(
    session: &mut BinaryProofState<D>,
    layout: &Layout,
    relation: &ChunkMirror<F128>,
    mu: &[F128],
) -> Result<Option<WalkMember<(), MirrorValues>>, KernelError<F128>> {
    let (Some(bytecode), Some(ram)) = (&session.cycle_walk.bytecode, &session.cycle_walk.ram)
    else {
        return Ok(None);
    };
    let chunks = relation.chunks();
    let pos = layout.pos_ra();
    let (address, pos_points) = chunks.split_at(chunks.len().saturating_sub(pos.len()));
    if bytecode.chunks != layout.bytecode_ra()
        || ram.chunks != layout.ram_ra()
        || pos_points.iter().map(|(chunk, _)| chunk).ne(&pos)
    {
        return Ok(None);
    }
    let cycles = {
        let (Lane::Pending(bc), Lane::Pending(ram_lane)) =
            (&*lock(&bytecode.lane), &*lock(&ram.lane))
        else {
            return Ok(None);
        };
        let certified = bytecode
            .chunks
            .iter()
            .zip(&bc.points)
            .chain(ram.chunks.iter().zip(&ram_lane.points))
            .filter(|(chunk, _)| chunk.needs_mirror());
        if bc.points.len() != bytecode.chunks.len()
            || ram_lane.points.len() != ram.chunks.len()
            || certified.ne(address.iter().map(|(chunk, point)| (chunk, point)))
            || ram_lane.group.cycles() != bc.group.cycles()
        {
            return Ok(None);
        }
        bc.group.cycles()
    };
    let _ = session.prepare_source()?;
    let Ok(pos_group) = session.source.take_pos_group() else {
        return Ok(None);
    };
    let widths = pos_points
        .iter()
        .map(|(chunk, _)| usize::from(chunk.bits()));
    if pos_group.cycles() != cycles || pos_group.widths().iter().copied().ne(widths) {
        return Err(KernelError::InvariantViolation {
            reason: "the Pos group disagrees with the mirror's Pos chunks",
        });
    }
    let (Some(bytecode), Some(ram)) = (&session.cycle_walk.bytecode, &session.cycle_walk.ram)
    else {
        return Ok(None);
    };
    let (bytecode, ram) = (Arc::clone(&bytecode.lane), Arc::clone(&ram.lane));
    let rounds = cycles.ilog2() as usize;
    let key = RoundGroupKey::default();
    let receipt = Arc::new(Mutex::new(Receipt::default()));
    let acknowledgement =
        |slot| Acknowledgement::new(key.clone(), Arc::clone(&receipt), slot, rounds);
    let (Lane::Pending(bc), Lane::Pending(ram_lane)) = (
        std::mem::replace(&mut *lock(&bytecode), grouped(acknowledgement(0))),
        std::mem::replace(&mut *lock(&ram), grouped(acknowledgement(1))),
    ) else {
        return Err(KernelError::InvariantViolation {
            reason: "a cycle walk product left its lane",
        });
    };
    let mirror_lane = MirrorLane {
        pos: pos_group,
        points: pos_points.iter().map(|(_, point)| point.clone()).collect(),
        mu: mu.to_vec(),
        r_3: relation.r_3().to_vec(),
    };
    let walk = if let Some(dictionary) = Dictionary::new(&bc, &ram_lane, &mirror_lane) {
        let blocks = Repeated::new(dictionary, bc, ram_lane, mirror_lane).ok_or(
            KernelError::InvariantViolation {
                reason: "invalid repeated block product geometry",
            },
        )?;
        Walk::Repeated(Box::new(blocks))
    } else {
        Walk::Full(Box::new(
            ChunkCycleWalk::new(bc, ram_lane, mirror_lane)
                .map_err(BinaryJoltKernelError::from)?
                .with_memory_policy(RetainedMemoryPolicy::Retain),
        ))
    };
    let mirror = Arc::new(Mutex::new(grouped(acknowledgement(3))));
    session.cycle_walk.owner = Some(CycleWalkGroup {
        walk,
        rounds: GroupRounds::new(key, receipt, vec![0, 1, 3], rounds),
        bytecode,
        ram,
        mirror: Arc::clone(&mirror),
    });
    Ok(Some(WalkMember {
        lane: mirror,
        rounds,
    }))
}

fn grouped<P, V>(acknowledgement: Acknowledgement) -> Lane<P, V> {
    Lane::Grouped {
        acknowledgement,
        values: None,
    }
}

enum Walk {
    Full(Box<ChunkCycleWalk>),
    Repeated(Box<Repeated>),
}

impl Walk {
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        bytecode: F128,
        mirror: F128,
    ) -> Result<WalkMessages, SumcheckError<F128>> {
        match self {
            Self::Full(walk) => walk.prove_round(bind, round, bytecode, mirror),
            Self::Repeated(walk) => walk.prove_round(bind),
        }
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<WalkValues, SumcheckError<F128>> {
        match self {
            Self::Full(walk) => walk.finish_rounds(bind),
            Self::Repeated(walk) => walk.finish_rounds(bind),
        }
    }
}

/// The walk's round group owner: it proves the three members' rounds and
/// leaves each member's final values in its lane.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(crate) struct CycleWalkGroup {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    walk: Walk,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    rounds: GroupRounds,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    bytecode: Shared<BytecodeLane, ProductValues>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    ram: Shared<RamLane, ProductValues>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    mirror: Shared<(), MirrorValues>,
}

fn deliver<P, V>(lane: &Shared<P, V>, delivered: V) -> Result<(), SumcheckError<F128>> {
    match &mut *lock(lane) {
        Lane::Grouped { values, .. } => {
            *values = Some(delivered);
            Ok(())
        }
        Lane::Pending(_) | Lane::Released => Err(SumcheckError::MissingEvaluationSource {
            kind: "cycle walk member",
        }),
    }
}

impl GroupedRounds<F128> for CycleWalkGroup {
    fn key(&self) -> &RoundGroupKey {
        self.rounds.key()
    }
    fn configure(&mut self, members: &[GroupMemberInput<F128>]) -> Result<(), SumcheckError<F128>> {
        self.rounds.configure(members)
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let walk = &mut self.walk;
        self.rounds
            .prove_round(bind, round, previous_claim, |claims| {
                let [bytecode, _, mirror] = claims else {
                    return Err(SumcheckError::MissingEvaluationSource {
                        kind: "cycle walk claims",
                    });
                };
                Ok(walk.prove_round(bind, round, *bytecode, *mirror)?.into())
            })
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        let Self {
            walk,
            rounds,
            bytecode,
            ram,
            mirror,
        } = self;
        rounds.finish_rounds(bind, || {
            let WalkValues {
                bytecode: bytecode_values,
                ram: ram_values,
                mirror: mirror_values,
            } = walk.finish_rounds(bind)?;
            deliver(bytecode, bytecode_values)?;
            deliver(ram, ram_values)?;
            deliver(mirror, mirror_values)
        })
    }
    fn final_native_claim(&self, slot: usize) -> Result<F128, SumcheckError<F128>> {
        self.rounds.final_native_claim(slot)
    }
}

impl<D: DigitWord> SumcheckGroup<F128, BinaryProofState<D>> for CycleWalkGroup {
    fn park_residue(self: Box<Self>, _: &mut BinaryProofState<D>) {
        drop(self);
    }
}
