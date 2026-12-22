//! Address-first RAM read checking over shared compact memory groups.

use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::state::{AddressColumn, BinaryProofState, ProofScope};
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::memory::ports::RamVirtualReads;
use binary_jolt_kernels::ram::{
    RamCore, RamError, RamOptions, RamPortProtection, RamPortValues, RamPortWriteColumn,
    RamReadPorts,
};
use binary_jolt_kernels::residency::{CpuResidency, Residency};
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::stages::memory::read::ram_read_checking::{
    RamReadChecking, RamReadCheckingInputClaims, RamReadCheckingOutputClaims,
};
use jolt_field::F128;
use jolt_kernels::{
    KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use std::sync::Arc;

/// Shares the memory trace and Inc lift, extracts the core's unbound address
/// column at a successful finish, and publishes it at retirement for the RAM
/// value member.
#[derive(Default)]
pub struct RamReadCheckingPrepare;

/// `FinishFailed` keeps a core whose finish was refused, so its rounds may
/// still complete; only `Finished` exposes claims and residue. `Failed` also
/// holds the place of the core while a finish consumes it.
#[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
enum RamKernelState<C> {
    Active(#[cfg_attr(feature = "allocative", allocative(skip))] C),
    FinishFailed(#[cfg_attr(feature = "allocative", allocative(skip))] C),
    Finished {
        claims: RamReadCheckingOutputClaims<F128>,
        residue: ReadResidue,
        shares: Vec<RamPortValues>,
    },
    Failed,
}

trait RamStorage: Send + 'static {
    fn with_core<R>(
        &mut self,
        run: impl FnOnce(&mut RamCore) -> Result<R, SumcheckError<F128>>,
    ) -> Result<R, SumcheckError<F128>>;

    fn into_core(self) -> Result<RamCore, SumcheckError<F128>>;
}

impl RamStorage for RamCore {
    #[inline]
    fn with_core<R>(
        &mut self,
        run: impl FnOnce(&mut RamCore) -> Result<R, SumcheckError<F128>>,
    ) -> Result<R, SumcheckError<F128>> {
        run(self)
    }

    #[inline]
    fn into_core(self) -> Result<RamCore, SumcheckError<F128>> {
        Ok(self)
    }
}

#[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
pub(crate) struct RamKernel<C = RamCore> {
    state: RamKernelState<C>,
    address_bits: usize,
    rounds: usize,
    point: Vec<F128>,
    port_retirement: Option<PortRetirement>,
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct PortRetirement {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    scope: ProofScope,
    bit: Box<[F128]>,
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
enum ReadResidue {
    Native(AddressColumn),
    Ports {
        retirement: PortRetirement,
        address: AddressColumn,
        writes: Vec<RamPortWriteColumn>,
    },
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RamReadChecking<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RamReadCheckingPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RamReadChecking<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RamReadChecking<F128>>>,
        KernelError<F128>,
    > {
        if session.has_scoped_ram() || !witness.ram_ports.is_empty() {
            return Err(KernelError::Unsupported {
                reason: "occupied RAM ports require scoped CPU read parameters",
            });
        }
        Ok(Box::new(Self::cpu_kernel(
            session,
            witness,
            inputs.relation,
            None,
        )?))
    }
}

impl RamReadCheckingPrepare {
    /// Prepares the host calculation without registering its port shares as proof openings.
    pub(crate) fn cpu_kernel<D: DigitWord>(
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        relation: &RamReadChecking<F128>,
        q: Option<&[F128]>,
    ) -> Result<RamKernel, KernelError<F128>> {
        let _span = tracing::info_span!("rv64i.memory.read.ram.prepare").entered();
        let occupied = session.has_scoped_ram();
        if occupied || !witness.ram_ports.is_empty() {
            session.check_scoped_ram_witness(witness)?;
        }
        let memory = session.memory_trace()?;
        if relation.a() != memory.address_bits()
            || relation.r_3().len() != memory.cycles().ilog2() as usize
        {
            return Err(KernelError::geometry(
                "RAM read geometry differs from the witness",
            ));
        }
        let initial = witness.initial_ram.host()?;
        let protection = relation
            .protection()
            .map(|(ranges, gamma)| RamPortProtection::new(relation.a(), ranges, gamma))
            .transpose()
            .map_err(BinaryJoltKernelError::from)?;
        // Each block stores a full phase checkpoint. Amortize it over
        // more entries on long traces while retaining enough parallel work.
        let phase_bits = match relation.a() {
            13..=16 => 8,
            17..=20 => 10,
            _ => 12,
        };
        let options = RamOptions {
            phase_bits,
            block_entries: (memory.cycles() / (64 * rayon::current_num_threads()))
                .clamp(4096, 16 << phase_bits),
        };
        let core = if occupied {
            let inc = session.inc_lift(relation.r_bit())?;
            let source = session.prepare_source()?;
            let native_inc = source.source().word_buffer(TraceLayout::inc_word()).ok_or(
                KernelError::InvariantViolation {
                    reason: "host RAM read requires the raw Inc column",
                },
            )?;
            RamCore::new_with_lifted_ports(
                memory,
                native_inc,
                Some(inc),
                initial,
                relation.r_bit(),
                relation.r_3(),
                options,
                RamReadPorts {
                    events: witness.ram_ports,
                    memory: relation
                        .ports()
                        .memory
                        .as_ref()
                        .map(|read| RamVirtualReads::new(&read.words, read.fold))
                        .transpose()
                        .map_err(KernelError::backend)?,
                    protection: protection.as_ref(),
                    q,
                },
                session.read_cycles.clone(),
            )
        } else {
            if q.is_some() {
                return Err(
                    BinaryJoltKernelError::from(RamError::UnexpectedPortProtectionPoint).into(),
                );
            }
            let weights = eq_table(relation.r_bit(), None).try_into().map_err(|_| {
                KernelError::InvariantViolation {
                    reason: "RAM read requires 64 bit weights",
                }
            })?;
            let inc = session.inc_lift(relation.r_bit())?;
            let lift = Arc::new(BitLinearMap::new(&weights));
            RamCore::new_native(
                memory,
                inc,
                initial,
                lift,
                relation.r_3(),
                options,
                protection.as_ref().map(RamPortProtection::parameters),
                session.read_cycles.clone(),
            )
        }
        .map_err(BinaryJoltKernelError::from)?;
        let rounds = core.num_rounds();
        // A nonempty plan takes the scoped projection even with no live events.
        let retire_ports = occupied || !relation.ports().plan().is_empty();
        Ok(RamKernel {
            state: RamKernelState::Active(core),
            address_bits: relation.a(),
            rounds,
            point: Vec::with_capacity(rounds),
            port_retirement: retire_ports.then(|| PortRetirement {
                scope: session.proof_scope(),
                bit: Box::from(relation.r_bit()),
            }),
        })
    }
}

impl<C: RamStorage> ProveRounds<F128> for RamKernel<C> {
    fn num_rounds(&self) -> usize {
        self.rounds
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let message = match &mut self.state {
            RamKernelState::Active(core) | RamKernelState::FinishFailed(core) => {
                core.with_core(|core| core.prove_round(bind, round, previous_claim))
            }
            RamKernelState::Finished { .. } | RamKernelState::Failed => {
                return Err(SumcheckError::WrongNumberOfRounds {
                    expected: self.rounds,
                    got: round,
                })
            }
        }?;
        if let Some(bind) = bind {
            self.point.push(bind);
        }
        Ok(message)
    }
    /// Finishes the core, then extracts its claims and address column. A
    /// refused finish keeps the core as `FinishFailed`; a finish after
    /// `Finished` drops the residue and leaves `Failed`.
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        let mut core = match std::mem::replace(&mut self.state, RamKernelState::Failed) {
            RamKernelState::Active(core) | RamKernelState::FinishFailed(core) => core,
            RamKernelState::Finished { .. } | RamKernelState::Failed => {
                return Err(SumcheckError::MissingEvaluationSource {
                    kind: "RAM final challenge",
                })
            }
        };
        if let Err(error) = core.with_core(|core| core.finish_rounds(bind)) {
            self.state = RamKernelState::FinishFailed(core);
            return Err(error);
        }
        self.point.push(bind);
        let core = core.into_core()?;
        let [ram_ra, ram_val] = core.final_values().map_err(BinaryJoltKernelError::from)?;
        let shares = core
            .port_final_values()
            .map_err(BinaryJoltKernelError::from)?
            .to_vec();
        let (column, writes) = core
            .into_read_columns()
            .map_err(BinaryJoltKernelError::from)?;
        let a_ram = self
            .point
            .get(..self.address_bits)
            .ok_or(RamError::PointLength {
                expected: self.address_bits,
                actual: self.point.len(),
            })
            .map_err(BinaryJoltKernelError::from)?
            .to_vec();
        let table = CpuResidency::from_host(&(), column).map_err(SumcheckError::backend)?;
        let address = AddressColumn { a_ram, table };
        let residue = match self.port_retirement.take() {
            Some(retirement) => ReadResidue::Ports {
                retirement,
                address,
                writes,
            },
            None => ReadResidue::Native(address),
        };
        self.state = RamKernelState::Finished {
            claims: RamReadCheckingOutputClaims::native(ram_ra, ram_val),
            residue,
            shares,
        };
        Ok(())
    }
}

impl<C: RamStorage, D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for RamKernel<C> {
    type Relation = RamReadChecking<F128>;
    fn output_claims(
        &mut self,
        _inputs: &RamReadCheckingInputClaims<F128>,
    ) -> Result<RamReadCheckingOutputClaims<F128>, SumcheckKernelError<F128>> {
        Ok(self.values()?.0)
    }
    fn park_residue(self: Box<Self>, session: &mut BinaryProofState<D>) {
        match self.state {
            RamKernelState::Finished { residue, .. } => match residue {
                ReadResidue::Ports {
                    retirement,
                    address,
                    writes,
                } => {
                    session.publish_port_projection(
                        retirement.scope,
                        address,
                        retirement.bit,
                        writes,
                    );
                }
                ReadResidue::Native(address) => session.publish_address(address),
            },
            RamKernelState::Active(_)
            | RamKernelState::FinishFailed(_)
            | RamKernelState::Failed => (),
        }
    }
}

impl<C> RamKernel<C> {
    pub(crate) fn values(
        &self,
    ) -> Result<(RamReadCheckingOutputClaims<F128>, &[RamPortValues]), SumcheckKernelError<F128>>
    {
        match &self.state {
            RamKernelState::Active(_) => Err(SumcheckKernelError::NotFullyBound {
                remaining: self.rounds.saturating_sub(self.point.len()),
            }),
            RamKernelState::FinishFailed(_) | RamKernelState::Failed => {
                Err(SumcheckKernelError::InvariantViolation {
                    reason: "RAM read completion failed",
                })
            }
            RamKernelState::Finished { claims, shares, .. } => Ok((claims.clone(), shares)),
        }
    }
}
