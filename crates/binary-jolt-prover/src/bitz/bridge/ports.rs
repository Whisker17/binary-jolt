//! Keccak's two hosted word-bit gathers over the shared port tables.

use super::bigint::prefix::{memory_words, port_tables, resident_tables, PortedProvider};
use super::members::BridgeMember;
use super::sources::{GatherTables, Pointers};
use super::{error, failure};
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use crate::plane::{BinaryJoltPlane, DigitWord};
use crate::stages::hosted::{HostedOutcome, HostedProver};
use crate::state::{BinaryProofState, HostMembers, MemberGroup, TakeHostedOutcomes};
use binary_jolt_kernels::memory::ports::RamPortEvents;
use binary_jolt_verifier::bitz::bridge::claims::PendingCycleClaim;
use binary_jolt_verifier::bitz::bridge::ports::{
    prefix::PortExit, OffsetGather, PortGeometry, PortPrefix,
};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::stages::memory::read::ports::RamMemoryRead;
use jolt_field::F128;
use jolt_kernels::KernelContext;

pub(crate) struct HashGathers {
    gathers: [OffsetGather; 2],
    providers: Vec<PortedProvider>,
    geometries: Vec<PortGeometry>,
    calls: Vec<Pointers>,
    bigint_ported: usize,
}

impl HashGathers {
    pub(crate) fn new(
        gathers: [OffsetGather; 2],
        providers: impl IntoIterator<Item = (PortGeometry, Vec<usize>)>,
        bigint_ported: usize,
        trace: usize,
    ) -> Result<Self, BinaryJoltProverError> {
        let mut run = Self {
            gathers,
            providers: Vec::new(),
            geometries: Vec::new(),
            calls: Vec::new(),
            bigint_ported,
        };
        for (geometry, cycles) in providers {
            run.providers.push(PortedProvider {
                provider: geometry.provider,
                words: geometry.words,
                log_records: geometry.records,
                live: cycles.len(),
            });
            run.geometries.push(geometry);
            run.calls
                .push(Pointers::sparse(cycles, trace).map_err(error)?);
        }
        Ok(run)
    }

    pub(crate) fn prepare(
        &self,
        events: &RamPortEvents,
        trace: usize,
        resident: bool,
    ) -> Result<HostMembers, BinaryJoltProverError> {
        let providers = self
            .providers
            .iter()
            .copied()
            .zip(&self.calls)
            .collect::<Vec<_>>();
        let ordered = |calls: &Pointers| calls.cycle_indices().windows(2).all(|w| w[0] < w[1]);
        let mut shared = if resident && self.calls.iter().all(ordered) {
            Some(resident_tables(&self.gathers, &providers, events)?.into_iter())
        } else {
            None
        };
        let members = self
            .gathers
            .iter()
            .map(|gather| {
                let (tables, mut fields) = if let Some(shared) = &mut shared {
                    shared.next().ok_or_else(shape)?
                } else {
                    let mut tables = GatherTables::new();
                    let fields = port_tables(gather, &providers, events, trace, &mut tables)?;
                    (tables, fields)
                };
                // The memory share uses the common slot. Hash deltas follow the bigint deltas.
                drop(fields.splice(1..1, std::iter::repeat_n(0..0, self.bigint_ported)));
                let member = BridgeMember::gather(tables, gather.value)
                    .map_err(error)?
                    .with_shares(fields);
                Ok::<Box<dyn HostedProver>, BinaryJoltProverError>(Box::new(member))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(HostMembers {
            group: MemberGroup::HashPrefix,
            members,
        })
    }

    pub(crate) fn complete<B: ?Sized, D: DigitWord>(
        self,
        r_bit: &[F128],
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<HashGatherExit, BinaryJoltProverError> {
        let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::HashPrefix));
        if outcomes.len() != self.gathers.len() {
            return Err(shape());
        }
        let first = outcomes.first().ok_or_else(shape)?;
        let _ = first.exit_claim.ok_or_else(shape)?;
        if outcomes.iter().any(|outcome| outcome.point != r_bit) {
            return Err(error(failure(
                "hash gathers ended away from the word-bit point",
            )));
        }
        let port_exit = PortExit::from_fields(
            self.bigint_ported + self.providers.len(),
            first.exit_fields.clone(),
        )
        .map_err(BinaryJoltVerifierError::from)?;
        let pending = PendingCycleClaim {
            r_bit: r_bit.to_vec(),
            alphas: outcomes.iter().map(|outcome| outcome.coefficient).collect(),
            residual: outcomes.iter().map(HostedOutcome::residual).sum(),
        };
        Ok(HashGatherExit {
            registration: self,
            pending,
            port_exit,
        })
    }
}

pub(crate) struct HashGatherExit {
    registration: HashGathers,
    pending: PendingCycleClaim,
    port_exit: PortExit,
}

impl HashGatherExit {
    pub(crate) fn residual(&self) -> F128 {
        self.pending.residual
    }

    pub(crate) fn memory(
        &self,
        combined: &mut Option<RamMemoryRead<F128>>,
        include_words: bool,
    ) -> Result<(), BinaryJoltProverError> {
        let target = self.port_exit.memory.ok_or_else(shape)?;
        let memory = combined.get_or_insert_with(|| RamMemoryRead {
            target,
            ..RamMemoryRead::default()
        });
        if include_words {
            let words = memory_words(
                self.pending
                    .alphas
                    .iter()
                    .copied()
                    .zip(&self.registration.gathers),
                &self.registration.providers,
                &self.pending.r_bit,
            )?;
            memory.words.extend(words);
        }
        Ok(())
    }

    pub(crate) fn port_prefix(&self) -> Result<Option<PortPrefix<'_>>, BinaryJoltProverError> {
        let deltas = self
            .port_exit
            .deltas
            .get(self.registration.bigint_ported..)
            .ok_or_else(shape)?;
        Ok(PortPrefix::new(
            self.registration.geometries.iter().cloned(),
            self.registration
                .gathers
                .iter()
                .zip(self.pending.alphas.iter().copied()),
            &self.pending.r_bit,
            deltas,
        )
        .map_err(BinaryJoltVerifierError::from)?)
    }
}
