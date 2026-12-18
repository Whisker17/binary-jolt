//! Kernel hooks separate phases without replacing the generated drivers.

use super::allocator::CountingAllocator;

use binary_jolt_prover::state::BinaryProofState;
#[path = "cpu.rs"]
pub mod cpu;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_prover::plane::{BinaryJoltPlane, BinaryWitnessView};
use cpu::CpuClockError;
use jolt_field::F128;
use jolt_kernels::{
    BoxedSumcheckGroup, KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckGroup,
    SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    GroupMemberInput, GroupedRounds, ProveRounds, RoundGroupKey, RoundGroupMember, SumcheckError,
};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputClaims, SumcheckOutputPoints,
};
use std::cell::Cell;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::profile::{record_phases, BATCHES};
pub use super::profile::{Phase, ProfileDetail};
use binary_jolt_prover::backend::BinaryJoltBackend;
use std::collections::BTreeMap;

thread_local! {
    /// Whether a hook measurement is open on this thread. A measurement
    /// opened inside another is refused: its time would count in both phases.
    static MEASURING: Cell<bool> = const { Cell::new(false) };
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct Timing {
    totals: Mutex<[Duration; Phase::TIMED.len()]>,
    details: Mutex<Vec<ProfileDetail>>,
    allocation_base: usize,
    cpu_enabled: bool,
    cpu_totals: Mutex<[Option<Duration>; Phase::TIMED.len()]>,
    cpu_details: Mutex<Vec<ProfileDetail>>,
}
impl Timing {
    pub fn with_profiles() -> Self {
        Self {
            totals: Mutex::new([Duration::ZERO; Phase::TIMED.len()]),
            details: Mutex::new(Vec::with_capacity(256)),
            allocation_base: 0,
            cpu_enabled: false,
            cpu_totals: Mutex::new([Some(Duration::ZERO); Phase::TIMED.len()]),
            cpu_details: Mutex::new(Vec::new()),
        }
    }

    pub fn record_phases(
        &self,
        prefix: &str,
        phases: &mut BTreeMap<String, Duration>,
        details: bool,
    ) {
        let records = details.then(|| self.details());
        record_phases(prefix, self.times(), records.as_deref(), phases);
    }

    pub fn for_batch(batch: usize, cpu_enabled: bool) -> Self {
        Self {
            allocation_base: 24 + 8 * batch,
            cpu_enabled,
            cpu_details: Mutex::new(if cpu_enabled {
                Vec::with_capacity(256)
            } else {
                Vec::new()
            }),
            ..Self::with_profiles()
        }
    }

    #[expect(
        clippy::unwrap_used,
        reason = "a poisoned timing mutex means a benchmark worker panicked"
    )]
    pub fn times(&self) -> [Duration; Phase::TIMED.len()] {
        *self.totals.lock().unwrap()
    }

    #[expect(
        clippy::unwrap_used,
        reason = "poisoned timing mutex means a benchmark worker panicked"
    )]
    pub fn cpu_times(&self) -> Result<[Duration; Phase::TIMED.len()], CpuClockError> {
        let values = self.cpu_totals.lock().unwrap();
        let mut result = [Duration::ZERO; Phase::TIMED.len()];
        for (output, value) in result.iter_mut().zip(values.iter()) {
            *output = value.ok_or(CpuClockError)?;
        }
        Ok(result)
    }

    #[expect(
        clippy::unwrap_used,
        reason = "poisoned timing mutex means a benchmark worker panicked"
    )]
    pub fn cpu_details(&self) -> Vec<ProfileDetail> {
        self.cpu_details.lock().unwrap().clone()
    }

    pub fn measure<T>(&self, phase: Phase, f: impl FnOnce() -> T) -> T {
        self.record(phase, None, f)
    }

    #[expect(
        clippy::unwrap_used,
        reason = "a poisoned timing mutex means a benchmark worker panicked"
    )]
    pub fn details(&self) -> Vec<ProfileDetail> {
        self.details.lock().unwrap().clone()
    }

    fn member<R, T>(&self, phase: Phase, round: Option<usize>, f: impl FnOnce() -> T) -> T {
        self.record(phase, Some((std::any::type_name::<R>(), round)), f)
    }

    #[expect(
        clippy::unwrap_used,
        reason = "a poisoned timing mutex means a benchmark worker panicked"
    )]
    fn record<T>(
        &self,
        phase: Phase,
        member: Option<(&'static str, Option<usize>)>,
        f: impl FnOnce() -> T,
    ) -> T {
        assert!(
            !MEASURING.replace(true),
            "a timing hook opened inside another on the same thread"
        );
        CountingAllocator::phase(self.allocation_base + phase.index());
        let start = Instant::now();
        let cpu_start = cpu::read(self.cpu_enabled);
        let result = f();
        let cpu_elapsed = cpu::delta(cpu_start, cpu::read(self.cpu_enabled));
        let elapsed = start.elapsed();
        MEASURING.set(false);
        self.totals.lock().unwrap()[phase.index()] += elapsed;
        if self.cpu_enabled {
            let mut totals = self.cpu_totals.lock().unwrap();
            totals[phase.index()] = cpu::add(totals[phase.index()], cpu_elapsed);
        }
        CountingAllocator::phase(self.allocation_base + Phase::Driver.index());
        if let Some((member, round)) = member {
            let mut details = self.details.lock().unwrap();
            if let Some(detail) = details.iter_mut().find(|detail| {
                (detail.member, detail.phase, detail.round) == (member, phase, round)
            }) {
                detail.elapsed += elapsed;
            } else {
                details.push(ProfileDetail {
                    member,
                    phase,
                    round,
                    elapsed,
                });
            }
            if let Some(cpu_elapsed) = cpu_elapsed.filter(|_| self.cpu_enabled) {
                let mut cpu_details = self.cpu_details.lock().unwrap();
                if let Some(detail) = cpu_details.iter_mut().find(|detail| {
                    (detail.member, detail.phase, detail.round) == (member, phase, round)
                }) {
                    detail.elapsed += cpu_elapsed;
                } else {
                    cpu_details.push(ProfileDetail {
                        member,
                        phase,
                        round,
                        elapsed: cpu_elapsed,
                    });
                }
            }
        }
        result
    }
}

pub fn timed<R: ConcreteSumcheck<F128> + 'static>(
    inner: Box<dyn PrepareKernelWithPlane<F128, R, BinaryJoltPlane, BinaryProofState>>,
    timing: &Arc<Timing>,
) -> Box<dyn PrepareKernelWithPlane<F128, R, BinaryJoltPlane, BinaryProofState>> {
    Box::new(TimedPrepare {
        inner,
        timing: Arc::clone(timing),
    })
}

struct TimedPrepare<R: ConcreteSumcheck<F128>> {
    inner: Box<dyn PrepareKernelWithPlane<F128, R, BinaryJoltPlane, BinaryProofState>>,
    timing: Arc<Timing>,
}
impl<R: ConcreteSumcheck<F128> + 'static>
    PrepareKernelWithPlane<F128, R, BinaryJoltPlane, BinaryProofState> for TimedPrepare<R>
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, R>,
    ) -> Result<Box<dyn SumcheckKernel<F128, BinaryProofState, Relation = R>>, KernelError<F128>>
    {
        let inner = self.timing.member::<R, _>(Phase::Prepare, None, || {
            self.inner.prepare_with_plane(session, witness, inputs)
        })?;
        Ok(Box::new(TimedKernel {
            inner,
            timing: Arc::clone(&self.timing),
        }))
    }
}
#[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
struct TimedKernel<R: ConcreteSumcheck<F128>> {
    inner: Box<dyn SumcheckKernel<F128, BinaryProofState, Relation = R>>,
    timing: Arc<Timing>,
}
impl<R: ConcreteSumcheck<F128>> ProveRounds<F128> for TimedKernel<R> {
    fn num_rounds(&self) -> usize {
        self.inner.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.timing.member::<R, _>(Phase::Rounds, Some(round), || {
            self.inner.prove_round(bind, round, claim)
        })
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.timing
            .member::<R, _>(Phase::Finish, None, || self.inner.finish_rounds(bind))
    }

    fn round_group(&self) -> Option<RoundGroupMember> {
        self.inner.round_group()
    }

    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        self.timing.member::<R, _>(Phase::Rounds, Some(round), || {
            self.inner.accept_group_round(bind, round)
        })
    }

    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.timing
            .member::<R, _>(Phase::Finish, None, || self.inner.accept_group_finish(bind))
    }
}

/// Times a transferred round-group owner once: configuration as preparation,
/// rounds, finish, and retirement as parking. Member acknowledgements are
/// timed separately and contain none of this work.
#[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
struct TimedGroup<S> {
    inner: BoxedSumcheckGroup<F128, S>,
    timing: Arc<Timing>,
}

impl<S> GroupedRounds<F128> for TimedGroup<S> {
    fn key(&self) -> &RoundGroupKey {
        self.inner.key()
    }

    fn configure(&mut self, members: &[GroupMemberInput<F128>]) -> Result<(), SumcheckError<F128>> {
        self.timing
            .member::<Self, _>(Phase::Prepare, None, || self.inner.configure(members))
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.timing
            .member::<Self, _>(Phase::Rounds, Some(round), || {
                self.inner.prove_round(bind, round, claim)
            })
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.timing
            .member::<Self, _>(Phase::Finish, None, || self.inner.finish_rounds(bind))
    }

    fn final_native_claim(&self, slot: usize) -> Result<F128, SumcheckError<F128>> {
        self.inner.final_native_claim(slot)
    }
}

impl<S: 'static> SumcheckGroup<F128, S> for TimedGroup<S> {
    fn park_residue(self: Box<Self>, state: &mut S) {
        let Self { inner, timing } = *self;
        timing.member::<Self, _>(Phase::Park, None, || inner.park_residue(state));
    }
}

impl<R: ConcreteSumcheck<F128> + 'static> SumcheckKernel<F128, BinaryProofState>
    for TimedKernel<R>
{
    type Relation = R;
    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F128, R>,
    ) -> Result<SumcheckOutputClaims<F128, R>, SumcheckKernelError<F128>> {
        self.timing
            .member::<R, _>(Phase::Extract, None, || self.inner.output_claims(inputs))
    }
    fn validate_derived_tables(
        &self,
        relation: &R,
        inputs: &SumcheckInputPoints<F128, R>,
        outputs: &SumcheckOutputPoints<F128, R>,
        challenges: &ConcreteSumcheckChallenges<F128, R>,
    ) -> Result<(), SumcheckKernelError<F128>> {
        self.timing.member::<R, _>(Phase::Extract, None, || {
            self.inner
                .validate_derived_tables(relation, inputs, outputs, challenges)
        })
    }
    fn park_residue(self: Box<Self>, session: &mut BinaryProofState) {
        let Self { inner, timing } = *self;
        timing.member::<R, _>(Phase::Park, None, || inner.park_residue(session));
    }
    fn take_round_group(
        &mut self,
        session: &mut BinaryProofState,
    ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState>>, KernelError<F128>> {
        let group = self.timing.member::<R, _>(Phase::Prepare, None, || {
            self.inner.take_round_group(session)
        })?;
        Ok(
            group.map(|inner| -> BoxedSumcheckGroup<F128, BinaryProofState> {
                Box::new(TimedGroup {
                    inner,
                    timing: Arc::clone(&self.timing),
                })
            }),
        )
    }
}

pub fn profiled_backend() -> (BinaryJoltBackend, [Arc<Timing>; BATCHES.len()]) {
    profiled_backend_with_cpu(false)
}

pub fn profiled_backend_with_cpu(
    cpu_enabled: bool,
) -> (BinaryJoltBackend, [Arc<Timing>; BATCHES.len()]) {
    let mut backend = BinaryJoltBackend::optimized();
    let timings = std::array::from_fn(|batch| Arc::new(Timing::for_batch(batch, cpu_enabled)));
    macro_rules! wrap {
            ($i:literal, $stage:ident, $($member:ident),+) => {
                $(backend.$stage.$member = timed(backend.$stage.$member, &timings[$i]);)+
            };
        }
    wrap!(0, spartan_outer, spartan_outer);
    wrap!(1, router_slots, router_short);
    wrap!(2, router_cycles, variant, shift, memory, compare, branch);
    wrap!(
        3,
        memory_read,
        registers_read_checking,
        ram_read_checking,
        ram_output_check
    );
    wrap!(
        5,
        memory_value,
        registers_val_evaluation,
        ram_val_evaluation
    );
    wrap!(6, memory_bytecode, bytecode_read_address);
    wrap!(
        7,
        reduce_cycles,
        bytecode_read_cycle,
        ram_ra_product,
        bits_reduction,
        chunk_mirror
    );
    (backend, timings)
}

#[cfg(test)]
mod tests {
    /// Group configuration, rounds, finish, and retirement are each timed once,
    /// by the owner wrapper; member acknowledgements are their own entries. A
    /// hook measured inside another would fail the run.
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixture failures are test failures")]
    fn grouped_batch_reports_each_phase_once() {
        use super::*;
        use crate::witness::{narrow, TraceFixture, WitnessFixture};
        use binary_jolt_prover::recorder::ClaimRecorder;
        use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
        use binary_jolt_verifier::stages::router::cycles::{RouterCycleBranch, RouterCycleShift};
        use binary_jolt_verifier::whir::WhirBits;
        use jolt_sumcheck::{
            prove_batch_with_groups, BatchMember, BatchPrelude, DegreeSchedule, RoundGroup,
            RoundLabels, RoundMember, SequentialRounds,
        };
        use jolt_transcript::{protocol_tag, prover_transcript, Keccak};
        use std::io::Error;
        use std::marker::PhantomData;

        /// Two-variable multilinear summands, one per slot, bound low variable first.
        #[cfg_attr(feature = "allocative", derive(Allocative))]
        struct Pair {
            #[cfg_attr(feature = "allocative", allocative(skip))]
            key: RoundGroupKey,
            tables: [Vec<F128>; 2],
            coefficients: [F128; 2],
        }

        impl Pair {
            fn bind(&mut self, challenge: F128) {
                for table in &mut self.tables {
                    *table = table
                        .chunks(2)
                        .map(|pair| pair[0] + challenge * (pair[1] - pair[0]))
                        .collect();
                }
            }
        }

        impl GroupedRounds<F128> for Pair {
            fn key(&self) -> &RoundGroupKey {
                &self.key
            }

            fn configure(
                &mut self,
                members: &[GroupMemberInput<F128>],
            ) -> Result<(), SumcheckError<F128>> {
                for member in members {
                    self.coefficients[member.slot] = member.coefficient;
                }
                Ok(())
            }

            fn prove_round(
                &mut self,
                bind: Option<F128>,
                _round: usize,
                _claim: F128,
            ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
                if let Some(challenge) = bind {
                    self.bind(challenge);
                }
                let mut coefficients = vec![F128::from_raw(0); 2];
                for (table, weight) in self.tables.iter().zip(self.coefficients) {
                    for pair in table.chunks(2) {
                        coefficients[0] += weight * pair[0];
                        coefficients[1] += weight * (pair[1] - pair[0]);
                    }
                }
                Ok(UnivariatePoly::new(coefficients))
            }

            fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
                self.bind(bind);
                Ok(())
            }

            fn final_native_claim(&self, slot: usize) -> Result<F128, SumcheckError<F128>> {
                Ok(self.tables[slot][0])
            }
        }

        impl SumcheckGroup<F128, BinaryProofState> for Pair {
            fn park_residue(self: Box<Self>, _: &mut BinaryProofState) {}
        }

        /// A member whose rounds its group computes; the first one carries the owner.
        #[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
        struct Acknowledging<R> {
            #[cfg_attr(feature = "allocative", allocative(skip))]
            key: RoundGroupKey,
            slot: usize,
            owner: Option<Box<Pair>>,
            #[cfg_attr(feature = "allocative", allocative(skip))]
            relation: PhantomData<fn() -> R>,
        }

        impl<R> ProveRounds<F128> for Acknowledging<R> {
            fn num_rounds(&self) -> usize {
                2
            }

            fn prove_round(
                &mut self,
                _: Option<F128>,
                _: usize,
                _: F128,
            ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
                Err(SumcheckError::backend(Error::other(
                    "a grouped member computes no round",
                )))
            }

            fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
                Err(SumcheckError::backend(Error::other(
                    "a grouped member binds nothing",
                )))
            }

            fn round_group(&self) -> Option<RoundGroupMember> {
                Some(RoundGroupMember {
                    key: self.key.clone(),
                    slot: self.slot,
                })
            }

            fn accept_group_round(
                &mut self,
                _: Option<F128>,
                _: usize,
            ) -> Result<(), SumcheckError<F128>> {
                Ok(())
            }

            fn accept_group_finish(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
                Ok(())
            }
        }

        impl<R: ConcreteSumcheck<F128> + 'static> SumcheckKernel<F128, BinaryProofState>
            for Acknowledging<R>
        {
            type Relation = R;

            fn output_claims(
                &mut self,
                _: &SumcheckInputClaims<F128, R>,
            ) -> Result<SumcheckOutputClaims<F128, R>, SumcheckKernelError<F128>> {
                Err(SumcheckKernelError::InvariantViolation {
                    reason: "the timing fixture extracts nothing",
                })
            }

            fn take_round_group(
                &mut self,
                _: &mut BinaryProofState,
            ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState>>, KernelError<F128>>
            {
                Ok(self
                    .owner
                    .take()
                    .map(|owner| -> BoxedSumcheckGroup<F128, BinaryProofState> { owner }))
            }
        }

        fn timed_member<R: ConcreteSumcheck<F128> + 'static>(
            timing: &Arc<Timing>,
            key: &RoundGroupKey,
            slot: usize,
            owner: Option<Pair>,
        ) -> TimedKernel<R> {
            TimedKernel {
                inner: Box::new(Acknowledging::<R> {
                    key: key.clone(),
                    slot,
                    owner: owner.map(Box::new),
                    relation: PhantomData,
                }),
                timing: Arc::clone(timing),
            }
        }

        let timing = Arc::new(Timing::with_profiles());
        let key = RoundGroupKey::default();
        let tables =
            [[3, 5, 7, 11], [13, 17, 19, 23]].map(|table| table.map(F128::from_raw).to_vec());
        let sums = tables.clone().map(|table| table.into_iter().sum::<F128>());
        let owner = Pair {
            key: key.clone(),
            tables,
            coefficients: [F128::from_raw(0); 2],
        };
        let mut branch = timed_member::<RouterCycleBranch<F128>>(&timing, &key, 0, Some(owner));
        let mut shift = timed_member::<RouterCycleShift<F128>>(&timing, &key, 1, None);
        let fixture =
            WitnessFixture::from_trace(TraceFixture::<WhirBits>::looped(6).unwrap()).unwrap();
        let mut session = BinaryProofState::for_witness(narrow(&fixture.witness).unwrap()).unwrap();
        let mut owners: Vec<_> = [
            branch.take_round_group(&mut session).unwrap(),
            shift.take_round_group(&mut session).unwrap(),
        ]
        .into_iter()
        .flatten()
        .collect();
        assert_eq!(owners.len(), 1);
        let prelude = BatchPrelude::try_new_scheduled(
            sums.into_iter()
                .zip([29, 31])
                .map(|(input_claim, coefficient)| BatchMember {
                    input_claim,
                    coefficient: F128::from_raw(coefficient),
                    windows: vec![(0, 2)],
                })
                .collect(),
            DegreeSchedule::binary_uniform(2, 1),
        )
        .unwrap();
        let _ = prove_batch_with_groups(
            &prelude,
            &mut [
                RoundMember {
                    rounds: &mut branch,
                    labels: RoundLabels::NONE,
                },
                RoundMember {
                    rounds: &mut shift,
                    labels: RoundLabels::NONE,
                },
            ],
            &mut owners
                .iter_mut()
                .map(|owner| RoundGroup {
                    rounds: &mut **owner,
                    labels: RoundLabels::NONE,
                })
                .collect::<Vec<_>>(),
            &mut SequentialRounds,
            &mut ClaimRecorder::default(),
            &mut prover_transcript::<Keccak>(&protocol_tag(b"timing"), b""),
        )
        .unwrap();
        for owner in owners {
            owner.park_residue(&mut session);
        }
        Box::new(branch).park_residue(&mut session);
        Box::new(shift).park_residue(&mut session);

        let mut phases = BTreeMap::new();
        timing.record_phases("batch", &mut phases, true);
        let mut expected: Vec<String> = Phase::TIMED
            .iter()
            .flat_map(|phase| {
                [
                    format!("batch_{}", phase.label()),
                    format!("batch_unattributed_{}", phase.label()),
                ]
            })
            .collect();
        for member in ["RouterCycleBranch", "RouterCycleShift", "TimedGroup"] {
            for phase in ["prepare", "rounds", "round0", "round1", "finish", "park"] {
                expected.push(format!("batch_{member}_{phase}"));
            }
        }
        expected.sort();
        assert_eq!(phases.keys().cloned().collect::<Vec<_>>(), expected);
        for phase in Phase::TIMED {
            assert_eq!(
                phases[&format!("batch_unattributed_{}", phase.label())],
                Duration::ZERO
            );
        }
    }

    #[test]
    #[should_panic(expected = "a timing hook opened inside another on the same thread")]
    fn enclosed_measurement_is_refused() {
        use super::{Phase, Timing};

        let timing = Timing::with_profiles();
        timing.measure(Phase::Extract, || timing.measure(Phase::Park, || ()));
    }
}
