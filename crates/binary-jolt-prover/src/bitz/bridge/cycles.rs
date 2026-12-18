use super::failure;
use super::sources::projection::cycle::{CycleScale, EndpointBatch};
use super::sources::PushedRead;
use crate::error::BinaryJoltProverError;
use crate::optimized::routers::attached::{CycleCompletion, RegisterCycleTerms};
use crate::plane::{BinaryJoltPlane, DigitWord};
use crate::stages::hosted::device::{
    missing_completion, CycleOutputSpec, CycleWeightOpening, DeviceCompletion, HostedDeviceSpec,
    NativeCyclesSpec, ResidentBigintCycleSpec, ResidentJoinPosition,
};
use crate::stages::hosted::HostedProver;
use crate::state::{BinaryProofState, HostMembers, MemberGroup};
use binary_jolt_verifier::bitz::bridge::gather::CYCLE_DEGREE;
use jolt_field::{Field, F128};
use jolt_kernels::KernelContext;
use jolt_poly::UnivariatePoly;
use jolt_prover::ProverError;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use std::sync::{Arc, OnceLock};

/// The existing hosted wire member; all numerical work runs in the native group.
pub(super) struct NativeCycles {
    completion: Arc<CycleCompletion>,
    degrees: Vec<usize>,
    input: F128,
    output: CycleOutput,
    point: Vec<F128>,
    joined: Vec<(usize, CycleOutput)>,
}

type DeviceCycleCache<'a> = (&'a EndpointBatch, &'a [F128], F128);

struct CycleOutput {
    pushed: PushedEndpoints,
    device_scales: Vec<Option<CycleScale>>,
    weight_openings: OnceLock<Vec<Option<CycleWeightOpening>>>,
    scalars: Vec<usize>,
    coverage: Vec<PushedRead>,
}

pub(crate) struct CycleRegistration {
    terms: RegisterCycleTerms,
    member: NativeCycles,
}

impl CycleRegistration {
    pub(super) fn new(terms: RegisterCycleTerms, member: NativeCycles) -> Self {
        Self { terms, member }
    }

    pub(crate) fn join(mut self, other: Self) -> Result<Self, BinaryJoltProverError> {
        if self.member.degrees != other.member.degrees || !other.member.joined.is_empty() {
            return Err(ProverError::from(failure("joined cycle member shape")).into());
        }
        let (slots, left_reads) = self
            .terms
            .join(other.terms)
            .map_err(SumcheckError::backend)
            .map_err(ProverError::from)?;
        let mut right = other.member.output;
        for slot in &mut right.scalars {
            *slot = *(slots.get(*slot))
                .ok_or_else(|| ProverError::from(failure("joined cycle scalar")))?;
        }
        self.member.joined.push((left_reads, right));
        self.member.input += other.member.input;
        Ok(self)
    }

    pub(crate) fn with_scalar(
        mut self,
        scalar: Option<Self>,
    ) -> Result<Self, BinaryJoltProverError> {
        if let Some(scalar) = scalar {
            self = self.join(scalar)?;
        }
        Ok(self)
    }

    pub(crate) fn queue<B: ?Sized, D: DigitWord>(
        self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        kernels
            .apply_state(self.terms)
            .map_err(SumcheckError::backend)
            .map_err(ProverError::from)?;
        kernels.apply_state(HostMembers {
            group: MemberGroup::Gather,
            members: vec![Box::new(self.member)],
        });
        Ok(())
    }

    pub(crate) fn queue_joined_resident<B: ?Sized, D: DigitWord>(
        mut self,
        resident: Box<dyn HostedProver>,
        scalar: Option<Self>,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        let position = if let Some(scalar) = scalar {
            if !scalar.member.joined.is_empty() || !scalar.terms.reads.order.is_empty() {
                return Err(ProverError::from(failure("joined resident cycle shape")).into());
            }
            self = self.join(scalar)?;
            ResidentJoinPosition::AroundResident
        } else {
            ResidentJoinPosition::BeforeResident
        };
        self.queue_resident(resident, position, kernels)
    }

    pub(crate) fn queue_after_resident<B: ?Sized, D: DigitWord>(
        self,
        resident: Box<dyn HostedProver>,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        if !self.member.joined.is_empty() || !self.terms.reads.order.is_empty() {
            return Err(ProverError::from(failure("joined resident cycle shape")).into());
        }
        self.queue_resident(resident, ResidentJoinPosition::AfterResident, kernels)
    }

    fn queue_resident<B: ?Sized, D: DigitWord>(
        self,
        resident: Box<dyn HostedProver>,
        position: ResidentJoinPosition,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        let resident_spec = match resident.device_spec() {
            Some(HostedDeviceSpec::ResidentBigintCycle(spec)) => spec,
            _ => return Err(ProverError::from(failure("joined resident cycle member")).into()),
        };
        if resident.exits() || self.member.degrees != resident.degrees() {
            return Err(ProverError::from(failure("joined resident cycle shape")).into());
        }
        kernels
            .apply_state(self.terms)
            .map_err(SumcheckError::backend)
            .map_err(ProverError::from)?;
        kernels.apply_state(HostMembers {
            group: MemberGroup::Gather,
            members: vec![Box::new(JoinedResidentCycles {
                native: self.member,
                resident,
                resident_spec,
                position,
            })],
        });
        Ok(())
    }
}

struct JoinedResidentCycles {
    native: NativeCycles,
    resident: Box<dyn HostedProver>,
    resident_spec: ResidentBigintCycleSpec,
    position: ResidentJoinPosition,
}

impl ProveRounds<F128> for JoinedResidentCycles {
    fn num_rounds(&self) -> usize {
        self.native.degrees.len()
    }

    fn prove_round(
        &mut self,
        _bind: Option<F128>,
        _round: usize,
        _claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Err(SumcheckError::backend(failure(
            "joined resident bigint cycle requires device execution",
        )))
    }

    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        Err(SumcheckError::backend(failure(
            "joined resident bigint cycle requires device execution",
        )))
    }
}

impl HostedProver for JoinedResidentCycles {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        let Some(HostedDeviceSpec::NativeCycles(native)) = self.native.device_spec() else {
            return None;
        };
        Some(HostedDeviceSpec::JoinedResidentBigintCycle(
            native,
            self.resident_spec,
            self.position,
        ))
    }

    fn complete_from_device(
        &self,
        _point: &[F128],
        wire: &[F128],
        completion: DeviceCompletion,
    ) -> Result<(), SumcheckError<F128>> {
        let scalar_tail = match self.position {
            ResidentJoinPosition::BeforeResident => false,
            ResidentJoinPosition::AfterResident => true,
            ResidentJoinPosition::AroundResident if !self.native.joined.is_empty() => true,
            ResidentJoinPosition::AroundResident => {
                return Err(missing_completion("joined resident cycle tail"));
            }
        };
        self.native.complete_groups(wire, completion, scalar_tail)
    }

    fn degrees(&self) -> &[usize] {
        &self.native.degrees
    }

    fn input_claim(&self) -> F128 {
        self.native.input + self.resident.input_claim()
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Err(SumcheckError::backend(failure(
            "joined resident bigint cycle requires device execution",
        )))
    }
}

enum PushedEndpoints {
    Host {
        reads: Vec<PushedRead>,
        batch: Option<Arc<EndpointBatch>>,
    },
}

impl NativeCycles {
    pub fn new(
        completion: Arc<CycleCompletion>,
        rounds: usize,
        input: F128,
        pushed: Vec<PushedRead>,
        batch: Option<Arc<EndpointBatch>>,
        scalars: Vec<usize>,
    ) -> Self {
        Self::new_inner(
            completion,
            rounds,
            input,
            PushedEndpoints::Host {
                reads: pushed,
                batch,
            },
            scalars,
        )
    }

    fn new_inner(
        completion: Arc<CycleCompletion>,
        rounds: usize,
        input: F128,
        pushed: PushedEndpoints,
        scalars: Vec<usize>,
    ) -> Self {
        Self {
            completion,
            degrees: vec![CYCLE_DEGREE; rounds],
            input,
            output: CycleOutput {
                pushed,
                device_scales: Vec::new(),
                weight_openings: OnceLock::new(),
                scalars,
                coverage: Vec::new(),
            },
            point: Vec::with_capacity(rounds),
            joined: Vec::new(),
        }
    }

    pub(super) fn with_coverage(mut self, coverage: Vec<PushedRead>) -> Self {
        self.output.coverage = coverage;
        self
    }

    pub(super) fn with_device_scales(mut self, scales: Vec<Option<CycleScale>>) -> Self {
        self.output.device_scales = scales;
        self
    }

    fn complete_groups(
        &self,
        wire: &[F128],
        completion: DeviceCompletion,
        scalar_tail: bool,
    ) -> Result<(), SumcheckError<F128>> {
        let DeviceCompletion::NativeCycles { coverage } = completion else {
            return Err(missing_completion("native cycle endpoint state"));
        };
        let mut coverage = coverage.into_iter();
        let mut caches = Vec::new();
        let mut remaining = wire;
        let mut start = 0;
        let mut current = &self.output;
        for (end, next) in &self.joined {
            let count = end
                .checked_sub(start)
                .ok_or_else(|| missing_completion("joined cycle read order"))?;
            let (fields, rest) = remaining
                .split_at_checked(current.wire_len(count))
                .ok_or_else(|| missing_completion("joined cycle wire"))?;
            caches.extend(current.device_cache(fields, &mut coverage)?);
            remaining = rest;
            start = *end;
            current = next;
        }
        if remaining.len() < current.wire_len(0) {
            return Err(missing_completion("native cycle wire"));
        }
        if scalar_tail {
            // Resident outputs precede the scalar registration, which has no ordered reads.
            remaining = &remaining[remaining.len() - current.wire_len(0)..];
        }
        caches.extend(current.device_cache(remaining, &mut coverage)?);
        if coverage.next().is_some() {
            return Err(missing_completion("extra cycle coverage"));
        }
        for (batch, reads, coverage) in caches {
            batch
                .complete_from_device(reads, coverage)
                .map_err(SumcheckError::backend)?;
        }
        Ok(())
    }
}

impl ProveRounds<F128> for NativeCycles {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if round >= self.degrees.len() || (round == 0) != bind.is_none() {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "native cycle attachment transition",
            });
        }
        self.point.extend(bind);
        if self.point.len() != round {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.point.len(),
                got: round,
            });
        }
        self.completion.round(round, claim)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.point.push(bind);
        if self.point != self.completion.claims()?.point {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "native cycle attachment endpoint",
            });
        }
        Ok(())
    }
}

impl HostedProver for NativeCycles {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::NativeCycles(NativeCyclesSpec {
            group_key: Arc::as_ptr(&self.completion).addr(),
            // Joining can merge weights for the same source from both halves.
            first: self.output.device_spec(self.joined.is_empty()),
            joined: self
                .joined
                .iter()
                .map(|(split, output)| (*split, output.device_spec(false)))
                .collect(),
        }))
    }

    fn complete_from_device(
        &self,
        _point: &[F128],
        wire: &[F128],
        completion: DeviceCompletion,
    ) -> Result<(), SumcheckError<F128>> {
        self.complete_groups(wire, completion, false)
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }
    fn input_claim(&self) -> F128 {
        self.input
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let reads = &self.completion.claims()?.reads;
        let mut outputs = Vec::new();
        let mut current = &self.output;
        let mut start = 0;
        for (end, next) in &self.joined {
            let slice = reads
                .get(start..*end)
                .ok_or(SumcheckError::MissingEvaluationSource {
                    kind: "joined cycle read endpoint",
                })?;
            outputs.extend(current.claims(&self.completion, slice)?);
            current = next;
            start = *end;
        }
        if self.joined.is_empty() {
            return current.claims(&self.completion, reads);
        }
        outputs.extend(current.claims(&self.completion, &reads[start..])?);
        Ok(outputs)
    }
}

impl CycleOutput {
    fn wire_len(&self, ordered_reads: usize) -> usize {
        let PushedEndpoints::Host { reads, .. } = &self.pushed;
        reads.len() + ordered_reads + self.scalars.len() + self.coverage.len()
    }

    fn device_cache<'a>(
        &'a self,
        wire: &'a [F128],
        coverage: &mut impl Iterator<Item = F128>,
    ) -> Result<Option<DeviceCycleCache<'a>>, SumcheckError<F128>> {
        let PushedEndpoints::Host { reads, batch } = &self.pushed;
        let pushed = wire
            .get(..reads.len())
            .ok_or_else(|| missing_completion("pushed cycle reads"))?;
        match (batch, batch.as_ref().and_then(|_| coverage.next())) {
            (None, None) => Ok(None),
            (Some(batch), Some(coverage)) if batch.completed().is_none() => {
                Ok(Some((batch, pushed, coverage)))
            }
            _ => Err(missing_completion("native cycle coverage cache")),
        }
    }

    fn device_spec(&self, separate_weights: bool) -> CycleOutputSpec<'_> {
        let PushedEndpoints::Host { reads, batch } = &self.pushed;
        CycleOutputSpec {
            pushed_reads: reads,
            weight_openings: if separate_weights {
                self.weight_openings.get_or_init(|| {
                    self.device_scales
                        .iter()
                        .zip(reads)
                        .map(|(scale, read)| {
                            let scale = scale.as_ref().filter(|_| !read.is_factored())?;
                            Some(CycleWeightOpening {
                                column: scale.source,
                                inverse: scale.alpha.inverse()?,
                            })
                        })
                        .collect()
                })
            } else {
                &[]
            },
            scalar_slots: &self.scalars,
            coverage: &self.coverage,
            cached_coverage_cycles: batch.as_ref().map(|batch| batch.cycles()),
        }
    }

    fn claims(
        &self,
        completion: &CycleCompletion,
        reads: &[F128],
    ) -> Result<Vec<F128>, SumcheckError<F128>> {
        let claims = completion.claims()?;
        let mut outputs = match &self.pushed {
            PushedEndpoints::Host {
                reads,
                batch: Some(batch),
            } => batch
                .evaluate(reads, &claims.equality)
                .map_err(|source| SumcheckError::backend(failure(source.to_string())))?
                .reads
                .clone(),
            PushedEndpoints::Host { reads, batch: None } => reads
                .iter()
                .map(|read| read.evaluate_tensor(&claims.equality))
                .collect::<Result<Vec<_>, _>>()
                .map_err(SumcheckError::backend)?,
        };
        outputs.extend_from_slice(reads);
        let sources = completion.sources()?;
        for &slot in &self.scalars {
            outputs.push(
                *sources
                    .get(slot)
                    .ok_or(SumcheckError::MissingEvaluationSource {
                        kind: "native cycle scalar endpoint",
                    })?,
            );
        }
        for coverage in &self.coverage {
            outputs.push(
                coverage
                    .evaluate_tensor(&claims.equality)
                    .map_err(SumcheckError::backend)?,
            );
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use crate::bitz::bridge::sources::{projection::cycle::EndpointPlan, Pointers};
    use crate::prover::backend::{DeviceMemberTerminal, PublishHosted};
    use crate::state::Host;
    use jolt_field::One;
    use jolt_poly::{PointRef, TensorEqTable};
    use std::error::Error;

    // keep: (d) compare the continuation's cached coverage and wire values with CPU extraction.
    #[test]
    fn native_device_endpoint_feeds_the_same_coverage_cache() -> Result<(), Box<dyn Error>> {
        let point = [F128::from_raw(13), F128::from_raw(17), F128::from_raw(23)];
        let pointers = Pointers::sparse(vec![1, 2, 1, 4], 8)?;
        let weights = [2, 7, 8, 11].map(F128::from_raw);
        let reads = [pointers.read(weights.to_vec())?];
        let reference = EndpointBatch::new(EndpointPlan::new(&pointers, 1));
        let equality = TensorEqTable::new(&PointRef::low_to_high(&point));
        let expected = reference
            .evaluate(&reads, &equality)
            .map_err(|e| failure(e.to_string()))?;
        let cache = Arc::new(EndpointBatch::new(EndpointPlan::new(&pointers, 1)));
        let member = NativeCycles::new(
            Arc::default(),
            point.len(),
            F128::one(),
            Vec::from(reads),
            Some(Arc::clone(&cache)),
            Vec::new(),
        );
        let Some(HostedDeviceSpec::NativeCycles(spec)) = member.device_spec() else {
            return Err("missing native cycle descriptor".into());
        };
        let cycles = spec
            .first
            .cached_coverage_cycles
            .ok_or("missing coverage inputs")?;
        let sum_weights = |cycles: &[usize]| {
            cycles
                .iter()
                .map(|&cycle| equality.evaluate_index(cycle))
                .sum::<F128>()
        };
        let coverage = sum_weights(cycles);
        let [read] = spec.first.pushed_reads else {
            return Err("missing pushed read".into());
        };
        let evaluation = read
            .spans()
            .flat_map(|(start, weights)| read.cycles().iter().skip(start).zip(weights))
            .map(|(&cycle, &weight)| equality.evaluate_index(cycle) * weight)
            .sum();
        let request = PublishHosted::from_device(
            Host::Cycles,
            vec![Box::new(member)],
            &point,
            vec![DeviceMemberTerminal {
                coefficient: F128::one(),
                final_claim: F128::one(),
                output_claims: vec![evaluation],
                completion: DeviceCompletion::NativeCycles {
                    coverage: vec![coverage],
                },
            }],
            None,
        )?;
        let actual = cache
            .completed()
            .ok_or("device cache was not populated")?
            .map_err(|e| failure(e.to_string()))?;
        assert_eq!(actual.reads, expected.reads);
        assert_eq!(actual.coverage, expected.coverage);
        let [outcome] = request.outcomes.as_slice() else {
            return Err("expected a native cycle outcome".into());
        };
        assert_eq!(outcome.output_claims, expected.reads);
        Ok(())
    }

    struct StubResidentCycle {
        spec: ResidentBigintCycleSpec,
        degrees: Vec<usize>,
        input: F128,
    }

    impl ProveRounds<F128> for StubResidentCycle {
        fn num_rounds(&self) -> usize {
            self.degrees.len()
        }
        fn prove_round(
            &mut self,
            _bind: Option<F128>,
            _round: usize,
            _claim: F128,
        ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
            Err(SumcheckError::backend(failure("stub resident")))
        }
        fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
            Err(SumcheckError::backend(failure("stub resident")))
        }
    }

    impl HostedProver for StubResidentCycle {
        fn absorbs_input(&self) -> bool {
            false
        }
        fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
            Some(HostedDeviceSpec::ResidentBigintCycle(self.spec))
        }
        fn degrees(&self) -> &[usize] {
            &self.degrees
        }
        fn input_claim(&self) -> F128 {
            self.input
        }
        fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
            Err(SumcheckError::backend(failure("stub resident")))
        }
    }

    // keep: (a) M+scalar, Xbigint+scalar, and M+Xbigint+scalar emit one Gather spec and complete in wire order.
    #[test]
    fn single_gather_join_positions_and_completion_order() -> Result<(), Box<dyn Error>> {
        use crate::bitz::bridge::sources::{ColumnValues, ReadColumns, SourceColumn};
        use binary_jolt_kernels::router::cycle::SparseCycleColumn;
        use binary_jolt_verifier::bitz::bridge::claims::SourceId;

        let point = [F128::from_raw(13), F128::from_raw(17), F128::from_raw(23)];
        let r_bit = [F128::from_raw(3); 6];
        let m_pointers = Pointers::sparse(vec![1, 4], 8)?;
        let s_pointers = Pointers::sparse(vec![2, 5], 8)?;
        type Registered = (CycleRegistration, Option<Arc<EndpointBatch>>);
        fn make_reg(
            pointers: &Pointers,
            r_bit: &[F128],
            cycle: usize,
            weight: u128,
            input: u128,
            with_cache: bool,
        ) -> Result<Registered, Box<dyn Error>> {
            let read = pointers.read(vec![F128::from_raw(weight); 2])?;
            let cache =
                with_cache.then(|| Arc::new(EndpointBatch::new(EndpointPlan::new(pointers, 1))));
            let completion = Arc::new(CycleCompletion::default());
            let terms = RegisterCycleTerms {
                columns: vec![SourceColumn {
                    source: SourceId::RdOut,
                    values: ColumnValues::sparse(8, vec![(cycle, 7)]),
                }],
                weights: vec![SparseCycleColumn::new(
                    3,
                    vec![(cycle, F128::from_raw(weight))],
                )?],
                extra_weights: None,
                reads: ReadColumns::default(),
                completion: Arc::clone(&completion),
                r_bit: r_bit.to_vec(),
                projection: None,
            };
            let member = NativeCycles::new(
                completion,
                3,
                F128::from_raw(input),
                vec![read],
                cache.clone(),
                Vec::new(),
            );
            Ok((CycleRegistration::new(terms, member), cache))
        }

        // M + scalar without Xbigint emits NativeCycles with one read split.
        let (m_reg, m_cache) = make_reg(&m_pointers, &r_bit, 1, 2, 10, true)?;
        let (s_reg, _) = make_reg(&s_pointers, &r_bit, 2, 5, 20, false)?;
        let m_plus_s = m_reg.with_scalar(Some(s_reg))?;
        let Some(HostedDeviceSpec::NativeCycles(spec)) = m_plus_s.member.device_spec() else {
            return Err("M + scalar must expose NativeCycles device_spec".into());
        };
        assert_eq!(spec.joined.len(), 1);
        assert_eq!(m_plus_s.member.input_claim(), F128::from_raw(0x0a ^ 0x14));
        m_plus_s.member.complete_from_device(
            &point,
            &[F128::from_raw(111), F128::from_raw(222)],
            DeviceCompletion::NativeCycles {
                coverage: vec![F128::from_raw(333)],
            },
        )?;
        let m_cache = m_cache.ok_or("missing cache")?;
        let completed = m_cache
            .completed()
            .ok_or("M cache not completed")?
            .map_err(|e| failure(e.to_string()))?;
        assert_eq!(completed.reads, vec![F128::from_raw(111)]);
        assert_eq!(completed.coverage, F128::from_raw(333));

        let resident_spec = ResidentBigintCycleSpec {
            log_t: 3,
            ported_classes: 1,
            sends_scalar_cells: false,
        };
        let make_resident = || {
            Box::new(StubResidentCycle {
                spec: resident_spec,
                degrees: vec![CYCLE_DEGREE; 3],
                input: F128::from_raw(40),
            }) as Box<dyn HostedProver>
        };

        // Xbigint + scalar (AfterResident): wire order [X, scalar].
        let (s_reg, _) = make_reg(&s_pointers, &r_bit, 2, 5, 20, false)?;
        let after = JoinedResidentCycles {
            native: s_reg.member,
            resident: make_resident(),
            resident_spec,
            position: ResidentJoinPosition::AfterResident,
        };
        assert!(matches!(
            after.device_spec(),
            Some(HostedDeviceSpec::JoinedResidentBigintCycle(
                native,
                _,
                ResidentJoinPosition::AfterResident
            )) if native.joined.is_empty()
        ));
        assert_eq!(after.input_claim(), F128::from_raw(0x14 ^ 0x28));
        after.complete_from_device(
            &point,
            &[F128::from_raw(70), F128::from_raw(71), F128::from_raw(80)],
            DeviceCompletion::NativeCycles {
                coverage: Vec::new(),
            },
        )?;
        assert!(after
            .complete_from_device(
                &point,
                &[],
                DeviceCompletion::NativeCycles {
                    coverage: Vec::new(),
                },
            )
            .is_err());

        // M + Xbigint + scalar (AroundResident): wire order [M, X, scalar].
        let (m_reg, m_cache) = make_reg(&m_pointers, &r_bit, 1, 2, 10, true)?;
        let (s_reg, _) = make_reg(&s_pointers, &r_bit, 2, 5, 20, false)?;
        let joined_reg = m_reg.join(s_reg)?;
        let around = JoinedResidentCycles {
            native: joined_reg.member,
            resident: make_resident(),
            resident_spec,
            position: ResidentJoinPosition::AroundResident,
        };
        assert!(matches!(
            around.device_spec(),
            Some(HostedDeviceSpec::JoinedResidentBigintCycle(
                native,
                _,
                ResidentJoinPosition::AroundResident
            )) if native.joined.len() == 1
        ));
        assert_eq!(around.input_claim(), F128::from_raw(0x0a ^ 0x14 ^ 0x28));
        assert!(around
            .complete_from_device(
                &point,
                &[F128::from_raw(1)],
                DeviceCompletion::NativeCycles {
                    coverage: vec![F128::from_raw(9)],
                },
            )
            .is_err());
        around.complete_from_device(
            &point,
            &[
                F128::from_raw(101),
                F128::from_raw(201),
                F128::from_raw(202),
                F128::from_raw(301),
            ],
            DeviceCompletion::NativeCycles {
                coverage: vec![F128::from_raw(404)],
            },
        )?;
        let m_cache = m_cache.ok_or("missing cache")?;
        let completed = m_cache
            .completed()
            .ok_or("AroundResident M cache not completed")?
            .map_err(|e| failure(e.to_string()))?;
        assert_eq!(completed.reads, vec![F128::from_raw(101)]);
        assert_eq!(completed.coverage, F128::from_raw(404));

        let (m, m_cache) = make_reg(&m_pointers, &r_bit, 1, 2, 10, true)?;
        let (gf, gf_cache) = make_reg(&m_pointers, &r_bit, 2, 3, 11, true)?;
        let (cl, cl_cache) = make_reg(&m_pointers, &r_bit, 3, 4, 12, true)?;
        let (scalar, _) = make_reg(&s_pointers, &r_bit, 4, 5, 20, false)?;
        let mixed = JoinedResidentCycles {
            native: m.join(gf)?.join(cl)?.join(scalar)?.member,
            resident: make_resident(),
            resident_spec,
            position: ResidentJoinPosition::AroundResident,
        };
        let fields = [101, 102, 103, 201, 202, 301].map(F128::from_raw);
        let coverage = [401, 402, 403].map(F128::from_raw);
        assert!(mixed
            .complete_from_device(
                &point,
                &fields,
                DeviceCompletion::NativeCycles {
                    coverage: coverage[..2].to_vec(),
                },
            )
            .is_err());
        mixed.complete_from_device(
            &point,
            &fields,
            DeviceCompletion::NativeCycles {
                coverage: coverage.to_vec(),
            },
        )?;
        for (i, cache) in [m_cache, gf_cache, cl_cache].into_iter().enumerate() {
            let cache = cache.ok_or("missing product cache")?;
            let completed = cache
                .completed()
                .ok_or("missing product endpoint")?
                .map_err(|e| failure(e.to_string()))?;
            assert_eq!(completed.reads, vec![fields[i]]);
            assert_eq!(completed.coverage, coverage[i]);
        }
        Ok(())
    }
}
