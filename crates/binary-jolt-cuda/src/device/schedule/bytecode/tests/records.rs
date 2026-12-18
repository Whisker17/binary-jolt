use super::*;
use crate::device::schedule::bytecode::hosted::{RecordSchedule, Source};
use crate::device::schedule::ram::batch::Batch;
use crate::device::MEMORY_BYTECODE;
use binary_jolt_arith::Addon;
use binary_jolt_prover::stages::hosted::{HostedProver, HostedRecording};
use binary_jolt_transcript::schedule::EndState;
use binary_jolt_verifier::commitment::Face;
use binary_jolt_verifier::grinding::RoundBatch;
use binary_jolt_verifier::hosting::Hosting;
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::stages::link::binary;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::sumcheck::degree_schedule;
use binary_jolt_verifier::transcript::static_columns;
use jolt_sumcheck::{
    prove_batch, BatchMember, BatchPrelude, SequentialRounds, SumcheckError, SumcheckRecorder,
};

#[derive(Clone)]
struct TestRecord {
    outputs: Vec<F128>,
    degrees: Vec<usize>,
    claim: F128,
    previous: Option<UnivariatePoly<F128>>,
}

impl ProveRounds<F128> for TestRecord {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let leading = field(round as u64 + 11);
        let constant = bind.unwrap_or_else(|| field(13));
        let degree = self.degrees[round];
        let mut coefficients = vec![F128::zero(); degree + 1];
        coefficients[0] = constant;
        coefficients[1] = claim;
        if degree > 1 {
            coefficients[1] += leading;
            coefficients[degree] = leading;
        }
        Ok(UnivariatePoly::new(coefficients))
    }

    fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
        Ok(())
    }
}

impl HostedProver for TestRecord {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.claim
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(self.outputs.clone())
    }
}

struct Composite<'a> {
    native: Folded<'a>,
    native_offset: usize,
    records: Vec<TestRecord>,
    schedule: &'a RecordSchedule,
    outputs: Vec<F128>,
    native_member: usize,
    input_count: usize,
}

impl OpSink for Composite<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let round = round as usize;
        let (coefficients, point) = inputs.recorded.squeezed.split_at(self.input_count);
        let weight = |member: usize, offset| {
            coefficients[member]
                * point
                    .iter()
                    .take(offset)
                    .map(|&r| F128::one() + r)
                    .product::<F128>()
        };
        let native_draws = || {
            std::iter::once(weight(self.native_member, self.native_offset))
                .chain(point.iter().skip(self.native_offset).copied())
                .collect::<Vec<_>>()
        };
        let (mut wire, mut omitted) = if let Some(local) = round.checked_sub(self.native_offset) {
            let index = self.native.core.job.plan().steps()[local].0;
            let reply = self.native.run(index, &native_draws(), 3)?;
            (reply[..2].to_vec(), reply[2])
        } else {
            let idle =
                weight(self.native_member, self.native_offset) * self.native.core.job.input_claim();
            (vec![idle], idle)
        };
        for (member, (source, geometry)) in self.schedule.members().enumerate() {
            let Source::Record(index) = source else {
                continue;
            };
            let record = &mut self.records[index];
            let weight = weight(member, geometry.offset);
            let Some(local) = round.checked_sub(geometry.offset) else {
                let idle = weight * record.claim;
                wire[0] += idle;
                omitted += idle;
                continue;
            };
            let bind = (local != 0).then(|| point[round - 1]);
            let claim = record
                .previous
                .as_ref()
                .zip(bind)
                .map_or(record.claim, |(poly, r)| poly.evaluate(r));
            let message = record
                .prove_round(bind, local, claim)
                .map_err(|_| Failure::Sink)?;
            let coefficients = message.coefficients();
            wire.resize(
                wire.len().max(usize::from(geometry.degrees[local])),
                F128::zero(),
            );
            wire[0] += weight * coefficients[0];
            omitted += weight * coefficients[1];
            for (dst, &src) in wire[1..].iter_mut().zip(&coefficients[2..]) {
                *dst += weight * src;
            }
            record.previous = Some(message);
        }
        Ok(RoundMessage {
            compressed: wire,
            omitted,
        })
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let index = inputs.recorded.computed.len();
        if index == 0 {
            let point = &inputs.recorded.squeezed[self.input_count + self.native_offset..];
            let draws = std::iter::once(F128::one())
                .chain(point.iter().copied())
                .collect::<Vec<_>>();
            let terminal = self.native.core.job.plan().steps().last().unwrap().0;
            self.outputs = self.native.run(terminal, &draws, OUTPUTS)?;
            for record in &self.records {
                self.outputs.extend(record.output_claims().unwrap());
            }
        }
        self.outputs.get(index).copied().ok_or(Failure::Sink)
    }
}

// keep: (d) the lowered bytecode schedule preserves CPU round and endpoint bytes for both starting orders and a scalar record
#[test]
fn hosted_record_schedule_matches_cpu_bytes() {
    for (log_k, log_records) in [(3, 5), (5, 3), (5, 0)] {
        let hosting =
            Hosting::from_integer_schedule(&[(RoundBatch::Bytecode, &vec![4; log_records])], &[]);
        check_hosted(&[log_k], &hosting, &[1]);
    }
}

// keep: (d) binary and straddle groups share one suffix-aligned bytecode proof and static-column draw
#[test]
fn mixed_hosted_bytecode_matches_cpu_bytes() {
    let configuration = Configuration::RV64I
        .with(Addon::Zbc)
        .with(Addon::Xgf128)
        .with(Addon::Zicclsm);
    let layout = Layout::new_with_configuration(4, 8, 0, configuration).unwrap();
    let descriptor =
        FamilyDescriptor::new(&layout, 9, &FamilyEntry::of(configuration), &[6, 4, 1, 3]).unwrap();
    let hosting = Hosting::for_staged_descriptor(&descriptor).unwrap();
    let mut widths = Vec::new();
    let mut group = |members, width| {
        widths.push(width);
        widths.resize(widths.len() + members - 1, 0);
    };
    for shape in binary::shapes(&descriptor).unwrap() {
        group(shape.degrees().unwrap().len(), shape.record_outputs());
    }
    // Model each port's shared output range with distinct synthetic fields.
    for (index, geometry) in descriptor
        .straddle_geometries(descriptor.layout())
        .unwrap()
        .iter()
        .enumerate()
    {
        group(geometry.family.members().len(), index + 2);
    }
    let profiles = hosting.members(RoundBatch::Bytecode).collect::<Vec<_>>();
    assert!(profiles.iter().any(|d| d.is_empty()));
    assert!(profiles.iter().any(|d| d.len() > 4));
    assert!(profiles
        .iter()
        .flat_map(|d| d.iter())
        .any(|&d| d > usize::from(DEGREE)));
    assert!(RecordSchedule::from_hosting(4, &hosting, &widths[1..]).is_err());
    check_hosted(&[4, 7], &hosting, &widths);
}

struct CpuBatch {
    cpu: ProverState<LaneKeccak>,
    native_outputs: Vec<F128>,
    recording: HostedRecording<CompressedSumcheckProof<F128>>,
    point: Vec<F128>,
}

fn cpu_batch(fixture: &Fixture, log_k: usize, members: Vec<Box<dyn HostedProver>>) -> CpuBatch {
    let mut cpu = tape();
    let mut recorder = HostedRecorder::new(ClaimRecorder::derived_inputs(), members);
    recorder.absorb_input_claims(&[fixture.claim], &mut cpu);
    assert_eq!(
        EndState::capture(&cpu).unwrap(),
        EndState::capture(&tape()).unwrap()
    );
    let coefficient = recorder.draw_batching_coefficient(&mut cpu).unwrap();
    let head = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim: fixture.claim,
            coefficient,
            windows: vec![(0, log_k)],
        }],
        degree_schedule(&vec![usize::from(DEGREE); log_k]).unwrap(),
    )
    .unwrap();
    recorder.schedule(&head, &mut cpu).unwrap();
    let mut host = fixture.host();
    let proved = prove_batch(
        &head,
        &mut [&mut host.pairs],
        &mut SequentialRounds,
        &mut recorder,
        &mut cpu,
    )
    .unwrap();
    let address = host
        .pairs
        .final_values()
        .unwrap()
        .values()
        .iter()
        .map(|(h, r)| *h * *r)
        .sum();
    let columns = packed_columns(&fixture.words, &proved.challenges).unwrap();
    let native_outputs = std::iter::once(address).chain(columns).collect::<Vec<_>>();
    let recording = recorder
        .finish_hosted(&native_outputs, None, &mut cpu)
        .unwrap();

    CpuBatch {
        cpu,
        native_outputs,
        recording,
        point: proved.challenges,
    }
}

fn check_hosted(address_bits: &[usize], hosting: &Hosting, widths: &[usize]) {
    for &log_k in address_bits {
        let schema = schedule(log_k, Configuration::RV64I).schedule;
        let plan = BytecodePlan::new(&schema, log_k).unwrap();
        let fixture = Fixture::new(Geometry::new(7, log_k).unwrap(), 9);
        let job = fixture.job(&plan);
        let records: Vec<_> = hosting
            .members(RoundBatch::Bytecode)
            .enumerate()
            .map(|(index, degrees)| TestRecord {
                degrees: degrees.to_vec(),
                claim: field(29 + index as u64),
                outputs: (0..widths[index])
                    .map(|i| field(31 + (index * OUTPUTS + i) as u64))
                    .collect(),
                previous: None,
            })
            .collect();
        let claims: Vec<_> = records.iter().map(HostedProver::input_claim).collect();
        let members = records
            .iter()
            .cloned()
            .map(|r| Box::new(r) as Box<dyn HostedProver>)
            .collect();
        let CpuBatch {
            mut cpu,
            native_outputs,
            recording: (recorded, outcomes),
            point: native_point,
        } = cpu_batch(&fixture, log_k, members);
        let schedule = RecordSchedule::from_hosting(log_k, hosting, widths).unwrap();
        let members = schedule
            .members()
            .map(|(_, member)| member.clone())
            .collect();
        let stage = MEMORY_BYTECODE;
        let _ = Batch::declare(
            &mut Shape::new(7, 1, vec![]),
            schedule.schedule().clone(),
            members,
            stage..=stage,
        )
        .unwrap();
        assert_eq!(
            schedule.schedule().batch_claim().unwrap().inputs.len as usize,
            schedule.members().count()
        );
        let driver = Driver::default();
        let native = Folded {
            driver: &driver,
            core: BytecodeCore::new(&job, arena(&driver, &job), plan.lowered()).unwrap(),
            schedule: plan.lowered(),
            draws: driver.alloc(&[F128::zero(); MAX_ROUNDS + 1]),
            out: driver.alloc(&[F128::zero(); OUTPUTS]),
            outputs: Vec::new(),
        };
        let (native_member, (_, native_geometry)) = schedule
            .members()
            .enumerate()
            .find(|(_, (source, _))| *source == Source::Native)
            .unwrap();
        let mut sink = Composite {
            native,
            native_offset: native_geometry.offset,
            records,
            schedule: &schedule,
            outputs: Vec::new(),
            native_member,
            input_count: schedule.members().count(),
        };
        let mut values = schedule.values(fixture.claim, &claims).unwrap();
        let mut device = tape();
        let run = run_host(schedule.schedule(), &mut device, &mut values, &mut sink).unwrap();
        let wire = |fields: &[F128]| {
            fields
                .iter()
                .flat_map(|f| f.to_raw().to_le_bytes())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            run.records.rounds.len(),
            recorded.proof.round_polynomials.len()
        );
        for (round, cpu) in run
            .records
            .rounds
            .iter()
            .zip(&recorded.proof.round_polynomials)
        {
            assert_eq!(
                wire(&round.compressed),
                wire(cpu.coeffs_except_linear_term())
            );
        }
        assert_eq!(
            run.records.nonces.into_iter().flatten().collect::<Vec<_>>(),
            recorded.proof.pow_nonces
        );
        assert_eq!(
            wire(schedule.outputs(Source::Native, &values).unwrap()),
            wire(&native_outputs)
        );
        let (coefficients, point) = run.records.squeezed.split_at(sink.input_count);
        assert_eq!(native_point, &point[native_geometry.offset..]);
        assert_eq!(outcomes.len(), sink.records.len());
        for (member, (source, geometry)) in schedule.members().enumerate() {
            let Source::Record(index) = source else {
                continue;
            };
            let outcome = &outcomes[index];
            assert_eq!(
                wire(schedule.outputs(source, &values).unwrap()),
                wire(&outcome.output_claims)
            );
            assert_eq!(outcome.coefficient, coefficients[member]);
            let (idle, local) = point.split_at(geometry.offset);
            assert_eq!(outcome.point, local);
            assert_eq!(
                outcome.scale,
                idle.iter().map(|&r| F128::one() + r).product::<F128>()
            );
            let record = &sink.records[index];
            let final_claim = record
                .previous
                .as_ref()
                .zip(local.last())
                .map_or(record.claim, |(poly, &r)| poly.evaluate(r));
            assert_eq!(outcome.final_claim, final_claim);
        }
        assert_eq!(run.end_state, EndState::capture(&cpu).unwrap());
        assert_eq!(
            static_columns(&mut device, Face::Bytecode).unwrap(),
            static_columns(&mut cpu, Face::Bytecode).unwrap()
        );
    }
}

// keep: (b) every queued record gets its own claim slot, coefficient and endpoint range
#[test]
fn hosted_record_layout_routes_multiple_claims() {
    let batch = RoundBatch::Bytecode;
    let hosting =
        Hosting::from_integer_schedule(&[(batch, &[4; 5]), (batch, &[]), (batch, &[3; 2])], &[]);
    let schedule = RecordSchedule::from_hosting(4, &hosting, &[3, 2, 1]).unwrap();
    let members = schedule
        .members()
        .map(|(_, member)| member.clone())
        .collect();
    let mut shape = Shape::new(7, 1, vec![]);
    let stage = MEMORY_BYTECODE;
    let _ = Batch::declare(
        &mut shape,
        schedule.schedule().clone(),
        members,
        stage..=stage,
    )
    .unwrap();
    let claims = schedule.schedule().batch_claim().unwrap();
    let native = field(7);
    let records = [field(11), field(12), field(13)];
    assert!(schedule.values(native, &records[..2]).is_err());
    assert!(schedule.values(native, &[field(9); 4]).is_err());
    let values = schedule.values(native, &records).unwrap();
    assert_eq!(claims.inputs.len, 4);
    assert_eq!(claims.coefficients.len, claims.inputs.len);
    let routes = schedule
        .members()
        .map(|(source, member)| (source, member.offset));
    let ordered = routes
        .zip(values.read(claims.inputs).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        ordered,
        vec![
            ((Source::Native, 1), &native),
            ((Source::Record(0), 0), &records[0]),
            ((Source::Record(1), 5), &records[1]),
            ((Source::Record(2), 3), &records[2]),
        ]
    );

    let computed = schedule
        .schedule()
        .ops()
        .iter()
        .find_map(|op| match op {
            Op::Absorb {
                values,
                source: FieldSource::Computed,
                ..
            } => Some(*values),
            _ => None,
        })
        .unwrap();
    let first = computed.start;
    let end = first + computed.len;
    let slots = Values::new(
        (0..schedule.schedule().slot_counts().0).map(|index| {
            (first..end)
                .contains(&index)
                .then(|| field(u64::from(index)))
        }),
        Vec::new(),
    );
    let ranges = [
        (Source::Native, OUTPUTS),
        (Source::Record(0), 3),
        (Source::Record(1), 2),
        (Source::Record(2), 1),
    ];
    let mut next = first;
    for (route, width) in ranges {
        let end = next + width as u32;
        let expected = (next..end)
            .map(|index| field(u64::from(index)))
            .collect::<Vec<_>>();
        assert_eq!(schedule.outputs(route, &slots).unwrap(), expected);
        next = end;
    }
}

mod device {
    use super::*;
    use crate::device::schedule::bytecode::projection::{
        bind, CheckVisitor, Family, Group, Operation, ResidentProjection, Step,
    };
    use crate::device::schedule::hosted_records::{
        tests::Bigint, Cuda as RecordCuda, RecordBuffers, RecordCore, RecordIds, RecordImage,
        RecordStep,
    };
    use crate::device::{Device, DeviceTable};
    use binary_jolt_prover::error::BinaryJoltProverError;

    struct Indicators<'a> {
        image: &'a RecordImage,
        tables: RecordBuffers,
    }

    impl ResidentProjection for Indicators<'_> {
        fn inputs(&self) -> Vec<&DeviceTable<F128>> {
            self.tables.regions().all().to_vec()
        }

        fn enqueue(&self, member: usize, step: Step<'_>) -> Result<i32, Failure> {
            assert_eq!(member, 0);
            assert!(step.scratch.is_some());
            let local = match step.operation {
                Operation::Round { round, degree } => RecordStep::Round {
                    round,
                    degree: usize::from(degree),
                },
                Operation::Outputs { fields } => RecordStep::Terminal {
                    first: 0,
                    len: fields,
                },
            };
            let core = RecordCore::for_batch(self.image, self.tables.regions())
                .map_err(|_| Failure::TableShape)?;
            core.emit(step.slots, &RecordCuda, local)
                .map(|(status, _)| status)
        }

        fn with_checks(
            &self,
            _: &[&[F128]],
            _: &mut CheckVisitor<'_>,
        ) -> Result<(), BinaryJoltProverError> {
            Err(BinaryJoltProverError::Device(
                "synthetic indicator fixture".into(),
            ))
        }
    }

    // keep: (c) the mixed device fixture fits and schedules all indicator outputs, even without CUDA
    #[test]
    fn mixed_record_projection_layout() {
        drop(projected_records());
    }

    // keep: (d) native address rounds, distinct record suffixes and a scalar share one device transcript
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda"]
    fn mixed_record_projections_match_cpu_bytes() {
        projected_records()();
    }

    fn projected_records() -> impl FnOnce() {
        let log_k = 4;
        let plan =
            BytecodePlan::new(&schedule(log_k, Configuration::RV64I).schedule, log_k).unwrap();
        let fixture = Fixture::new(Geometry::new(7, log_k).unwrap(), 9);
        let job = fixture.job(&plan);
        let profiles = [(6, 17), (2, 9)];
        // Bytecode binds bigint inputs through the cycle reads and coverage claims.
        let records =
            profiles.map(|(rounds, count)| Bigint::new(rounds, count).with_derived_input());
        let scalar = TestRecord {
            outputs: vec![F128::zero()],
            degrees: vec![],
            claim: field(99),
            previous: None,
        };
        let batch = RoundBatch::Bytecode;
        let hosting = Hosting::from_integer_schedule(
            &[
                (batch, records[0].degrees()),
                (batch, records[1].degrees()),
                (batch, &[]),
            ],
            &[],
        );
        let schedule = RecordSchedule::from_hosting(log_k, &hosting, &[17, 9, 1]).unwrap();
        let values = schedule
            .values(
                fixture.claim,
                &[
                    records[0].input_claim(),
                    records[1].input_claim(),
                    scalar.claim,
                ],
            )
            .unwrap();
        let mut shape = Shape::new(7, 1, vec![]);
        let layout = BytecodeLayout::declare(&mut shape, &plan, job.geometry(), 0..=0).unwrap();
        let scratch = shape.table(32, 0..=0).unwrap();
        let images = records.each_ref().map(|member| {
            RecordImage::lower(&member.device_spec().unwrap(), member.degrees()).unwrap()
        });
        let ids = images
            .each_ref()
            .map(|image| RecordIds::declare(&mut shape, image, 0..=0).unwrap());
        let members = schedule.members().map(|(_, m)| m.clone()).collect();
        let batch =
            Batch::declare(&mut shape, schedule.schedule().clone(), members, 0..=0).unwrap();
        let mut queued: Vec<Box<dyn HostedProver>> = records
            .into_iter()
            .map(|r| Box::new(r) as Box<dyn HostedProver>)
            .collect();
        queued.push(Box::new(scalar));
        let cpu = cpu_batch(&fixture, log_k, queued);
        let _ = crate::device::fits(&shape).unwrap();
        for ((_, member), outcome) in schedule.members().skip(1).zip(&cpu.recording.1) {
            assert_eq!(member.outputs, outcome.output_claims.len());
            assert_eq!(member.degrees.len(), outcome.point.len());
        }
        move || {
            let device = Device::new(0, &shape).unwrap();
            let ctx = device.begin().unwrap();
            let scratch = ctx.reserve(scratch, 32).unwrap();
            let native = layout.upload(&job, &ctx).unwrap();
            let producers = images
                .iter()
                .zip(&ids)
                .map(|(image, ids)| Indicators {
                    image,
                    tables: RecordBuffers::upload(&ctx, image, ids).unwrap(),
                })
                .collect::<Vec<_>>();
            let groups = profiles
                .into_iter()
                .enumerate()
                .map(|(class, (rounds, fields))| Group {
                    family: Family::BigintRecord { class },
                    degrees: vec![vec![14; rounds]],
                    sender: 0,
                    fields,
                })
                .collect::<Vec<_>>();
            let mut members = vec![native.member().unwrap()];
            for (producer, group) in producers.iter().zip(&groups) {
                members.extend(bind(producer, group, Some(&scratch)));
            }
            use crate::device::schedule::ram::batch::{BoundMember, LocalStep};
            members.push(BoundMember {
                inputs: vec![],
                emit: Box::new(|slots, local| {
                    assert!(matches!(local, LocalStep::Outputs { first: 0, len: 1 }));
                    let (out, stream) = slots.destination();
                    // SAFETY: the scalar has one leased output field and no round.
                    Ok((
                        unsafe { cuda_memset_async(out, 0, size_of::<F128>(), stream) },
                        0,
                    ))
                }),
            });
            let run = batch
                .run(
                    &ctx,
                    &EndState::capture(&tape()).unwrap(),
                    &values,
                    &members,
                )
                .unwrap();
            let (recorded, outcomes) = cpu.recording;
            assert!(run
                .records
                .rounds
                .iter()
                .map(|r| r.compressed.as_slice())
                .eq(recorded
                    .proof
                    .round_polynomials
                    .iter()
                    .map(|p| p.coeffs_except_linear_term())));
            let outputs = cpu
                .native_outputs
                .into_iter()
                .chain(outcomes.into_iter().flat_map(|o| o.output_claims));
            assert!(outputs.eq(run.records.computed));
            assert_eq!(run.end_state, EndState::capture(&cpu.cpu).unwrap());
        }
    }
}
