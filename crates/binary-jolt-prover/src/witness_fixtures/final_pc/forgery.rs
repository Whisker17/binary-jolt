use super::address_verify::{Inputs, Output as AddressOutput};
use super::*;
use crate::bitz::bridge::committed::G2Run;
use crate::family::{FamilyWitness, TraceCalls};
use crate::prover::gf_fixture;
use crate::stages::hosted::gf as gf_product;
use crate::state::{MemberGroup, TakeHostedOutcomes};
use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
use binary_jolt_verifier::proof::inspect_checked;
use binary_jolt_verifier::stages::spartan::lane::verify::draw_outer;

/// One sum-check factor pair `(h, r)` of batch `memory.bytecode`.
type AddressPair = (Polynomial<F128>, Polynomial<F128>);

/// How the bypassed prover answers batch `memory.bytecode`, the one batch it
/// cannot prove honestly; every other batch runs its production stage prover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Forgery {
    /// Claims membership in the full table, so the input sum is `Kappa` even
    /// for an invalid final row; every round equality holds.
    Membership,
    /// Uses the honest tables and forges, in each round whose equality fails,
    /// only the linear coefficient. Its round-0 sum must be false.
    Rounds,
    /// Uses the honest tables and forges nothing; every round equality must
    /// hold. The control for `Rounds`.
    Honest,
}

/// The committed table's row exponent: the trace sheets, or a present
/// family's `P_C` sheets.
fn committed_log_rows(checked: &CheckedInputs<'_, WhirBits>, witness: &BinaryJoltWitness) -> usize {
    checked.log_T()
        + if checked.families().first_present().is_some() {
            checked.families().placement().log_committed_sheets()
        } else {
            witness.layout.log_sheets()
        }
}

/// Keep the honest reservations while recounting the forged trace. Replacing
/// the field pair with a NOP leaves an unused record in its original class.
fn inputs_for_trace<'a>(
    statement: &'a Statement,
    preprocessing: &'a ProverPreprocessing<WhirBits>,
    witness: &BinaryJoltWitness,
    proof: Option<&[u8]>,
) -> (CheckedInputs<'a, WhirBits>, Option<FamilyWitness>) {
    let Some(proof) = proof else {
        return (
            CheckedInputs::of_statement(
                preprocessing,
                statement,
                witness.trace_exponent().unwrap(),
                u8::try_from(witness.layout.log_K_ram()).unwrap(),
                witness.final_pc,
            )
            .unwrap(),
            None,
        );
    };
    let checked = inspect_checked(proof, preprocessing, statement).unwrap();
    if checked.families().binary().is_empty() {
        return (checked, None);
    }
    let records = witness.precompile_records.as_ref().unwrap();
    let entries = RecordEntries::new(checked.records().unwrap().iter().map(|entry| {
        let RecordType::GfMultiply(class) = entry.ty() else {
            panic!("unexpected family")
        };
        let live = records
            .gf
            .iter()
            .filter(|record| record.class() == Some(usize::from(class)))
            .count();
        RecordEntry::new(entry.ty(), entry.capacity(), Some(live.try_into().unwrap())).unwrap()
    }))
    .unwrap();
    let checked = checked.with_record_entries(entries).unwrap();
    let calls = TraceCalls::empty()
        .with_records(&narrow(witness).reader(), records)
        .unwrap();
    let family = FamilyWitness::new(&calls, checked.families()).unwrap();
    (checked, family)
}

fn write_trace_header(checked: &CheckedInputs<'_, WhirBits>, wire: &mut Output) {
    let counts = BigintHeader {
        integer_counts: Default::default(),
        counts: Default::default(),
    };
    write_header(checked, None, &counts, |label, kind, bytes| {
        wire.append(label, kind, bytes);
    })
    .unwrap();
}

/// Run the production stages on a trace that replay would refuse. Prove
/// the field records in their host and omit the subsequent family reduction.
pub(super) fn prove_bypassed(
    statement: &Statement,
    preprocessing: &ProverPreprocessing<WhirBits>,
    witness: &BinaryJoltWitness,
    forgery: Forgery,
    family: Option<&[u8]>,
) -> Output {
    let (checked, family) = inputs_for_trace(statement, preprocessing, witness, family);
    let mut vectors = VectorProver::for_statement(checked.phase_plan().unwrap());
    let parameters = preprocessing.registered_parameters().unwrap();
    let mut transcript =
        preamble::<WhirBits, BinaryJoltTranscript>(&checked, parameters.id()).unwrap();
    let geometry = BitsGeometry {
        log_rows: committed_log_rows(&checked, witness),
    };
    let (bits_commitment, state) = WhirBits::commit(
        &(),
        HashSuite::Sha3_256,
        &parameters,
        geometry,
        checked.trace_opening(),
        &witness.bits,
        &mut transcript,
    )
    .unwrap();
    let mut wire = Output::logged();
    write_trace_header(&checked, &mut wire);
    bits_commitment.send_commitment(|root, samples| {
        wire.append("trace.commitment", "digest", root);
        wire.fields("trace.commitment.samples", samples);
    });
    let backend = BinaryJoltBackend::optimized();
    let routes = checked
        .preprocessing()
        .route_tensors(checked.layout(), checked.families().has_straddle_load())
        .unwrap();
    let mut kernels = KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
        &backend,
        Box::new(narrow(witness).plane_view()),
        preprocessing
            .statics()
            .proof_state(narrow(witness), &routes)
            .unwrap(),
    );
    let gf_native = gf_product::prepare(&checked, Some(witness), family.as_ref())
        .unwrap()
        .into_iter()
        .map(|(forms, kind, native)| {
            kernels.apply_state(forms);
            (kind, native)
        })
        .collect();
    let spartan_outer_output = spartan_outer::prove_stream(
        &checked,
        &mut kernels,
        &mut transcript,
        &mut vectors,
        &mut wire,
    )
    .unwrap();
    let mut coverage = None;
    for product in gf_product::endpoint(
        gf_native,
        kernels.apply_state(TakeHostedOutcomes(MemberGroup::Products)),
    )
    .unwrap()
    {
        let run = gf_fixture::register(
            &checked,
            product,
            (&mut transcript, &mut vectors, &mut wire),
        )
        .unwrap();
        G2Run::add_product(&mut coverage, run);
    }
    if let Some(run) = coverage.as_ref() {
        run.queue_prefix(&mut kernels).unwrap();
    }
    let router_slots_output = router_slots::prove_stream(
        &checked,
        &mut kernels,
        &mut transcript,
        &spartan_outer_output,
        &mut wire,
    )
    .unwrap();
    if let Some(run) = coverage.as_mut() {
        run.finish_prefix(&mut kernels, &router_slots_output.x[..6])
            .unwrap();
        run.queue_cycles(&mut kernels).unwrap();
    }
    let (router_cycles, mut router_cycles_output) = router_cycles::prove_with_ports_stream(
        &checked,
        &mut kernels,
        (&mut transcript, &mut vectors, &mut wire),
        &spartan_outer_output,
        &router_slots_output,
        LinkWitness {
            witness: witness.view(),
            records: Vec::new(),
            advice: &[],
            straddle_order: Default::default(),
            straddles: &Default::default(),
        },
    )
    .unwrap();
    if let Some(run) = coverage.as_mut() {
        run.finish_cycles(&mut kernels, router_cycles_output.r_3())
            .unwrap();
    }
    let gf = coverage.as_ref().map_or(&[][..], G2Run::products);
    let (_, bridge) = gf_fixture::coverage(
        gf,
        &router_cycles,
        &mut router_cycles_output,
        (&mut transcript, &mut wire),
    )
    .unwrap();
    let memory_read_output = memory_read::prove_stream(
        &checked,
        &mut kernels,
        (&mut transcript, &mut vectors, &mut wire),
        MemoryReadInputs {
            port_prefix: None,
            witness: witness.view(),
            router_slots: &router_slots_output,
            router_cycles: &router_cycles_output,
            memory: router_slots_output.memory.clone(),
        },
    )
    .unwrap();
    let committed = checked.preprocessing().key().is_some();
    let memory_image_output = committed.then(|| {
        memory_image::prove_stream(
            &checked,
            &mut kernels,
            &mut transcript,
            &router_slots_output,
            &memory_read_output,
            &mut wire,
        )
        .unwrap()
    });
    let memory_value_output = memory_value::prove_stream(
        &checked,
        &mut kernels,
        (&mut transcript, &mut wire),
        MemoryValueInputs {
            witness: witness.view(),
            router_slots: &router_slots_output,
            memory_read: &memory_read_output,
            memory_image: memory_image_output.as_ref(),
            snapshots: &Default::default(),
            advice: AdvisedRam { genesis: None },
        },
    )
    .unwrap();
    let inputs = address_verify::from_upstream(
        &checked,
        &router_slots_output,
        &router_cycles_output,
        &memory_read_output,
        &memory_value_output,
        None,
    )
    .unwrap();
    let mut prepared = None;
    let (memory_bytecode_output, bytecode_outcomes) = forge_bytecode_address_batch(
        &checked,
        witness,
        forgery,
        &inputs,
        (&mut transcript, &mut wire),
        |transcript, wire| {
            let Some(run) = gf.first() else {
                return Vec::new();
            };
            let (claims, member) = gf_fixture::prepare(
                run,
                &checked,
                family.as_ref(),
                &memory_value_output,
                router_cycles_output.r_3(),
                (transcript, &mut vectors, wire),
            )
            .unwrap();
            prepared = Some(claims);
            vec![member]
        },
    );
    if let Some(prepared) = prepared {
        let [outcome] = bytecode_outcomes.as_slice() else {
            panic!("missing record check")
        };
        let _ = prepared
            .finish(&outcome.point, &outcome.output_claims)
            .unwrap();
    }
    let (reduce_cycles, reduce_cycles_output) = reduce_cycles::prove_stream(
        &checked,
        &mut kernels,
        (&mut transcript, &mut wire),
        ReduceCyclesInputs {
            witness: witness.view(),
            router_slots: &router_slots_output,
            router_cycles: &router_cycles_output,
            memory_read: &memory_read_output,
            memory_value: &memory_value_output,
            memory_bytecode: &memory_bytecode_output,
            bridge,
        },
        |_| Ok(Vec::new()),
        |_, _, _| Ok(()),
    )
    .unwrap();
    let _ = vectors.finish().unwrap();
    let folded = SheetFold::new(
        checked.layout(),
        &reduce_cycles.0,
        &reduce_cycles_output.point,
        &mut transcript,
    )
    .unwrap();
    let rho = transcript.challenge_vector(8).unwrap();
    let trace = BitsOpening {
        geometry,
        column_point: &rho,
        row_point: &folded.row_point,
        columns: &folded.columns,
    };
    match &memory_image_output {
        Some(memory_image_output) => WhirBits::open_committed_dispatched_stream(
            &(),
            state.into(),
            preprocessing.statics().state.as_ref().unwrap(),
            &trace,
            &StaticOpening {
                geometry: checked.static_geometry().unwrap(),
                bytecode: memory_bytecode_output.face_claim().unwrap(),
                image: Some(memory_image_output.face_claim()),
            },
            &mut transcript,
            &mut wire,
        )
        .unwrap(),
        None => {
            WhirBits::open_dispatched_stream(&(), state.into(), &trace, &mut transcript, &mut wire)
                .unwrap();
        }
    }
    kernels.finish();
    wire
}

/// Batch `memory.bytecode` under `forgery`: the bytecode-address sum-check, run by hand over the
/// honest address pairs beside the forged membership pair, then its verifier output.
fn forge_bytecode_address_batch(
    checked: &CheckedInputs<'_, WhirBits>,
    witness: &BinaryJoltWitness,
    forgery: Forgery,
    inputs: &Inputs,
    (transcript, wire): (&mut BinaryJoltTranscript, &mut Output),
    host: impl FnOnce(&mut BinaryJoltTranscript, &mut Output) -> Vec<Box<dyn HostedProver>>,
) -> (AddressOutput, Vec<HostedOutcome>) {
    let committed = checked.preprocessing().key().is_some();
    let challenges = inputs.batch.draw_challenges(transcript).unwrap();
    let members = host(transcript, wire);
    let recorder = StreamRecorder::new(wire, "memory.bytecode").derived_inputs();
    let recorder = if committed {
        recorder
    } else {
        recorder.skip_outputs(1..1 + SHEET_COLUMNS)
    };
    let mut recorder = HostedRecorder::stream(recorder, members);
    let (prelude, _) = inputs
        .batch
        .begin_batch(&inputs.claims, &challenges, &mut recorder, transcript)
        .unwrap();
    recorder.schedule(&prelude, transcript).unwrap();
    let kappa = challenges.bytecode_read_address.kappa;
    let final_index = witness
        .bytecode()
        .grid()
        .index_of(witness.final_pc)
        .unwrap() as usize;
    let (mut pairs, mut membership) = forged_address_tables(
        witness,
        &inputs.batch.bytecode_read_address,
        &challenges.bytecode_read_address,
        final_index,
        forgery,
    );
    let coefficient = prelude.members[0].coefficient;
    let mut running = prelude.claimed_sum;
    let mut point = Vec::new();
    let mut forged = Vec::new();
    for round in 0..witness.layout.log_K_bytecode() {
        let mut at_zero = F128::zero();
        let mut at_one = F128::zero();
        let mut quadratic = F128::zero();
        for (h, r) in pairs.iter().chain(std::iter::once(&membership)) {
            for (hs, rs) in h
                .evals()
                .as_chunks::<2>()
                .0
                .iter()
                .zip(r.evals().as_chunks::<2>().0)
            {
                at_zero += hs[0] * rs[0];
                at_one += hs[1] * rs[1];
                quadratic += (hs[0] + hs[1]) * (rs[0] + rs[1]);
            }
        }
        let mut coefficients = vec![
            coefficient * at_zero,
            coefficient * (at_zero + at_one + quadratic),
            coefficient * quadratic,
        ];
        let sum = coefficient * (at_zero + at_one);
        match forgery {
            Forgery::Membership => assert_eq!(sum, running, "malicious prover round {round}"),
            Forgery::Rounds if sum != running => {
                coefficients[1] += running + sum;
                forged.push(round);
            }
            Forgery::Rounds => {}
            Forgery::Honest => assert_eq!(sum, running, "honest prover round {round}"),
        }
        let polynomial = UnivariatePoly::new(coefficients);
        assert_eq!(
            polynomial.evaluate(F128::zero()) + polynomial.evaluate(F128::one()),
            running
        );
        let bind = recorder
            .absorb_round_with_encoding(&polynomial, 2, BINARY_ROUND_ENCODING, transcript)
            .unwrap();
        running = polynomial.evaluate(bind);
        point.push(bind);
        for (h, r) in pairs.iter_mut().chain(std::iter::once(&mut membership)) {
            h.bind_with_order(bind, BindingOrder::LowToHigh);
            r.bind_with_order(bind, BindingOrder::LowToHigh);
        }
    }
    let address_claim = pairs
        .iter()
        .map(|(h, r)| h.evals()[0] * r.evals()[0])
        .sum::<F128>();
    match forgery {
        Forgery::Membership => assert_eq!(
            running,
            coefficient * (address_claim + kappa * eq_index(&point, final_index).unwrap())
        ),
        Forgery::Rounds => {
            // The input sum is false, so the terminal value differs from the
            // honest tables' value at the final point.
            assert_eq!(forged.first(), Some(&0));
            let membership = membership.0.evals()[0] * membership.1.evals()[0];
            assert_ne!(running, coefficient * (address_claim + membership));
        }
        Forgery::Honest => {
            let membership = membership.0.evals()[0] * membership.1.evals()[0];
            assert_eq!(running, coefficient * (address_claim + membership));
        }
    }
    let codec = Codec::for_configuration(
        witness.layout.configuration(),
        witness.bytecode().lowest_address(),
        witness.bytecode().pc_base(),
    );
    let columns = columns(witness.bytecode(), &codec, &point)
        .unwrap()
        .to_vec();
    let claims = MemoryBytecodeBatchOutputClaims {
        bytecode_read_address: BytecodeReadAddressOutputClaims {
            address_claim,
            columns: columns.clone(),
        },
    };
    let output_points = inputs
        .batch
        .derive_opening_points(&point, &inputs.points)
        .unwrap();
    let (_, outcomes) = recorder
        .finish_hosted(&inputs.batch.opening_values(&claims), None, transcript)
        .unwrap();
    let column_point = committed.then(|| {
        binary_jolt_verifier::transcript::static_columns(transcript, Face::Bytecode).unwrap()
    });
    let memory_bytecode_output = address_verify::finish(
        checked,
        &inputs.batch,
        claims,
        output_points,
        &challenges,
        column_point,
    )
    .unwrap();
    (memory_bytecode_output, outcomes)
}

/// The honest address pairs of `relation`, and the membership pair `forgery` puts in
/// place of the honest selector and Valid tables.
fn forged_address_tables(
    witness: &BinaryJoltWitness,
    relation: &BytecodeReadAddress<F128>,
    challenges: &BytecodeReadAddressChallenges<F128>,
    final_index: usize,
    forgery: Forgery,
) -> (Vec<AddressPair>, AddressPair) {
    let view = narrow(witness).plane_view();
    let points = relation.public_points();
    let cycles = view.cycle_count();
    let weights = [
        CycleWeights::new(cycles, RowWeight::Eq(&points.r_3)).unwrap(),
        CycleWeights::new(cycles, RowWeight::Eq(&points.r_4)).unwrap(),
        CycleWeights::new(cycles, RowWeight::Eq(&points.r_5)).unwrap(),
        CycleWeights::scaled(cycles, RowWeight::Next(&points.r_3), challenges.next).unwrap(),
    ];
    let mut sums = weights
        .each_ref()
        .map(|_| vec![F128::zero(); witness.bytecode().rows().len()]);
    for cycle in 0..cycles {
        let index = bytecode_index(view, cycle).unwrap() as usize;
        for (sum, weight) in sums.iter_mut().zip(&weights) {
            sum[index] += weight.value(cycle);
        }
    }
    sums[3][bytecode_index(view, 0).unwrap() as usize] += challenges.entry;
    let pairs = bytecode_tables(witness.bytecode(), relation, challenges)
        .unwrap()
        .into_iter()
        .zip(sums)
        .map(|(h, r)| (Polynomial::new(h), Polynomial::new(r)))
        .collect();
    let kappa = challenges.kappa;
    let rows = witness.bytecode().rows().len();
    let membership = match forgery {
        // Claim membership in the full table. Its input sum is Kappa even for
        // a hole; the verifier's terminal expression uses the real Valid table.
        Forgery::Membership => (
            Polynomial::new(
                (0..rows)
                    .map(|k| F128::from_u64(u64::from(k == final_index)))
                    .collect(),
            ),
            Polynomial::new(vec![kappa; rows]),
        ),
        Forgery::Rounds | Forgery::Honest => {
            let BytecodeMembership {
                index,
                factor,
                valid,
            } = BytecodeMembership::new(witness.bytecode(), relation, kappa).unwrap();
            let mut selector = vec![F128::zero(); valid.len()];
            selector[index] = factor;
            (Polynomial::new(selector), Polynomial::new(valid))
        }
    };
    (pairs, membership)
}

struct DishonestRounds<'a>(&'a mut dyn ProveRounds<F128>);

impl ProveRounds<F128> for DishonestRounds<'_> {
    fn num_rounds(&self) -> usize {
        self.0.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match self.0.prove_round(bind, round, claim) {
            Ok(polynomial) => Ok(polynomial),
            Err(SumcheckError::RoundCheckFailed { actual, .. }) => {
                // The first call already bound its tables. Forge only the
                // linear coefficient to conceal the invalid initial sum.
                let mut coefficients = self.0.prove_round(None, round, actual)?.into_coefficients();
                coefficients[1] += actual + claim;
                Ok(UnivariatePoly::new(coefficients))
            }
            Err(error) => Err(error),
        }
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.0.finish_rounds(bind)
    }
}

/// Uses genuine matrix tables and the shared sumcheck engine, forging only
/// failed round equalities; its terminal cells retain the hole's validity fault.
pub(super) fn forge_hole_fetch_prefix(
    statement: &Statement,
    preprocessing: &ProverPreprocessing<WhirBits>,
    witness: &BinaryJoltWitness,
    lanes: &[LaneWitness],
    proof: &mut [u8],
) {
    let (checked, family) = inputs_for_trace(statement, preprocessing, witness, Some(proof));
    let parameters = preprocessing.registered_parameters().unwrap();
    let mut transcript =
        preamble::<WhirBits, BinaryJoltTranscript>(&checked, parameters.id()).unwrap();
    let log_T = checked.log_T();
    let (commitment, _) = WhirBits::commit(
        &(),
        HashSuite::Sha3_256,
        &parameters,
        BitsGeometry {
            log_rows: committed_log_rows(&checked, witness),
        },
        checked.trace_opening(),
        &witness.bits,
        &mut transcript,
    )
    .unwrap();
    let mut wire = Output::default();
    write_trace_header(&checked, &mut wire);
    commitment.send_commitment(|root, samples| {
        wire.append("trace.commitment", "digest", root);
        wire.fields("trace.commitment.samples", samples);
    });
    let product = gf_product::prepare(&checked, Some(witness), family.as_ref()).unwrap();
    let mut vectors = VectorProver::for_statement(checked.phase_plan().unwrap());
    let (batch, tau) = draw_outer(
        log_T,
        &product
            .iter()
            .map(|(forms, _, _)| forms.rounds)
            .collect::<Vec<_>>(),
        &mut transcript,
        &mut vectors.writing(|word| wire.append("spartan.f2", "nonce", &word.to_le_bytes())),
    )
    .unwrap();
    let members = product
        .into_iter()
        .zip(tau)
        .map(|((forms, _, _), tau)| forms.member(&tau).unwrap())
        .collect();
    let challenges = batch.draw_challenges(&mut transcript).unwrap();
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let input_points = batch.empty_input_points();
    let recorder = StreamRecorder::new(&mut wire, "spartan.outer").derived_inputs();
    let mut recorder = HostedRecorder::stream(recorder, members);
    let (prelude, coefficients) = batch
        .begin_batch(&inputs, &challenges, &mut recorder, &mut transcript)
        .unwrap();
    recorder.schedule(&prelude, &mut transcript).unwrap();
    let relation = &batch.spartan_outer;
    let mut tables: [Vec<F128>; 3] = Default::default();
    for lane in lanes {
        let values = lane.lane_values();
        for row in 0..LANE_ROWS {
            for (table, value) in tables.iter_mut().zip(values.row(row).unwrap()) {
                table.push(value);
            }
        }
    }
    let openings = [
        VirtualPolynomial::Az,
        VirtualPolynomial::Bz,
        VirtualPolynomial::Cz,
    ]
    .into_iter()
    .zip(tables)
    .map(|(polynomial, values)| {
        (
            OpeningId::virtual_polynomial(polynomial, RelationId::SpartanOuter),
            Polynomial::new(values),
        )
    })
    .collect();
    let derived = BTreeMap::from([(
        EQ_TAU,
        Polynomial::new(equality_table(relation.tau()).unwrap()),
    )]);
    let mut kernel = NaiveSumcheckProver::new(
        &ProverInputs {
            relation,
            claims: &inputs.spartan_outer,
            points: &input_points.spartan_outer,
            challenges: &challenges.spartan_outer,
        },
        openings,
        derived,
        BindingOrder::LowToHigh,
    )
    .unwrap();
    let proved = prove_batch(
        &prelude,
        &mut [&mut DishonestRounds(&mut kernel)],
        &mut SequentialRounds,
        &mut recorder,
        &mut transcript,
    )
    .unwrap();
    let values = SumcheckKernel::<F128>::output_claims(&mut kernel, &inputs.spartan_outer).unwrap();
    let claims = binary_jolt_verifier::stages::spartan::lane::verify::expand(&values);
    let points = batch
        .derive_opening_points(&proved.challenges, &input_points)
        .unwrap();
    assert_ne!(
        batch
            .expected_final_claim(
                &prelude,
                &proved.challenges,
                &coefficients,
                &input_points,
                &claims,
                &points,
                &challenges
            )
            .unwrap(),
        proved.final_claim
    );
    let _ = recorder
        .finish_hosted(&batch.opening_values(&claims), None, &mut transcript)
        .unwrap();
    proof[..wire.position()].copy_from_slice(&wire.into_bytes());
}
