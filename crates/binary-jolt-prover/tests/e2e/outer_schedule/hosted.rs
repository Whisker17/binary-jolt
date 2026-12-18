//! Hosted members in the Spartan and router batches.
//!
//! A test member proves `A(x) · Π_j L_j(x_j)^(d_j - 1)` over its own tail
//! window, where `A` is a random multilinear table, each `L_j` a random line
//! and `d_j` the member's degree in its round `j`. Its input claim is the
//! brute-force hypercube sum, and its output claim is checked against a direct
//! multilinear evaluation of `A` at the endpoint the verifier derives.

use crate::support::{counting_loop, narrow, proof_state};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::{transparent::TransparentBits, BitsCommitmentProver};
use binary_jolt_prover::plane::BinaryJoltPlane;
use binary_jolt_prover::stages as prover_stages;
use binary_jolt_prover::stages::hosted::{prove_standalone, HostedOutcome, HostedProver};
use binary_jolt_prover::state::{
    Host, HostMembers, MemberGroup, PublishHosted, RestoreHosted, TakeHosted, TakeHostedOutcomes,
};
use binary_jolt_transcript::LaneInspection;
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::stages::hosted::{HostSchedule, HostedEndpoint, HostedMember};
use binary_jolt_verifier::stages::spartan::lane::SpartanLaneBatchInputClaims;
use binary_jolt_verifier::stages::{
    router::cycles as router_cycles, router::slots as router_slots, spartan::lane as spartan_outer,
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{preamble, BinaryJoltTranscript, RecordedTranscript};
use jolt_field::{One, Zero, F128};
use jolt_kernels::{ApplyState, ExternalState, KernelContext};
use jolt_poly::{CompressedPoly, UnivariatePoly};
use jolt_sumcheck::round_pow_bits;
use jolt_sumcheck::{BatchPrelude, CompressedSumcheckProof, ProveRounds, SumcheckError};
use jolt_verifier::VerifierError;
use rand::{rngs::StdRng, Rng, SeedableRng};

type Rounds = CompressedSumcheckProof<F128>;
type Verify<'a> = dyn Fn(
        &mut RecordedTranscript,
        &mut VectorProver,
        &Rounds,
        &[&dyn HostedMember],
    ) -> Result<Vec<HostedEndpoint>, BinaryJoltVerifierError>
    + 'a;
type Native<'a> =
    dyn Fn(&mut RecordedTranscript, &mut VectorProver) -> Result<(), BinaryJoltVerifierError> + 'a;

fn power(base: F128, exponent: usize) -> F128 {
    (0..exponent).fold(F128::one(), |acc, _| acc * base)
}

fn multiply(left: &[F128], right: &[F128]) -> Vec<F128> {
    let mut product = vec![F128::zero(); left.len() + right.len() - 1];
    for (i, &a) in left.iter().enumerate() {
        for (j, &b) in right.iter().enumerate() {
            product[i + j] += a * b;
        }
    }
    product
}

/// A hosted member's polynomial: a multilinear table times a power of one line per variable.
/// Variable `j` is bit `j` of a table index and the member's round `j`.
struct Product {
    degrees: Vec<usize>,
    lines: Vec<(F128, F128)>,
    table: Vec<F128>,
}

impl Product {
    fn random(degrees: Vec<usize>, rng: &mut StdRng) -> Self {
        let lines = degrees
            .iter()
            .map(|_| (F128::from_raw(rng.gen()), F128::from_raw(rng.gen())))
            .collect();
        let table = (0..1usize << degrees.len())
            .map(|_| F128::from_raw(rng.gen()))
            .collect();
        Self {
            degrees,
            lines,
            table,
        }
    }

    fn weight(&self, variable: usize, x: F128) -> F128 {
        let (a, b) = self.lines[variable];
        power(a + b * x, self.degrees[variable] - 1)
    }

    /// The hypercube sum, by enumeration.
    fn claim(&self) -> F128 {
        self.table
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                (0..self.degrees.len()).fold(value, |acc, j| {
                    let bit = if (index >> j) & 1 == 1 {
                        F128::one()
                    } else {
                        F128::zero()
                    };
                    acc * self.weight(j, bit)
                })
            })
            .sum()
    }

    /// The multilinear extension of the table at `point`, by the eq-basis sum.
    fn table_at(&self, point: &[F128]) -> F128 {
        self.table
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                point.iter().enumerate().fold(value, |acc, (j, &r)| {
                    acc * if (index >> j) & 1 == 1 {
                        r
                    } else {
                        F128::one() + r
                    }
                })
            })
            .sum()
    }

    fn at(&self, table: F128, point: &[F128]) -> F128 {
        point
            .iter()
            .enumerate()
            .fold(table, |acc, (j, &r)| acc * self.weight(j, r))
    }
}

/// Proves a [`Product`] round by round, binding the lowest remaining variable.
struct ProductProver {
    degrees: Vec<usize>,
    lines: Vec<(F128, F128)>,
    table: Vec<F128>,
    claim: F128,
    prefix: F128,
    bound: usize,
}

impl ProductProver {
    fn new(product: &Product) -> Self {
        Self {
            degrees: product.degrees.clone(),
            lines: product.lines.clone(),
            table: product.table.clone(),
            claim: product.claim(),
            prefix: F128::one(),
            bound: 0,
        }
    }

    fn line_power(&self, variable: usize) -> Vec<F128> {
        let (a, b) = self.lines[variable];
        (1..self.degrees[variable]).fold(vec![F128::one()], |acc, _| multiply(&acc, &[a, b]))
    }

    fn bind(&mut self, r: F128) {
        let (a, b) = self.lines[self.bound];
        self.prefix *= power(a + b * r, self.degrees[self.bound] - 1);
        self.table = self
            .table
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| pair[0] + r * (pair[1] + pair[0]))
            .collect();
        self.bound += 1;
    }
}

impl ProveRounds<F128> for ProductProver {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(r) = bind {
            self.bind(r);
        }
        assert_eq!(self.bound, round);
        // Weights of the later variables on the hypercube, later variable in the higher bit.
        let mut weights = vec![F128::one()];
        for variable in round + 1..self.degrees.len() {
            let (a, b) = self.lines[variable];
            let k = self.degrees[variable] - 1;
            let (zero, one) = (power(a, k), power(a + b, k));
            weights = weights
                .iter()
                .map(|&w| w * zero)
                .chain(weights.iter().map(|&w| w * one))
                .collect();
        }
        let (mut low, mut high) = (F128::zero(), F128::zero());
        for (pair, &w) in self.table.as_chunks::<2>().0.iter().zip(&weights) {
            low += w * pair[0];
            high += w * pair[1];
        }
        let linear = [self.prefix * low, self.prefix * (low + high)];
        Ok(UnivariatePoly::new(multiply(
            &self.line_power(round),
            &linear,
        )))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.bind(bind);
        Ok(())
    }
}

impl HostedProver for ProductProver {
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.claim
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        assert_eq!(self.table.len(), 1);
        Ok(self.table.clone())
    }
}

/// The verifier's view of a [`Product`]: its descriptor, claim and transmitted output claim.
struct ProductClaim<'a> {
    product: &'a Product,
    claim: F128,
    outputs: Vec<F128>,
}

impl HostedMember for ProductClaim<'_> {
    fn degrees(&self) -> &[usize] {
        &self.product.degrees
    }

    fn input_claim(&self) -> F128 {
        self.claim
    }

    fn output_claims(&self) -> &[F128] {
        &self.outputs
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        if point.len() != self.product.degrees.len() || self.outputs.len() != 1 {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "hosted-test".to_owned(),
                reason: "endpoint or output claims have the wrong length".to_owned(),
            });
        }
        Ok(self.product.at(self.outputs[0], point))
    }
}

/// One proved host batch.
struct StageRun {
    label: &'static str,
    native: BatchPrelude<F128>,
    members: Vec<Product>,
    before: RecordedTranscript,
    vectors: VectorProver,
    after: LaneInspection,
    rounds: Rounds,
    outcomes: Vec<HostedOutcome>,
}

impl StageRun {
    fn claims(&self) -> Vec<ProductClaim<'_>> {
        self.members
            .iter()
            .zip(&self.outcomes)
            .map(|(product, outcome)| ProductClaim {
                product,
                claim: product.claim(),
                outputs: outcome.output_claims.clone(),
            })
            .collect()
    }

    fn schedule(&self) -> HostSchedule {
        let degrees = self
            .members
            .iter()
            .map(|member| member.degrees.as_slice())
            .collect::<Vec<_>>();
        HostSchedule::new(
            &binary_jolt_verifier::stages::hosted::boolean_rounds(self.native.degree_schedule()),
            &degrees,
        )
        .unwrap()
    }

    fn replay(
        &self,
        verify: &Verify<'_>,
        rounds: &Rounds,
        members: &[&dyn HostedMember],
    ) -> (
        Result<Vec<HostedEndpoint>, BinaryJoltVerifierError>,
        LaneInspection,
    ) {
        let mut transcript = self.before.fork();
        let result = verify(&mut transcript, &mut self.vectors.clone(), rounds, members);
        (result, transcript.state())
    }
}

/// Members exercising every window shape against a native batch of `N` rounds and degree `D`:
/// one of `N + 2` rounds with a degree-one round in the native head and a round above `D`,
/// one of fewer than `N` rounds, and one over zero variables, a scalar identity.
fn mixed_members(native: &BatchPrelude<F128>, rng: &mut StdRng) -> Vec<Product> {
    let rounds = native.max_num_vars;
    let mut long = vec![2, 1, native.max_degree + 2];
    long.extend((3..rounds + 2).map(|round| 1 + round % 3));
    let short = (0..rounds.saturating_sub(2).max(1))
        .map(|round| if round % 2 == 0 { 1 } else { 3 })
        .collect();
    [long, short, Vec::new()]
        .map(|degrees| Product::random(degrees, rng))
        .into()
}

fn host<B: ?Sized, S: ApplyState<HostMembers, Output = ()> + ExternalState>(
    context: &mut KernelContext<'_, F128, B, BinaryJoltPlane, S>,
    group: MemberGroup,
    members: &[Product],
) {
    context.apply_state(HostMembers {
        group,
        members: members
            .iter()
            .map(|member| Box::new(ProductProver::new(member)) as Box<dyn HostedProver>)
            .collect(),
    });
}

/// Proves through the router and optionally probes the native memory batches.
fn pipeline(
    native_probe: Option<[Product; 2]>,
    mut plan: impl FnMut(&BatchPrelude<F128>) -> Vec<Product>,
    mut check: impl FnMut(StageRun, &Verify<'_>, &Native<'_>),
) {
    let (statement, preprocessing, witness) = counting_loop();
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        witness.trace_exponent().unwrap(),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .unwrap();
    let mut transcript = preamble::<TransparentBits, RecordedTranscript>(&checked, 1).unwrap();
    let mut vectors = VectorProver::for_statement(checked.phase_plan().unwrap());
    let geometry = BitsGeometry {
        log_rows: checked.log_T(),
    };
    let _ = TransparentBits::commit(
        &(),
        HashSuite::Sha3_256,
        &Default::default(),
        geometry,
        checked.trace_opening(),
        witness.bits(),
        &mut transcript,
    )
    .unwrap();
    let backend = BinaryJoltBackend::optimized();
    let mut context = KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
        &backend,
        Box::new(narrow(&witness).plane_view()),
        proof_state(&preprocessing, &witness),
    );
    macro_rules! hosted {
        ($label:literal, $group:expr, $native:expr, $prove:expr) => {{
            let native = $native;
            let members = plan(&native);
            host(&mut context, $group, &members);
            let before = transcript.fork();
            let vectors_before = vectors.clone();
            let (proof, output) = $prove.unwrap();
            let outcomes = context.apply_state(TakeHostedOutcomes($group));
            let run = StageRun {
                label: $label,
                native,
                members,
                before,
                vectors: vectors_before,
                after: transcript.state(),
                rounds: proof.rounds.clone(),
                outcomes,
            };
            (run, proof, output)
        }};
    }

    let (run, proof, spartan_outer_output) = hosted!(
        "spartan.outer",
        MemberGroup::Sparse,
        spartan_outer::verify::from_log_T(
            checked.log_T(),
            &mut transcript.fork(),
            &mut vectors.clone()
        )
        .unwrap()
        .geometry()
        .unwrap(),
        prover_stages::spartan::lane::prove(&checked, &mut context, &mut transcript, &mut vectors)
    );
    check(
        run,
        &|t, v, rounds, members| {
            let batch = spartan_outer::verify::from_log_T(checked.log_T(), t, v).unwrap();
            let challenges = batch.draw_challenges(t).unwrap();
            let inputs = SpartanLaneBatchInputClaims {
                spartan_outer: Default::default(),
            };
            let claims = spartan_outer::verify::expand(&proof.values);
            batch
                .verify_hosted(
                    &inputs,
                    &batch.empty_input_points(),
                    &challenges,
                    &claims,
                    rounds,
                    members,
                    t,
                    &batch.opening_values(&claims),
                )
                .map(|(_, endpoints)| endpoints)
        },
        &|t, v| spartan_outer::verify::verify(&checked, &proof, t, v).map(drop),
    );

    let (run, proof, router_slots_output) = hosted!(
        "router.slots",
        MemberGroup::IntegerPrefix,
        router_slots::verify::from_upstream(&checked, &spartan_outer_output)
            .unwrap()
            .batch
            .geometry()
            .unwrap(),
        prover_stages::router::slots::prove(
            &checked,
            &mut context,
            &mut transcript,
            &spartan_outer_output
        )
    );
    check(
        run,
        &|t, _, rounds, members| {
            let inputs =
                router_slots::verify::from_upstream(&checked, &spartan_outer_output).unwrap();
            let challenges = inputs.batch.draw_challenges(t).unwrap();
            let claims = router_slots::verify::expand(&proof.values);
            inputs
                .batch
                .verify_hosted(
                    &inputs.claims,
                    &inputs.points,
                    &challenges,
                    &claims,
                    rounds,
                    members,
                    t,
                    &inputs.batch.opening_values(&claims),
                )
                .map(|(_, endpoints)| endpoints)
        },
        &|t, _| router_slots::verify::verify(&checked, &proof, t, &spartan_outer_output).map(drop),
    );

    let (run, proof, router_cycles_output) = hosted!(
        "router.cycles",
        MemberGroup::Gather,
        router_cycles::verify::from_upstream(&checked, &spartan_outer_output, &router_slots_output)
            .unwrap()
            .batch
            .geometry()
            .unwrap(),
        prover_stages::router::cycles::prove(
            &checked,
            &mut context,
            (&mut transcript, &mut vectors),
            &spartan_outer_output,
            &router_slots_output
        )
    );
    check(
        run,
        &|t, _, rounds, members| {
            let inputs = router_cycles::verify::from_upstream(
                &checked,
                &spartan_outer_output,
                &router_slots_output,
            )
            .unwrap();
            let challenges = inputs.batch.draw_challenges(t).unwrap();
            let claims = router_cycles::verify::expand(&proof.values);
            inputs
                .batch
                .verify_hosted(
                    &inputs.claims,
                    &inputs.points,
                    &challenges,
                    &claims,
                    rounds,
                    members,
                    t,
                    &inputs.batch.opening_values(&claims),
                )
                .map(|(_, endpoints)| endpoints)
        },
        &|t, v| {
            router_cycles::verify::verify(
                &checked,
                &proof,
                (t, v),
                &spartan_outer_output,
                &router_slots_output,
            )
            .map(drop)
        },
    );
    if let Some([m, binary]) = native_probe {
        let batch = Host::Bytecode;
        host(&mut context, MemberGroup::M, std::slice::from_ref(&m));
        let before = transcript.state();
        let mut read = |context: &mut _, transcript: &mut _| {
            prover_stages::memory::read::prove(
                &checked,
                context,
                transcript,
                &mut vectors,
                &router_slots_output,
                &router_cycles_output,
            )
        };
        assert!(read(&mut context, &mut transcript).is_err());
        assert_eq!(transcript.state(), before);
        let mut members = context.apply_state(TakeHosted(batch)).unwrap();
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].input_claim(), m.claim());
        assert!(context.apply_state(TakeHosted(batch)).is_err());
        let (_, output) = read(&mut context, &mut transcript).unwrap();
        let group = std::slice::from_ref(&binary);
        host(&mut context, MemberGroup::Binary, group);
        let before = transcript.state();
        assert!(prover_stages::memory::value::prove(
            &checked,
            &mut context,
            &mut transcript,
            &router_slots_output,
            &output,
            None,
        )
        .is_err());
        assert_eq!(transcript.state(), before);
        assert!(context.apply_state(TakeHosted(batch)).is_err());
        members.push(Box::new(ProductProver::new(&binary)));
        let mut restore = RestoreHosted { batch, members };
        assert!(context.apply_state(&mut restore).is_err());
        let extra = restore.members.pop().unwrap();
        assert_eq!(extra.input_claim(), binary.claim());
        context.apply_state(&mut restore).unwrap();

        // Leave M unread through a second, Binary-only publication.
        for count in [2, 1] {
            if count == 1 {
                host(&mut context, MemberGroup::Binary, group);
            }
            let members = context.apply_state(TakeHosted(batch)).unwrap();
            assert_eq!(members.len(), count);
            let rounds = HostSchedule::standalone(&[&m.degrees])
                .unwrap()
                .into_schedule();
            let (_, outcomes) = prove_standalone(members, rounds, &mut transcript.fork()).unwrap();
            let publication = PublishHosted { batch, outcomes };
            context.apply_state(publication).unwrap();
            let got = context.apply_state(TakeHostedOutcomes(MemberGroup::Binary));
            assert_eq!(got.len(), 1);
            assert_eq!(got[0].member.input_claim(), binary.claim());
        }
        let got = context.apply_state(TakeHostedOutcomes(MemberGroup::M));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].member.input_claim(), m.claim());
    }
}

const HOSTS: [&str; 3] = ["spartan.outer", "router.slots", "router.cycles"];

// keep: (b) Empty plans preserve native transcripts and memory stages reject queued members before drawing.
#[test]
fn native_memory_rejects_queued_members_before_drawing_challenges() {
    let mut rng = StdRng::seed_from_u64(0x0c12_4057);
    let members = std::array::from_fn(|_| Product::random(vec![1], &mut rng));
    let mut hosts = Vec::new();
    pipeline(
        Some(members),
        |_| Vec::new(),
        |run, verify, native| {
            hosts.push(run.label);
            assert!(run.outcomes.is_empty(), "{}", run.label);
            let (endpoints, state) = run.replay(verify, &run.rounds, &[]);
            assert!(endpoints.unwrap().is_empty(), "{}", run.label);
            assert_eq!(state, run.after, "{}", run.label);
            let mut transcript = run.before.fork();
            native(&mut transcript, &mut run.vectors.clone()).unwrap();
            assert_eq!(transcript.state(), run.after, "{}", run.label);
        },
    );
    assert_eq!(hosts, HOSTS);
}

/// Whether the hosted verifier rejects `run` after `edit` changes its rounds or hosted claims.
fn rejects(
    run: &StageRun,
    verify: &Verify<'_>,
    edit: impl FnOnce(&mut Rounds, &mut [ProductClaim<'_>]),
) -> bool {
    let mut rounds = run.rounds.clone();
    let mut claims = run.claims();
    edit(&mut rounds, &mut claims);
    let members = claims
        .iter()
        .map(|claim| claim as &dyn HostedMember)
        .collect::<Vec<_>>();
    run.replay(verify, &rounds, &members).0.is_err()
}

// keep: (c) hosted endpoints match brute-force evaluations in every host batch, (e) and each altered hosted cell is rejected
#[test]
fn hosted_members_verify_and_bind_in_every_host_batch() {
    let mut rng = StdRng::seed_from_u64(0x0c05_4057);
    let mut hosts = Vec::new();
    pipeline(
        None,
        |native| mixed_members(native, &mut rng),
        |run, verify, native| {
            hosts.push(run.label);
            check_endpoints(&run, verify);
            // The native verifier does not admit the enlarged schedule.
            let mut transcript = run.before.fork();
            assert!(native(&mut transcript, &mut run.vectors.clone()).is_err());
            for member in 0..run.members.len() {
                assert!(
                    rejects(&run, verify, |_, claims| claims[member].outputs[0] +=
                        F128::one()),
                    "{}: output of member {member}",
                    run.label
                );
                assert!(
                    rejects(&run, verify, |_, claims| claims[member].claim +=
                        F128::one()),
                    "{}: input claim of member {member}",
                    run.label
                );
            }
            // Round 0 precedes the native window; the last round carries every member.
            let last = run.rounds.round_polynomials.len() - 1;
            let degree = |round: usize| {
                run.rounds.round_polynomials[round]
                    .coeffs_except_linear_term()
                    .len()
            };
            for (round, coefficient) in [(0, 0), (0, degree(0) - 1), (last, degree(last) - 1)] {
                assert!(
                    rejects(&run, verify, |rounds, _| {
                        let round = &mut rounds.round_polynomials[round];
                        let mut coefficients = round.coeffs_except_linear_term().to_vec();
                        coefficients[coefficient] += F128::one();
                        *round = CompressedPoly::new(coefficients);
                    }),
                    "{}: round {round}, coefficient {coefficient}",
                    run.label
                );
            }
            assert!(
                rejects(&run, verify, |rounds, _| rounds.pow_nonces[0] ^= 1),
                "{}: nonce",
                run.label
            );
        },
    );
    assert_eq!(hosts, HOSTS);
}

fn check_endpoints(run: &StageRun, verify: &Verify<'_>) {
    let claims = run.claims();
    let members = claims
        .iter()
        .map(|claim| claim as &dyn HostedMember)
        .collect::<Vec<_>>();
    let (result, state) = run.replay(verify, &run.rounds, &members);
    let endpoints = result.unwrap_or_else(|error| panic!("{}: {error}", run.label));
    assert_eq!(state, run.after, "{}: transcripts diverge", run.label);

    let schedule = run.schedule();
    assert!(schedule.rounds() > run.native.max_num_vars);
    assert!(run.members[1].degrees.len() < run.native.max_num_vars);
    assert!(schedule.degrees().iter().max() > Some(&run.native.max_degree));
    assert!(schedule.degrees().contains(&1));
    assert_eq!(endpoints.len(), run.members.len());
    for ((endpoint, outcome), product) in endpoints.iter().zip(&run.outcomes).zip(&run.members) {
        assert_eq!(endpoint.point, outcome.point);
        assert_eq!(endpoint.coefficient, outcome.coefficient);
        assert_eq!(endpoint.scale, outcome.scale);
        assert_eq!(endpoint.point.len(), product.degrees.len());
        // The endpoint is the tail of the host point.
        assert_eq!(
            outcome.output_claims,
            [product.table_at(&endpoint.point)],
            "{}",
            run.label
        );
        assert_eq!(
            outcome.final_claim,
            product.at(outcome.output_claims[0], &endpoint.point)
        );
    }

    let (scalar, outcome) = (&run.members[2], &run.outcomes[2]);
    assert_eq!(outcome.output_claims, scalar.table);
    assert_eq!(outcome.final_claim, scalar.table[0]);

    // Each round is stored at its merged degree and grinds at that degree's difficulty.
    let stored = &run.rounds;
    let widths = stored
        .round_polynomials
        .iter()
        .map(|round| round.coeffs_except_linear_term().len())
        .collect::<Vec<_>>();
    assert_eq!(widths, schedule.degrees(), "{}", run.label);
    let positive = schedule
        .degrees()
        .iter()
        .filter(|&&degree| round_pow_bits::<F128, BinaryJoltTranscript>(degree).unwrap() > 0)
        .count();
    assert_eq!(stored.pow_nonces.len(), positive, "{}", run.label);
}
