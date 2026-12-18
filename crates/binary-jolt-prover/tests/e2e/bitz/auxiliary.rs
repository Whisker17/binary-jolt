//! The BitZ auxiliary source with the exponent proofs in schedule order: the commit session ends
//! before the single terminal-partials binding, the reduction closes the auxiliary claims on one
//! root claim, and the root opens on its own schedule. The targets and the payload oracle are
//! num-bigint and bit-by-bit sums on the protocol's definitions, not the prover's tables.
use binary_jolt_arith::LOG_SHEET_COLUMNS;
use binary_jolt_integer::with_modulus;
use binary_jolt_prover::bitz::{
    auxiliary::{commit, open},
    exponent::{prove, BitzWitness},
};
use binary_jolt_prover::stages::hosted::prove_standalone;
use binary_jolt_verifier::{
    bitz::{
        auxiliary::{
            self,
            reduce::{self, AuxMember},
            AuxError, AuxSource,
        },
        exponent::{claims::BitClaim, verify, BitzError, PublicInput},
        leaves::AuxiliaryEndpoint,
        plan::{AuxRoot, BitzVersion},
        sparse::PROLOGUE_TAG,
    },
    stages::{
        hosted::{verify_standalone, HostSchedule, HostedMember},
        reduce::cycles::columns::{ColumnsClaim, PARTIALS},
    },
    transcript::{recorded_fixture, with_recorded_absorb_override, RecordedTranscript},
    whir::{params::TraceOpening, wire::WhirCommitment},
};
use jolt_field::F128;
use jolt_poly::CompressedPoly;
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_transcript::{BytesMsg, Encoding, Transcript, TranscriptEvent};
use jolt_verifier::VerifierError;
use num_bigint::BigUint;

use super::oracle::{eq_at, instance, levels, tensor, words, Q};

const SESSION: &[u8] = b"bitz-auxiliary-tests";
/// One and two nonterminal levels: roots of `2^15` and `2^17` bits.
const MULTI: [&[(u8, u8)]; 2] = [&[(16, 8), (15, 9)], &[(18, 9), (16, 8), (15, 7)]];
const ONE_LEVEL: &[(u8, u8)] = &[(12, 8)];

fn planned(shape: &[(u8, u8)]) -> Option<AuxRoot> {
    AuxRoot::planned(&levels(shape), &BitzVersion::DEFAULT).unwrap()
}

/// The first level's tensor factors, its input bits (column 0 zero) and the target
/// `u = sum_s a(s) c(s) x_s mod q`, which every level keeps.
struct Case {
    shape: &'static [(u8, u8)],
    factors: Vec<[u128; 2]>,
    words: Vec<u64>,
    target: u128,
}

impl Case {
    fn random(shape: &'static [(u8, u8)], seed: u64) -> Self {
        let (factors, bits) = instance(shape, seed);
        let q = BigUint::from(Q);
        let target = bits
            .iter()
            .enumerate()
            .filter(|&(_, &bit)| bit)
            .map(|(s, _)| {
                factors
                    .iter()
                    .enumerate()
                    .fold(BigUint::from(1u8), |product, (v, pair)| {
                        product * BigUint::from(pair[(s >> v) & 1]) % &q
                    })
            })
            .sum::<BigUint>()
            % &q;
        Self {
            shape,
            factors,
            words: words(&bits),
            target: u128::try_from(target).unwrap(),
        }
    }
}

/// The exponent claims whose terms all read committed partial tables. The level-zero parity
/// claim also reads the input table; the front splits it before the auxiliary reduction.
fn endpoints(claims: &[BitClaim]) -> Vec<AuxiliaryEndpoint> {
    claims
        .iter()
        .map(|claim| AuxiliaryEndpoint {
            terms: claim.terms.clone(),
            value: claim.value,
        })
        .collect()
}

fn auxiliary_claims(claims: &[BitClaim]) -> Vec<BitClaim> {
    claims
        .iter()
        .filter(|claim| claim.terms.iter().all(|term| term.table > 0))
        .cloned()
        .collect()
}

/// Every message of a proof, in schedule order.
#[derive(Clone)]
struct Wire {
    commitment: Option<Vec<u8>>,
    partials: Vec<u128>,
    exponent: Vec<u8>,
    rounds: CompressedSumcheckProof<F128>,
    endpoint: [F128; PARTIALS],
    opening: Vec<u8>,
}

struct Proved {
    wire: Wire,
    payload: Vec<u64>,
    claims: Vec<BitClaim>,
    transcript: RecordedTranscript,
}

/// The auxiliary source's commit, reduction and opening around the exponent prover, on one
/// transcript.
fn prove_case(case: &Case, root: Option<AuxRoot>) -> Proved {
    let levels = levels(case.shape);
    with_modulus(Q, |prime| {
        let tensor = tensor(prime, &case.factors);
        let input = PublicInput {
            prime,
            tensor: &tensor,
            target: prime.reduce_u128(case.target),
            levels: &levels,
        };
        let witness = BitzWitness::new(&input, &case.words).unwrap();
        let mut transcript = recorded_fixture(SESSION);
        let source = AuxSource::new(&levels, root.as_ref()).unwrap();
        let rows = witness.rows();
        let payload = rows
            .as_ref()
            .map(|rows| rows.as_flattened().to_vec())
            .unwrap_or_default();
        let committed =
            source.map(|source| commit(source, rows.unwrap(), &mut transcript).unwrap());
        let exponent = prove(&input, &witness, &mut transcript).unwrap();
        let claims = auxiliary_claims(&exponent.claims);
        let (commitment, rounds, endpoint, opening) = match committed {
            None => (
                None,
                Default::default(),
                [F128::default(); PARTIALS],
                Vec::new(),
            ),
            Some((bytes, committed)) => {
                transcript.append_bytes(PROLOGUE_TAG);
                let member = committed
                    .member(&endpoints(&claims), &mut transcript)
                    .unwrap();
                let schedule = HostSchedule::standalone(&[member.degrees()])
                    .unwrap()
                    .into_schedule();
                let (recorded, members) =
                    prove_standalone(vec![member], schedule, &mut transcript).unwrap();
                let member = &members[0];
                let endpoint = member.output_claims.as_slice().try_into().unwrap();
                let (column, row) = member.point.split_at(LOG_SHEET_COLUMNS);
                let pending = committed.into_pending(ColumnsClaim::new(
                    column.to_vec(),
                    row.to_vec(),
                    endpoint,
                ));
                let opening = open(pending, &mut transcript).unwrap();
                (Some(bytes), recorded.proof, endpoint, opening)
            }
        };
        Proved {
            wire: Wire {
                commitment,
                partials: witness.terminal_partials().to_vec(),
                exponent: exponent.bytes,
                rounds,
                endpoint,
                opening,
            },
            payload,
            claims,
            transcript,
        }
    })
    .unwrap()
}

/// The verifier stage that rejected a proof.
#[derive(Debug)]
#[expect(dead_code, reason = "the errors are read through Debug")]
enum Failure {
    Commit(AuxError),
    Exponent(BitzError),
    Reduce(AuxError),
    Hosted(VerifierError),
    Open(AuxError),
    Trailing,
}

/// The verifier's schedule: auxiliary session, exponent proofs, reduction, opening.
fn verify_case(
    case: &Case,
    root: Option<AuxRoot>,
    wire: &Wire,
    transcript: &mut RecordedTranscript,
) -> Result<Option<ColumnsClaim>, Failure> {
    let levels = levels(case.shape);
    with_modulus(Q, |prime| {
        let tensor = tensor(prime, &case.factors);
        let input = PublicInput {
            prime,
            tensor: &tensor,
            target: prime.reduce_u128(case.target),
            levels: &levels,
        };
        let source = AuxSource::new(&levels, root.as_ref()).unwrap();
        let committed =
            auxiliary::commit_session(source, wire.commitment.as_deref(), &mut *transcript)
                .map_err(Failure::Commit)?;
        let claims = verify(&input, &wire.partials, &wire.exponent, &mut *transcript)
            .map_err(Failure::Exponent)?;
        let Some(committed) = committed else {
            return if wire.rounds.round_polynomials.is_empty() && wire.opening.is_empty() {
                Ok(None)
            } else {
                Err(Failure::Trailing)
            };
        };
        transcript.append_bytes(PROLOGUE_TAG);
        let claims = endpoints(&auxiliary_claims(&claims));
        let member = AuxMember::draw(committed.source(), &claims, &wire.endpoint, transcript)
            .map_err(Failure::Reduce)?;
        let schedule = HostSchedule::standalone(&[member.degrees()])
            .unwrap()
            .into_schedule();
        let endpoints = verify_standalone(
            "auxiliary-fixture",
            &[&member],
            &schedule,
            &wire.rounds,
            transcript,
        )
        .map_err(Failure::Hosted)?;
        let pending = committed
            .into_pending(&endpoints[0].point, wire.endpoint)
            .map_err(Failure::Reduce)?;
        let claim = pending.claim().clone();
        auxiliary::open(pending, &wire.opening, transcript).map_err(Failure::Open)?;
        Ok(Some(claim))
    })
    .unwrap()
}

#[test]
fn terminal_partials_bind_once_after_the_auxiliary_session() {
    for (seed, shape) in MULTI.into_iter().chain([ONE_LEVEL]).enumerate() {
        let case = Case::random(shape, seed as u64);
        let root = planned(shape);
        assert_eq!(root.is_some(), shape.len() > 1);
        let proved = prove_case(&case, root);
        let mut transcript = recorded_fixture(SESSION);
        let _ = verify_case(&case, root, &proved.wire, &mut transcript).unwrap();
        assert_eq!(transcript.events(), proved.transcript.events(), "{shape:?}");
        let events = transcript.events();
        let payload = TranscriptEvent::Absorb(
            proved
                .wire
                .partials
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        );
        let partials: Vec<_> = events
            .iter()
            .enumerate()
            .filter_map(|(index, e)| (*e == payload).then_some(index))
            .collect();
        assert_eq!(partials.len(), 1, "{shape:?}");
        assert!(matches!(
            &events[partials[0] + 1],
            TranscriptEvent::Challenges(_) | TranscriptEvent::Absorb(_)
        ));
        let tag = BytesMsg(PROLOGUE_TAG).encode();
        let prologue = events
            .iter()
            .enumerate()
            .filter_map(|(index, event)| {
                matches!(event, TranscriptEvent::Absorb(bytes) if bytes.as_slice() == tag.as_ref())
                    .then_some(index)
            })
            .collect::<Vec<_>>();
        if shape.len() == 1 {
            assert!(prologue.is_empty(), "{shape:?}");
            assert_eq!(partials, [0]);
            assert_eq!(proved.wire.opening, [] as [u8; 0]);
            continue;
        }
        let [reduce] = prologue.as_slice() else {
            panic!("expected one auxiliary prologue")
        };
        let open = transcript
            .draws()
            .iter()
            .find(|draw| draw.event > *reduce && draw.caller.file().ends_with("whir/challenge.rs"))
            .unwrap()
            .event;
        let source = AuxSource::new(&levels(shape), root.as_ref())
            .unwrap()
            .unwrap();
        let commitment = WhirCommitment::read_for(
            proved.wire.commitment.as_deref().unwrap(),
            source.geometry(),
            TraceOpening::Public,
        )
        .unwrap();
        let root_at = events
            .iter()
            .position(|event| matches!(event, TranscriptEvent::Absorb(bytes) if bytes[..] == commitment.root[..]))
            .unwrap();
        assert_eq!(root_at, 0);
        assert!(root_at < partials[0], "{shape:?}");
        let session_draws = events[root_at..partials[0]]
            .iter()
            .filter(|event| matches!(event, TranscriptEvent::Challenges(_)))
            .count();
        assert_eq!(
            session_draws > 0,
            !commitment.samples.is_empty(),
            "{shape:?}"
        );
        assert!(partials[0] < *reduce && *reduce < open, "{shape:?}");
    }
}

/// `sum_s weight(s) A(s)` of a claim's terms, bit by bit over the payload.
fn holds(claim: &BitClaim, root: &AuxSource, payload: &[u64]) -> bool {
    let bit = |s: usize| (payload[s / 64] >> (s % 64)) & 1 == 1;
    let sum = claim
        .terms
        .iter()
        .map(|term| {
            let table = root.layout().tables()[term.table - 1];
            let rows = term.rows.len();
            let offset = usize::try_from(table.offset()).unwrap();
            (0..1usize << table.log_bits())
                .filter(|&s| bit(offset + s))
                .map(|s| term.rows[s % rows] * eq_at(&term.columns, s / rows))
                .sum::<F128>()
        })
        .sum::<F128>();
    sum == claim.value
}

#[test]
fn the_root_claim_is_the_payload_at_the_reduction_point() {
    for (seed, shape) in MULTI.into_iter().enumerate() {
        let case = Case::random(shape, 10 + seed as u64);
        let root = planned(shape);
        let proved = prove_case(&case, root);
        let source = AuxSource::new(&levels(shape), root.as_ref())
            .unwrap()
            .unwrap();
        assert_ne!(proved.claims.len(), 0);
        for claim in &proved.claims {
            assert!(
                holds(claim, &source, &proved.payload),
                "{shape:?} {claim:?}"
            );
        }
        let mut transcript = recorded_fixture(SESSION);
        let claim = verify_case(&case, root, &proved.wire, &mut transcript)
            .unwrap()
            .unwrap();
        assert_eq!(
            claim.column_point.len() + claim.row_point.len(),
            source.variables()
        );
        let symbol_point = [&claim.column_point[7..], &claim.row_point[..]].concat();
        let mut partials = [F128::from_raw(0); 128];
        for (s, partial) in (0..64 * proved.payload.len()).map(|s| (s, s % 128)) {
            if (proved.payload[s / 64] >> (s % 64)) & 1 == 1 {
                partials[partial] += eq_at(&symbol_point, s / 128);
            }
        }
        assert_eq!(claim.partials, partials, "{shape:?}");
    }
}

/// No check constrains the tail after the last table, so no auxiliary claim may
/// weight it. Every term's weight is zero at every tail position of the root, and the honest
/// payload's tail is zero.
#[test]
fn no_auxiliary_claim_weights_the_tail() {
    let mut checked = 0;
    for (seed, shape) in (60..).zip(MULTI) {
        let case = Case::random(shape, seed);
        let root = planned(shape);
        let source = AuxSource::new(&levels(shape), root.as_ref())
            .unwrap()
            .unwrap();
        let proved = prove_case(&case, root);
        let variables = source.variables();
        let end = source
            .layout()
            .tables()
            .iter()
            .map(|table| usize::try_from(table.offset()).unwrap() + (1 << table.log_bits()))
            .max()
            .unwrap();
        let bit = |s: usize| (proved.payload[s / 64] >> (s % 64)) & 1 == 1;
        assert!(!(end..64 * proved.payload.len()).any(bit), "{shape:?}");
        let terms = proved
            .claims
            .iter()
            .flat_map(|claim| &claim.terms)
            .map(|term| {
                (
                    reduce::term_table(source.layout(), term, variables).unwrap(),
                    term,
                )
            })
            .collect::<Vec<_>>();
        for s in end..1 << variables {
            let point = (0..variables)
                .map(|k| F128::from_raw(((s >> k) & 1) as u128))
                .collect::<Vec<_>>();
            for &(table, term) in &terms {
                let weight = reduce::term_weight(table, term, &point).unwrap();
                assert_eq!(weight, F128::from_raw(0), "{shape:?}: {s}");
            }
            checked += 1;
        }
    }
    // The three-level chain's tables end at bit 98304 of 2^17.
    assert_eq!(checked, 32_768);
}

#[test]
fn auxiliary_rates_open_on_sets_r5_to_r8() {
    let case = Case::random(MULTI[0], 20);
    let levels = levels(MULTI[0]);
    for (rate_log, id) in (5..=8).zip(7..) {
        let root = AuxRoot::at_rate(&levels, rate_log).unwrap();
        let proved = prove_case(&case, root);
        let source = AuxSource::new(&levels, root.as_ref()).unwrap().unwrap();
        let commitment = WhirCommitment::read_for(
            proved.wire.commitment.as_deref().unwrap(),
            source.geometry(),
            TraceOpening::Public,
        )
        .unwrap();
        assert_eq!(commitment.parameters.id(), id);
        let mut transcript = recorded_fixture(SESSION);
        let _ = verify_case(&case, root, &proved.wire, &mut transcript).unwrap();
    }
}

/// Byte counts of the real grammar beside the planner's stand-in estimate: 64 for the
/// root, the trace-role Johnson row, and `16 (2 (log B - 7) + 128)` for the reduction. Run
/// with `--no-capture` to print the table.
#[test]
#[expect(clippy::print_stderr, reason = "prints the byte table")]
fn opening_bytes_against_the_a3_stand_in() {
    let mut roots = MULTI.map(|shape| (shape, planned(shape).unwrap())).to_vec();
    let first = levels(MULTI[0]);
    roots.extend((5..=8).map(|rate| (MULTI[0], AuxRoot::at_rate(&first, rate).unwrap().unwrap())));
    eprintln!(
        "| levels | log B | rate | commitment (A3: 64) | reduction (A3) | opening (A3 row) | total (A3) |"
    );
    for (seed, (shape, root)) in roots.into_iter().enumerate() {
        let case = Case::random(shape, 30 + seed as u64);
        let proved = prove_case(&case, Some(root));
        let variables = AuxSource::new(&levels(shape), Some(&root))
            .unwrap()
            .unwrap()
            .variables();
        let values = 16 * (2 * variables + 128);
        let nonces = 8 * proved.wire.rounds.pow_nonces.len();
        let component_bytes = values + nonces;
        assert_eq!(nonces, 8 * variables, "{shape:?}");
        let commitment = proved.wire.commitment.as_ref().unwrap().len();
        let opening = proved.wire.opening.len();
        let total = commitment + component_bytes + opening;
        let stand_in_reduction = 16 * (2 * (usize::from(root.log_capacity) - 7) + 128);
        let stand_in = usize::try_from(root.closing.whole()).unwrap();
        eprintln!(
            "| {shape:?} | {} | 1/{} | {commitment} | {} = {values} + {nonces} nonce ({stand_in_reduction}) | {opening} ({}) | {total} ({stand_in}) |",
            root.log_capacity,
            1u32 << root.rate_log,
            component_bytes,
            stand_in - 64 - stand_in_reduction,
        );
    }
}

/// Runs the case with every absorbed message zeroed, so a changed message moves no challenge
/// and only the check that reads it can reject it. The 8-byte proof-of-work nonces keep their
/// bytes: a WHIR grind checks the nonce against the sponge after absorbing it.
fn content_blind<R>(run: impl FnOnce() -> R) -> R {
    with_recorded_absorb_override(
        |bytes| {
            if bytes.len() != 8 {
                bytes.fill(0);
            }
        },
        run,
    )
}

fn tampered(case: &Case, root: Option<AuxRoot>, wire: &Wire) -> Failure {
    let mut transcript = recorded_fixture(SESSION);
    verify_case(case, root, wire, &mut transcript).unwrap_err()
}

/// Commitment byte positions whose change decodes and alters exactly the root, or exactly
/// sample answer i.
fn commitment_fields(bytes: &[u8], source: &AuxSource) -> (usize, Vec<usize>) {
    let read = |bytes: &[u8]| {
        WhirCommitment::read_for(bytes, source.geometry(), TraceOpening::Public).unwrap()
    };
    let honest = read(bytes);
    let mut root = None;
    let mut samples = vec![None; honest.samples.len()];
    for position in 0..bytes.len() {
        let mut changed = bytes.to_vec();
        changed[position] ^= 1;
        let Some(decoded) =
            WhirCommitment::read_for(&changed, source.geometry(), TraceOpening::Public)
        else {
            continue;
        };
        if decoded.root != honest.root && decoded.samples == honest.samples {
            let _ = root.get_or_insert(position);
        }
        if decoded.root == honest.root {
            for (index, (a, b)) in decoded.samples.iter().zip(&honest.samples).enumerate() {
                if a != b {
                    let _ = samples[index].get_or_insert(position);
                }
            }
        }
    }
    (
        root.unwrap(),
        samples.into_iter().map(Option::unwrap).collect(),
    )
}

#[test]
fn a_changed_root_or_sample_answer_fails_the_opening() {
    content_blind(|| {
        let case = Case::random(MULTI[0], 40);
        let levels = levels(MULTI[0]);
        // The planned 1/2 set has no out-of-domain samples; the 1/256 set has some.
        for (root, samples) in [
            (planned(MULTI[0]), false),
            (AuxRoot::at_rate(&levels, 8).unwrap(), true),
        ] {
            let proved = prove_case(&case, root);
            let mut transcript = recorded_fixture(SESSION);
            let _ = verify_case(&case, root, &proved.wire, &mut transcript).unwrap();
            let source = AuxSource::new(&levels, root.as_ref()).unwrap().unwrap();
            let bytes = proved.wire.commitment.clone().unwrap();
            let (root_position, sample_positions) = commitment_fields(&bytes, &source);
            assert_eq!(sample_positions.is_empty(), !samples);
            for position in [root_position].into_iter().chain(sample_positions) {
                let mut wire = proved.wire.clone();
                wire.commitment.as_mut().unwrap()[position] ^= 1;
                let failure = tampered(&case, root, &wire);
                assert!(
                    matches!(failure, Failure::Open(AuxError::Whir(_))),
                    "{position}: {failure:?}"
                );
            }
        }
    });
}

#[test]
fn a_changed_reduction_fails_its_terminal_check() {
    content_blind(|| {
        let case = Case::random(MULTI[1], 41);
        let root = planned(MULTI[1]);
        let proved = prove_case(&case, root);
        let variables = AuxSource::new(&levels(MULTI[1]), root.as_ref())
            .unwrap()
            .unwrap()
            .variables();
        // Change both ends of the hosted round window and of its endpoint.
        for position in [0, variables - 1, variables, variables + PARTIALS - 1] {
            let mut wire = proved.wire.clone();
            if let Some(round) = wire.rounds.round_polynomials.get_mut(position) {
                let mut coefficients = round.coeffs_except_linear_term().to_vec();
                coefficients[0] += F128::from_raw(1);
                *round = CompressedPoly::new(coefficients);
            } else {
                wire.endpoint[position - variables] += F128::from_raw(1);
            }
            let failure = tampered(&case, root, &wire);
            assert!(
                matches!(
                    failure,
                    Failure::Hosted(VerifierError::StageClaimSumcheckFailed {
                        ref stage,
                        ref reason,
                    }) if stage == "auxiliary-fixture"
                        && reason == "the reduced claim disagrees with the native and hosted outputs"
                ),
                "{position}: {failure:?}"
            );
        }
    });
}

#[test]
fn a_changed_opening_fails() {
    content_blind(|| {
        let case = Case::random(MULTI[0], 42);
        let root = planned(MULTI[0]);
        let proved = prove_case(&case, root);
        let length = proved.wire.opening.len();
        let mut verified = 0;
        for position in (0..8).map(|part| part * length / 8) {
            let mut wire = proved.wire.clone();
            wire.opening[position] ^= 1;
            match tampered(&case, root, &wire) {
                Failure::Open(AuxError::Whir(_)) => verified += 1,
                Failure::Open(AuxError::Opening) => {}
                failure => panic!("{position}: {failure:?}"),
            }
        }
        assert!(verified > 0);
    });
}

#[test]
fn the_session_follows_the_plan() {
    let one = Case::random(ONE_LEVEL, 50);
    let mut wire = prove_case(&one, None).wire;
    wire.commitment = Some(vec![0; 64]);
    assert!(matches!(
        tampered(&one, None, &wire),
        Failure::Commit(AuxError::Presence)
    ));

    let case = Case::random(MULTI[0], 51);
    let levels = levels(MULTI[0]);
    let root = planned(MULTI[0]);
    let proved = prove_case(&case, root);
    let mut wire = proved.wire.clone();
    wire.commitment = None;
    assert!(matches!(
        tampered(&case, root, &wire),
        Failure::Commit(AuxError::Presence)
    ));
    let slower = AuxRoot::at_rate(&levels, 6).unwrap();
    let wire = prove_case(&case, slower).wire;
    assert!(matches!(
        tampered(&case, root, &wire),
        Failure::Commit(AuxError::Parameters { .. })
    ));

    let source = AuxSource::new(&levels, root.as_ref()).unwrap();
    let mut transcript = recorded_fixture(SESSION);
    let committed =
        auxiliary::commit_session(source, proved.wire.commitment.as_deref(), &mut transcript)
            .unwrap()
            .unwrap();
    let input_claim = BitClaim {
        terms: proved.claims[0]
            .terms
            .iter()
            .map(|term| {
                let mut term = term.clone();
                term.table = 0;
                term
            })
            .collect(),
        ..proved.claims[0].clone()
    };
    assert!(matches!(
        AuxMember::draw(
            committed.source(),
            &[AuxiliaryEndpoint {
                terms: input_claim.terms,
                value: input_claim.value
            }],
            &proved.wire.endpoint,
            &mut transcript
        ),
        Err(AuxError::Term)
    ));
}
