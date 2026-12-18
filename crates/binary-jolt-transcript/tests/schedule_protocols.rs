#![cfg(all(feature = "schedule", feature = "test-utils"))]
#![expect(
    clippy::unwrap_used,
    reason = "tests assert successful transcript operations"
)]

use binary_jolt_keccak::{
    prove_with_backend, BackendError, BackendProofError, LayerChallenge, OutputClaim,
    PermutationStatement, ProverBackend, RoundEvaluations, Shape, WRAPPER_LABEL,
};
use binary_jolt_keccak_gkr::GKR_DOMAIN;
use binary_jolt_transcript::{
    inspect_prover_lane,
    schedule::{
        replay, run_host, run_host_transcript, Channel, Error, Failure, FieldPredicate,
        FieldSource, Mismatch, Op, OpSink, ProducerInputs, RoundEncoding, RoundForm, RoundMessage,
        Schedule, ValueRange, Values,
    },
    LaneKeccak,
};
use binary_jolt_verifier::{
    commitment::squeeze_bytes,
    transcript::Digest256,
    whir::{
        challenge::{draw_element, draw_positions},
        fold::RoundRecord,
        params::{Level, LevelKind, Queries},
    },
};
use jolt_field::{Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_transcript::{KeepChallenges, ProverState, ScriptedTranscript, Transcript};

type Tape = ScriptedTranscript<ProverState<LaneKeccak>, F128, KeepChallenges>;

fn tape() -> Tape {
    ScriptedTranscript::scripted_by(ProverState::new(&[0x43; 32].into(), &47u64), KeepChallenges)
}

fn range(start: u32, len: u32) -> ValueRange {
    ValueRange { start, len }
}

fn public_fields(start: u32, len: u32) -> Op {
    Op::Absorb {
        channel: Channel::Public,
        values: range(start, len),
        source: FieldSource::Slots,
    }
}

fn prefix_product(point: F128) -> F128 {
    F128::from_raw(7) + F128::from_raw(11) * point
}

const PRODUCT_POINT: u32 = 89;

struct FirstRound {
    coordinate: F128,
    coefficients: [F128; 3],
}

#[derive(Debug)]
enum Stop {
    AfterRound(F128),
    Unexpected,
}

impl ProverBackend for FirstRound {
    type Error = Stop;

    fn shape(&self) -> Shape {
        Shape::new(9, 12).unwrap()
    }

    fn middle_words(&mut self, _: &[F128]) -> Result<Vec<F128>, Stop> {
        Ok(vec![F128::zero(); 1 << self.shape().slot_log()])
    }

    fn products(&mut self, _: usize, point: &[F128], _: &[F128]) -> Result<[F128; 47], Stop> {
        assert_eq!(point.first(), Some(&self.coordinate));
        let mut coefficients = [F128::zero(); 47];
        coefficients[0] = F128::from_raw(7);
        coefficients[1] = F128::from_raw(11);
        Ok(coefficients)
    }

    fn prepare_layer(&mut self, _: usize, challenge: LayerChallenge) -> Result<(), Stop> {
        let claim = prefix_product(challenge.value());
        let linear = F128::from_raw(13);
        let quadratic = F128::from_raw(17);
        let constant = claim + self.coordinate * (linear + quadratic);
        self.coefficients = [constant, linear, quadratic];
        Ok(())
    }

    fn round(&mut self, _: &[F128]) -> Result<RoundEvaluations, Stop> {
        let [constant, linear, quadratic] = self.coefficients;
        Ok(RoundEvaluations::Full([
            constant,
            quadratic,
            constant + linear + quadratic,
        ]))
    }

    fn bind(&mut self, challenge: F128) -> Result<(), Stop> {
        Err(Stop::AfterRound(challenge))
    }

    fn finish_layer(&mut self) -> Result<Vec<F128>, Stop> {
        Err(Stop::Unexpected)
    }

    fn fold_inputs(&mut self, _: &[F128]) -> Result<Vec<F128>, Stop> {
        Err(Stop::Unexpected)
    }
}

impl OpSink for FirstRound {
    fn round_message(
        &mut self,
        _: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let values = inputs.values;
        assert_eq!(values.read_field(4)?, self.coordinate);
        assert_eq!(
            values.read_field(PRODUCT_POINT + 1)?,
            prefix_product(values.read_field(PRODUCT_POINT)?)
        );
        let [constant, linear, quadratic] = self.coefficients;
        Ok(RoundMessage {
            compressed: vec![linear, quadratic],
            omitted: constant,
        })
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let values = inputs.values;
        Ok(prefix_product(values.read_field(PRODUCT_POINT)?))
    }
}

// keep: (d) the native wrapper's framing and first factored round retain their byte and challenge order.
// keep: (a) the host runner retains the caller's transcript hooks and returns the reduced claim.
#[test]
fn framed_round_matches_native_adapter() {
    let coordinate = F128::from_raw(19);
    let mut backend = FirstRound {
        coordinate,
        coefficients: [F128::zero(); 3],
    };
    let shape = backend.shape();
    let zeros = [F128::zero(); 25];
    let instance = vec![coordinate; shape.n_log()];
    let output = OutputClaim {
        instance: instance.clone(),
        lanes: zeros,
    };
    let statement = PermutationStatement::new(shape, output).unwrap();
    let mut direct = tape();
    let Err(BackendError::Backend(BackendProofError::Backend(Stop::AfterRound(last)))) =
        prove_with_backend(&mut direct, &statement, &mut backend)
    else {
        unreachable!("the fixture stops after the first equality round");
    };

    let product = [F128::from_raw(7), F128::from_raw(11)]
        .into_iter()
        .chain([F128::zero(); 45]);
    let fields = instance
        .into_iter()
        .chain(zeros)
        .chain([F128::from_raw(9), F128::from_raw(12)])
        .chain(product);
    let initial = Values::new(fields.map(Some).chain([None; 9]), vec![]);
    let mut builder = Schedule::builder(92, 0, 3);
    for op in [Op::AbsorbWord(1), Op::AbsorbBytes(WRAPPER_LABEL)]
        .into_iter()
        .chain((0..9).map(|slot| public_fields(slot, 1)))
        .chain([Op::AbsorbWord(1), Op::AbsorbBytes(GKR_DOMAIN)])
        .chain(
            [34, 35]
                .into_iter()
                .chain(9..34)
                .flat_map(|slot| [Op::AbsorbWord(2), public_fields(slot, 1)]),
        )
        .chain([
            Op::Grind { bits: 4, nonce: 0 },
            Op::Squeeze { into: range(83, 6) },
            Op::AbsorbWord(2),
            public_fields(9, 1),
        ])
        .chain((36..83).flat_map(|slot| [Op::AbsorbWord(2), public_fields(slot, 1)]))
        .chain([
            Op::Grind { bits: 6, nonce: 1 },
            Op::SqueezeFiltered {
                into: PRODUCT_POINT,
                predicate: FieldPredicate::OutsideSubfield64,
                max_draws: 4,
            },
            Op::InitClaim {
                from: PRODUCT_POINT + 1,
                source: FieldSource::Computed,
            },
            Op::AbsorbRound {
                round: 0,
                form: RoundForm::EqualityFactored { coordinate: 4 },
                encoding: RoundEncoding::PublicWords { prefix: 2 },
            },
            Op::Grind { bits: 2, nonce: 2 },
            Op::Squeeze {
                into: range(PRODUCT_POINT + 2, 1),
            },
        ])
    {
        builder.push(op).unwrap();
    }
    let schedule = builder.build(None).unwrap();
    let mut native = tape().into_inner();
    let run = run_host(&schedule, &mut native, &mut initial.clone(), &mut backend).unwrap();
    let mut host = ScriptedTranscript::scripted_by(tape(), KeepChallenges);
    let (records, host_claim) =
        run_host_transcript(&schedule, &mut host, &mut initial.clone(), &mut backend).unwrap();
    assert_eq!(records, run.records);
    assert_eq!(host.events(), direct.events());
    assert_eq!(
        inspect_prover_lane(host.inner().inner()),
        inspect_prover_lane(&native)
    );
    let mut replayed = tape();
    let reduced = replay(
        &schedule,
        &mut replayed,
        &mut initial.clone(),
        &run,
        &backend.coefficients[1..],
        |slot, inputs| {
            if slot != PRODUCT_POINT + 1 {
                return Err(Failure::Sink);
            }
            let product = inputs.values.read(range(36, 47))?;
            let point = inputs.values.read_field(PRODUCT_POINT)?;
            Ok(UnivariatePoly::new(product.to_vec()).evaluate(point))
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(reduced.point, [last]);
    assert_eq!(
        reduced.value,
        UnivariatePoly::new(backend.coefficients.to_vec()).evaluate(last)
    );
    assert_eq!(host_claim, Some(reduced));
    assert_transcript(&direct, &replayed);
}

fn assert_transcript(direct: &Tape, actual: &Tape) {
    assert_eq!(actual.events(), direct.events());
    assert_eq!(
        inspect_prover_lane(actual.inner()),
        inspect_prover_lane(direct.inner())
    );
}

const FOLD_CHALLENGES: ValueRange = ValueRange { start: 4, len: 2 };
const QUERY_START: u32 = 6;

fn root(challenges: &[F128]) -> [u8; 32] {
    let mut bytes = [0; 32];
    for (word, challenge) in bytes.as_chunks_mut::<16>().0.iter_mut().zip(challenges) {
        *word = challenge.to_raw().to_le_bytes();
    }
    bytes
}

struct Fold {
    record: RoundRecord,
    queries: ValueRange,
    gathered: Vec<usize>,
}

impl OpSink for Fold {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Err(Failure::Sink)
    }

    fn computed_field(&mut self, slot: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
        self.record
            .values()
            .get(slot as usize)
            .copied()
            .ok_or(Failure::Sink)
    }

    fn computed_digest(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<[u8; 32], Failure> {
        let values = inputs.values;
        Ok(root(values.read(FOLD_CHALLENGES)?))
    }

    fn compute(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<(), Failure> {
        let values = inputs.values;
        self.gathered = values
            .read(self.queries)?
            .iter()
            .map(|word| word.to_raw() as usize)
            .collect();
        self.gathered.sort_unstable();
        self.gathered.dedup();
        Ok(())
    }
}

fn opening_prefix(fold: RoundRecord, grind: u32, nonce: Option<u64>) -> (Tape, [u8; 32]) {
    let mut direct = tape();
    fold.append(&mut direct);
    let challenges = [
        draw_element(&mut direct).unwrap(),
        draw_element(&mut direct).unwrap(),
    ];
    let digest = root(&challenges);
    direct.append(&Digest256(digest));
    direct.check_public_grind(grind, nonce).unwrap();
    (direct, digest)
}

// keep: (d) WHIR uses the same affine record, public nonce check, query bytes, and gather positions.
// keep: (e) Replay rejects a missing or different root at its absorb.
#[test]
fn opening_query_words_match_canonical_draw() {
    let record = RoundRecord::Affine([3, 5, 7, 9].map(F128::from_raw));
    for (grind, count, bits) in [(0, 1, 0), (3, 4, 1), (3, 5, 13), (3, 33, 32)] {
        let queries = range(QUERY_START, count);
        let mut builder = Schedule::builder(QUERY_START + count, 1, 1);
        for op in [
            Op::Absorb {
                channel: Channel::Private,
                values: range(0, 4),
                source: FieldSource::Computed,
            },
            Op::Squeeze {
                into: FOLD_CHALLENGES,
            },
            Op::AbsorbDigest { digest: 0 },
            Op::Grind {
                bits: grind,
                nonce: 0,
            },
            Op::SqueezeIndices {
                count,
                bits,
                into: QUERY_START,
            },
            Op::Compute { task: 0 },
        ] {
            builder.push(op).unwrap();
        }
        let schedule = builder.build(None).unwrap();
        let mut native = tape().into_inner();
        let initial =
            Values::with_digest_slots(vec![None; (QUERY_START + count) as usize], vec![None]);
        let mut fold = Fold {
            record,
            queries,
            gathered: vec![],
        };
        let run = run_host(&schedule, &mut native, &mut initial.clone(), &mut fold).unwrap();
        let mut host = tape();
        let mut values = initial;
        let (records, claim) =
            run_host_transcript(&schedule, &mut host, &mut values, &mut fold).unwrap();
        assert_eq!(records, run.records);
        assert_eq!(claim, None);
        assert_eq!(
            inspect_prover_lane(host.inner()),
            inspect_prover_lane(&native)
        );
        let (mut direct, digest) = opening_prefix(record, grind, run.records.nonces[0]);
        let mut bytes = vec![0; count as usize * 4];
        squeeze_bytes(&mut direct, &mut bytes).unwrap();
        let mask = ((1u64 << bits) - 1) as u32;
        let expected: Vec<F128> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| F128::from_raw(u128::from(u32::from_le_bytes(*word) & mask)))
            .collect();
        assert_eq!(values.read(queries).unwrap(), expected);
        assert_eq!(values.read_digest(0).unwrap(), digest);
        assert_transcript(&direct, &host);
        assert_eq!(direct.draws().len(), 2 + count.div_ceil(4) as usize);

        let (mut canonical, _) = opening_prefix(record, grind, run.records.nonces[0]);
        let level = Level {
            kind: LevelKind::Johnson,
            k: 1,
            c: bits as usize,
            d: bits as usize,
            queries: Queries::Count(count),
            grind_bits: None,
            fold_grind_bits: vec![],
            next_batch_grind_bits: None,
            leaf_bytes: 32,
        };
        assert_eq!(
            fold.gathered,
            draw_positions(&mut canonical, &level).unwrap()
        );
        assert_transcript(&direct, &canonical);
        let mut replayed = tape();
        let initial = Values::new(vec![None; (QUERY_START + count) as usize], vec![digest]);
        let evaluate = |slot: u32, _: ProducerInputs<'_>| {
            record
                .values()
                .get(slot as usize)
                .copied()
                .ok_or(Failure::Sink)
        };
        assert_eq!(
            replay(
                &schedule,
                &mut replayed,
                &mut initial.clone(),
                &run,
                &[],
                evaluate
            ),
            Ok(None)
        );
        assert_transcript(&direct, &replayed);

        let mut changed = run.clone();
        changed.records.digests[0][0] ^= 1;
        let mut missing = run.clone();
        missing.records.digests.clear();
        let unset =
            Values::with_digest_slots(vec![None; (QUERY_START + count) as usize], vec![None]);
        for (receipt, mut values, kind) in [
            (&changed, initial.clone(), Failure::Digest),
            (&missing, initial, Failure::MissingRecord),
            (&run, unset, Failure::UnsetDigest(0)),
        ] {
            assert_eq!(
                replay(&schedule, &mut tape(), &mut values, receipt, &[], evaluate),
                Err(Mismatch(Error { op_index: 2, kind }))
            );
        }
    }
}
