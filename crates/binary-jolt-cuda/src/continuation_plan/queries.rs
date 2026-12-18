use binary_jolt_pcs::{ntt::Encoder, open::open_schedule};
use binary_jolt_transcript::{
    schedule::{
        run_host_segment, Failure, Op, OpSink, ProducerInputs, Reduction, RoundMessage, RunRecords,
        Values,
    },
    ScriptedLaneInspection,
};
use binary_jolt_verifier::{
    commitment::BitsGeometry,
    transcript::{recorded_fixture, BinaryJoltTranscript},
    whir::{
        challenge::{draw_positions, project_positions, ClaimCoefficients},
        code::{encode_by_definition, DomainTable},
        error::{WhirError, WhirPart},
        merkle::Leaves,
        params::{Level, Queries, Schedule},
    },
};
use jolt_field::{Zero, F128};
use jolt_transcript::{FieldTranscript, Script, ScriptedTranscript};

struct QueryPositions(Vec<usize>);

impl QueryPositions {
    fn from_draw(level: &Level, words: &[u32]) -> Result<Self, WhirError> {
        let expected = match level.queries {
            Queries::All => 0,
            Queries::Count(0) => return Err(WhirError::InvalidSchedule { level: 0 }),
            Queries::Count(n) => n as usize,
        };
        if words.len() != expected {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected,
                actual: words.len(),
            });
        }
        project_positions(level, words.iter().copied()).map(Self)
    }
}

struct Collision(bool);

impl Script<F128> for Collision {
    const UNPRICED: bool = false;

    fn draw(&mut self, values: &mut [F128]) {
        if self.0 {
            values[0] = F128::from_raw(0x0000_0005_0000_0007_0000_0002_0000_0007);
            self.0 = false;
        }
    }
}

type Tape = ScriptedTranscript<BinaryJoltTranscript, F128, Collision>;

struct QueriesOnly;

impl OpSink for QueriesOnly {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Err(Failure::Sink)
    }
}

fn plan_queries(schedule: &Schedule, tape: &mut Tape) -> Result<QueryPositions, WhirError> {
    let program = open_schedule(schedule)?;
    let (slots, digests, _) = program.slot_counts();
    let mut values =
        Values::with_digest_slots(vec![None; slots as usize], vec![None; digests as usize]);
    let mut records = RunRecords::default();
    let mut draws = Vec::new();
    for (i, op) in program.ops().iter().enumerate() {
        if let Op::SqueezeIndices { count, bits, .. } = *op {
            assert_eq!(bits, u32::BITS);
            draws.push(count * 4);
            run_host_segment(
                &program,
                i..i + 1,
                tape,
                &mut values,
                &mut QueriesOnly,
                (&mut Reduction::default(), &mut records),
                None,
            )
            .map_err(|_| WhirError::Transcript)?;
        }
    }
    let words: Vec<_> = records.squeezed.iter().map(|x| x.to_raw() as u32).collect();
    let level = &schedule.levels()[0];
    match level.queries {
        Queries::Count(_) => {
            assert_eq!(draws, [12]);
            assert_eq!(words, [7, 2, 7]);
            assert!(QueryPositions::from_draw(level, &[7, 2]).is_err());
        }
        Queries::All => assert!(draws.is_empty() && words.is_empty()),
    }
    QueryPositions::from_draw(level, &words)
}

// keep: (c) A repeated query consumes the full draw but advances no extra power or leaf.
#[test]
fn whir_query_order_preserves_induced_claim() -> Result<(), WhirError> {
    let cpu = recorded_fixture(b"c1");
    let values = [1, 2, 3, 4].map(F128::from_raw);
    for (queries, expected) in [
        (Queries::All, (0..8).collect::<Vec<_>>()),
        (Queries::Count(3), vec![2, 7]),
    ] {
        let schedule = Schedule::from_levels(
            BitsGeometry { log_rows: 2 },
            &[(1, 2, 3, queries, None), (1, 1, 3, Queries::All, None)],
        )?;
        let level = &schedule.levels()[0];
        let tape = || Tape::scripted_by(cpu.inner_at(0), Collision(queries != Queries::All));
        let (mut planned, mut oracle) = (tape(), tape());
        let QueryPositions(positions) = plan_queries(&schedule, &mut planned)?;
        assert_eq!(positions, draw_positions(&mut oracle, level)?);
        assert_eq!(positions, expected);
        assert_eq!(planned.events(), oracle.events());
        assert_eq!(planned.state(), oracle.state());
        let lambda = planned.challenge()?;
        assert_eq!(lambda, oracle.challenge()?);
        let mut powers = ClaimCoefficients::new(lambda);
        let weighted: Vec<_> = positions
            .into_iter()
            .map(|p| (p, powers.next_query()))
            .collect();
        if queries != Queries::All {
            assert_eq!(weighted, [(2, lambda), (7, lambda * lambda)]);
        }
        let width = level.leaf_bytes / 8;
        let lanes = weighted
            .iter()
            .flat_map(|&(p, _)| std::iter::repeat_n(p as u64, width))
            .collect();
        let leaves = Leaves::new(lanes, width).ok_or(WhirError::InvalidSchedule { level: 0 })?;
        assert_eq!(leaves.len(), expected.len());
        assert!(leaves
            .iter()
            .map(|leaf| leaf[0] as usize)
            .eq(expected.iter().copied()));
        let domain = DomainTable::new(level.c, level.d)?;
        let encoder = Encoder::new(&domain, level.c, level.d, 1)?;
        let mut weights = vec![F128::zero(); encoder.code_positions()];
        for (position, coefficient) in weighted {
            weights[position] = coefficient;
        }
        let induced: F128 = encoder
            .transpose(&mut weights)?
            .iter()
            .zip(&values)
            .map(|(&w, &v)| w * v)
            .sum();
        let direct = encode_by_definition(&values, level.c, level.d, 1)?;
        assert_eq!(
            induced,
            expected
                .iter()
                .rev()
                .fold(F128::zero(), |acc, &x| (acc + direct[x]) * lambda)
        );
    }
    Ok(())
}
