use crate::device::ExpandedTrace;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_pcs::backend::PcsExecutionError;
use binary_jolt_prover::bitz::piop::{
    self, InnerResult, OuterResult, PiopTranscript, Proved, ProverError,
};
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_transcript::schedule::{
    BatchClaim, Channel, EndState, FieldSource, Op, Output, RoundEncoding, RoundForm, RoundMessage,
    RunRecords, Schedule, ValueRange, Values,
};
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::bitz::leaves::PieceClass;
use binary_jolt_verifier::bitz::piop::{
    block_weights, coefficient_at, draw_bits, IntegerLayout, LogicalBitQuery, PiopError,
    SumcheckWire, INNER_DEGREE, OUTER_DEGREE,
};
use binary_jolt_verifier::transcript::{bind_derived_clear_hook, BinaryJoltTranscript};
use jolt_field::F128;
use jolt_poly::{eval_round_wire, WireFormat};
use thiserror::Error;

use crate::bitz::compact::folded::{
    FoldedZerocheckLayout, RecordMetadata, ZerocheckError, ZerocheckProducer,
};
use crate::bitz::compact::{CompactLayout, FoldedRecordLayout, Geometry, RecordError};
use crate::bitz::query::folded::{FoldedQueryLayout, QueryError, QueryProducer};
use crate::bitz::query::QueryGeometry;
use crate::device::schedule::{Producer, ScheduleError, SchedulePlan, TailMode};
use crate::device::whir::FoldedWhirError;
use crate::device::{DeviceTable, TableId, BITZ_FRONT};
use crate::device::{ProofContext, Shape};

pub(crate) use crate::bitz::compact::FoldedRecords as BitzPiopRecords;

#[derive(Debug, Error)]
pub(crate) enum BitzPiopError {
    #[error("the BitZ round receipt disagrees with its phase")]
    Receipt,
    #[error(transparent)]
    Records(#[from] RecordError),
    #[error(transparent)]
    Zerocheck(#[from] ZerocheckError),
    #[error(transparent)]
    Query(#[from] QueryError),
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Grind(#[from] PcsExecutionError<FoldedWhirError>),
    #[error(transparent)]
    Prove(#[from] ProverError),
    #[error(transparent)]
    Piop(#[from] PiopError),
}

#[derive(Debug)]
pub(crate) struct BitzPiopLayout {
    layout: IntegerLayout,
    pub(super) records: FoldedRecordLayout,
    phases: Phases,
}

#[derive(Debug)]
enum Phases {
    Placed(TableId<F128>, usize),
    Control(Box<Control>),
}

#[derive(Debug)]
struct Control {
    zerocheck: FoldedZerocheckLayout,
    query: FoldedQueryLayout,
    outer: Phase,
    inner: Phase,
}

impl BitzPiopLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        layout: &IntegerLayout,
    ) -> Result<Self, BitzPiopError> {
        let records = FoldedRecordLayout::declare(shape, layout)?;
        let zerocheck = FoldedZerocheckLayout::declare(shape, layout, &records)?;
        Self::finish_declaration(shape, layout, records, zerocheck)
    }

    pub(super) fn declare_placed(
        shape: &mut Shape,
        metadata: &RecordMetadata,
        split_pieces: usize,
    ) -> Result<Self, BitzPiopError> {
        let layout = metadata.layout();
        let records = FoldedRecordLayout::declare_placed(shape, metadata, split_pieces)?;
        // Only claims and challenges survive the transition between Fq phases.
        let outer = Geometry::workspace_bytes(
            layout,
            metadata.compact(),
            metadata.initial_words(),
            metadata.bank_words(),
        )
        .map_err(RecordError::from)?;
        let inner = QueryGeometry::workspace_bytes(layout, metadata.compact())
            .map_err(RecordError::from)?;
        let words =
            usize::try_from(outer.max(inner).div_ceil(16)).map_err(|_| BitzPiopError::Receipt)?;
        let arena = shape
            .table(words, BITZ_FRONT..=BITZ_FRONT)
            .map_err(RecordError::from)?;
        Ok(Self {
            layout: layout.clone(),
            records,
            phases: Phases::Placed(arena, words),
        })
    }

    pub(super) fn bind(&self, ctx: &ProofContext) -> Result<DeviceTable<F128>, BitzPiopError> {
        let Phases::Placed(id, len) = &self.phases else {
            return Err(BitzPiopError::Receipt);
        };
        ctx.reserve(*id, *len)
            .map_err(RecordError::from)
            .map_err(Into::into)
    }

    fn finish_declaration(
        shape: &mut Shape,
        layout: &IntegerLayout,
        records: FoldedRecordLayout,
        zerocheck: FoldedZerocheckLayout,
    ) -> Result<Self, BitzPiopError> {
        let query = FoldedQueryLayout::declare(shape, layout, &records.compact)?;
        let outer = Phase::declare(shape, true, layout.log_slots(), layout.equation_slots() * 3)?;
        let inner = Phase::declare(shape, false, layout.log_bits(), 1)?;
        Ok(Self {
            layout: layout.clone(),
            records,
            phases: Phases::Control(Box::new(Control {
                zerocheck,
                query,
                outer,
                inner,
            })),
        })
    }

    pub(crate) fn compact(&self) -> &CompactLayout {
        &self.records.compact
    }

    pub(crate) fn stage(
        &self,
        ctx: &ProofContext,
        fq: &ProofPrime<'_>,
        witness: &BinaryJoltWitness,
        placement: &RecordPlacement,
        expanded: Option<&ExpandedTrace>,
    ) -> Result<BitzPiopRecords, BitzPiopError> {
        Ok(self.records.stage(ctx, fq, placement, witness, expanded)?)
    }

    pub(crate) fn splits(
        &self,
        records: &BitzPiopRecords,
        jobs: &[(PieceClass, &Omega)],
    ) -> Result<Vec<F128>, BitzPiopError> {
        Ok(self.records.splits(records, jobs)?)
    }

    pub(crate) fn prove<'q>(
        &self,
        fq: &ProofPrime<'q>,
        records: &BitzPiopRecords,
        transcript: PiopTranscript<'_, BinaryJoltTranscript, BitzPiopError>,
    ) -> Result<Proved<'q>, BitzPiopError> {
        let Phases::Control(control) = &self.phases else {
            return Err(BitzPiopError::Receipt);
        };
        let ctx = &records.payload.ctx;
        let layout = &self.layout;
        piop::prove_phases(
            fq,
            layout,
            true,
            transcript,
            |challenges, transcript| {
                let kernel =
                    control
                        .zerocheck
                        .stage(ctx, fq, records, &self.records, challenges)?;
                let producer = ZerocheckProducer(&kernel, kernel.tables());
                let reduction = control.outer.run(
                    ctx,
                    fq,
                    transcript.parts(),
                    &producer,
                    fq.zero(),
                    &challenges.tau,
                )?;
                challenges.check_residual(
                    fq,
                    layout.equation_slots(),
                    &reduction.terminals,
                    reduction.claim,
                )?;
                Ok(OuterResult {
                    wire: reduction.wire,
                    point: reduction.point,
                    claims: reduction.terminals,
                })
            },
            |rho, lambdas, claim, transcript| {
                let kernel = control.query.stage(ctx, fq, records, rho, lambdas, claim)?;
                let producer = QueryProducer(&kernel, kernel.tables());
                let reduction =
                    control
                        .inner
                        .run(ctx, fq, transcript.parts(), &producer, claim, &[])?;
                let [value] = reduction.terminals.as_slice() else {
                    return Err(BitzPiopError::Receipt);
                };
                let weights = block_weights(fq, layout, rho);
                let weight = coefficient_at(fq, layout, &weights, rho, lambdas, &reduction.point);
                if reduction.claim != fq.mul(weight, *value) {
                    return Err(PiopError::InnerCheck.into());
                }
                Ok(InnerResult {
                    wire: reduction.wire,
                    query: LogicalBitQuery {
                        point: reduction.point,
                        value: *value,
                    },
                })
            },
        )
    }
}

#[derive(Debug)]
struct Phase {
    template: SchedulePlan,
    outer: bool,
    rounds: u32,
    terminals: u32,
}

struct Reduction<'q> {
    wire: SumcheckWire,
    point: Vec<Residue<'q>>,
    claim: Residue<'q>,
    terminals: Vec<Residue<'q>>,
}

impl Phase {
    fn declare(
        shape: &mut Shape,
        outer: bool,
        rounds: usize,
        terminals: usize,
    ) -> Result<Self, BitzPiopError> {
        let rounds = u32::try_from(rounds).map_err(|_| BitzPiopError::Receipt)?;
        let terminals = u32::try_from(terminals).map_err(|_| BitzPiopError::Receipt)?;
        let template =
            SchedulePlan::declare_fq(shape, phase_schedule(outer, rounds, terminals, 1)?)?;
        Ok(Self {
            template,
            outer,
            rounds,
            terminals,
        })
    }

    fn run<'q>(
        &self,
        ctx: &ProofContext,
        fq: &ProofPrime<'q>,
        (transcript, output): (&mut BinaryJoltTranscript, Option<&mut Output>),
        producer: &impl Producer,
        input: Residue<'q>,
        tau: &[Residue<'q>],
    ) -> Result<Reduction<'q>, BitzPiopError> {
        let degree = if self.outer {
            OUTER_DEGREE
        } else {
            INNER_DEGREE
        };
        let bits = draw_bits::<BinaryJoltTranscript>(degree)?;
        let schedule = phase_schedule(self.outer, self.rounds, self.terminals, bits)?;
        let plan = self.template.bind_fq(schedule, *fq.modulus())?;
        let prepared = plan.prepare(ctx)?;
        bind_derived_clear_hook(transcript, &input);
        let start = EndState::capture(transcript).map_err(|_| BitzPiopError::Receipt)?;
        let mut slots = vec![None; phase_slots(self.rounds, self.terminals) as usize];
        slots[0] = Some(raw(fq, input));
        slots[1] = Some(raw(fq, fq.one()));
        let values = Values::new(slots, Vec::new());
        let run = prepared.run(&start, &values, producer, TailMode::Graph)?;
        let records = &run.records;
        if records.rounds.len() != self.rounds as usize
            || records.squeezed.len() != self.rounds as usize
            || records.nonces.len() != self.rounds as usize
            || records.computed.len() != self.terminals as usize
        {
            return Err(BitzPiopError::Receipt);
        }
        let mut checked = RunRecords {
            computed: records.computed.clone(),
            ..RunRecords::default()
        };
        let mut rounds = Vec::with_capacity(records.rounds.len());
        let decode = |word: F128| {
            fq.from_canonical(word.to_raw())
                .map_err(|_| BitzPiopError::Receipt)
        };
        let point = records
            .squeezed
            .iter()
            .copied()
            .map(decode)
            .collect::<Result<Vec<_>, _>>()?;
        let terminals = records
            .computed
            .iter()
            .copied()
            .map(decode)
            .collect::<Result<Vec<_>, _>>()?;
        let mut claim = input;
        for (i, (round, &r)) in records.rounds.iter().zip(&point).enumerate() {
            let &[a, b] = round.compressed.as_slice() else {
                return Err(BitzPiopError::Receipt);
            };
            let coefficients = [decode(a)?, decode(b)?];
            let format = match tau.get(i) {
                Some(&tau) => WireFormat::EqFactored { tau },
                None if !self.outer => WireFormat::Compressed,
                None => return Err(BitzPiopError::Receipt),
            };
            let omitted = match format {
                WireFormat::EqFactored { .. } => {
                    eval_round_wire(format, &coefficients, claim, fq.zero())
                }
                WireFormat::Compressed => fq.sub(
                    fq.sub(
                        eval_round_wire(format, &coefficients, claim, fq.one()),
                        coefficients[0],
                    ),
                    coefficients[1],
                ),
            };
            claim = eval_round_wire(format, &coefficients, claim, r);
            checked.rounds.push(RoundMessage {
                compressed: vec![a, b],
                omitted: raw(fq, omitted),
            });
            rounds.push([a.to_raw(), b.to_raw()]);
        }
        plan.replay_fq(transcript, fq, &values, &checked, &run, output)?;
        Ok(Reduction {
            wire: SumcheckWire {
                rounds,
                pow_nonces: records.nonces.iter().flatten().copied().collect(),
            },
            point,
            claim,
            terminals,
        })
    }
}

fn raw<'q>(fq: &ProofPrime<'q>, residue: Residue<'q>) -> F128 {
    F128::from_raw(fq.to_canonical(residue))
}

fn phase_slots(rounds: u32, terminals: u32) -> u32 {
    2 + rounds.max(terminals)
}

fn phase_schedule(
    outer: bool,
    rounds: u32,
    terminals: u32,
    bits: u32,
) -> Result<Schedule, BitzPiopError> {
    let mut builder = Schedule::builder(phase_slots(rounds, terminals), 0, rounds);
    let invalid = |_| BitzPiopError::Receipt;
    let claim = ValueRange { start: 0, len: 1 };
    for round in 0..rounds {
        let form = if outer {
            RoundForm::EqualityFactored {
                coordinate: 2 + round,
            }
        } else {
            RoundForm::Plain {
                degree: INNER_DEGREE,
            }
        };
        builder
            .push(Op::AbsorbRound {
                round,
                form,
                encoding: RoundEncoding::Private,
            })
            .map_err(invalid)?;
        builder
            .push(Op::Grind { bits, nonce: round })
            .map_err(invalid)?;
        builder
            .push(Op::Squeeze {
                into: ValueRange { start: 1, len: 1 },
            })
            .map_err(invalid)?;
    }
    builder
        .push(Op::Absorb {
            channel: Channel::Public,
            values: ValueRange {
                start: 2,
                len: terminals,
            },
            source: FieldSource::Computed,
        })
        .map_err(invalid)?;
    let input = BatchClaim {
        inputs: claim,
        coefficients: ValueRange { start: 1, len: 1 },
    };
    builder
        .build((rounds != 0).then_some(input))
        .map_err(invalid)
}

use super::BitzError;
use crate::prime_word::PrimeWord;
use binary_jolt_integer::{MAX_SAMPLE_ATTEMPTS, SMALL_PRIMES};
use binary_jolt_transcript::LANE_RATE_BYTES;
use binary_jolt_verifier::bitz::plan::{
    BitzPlan, BitzVersion, FqSites, PrimeSource, BUDGETED_PRIME_RAW_DRAWS, MAX_PRIME_CANDIDATES,
};
use binary_jolt_verifier::grinding::{GrindBits, MAX_GRINDING_BITS};

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Price {
    start: PrimeWord,
    bits: [u32; 4],
}

#[repr(C)]
pub(in crate::backend) struct PrimeParameters {
    low: PrimeWord,
    high: PrimeWord,
    bases: u32,
    candidates: u32,
    draws: u32,
    attempts: u32,
    prices: [Price; 13],
    nonce_limit: u64,
    max_bits: u32,
    rate: u32,
    primes: [u32; SMALL_PRIMES.len()],
    projection: u32,
    price_count: u32,
    products: [u32; 129],
}

impl PrimeParameters {
    pub(super) fn new(plan: &BitzPlan) -> Result<Self, BitzError> {
        let schedule = &plan.schedule;
        if !schedule
            .prime
            .admissible(schedule.sites)
            .map_err(super::device_error)?
        {
            return Err(BitzError::Shape);
        }
        Self::lower(schedule.prime, schedule.sites)
    }

    fn lower(source: PrimeSource, sites: FqSites) -> Result<Self, BitzError> {
        let (low, high, projection) = match source {
            PrimeSource::Fixed { q0, .. } => (q0, q0, 0),
            PrimeSource::Sampled {
                low,
                high,
                projection_grind,
                ..
            } => (low, high, projection_grind),
        };
        // Sampled intervals span at most three bits, with four priced sites.
        let mut prices = [Price::default(); 13];
        let starts = source
            .price_interval_starts(sites)
            .map_err(super::device_error)?;
        if starts.is_empty() || starts.len() > prices.len() {
            return Err(BitzError::Shape);
        }
        for (price, &q) in prices.iter_mut().zip(&starts) {
            let grind = source.fq_grind(sites, q).map_err(super::device_error)?;
            price.start = PrimeWord::new(q);
            price.bits = sites
                .priced(grind)
                .map(|(_, n, g)| if n == 0 { 0 } else { u32::from(g) });
        }
        Ok(Self {
            low: PrimeWord::new(low),
            high: PrimeWord::new(high),
            bases: BitzVersion::XBIGINT.sampler.mr_bases,
            candidates: MAX_PRIME_CANDIDATES,
            draws: BUDGETED_PRIME_RAW_DRAWS,
            attempts: MAX_SAMPLE_ATTEMPTS,
            prices,
            nonce_limit: const { GrindBits::new(MAX_GRINDING_BITS).unwrap().nonce_bound() },
            max_bits: MAX_GRINDING_BITS,
            rate: LANE_RATE_BYTES as u32,
            primes: SMALL_PRIMES,
            projection: u32::from(projection),
            price_count: starts.len() as u32,
            products: std::array::from_fn(|bits| {
                binary_jolt_verifier::bitz::prime::strong_test_products(bits as u32)
            }),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidentFault {
    InvalidCycle,
    SparseStale,
    SparseOrder,
    BadPlan,
    Work,
    RawDraws,
    Candidates,
    Range,
    NonceOutOfRange,
    Transcript,
    Stale,
    Order,
    Residual,
    RetryExhausted,
    GrindFailed,
    SearchFailed,
    SingleAttempt,
    Geometry,
    ForestStale,
    ForestOrder,
    Root,
    Leaf,
    Receipt,
    Unknown(u32),
}

pub(in crate::backend) fn resident_fault(code: u32) -> BitzError {
    BitzError::Resident(match code {
        0x1 => ResidentFault::InvalidCycle,
        0x2 => ResidentFault::SparseStale,
        0x3 => ResidentFault::SparseOrder,
        0x10001 => ResidentFault::BadPlan,
        0x10002 => ResidentFault::Work,
        0x10003 => ResidentFault::RawDraws,
        0x10004 => ResidentFault::Candidates,
        0x10005 => ResidentFault::Range,
        0x10006 => ResidentFault::NonceOutOfRange,
        0x10007 => ResidentFault::Transcript,
        0x10008 => ResidentFault::Stale,
        0x10009 => ResidentFault::Order,
        0x1000a => ResidentFault::Residual,
        0x1000b => ResidentFault::RetryExhausted,
        0x1000c => ResidentFault::GrindFailed,
        0x1000d => ResidentFault::SearchFailed,
        0x1000e => ResidentFault::SingleAttempt,
        0x20001 => ResidentFault::Geometry,
        0x20002 => ResidentFault::ForestStale,
        0x20003 => ResidentFault::ForestOrder,
        0x20004 => ResidentFault::Root,
        0x20005 => ResidentFault::Leaf,
        0x20006 => ResidentFault::Receipt,
        other => ResidentFault::Unknown(other),
    })
}

#[cfg(all(test, feature = "test-utils"))]
mod tests {
    use super::{
        BitzVersion, FqSites, GrindBits, PrimeParameters as Plan, PrimeSource,
        BUDGETED_PRIME_RAW_DRAWS, SMALL_PRIMES,
    };
    use crate::prime_word::{PrimeConstants, PrimeWord};
    use binary_jolt_integer::Modulus;
    use keccak::Keccak;
    use std::error::Error;

    #[expect(
        unsafe_code,
        reason = "the host fixture shares the device sampler and Fq wire recipes"
    )]
    unsafe extern "C" {
        fn binary_jolt_bitz_trial_host(
            plan: *const Plan,
            draws: *const PrimeWord,
            length: u32,
            params: *const [u64; 8],
            p: *mut PrimeConstants,
            receipt: *mut [u64; 11],
        ) -> u32;
        fn binary_jolt_bitz_round_host(
            p: *const PrimeConstants,
            tau: PrimeWord,
            stats: *const [PrimeWord; 2],
            wire: *mut [PrimeWord; 3],
        ) -> u32;
    }

    // keep: (d) retry restores the public cursor and the selected prime determines the exact Fq wires.
    #[test]
    #[expect(
        unsafe_code,
        reason = "the host calls synchronously borrow the sized arrays"
    )]
    fn sampled_prime_retry_and_fq_wires() -> Result<(), Box<dyn Error>> {
        const WORK: u64 = 0x10002;
        use super::{resident_fault, BitzError, ResidentFault};
        assert!(matches!(
            resident_fault(WORK as u32),
            BitzError::Resident(ResidentFault::Work)
        ));
        assert!(matches!(
            resident_fault(0x20002),
            BitzError::Resident(ResidentFault::ForestStale)
        ));
        const RAW_DRAWS: u64 = 0x10003;
        const RETRY_EXHAUSTED: u32 = 0x1000b;
        const SINGLE_ATTEMPT: u32 = 0x1000e;
        let passes = |seed, nonce| {
            let mut state = [0; 25];
            state[1] = nonce;
            state[24] = seed;
            Keccak::new().with_f1600(|permute| permute(&mut state));
            state[0] & 1 == 0
        };
        let seed = (0..256u64)
            .find(|&seed| passes(seed, 255))
            .ok_or("need a passing last nonce")?;
        let mut hits = Vec::new();
        let mut first = 0;
        let mut queries = 0;
        for nonce in 0..256u64 {
            if passes(seed, nonce) {
                queries += ((nonce + 1 - first).div_ceil(8) * 8).min(256 - first);
                hits.push((nonce, queries));
                first = nonce + 1;
            }
        }
        let &(accepted, searched) = hits.get(1).ok_or("need two passing nonces")?;
        let exhausted = queries + (256 - first);
        let weights = BitzVersion::XBIGINT.weights;
        let scale = weights.trial_division.den * weights.fq.den * weights.perm.den;
        let budget = 20_000 * scale;
        let sieve = weights.trial_division.num
            * (scale / weights.trial_division.den)
            * SMALL_PRIMES.len() as u64;
        let product = weights.fq.num * (scale / weights.fq.den);
        let permutation = weights.perm.num * (scale / weights.perm.den);
        for log in [107, 127] {
            let high = 1u128 << log;
            let low = high / 2;
            let q = high - 1;
            let source = PrimeSource::Sampled {
                r_max: 128 - log,
                eighths: 4,
                low,
                high,
                projection_grind: 1,
            };
            let sites = FqSites::for_geometry(5, 12, false);
            let expected = source.fq_grind(sites, q)?;
            let bound = GrindBits::new(u32::from(expected.inner))
                .ok_or("missing grind")?
                .nonce_bound();
            let mut plan = Plan::lower(source, sites)?;
            let mut draws = vec![PrimeWord::new(0); plan.bases as usize + 3];
            // The first candidate has a factor of three. The first base needs a second draw.
            draws[0] = PrimeWord::new((high - 5 - low) / 2);
            draws[1] = PrimeWord::new((q - low) / 2);
            draws[2] = PrimeWord::new(q);
            let modulus = Modulus::new(q)?;
            let constants = PrimeConstants::new(&modulus);
            let mut p = PrimeConstants::new(&Modulus::new((1 << 65) - 1)?);
            let mut receipt = [u64::MAX; 11];
            let mut params = [budget, sieve, product, permutation, accepted, 1, 0, seed];
            let run = |plan: &Plan,
                       params: &[u64; 8],
                       p: &mut PrimeConstants,
                       receipt: &mut [u64; 11]| {
                // SAFETY: all four arrays live through the call, with the exact draw count.
                unsafe {
                    binary_jolt_bitz_trial_host(
                        plan,
                        draws.as_ptr(),
                        draws.len() as u32,
                        params,
                        p,
                        receipt,
                    )
                }
            };
            assert_eq!(run(&plan, &params, &mut p, &mut receipt), 0);
            let products = u64::from(plan.bases)
                * u64::from(binary_jolt_verifier::bitz::prime::strong_test_products(
                    log.into(),
                ));
            let permutations = (8 + 16 * draws.len() as u64).div_ceil(128);
            let spent = 2 * sieve + product * products + permutation * permutations;
            assert_eq!(
                receipt,
                [
                    accepted,
                    draws.len() as u64,
                    u64::from(expected.joint),
                    u64::from(expected.outer),
                    u64::from(expected.lambda),
                    bound,
                    searched + 2,
                    1,
                    budget - spent,
                    q as u64,
                    0,
                ]
            );
            assert_eq!(
                (p.q, p.r, p.r2, p.neg_q_inv),
                (constants.q, constants.r, constants.r2, constants.neg_q_inv)
            );
            let passes = hits.len() as u64;
            params[4] = 255;
            assert_eq!(run(&plan, &params, &mut p, &mut receipt), 0);
            assert_eq!(receipt[0], 255);
            assert_eq!(
                &receipt[6..],
                &[exhausted + passes, passes - 1, budget - spent, q as u64, 0]
            );
            plan.draws = 1;
            assert_eq!(run(&plan, &params, &mut p, &mut receipt), RETRY_EXHAUSTED);
            assert_eq!(&receipt[6..], &[exhausted + passes, passes, budget, 0, 0]);
            plan.draws = BUDGETED_PRIME_RAW_DRAWS;
            params[0] = 0;
            assert_eq!(run(&plan, &params, &mut p, &mut receipt), RETRY_EXHAUSTED);
            assert_eq!(&receipt[6..], &[exhausted, passes, 0, 0, 0]);
            params[4] = 0;
            params[5] = 0;
            plan.projection = 0;
            assert_eq!(run(&plan, &params, &mut p, &mut receipt), SINGLE_ATTEMPT);
            assert_eq!(&receipt[6..], &[0, 0, 0, 0, WORK]);
            params[0] = budget;
            plan.draws = 1;
            assert_eq!(run(&plan, &params, &mut p, &mut receipt), SINGLE_ATTEMPT);
            assert_eq!(&receipt[6..], &[0, 0, budget, 0, RAW_DRAWS]);
            plan.draws = BUDGETED_PRIME_RAW_DRAWS;
            assert_eq!(run(&plan, &params, &mut p, &mut receipt), 0);
            assert_eq!(&receipt[6..], &[0, 0, budget - spent, q as u64, 0]);
            params[0] = 0;
            params[6] = 1;
            plan.low = PrimeWord::new(q);
            plan.high = plan.low;
            assert_eq!(run(&plan, &params, &mut p, &mut receipt), 0);
            assert_eq!(&receipt[6..], &[0, 0, 0, q as u64, 0]);
            modulus.with_proof_prime(|fq| {
                for tau in [0, 1, 7, q - 1] {
                    let stats = [13, 5].map(PrimeWord::new);
                    let mut wire = [PrimeWord::default(); 3];
                    // SAFETY: the fixture reads two statistics and writes three wire fields.
                    let status = unsafe {
                        binary_jolt_bitz_round_host(
                            &raw const p,
                            PrimeWord::new(tau),
                            &raw const stats,
                            &raw mut wire,
                        )
                    };
                    assert_eq!(status, 0);
                    let t = fq.reduce_u128(tau);
                    let v = fq.reduce_u128(13);
                    let (a, b) = if tau == 0 {
                        (fq.zero(), v)
                    } else {
                        (v, fq.mul(fq.mul(fq.sub(t, fq.one()), v), fq.inverse(t)?))
                    };
                    let linear = fq.sub(fq.sub(b, a), fq.reduce_u128(5));
                    assert_eq!(
                        wire.map(PrimeWord::value),
                        [fq.to_canonical(linear), 5, fq.to_canonical(a)]
                    );
                }
                Ok::<_, Box<dyn Error>>(())
            })?;
        }
        Ok(())
    }
}
