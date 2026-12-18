//! The prover of the BitZ integer PIOP: the zerocheck over the
//! record slots and the bit query that reduces its terminal claims to one
//! [`LogicalBitQuery`]. It follows the schedule of
//! [`binary_jolt_verifier::bitz::piop::verify`] step for step.

#[cfg(feature = "test-utils")]
mod bigint_input;
#[cfg(feature = "test-utils")]
pub use bigint_input::prove_bigint;
#[cfg(feature = "test-utils")]
mod kernels;
mod ops;
mod query;
#[cfg(test)]
mod tests;
pub(crate) mod witness;
mod zerocheck;

#[cfg(feature = "test-utils")]
pub use kernels::{BoundTables, Kernels};
pub use witness::{logical_words, BigintRows, Witness};

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{LeasePool, ProofPrime, Residue};
use binary_jolt_kernels::fold::DenseFoldError;
use binary_jolt_kernels::packed::PackedError;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::bitz::piop::{
    batched_claim, block_weights, draw_bits, IntegerLayout, LayoutError, LogicalBitQuery,
    OuterChallenges, PiopError, PiopProof, SumcheckWire, INNER_DEGREE, OUTER_DEGREE,
};
use binary_jolt_verifier::transcript::{absorb, Integers128};
use jolt_poly::{Point, UnivariatePoly};
use jolt_sumcheck::{
    prove_single_with, PaddingError, ProveRounds, ProverRoundChannel, SingleFormat, SingleInstance,
    SingleReduction, SumcheckError,
};
use jolt_transcript::{FieldTranscript, PrivateChannel, ProverTranscript};
use thiserror::Error;

use crate::bitz::witness::PackedLogical;
use ops::{extend_eq, fold};
use query::BitQuery;
use witness::BlockWitness;
use zerocheck::Zerocheck;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ProverError {
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error("the layout does not match the witness's record counts")]
    Shape,
    #[error("{0:?} has more views than the prover packs")]
    TooManyViews(MOpcode),
    #[error("a left or right form of {0:?} can reach 2^126")]
    WideForm(MOpcode),
    #[error(transparent)]
    Piop(#[from] PiopError),
    #[error("the transcript rejected a grind or a draw")]
    Transcript,
    #[error("the sumcheck driver rejected the prover rounds")]
    Sumcheck,
    #[error(transparent)]
    Padding(#[from] PaddingError),
    #[error(transparent)]
    Fold(#[from] DenseFoldError),
    #[error(transparent)]
    Packed(#[from] PackedError),
}

impl<'q> From<SumcheckError<Residue<'q>>> for ProverError {
    fn from(_: SumcheckError<Residue<'q>>) -> Self {
        Self::Sumcheck
    }
}

/// A PIOP proof and the query it leaves for the recursive BitZ prover.
#[derive(Clone, Debug)]
pub struct Proved<'q> {
    pub proof: PiopProof,
    pub query: LogicalBitQuery<'q>,
}

/// Proves that every record of `witness` satisfies its class, on `pool`.
///
/// The transcript must already bind q (the `spartan.integer-prime` step). A
/// record that violates its class still yields a proof, which
/// [`binary_jolt_verifier::bitz::piop::verify`] rejects.
pub fn prove<'q, T>(
    fq: &ProofPrime<'q>,
    pool: &LeasePool<'q>,
    layout: &IntegerLayout,
    witness: &Witness,
    transcript: &mut T,
) -> Result<Proved<'q>, ProverError>
where
    T: FieldTranscript<Residue<'q>> + ProverTranscript + Send,
{
    let logical = PackedLogical::new(layout, witness).map_err(|_| ProverError::Shape)?;
    prove_packed(fq, pool, &logical, transcript, None)
}

pub(crate) fn prove_packed<'q, T>(
    fq: &ProofPrime<'q>,
    pool: &LeasePool<'q>,
    logical: &PackedLogical,
    transcript: &mut T,
    output: Option<&mut Output>,
) -> Result<Proved<'q>, ProverError>
where
    T: FieldTranscript<Residue<'q>> + ProverTranscript + Send,
{
    let worker = tracing::info_span!("bitz.piop.worker");
    pool.install(|| {
        let _entered = worker.enter();
        prove_leased(fq, logical.layout(), logical, transcript, output)
    })
}

fn prove_leased<'q, T>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    logical: &PackedLogical,
    transcript: &mut T,
    output: Option<&mut Output>,
) -> Result<Proved<'q>, ProverError>
where
    T: FieldTranscript<Residue<'q>> + ProverTranscript,
{
    prove_phases(
        fq,
        layout,
        false,
        PiopTranscript {
            inner: transcript,
            outer_search: None,
            inner_search: None,
            output,
        },
        |challenges, transcript| {
            let blocks = BlockWitness::all(fq, layout, logical)?;
            let mut kernel = if layout.is_bigint() {
                Zerocheck::new_bigint(*fq, &blocks, logical, challenges)?
            } else {
                Zerocheck::new(*fq, &blocks, challenges)
            };
            prove_outer(
                fq,
                layout,
                challenges,
                &mut kernel,
                transcript,
                |kernel, _| Ok(kernel.claims()),
            )
        },
        |rho, lambdas, input_claim, transcript| {
            let mut kernel = BitQuery::new(*fq, layout, logical, rho, lambdas)?;
            prove_inner(fq, layout, input_claim, &mut kernel, transcript, |kernel| {
                Ok(kernel.value())
            })
        },
    )
}

/// Terminal data and wire of the integer zerocheck.
pub struct OuterResult<'q> {
    pub wire: SumcheckWire,
    pub point: Vec<Residue<'q>>,
    pub claims: Vec<Residue<'q>>,
}

/// Terminal query and wire of the logical-bit sumcheck.
pub struct InnerResult<'q> {
    pub wire: SumcheckWire,
    pub query: LogicalBitQuery<'q>,
}

type NonceSearch<'a, T, E> = &'a (dyn Fn(&T, u32) -> Result<u64, E> + Sync);

/// The native transcript used between backend-provided sumchecks.
pub struct PiopTranscript<'a, T, E> {
    inner: &'a mut T,
    output: Option<&'a mut Output>,
    outer_search: Option<NonceSearch<'a, T, E>>,
    inner_search: Option<NonceSearch<'a, T, E>>,
}

impl<'a, T: ProverTranscript, E: From<ProverError>> PiopTranscript<'a, T, E> {
    pub fn new(inner: &'a mut T) -> Self {
        Self {
            inner,
            outer_search: None,
            inner_search: None,
            output: None,
        }
    }

    pub fn with_output(mut self, output: &'a mut Output) -> Self {
        self.output = Some(output);
        self
    }

    fn values(&mut self, label: &'static str, values: &[u128]) {
        if let Some(out) = self.output.as_deref_mut() {
            for value in values {
                out.append(label, "residue", &value.to_le_bytes());
            }
        }
    }

    fn send_nonce(&mut self, nonce: Option<u64>) {
        if let (Some(out), Some(value)) = (self.output.as_deref_mut(), nonce) {
            out.append("integer.piop", "nonce", &value.to_le_bytes());
        }
    }

    /// Supply the least passing nonce for the nonzero outer draw. The live
    /// transcript checks and absorbs it before drawing the zerocheck challenges.
    pub fn with_outer_search(mut self, search: NonceSearch<'a, T, E>) -> Self {
        self.outer_search = Some(search);
        self
    }

    /// Supply the least passing nonce for the nonzero inner draw. The live
    /// transcript checks and absorbs it before drawing the batching challenges.
    pub fn with_inner_search(mut self, search: NonceSearch<'a, T, E>) -> Self {
        self.inner_search = Some(search);
        self
    }

    /// Borrow the transcript and the current wire together for device replay.
    pub fn parts(&mut self) -> (&mut T, Option<&mut Output>) {
        (self.inner, self.output.as_deref_mut())
    }

    pub fn inner(&mut self) -> &mut T {
        self.inner
    }

    #[track_caller]
    fn grind_with(
        &mut self,
        bits: u32,
        search: Option<NonceSearch<'a, T, E>>,
    ) -> Result<Option<u64>, E> {
        let Some(search) = search.filter(|_| bits != 0) else {
            return self.grind(bits);
        };
        let nonce = Some(search(self.inner, bits)?);
        self.inner
            .check_submitted_public_grind(bits, nonce)
            .map_err(|_| ProverError::Transcript)?;
        self.send_nonce(nonce);
        Ok(nonce)
    }

    #[track_caller]
    fn grind_outer(&mut self, bits: u32) -> Result<Option<u64>, E> {
        self.grind_with(bits, self.outer_search)
    }

    #[track_caller]
    fn grind_inner(&mut self, bits: u32) -> Result<Option<u64>, E> {
        self.grind_with(bits, self.inner_search)
    }

    #[track_caller]
    fn grind(&mut self, bits: u32) -> Result<Option<u64>, E> {
        let nonce = self
            .inner
            .public_grind(bits)
            .map_err(|_| ProverError::Transcript)?;
        self.send_nonce(nonce);
        Ok(nonce)
    }
}

/// Proves the two integer sumchecks using backend-provided round runs. Set
/// `backend_absorbs_terminals` when each run absorbs its terminal packet.
pub fn prove_phases<'q, T, E>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    backend_absorbs_terminals: bool,
    mut transcript: PiopTranscript<'_, T, E>,
    outer: impl FnOnce(
        &OuterChallenges<'q>,
        &mut PiopTranscript<'_, T, E>,
    ) -> Result<OuterResult<'q>, E>,
    inner: impl FnOnce(
        &[Residue<'q>],
        &[Residue<'q>],
        Residue<'q>,
        &mut PiopTranscript<'_, T, E>,
    ) -> Result<InnerResult<'q>, E>,
) -> Result<Proved<'q>, E>
where
    T: FieldTranscript<Residue<'q>> + ProverTranscript,
    E: From<ProverError>,
{
    let claim_count = 3 * layout.equation_slots();
    let zerocheck_span =
        tracing::info_span!("bitz.zerocheck", variables = layout.log_slots()).entered();
    let outer_bits = draw_bits::<T>(layout.outer_draw_loss()).map_err(ProverError::from)?;
    let outer_nonce = tracing::info_span!("bitz.grind_outer", bits = outer_bits)
        .in_scope(|| transcript.grind_outer(outer_bits))?;
    let draw = transcript
        .inner
        .challenge_vector(layout.log_slots() + layout.equation_slots() - 1)
        .map_err(|_| ProverError::Transcript)?;
    let challenges = OuterChallenges::new(fq, draw, layout.log_slots());
    let OuterResult {
        wire: outer,
        point: rho,
        claims,
    } = outer(&challenges, &mut transcript)?;
    let claims_wire: Vec<u128> = claims.iter().map(|&claim| fq.to_canonical(claim)).collect();
    let claims_payload = Integers128::new(&claims_wire, claim_count)
        .map_err(|_| ProverError::from(PiopError::ClaimCount))?;
    if !backend_absorbs_terminals {
        transcript.values("integer.piop.claims", &claims_wire);
        absorb(transcript.inner, &claims_payload);
    }
    drop(zerocheck_span);

    let _query_span =
        tracing::info_span!("bitz.bit_query", variables = layout.log_bits()).entered();
    let inner_bits = draw_bits::<T>(1).map_err(ProverError::from)?;
    let inner_nonce = tracing::info_span!("bitz.grind_inner", bits = inner_bits)
        .in_scope(|| transcript.grind_inner(inner_bits))?;
    let lambdas = transcript
        .inner
        .challenge_vector(claim_count)
        .map_err(|_| ProverError::Transcript)?;
    let input_claim = batched_claim(
        fq,
        layout,
        &block_weights(fq, layout, &rho),
        &lambdas,
        &claims,
    );
    let InnerResult { wire: inner, query } = inner(&rho, &lambdas, input_claim, &mut transcript)?;
    let value_wire = fq.to_canonical(query.value);
    if !backend_absorbs_terminals {
        transcript.values("integer.piop.value", &[value_wire]);
        absorb(
            transcript.inner,
            &Integers128::new(&[value_wire], 1)
                .map_err(|_| ProverError::from(PiopError::ClaimCount))?,
        );
    }

    Ok(Proved {
        proof: PiopProof {
            outer_nonce,
            outer,
            claims: claims_wire,
            inner_nonce,
            inner,
            value: value_wire,
        },
        query,
    })
}

fn prove_outer<'q, T, K, E>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    challenges: &OuterChallenges<'q>,
    kernel: &mut K,
    transcript: &mut PiopTranscript<'_, T, E>,
    finish: impl FnOnce(&K, Residue<'q>) -> Result<Vec<Residue<'q>>, E>,
) -> Result<OuterResult<'q>, E>
where
    T: FieldTranscript<Residue<'q>> + ProverTranscript,
    E: From<ProverError> + From<SumcheckError<Residue<'q>>>,
    K: QuadraticRounds<'q, E>,
{
    let (wire, reduction) = match layout.zerocheck_rounds() {
        Some(rounds) => sumcheck(
            fq,
            kernel,
            &SingleInstance {
                input_claim: fq.zero(),
                rounds,
                degree: OUTER_DEGREE,
                format: SingleFormat::EqFactored {
                    equality_point: Point::low_to_high(challenges.tau.clone()),
                },
            },
            transcript,
        )?,
        None => (
            SumcheckWire::default(),
            SingleReduction {
                challenges: Vec::new(),
                output_claim: fq.zero(),
            },
        ),
    };
    Ok(OuterResult {
        wire,
        point: reduction.challenges,
        claims: finish(kernel, reduction.output_claim)?,
    })
}

fn prove_inner<'q, T, K, E>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    input_claim: Residue<'q>,
    kernel: &mut K,
    transcript: &mut PiopTranscript<'_, T, E>,
    finish: impl FnOnce(&K) -> Result<Residue<'q>, E>,
) -> Result<InnerResult<'q>, E>
where
    T: FieldTranscript<Residue<'q>> + ProverTranscript,
    E: From<ProverError> + From<SumcheckError<Residue<'q>>>,
    K: QuadraticRounds<'q, E>,
{
    let (wire, reduction) = sumcheck(
        fq,
        kernel,
        &SingleInstance {
            input_claim,
            rounds: layout.log_bits(),
            degree: INNER_DEGREE,
            format: SingleFormat::Compressed,
        },
        transcript,
    )?;
    Ok(InnerResult {
        wire,
        query: LogicalBitQuery {
            point: reduction.challenges,
            value: finish(kernel)?,
        },
    })
}

/// A quadratic kernel, bound one variable at a time by the shared driver.
trait QuadraticRounds<'q, E = ProverError> {
    fn coefficients(&mut self, round: usize, claim: Residue<'q>) -> Result<[Residue<'q>; 3], E>;
    fn bind(&mut self, r: Residue<'q>) -> Result<(), E>;

    /// Binds the previous challenge and returns the next round's coefficients.
    fn bind_and_coefficients(
        &mut self,
        r: Residue<'q>,
        round: usize,
        claim: Residue<'q>,
    ) -> Result<[Residue<'q>; 3], E> {
        self.bind(r)?;
        self.coefficients(round, claim)
    }
}

struct QuadraticProver<'a, R> {
    kernel: &'a mut R,
    rounds: usize,
}

impl<'q, R: QuadraticRounds<'q, E>, E> ProveRounds<Residue<'q>, E> for QuadraticProver<'_, R> {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<Residue<'q>>,
        round: usize,
        previous_claim: Residue<'q>,
    ) -> Result<UnivariatePoly<Residue<'q>>, E> {
        let coefficients = match bind {
            Some(challenge) => {
                self.kernel
                    .bind_and_coefficients(challenge, round, previous_claim)?
            }
            None => self.kernel.coefficients(round, previous_claim)?,
        };
        Ok(UnivariatePoly::new(coefficients.to_vec()))
    }

    fn finish_rounds(&mut self, bind: Residue<'q>) -> Result<(), E> {
        self.kernel.bind(bind)
    }
}

fn sumcheck<'q, T, E>(
    fq: &ProofPrime<'q>,
    rounds: &mut impl QuadraticRounds<'q, E>,
    instance: &SingleInstance<Residue<'q>>,
    transcript: &mut PiopTranscript<'_, T, E>,
) -> Result<(SumcheckWire, SingleReduction<Residue<'q>>), E>
where
    T: FieldTranscript<Residue<'q>> + ProverTranscript,
    E: From<ProverError> + From<SumcheckError<Residue<'q>>>,
{
    let mut kernel = QuadraticProver {
        kernel: rounds,
        rounds: instance.rounds,
    };
    let mut channel = RoundChannel {
        fq,
        transcript,
        wire: SumcheckWire::default(),
    };
    let reduction = prove_single_with(&mut kernel, instance, &mut channel)?;
    Ok((channel.wire, reduction))
}

struct RoundChannel<'a, 'b, 'q, T, E> {
    fq: &'a ProofPrime<'q>,
    transcript: &'a mut PiopTranscript<'b, T, E>,
    wire: SumcheckWire,
}

impl<'q, T, E> ProverRoundChannel<Residue<'q>> for RoundChannel<'_, '_, 'q, T, E>
where
    T: FieldTranscript<Residue<'q>> + ProverTranscript,
    E: From<ProverError> + From<SumcheckError<Residue<'q>>>,
{
    type Error = E;

    fn bind_input_claim(&mut self, claim: &Residue<'q>) -> Result<(), E> {
        binary_jolt_verifier::transcript::bind_derived_clear_hook(self.transcript.inner, claim);
        Ok(())
    }

    fn send_round(&mut self, _: usize, wire: &[Residue<'q>]) -> Result<(), E> {
        let &[a, b] = wire else {
            return Err(ProverError::Shape.into());
        };
        let pair = [self.fq.to_canonical(a), self.fq.to_canonical(b)];
        self.transcript.values("integer.piop.round", &pair);
        self.transcript.inner.append_private(wire);
        self.wire.rounds.push(pair);
        Ok(())
    }

    fn round_challenge(&mut self, _: usize, degree: usize) -> Result<Residue<'q>, E> {
        let bits = draw_bits::<T>(degree).map_err(ProverError::from)?;
        if let Some(nonce) = self.transcript.grind(bits)? {
            self.wire.pow_nonces.push(nonce);
        }
        Ok(self
            .transcript
            .inner
            .challenge()
            .map_err(|_| ProverError::Transcript)?)
    }
}

/// Points sorted by index, paired by their index's high bits:
/// `(index >> 1, the point at the even index, the one at the odd index)`.
fn pairs<P>(points: &[(u64, P)]) -> impl Iterator<Item = (u64, Option<&P>, Option<&P>)> {
    let mut iter = points.iter().peekable();
    std::iter::from_fn(move || {
        let (index, point) = iter.next()?;
        if index & 1 == 1 {
            return Some((index >> 1, None, Some(point)));
        }
        let odd = iter.next_if(|(next, _)| *next == index + 1);
        Some((index >> 1, Some(point), odd.map(|(_, point)| point)))
    })
}

// keep: (d) the backend nonce must advance the live transcript exactly once and pass its check.
#[cfg(test)]
#[test]
fn outer_search_preserves_the_native_draw() -> Result<(), ProverError> {
    use binary_jolt_transcript::LaneKeccak;
    use binary_jolt_verifier::transcript::PreparedTranscript;
    use jolt_transcript::prover_transcript;

    let fresh = || prover_transcript::<LaneKeccak>(&[1; 32], &7u64);
    let mut native = fresh();
    let nonce = native
        .public_grind(8)
        .map_err(|_| ProverError::Transcript)?
        .ok_or(ProverError::Transcript)?;
    let mut actual = fresh();
    let search = |_: &_, bits| {
        if bits == 8 {
            Ok(nonce)
        } else {
            Err(ProverError::Shape)
        }
    };
    let mut tape = PiopTranscript::new(&mut actual).with_outer_search(&search);
    assert_eq!(tape.grind_outer(0)?, None);
    assert_eq!(tape.grind_outer(8)?, Some(nonce));
    assert_eq!(
        actual.prepare_pow().map_err(|_| ProverError::Transcript)?,
        native.prepare_pow().map_err(|_| ProverError::Transcript)?
    );
    let mut invalid = fresh();
    let mut tape =
        PiopTranscript::<_, ProverError>::new(&mut invalid).with_outer_search(&|_, _| Ok(u64::MAX));
    assert_eq!(tape.grind_outer(8), Err(ProverError::Transcript));
    let mut invalid_inner = fresh();
    let mut tape = PiopTranscript::<_, ProverError>::new(&mut invalid_inner)
        .with_inner_search(&|_, _| Ok(u64::MAX));
    assert_eq!(tape.grind_inner(0)?, None);
    assert_eq!(tape.grind_inner(8), Err(ProverError::Transcript));
    Ok(())
}

// keep: (d) inner search hook must yield byte-identical proof and transcript state to CPU grinding.
#[cfg(test)]
#[test]
fn inner_search_matches_cpu_proof_bytes() -> Result<(), ProverError> {
    use binary_jolt_integer::Modulus;
    use binary_jolt_transcript::LaneKeccak;
    use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
    use jolt_transcript::prover_transcript;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mut witness = Witness::default();
    witness.records[MOpcode::MUL as usize] =
        vec![MOpcode::MUL.encode(17, 23), MOpcode::MUL.encode(29, 31)];
    let layout = IntegerLayout::new(&witness.counts())?;
    let logical = PackedLogical::new(&layout, &witness).map_err(|_| ProverError::Shape)?;
    let fresh = || prover_transcript::<LaneKeccak>(&[3; 32], &11u64);
    Modulus::new((1u128 << 118) - 5)
        .map_err(|_| ProverError::Shape)?
        .with_lease(|fq| -> Result<(), ProverError> {
            let mut cpu_t = fresh();
            let mut cpu_out = Output::default();
            let cpu = prove_leased(&fq, &layout, &logical, &mut cpu_t, Some(&mut cpu_out))?;

            let outer_hits = AtomicUsize::new(0);
            let inner_hits = AtomicUsize::new(0);
            let search_pow = |counter: &AtomicUsize, state: &BinaryJoltTranscript, bits| {
                let _ = counter.fetch_add(1, Ordering::Relaxed);
                state
                    .prepare_pow()
                    .map_err(|_| ProverError::Transcript)?
                    .search(bits)
                    .map_err(|_| ProverError::Transcript)?
                    .ok_or(ProverError::Transcript)
            };
            let outer_search =
                |state: &BinaryJoltTranscript, bits| search_pow(&outer_hits, state, bits);
            let inner_search =
                |state: &BinaryJoltTranscript, bits| search_pow(&inner_hits, state, bits);
            let mut gpu_t = fresh();
            let mut gpu_out = Output::default();
            let tape = PiopTranscript::new(&mut gpu_t)
                .with_output(&mut gpu_out)
                .with_outer_search(&outer_search)
                .with_inner_search(&inner_search);
            let gpu = prove_phases(
                &fq,
                &layout,
                false,
                tape,
                |challenges, transcript| {
                    let blocks = BlockWitness::all(&fq, &layout, &logical)?;
                    let mut kernel = Zerocheck::new(fq, &blocks, challenges);
                    prove_outer(&fq, &layout, challenges, &mut kernel, transcript, |k, _| {
                        Ok(k.claims())
                    })
                },
                |rho, lambdas, input_claim, transcript| {
                    let mut kernel = BitQuery::new(fq, &layout, &logical, rho, lambdas)?;
                    prove_inner(&fq, &layout, input_claim, &mut kernel, transcript, |k| {
                        Ok(k.value())
                    })
                },
            )?;
            assert_eq!(outer_hits.load(Ordering::Relaxed), 1);
            assert_eq!(inner_hits.load(Ordering::Relaxed), 1);
            assert_eq!(gpu.proof, cpu.proof);
            assert_eq!(gpu_out.into_bytes(), cpu_out.into_bytes());
            assert_eq!(
                gpu_t.prepare_pow().map_err(|_| ProverError::Transcript)?,
                cpu_t.prepare_pow().map_err(|_| ProverError::Transcript)?
            );
            Ok(())
        })
        .map_err(|_| ProverError::Shape)?
}
