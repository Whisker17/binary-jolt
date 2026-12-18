//! Spartan outer arithmetic: the equality-weighted residual
//! `eq(tau, x) (Az(x) Bz(x) + Cz(x))`, its row-equality prefix, message
//! assembly, and the dense cycle rounds over three backend tables.
//!
//! In characteristic two a low-first bind is `a + r (a + b)`; nothing here
//! halves or divides by two. A round message is `l(X) q(X)` with `l` the
//! current linear equality factor and `q` the quadratic residual sum, whose
//! constant and leading coefficients come from the pass and whose value at
//! one is recovered from the claim `l(0) q(0) + l(1) q(1)`.

use super::coefficients_from_nodes;
use super::engine::{CallAuthority, RoundBackend, RoundCall, TerminalCall};
use super::eq::{bind_eq, eq_round, split_eq};
use super::RoundError;
use crate::error::BinaryJoltKernelError;
use crate::par::CycleChunks;
use jolt_field::F128;
use jolt_poly::{gruen_mul_linear, gruen_recover_endpoint, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::SumcheckError;
use std::sync::atomic::{AtomicU64, Ordering};

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

/// Two banks of the three residual tables `[Az, Bz, Cz]`; a bind reads one
/// bank and writes the other.
pub type Banks<B> = [[<B as RoundBackend>::Field; 3]; 2];

/// Entry `j` describes the cycle domain after `j + 1` binds.
pub struct DenseChunks(pub(crate) Vec<CycleChunks>);

impl DenseChunks {
    /// Output entries per task for a round with `remaining` outputs, after
    /// `round` cycle binds, and equality blocks of `block` outputs.
    pub(crate) fn output_chunk(&self, round: usize, remaining: usize, block: usize) -> usize {
        if remaining <= 1 << 17 {
            block.max(1024).min(remaining)
        } else {
            self.0[round].chunk_len() * 2
        }
    }
}

static NEXT_MEMBER: AtomicU64 = AtomicU64::new(1);

/// The identity of one member construction, issued once by the round engine
/// as it constructs the member and named by the authority of every engine call
/// of that member. Opaque: no value can be made outside this crate, so a
/// backend that bound a member's identity at construction recognises that
/// member's requests and refuses every other's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemberId(u64);

impl MemberId {
    /// A fresh identity, or [`RoundError::IdentitiesExhausted`] once the
    /// counter would wrap.
    pub(crate) fn issue() -> Result<Self, RoundError> {
        NEXT_MEMBER
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map(Self)
            .map_err(|_| RoundError::IdentitiesExhausted)
    }
}

/// The operations an engine call of kind `K` may request.
pub(crate) trait Permitted<K> {}

impl Permitted<RoundCall> for DenseRound<'_> {}

impl Permitted<TerminalCall> for TerminalBind {}

impl<K> CallAuthority<'_, K> {
    /// The call's one backend request, of `operation` at the member's whole
    /// low-first point.
    pub(crate) fn request<O: Permitted<K>>(
        self,
        point: &[F128],
        operation: O,
    ) -> OuterRequest<'_, O> {
        OuterRequest {
            member: self.member(),
            point,
            operation,
        }
    }
}

/// The member's authority over one backend call, with every argument of that
/// call: made only from the authority the round engine lends one engine call
/// of the member, which it consumes, and lent to that one backend call. It
/// names the member and its whole low-first point, and `operation` carries the
/// call's local round, challenge, recipe and equality state as the member
/// computed them, so a backend derives its launch from the request alone and
/// no argument reaches it beside one. It cannot be made, cloned or kept
/// outside this crate; each hook takes the request of its own operation.
///
/// ```compile_fail,E0451
/// use binary_jolt_kernels::round::outer::{MemberId, OuterRequest, TerminalBind};
///
/// fn forge(member: MemberId, point: &[jolt_field::F128]) -> OuterRequest<'_, TerminalBind> {
///     OuterRequest {
///         member,
///         point,
///         operation: TerminalBind { challenge: point[0] },
///     }
/// }
/// ```
pub struct OuterRequest<'a, O> {
    member: MemberId,
    point: &'a [F128],
    operation: O,
}

impl<'a, O> OuterRequest<'a, O> {
    pub fn member(&self) -> MemberId {
        self.member
    }

    /// The member's whole low-first point, row coordinates first.
    pub fn point(&self) -> &'a [F128] {
        self.point
    }

    pub fn operation(&self) -> &O {
        &self.operation
    }

    pub fn into_operation(self) -> O {
        self.operation
    }
}

/// A dense cycle round: `round` cycle variables were bound before this one;
/// `eq` is the member's cycle equality after binding `challenge`, whose current
/// linear factor decides whether `q(1)` is summed (exactly when its value at
/// one is zero). `chunks` are the member's CPU task sizes.
pub struct DenseRound<'a> {
    pub round: usize,
    pub eq: &'a GruenSplitEqPolynomial<F128>,
    pub challenge: F128,
    pub chunks: &'a DenseChunks,
}

impl DenseRound<'_> {
    /// Whether the round sums `q(1)`.
    pub fn at_one(&self) -> bool {
        at_one(self.eq)
    }
}

/// The final bind, at the member's last challenge.
pub struct TerminalBind {
    pub challenge: F128,
}

/// Whether a round under `eq` sums `q(1)`: its linear factor vanishes at one,
/// so the message cannot recover `q(1)` from the claim. A finished `eq` has no
/// such round; the message for it fails at [`eq_round`].
pub(crate) fn at_one(eq: &GruenSplitEqPolynomial<F128>) -> bool {
    eq.round()
        .is_some_and(|round| round.linear_evals().1 == ZERO)
}

/// The dense cycle rounds of a backend. Pairs `(2i, 2i + 1)` of a table hold
/// the two values of the variable bound next.
pub trait OuterDense: RoundBackend {
    /// Owned numerical scratch and state retained beside the dense banks.
    type CycleState;
    /// Binds bank 0 at the request's challenge into bank 1 and swaps the
    /// banks, then returns the equality-weighted `q(0)`, leading coefficient of
    /// `q`, and `q(1)` when the request's equality vanishes at one (zero
    /// otherwise) over the bound pairs.
    fn bind_reduce(
        context: &Self::Context,
        state: &mut Self::CycleState,
        banks: &mut Banks<Self>,
        request: &OuterRequest<'_, DenseRound<'_>>,
    ) -> Result<[F128; 3], Self::Error>;

    /// Binds bank 0's three two-entry tables at the request's challenge and
    /// consumes the dense banks and numerical scratch at their final use.
    fn bind_terminal(
        context: &Self::Context,
        state: Self::CycleState,
        banks: Banks<Self>,
        request: &OuterRequest<'_, TerminalBind>,
    ) -> Result<[F128; 3], Self::Error>;
}

pub(crate) fn backend_error<E>(error: E) -> SumcheckError<F128>
where
    E: std::error::Error + Send + Sync + 'static,
{
    SumcheckError::backend(error)
}

/// The round message `l q`, where the pass supplied `q(0)` and `q`'s leading
/// coefficient. `q(1)` is recovered from `claim` through `l(1)`'s inverse;
/// only when `l(1) = 0` is it read from `q_one`, and checked against `claim`.
pub(crate) fn message(
    round: usize,
    linear: (F128, F128),
    q_zero: F128,
    leading: F128,
    claim: F128,
    q_one: impl FnOnce() -> Result<F128, SumcheckError<F128>>,
) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
    let fallback = if linear.1 == ZERO { q_one()? } else { ZERO };
    let one = gruen_recover_endpoint(linear.0 * q_zero, linear.1, claim, || fallback).map_err(
        |actual| SumcheckError::RoundCheckFailed {
            round,
            expected: claim,
            actual,
        },
    )?;
    let coefficients = coefficients_from_nodes(2, q_zero, leading, one, &[])
        .map_err(BinaryJoltKernelError::from)?;
    Ok(gruen_mul_linear(linear, &coefficients))
}

/// The equality factor of the bound row coordinates, `prod eq(tau_i, r_i)`.
pub(crate) struct RowPrefix {
    tau: Vec<F128>,
    rows: usize,
    sigma: F128,
}

impl RowPrefix {
    /// `tau` is low-first, rows first; one cycle coordinate is required.
    pub(crate) fn new(tau: &[F128], rows: usize) -> Result<Self, RoundError> {
        let _ = split_eq(&tau[rows..], None)?;
        Ok(Self {
            tau: tau.to_vec(),
            rows,
            sigma: ONE,
        })
    }

    pub(crate) fn tau(&self) -> &[F128] {
        &self.tau
    }

    /// Binds row coordinate `round - 1`; later rounds bind cycle coordinates
    /// in [`OuterCycles`].
    pub(crate) fn bind(&mut self, round: usize, challenge: F128) {
        if (1..=self.rows).contains(&round) {
            self.sigma *= ONE + self.tau[round - 1] + challenge;
        }
    }

    /// The linear factor of row round `round < rows`.
    pub(crate) fn linear(&self, round: usize) -> (F128, F128) {
        (
            self.sigma * (ONE + self.tau[round]),
            self.sigma * self.tau[round],
        )
    }

    /// The cycle equality after every row bind, scaled by the row factor.
    pub(crate) fn cycle_eq(&self) -> Result<GruenSplitEqPolynomial<F128>, RoundError> {
        split_eq(&self.tau[self.rows..], Some(self.sigma))
    }
}

/// The dense cycle rounds after a member's first cycle round.
pub(crate) struct OuterCycles<B: OuterDense> {
    banks: Banks<B>,
    state: B::CycleState,
    eq: GruenSplitEqPolynomial<F128>,
}

impl<B: OuterDense> OuterCycles<B> {
    /// `eq` must have bound nothing yet: the member's first cycle round used
    /// its first linear factor while binding the last row variable.
    pub(crate) fn new(
        banks: Banks<B>,
        state: B::CycleState,
        eq: GruenSplitEqPolynomial<F128>,
    ) -> Self {
        Self { banks, state, eq }
    }

    /// Binds cycle variable `cycle_round - 1` and proves global `round` of the
    /// member at `point`, under the round call's `authority`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the engine's authority, round, claim and challenge beside the member's point and chunks"
    )]
    pub(crate) fn round(
        &mut self,
        context: &B::Context,
        authority: CallAuthority<'_, RoundCall>,
        point: &[F128],
        round: usize,
        cycle_round: usize,
        challenge: F128,
        claim: F128,
        chunks: &DenseChunks,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        bind_eq(&mut self.eq, challenge)?;
        let linear = eq_round(&self.eq)?.linear_evals();
        let request = authority.request(
            point,
            DenseRound {
                round: cycle_round,
                eq: &self.eq,
                challenge,
                chunks,
            },
        );
        let sums = B::bind_reduce(context, &mut self.state, &mut self.banks, &request)
            .map_err(backend_error)?;
        message(round, linear, sums[0], sums[1], claim, || Ok(sums[2]))
    }

    pub(crate) fn finish(
        self,
        context: &B::Context,
        authority: CallAuthority<'_, TerminalCall>,
        point: &[F128],
        challenge: F128,
    ) -> Result<[F128; 3], SumcheckError<F128>> {
        let request = authority.request(point, TerminalBind { challenge });
        B::bind_terminal(context, self.state, self.banks, &request).map_err(backend_error)
    }
}
