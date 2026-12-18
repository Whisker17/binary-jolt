//! One round lifecycle for every binary sum-check member migrated onto it.
//!
//! [`RoundEngine`] alone owns the round index, the final bind and the
//! terminal values; a [`Member`] owns its arithmetic, phase state and the
//! storage of its backend, and sees only checked steps.

use super::outer::MemberId;
use super::{RoundError, RoundScopeError};
use crate::residency::Residency;
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use std::marker::PhantomData;

/// A backend's storage: the [`Residency`] context and primitive buffers, and
/// its own table of field elements. The CPU table is `Vec<F128>`; a device
/// backend encodes `F128` explicitly instead of exposing a host slice.
pub trait RoundBackend: Residency {
    type Field: Send + Sync + 'static;

    /// Runs one engine call of a member on `context`: the engine's refusal of
    /// it, the member's backend requests and its host message checks, ending
    /// in host error `H`, which the backend asks for its refusal and through
    /// which it reports its own settlement failures (see [`RoundScopeError`]). A
    /// device backend closes the member when `call` fails and settles what it
    /// freed before returning the error, and refuses its member's requests
    /// outside this scope. There is no default: a backend forwarding to a
    /// device backend forwards this too.
    ///
    /// ```compile_fail,E0046
    /// use binary_jolt_kernels::residency::{CpuResidency, Residency};
    /// use binary_jolt_kernels::round::RoundBackend;
    /// use jolt_field::F128;
    /// use std::convert::Infallible;
    ///
    /// struct Forwarder;
    ///
    /// impl Residency for Forwarder {
    ///     type Context = ();
    ///     type Error = Infallible;
    ///     type Buffer<T: Send + Sync + 'static> = Vec<T>;
    ///
    ///     fn from_host<T: Send + Sync + 'static>(_: &(), values: Vec<T>) -> Result<Vec<T>, Infallible> {
    ///         CpuResidency::from_host(&(), values)
    ///     }
    ///
    ///     fn into_host<T: Send + Sync + 'static>(_: &(), buffer: Vec<T>) -> Result<Vec<T>, Infallible> {
    ///         CpuResidency::into_host(&(), buffer)
    ///     }
    ///
    ///     fn len<T: Send + Sync + 'static>(buffer: &Vec<T>) -> usize {
    ///         buffer.len()
    ///     }
    /// }
    ///
    /// impl RoundBackend for Forwarder {
    ///     type Field = Vec<F128>;
    /// }
    /// ```
    fn scope<T, H: RoundScopeError<Self::Error>>(
        context: &Self::Context,
        call: impl FnOnce() -> Result<T, H>,
    ) -> Result<T, H>;
}

/// An engine call constructing a member.
pub enum ConstructCall {}

/// An engine call proving one round.
pub enum RoundCall {}

/// An engine call making the final bind.
pub enum TerminalCall {}

/// The authority of one engine call of kind `K`, issued only by
/// [`RoundEngine`]: once per construction, round and final bind, naming the
/// identity the engine issued its member at construction, and lent to that
/// call alone. It issues at most one backend request, of an operation its
/// kind permits, and cannot be made, cloned or kept outside the call.
///
/// ```compile_fail,E0277
/// use binary_jolt_kernels::round::{CallAuthority, RoundCall};
///
/// fn reuse(authority: CallAuthority<'_, RoundCall>) {
///     let _kept = Clone::clone(&authority);
/// }
/// ```
///
/// ```compile_fail,E0624
/// use binary_jolt_kernels::round::outer::MemberId;
/// use binary_jolt_kernels::round::{CallAuthority, RoundCall};
///
/// fn mint(member: &MemberId) -> CallAuthority<'_, RoundCall> {
///     CallAuthority::new(member)
/// }
/// ```
pub struct CallAuthority<'call, K> {
    member: &'call MemberId,
    kind: PhantomData<fn() -> K>,
}

impl<'call, K> CallAuthority<'call, K> {
    fn new(member: &'call MemberId) -> Self {
        Self {
            member,
            kind: PhantomData,
        }
    }

    pub(crate) fn member(&self) -> MemberId {
        *self.member
    }
}

pub(crate) mod sealed {
    pub trait Sealed {}
}

/// The engine's checked input to one round: the first round binds nothing,
/// and every later round first binds the previous round's challenge.
#[derive(Clone, Copy, Debug)]
pub enum Step {
    Start,
    Bind { round: usize, challenge: F128 },
}

impl Step {
    pub fn round(self) -> usize {
        match self {
            Self::Start => 0,
            Self::Bind { round, .. } => round,
        }
    }
}

/// The closed family of summands the engine proves. A member is called with
/// round indices `0..num_rounds()` in order, a challenge on every round but
/// the first, and then exactly one terminal bind, each within its backend's
/// [`RoundBackend::scope`] and with that call's authority; after an error in
/// a scope it is never called again.
pub trait Member: sealed::Sealed {
    type Backend: RoundBackend;
    type Terminal: Copy;

    fn num_rounds(&self) -> usize;

    fn round(
        &mut self,
        context: &<Self::Backend as Residency>::Context,
        authority: CallAuthority<'_, RoundCall>,
        step: Step,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>>;

    fn finish(
        &mut self,
        context: &<Self::Backend as Residency>::Context,
        authority: CallAuthority<'_, TerminalCall>,
        challenge: F128,
    ) -> Result<Self::Terminal, SumcheckError<F128>>;

    /// Drops all the member's round storage, after an error in a call and
    /// before its scope ends.
    fn retire(&mut self);
}

type Context<M> = <<M as Member>::Backend as Residency>::Context;

/// Runs `call` on `member` within its backend's scope, retiring the member
/// there when the call fails.
fn scoped<M: Member, T>(
    member: &mut M,
    context: &Context<M>,
    call: impl FnOnce(&mut M) -> Result<T, SumcheckError<F128>>,
) -> Result<T, SumcheckError<F128>> {
    M::Backend::scope(context, || {
        let result = call(member);
        if result.is_err() {
            member.retire();
        }
        result
    })
}

enum Lifecycle<T> {
    Round(usize),
    LastBind,
    Finished(T),
    Failed { remaining: usize },
}

/// Drives a [`Member`] through its rounds. Refuses a skipped, repeated or
/// extra round, a missing or unexpected challenge, and an early final bind in
/// the member's scope without calling its round or final bind; that refusal
/// or a member error fails the engine permanently. A call after the engine
/// finished or failed is refused outside the member. Terminal values exist
/// only after a successful final bind.
pub struct RoundEngine<M: Member> {
    member: M,
    context: Context<M>,
    identity: MemberId,
    lifecycle: Lifecycle<M::Terminal>,
}

impl<M: Member> RoundEngine<M> {
    /// Issues a fresh member identity and builds the member under the
    /// construction call's authority, or the exhaustion of identities. `build`
    /// runs its backend's construction scope and propagates that exhaustion
    /// inside it, so that what it consumed is settled there.
    pub(crate) fn construct<E: From<RoundError>>(
        context: Context<M>,
        build: impl FnOnce(
            &Context<M>,
            Result<CallAuthority<'_, ConstructCall>, RoundError>,
        ) -> Result<M, E>,
    ) -> Result<Self, E> {
        let identity = MemberId::issue();
        let authority = identity.as_ref().map(CallAuthority::new).map_err(|&e| e);
        let member = build(&context, authority)?;
        Ok(Self {
            member,
            context,
            identity: identity?,
            lifecycle: Lifecycle::Round(0),
        })
    }

    /// Variables not yet bound: all of them before the first round, one
    /// after the last round, and zero once finished.
    fn remaining(&self) -> usize {
        match self.lifecycle {
            Lifecycle::Round(round) => self.member.num_rounds() + 1 - round.max(1),
            Lifecycle::LastBind => 1,
            Lifecycle::Finished(_) => 0,
            Lifecycle::Failed { remaining } => remaining,
        }
    }

    /// The member's unweighted terminal values at the fully bound point.
    pub fn final_values(&self) -> Result<M::Terminal, RoundError> {
        match self.lifecycle {
            Lifecycle::Finished(values) => Ok(values),
            _ => Err(RoundError::NotFullyBound {
                remaining: self.remaining(),
            }),
        }
    }

    #[cfg(feature = "allocative")]
    pub(crate) fn member(&self) -> &M {
        &self.member
    }
}

impl<M: Member> ProveRounds<F128> for RoundEngine<M> {
    fn num_rounds(&self) -> usize {
        self.member.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let rounds = self.member.num_rounds();
        let expected = match self.lifecycle {
            Lifecycle::Round(expected) => expected,
            Lifecycle::LastBind => rounds,
            Lifecycle::Finished(_) | Lifecycle::Failed { .. } => {
                return Err(SumcheckError::WrongNumberOfRounds {
                    expected: rounds,
                    got: round,
                })
            }
        };
        self.lifecycle = Lifecycle::Failed {
            remaining: self.remaining(),
        };
        let Self {
            member,
            context,
            identity,
            ..
        } = self;
        let message = scoped(member, context, |member| {
            if round != expected || round >= rounds {
                return Err(SumcheckError::WrongNumberOfRounds {
                    expected,
                    got: round,
                });
            }
            let step = match (round, bind) {
                (0, None) => Step::Start,
                (1.., Some(challenge)) => Step::Bind { round, challenge },
                _ => {
                    return Err(SumcheckError::MissingEvaluationSource {
                        kind: "round engine previous challenge",
                    })
                }
            };
            member.round(context, CallAuthority::new(identity), step, previous_claim)
        })?;
        self.lifecycle = if round + 1 == rounds {
            Lifecycle::LastBind
        } else {
            Lifecycle::Round(round + 1)
        };
        Ok(message)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        let last = match self.lifecycle {
            Lifecycle::Round(_) => false,
            Lifecycle::LastBind => true,
            Lifecycle::Finished(_) | Lifecycle::Failed { .. } => {
                return Err(SumcheckError::MissingEvaluationSource {
                    kind: "round engine final challenge",
                })
            }
        };
        self.lifecycle = Lifecycle::Failed {
            remaining: self.remaining(),
        };
        let Self {
            member,
            context,
            identity,
            ..
        } = self;
        let values = scoped(member, context, |member| {
            if !last {
                return Err(SumcheckError::MissingEvaluationSource {
                    kind: "round engine final challenge",
                });
            }
            member.finish(context, CallAuthority::new(identity), bind)
        })?;
        self.lifecycle = Lifecycle::Finished(values);
        Ok(())
    }
}
