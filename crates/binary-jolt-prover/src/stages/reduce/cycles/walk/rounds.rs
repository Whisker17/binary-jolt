//! The cycle walk's running claims and its members' round acknowledgements.


use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{GroupMemberInput, RoundGroupKey, RoundGroupMember, SumcheckError};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
fn missing(kind: &'static str) -> SumcheckError<F128> {
    SumcheckError::MissingEvaluationSource { kind }
}

/// The owner's last completed step, which its members' acknowledgements check.
#[derive(Default)]
pub(crate) enum Receipt {
    #[default]
    Prepared,
    Round {
        round: usize,
        bind: Option<F128>,
    },
    Finished(F128),
}
enum Position {
    Round(usize),
    Finish,
    Done,
}

/// One member's view of its group: the slot it advertises, and its position,
/// which advances only past steps the owner's receipt records.
pub(crate) struct Acknowledgement {
    key: RoundGroupKey,
    receipt: Arc<Mutex<Receipt>>,
    slot: usize,
    rounds: usize,
    position: Position,
}

impl Acknowledgement {
    pub(crate) fn new(
        key: RoundGroupKey,
        receipt: Arc<Mutex<Receipt>>,
        slot: usize,
        rounds: usize,
    ) -> Self {
        Self {
            key,
            receipt,
            slot,
            rounds,
            position: Position::Round(0),
        }
    }

    pub(crate) fn member(&self) -> RoundGroupMember {
        RoundGroupMember {
            key: self.key.clone(),
            slot: self.slot,
        }
    }
    pub(crate) fn accept_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        if !matches!(self.position, Position::Round(expected) if expected == round)
            || !matches!(*lock(&self.receipt), Receipt::Round { round: done, bind: seen } if done == round && seen == bind)
        {
            return Err(SumcheckError::UnsupportedGroupAcknowledgement);
        }
        self.position = if round + 1 == self.rounds {
            Position::Finish
        } else {
            Position::Round(round + 1)
        };
        Ok(())
    }
    pub(crate) fn accept_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if !matches!(self.position, Position::Finish)
            || !matches!(*lock(&self.receipt), Receipt::Finished(seen) if seen == bind)
        {
            return Err(SumcheckError::UnsupportedGroupAcknowledgement);
        }
        self.position = Position::Done;
        Ok(())
    }
}

/// A group owner's rounds over its members at `slots`, in declaration order.
/// The owner proves the members' messages; this combines them under the
/// batch coefficients and records each step for the members' acknowledgements.
pub(crate) struct GroupRounds {
    key: RoundGroupKey,
    receipt: Arc<Mutex<Receipt>>,
    slots: Vec<usize>,
    rounds: usize,
    state: GroupState,
}

enum GroupState {
    Unconfigured,
    Active {
        next: usize,
        coefficients: Vec<F128>,
        claims: Vec<F128>,
        messages: Vec<UnivariatePoly<F128>>,
    },
    Finished(Vec<F128>),
    Failed,
}

impl GroupRounds {
    pub(crate) fn new(
        key: RoundGroupKey,
        receipt: Arc<Mutex<Receipt>>,
        slots: Vec<usize>,
        rounds: usize,
    ) -> Self {
        Self {
            key,
            receipt,
            slots,
            rounds,
            state: GroupState::Unconfigured,
        }
    }

    pub(crate) fn key(&self) -> &RoundGroupKey {
        &self.key
    }

    /// Admits exactly the members at `slots`, in that order.
    pub(crate) fn configure(
        &mut self,
        members: &[GroupMemberInput<F128>],
    ) -> Result<(), SumcheckError<F128>> {
        if !matches!(self.state, GroupState::Unconfigured)
            || members.len() != self.slots.len()
            || members
                .iter()
                .zip(&self.slots)
                .any(|(member, &slot)| slot != member.slot)
        {
            return Err(missing("native reduction membership"));
        }
        self.state = GroupState::Active {
            next: 0,
            coefficients: members.iter().map(|member| member.coefficient).collect(),
            claims: members.iter().map(|member| member.input_claim).collect(),
            messages: Vec::new(),
        };
        Ok(())
    }

    /// Advances each member's claim to its last message at `bind`, checks
    /// their weighted sum against `previous_claim`, and returns the weighted
    /// sum of the messages `members` proves from the claims.
    pub(crate) fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
        members: impl FnOnce(&[F128]) -> Result<Vec<UnivariatePoly<F128>>, SumcheckError<F128>>,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let GroupState::Active {
            next,
            coefficients,
            mut claims,
            messages,
        } = std::mem::replace(&mut self.state, GroupState::Failed)
        else {
            return Err(missing("native reduction round"));
        };
        if next != round || round >= self.rounds || (round == 0) != bind.is_none() {
            return Err(missing("native reduction round order"));
        }
        if let Some(bind) = bind {
            if messages.len() != claims.len() {
                return Err(missing("native reduction member messages"));
            }
            for (claim, message) in claims.iter_mut().zip(messages) {
                *claim = message.evaluate(bind);
            }
        }
        let actual = claims
            .iter()
            .zip(&coefficients)
            .map(|(&claim, &coefficient)| claim * coefficient)
            .sum();
        if actual != previous_claim {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            });
        }
        let messages = members(&claims)?;
        if messages.len() != claims.len() {
            return Err(missing("native reduction member count"));
        }
        for (message, &claim) in messages.iter().zip(&claims) {
            let actual = message.coefficients().iter().skip(1).copied().sum();
            if actual != claim {
                return Err(SumcheckError::RoundCheckFailed {
                    round,
                    expected: claim,
                    actual,
                });
            }
        }
        let width = messages
            .iter()
            .map(|message| message.coefficients().len())
            .max()
            .ok_or_else(|| missing("native reduction polynomials"))?;
        let mut combined = vec![F128::from_raw(0); width];
        for (message, &coefficient) in messages.iter().zip(&coefficients) {
            for (out, &value) in combined.iter_mut().zip(message.coefficients()) {
                *out += coefficient * value;
            }
        }
        self.state = GroupState::Active {
            next: round + 1,
            coefficients,
            claims,
            messages,
        };
        *lock(&self.receipt) = Receipt::Round { round, bind };
        Ok(UnivariatePoly::new(combined))
    }

    /// Evaluates every member's last message at `bind` once `members` binds it.
    pub(crate) fn finish_rounds(
        &mut self,
        bind: F128,
        members: impl FnOnce() -> Result<(), SumcheckError<F128>>,
    ) -> Result<(), SumcheckError<F128>> {
        let GroupState::Active {
            next,
            claims,
            messages,
            ..
        } = std::mem::replace(&mut self.state, GroupState::Failed)
        else {
            return Err(missing("native reduction finish"));
        };
        if next != self.rounds || messages.len() != claims.len() {
            return Err(missing("native reduction final challenge"));
        }
        let claims = messages
            .iter()
            .map(|message| message.evaluate(bind))
            .collect();
        members()?;
        self.state = GroupState::Finished(claims);
        *lock(&self.receipt) = Receipt::Finished(bind);
        Ok(())
    }

    pub(crate) fn final_native_claim(&self, slot: usize) -> Result<F128, SumcheckError<F128>> {
        let GroupState::Finished(claims) = &self.state else {
            return Err(missing("native reduction terminal claims"));
        };
        self.slots
            .iter()
            .position(|&member| member == slot)
            .and_then(|index| claims.get(index))
            .copied()
            .ok_or_else(|| missing("native reduction member slot"))
    }
}
