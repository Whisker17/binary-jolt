//! Prefix-exit hosting (`docs/book/src/protocol/bitz.md`).
//!
//! [`HostSchedule`](super::HostSchedule) hosts members in tail windows that
//! end with the batch. A prefix-exit member instead takes the batch's first
//! `exit` rounds and leaves it there: after the challenge of round `exit - 1`
//! the prover sends the running claim of the rest of the batch, `c_native`,
//! which is absorbed before the next round, and the batch continues on it. The
//! verifier derives the members' joint residual `c_prefix - c_native` and hands
//! it to their continuation; it is neither sent nor divided by a coefficient.
//! A false combined claim leaves a false `c_native` or a false residual.

use jolt_verifier::VerifierError;

/// The round schedule of a native batch whose first rounds host prefix-exit members.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixExit {
    exit: usize,
    degrees: Vec<usize>,
}

impl PrefixExit {
    /// Merges a native batch of uniform degree with members that all leave
    /// after their first `members[_].len()` rounds; the members must agree on
    /// that exit round, which lies strictly inside the native window.
    pub fn new(
        native_rounds: usize,
        native_degree: usize,
        members: &[&[usize]],
    ) -> Result<Self, VerifierError> {
        let error = |reason: &str| VerifierError::StageClaimSumcheckFailed {
            stage: "prefix-exit".to_owned(),
            reason: reason.to_owned(),
        };
        let exit = members.first().map_or(0, |member| member.len());
        if members.iter().any(|member| member.len() != exit) {
            return Err(error("prefix members disagree on the exit round"));
        }
        if exit == 0 || exit >= native_rounds || native_degree == 0 {
            return Err(error("the exit round is outside the native window"));
        }
        if members.iter().any(|member| member.contains(&0)) {
            return Err(error("a prefix member has a round of degree 0"));
        }
        let degrees = (0..native_rounds)
            .map(|round| {
                members.iter().fold(native_degree, |degree, member| {
                    degree.max(member.get(round).copied().unwrap_or(1))
                })
            })
            .collect();
        Ok(Self { exit, degrees })
    }

    /// The number of rounds before the exit.
    pub fn exit(&self) -> usize {
        self.exit
    }

    /// The degree bound of every round.
    pub fn degrees(&self) -> &[usize] {
        &self.degrees
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests assert successful setup")]

    use super::*;

    // keep: (d) the prefix exit bounds the hosted degree schedule
    #[test]
    fn prefix_degrees_merge_only_before_the_exit() {
        let schedule = PrefixExit::new(5, 2, &[&[3, 1, 2], &[2, 4, 1]]).unwrap();
        assert_eq!(schedule.degrees(), [3, 4, 2, 2, 2]);
        assert_eq!(schedule.exit(), 3);
    }

    // keep: (e) rejects invalid prefix exits and degrees
    #[test]
    fn the_exit_lies_strictly_inside_the_native_window() {
        assert!(PrefixExit::new(3, 2, &[&[2, 2, 2]]).is_err());
        assert!(PrefixExit::new(3, 2, &[]).is_err());
        assert!(PrefixExit::new(5, 2, &[&[2, 2], &[2]]).is_err());
        assert!(PrefixExit::new(5, 2, &[&[2, 0]]).is_err());
    }
}
