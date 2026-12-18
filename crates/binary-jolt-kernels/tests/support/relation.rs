//! The dense definition of one sum-check member and the round driver that
//! compares a kernel with it.

use binary_jolt_kernels::oracle::{mle_at, round_polynomial};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::ProveRounds;

type Summand = Box<dyn Fn(&[F128]) -> F128 + Send + Sync>;

/// `sum_x summand(leaves(x))`, with the degree of each round's message.
pub struct Relation {
    pub leaves: Vec<Vec<F128>>,
    degrees: Vec<usize>,
    summand: Summand,
}

impl Relation {
    pub fn new(
        leaves: Vec<Vec<F128>>,
        degree: usize,
        summand: impl Fn(&[F128]) -> F128 + Send + Sync + 'static,
    ) -> Self {
        let rounds = leaves[0].len().ilog2() as usize;
        Self {
            leaves,
            degrees: vec![degree; rounds],
            summand: Box::new(summand),
        }
    }

    /// The product of all leaves.
    pub fn product(leaves: Vec<Vec<F128>>) -> Self {
        let degree = leaves.len();
        Self::new(leaves, degree, |values| values.iter().copied().product())
    }

    /// Lowers the degree of the first `rounds` messages, for leaves that are
    /// constant in those variables.
    pub fn with_prefix_degree(mut self, rounds: usize, degree: usize) -> Self {
        self.degrees[..rounds].fill(degree);
        self
    }

    pub fn rounds(&self) -> usize {
        self.degrees.len()
    }

    pub fn degree(&self) -> usize {
        self.degrees.iter().copied().max().unwrap_or(0)
    }

    pub fn claim(&self) -> F128 {
        let mut values = vec![F128::from_raw(0); self.leaves.len()];
        (0..self.leaves[0].len())
            .map(|vertex| {
                for (value, leaf) in values.iter_mut().zip(&self.leaves) {
                    *value = leaf[vertex];
                }
                (self.summand)(&values)
            })
            .sum()
    }

    pub fn message(&self, bound: &[F128]) -> UnivariatePoly<F128> {
        let leaves: Vec<_> = self.leaves.iter().map(Vec::as_slice).collect();
        round_polynomial(&leaves, bound, self.degrees[bound.len()], &self.summand).unwrap()
    }

    pub fn leaf_values(&self, point: &[F128]) -> Vec<F128> {
        self.leaves
            .iter()
            .map(|leaf| mle_at(leaf, point).unwrap())
            .collect()
    }

    /// The summand at the leaves' extensions.
    pub fn value(&self, point: &[F128]) -> F128 {
        (self.summand)(&self.leaf_values(point))
    }

    /// Precomputes the messages at `challenges`, to check many kernel settings once.
    pub fn run(&self, challenges: &[F128]) -> Run {
        assert_eq!(challenges.len(), self.rounds());
        Run {
            claim: self.claim(),
            messages: (0..self.rounds())
                .map(|round| self.message(&challenges[..round]))
                .collect(),
            leaf_values: self.leaf_values(challenges),
            value: self.value(challenges),
            challenges: challenges.to_vec(),
        }
    }
}

/// A relation's claim, messages and terminal values at fixed challenges.
pub struct Run {
    pub challenges: Vec<F128>,
    pub claim: F128,
    pub messages: Vec<UnivariatePoly<F128>>,
    pub leaf_values: Vec<F128>,
    pub value: F128,
}

impl Run {
    /// Drives every round and the final bind; each message must equal the definition.
    pub fn check(&self, core: &mut dyn ProveRounds<F128>) {
        assert_eq!(core.num_rounds(), self.challenges.len());
        let mut claim = self.claim;
        for round in 0..self.challenges.len() {
            claim = self.check_round(core, round, claim);
        }
        core.finish_rounds(*self.challenges.last().unwrap())
            .unwrap();
        assert_eq!(claim, self.value);
    }

    /// Checks one round and returns the next claim, for tests that inspect the
    /// kernel between rounds.
    pub fn check_round(&self, core: &mut dyn ProveRounds<F128>, round: usize, claim: F128) -> F128 {
        let bind = round
            .checked_sub(1)
            .map(|previous| self.challenges[previous]);
        let message = core.prove_round(bind, round, claim).unwrap();
        assert_eq!(message, self.messages[round], "round {round}");
        message.evaluate(self.challenges[round])
    }
}
