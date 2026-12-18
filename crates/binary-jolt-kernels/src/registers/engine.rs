use super::{
    bind_pair, cycle_message, scan_message, CorrelationMatrix, RegistersError, CORRELATION_CELLS,
    HIDDEN_CORRELATION_CELLS, SCANNED_BITS,
};
use crate::round::eq::{bind_eq, split_eq};
use binary_jolt_arith::Configuration;
use jolt_field::F128;
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::SumcheckError;
use std::error::Error as StdError;

/// What an evaluator computes for one register round, the schedule of
/// [`RegistersCore`](super::RegistersCore): two scanned address bits, the
/// correlation gathered after them, the remaining address bits bound on the
/// host, then the cycle rounds, the first of which materialises the tables.
///
/// Every shipped configuration has 32 registers (`Configuration::hid` is false
/// for all of them, pinned by `capture_rom_is_unreachable_for_every_configuration`),
/// so the address rounds are five: `Scan { bit: 0 }`, `Scan { bit: 1 }`,
/// `Correlation`, `Bound`, `Bound`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisterRound {
    /// `[s0, s1]` of address bit `bit` over the cycles, pre-write values bound
    /// by the earlier address challenges.
    Scan { bit: usize },
    /// The correlation of the selectors' and pre-write values' remaining
    /// register bits.
    Correlation,
    /// An address round the host forms from the bound correlation; the
    /// evaluator records the challenge.
    Bound,
    /// Materialises the selector and value tables at every address challenge,
    /// then sums the first cycle round.
    Materialise,
    /// Binds both tables by the previous challenge and sums the round.
    Cycle,
}

impl RegisterRound {
    /// Round `round`'s computation; `None` past the address rounds' and
    /// `log_t` cycle rounds' end.
    pub fn of(round: usize, log_t: usize, configuration: Configuration) -> Option<Self> {
        Some(match round {
            _ if round >= configuration.log_register_count() + log_t => return None,
            _ if round < SCANNED_BITS => Self::Scan { bit: round },
            SCANNED_BITS => Self::Correlation,
            _ if round < configuration.log_register_count() => Self::Bound,
            _ if round == configuration.log_register_count() => Self::Materialise,
            _ => Self::Cycle,
        })
    }
}

/// An evaluator's values for one round, as its [`RegisterRound`] names them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegisterReply {
    Scan([F128; 2]),
    /// `M[c][v]`: row `c` the selectors' remaining register bits, column `v` the
    /// pre-write values'.
    Correlation(Box<[[F128; CORRELATION_CELLS]; CORRELATION_CELLS]>),
    /// The device's reply for a 64-register configuration. No configuration has
    /// one, so the engine rejects it.
    HiddenCorrelation(Box<[[F128; HIDDEN_CORRELATION_CELLS]; HIDDEN_CORRELATION_CELLS]>),
    Bound,
    /// `[Σ w s0 v0, Σ w (s0 + s1)(v0 + v1), Σ w s1 v1]` over the pairs of the
    /// selector and value tables, `w` the remaining cycle coordinates' equality.
    Cycle([F128; 3]),
}

/// The register read check whose sums another evaluator, such as a device,
/// computes. It checks every round and the finish before the evaluator runs
/// and forms each message from the evaluator's reply with the same message
/// rules as [`RegistersCore`](super::RegistersCore): the scan and correlation
/// messages, the host bind of the correlation for the last address rounds, and
/// the singular-endpoint recovery of the cycle rounds, over the address domain
/// of its configuration. An evaluator reply of the wrong kind fails the check. The evaluator's sums are required of the
/// caller, not checked, as for the router group engine.
pub struct RegistersEngine {
    eq: GruenSplitEqPolynomial<F128>,
    log_t: usize,
    configuration: Configuration,
    /// The next round, or `None` once failed or finished.
    next: Option<usize>,
    correlation: Option<CorrelationMatrix>,
    final_values: [F128; 2],
}

impl RegistersEngine {
    /// The check of `configuration`'s registers at the cycle point `r_cycle`,
    /// of at least one coordinate.
    pub fn new(r_cycle: &[F128], configuration: Configuration) -> Result<Self, RegistersError> {
        Ok(Self {
            eq: split_eq(r_cycle, None)?,
            log_t: r_cycle.len(),
            configuration,
            next: Some(0),
            correlation: None,
            final_values: [F128::from_raw(0); 2],
        })
    }

    pub fn num_rounds(&self) -> usize {
        self.configuration.log_register_count() + self.log_t
    }

    /// The configuration whose register file this check reads.
    pub fn configuration(&self) -> Configuration {
        self.configuration
    }

    /// `Sel(z, r')` and `RegVal(z, r')` after the finish; zero before.
    pub fn final_values(&self) -> [F128; 2] {
        self.final_values
    }

    /// Checks round `round`'s transition, runs `evaluate`, which records `bind`
    /// and computes the round's [`RegisterRound`], and forms the message from
    /// its reply and the running `claim`. Any error after the check leaves the
    /// engine failed.
    pub fn prove_round<E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
        evaluate: impl FnOnce() -> Result<RegisterReply, E>,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let expected = self.next.unwrap_or(self.num_rounds());
        let kind = RegisterRound::of(round, self.log_t, self.configuration);
        let Some(kind) = kind.filter(|_| self.next == Some(round)) else {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected,
                got: round,
            });
        };
        if (round == 0) != bind.is_none() {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "register previous challenge",
            });
        }
        self.next = None;
        let reply = evaluate().map_err(SumcheckError::backend)?;
        if let Some(r) = bind.filter(|_| round > self.configuration.log_register_count()) {
            bind_eq(&mut self.eq, r)?;
        }
        let message = match (kind, reply) {
            (RegisterRound::Scan { .. }, RegisterReply::Scan(sums)) => scan_message(sums, claim),
            (RegisterRound::Correlation, RegisterReply::Correlation(cells)) => {
                let correlation = CorrelationMatrix {
                    cells: *cells,
                    len: CORRELATION_CELLS,
                };
                self.correlation.insert(correlation).message(claim)
            }
            (RegisterRound::Bound, RegisterReply::Bound) => {
                let (Some(correlation), Some(r)) = (&mut self.correlation, bind) else {
                    return Err(missing("register correlation"));
                };
                correlation.bind(r);
                correlation.message(claim)
            }
            (RegisterRound::Materialise | RegisterRound::Cycle, RegisterReply::Cycle(sums)) => {
                self.correlation = None;
                cycle_message(&self.eq, sums, claim, round)?
            }
            _ => return Err(missing("register reply of the round's kind")),
        };
        self.next = Some(round + 1);
        Ok(message)
    }

    /// Checks the final transition, runs `evaluate`, which returns the last
    /// selector and value pairs `[[s0, s1], [v0, v1]]` beside any output of
    /// its own, binds them by `bind` into the final values and returns that
    /// output.
    pub fn finish_rounds<T, E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: F128,
        evaluate: impl FnOnce() -> Result<([[F128; 2]; 2], T), E>,
    ) -> Result<T, SumcheckError<F128>> {
        if self.next != Some(self.num_rounds()) {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.num_rounds(),
                got: self.next.unwrap_or(0),
            });
        }
        self.next = None;
        let (pairs, output) = evaluate().map_err(SumcheckError::backend)?;
        self.final_values = pairs.map(|pair| bind_pair(pair, bind));
        Ok(output)
    }
}

fn missing(kind: &'static str) -> SumcheckError<F128> {
    SumcheckError::MissingEvaluationSource { kind }
}
