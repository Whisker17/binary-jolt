use super::{RamError, RamOptions};
use crate::memory::pair::PackedMessage;
use crate::memory::MAX_ADDRESS_BITS;
use crate::registers::{bind_pair, cycle_message, scan_message};
use crate::round::eq::{bind_eq, eq_round, split_eq};
use jolt_field::F128;
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::SumcheckError;
use std::cmp::Ordering;
use std::error::Error as StdError;

/// The default ten-bit-phase RAM schedule. Address bits are local to their
/// phase; a packed scan supplies two messages, retaining both transcript draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamRound {
    Address {
        phase_start: usize,
        phase_width: usize,
        bit: usize,
        packed: bool,
    },
    CachedAddress,
    Materialise,
    Cycle,
}

impl RamRound {
    /// `None` for unsupported geometry or after the final cycle round.
    pub fn of(round: usize, address_bits: usize, log_t: usize) -> Option<Self> {
        Self::schedule(round, address_bits, log_t, false)
    }

    /// Occupied traces scan each address bit directly.
    pub fn with_ports(round: usize, address_bits: usize, log_t: usize) -> Option<Self> {
        Self::schedule(round, address_bits, log_t, true)
    }

    fn schedule(round: usize, address_bits: usize, log_t: usize, direct: bool) -> Option<Self> {
        if !(1..=MAX_ADDRESS_BITS).contains(&address_bits)
            || log_t == 0
            || round >= address_bits.checked_add(log_t)?
        {
            return None;
        }
        Some(match round.cmp(&address_bits) {
            Ordering::Less => {
                let phase_bits = RamOptions::default().phase_bits;
                let phase_start = round / phase_bits * phase_bits;
                let phase_width = phase_bits.min(address_bits - phase_start);
                let bit = round - phase_start;
                if !direct && bit % 2 == 1 && phase_width - bit >= 2 {
                    Self::CachedAddress
                } else {
                    Self::Address {
                        phase_start,
                        phase_width,
                        bit,
                        packed: !direct && phase_width - bit >= 3,
                    }
                }
            }
            Ordering::Equal => Self::Materialise,
            Ordering::Greater => Self::Cycle,
        })
    }
}

/// Evaluator sums before host reconstruction of the canonical RAM messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RamReply {
    Address([F128; 2]),
    /// The eight aggregates in the checkpoint scanner's `PackedMessage` order:
    /// `D_00,D_10,D_01,EX0,EX1,EY0,EY1,CROSS`.
    Packed([F128; 8]),
    Cached,
    /// Equality-weighted `[Σ a0 v0, Σ (a0+a1)(v0+v1), Σ a1 v1]`.
    Cycle([F128; 3]),
    /// Read low, cross, and diagonal sums followed by the four protected-write coefficients.
    PortAddress([F128; 7]),
    /// Native cycle moments followed by the three port coefficients.
    PortCycle([F128; 6]),
}

/// Checked host message reconstruction for a RAM evaluator. The caller supplies
/// the sums; the engine validates request order and reply kind, consumes each
/// accepted request once, and becomes terminal on an evaluator or reply error.
pub struct RamEngine {
    eq: GruenSplitEqPolynomial<F128>,
    address_bits: usize,
    log_t: usize,
    next: Option<usize>,
    packed: Option<PackedMessage>,
    final_values: [F128; 2],
    occupied: bool,
}

impl RamEngine {
    /// Uses the production default phase width and a nonempty cycle point.
    pub fn new(address_bits: usize, r_cycle: &[F128]) -> Result<Self, RamError> {
        if !(1..=MAX_ADDRESS_BITS).contains(&address_bits) {
            return Err(RamError::AddressBits {
                bits: address_bits,
                supported: MAX_ADDRESS_BITS,
            });
        }
        Ok(Self {
            eq: split_eq(r_cycle, None)?,
            address_bits,
            log_t: r_cycle.len(),
            next: Some(0),
            packed: None,
            final_values: [F128::from_raw(0); 2],
            occupied: false,
        })
    }

    /// Reconstructs an occupied read relation from direct device aggregates.
    pub fn with_ports(address_bits: usize, r_cycle: &[F128]) -> Result<Self, RamError> {
        let mut engine = Self::new(address_bits, r_cycle)?;
        engine.occupied = true;
        Ok(engine)
    }

    pub fn num_rounds(&self) -> usize {
        self.address_bits + self.log_t
    }

    /// `[Ra(r'), RamVal(z,r')]` after successful finish; zero before.
    pub fn final_values(&self) -> [F128; 2] {
        self.final_values
    }

    /// Checks the transition before `evaluate` records `bind` and computes the
    /// requested sums. Invalid requests do not invoke the evaluator.
    pub fn prove_round<E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
        evaluate: impl FnOnce() -> Result<RamReply, E>,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let expected = self.next.unwrap_or(self.num_rounds());
        let kind = RamRound::schedule(round, self.address_bits, self.log_t, self.occupied);
        let Some(kind) = kind.filter(|_| self.next == Some(round)) else {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected,
                got: round,
            });
        };
        if (round == 0) != bind.is_none() {
            return Err(missing("RAM previous challenge"));
        }
        self.next = None;
        let reply = evaluate().map_err(SumcheckError::backend)?;
        if let Some(r) = bind.filter(|_| round > self.address_bits) {
            bind_eq(&mut self.eq, r)?;
        }
        let message = match (kind, reply) {
            (RamRound::Address { packed: false, .. }, RamReply::Address(sums))
                if !self.occupied =>
            {
                scan_message(sums, claim)
            }
            (RamRound::Address { packed: true, .. }, RamReply::Packed(sums)) => {
                let packed = PackedMessage(sums);
                let message = scan_message(packed.first(), claim);
                self.packed = Some(packed);
                message
            }
            (RamRound::CachedAddress, RamReply::Cached) => {
                let (Some(packed), Some(r)) = (self.packed.take(), bind) else {
                    return Err(missing("RAM packed address message"));
                };
                scan_message(packed.second(r), claim)
            }
            (RamRound::Materialise | RamRound::Cycle, RamReply::Cycle(sums)) if !self.occupied => {
                cycle_message(&self.eq, sums, claim, round)?
            }
            (RamRound::Address { packed: false, .. }, RamReply::PortAddress(sums))
                if self.occupied =>
            {
                port_address_message(sums, claim, round)?
            }
            (RamRound::Materialise | RamRound::Cycle, RamReply::PortCycle(sums))
                if self.occupied =>
            {
                let [s0, cross, s1, c0, c1, c2] = sums;
                port_cycle_message(&self.eq, [s0, cross, s1], [c0, c1, c2], claim, round)?
            }
            _ => return Err(missing("RAM reply of the round's kind")),
        };
        self.next = Some(round + 1);
        Ok(message)
    }

    /// Returns the evaluator's output after binding its final address/value
    /// pairs; the evaluator runs only after all rounds completed successfully.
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

pub(super) fn port_address_message(
    [low, cross, diagonal, c0, c1, c2, c3]: [F128; 7],
    claim: F128,
    round: usize,
) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
    check_claim(claim, diagonal + c1 + c2 + c3, round)?;
    Ok(UnivariatePoly::new(vec![
        low + c0,
        cross + c1,
        diagonal + cross + c2,
        c3,
    ]))
}

pub(super) fn port_cycle_message(
    eq: &GruenSplitEqPolynomial<F128>,
    sums: [F128; 3],
    coefficients: [F128; 3],
    claim: F128,
    round: usize,
) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
    let (low, high) = eq_round(eq)?.linear_evals();
    let native = low * sums[0] + high * sums[2];
    check_claim(claim, native + coefficients[1] + coefficients[2], round)?;
    Ok(cycle_message(eq, sums, native, round)? + UnivariatePoly::new(coefficients.to_vec()))
}

fn check_claim(claim: F128, actual: F128, round: usize) -> Result<(), SumcheckError<F128>> {
    if actual != claim {
        return Err(SumcheckError::RoundCheckFailed {
            round,
            expected: claim,
            actual,
        });
    }
    Ok(())
}

fn missing(kind: &'static str) -> SumcheckError<F128> {
    SumcheckError::MissingEvaluationSource { kind }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "contract failures fail the tests")]
mod tests {
    use super::{RamEngine, RamReply, RamRound};
    use crate::ram::RamError;
    use jolt_field::F128;
    use jolt_sumcheck::SumcheckError;
    use std::cell::Cell;
    use std::io::Error;

    const ZERO: F128 = F128::from_raw(0);
    const ONE: F128 = F128::from_raw(1);

    #[test]
    fn evaluator_boundaries_reject_invalid_requests_and_consume_failures_once() {
        let calls = Cell::new(0);
        let mut engine = RamEngine::new(20, &[ONE]).unwrap();
        let evaluate = || {
            calls.set(calls.get() + 1);
            Ok::<_, Error>(RamReply::Packed([ZERO; 8]))
        };
        assert!(matches!(
            engine.prove_round(None, 1, ZERO, evaluate),
            Err(SumcheckError::WrongNumberOfRounds { .. })
        ));
        assert!(matches!(
            engine.prove_round(Some(ONE), 0, ZERO, evaluate),
            Err(SumcheckError::MissingEvaluationSource { .. })
        ));
        assert!(engine
            .finish_rounds(ONE, || {
                calls.set(calls.get() + 1);
                Ok::<_, Error>(([[ZERO; 2]; 2], ()))
            })
            .is_err());
        assert_eq!(calls.get(), 0);
        let _ = engine.prove_round(None, 0, ZERO, evaluate).unwrap();
        assert_eq!(calls.get(), 1);
        assert!(engine
            .prove_round(Some(ONE), 1, ZERO, || {
                calls.set(calls.get() + 1);
                Ok::<_, Error>(RamReply::Address([ZERO; 2]))
            })
            .is_err());
        assert_eq!(calls.get(), 2);
        assert!(engine.prove_round(Some(ONE), 1, ZERO, evaluate).is_err());
        assert_eq!(calls.get(), 2);

        let mut engine = RamEngine::new(20, &[ONE]).unwrap();
        assert!(engine
            .prove_round(None, 0, ZERO, || {
                Err::<RamReply, _>(Error::other("evaluator failed"))
            })
            .is_err());
        assert!(engine.prove_round(None, 0, ZERO, evaluate).is_err());
        assert_eq!(calls.get(), 2);
        assert!(matches!(
            RamEngine::new(0, &[ONE]),
            Err(RamError::AddressBits { .. })
        ));
        assert!(matches!(
            RamEngine::new(33, &[ONE]),
            Err(RamError::AddressBits { .. })
        ));
        assert!(RamEngine::new(20, &[]).is_err());

        let mut engine = RamEngine::with_ports(11, &[ONE]).unwrap();
        let address = || {
            Ok::<_, Error>(RamReply::PortAddress([
                ZERO, ONE, ONE, ZERO, ONE, ZERO, ONE,
            ]))
        };
        let message = engine.prove_round(None, 0, ONE, address).unwrap();
        assert_eq!(message.evaluate(ZERO), ZERO);
        assert_eq!(message.evaluate(ONE), ONE);
        assert!(matches!(
            engine.prove_round(Some(ONE), 1, ZERO, address),
            Err(SumcheckError::RoundCheckFailed { round: 1, .. })
        ));
        assert!(engine.prove_round(Some(ONE), 1, ONE, address).is_err());
    }

    #[test]
    fn zero_ram_relation_keeps_every_address_draw_and_singular_cycle_endpoint() {
        for address_bits in [1, 2, 3, 9, 10, 11, 20, 32] {
            for point in [[ZERO, ONE], [ONE, ZERO], [F128::from_raw(7), ONE]] {
                let mut engine = RamEngine::new(address_bits, &point).unwrap();
                for round in 0..engine.num_rounds() {
                    let kind = RamRound::of(round, address_bits, point.len()).unwrap();
                    let reply = match kind {
                        RamRound::Address { packed: true, .. } => RamReply::Packed([ZERO; 8]),
                        RamRound::Address { packed: false, .. } => RamReply::Address([ZERO; 2]),
                        RamRound::CachedAddress => RamReply::Cached,
                        RamRound::Materialise | RamRound::Cycle => RamReply::Cycle([ZERO; 3]),
                    };
                    let message = engine
                        .prove_round((round > 0).then_some(ONE), round, ZERO, || {
                            Ok::<_, Error>(reply)
                        })
                        .unwrap();
                    assert_eq!(message.evaluate(ZERO), ZERO);
                    assert_eq!(message.evaluate(ONE), ZERO);
                    assert_eq!(message.evaluate(F128::from_raw(17)), ZERO);
                }
                let output = engine
                    .finish_rounds(ONE, || Ok::<_, Error>(([[ZERO; 2]; 2], 13)))
                    .unwrap();
                assert_eq!(output, 13);
                assert_eq!(engine.final_values(), [ZERO; 2]);
                assert!(engine
                    .finish_rounds(ONE, || { Ok::<_, Error>(([[ONE; 2]; 2], ())) })
                    .is_err());
                assert_eq!(engine.final_values(), [ZERO; 2]);
            }
        }
    }
}
