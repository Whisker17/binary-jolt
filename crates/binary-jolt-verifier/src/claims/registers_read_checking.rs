//! Symbolic registers read checking over the binary field.

use crate::ids::{
    ChallengeId, DerivedId, FamilyExpr, OpeningId, ReadCheckingDerived, RegistersReadChallenge,
    RelationId, VirtualPolynomial,
};
use binary_jolt_arith::Configuration;
use jolt_field::{JoltField, Ring};
use jolt_protocol_traits::claims::{
    ChallengeDrawError, InputClaims, OutputClaims, SumcheckChallenges,
};
use jolt_protocol_traits::expr::{challenge, opening, Source, SymbolicSumcheck, Term};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RegistersReadCheckingInputClaims<C> {
    #[opening(Rs1Value, from = RouterCycleVariant)]
    pub rs1_value: C,
    #[opening(Rs2Value, from = RouterCycleVariant)]
    pub rs2_value: C,
    #[opening(RdPreValue, from = RouterCycleVariant)]
    pub rd_pre_value: C,
    #[opening(Rs1HiValue, from = LinkCycleGf)]
    pub rs1_hi_value: Option<C>,
    #[opening(Rs2HiValue, from = LinkCycleGf)]
    pub rs2_hi_value: Option<C>,
    #[opening(RdHiPreValue, from = LinkCycleGf)]
    pub rd_hi_pre_value: Option<C>,
}

#[derive(Clone, Debug, PartialEq, Eq, OutputClaims, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RegistersReadCheckingOutputClaims<C> {
    #[opening(Rs1Ra, from = RegistersReadChecking)]
    pub rs1_ra: C,
    #[opening(Rs2Ra, from = RegistersReadChecking)]
    pub rs2_ra: C,
    #[opening(RdWa, from = RegistersReadChecking)]
    pub rd_wa: C,
    #[opening(RegistersVal, from = RegistersReadChecking)]
    pub registers_val: C,
    #[opening(Tag, from = RegistersReadReflected)]
    pub pair: Option<C>,
    #[opening(Rs1Ra, from = RegistersReadReflected)]
    pub rs1_reflected: Option<C>,
    #[opening(Rs2Ra, from = RegistersReadReflected)]
    pub rs2_reflected: Option<C>,
    #[opening(RdWa, from = RegistersReadReflected)]
    pub rd_reflected: Option<C>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct RegistersReadCheckingChallenges<F> {
    pub rs1: F,
    pub rs2: F,
    pub rd: F,
    pub rs1_hi: Option<F>,
    pub rs2_hi: Option<F>,
    pub rd_hi: Option<F>,
}

impl<F: JoltField> SumcheckChallenges<F, ChallengeId> for RegistersReadCheckingChallenges<F> {
    fn from_transcript_values<I: Iterator<Item = F>>(
        mut values: I,
    ) -> Result<Self, ChallengeDrawError> {
        let mut next = |populated| {
            values.next().ok_or(ChallengeDrawError::StreamExhausted {
                required: 3,
                populated,
            })
        };
        Ok(Self {
            rs1: next(0)?,
            rs2: next(1)?,
            rd: next(2)?,
            rs1_hi: values.next(),
            rs2_hi: values.next(),
            rd_hi: values.next(),
        })
    }

    fn resolve_challenge(&self, id: &ChallengeId) -> Option<F> {
        let ChallengeId::RegistersReadChecking(id) = id else {
            return None;
        };
        match id {
            RegistersReadChallenge::Rs1 => Some(self.rs1),
            RegistersReadChallenge::Rs2 => Some(self.rs2),
            RegistersReadChallenge::Rd => Some(self.rd),
            RegistersReadChallenge::Rs1Hi => self.rs1_hi,
            RegistersReadChallenge::Rs2Hi => self.rs2_hi,
            RegistersReadChallenge::RdHi => self.rd_hi,
        }
    }
}

#[derive(Clone)]
pub struct RegistersReadCheckingSymbolic {
    rounds: usize,
    pub(crate) pair: bool,
}

impl SymbolicSumcheck for RegistersReadCheckingSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = (usize, Configuration);
    type Challenges<F> = RegistersReadCheckingChallenges<F>;
    type Inputs<C> = RegistersReadCheckingInputClaims<C>;
    type Outputs<C> = RegistersReadCheckingOutputClaims<C>;
    fn new((t, configuration): Self::Shape) -> Self {
        Self {
            rounds: configuration.log_register_count() + t,
            pair: false,
        }
    }
    fn id() -> RelationId {
        RelationId::RegistersReadChecking
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        3 + usize::from(self.pair)
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let mut terms = [
            (RegistersReadChallenge::Rs1, VirtualPolynomial::Rs1Value),
            (RegistersReadChallenge::Rs2, VirtualPolynomial::Rs2Value),
            (RegistersReadChallenge::Rd, VirtualPolynomial::RdPreValue),
        ]
        .map(|(weight, value)| {
            challenge(ChallengeId::RegistersReadChecking(weight))
                * opening(OpeningId::virtual_polynomial(
                    value,
                    RelationId::RouterCycleVariant,
                ))
        })
        .into_iter()
        .reduce(|sum, term| sum + term)
        .unwrap_or_else(FamilyExpr::zero);
        if self.pair {
            for (weight, value) in [
                (RegistersReadChallenge::Rs1Hi, VirtualPolynomial::Rs1HiValue),
                (RegistersReadChallenge::Rs2Hi, VirtualPolynomial::Rs2HiValue),
                (
                    RegistersReadChallenge::RdHi,
                    VirtualPolynomial::RdHiPreValue,
                ),
            ] {
                terms = terms
                    + challenge(ChallengeId::RegistersReadChecking(weight))
                        * opening(OpeningId::virtual_polynomial(
                            value,
                            RelationId::LinkCycleGf,
                        ));
            }
        }
        terms
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let relation = RelationId::RegistersReadChecking;
        let eq_cycle = Source::Derived(DerivedId::RegistersReadChecking(
            ReadCheckingDerived::EqCycle,
        ));
        let registers_val = Source::Opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::RegistersVal,
            relation,
        ));
        let coefficients = [
            (RegistersReadChallenge::Rs1, VirtualPolynomial::Rs1Ra),
            (RegistersReadChallenge::Rs2, VirtualPolynomial::Rs2Ra),
            (RegistersReadChallenge::Rd, VirtualPolynomial::RdWa),
        ];
        let term = |weight, selector, relation, pair| {
            let mut factors = vec![
                eq_cycle,
                Source::Challenge(ChallengeId::RegistersReadChecking(weight)),
                Source::Opening(OpeningId::virtual_polynomial(selector, relation)),
                registers_val,
            ];
            if pair {
                factors.push(Source::Opening(OpeningId::virtual_polynomial(
                    VirtualPolynomial::Tag,
                    RelationId::RegistersReadReflected,
                )));
            }
            Term {
                coefficient: F::one(),
                factors,
            }
        };
        let mut terms = Vec::from(
            coefficients.map(|(weight, selector)| term(weight, selector, relation, false)),
        );
        if self.pair {
            terms.extend(
                [
                    (RegistersReadChallenge::Rs1Hi, VirtualPolynomial::Rs1Ra),
                    (RegistersReadChallenge::Rs2Hi, VirtualPolynomial::Rs2Ra),
                    (RegistersReadChallenge::RdHi, VirtualPolynomial::RdWa),
                ]
                .map(|(weight, selector)| {
                    term(weight, selector, RelationId::RegistersReadReflected, true)
                }),
            );
        }
        FamilyExpr { terms }
    }
}
