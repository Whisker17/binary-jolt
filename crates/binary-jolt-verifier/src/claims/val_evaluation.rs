//! Value evaluation reduces each memory's endpoint states to its cycle updates.
//! In characteristic two, with `U(j)` the update of cycle `j`, it proves the
//! read identity `Val(r_4) + Initial = sum_j lt(j,r_4) U(j)` and the final
//! identity `Final + Initial = sum_j U(j)` together: the input claim is
//! `c_Val (Val + Initial) + c_Final (Final + Initial)` and the cycle weight is
//! `c_Val lt(j,r_4) + c_Final`.
//!
//! - Registers: `Val` is `RegistersVal`, `Initial` is `RegistersInitial`,
//!   `Final` is `RegistersFinal`, and `U = RdWa (1 + Store) Inc`.
//! - RAM: `Val` is `RamVal`; `Initial` is `RamInitialInput + RamInitialImage`,
//!   or `RamInitialSnapshot` with an incoming continuation; `Final` is
//!   `RamFinal`, or `RamFinalSnapshot` with an outgoing continuation; and
//!   `U = RamRa Store Inc + sum_P WA_P`.

use crate::ids::{
    ChallengeId, CommittedPolynomial, DerivedId, FamilyExpr, OpeningId, RamValChallenge,
    RamValEvaluationDerived, RegistersValChallenge, RelationId, ValEvaluationDerived,
    VirtualPolynomial,
};
use jolt_field::Ring;
use jolt_protocol_traits::claims::{InputClaims, OutputClaims, SumcheckChallenges};
use jolt_protocol_traits::expr::{challenge, derived, opening, SymbolicSumcheck};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RegistersValEvaluationInputClaims<C> {
    #[opening(RegistersVal, from = RegistersReadChecking)]
    pub registers_val: C,
}
#[derive(Clone, Debug, PartialEq, Eq, OutputClaims, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RegistersValEvaluationOutputClaims<C> {
    #[opening(RdWa, from = RegistersValEvaluation)]
    pub rd_wa: C,
    #[opening(Store, from = RegistersValEvaluation)]
    pub store: C,
    #[opening(committed = Inc, from = RegistersValEvaluation)]
    pub inc: C,
    #[opening(RdWa, from = RegistersValReflected)]
    pub rd_reflected: Option<C>,
    #[opening(LinkTable, from = RegistersValReflected)]
    pub inc_hi: Option<C>,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RamValEvaluationInputClaims<C> {
    #[opening(RamVal, from = RamReadChecking)]
    pub ram_val: C,
    #[opening(RamFinal, from = RamOutputCheck)]
    pub ram_final: C,
    #[opening(RamInitialImage, from = ImageInitEval)]
    pub ram_initial_image: C,
}
#[derive(Clone, Debug, PartialEq, Eq, OutputClaims, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
#[relation(RamValEvaluation)]
pub struct RamValEvaluationOutputClaims<C> {
    #[opening(RamRa)]
    pub ram_ra: C,
    #[opening(Store)]
    pub store: C,
    #[opening(committed = Inc)]
    pub inc: C,
    /// `WA_P(a_ram,r_bit,r_5)` per writing port family, in the port plan's order.
    #[opening(RamPortWa)]
    pub port_wa: Vec<C>,
}
impl<C> RamValEvaluationOutputClaims<C> {
    /// The claims of a key without port families.
    pub fn native(ram_ra: C, store: C, inc: C) -> Self {
        Self {
            ram_ra,
            store,
            inc,
            port_wa: Vec::new(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, SumcheckChallenges)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RamValEvaluationChallenges<F> {
    #[challenge(RamValChallenge::Val)]
    pub val_coefficient: F,
    #[challenge(RamValChallenge::Final)]
    pub final_coefficient: F,
}

#[derive(Clone, Debug, PartialEq, Eq, SumcheckChallenges)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RegistersValEvaluationChallenges<F> {
    #[challenge(RegistersValChallenge::Val)]
    pub val_coefficient: F,
    #[challenge(RegistersValChallenge::Final)]
    pub final_coefficient: F,
}

/// The register relation. Without an outgoing endpoint `c_Val` and `c_Final`
/// are the constants one and zero, which leave the read identity alone.
#[derive(Clone)]
pub struct RegistersValEvaluationSymbolic {
    rounds: usize,
    pub(crate) pair: bool,
}
impl SymbolicSumcheck for RegistersValEvaluationSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = usize;
    type Challenges<F> = RegistersValEvaluationChallenges<F>;
    type Inputs<C> = RegistersValEvaluationInputClaims<C>;
    type Outputs<C> = RegistersValEvaluationOutputClaims<C>;
    fn new(rounds: usize) -> Self {
        Self {
            rounds,
            pair: false,
        }
    }
    fn id() -> RelationId {
        RelationId::RegistersValEvaluation
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        4
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let val = challenge(ChallengeId::RegistersValEvaluation(
            RegistersValChallenge::Val,
        ));
        let final_coefficient = challenge(ChallengeId::RegistersValEvaluation(
            RegistersValChallenge::Final,
        ));
        let init = derived(DerivedId::RegistersValEvaluation(
            ValEvaluationDerived::RegistersInitial,
        ));
        let final_eval = derived(DerivedId::RegistersValEvaluation(
            ValEvaluationDerived::RegistersFinal,
        ));
        val.clone()
            * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::RegistersVal,
                RelationId::RegistersReadChecking,
            ))
            + val * init.clone()
            + final_coefficient.clone() * final_eval
            + final_coefficient * init
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let lt = derived(DerivedId::RegistersValEvaluation(ValEvaluationDerived::Lt));
        let rd = opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::RdWa,
            Self::id(),
        ));
        let store = opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::Store,
            Self::id(),
        ));
        let inc = opening(OpeningId::committed(CommittedPolynomial::Inc, Self::id()));
        let val = challenge(ChallengeId::RegistersValEvaluation(
            RegistersValChallenge::Val,
        ));
        let final_coefficient = challenge(ChallengeId::RegistersValEvaluation(
            RegistersValChallenge::Final,
        ));
        let weight = val * lt + final_coefficient;
        let native = weight.clone() * rd.clone() * inc.clone() + weight.clone() * rd * store * inc;
        if self.pair {
            native
                + weight
                    * opening(OpeningId::virtual_polynomial(
                        VirtualPolynomial::RdWa,
                        RelationId::RegistersValReflected,
                    ))
                    * opening(OpeningId::virtual_polynomial(
                        VirtualPolynomial::LinkTable,
                        RelationId::RegistersValReflected,
                    ))
        } else {
            native
        }
    }
}
/// The RAM relation, with the protected-store term `c_Val w eq(r_4,j) Store Inc`
/// when batch `memory.read` protects words.
#[derive(Clone)]
pub struct RamValEvaluationSymbolic {
    rounds: usize,
    snapshot_input: bool,
    snapshot_output: bool,
    protection: bool,
    port_writes: usize,
}
impl RamValEvaluationSymbolic {
    pub fn with_protection(mut self) -> Self {
        self.protection = true;
        self
    }

    /// Adds `(γ_V lt + γ_F) WA_P` per writing family.
    pub(crate) fn with_port_writes(mut self, port_writes: usize) -> Self {
        self.port_writes = port_writes;
        self
    }

    pub fn with_snapshots(mut self, input: bool, output: bool) -> Self {
        self.snapshot_input = input;
        self.snapshot_output = output;
        self
    }
}
impl SymbolicSumcheck for RamValEvaluationSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = usize;
    type Challenges<F> = RamValEvaluationChallenges<F>;
    type Inputs<C> = RamValEvaluationInputClaims<C>;
    type Outputs<C> = RamValEvaluationOutputClaims<C>;
    fn new(rounds: usize) -> Self {
        Self {
            rounds,
            snapshot_input: false,
            snapshot_output: false,
            protection: false,
            port_writes: 0,
        }
    }
    fn id() -> RelationId {
        RelationId::RamValEvaluation
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        4
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let val = challenge(ChallengeId::RamValEvaluation(RamValChallenge::Val));
        let final_coefficient = challenge(ChallengeId::RamValEvaluation(RamValChallenge::Final));
        let init = if self.snapshot_input {
            derived(DerivedId::RamValEvaluation(
                RamValEvaluationDerived::RamInitialSnapshot,
            ))
        } else {
            derived(DerivedId::RamValEvaluation(
                RamValEvaluationDerived::RamInitialInput,
            )) + opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::RamInitialImage,
                RelationId::ImageInitEval,
            ))
        };
        let final_eval = if self.snapshot_output {
            derived(DerivedId::RamValEvaluation(
                RamValEvaluationDerived::RamFinalSnapshot,
            ))
        } else {
            opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::RamFinal,
                RelationId::RamOutputCheck,
            ))
        };
        val.clone()
            * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::RamVal,
                RelationId::RamReadChecking,
            ))
            + val * init.clone()
            + final_coefficient.clone() * final_eval
            + final_coefficient * init
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let val = challenge(ChallengeId::RamValEvaluation(RamValChallenge::Val));
        let final_coefficient = challenge(ChallengeId::RamValEvaluation(RamValChallenge::Final));
        let lt = derived(DerivedId::RamValEvaluation(RamValEvaluationDerived::Lt));
        let ra = opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::RamRa,
            Self::id(),
        ));
        let store = opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::Store,
            Self::id(),
        ));
        let inc = opening(OpeningId::committed(CommittedPolynomial::Inc, Self::id()));
        let mut native = val.clone() * lt.clone() * ra.clone() * store.clone() * inc.clone()
            + final_coefficient.clone() * ra * store.clone() * inc.clone();
        if let Some(writes) = (0..self.port_writes)
            .map(|i| {
                opening(OpeningId::virtual_polynomial(
                    VirtualPolynomial::RamPortWa(i),
                    Self::id(),
                ))
            })
            .reduce(|sum, share| sum + share)
        {
            native = native + (val.clone() * lt + final_coefficient) * writes;
        }
        if self.protection {
            native
                + val
                    * derived(DerivedId::RamValEvaluation(
                        RamValEvaluationDerived::ProtectionWeight,
                    ))
                    * derived(DerivedId::RamValEvaluation(
                        RamValEvaluationDerived::EqReadCycle,
                    ))
                    * store
                    * inc
        } else {
            native
        }
    }
}
