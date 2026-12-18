//! Symbolic cycle reductions of the five binary-field RV64I routers.

use crate::ids::{
    ChallengeId, CommittedPolynomial, DerivedId, FamilyExpr, OpeningId, RelationId, Router,
    RouterCycleDerived, VirtualPolynomial,
};
use binary_jolt_arith::Configuration;
use jolt_field::{JoltField, Ring};
use jolt_protocol_traits::claims::{InputClaims, MissingOpeningValue, NoChallenges, OutputClaims};
use jolt_protocol_traits::expr::{derived, opening, Expr, SymbolicSumcheck};
use serde::{Deserialize, Serialize};
pub mod ports;

// Optional endpoint cells follow the layout; OutputClaims derive requires fixed opening sets.
macro_rules! configured_outputs {
    ($name:ident, { $($field:ident => $id:expr),+ $(,)? }, { $($optional:ident => $optional_id:expr),+ $(,)? }) => {
        impl<F: JoltField> OutputClaims<F, OpeningId> for $name<F> {
            fn canonical_order(&self) -> Vec<OpeningId> {
                vec![$($id),+].into_iter()
                    $(.chain(self.$optional.as_ref().map(|_| $optional_id)))+
                    .collect()
            }
            fn resolve_output(&self, id: &OpeningId) -> Option<F> {
                $(if *id == $id { return Some(self.$field); })+
                $(if *id == $optional_id { return self.$optional; })+
                None
            }
            fn from_opening_values(mut resolve: impl FnMut(&OpeningId) -> Option<F>) -> Result<Self, MissingOpeningValue<OpeningId>> {
                Ok(Self {
                    $($field: resolve(&$id).ok_or(MissingOpeningValue { id: $id })?),+,
                    $($optional: resolve(&$optional_id)),+
                })
            }
        }
    };
}

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RouterCycleVariantInputClaims<C> {
    #[opening(RouterFold(Router::Variant), from = RouterShort)]
    pub fold: C,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct RouterCycleVariantOutputClaims<C> {
    pub rs1_value: C,
    pub rs2_value: C,
    pub rd_pre_value: C,
    pub imm: C,
    pub fall_through_pc: C,
    pub pc_plus_imm: C,
    pub pc: C,
    pub next_pc: C,
    pub variant_bits: C,
    pub variant: C,
    /// Always absent in configured proofs. Retained for Lean generation and router proving.
    pub capture: Option<C>,
    /// `Advice(r_3)`, the `ADVICE` selector lane at the cycle point, present
    /// when an advice family has a record. It is a wire value outside the
    /// summand, read by the links, the BitZ bridge and the advice coverage
    /// equation.
    pub advice: Option<C>,
    pub straddle_load: Option<C>,
    pub straddle_store: Option<C>,
}

#[derive(Clone)]
pub struct RouterCycleVariantSymbolic {
    rounds: usize,
    pub(crate) straddle: [bool; 2],
}

impl SymbolicSumcheck for RouterCycleVariantSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = usize;
    type Challenges<F> = NoChallenges<F>;
    type Inputs<C> = RouterCycleVariantInputClaims<C>;
    type Outputs<C> = RouterCycleVariantOutputClaims<C>;

    fn new(rounds: Self::Shape) -> Self {
        Self {
            rounds,
            straddle: [false; 2],
        }
    }
    fn id() -> RelationId {
        RelationId::RouterCycleVariant
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        3
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::RouterFold(Router::Variant),
            RelationId::RouterShort,
        ))
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let eq_cycle = derived(DerivedId::RouterCycle(
            Router::Variant,
            RouterCycleDerived::EqCycle,
        ));
        let words = [
            VirtualPolynomial::Rs1Value,
            VirtualPolynomial::Rs2Value,
            VirtualPolynomial::RdPreValue,
            VirtualPolynomial::Imm,
            VirtualPolynomial::FallThroughPC,
            VirtualPolynomial::PCPlusImm,
            VirtualPolynomial::PC,
            VirtualPolynomial::NextPC,
        ];
        let source = words.into_iter().enumerate().map(|(n, polynomial)| {
            derived(DerivedId::RouterCycle(
                Router::Variant,
                RouterCycleDerived::WordWeight(n),
            )) * opening(OpeningId::virtual_polynomial(
                polynomial,
                RelationId::RouterCycleVariant,
            ))
        });
        let counts = self
            .straddle
            .into_iter()
            .enumerate()
            .filter(|(_, present)| *present)
            .map(|(family, _)| {
                derived(DerivedId::RouterCycle(
                    Router::Variant,
                    RouterCycleDerived::CountWeight(family),
                )) * opening(OpeningId::virtual_polynomial(
                    VirtualPolynomial::StraddleCount(family),
                    RelationId::RouterCycleVariant,
                ))
            });
        let source = source
            .chain(counts)
            .fold(Expr::zero(), |sum, term| sum + term);
        eq_cycle
            * (source
                + opening(OpeningId::committed(
                    CommittedPolynomial::VariantBits,
                    RelationId::RouterCycleVariant,
                ))
                + derived(DerivedId::RouterCycle(
                    Router::Variant,
                    RouterCycleDerived::OneWeight,
                )))
            * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::Variant,
                RelationId::RouterCycleVariant,
            ))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RouterCycleShiftInputClaims<C> {
    #[opening(RouterFold(Router::Shift), from = RouterShort)]
    pub fold: C,
}

#[derive(Clone, Debug, PartialEq, Eq, OutputClaims, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
#[relation(RouterCycleShift)]
pub struct RouterCycleShiftOutputClaims<C> {
    #[opening(Rs2Value)]
    pub rs2_value: C,
    #[opening(ShiftKind)]
    pub shift_kind: C,
    #[opening(committed = PosRa0)]
    pub pos_ra_0: C,
    #[opening(committed = PosRa1)]
    pub pos_ra_1: C,
}

#[derive(Clone)]
pub struct RouterCycleShiftSymbolic {
    rounds: usize,
}

impl SymbolicSumcheck for RouterCycleShiftSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = usize;
    type Challenges<F> = NoChallenges<F>;
    type Inputs<C> = RouterCycleShiftInputClaims<C>;
    type Outputs<C> = RouterCycleShiftOutputClaims<C>;

    fn new(rounds: usize) -> Self {
        Self { rounds }
    }
    fn id() -> RelationId {
        RelationId::RouterCycleShift
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        5
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::RouterFold(Router::Shift),
            RelationId::RouterShort,
        ))
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let eq_cycle = derived(DerivedId::RouterCycle(
            Router::Shift,
            RouterCycleDerived::EqCycle,
        ));
        eq_cycle
            * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::Rs2Value,
                RelationId::RouterCycleShift,
            ))
            * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::ShiftKind,
                RelationId::RouterCycleShift,
            ))
            * opening(OpeningId::committed(
                CommittedPolynomial::PosRa0,
                RelationId::RouterCycleShift,
            ))
            * opening(OpeningId::committed(
                CommittedPolynomial::PosRa1,
                RelationId::RouterCycleShift,
            ))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RouterCycleMemoryInputClaims<C> {
    #[opening(RouterFold(Router::Memory), from = RouterShort)]
    pub fold: C,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct RouterCycleMemoryOutputClaims<C> {
    pub ram_read_value: C,
    pub rd_pre_value: C,
    pub access_kind: C,
    pub pos_ra_0: C,
    /// `Inc(r_bit, r_3)` on a Zicclsm key. The
    /// Memory member owns the wire cell and every link's `inc_link` aliases
    /// it; `BitsReduction`'s `IncLink` claim reduces it.
    pub inc: Option<C>,
}

#[derive(Clone)]
pub struct RouterCycleMemorySymbolic {
    rounds: usize,
    pub(crate) straddle_load: bool,
}

impl SymbolicSumcheck for RouterCycleMemorySymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = (usize, Configuration);
    type Challenges<F> = NoChallenges<F>;
    type Inputs<C> = RouterCycleMemoryInputClaims<C>;
    type Outputs<C> = RouterCycleMemoryOutputClaims<C>;

    fn new((rounds, _): Self::Shape) -> Self {
        Self {
            rounds,
            straddle_load: false,
        }
    }
    fn id() -> RelationId {
        RelationId::RouterCycleMemory
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        4
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::RouterFold(Router::Memory),
            RelationId::RouterShort,
        ))
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let eq_cycle = derived(DerivedId::RouterCycle(
            Router::Memory,
            RouterCycleDerived::EqCycle,
        ));
        let extra = if self.straddle_load {
            derived(DerivedId::RouterCycle(
                Router::Memory,
                RouterCycleDerived::WordWeight(2),
            )) * opening(OpeningId::committed(
                CommittedPolynomial::Inc,
                RelationId::RouterCycleMemory,
            ))
        } else {
            Expr::zero()
        };
        eq_cycle
            * (extra
                + derived(DerivedId::RouterCycle(
                    Router::Memory,
                    RouterCycleDerived::WordWeight(0),
                )) * opening(OpeningId::virtual_polynomial(
                    VirtualPolynomial::RamReadValue,
                    RelationId::RouterCycleMemory,
                ))
                + derived(DerivedId::RouterCycle(
                    Router::Memory,
                    RouterCycleDerived::WordWeight(1),
                )) * opening(OpeningId::virtual_polynomial(
                    VirtualPolynomial::RdPreValue,
                    RelationId::RouterCycleMemory,
                )))
            * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::AccessKind,
                RelationId::RouterCycleMemory,
            ))
            * opening(OpeningId::committed(
                CommittedPolynomial::PosRa0,
                RelationId::RouterCycleMemory,
            ))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RouterCycleCompareInputClaims<C> {
    #[opening(RouterFold(Router::Compare), from = RouterShort)]
    pub fold: C,
}

#[derive(Clone, Debug, PartialEq, Eq, OutputClaims, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
#[relation(RouterCycleCompare)]
pub struct RouterCycleCompareOutputClaims<C> {
    #[opening(Rs1Value)]
    pub rs1_value: C,
    #[opening(Rs2Value)]
    pub rs2_value: C,
    #[opening(Imm)]
    pub imm: C,
    #[opening(KeyKind)]
    pub key_kind: C,
    #[opening(committed = PosRa0)]
    pub pos_ra_0: C,
    #[opening(committed = PosRa1)]
    pub pos_ra_1: C,
}

#[derive(Clone)]
pub struct RouterCycleCompareSymbolic {
    rounds: usize,
}

impl SymbolicSumcheck for RouterCycleCompareSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = usize;
    type Challenges<F> = NoChallenges<F>;
    type Inputs<C> = RouterCycleCompareInputClaims<C>;
    type Outputs<C> = RouterCycleCompareOutputClaims<C>;

    fn new(rounds: usize) -> Self {
        Self { rounds }
    }
    fn id() -> RelationId {
        RelationId::RouterCycleCompare
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        5
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::RouterFold(Router::Compare),
            RelationId::RouterShort,
        ))
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let eq_cycle = derived(DerivedId::RouterCycle(
            Router::Compare,
            RouterCycleDerived::EqCycle,
        ));
        eq_cycle
            * (derived(DerivedId::RouterCycle(
                Router::Compare,
                RouterCycleDerived::WordWeight(0),
            )) * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::Rs1Value,
                RelationId::RouterCycleCompare,
            )) + derived(DerivedId::RouterCycle(
                Router::Compare,
                RouterCycleDerived::WordWeight(1),
            )) * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::Rs2Value,
                RelationId::RouterCycleCompare,
            )) + derived(DerivedId::RouterCycle(
                Router::Compare,
                RouterCycleDerived::WordWeight(2),
            )) * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::Imm,
                RelationId::RouterCycleCompare,
            )) + derived(DerivedId::RouterCycle(
                Router::Compare,
                RouterCycleDerived::OneWeight,
            )))
            * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::KeyKind,
                RelationId::RouterCycleCompare,
            ))
            * opening(OpeningId::committed(
                CommittedPolynomial::PosRa0,
                RelationId::RouterCycleCompare,
            ))
            * opening(OpeningId::committed(
                CommittedPolynomial::PosRa1,
                RelationId::RouterCycleCompare,
            ))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RouterCycleBranchInputClaims<C> {
    #[opening(RouterFold(Router::Branch), from = RouterShort)]
    pub fold: C,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct RouterCycleBranchOutputClaims<C> {
    pub fall_through_pc: C,
    pub pc_plus_imm: C,
    pub branch: C,
    pub should_branch: C,
    pub exit: Option<C>,
}

#[derive(Clone)]
pub struct RouterCycleBranchSymbolic {
    rounds: usize,
    configuration: Configuration,
}

impl SymbolicSumcheck for RouterCycleBranchSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = (usize, Configuration);
    type Challenges<F> = NoChallenges<F>;
    type Inputs<C> = RouterCycleBranchInputClaims<C>;
    type Outputs<C> = RouterCycleBranchOutputClaims<C>;

    fn new((rounds, configuration): Self::Shape) -> Self {
        Self {
            rounds,
            configuration,
        }
    }
    fn id() -> RelationId {
        RelationId::RouterCycleBranch
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        4
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::RouterFold(Router::Branch),
            RelationId::RouterShort,
        ))
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let eq_cycle = derived(DerivedId::RouterCycle(
            Router::Branch,
            RouterCycleDerived::EqCycle,
        ));
        let exit = if self.configuration.ap() {
            opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::Exit,
                RelationId::RouterCycleBranch,
            ))
        } else {
            Expr::zero()
        };
        eq_cycle
            * (derived(DerivedId::RouterCycle(
                Router::Branch,
                RouterCycleDerived::WordWeight(0),
            )) * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::FallThroughPC,
                RelationId::RouterCycleBranch,
            )) + derived(DerivedId::RouterCycle(
                Router::Branch,
                RouterCycleDerived::WordWeight(1),
            )) * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::PCPlusImm,
                RelationId::RouterCycleBranch,
            )))
            * (opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::Branch,
                RelationId::RouterCycleBranch,
            )) * opening(OpeningId::committed(
                CommittedPolynomial::ShouldBranch,
                RelationId::RouterCycleBranch,
            )) + exit)
    }
}

configured_outputs!(RouterCycleVariantOutputClaims, {
    rs1_value => OpeningId::virtual_polynomial(VirtualPolynomial::Rs1Value, RelationId::RouterCycleVariant),
    rs2_value => OpeningId::virtual_polynomial(VirtualPolynomial::Rs2Value, RelationId::RouterCycleVariant),
    rd_pre_value => OpeningId::virtual_polynomial(VirtualPolynomial::RdPreValue, RelationId::RouterCycleVariant),
    imm => OpeningId::virtual_polynomial(VirtualPolynomial::Imm, RelationId::RouterCycleVariant),
    fall_through_pc => OpeningId::virtual_polynomial(VirtualPolynomial::FallThroughPC, RelationId::RouterCycleVariant),
    pc_plus_imm => OpeningId::virtual_polynomial(VirtualPolynomial::PCPlusImm, RelationId::RouterCycleVariant),
    pc => OpeningId::virtual_polynomial(VirtualPolynomial::PC, RelationId::RouterCycleVariant),
    next_pc => OpeningId::virtual_polynomial(VirtualPolynomial::NextPC, RelationId::RouterCycleVariant),
    variant_bits => OpeningId::committed(CommittedPolynomial::VariantBits, RelationId::RouterCycleVariant),
    variant => OpeningId::virtual_polynomial(VirtualPolynomial::Variant, RelationId::RouterCycleVariant)
}, {
    capture => OpeningId::virtual_polynomial(VirtualPolynomial::Capture, RelationId::RouterCycleVariant),
    advice => OpeningId::virtual_polynomial(VirtualPolynomial::Advice, RelationId::RouterCycleVariant),
    straddle_load => OpeningId::virtual_polynomial(VirtualPolynomial::StraddleCount(0), RelationId::RouterCycleVariant),
    straddle_store => OpeningId::virtual_polynomial(VirtualPolynomial::StraddleCount(1), RelationId::RouterCycleVariant)
});

configured_outputs!(RouterCycleMemoryOutputClaims, {
    ram_read_value => OpeningId::virtual_polynomial(VirtualPolynomial::RamReadValue, RelationId::RouterCycleMemory),
    rd_pre_value => OpeningId::virtual_polynomial(VirtualPolynomial::RdPreValue, RelationId::RouterCycleMemory),
    access_kind => OpeningId::virtual_polynomial(VirtualPolynomial::AccessKind, RelationId::RouterCycleMemory),
    pos_ra_0 => OpeningId::committed(CommittedPolynomial::PosRa0, RelationId::RouterCycleMemory)
}, {
    inc => OpeningId::committed(CommittedPolynomial::Inc, RelationId::RouterCycleMemory)
});

configured_outputs!(RouterCycleBranchOutputClaims, {
    fall_through_pc => OpeningId::virtual_polynomial(VirtualPolynomial::FallThroughPC, RelationId::RouterCycleBranch),
    pc_plus_imm => OpeningId::virtual_polynomial(VirtualPolynomial::PCPlusImm, RelationId::RouterCycleBranch),
    branch => OpeningId::virtual_polynomial(VirtualPolynomial::Branch, RelationId::RouterCycleBranch),
    should_branch => OpeningId::committed(CommittedPolynomial::ShouldBranch, RelationId::RouterCycleBranch)
}, {
    exit => OpeningId::virtual_polynomial(VirtualPolynomial::Exit, RelationId::RouterCycleBranch)
});
