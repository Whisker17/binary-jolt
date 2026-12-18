//! Symbolic address and cycle phases of public bytecode read checking.

use crate::ids::{
    BytecodeAddressDerived, BytecodeChallenge, BytecodeCycleDerived, ChallengeId, CycleWeight,
    DerivedId, FamilyExpr, OpeningId, PolynomialId, RelationId, StaticPolynomial,
    VirtualPolynomial,
};
use crate::public::bytecode::HaltSuccessor;
use binary_jolt_arith::lanes::LaneLayout;
use binary_jolt_arith::{BytecodeRow, Configuration, Variant, SHEET_COLUMNS};
use jolt_field::{JoltField, Ring};
use jolt_protocol_traits::claims::{
    ChallengeDrawError, InputClaims, MissingOpeningValue, NoChallenges, OutputClaims,
    SumcheckChallenges,
};
use jolt_protocol_traits::expr::{challenge, derived, opening, Expr, SymbolicSumcheck};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::ops::{Add, Mul, Range};

/// A consumer claim of `BytecodeReadAddress` after `Kappa`, with its static lane
/// field and its value on the trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BytecodeConsumer {
    /// The `exit` lane used for continuation padding.
    Exit,
    /// The `ADVICE` selector lane, with an advice family (M, Zbc or Xgf128).
    Advice,
    Pair,
    Rs1Reflected,
    Rs2Reflected,
    RdReadReflected,
    RdWriteReflected,
}

/// Whether each family has a producer for its bytecode consumers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FamilyOccupancy {
    /// At least one advice family has a record, so `router.cycles` sends
    /// `Advice(r_3)`.
    pub advice: bool,
    pub bigint: bool,
    pub pair: bool,
}

impl FamilyOccupancy {
    /// Every family empty: each family lane claim is the constant 0 (coverage at `r_3`).
    pub const EMPTY: Self = Self {
        advice: false,
        bigint: false,
        pair: false,
    };
}

impl BytecodeConsumer {
    /// Every consumer claim of a configuration in tag order, sizes ignored.
    fn catalogue(configuration: Configuration) -> impl Iterator<Item = Self> {
        configuration
            .ap()
            .then_some(Self::Exit)
            .into_iter()
            .chain(configuration.adv().then_some(Self::Advice))
    }

    /// The present claims in tag order, each with its coefficient's identifier.
    /// A claim's tag is 17 plus its position in the configuration's catalogue.
    pub fn present(
        configuration: Configuration,
        occupancy: FamilyOccupancy,
    ) -> Vec<(BytecodeChallenge, Self)> {
        Self::catalogue(configuration)
            .chain(
                (configuration.xgf128() && occupancy.pair)
                    .then_some([
                        Self::Pair,
                        Self::Rs1Reflected,
                        Self::Rs2Reflected,
                        Self::RdReadReflected,
                        Self::RdWriteReflected,
                    ])
                    .into_iter()
                    .flatten(),
            )
            .zip(17..)
            .map(|(claim, tag)| (BytecodeChallenge::Consumer(tag), claim))
            .collect()
    }

    /// The opening that produces the claim at `r_3`, when one exists: the
    /// branch router's `exit` or the `router.cycles` advice claim. `Advice`
    /// is 0 when every advice family is empty.
    pub fn producer(self, occupancy: FamilyOccupancy) -> Option<(VirtualPolynomial, RelationId)> {
        match self {
            Self::Exit => Some((VirtualPolynomial::Exit, RelationId::RouterCycleBranch)),
            Self::Advice => occupancy
                .advice
                .then_some((VirtualPolynomial::Advice, RelationId::RouterCycleVariant)),
            Self::Pair => Some((VirtualPolynomial::Tag, RelationId::RegistersReadReflected)),
            Self::Rs1Reflected => {
                Some((VirtualPolynomial::Rs1Ra, RelationId::RegistersReadReflected))
            }
            Self::Rs2Reflected => {
                Some((VirtualPolynomial::Rs2Ra, RelationId::RegistersReadReflected))
            }
            Self::RdReadReflected => {
                Some((VirtualPolynomial::RdWa, RelationId::RegistersReadReflected))
            }
            Self::RdWriteReflected => {
                Some((VirtualPolynomial::RdWa, RelationId::RegistersValReflected))
            }
        }
    }

    /// The claim's lanes in the configured table.
    pub fn lanes(self, layout: &LaneLayout, configuration: Configuration) -> Range<usize> {
        let one = |range: &Range<usize>, offset: usize| {
            let start = range.start + offset;
            start..start + 1
        };
        match self {
            Self::Exit => one(&layout.exit, 0),
            Self::Advice => configuration
                .selector(Variant::ADVICE)
                .map_or(0..0, |selector| one(&layout.variant, selector)),
            Self::Pair => layout.pair.clone(),
            Self::Rs1Reflected
            | Self::Rs2Reflected
            | Self::RdReadReflected
            | Self::RdWriteReflected => 0..0,
        }
    }

    /// The claim's static value on a valid row, as an integer whose bits are
    /// the claim's lanes.
    pub fn row_value(self, row: &BytecodeRow) -> u16 {
        let flag = |value: bool| u16::from(value);
        match self {
            Self::Exit => flag(row.exit),
            Self::Advice => flag(row.variant == Some(Variant::ADVICE)),
            Self::Pair => flag(row.pair),
            Self::Rs1Reflected
            | Self::Rs2Reflected
            | Self::RdReadReflected
            | Self::RdWriteReflected => 0,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct BytecodeReadAddressInputClaims<C> {
    #[opening(Imm, from = RouterCycleVariant)]
    pub imm: C,
    #[opening(FallThroughPC, from = RouterCycleVariant)]
    pub fall_through_pc: C,
    #[opening(PCPlusImm, from = RouterCycleVariant)]
    pub pc_plus_imm: C,
    #[opening(PC, from = RouterCycleVariant)]
    pub pc: C,
    #[opening(NextPC, from = RouterCycleVariant)]
    pub next_pc: C,
    #[opening(Variant, from = RouterCycleVariant)]
    pub variant: C,
    #[opening(ShiftKind, from = RouterCycleShift)]
    pub shift_kind: C,
    #[opening(AccessKind, from = RouterCycleMemory)]
    pub access_kind: C,
    #[opening(KeyKind, from = RouterCycleCompare)]
    pub key_kind: C,
    #[opening(Branch, from = RouterCycleBranch)]
    pub branch: C,
    #[opening(Rs1Ra, from = RegistersReadChecking)]
    pub rs1_ra: C,
    #[opening(Rs2Ra, from = RegistersReadChecking)]
    pub rs2_ra: C,
    #[opening(RdWa, from = RegistersReadChecking)]
    pub rd_wa_read: C,
    #[opening(RdWa, from = RegistersValEvaluation)]
    pub rd_wa_write: C,
    #[opening(Store, from = RegistersValEvaluation)]
    pub store: C,
    /// The `Exit` consumer claim, present when `ap()` is true.
    #[opening(Exit, from = RouterCycleBranch)]
    pub exit: Option<C>,
    /// The `ADVICE` selector lane at `r_3`, sent by `router.cycles` when an
    /// advice family has a record.
    #[opening(Advice, from = RouterCycleVariant)]
    pub advice: Option<C>,
    #[opening(Tag, from = RegistersReadReflected)]
    pub pair: Option<C>,
    #[opening(Rs1Ra, from = RegistersReadReflected)]
    pub rs1_reflected: Option<C>,
    #[opening(Rs2Ra, from = RegistersReadReflected)]
    pub rs2_reflected: Option<C>,
    #[opening(RdWa, from = RegistersReadReflected)]
    pub rd_read_reflected: Option<C>,
    #[opening(RdWa, from = RegistersValReflected)]
    pub rd_write_reflected: Option<C>,
}
/// As opening points, `columns` holds one point, which every column shares; the struct is
/// generic over its cell, so no separate shared-point type is used.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct BytecodeReadAddressOutputClaims<C> {
    pub address_claim: C,
    pub columns: Vec<C>,
}
impl<C> BytecodeReadAddressOutputClaims<C> {
    pub(crate) fn value_refs(&self) -> impl Iterator<Item = &C> {
        std::iter::once(&self.address_claim).chain(&self.columns)
    }

    pub(crate) fn opening_ids(column_count: usize) -> impl Iterator<Item = OpeningId> {
        std::iter::once(OpeningId::virtual_polynomial(
            VirtualPolynomial::BytecodeAddressClaim,
            RelationId::BytecodeReadAddress,
        ))
        .chain((0..column_count).map(Self::column_id))
    }

    pub(crate) fn column_id(y: usize) -> OpeningId {
        OpeningId::static_polynomial(
            StaticPolynomial::BytecodeColumn(y),
            RelationId::BytecodeReadAddress,
        )
    }
}

impl<F: JoltField> OutputClaims<F, OpeningId> for BytecodeReadAddressOutputClaims<F> {
    fn canonical_order(&self) -> Vec<OpeningId> {
        Self::opening_ids(self.columns.len()).collect()
    }

    fn opening_values(&self) -> Vec<F> {
        self.value_refs().copied().collect()
    }

    fn resolve_output(&self, id: &OpeningId) -> Option<F> {
        if id.relation != RelationId::BytecodeReadAddress {
            return None;
        }
        match id.polynomial {
            PolynomialId::Virtual(VirtualPolynomial::BytecodeAddressClaim) => {
                Some(self.address_claim)
            }
            PolynomialId::Static(StaticPolynomial::BytecodeColumn(y)) => {
                self.columns.get(y).copied()
            }
            PolynomialId::Committed(_) | PolynomialId::Virtual(_) | PolynomialId::Static(_) => None,
        }
    }
    fn from_opening_values(
        mut resolve: impl FnMut(&OpeningId) -> Option<F>,
    ) -> Result<Self, MissingOpeningValue<OpeningId>> {
        let id = OpeningId::virtual_polynomial(
            VirtualPolynomial::BytecodeAddressClaim,
            RelationId::BytecodeReadAddress,
        );
        let address_claim = resolve(&id).ok_or(MissingOpeningValue { id })?;
        let columns = (0..SHEET_COLUMNS)
            .map(|y| {
                let id = OpeningId::static_polynomial(
                    StaticPolynomial::BytecodeColumn(y),
                    RelationId::BytecodeReadAddress,
                );
                resolve(&id).ok_or(MissingOpeningValue { id })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            address_claim,
            columns,
        })
    }
}
/// The seventeen native coefficients in tag order, then the consumer
/// coefficients in tag order (`Exit` when present, then the family consumers).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct BytecodeReadAddressChallenges<F> {
    pub imm: F,
    pub fall_through_pc: F,
    pub pc_plus_imm: F,
    pub pc: F,
    pub variant: F,
    pub shift_kind: F,
    pub access_kind: F,
    pub key_kind: F,
    pub branch: F,
    pub rs1_ra: F,
    pub rs2_ra: F,
    pub rd_wa_read: F,
    pub rd_wa_write: F,
    pub store: F,
    pub entry: F,
    pub next: F,
    pub kappa: F,
    pub exit: Option<F>,
    /// The family consumers' coefficients in tag order, each with its identifier.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub family: Vec<(BytecodeChallenge, BytecodeConsumer, F)>,
    /// Always absent in the protocol. Retained for Lean generation.
    pub capture: Option<F>,
    pub straddle: Option<F>,
}

impl<F: Copy> BytecodeReadAddressChallenges<F> {
    /// The consumer claims with their coefficients, in tag order.
    pub fn consumers(&self) -> Vec<(BytecodeConsumer, F)> {
        self.exit
            .map(|exit| (BytecodeConsumer::Exit, exit))
            .into_iter()
            .chain(self.family.iter().map(|&(_, claim, value)| (claim, value)))
            .collect()
    }
}

/// The `Exit` consumer's identifier, the first consumer tag when `ap()` is true.
pub const EXIT_COEFFICIENT: BytecodeChallenge = BytecodeChallenge::Consumer(17);

impl<F: JoltField> SumcheckChallenges<F, ChallengeId> for BytecodeReadAddressChallenges<F> {
    /// Consumes the seventeen native coefficients; the conditional ones stay
    /// absent, and the relation's draw supplies them.
    fn from_transcript_values<I: Iterator<Item = F>>(
        mut values: I,
    ) -> Result<Self, ChallengeDrawError> {
        let mut native = [F::zero(); 17];
        for (populated, slot) in native.iter_mut().enumerate() {
            *slot = values.next().ok_or(ChallengeDrawError::StreamExhausted {
                required: 17,
                populated,
            })?;
        }
        let [imm, fall_through_pc, pc_plus_imm, pc, variant, shift_kind, access_kind, key_kind, branch, rs1_ra, rs2_ra, rd_wa_read, rd_wa_write, store, entry, next, kappa] =
            native;
        Ok(Self {
            imm,
            fall_through_pc,
            pc_plus_imm,
            pc,
            variant,
            shift_kind,
            access_kind,
            key_kind,
            branch,
            rs1_ra,
            rs2_ra,
            rd_wa_read,
            rd_wa_write,
            store,
            entry,
            next,
            kappa,
            exit: None,
            family: Vec::new(),
            capture: None,
            straddle: None,
        })
    }

    fn resolve_challenge(&self, id: &ChallengeId) -> Option<F> {
        let ChallengeId::BytecodeReadAddress(id) = id else {
            return None;
        };
        // Without `Exit` the first consumer tag is a family claim's.
        if let Some(&(_, _, value)) = self.family.iter().find(|(family, _, _)| family == id) {
            return Some(value);
        }
        match id {
            BytecodeChallenge::Imm => Some(self.imm),
            BytecodeChallenge::FallThroughPC => Some(self.fall_through_pc),
            BytecodeChallenge::PCPlusImm => Some(self.pc_plus_imm),
            BytecodeChallenge::PC => Some(self.pc),
            BytecodeChallenge::Variant => Some(self.variant),
            BytecodeChallenge::ShiftKind => Some(self.shift_kind),
            BytecodeChallenge::AccessKind => Some(self.access_kind),
            BytecodeChallenge::KeyKind => Some(self.key_kind),
            BytecodeChallenge::Branch => Some(self.branch),
            BytecodeChallenge::Rs1Ra => Some(self.rs1_ra),
            BytecodeChallenge::Rs2Ra => Some(self.rs2_ra),
            BytecodeChallenge::RdWaRead => Some(self.rd_wa_read),
            BytecodeChallenge::RdWaWrite => Some(self.rd_wa_write),
            BytecodeChallenge::Store => Some(self.store),
            BytecodeChallenge::Entry => Some(self.entry),
            BytecodeChallenge::Next => Some(self.next),
            BytecodeChallenge::Kappa => Some(self.kappa),
            BytecodeChallenge::Consumer(_) if *id == EXIT_COEFFICIENT => self.exit,
            BytecodeChallenge::Capture | BytecodeChallenge::Consumer(_) => None,
        }
    }
}
/// Five address products plus final-PC membership over the public bytecode,
/// with the configuration's consumer claims.
#[derive(Clone)]
pub struct BytecodeReadAddressSymbolic {
    rounds: usize,
    configuration: Configuration,
    /// The claimed panic bit when the membership is the halt predicate.
    pub(crate) halt: Option<bool>,
    /// Decides which family consumers are present; every family is empty by default.
    pub(crate) occupancy: FamilyOccupancy,
    pub(crate) straddle: bool,
}
impl BytecodeReadAddressSymbolic {
    /// Evaluates the terminal formula over either symbolic terms or field values.
    pub(crate) fn output_value<V, E>(
        &self,
        (address_claim, kappa, eq_final): (V, V, V),
        zero: V,
        mut column: impl FnMut(usize) -> Result<V, E>,
        mut halt_coefficient: impl FnMut(u8) -> V,
    ) -> Result<V, E>
    where
        V: Add<Output = V> + Mul<Output = V>,
    {
        let membership = if let Some(panic) = self.halt {
            HaltSuccessor::columns(self.configuration, panic).try_fold(
                zero,
                |sum, (lane, code)| {
                    let value = column(lane)?;
                    Ok::<V, E>(
                        sum + if code == 0 {
                            value
                        } else {
                            value * halt_coefficient(code)
                        },
                    )
                },
            )?
        } else {
            LaneLayout::new(self.configuration)
                .variant
                .try_fold(zero, |sum, lane| Ok::<V, E>(sum + column(lane)?))?
        };
        Ok(address_claim + Self::final_pc_membership(kappa, eq_final, membership))
    }

    /// The final-PC membership summand of the address claim, shared with the prover's
    /// membership pair.
    pub fn final_pc_membership<V: Mul<Output = V>>(kappa: V, eq_final: V, valid: V) -> V {
        kappa * eq_final * valid
    }
}
impl SymbolicSumcheck for BytecodeReadAddressSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = (usize, Configuration);
    type Challenges<F> = BytecodeReadAddressChallenges<F>;
    type Inputs<C> = BytecodeReadAddressInputClaims<C>;
    type Outputs<C> = BytecodeReadAddressOutputClaims<C>;
    fn new((rounds, configuration): Self::Shape) -> Self {
        Self {
            rounds,
            configuration,
            halt: None,
            occupancy: FamilyOccupancy::EMPTY,
            straddle: false,
        }
    }
    fn id() -> RelationId {
        RelationId::BytecodeReadAddress
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        2
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let terms = [
            (
                BytecodeChallenge::Imm,
                VirtualPolynomial::Imm,
                RelationId::RouterCycleVariant,
            ),
            (
                BytecodeChallenge::FallThroughPC,
                VirtualPolynomial::FallThroughPC,
                RelationId::RouterCycleVariant,
            ),
            (
                BytecodeChallenge::PCPlusImm,
                VirtualPolynomial::PCPlusImm,
                RelationId::RouterCycleVariant,
            ),
            (
                BytecodeChallenge::PC,
                VirtualPolynomial::PC,
                RelationId::RouterCycleVariant,
            ),
            (
                BytecodeChallenge::Variant,
                VirtualPolynomial::Variant,
                RelationId::RouterCycleVariant,
            ),
            (
                BytecodeChallenge::ShiftKind,
                VirtualPolynomial::ShiftKind,
                RelationId::RouterCycleShift,
            ),
            (
                BytecodeChallenge::AccessKind,
                VirtualPolynomial::AccessKind,
                RelationId::RouterCycleMemory,
            ),
            (
                BytecodeChallenge::KeyKind,
                VirtualPolynomial::KeyKind,
                RelationId::RouterCycleCompare,
            ),
            (
                BytecodeChallenge::Branch,
                VirtualPolynomial::Branch,
                RelationId::RouterCycleBranch,
            ),
            (
                BytecodeChallenge::Rs1Ra,
                VirtualPolynomial::Rs1Ra,
                RelationId::RegistersReadChecking,
            ),
            (
                BytecodeChallenge::Rs2Ra,
                VirtualPolynomial::Rs2Ra,
                RelationId::RegistersReadChecking,
            ),
            (
                BytecodeChallenge::RdWaRead,
                VirtualPolynomial::RdWa,
                RelationId::RegistersReadChecking,
            ),
            (
                BytecodeChallenge::RdWaWrite,
                VirtualPolynomial::RdWa,
                RelationId::RegistersValEvaluation,
            ),
            (
                BytecodeChallenge::Store,
                VirtualPolynomial::Store,
                RelationId::RegistersValEvaluation,
            ),
            (
                BytecodeChallenge::Next,
                VirtualPolynomial::NextPC,
                RelationId::RouterCycleVariant,
            ),
        ];
        terms
            .into_iter()
            .map(|(coefficient, polynomial, source)| {
                challenge(ChallengeId::BytecodeReadAddress(coefficient))
                    * opening(OpeningId::virtual_polynomial(polynomial, source))
            })
            .fold(Expr::zero(), |sum, term| sum + term)
            + challenge(ChallengeId::BytecodeReadAddress(BytecodeChallenge::Entry))
                * derived(DerivedId::BytecodeReadAddress(
                    BytecodeAddressDerived::EntryPc,
                ))
            + challenge(ChallengeId::BytecodeReadAddress(BytecodeChallenge::Next))
                * derived(DerivedId::BytecodeReadAddress(
                    BytecodeAddressDerived::FinalPc,
                ))
            + challenge(ChallengeId::BytecodeReadAddress(BytecodeChallenge::Kappa))
            + BytecodeConsumer::present(self.configuration, self.occupancy)
                .into_iter()
                .filter_map(|(coefficient, claim)| {
                    let (polynomial, source) = claim.producer(self.occupancy)?;
                    Some(consumer(coefficient, polynomial, source))
                })
                .reduce(|sum, term| sum + term)
                .unwrap_or_else(Expr::zero)
            + if self.straddle {
                derived(DerivedId::BytecodeReadAddress(
                    BytecodeAddressDerived::StraddleFold,
                ))
            } else {
                Expr::zero()
            }
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let address = opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::BytecodeAddressClaim,
            RelationId::BytecodeReadAddress,
        ));
        let kappa = challenge(ChallengeId::BytecodeReadAddress(BytecodeChallenge::Kappa));
        let eq_final = derived(DerivedId::BytecodeReadAddress(
            BytecodeAddressDerived::EqFinal,
        ));
        match self.output_value(
            (address, kappa, eq_final),
            Expr::zero(),
            |lane| {
                Ok::<_, Infallible>(opening(BytecodeReadAddressOutputClaims::<F>::column_id(
                    lane,
                )))
            },
            |code| {
                derived(DerivedId::BytecodeReadAddress(
                    BytecodeAddressDerived::HaltCoefficient(code),
                ))
            },
        ) {
            Ok(expression) => expression,
            Err(never) => match never {},
        }
    }
}

/// A present consumer's input term `c · claim`.
fn consumer<F: Ring>(
    coefficient: BytecodeChallenge,
    claim: VirtualPolynomial,
    source: RelationId,
) -> FamilyExpr<F> {
    challenge(ChallengeId::BytecodeReadAddress(coefficient))
        * opening(OpeningId::virtual_polynomial(claim, source))
}

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct BytecodeReadCycleInputClaims<C> {
    #[opening(BytecodeAddressClaim, from = BytecodeReadAddress)]
    pub address_claim: C,
}
#[derive(Clone, Debug, PartialEq, Eq, OutputClaims, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
#[relation(BytecodeReadCycle)]
pub struct BytecodeReadCycleOutputClaims<C> {
    #[opening(BytecodeRaChunk)]
    pub chunks: Vec<C>,
    /// Always absent. Retained for Lean generation and the prover tail.
    #[opening(RamAddress)]
    pub ram_address: Option<C>,
}
pub type BytecodeReadCycleChallenges<F> = NoChallenges<F>;
/// The cycle summand is a weighted cycle selector times the address-chunk product.
#[derive(Clone)]
pub struct BytecodeReadCycleSymbolic {
    rounds: usize,
    chunks: usize,
}

impl SymbolicSumcheck for BytecodeReadCycleSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = (usize, usize);
    type Challenges<F> = BytecodeReadCycleChallenges<F>;
    type Inputs<C> = BytecodeReadCycleInputClaims<C>;
    type Outputs<C> = BytecodeReadCycleOutputClaims<C>;
    fn new((rounds, chunks): Self::Shape) -> Self {
        Self { rounds, chunks }
    }
    fn id() -> RelationId {
        RelationId::BytecodeReadCycle
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        self.chunks + 1
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::BytecodeAddressClaim,
            RelationId::BytecodeReadAddress,
        ))
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let product = (0..self.chunks)
            .map(|chunk| {
                opening(OpeningId::virtual_polynomial(
                    VirtualPolynomial::BytecodeRaChunk(chunk),
                    RelationId::BytecodeReadCycle,
                ))
            })
            .fold(Expr::one(), |product, chunk| product * chunk);
        [
            CycleWeight::Router,
            CycleWeight::Read,
            CycleWeight::Val,
            CycleWeight::Entry,
            CycleWeight::Next,
        ]
        .into_iter()
        .map(|weight| {
            derived(DerivedId::BytecodeReadCycle(
                BytecodeCycleDerived::BytecodeFold(weight),
            )) * derived(DerivedId::BytecodeReadCycle(BytecodeCycleDerived::Weight(
                weight,
            ))) * product.clone()
        })
        .fold(Expr::zero(), |sum, term| sum + term)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "the script comparison fails by assertions"
)]
mod tests {
    use super::{BytecodeConsumer, FamilyOccupancy};
    use crate::ids::BytecodeChallenge;
    use binary_jolt_arith::Configuration;
    use std::path::Path;
    use std::process::Command;

    fn script_name(claim: BytecodeConsumer) -> String {
        format!("{claim:?}")
    }

    // keep: (d) bytecode consumer challenge tags across add-ons
    #[test]
    fn bigint_port_keys_add_only_the_exit_and_advice_consumers() {
        use binary_jolt_arith::Addon;

        let occupied = FamilyOccupancy {
            advice: true,
            bigint: true,
            pair: false,
        };
        for previous in Configuration::ALL {
            let configuration = previous.with(Addon::Xbigint);
            let new = BytecodeConsumer::present(configuration, occupied);
            assert_eq!(new.len(), configuration.consumer_tags());
            assert_eq!(
                new,
                [
                    (BytecodeChallenge::Consumer(17), BytecodeConsumer::Exit),
                    (BytecodeChallenge::Consumer(18), BytecodeConsumer::Advice),
                ]
            );
        }
    }

    // keep: (d) bytecode consumer presence and tags match the sizing model
    #[test]
    fn consumer_tags_and_presence_match_the_sizing_script() {
        let program = r"
from scripts.binary_jolt_configuration_counts import Configuration, active_consumers
for c in map(Configuration, range(32)):
    for occupied in (0, 1):
        e = {k: occupied if k != 3 else 0 for _, k in c.families}
        m_counts = (occupied,) if c.has('m') else ()
        print(c.mask, *[f'{t}:{n}' for t, n, _ in active_consumers(c, e, m_counts)])
";
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let output = Command::new("python3")
            .args(["-B", "-c", program])
            .current_dir(root)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        let cases = Configuration::ALL
            .into_iter()
            .flat_map(|config| [(config, false), (config, true)]);
        assert_eq!(text.lines().count(), 2 * Configuration::ALL.len());
        let mut tags = 0;
        for (row, (configuration, occupied)) in text.lines().zip(cases) {
            let occupancy = FamilyOccupancy {
                advice: occupied && configuration.adv(),
                bigint: false,
                pair: occupied && configuration.xgf128(),
            };
            let mut actual = vec![configuration.mask().to_string()];
            for (id, claim) in BytecodeConsumer::present(configuration, occupancy) {
                let BytecodeChallenge::Consumer(tag) = id else {
                    panic!("{id:?} is not a consumer coefficient");
                };
                actual.push(format!("{tag}:{}", script_name(claim)));
                tags += 1;
            }
            assert_eq!(
                row.split_whitespace().collect::<Vec<_>>(),
                actual,
                "{configuration} occupied={occupied}"
            );
        }
        assert!(tags > 0);
    }
}
