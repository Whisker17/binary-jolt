//! Symbolic ram read checking over the binary field.

use crate::ids::{
    ChallengeId, DerivedId, FamilyExpr, OpeningId, ReadCheckingDerived, RelationId,
    VirtualPolynomial,
};
use jolt_field::Ring;
use jolt_protocol_traits::claims::{InputClaims, NoChallenges, OutputClaims};
use jolt_protocol_traits::expr::{derived, opening, SymbolicSumcheck};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RamReadCheckingInputClaims<C> {
    #[opening(RamReadValue, from = RouterCycleMemory)]
    pub ram_read_value: C,
}

#[derive(Clone, Debug, PartialEq, Eq, OutputClaims, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
#[relation(RamReadChecking)]
pub struct RamReadCheckingOutputClaims<C> {
    #[opening(RamRa)]
    pub ram_ra: C,
    #[opening(RamVal)]
    pub ram_val: C,
    /// `RA_P(a_ram,r_4)` per reading port family, in the port plan's order.
    #[opening(RamPortRa)]
    pub port_ra: Vec<C>,
    /// `WA_P(a_ram,b,r_4)` per writing port family; empty when the relation
    /// carries no protection.
    #[opening(RamPortWa)]
    pub port_wa: Vec<C>,
}

impl<C> RamReadCheckingOutputClaims<C> {
    /// The claims of a key without port families.
    pub fn native(ram_ra: C, ram_val: C) -> Self {
        Self {
            ram_ra,
            ram_val,
            port_ra: Vec::new(),
            port_wa: Vec::new(),
        }
    }
}

pub type RamReadCheckingChallenges<F> = NoChallenges<F>;

#[derive(Clone)]
pub struct RamReadCheckingSymbolic {
    rounds: usize,
    port_reads: usize,
    protected_port_writes: usize,
}
impl RamReadCheckingSymbolic {
    /// Adds `z_port`, one `RA_P Z` term per reading family and, under
    /// protection, `γ eq(r_3,j) eq(q,k) C(k) WA_P` per writing family.
    pub(crate) fn with_port_counts(
        mut self,
        port_reads: usize,
        protected_port_writes: usize,
    ) -> Self {
        self.port_reads = port_reads;
        self.protected_port_writes = protected_port_writes;
        self
    }

    fn port_output<F: Ring>(&self, z: impl Fn() -> FamilyExpr<F>) -> Option<FamilyExpr<F>> {
        let share = |polynomial| {
            opening(OpeningId::virtual_polynomial(
                polynomial,
                RelationId::RamReadChecking,
            ))
        };
        let reads = (0..self.port_reads).map(|i| share(VirtualPolynomial::RamPortRa(i)) * z());
        let writes = (0..self.protected_port_writes)
            .map(|i| share(VirtualPolynomial::RamPortWa(i)))
            .reduce(|sum, share| sum + share)
            .map(|writes| {
                derived(DerivedId::RamReadChecking(ReadCheckingDerived::EqCycle))
                    * derived(DerivedId::RamReadChecking(ReadCheckingDerived::PortProtect))
                    * writes
            });
        reads.chain(writes).reduce(|sum, term| sum + term)
    }
}

impl SymbolicSumcheck for RamReadCheckingSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = (usize, usize);
    type Challenges<F> = RamReadCheckingChallenges<F>;
    type Inputs<C> = RamReadCheckingInputClaims<C>;
    type Outputs<C> = RamReadCheckingOutputClaims<C>;
    fn new((a, t): Self::Shape) -> Self {
        Self {
            rounds: a + t,
            port_reads: 0,
            protected_port_writes: 0,
        }
    }
    fn id() -> RelationId {
        RelationId::RamReadChecking
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        3
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let read = opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::RamReadValue,
            RelationId::RouterCycleMemory,
        ));
        if self.port_reads > 0 {
            return read + derived(DerivedId::RamReadChecking(ReadCheckingDerived::PortTargets));
        }
        read
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let term = |id| derived(DerivedId::RamReadChecking(id));
        let z = || {
            opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::RamVal,
                RelationId::RamReadChecking,
            ))
        };
        let native = term(ReadCheckingDerived::EqCycle)
            * opening(OpeningId::virtual_polynomial(
                VirtualPolynomial::RamRa,
                RelationId::RamReadChecking,
            ))
            * z();
        if let Some(ports) = self.port_output(z) {
            return native + ports;
        }
        native
    }
}
