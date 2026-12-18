//! RV64I binary identifiers encode an opening as `relation | kind << 8 |
//! tag << 16 | payload << 24`, a derived term as `relation | tag << 8 |
//! payload << 16`, and a challenge as `relation | tag << 8`.
//! Opening bits 10–15 and all unused payload bits are reserved. Decoding checks
//! the syntactic relation, tag and payload domains, rejects other families,
//! and preserves rejected composites unchanged. Oversized payloads saturate.

use jolt_protocol_traits::expr::Expr;

mod bytecode_address;
mod challenges;
mod chunk_reads;
mod composed;
mod derived;
mod polynomials;
mod ram_value;
mod relations;
mod router_short;

pub use bytecode_address::BytecodeAddressDerived;
pub use challenges::{
    BitsReductionChallenge, BytecodeChallenge, ChallengeId, LinkChallenge, RamRaChallenge,
    RamValChallenge, RegistersReadChallenge, RegistersValChallenge,
};
pub use chunk_reads::{BytecodeCycleDerived, ChunkMirrorDerived, RamRaProductDerived};
pub use derived::{
    BitsReductionDerived, DerivedId, ImageInitDerived, LinkDerived, OuterDerived,
    OutputCheckDerived, RamValEvaluationDerived, ReadCheckingDerived, RouterCycleDerived,
    ValEvaluationDerived,
};
pub use polynomials::{
    CommittedPolynomial, OpeningId, PolynomialId, StaticPolynomial, VirtualPolynomial,
};
pub use relations::{CycleWeight, RelationId, Router};
pub use router_short::{RouterShortChallenge, RouterShortDerived};

/// The external identifier family; decoders reject composites from any other family.
pub const FAMILY: &str = "binary-jolt";
/// Symbolic expressions whose opening, derived and challenge identifiers belong to this family.
pub type FamilyExpr<F> = Expr<F, OpeningId, DerivedId, ChallengeId>;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "identifier compatibility tests fail by assertions"
)]
mod tests;
