//! The expected batch rounds and member windows of a batch, computed from the present members'
//! `SymbolicSumcheck::rounds()` and the alignment rule, without reading the batch geometry.
//!
//! A batch runs for as many rounds as its longest member. Every base-path member binds the last
//! `rounds` batch variables (its offset is the batch rounds minus its own;
//! `DimensionedRelation::point_offset`, `binary-jolt-verifier/src/proof.rs`), except
//! `RamOutputCheck`, which binds the first $a$ variables (offset zero;
//! `RamOutputCheck::point_offset`, `stages/memory/read/ram_output_check.rs`).
//! `batches::checked_batches` compares these values with the batch round counts and the
//! `(rounds, offset)` pairs of the batch geometry.

use binary_jolt_verifier::ids::RelationId;

/// Where a member's variables sit inside its batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Alignment {
    /// The member binds the last `rounds` batch variables.
    Tail,
    /// The member binds the first `rounds` batch variables.
    Head,
}

/// The alignment of a base-path relation, or `None` for a relation off the base path, whose
/// windows this module does not predict.
fn alignment(relation: RelationId) -> Option<Alignment> {
    match relation {
        RelationId::RamOutputCheck => Some(Alignment::Head),
        RelationId::SpartanOuter
        | RelationId::RouterShort
        | RelationId::RouterCycleVariant
        | RelationId::RouterCycleShift
        | RelationId::RouterCycleMemory
        | RelationId::RouterCycleCompare
        | RelationId::RouterCycleBranch
        | RelationId::RegistersReadChecking
        | RelationId::RamReadChecking
        | RelationId::RegistersValEvaluation
        | RelationId::RamValEvaluation
        | RelationId::BytecodeReadAddress
        | RelationId::BytecodeReadCycle
        | RelationId::RamRaProduct
        | RelationId::BitsReduction
        | RelationId::ChunkMirror => Some(Alignment::Tail),
        RelationId::ImageInitEval
        | RelationId::LinkCycleInc
        | RelationId::LinkCycleGf
        | RelationId::LinkCycleCl
        | RelationId::LinkCycleKeccak
        | RelationId::BitzBridge
        | RelationId::RegistersReadReflected
        | RelationId::RegistersValReflected => None,
    }
}

/// The expected batch rounds and `(rounds, offset)` of each present member, in order, from the
/// members' relations and symbolic round counts.
///
/// # Errors
///
/// Fails on an empty batch or a relation off the base path.
pub(crate) fn expected_windows(
    batch: &str,
    members: &[(RelationId, usize)],
) -> Result<(usize, Vec<(usize, usize)>), String> {
    let rounds = members
        .iter()
        .map(|&(_, rounds)| rounds)
        .max()
        .ok_or_else(|| format!("batch {batch} has no present member"))?;
    let windows = members
        .iter()
        .map(|&(relation, member_rounds)| match alignment(relation) {
            Some(Alignment::Tail) => Ok((member_rounds, rounds - member_rounds)),
            Some(Alignment::Head) => Ok((member_rounds, 0)),
            None => Err(format!(
                "batch {batch}: {relation:?} is off the base path and has no alignment rule"
            )),
        })
        .collect::<Result<_, _>>()?;
    Ok((rounds, windows))
}
