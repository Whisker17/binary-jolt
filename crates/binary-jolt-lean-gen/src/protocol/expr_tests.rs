//! Renders `Tests/Protocol/Expr.lean`: for each base-path member at the first sample layout,
//! seeded field values for every opening, challenge and derived id its expressions mention, and Rust's
//! `Expr::evaluate` of its input and output expressions, which Lean's `Expr.eval` on
//! `ConcreteBF128Ghash` must reproduce.

use std::error::Error;
use std::fmt::{Debug, Write as _};

use jolt_claims::Source;
use jolt_field::F128;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::base_path::{Batch, ClaimExpr};
use super::batches::checked_batches;
use super::id_enum::tag;
use super::layouts::{samples, HEADER};
use super::lean_term::{IdNames, Names};

/// The generated Lean file, relative to `BinaryJoltQed/`.
pub const PROTOCOL_EXPR_TESTS_PATH: &str = "BinaryJoltQed/Tests/Protocol/Expr.lean";

/// The ChaCha seed of the assigned field values.
const PROTOCOL_EXPR_SEED: u64 = 0x7072_6f74_6f65_7870;

/// A field literal in the form `Tests/Field.lean` uses.
pub(crate) fn literal(value: F128) -> String {
    format!("0x{:032x}#128", value.to_raw())
}

/// One seeded field element from two raw `ChaCha8Rng` words.
pub(crate) fn sample(rng: &mut ChaCha8Rng) -> F128 {
    F128::from_raw(u128::from(rng.next_u64()) << 64 | u128::from(rng.next_u64()))
}

/// A finite assignment of field values to ids, in first-use order.
struct Assignment<T> {
    values: Vec<(T, F128)>,
}

impl<T: Copy + Eq> Assignment<T> {
    fn new() -> Self {
        Self { values: Vec::new() }
    }

    fn assign(&mut self, id: T, rng: &mut ChaCha8Rng) {
        if self.values.iter().all(|(other, _)| *other != id) {
            self.values.push((id, sample(rng)));
        }
    }

    fn get(&self, id: &T) -> F128 {
        self.values
            .iter()
            .find(|(other, _)| other == id)
            .map_or(F128::from_raw(0), |(_, value)| *value)
    }

    /// The Lean list of pairs.
    fn render(&self, names: &mut Names<T>) -> Result<String, String>
    where
        T: Debug,
    {
        let pairs = self
            .values
            .iter()
            .map(|(id, value)| {
                Ok(format!(
                    "({}, ofBitVec {})",
                    names.name(*id)?,
                    literal(*value)
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(format!("[{}]", pairs.join(",\n    ")))
    }
}

/// Renders the assignment and the two guards of every present member.
fn render_members(
    out: &mut String,
    batches: &[Batch],
    rng: &mut ChaCha8Rng,
) -> Result<(), Box<dyn Error>> {
    let mut names = IdNames::default();
    for member in batches.iter().flat_map(|batch| &batch.members) {
        let Some(detail) = &member.detail else {
            continue;
        };
        let mut openings = Assignment::new();
        let mut challenges = Assignment::new();
        let mut derived = Assignment::new();
        for expression in [&detail.input, &detail.output] {
            for factor in expression.terms.iter().flat_map(|term| &term.factors) {
                match *factor {
                    Source::Opening(o) => openings.assign(o, rng),
                    Source::Challenge(c) => challenges.assign(c, rng),
                    Source::Derived(d) => derived.assign(d, rng),
                }
            }
        }
        let evaluate = |expression: &ClaimExpr| {
            expression.evaluate(
                |o| openings.get(o),
                |c| challenges.get(c),
                |d| derived.get(d),
            )
        };
        let relation = tag(&member.relation);
        writeln!(
            out,
            "/-- Seeded values for the ids of `{relation}`. -/\ndef {relation}Values : Assignment where\n  \
             openings :=\n    {}\n  challenges :=\n    {}\n  derived :=\n    {}\n",
            openings.render(&mut names.openings)?,
            challenges.render(&mut names.challenges)?,
            derived.render(&mut names.derived)?
        )?;
        writeln!(
            out,
            "#guard checkInput .{relation} {relation}Values {}\n#guard checkOutput .{relation} \
             {relation}Values {}\n",
            literal(evaluate(&detail.input)),
            literal(evaluate(&detail.output))
        )?;
    }
    Ok(())
}

const PREAMBLE: &str = r"/-! # Claim expressions against Rust

34 `#guard` tests, two for each base-path member at the first sample of
`Tests/Protocol/Samples.lean`. The file gives seeded `F128` values for every opening, challenge
and derived id that the member's expressions mention, and the values of its input and output
expressions computed by Rust's `Expr::evaluate`. Each guard checks that `Expr.eval` on
CompPoly's `ConcreteBF128Ghash` gives the same field element. -/

namespace BinaryJoltQed.Tests.Protocol.Expr

open BinaryJoltQed.Protocol BinaryJoltQed.Tests.Protocol.Samples BF128Ghash

/-- The field Rust evaluates in. -/
abbrev F := ConcreteBF128Ghash

/-- The value of `a` in a finite assignment, and zero for an id that it omits. -/
def lookup {α : Type} [DecidableEq α] (table : List (α × F)) (a : α) : F :=
  ((table.find? fun entry => entry.1 = a).map Prod.snd).getD 0

/-- Field values for the openings, challenges and derived ids of one member. -/
structure Assignment where
  /-- Values of openings. -/
  openings : List (OpeningId × F)
  /-- Values of challenges. -/
  challenges : List (ChallengeId × F)
  /-- Values of derived ids. -/
  derived : List (DerivedId × F)

/-- The member of relation `relation` in the batches of the first sample. -/
def member (relation : RelationId) : Option Member :=
  ((batches trace1 layout1).flatMap (·.members)).find? (·.relation = relation)

/-- Evaluates `e` under the assignment `values`. -/
def evalWith (values : Assignment) (e : Expr OpeningId DerivedId ChallengeId) : F :=
  e.eval (lookup values.openings) (lookup values.challenges) (lookup values.derived)

/-- Whether the input expression of `relation` evaluates to `expected` under `values`. -/
def checkInput (relation : RelationId) (values : Assignment) (expected : BitVec 128) : Bool :=
  ((member relation).map fun m => (evalWith values m.input).toBitVec) == some expected

/-- Whether the output expression of `relation` evaluates to `expected` under `values`. -/
def checkOutput (relation : RelationId) (values : Assignment) (expected : BitVec 128) : Bool :=
  ((member relation).map fun m => (evalWith values m.output).toBitVec) == some expected

";

/// Renders `Tests/Protocol/Expr.lean` from the batches of the first sample.
///
/// # Errors
///
/// Fails when a self-check of `checked_batches` fails or an id does not render to a unique
/// Lean term.
pub fn render_protocol_expr_tests() -> Result<String, Box<dyn Error>> {
    let first = samples()?
        .into_iter()
        .next()
        .ok_or("the sample list is empty")?;
    if first.index != 1 {
        return Err("the first sample is not sample 1".into());
    }
    let batches = checked_batches(&first)?;
    let mut rng = ChaCha8Rng::seed_from_u64(PROTOCOL_EXPR_SEED);
    let mut out = String::from(HEADER);
    out.push_str(
        "\nimport BinaryJoltQed.Protocol.Catalogue.Batches\nimport BinaryJoltQed.Tests.Protocol.Samples\nimport CompPoly.Fields.Binary.BF128Ghash.Impl\n\n",
    );
    out.push_str(PREAMBLE);
    render_members(&mut out, &batches, &mut rng)?;
    out.push_str("end BinaryJoltQed.Tests.Protocol.Expr\n");
    Ok(out)
}
