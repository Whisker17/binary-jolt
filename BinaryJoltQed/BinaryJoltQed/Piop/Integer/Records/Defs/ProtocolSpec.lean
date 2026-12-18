import ArkLib.Interactive.Choreo.CompletenessError
import ArkLib.Interactive.Choreo.Knowledge
import ArkLib.Interactive.Choreo.Notation
import ArkLib.Interactive.Choreo.Soundness
import BinaryJoltQed.Piop.Integer.Records.Defs.Front

/-!
# The shape of the sparse prologue

The verifier draws every challenge of the phase as one vector of field elements. When
there are no draws, the prologue has no moves. The prover sends nothing.

## Main definitions

* `sparsePrologueProtocolSpec`: the optional challenge of the phase.
* `sparsePrologueUniformChallenges`: the challenge is uniform.
* `sparsePrologueError`: the round error of the challenge, Rust's loss over $2^{128}$.

## Main results

This file states no theorems. The statements are in `Piop/Integer/Records/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open scoped ENNReal
open Interactive Interaction PFunctor FreeM

/-- The verifier makes no move for zero coordinates and draws one vector otherwise.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows` -/
def sparseDrawProtocolSpec : ℕ → OracleProtocolSpec
  | 0 => OracleProtocolSpec.done
  | count + 1 =>
    OracleProtocolSpec.challenge (Fin (count + 1) → SparseField) OracleProtocolSpec.done

/-- **The shape of the sparse prologue** with a single vector in Rust's draw order when active.
-- NOTE: Rust squeezes the draws one block at a time
-- (`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw`, then
-- `crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember::draw`) with no prover
-- message between them, so one uniform vector has the same distribution. -/
abbrev sparsePrologueProtocolSpec (shape : SparseShape) : OracleProtocolSpec :=
  sparseDrawProtocolSpec shape.drawCount

/-- The coordinates of the challenge, when present, are independent uniform field elements. -/
noncomputable instance sparsePrologueUniformChallenges : (count : ℕ) →
    Choreo.HasUniformChallenges (sparseDrawProtocolSpec count)
  | 0 => Choreo.HasUniformChallenges.done
  | count + 1 =>
    Choreo.HasUniformChallenges.challenge (Fin (count + 1) → SparseField) OracleProtocolSpec.done

/-- **The round error of the sparse prologue**: Rust's loss over $2^{128}$, the largest
Schwartz–Zippel degree of one check in the draws divided by the field size. A false relation
fails at least one check, and that check passes with probability at most its degree over
$2^{128}$. `crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::prologue_loss` -/
noncomputable def sparsePrologueError (shape : SparseShape) :
    ChallengeNode oracleRoles (sparsePrologueProtocolSpec shape) → ℝ≥0∞ :=
  fun _ => (shape.prologueLoss : ℝ≥0∞) / 2 ^ 128

end BinaryJoltQed.Piop.Integer.Records
