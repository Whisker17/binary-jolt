import BinaryJoltQed.Piop.VirtualOperands.Registration
import Mathlib.Algebra.Field.Defs
import Mathlib.Data.Fintype.Pi

/-!
# Challenges that hide a discrepancy

The batched check adds a prior value, fixed before the coefficients, to a combination
$\sum_c \lambda_c d_c$ of claim discrepancies. A bad challenge makes the sum vanish although some
$d_c$ is nonzero. Over a finite field, at most a $1/|F|$ fraction of the challenges is bad,
whatever the prior value.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

open scoped BigOperators

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

/-- The coefficient vectors under which the prior value plus the combination of the
discrepancies vanishes. -/
def badChallenges {n : ℕ} (prior : F) (d : Fin n → F) : Finset (Fin n → F) :=
  Finset.univ.filter fun lambdas => prior + ∑ i, lambdas i * d i = 0

end BinaryJoltQed.Piop.VirtualOperands
