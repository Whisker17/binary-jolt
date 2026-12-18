import BinaryJoltQed.Piop.Keccak.Proofs.Layer
import BinaryJoltQed.Piop.Keccak.Defs.Rounds
import BinaryJoltQed.Piop.Keccak.Proofs.Claim
import Mathlib.Algebra.CharP.Two

/-!
# Round-by-round soundness of the Keccak GKR layers

Each challenge of a layer moves a false relation to a true one only with a small probability.
The chain repeats the layer once per round of a segment. Layer `k` starts from the claim about
level `k` and ends in the claim about level `k + 1`.

## Main statements

* `layer_rbr`: the error of each challenge of one layer.
* `chain_rbr`: the same errors for every layer of the chain, with the levels that link them.
-/

namespace BinaryJoltQed.Piop.Keccak

variable {F : Type} [Field F]

/-- Every layer is round-by-round sound with the errors of `LayerRoundByRound`. The field has
characteristic two and the packing is correct
(`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::advance_layer`). -/
theorem layer_rbr [Fintype F] [DecidableEq F] [CharP F 2] (params : Params F)
    (hcorrect : params.rmfe.Correct) (shape : Shape) (step : Fin shape.depth) (before : States) :
    LayerRoundByRound params shape step before := by
  exact layer_round_bounds params hcorrect shape step before

/-- Layer `k` of the chain is round-by-round sound on the states at level `k + 1`. The relation
it starts from is the claim about level `k`
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
theorem chain_rbr [Fintype F] [DecidableEq F] [CharP F 2] (params : Params F)
    (hcorrect : params.rmfe.Correct) (shape : Shape) (start : States) (k : Fin shape.depth) :
    LayerRoundByRound params shape k (levelStates shape start (k.val + 1)) ∧
      layerStates shape k.val (levelStates shape start (k.val + 1)) =
        levelStates shape start k.val :=
  ⟨layer_rbr params hcorrect shape k _, levelStates_succ shape start k.isLt⟩

end BinaryJoltQed.Piop.Keccak
