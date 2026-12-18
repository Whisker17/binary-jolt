import BinaryJoltQed.Piop.Keccak.Defs.Layer

/-!
# The intermediate relations of a Keccak GKR layer

A layer verifier passes through one state per challenge. These definitions give the relation that
an honest transcript satisfies at each state. The product point fixes the instance weights, and
each sum-check round binds one coordinate of the layer polynomial. The terminal check and `β`
then give the next claim.

## Main definitions

* `LayerFrame`: the packing, the states before the round, the product point and the claim data.
* `LayerFrame.linearAt`, `LayerFrame.poly`: the multilinear extensions and the layer polynomial.
* `LayerFrame.PackHolds`, `LayerFrame.PositionHolds`: the relations between sum-check rounds.
* `LayerRoundByRound`: the error of each challenge of one layer.
-/

namespace BinaryJoltQed.Piop.Keccak

open scoped ENNReal

variable {F : Type} [Field F]

/-- The Boolean point of the index `b`, least significant bit first
(`crates/binary-jolt-keccak-gkr/src/primitives/multilinear.rs::eq_table`). -/
def boolPoint {n : ℕ} (b : ℕ) (i : Fin n) : F :=
  if b.testBit i.val then 1 else 0

/-- The point whose coordinates before `k` come from `r` and whose later coordinates are the bits
of `b` (`crates/binary-jolt-keccak-gkr/src/transcript.rs::sumcheck`). -/
def mixPoint {n : ℕ} (k : ℕ) (r : Fin n → F) (b : ℕ) (i : Fin n) : F :=
  if i.val < k then r i else if b.testBit (i.val - k) then 1 else 0

/-- The equality polynomial at `point` restricted to the coordinates from `k` on, at the bits of
`b` (`crates/binary-jolt-keccak-gkr/src/transcript.rs::Transcript::sumcheck_round`). -/
def eqFrom {n : ℕ} (k : ℕ) (point : Fin n → F) (b : ℕ) : F :=
  ∏ i : Fin n, if i.val < k then 1 else if b.testBit (i.val - k) then point i else 1 - point i

/-- The data that the relations inside one layer read. The claim gives the point and the weights,
and the verifier draws the product point first
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_prologue`). -/
structure LayerFrame (shape : Shape) (F : Type) where
  /-- The packing of sixteen instances. -/
  rmfe : Rmfe
  /-- The states before the round. -/
  before : States
  /-- The product point `s`. -/
  productPoint : F
  /-- The pack and segment point of the claim. -/
  point : Fin shape.yVars → F
  /-- The position weights of the claim. -/
  weights : Fin 1600 → F

namespace LayerFrame

variable {shape : Shape} (frame : LayerFrame shape F)

/-- The packed linear part of the round at pack and segment index `y` and position index `j`.
Position `j` reads position `along j shift` of the linear part, and the sixteen instances of the
pack weigh `instanceWeights` (`crates/binary-jolt-keccak-gkr/src/round_state.rs::pre_chi`). -/
def linearTable (shift y j : ℕ) : F :=
  if h : j < 1600 then
    ∑ i : Fin 16, instanceWeights frame.rmfe frame.productPoint i *
      bitValue (linear (frame.before (16 * (y % 2 ^ shape.packVars) + i.val)
        (y / 2 ^ shape.packVars)) (along ⟨j, h⟩ shift))
  else
    0

/-- The multilinear extension of `linearTable shift` at the pack and segment point `y` and the
local point `localPoint` (`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_term`). -/
def linearAt (shift : ℕ) (y : Fin shape.yVars → F) (localPoint : Fin localVars → F) : F :=
  ∑ b : Fin (2 ^ shape.yVars), ∑ j : Fin (2 ^ localVars),
    eqAt y b.val * eqAt localPoint j.val * frame.linearTable shift b.val j.val

/-- The layer polynomial: the weights at the local point times `κ · u0 + (κ + u1) · u2`, where
`u_k` is `linearAt k` and `κ` is the sum of the instance weights
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_term`). -/
def poly (y : Fin shape.yVars → F) (localPoint : Fin localVars → F) : F :=
  let kappa := ∑ i, instanceWeights frame.rmfe frame.productPoint i
  weightsAt frame.weights localPoint *
    (kappa * frame.linearAt 0 y localPoint +
      (kappa + frame.linearAt 1 y localPoint) * frame.linearAt 2 y localPoint)

/-- The relation after `k` pack and segment rounds with challenges `r`. The value is the sum over
the unbound coordinates of the equality factor at the claim point times the position sum. The
bound equality factors are dropped, as in the factored rounds of
`crates/binary-jolt-keccak-gkr/src/transcript.rs::Transcript::sumcheck_round`. -/
def PackHolds (k : ℕ) (r : Fin shape.yVars → F) (value : F) : Prop :=
  value = ∑ b : Fin (2 ^ (shape.yVars - k)), eqFrom k frame.point b.val *
    ∑ j : Fin (2 ^ localVars), frame.poly (mixPoint k r b.val) (boolPoint j.val)

/-- The relation after the pack point `r` and `k` position rounds with challenges `localPoint`.
The value is the sum of the layer polynomial over the unbound position coordinates
(`crates/binary-jolt-keccak-gkr/src/transcript.rs::sumcheck`). -/
def PositionHolds (r : Fin shape.yVars → F) (k : ℕ) (localPoint : Fin localVars → F)
    (value : F) : Prop :=
  value = ∑ b : Fin (2 ^ (localVars - k)), frame.poly r (mixPoint k localPoint b.val)

end LayerFrame

/-- Round-by-round soundness of the layer at backward step `step` on the states `before`. Each
field bounds the chance that one challenge moves a false relation to a true one, for every fixed
earlier transcript and message. The product point costs `(productBits - 1) / |S|`, each pack,
segment and position round costs `3 / |F|`, and `β` costs `2 / |F|`. These are the degrees of
`crates/binary-jolt-keccak/src/schedule.rs::challenge_policy`. -/
structure LayerRoundByRound [Fintype F] [DecidableEq F] (params : Params F) (shape : Shape)
    (step : Fin shape.depth) (before : States) : Prop where
  /-- A false claim with a passing product check makes the first pack relation true for at most
  `productBits - 1` product points. -/
  product : ∀ (claim : Claim shape F), ¬ claim.Holds (layerStates shape step.val before) →
    ∀ product : Fin params.rmfe.productBits → F,
      uniformProb params.productPoints
          (fun s => checkProduct params.rmfe step claim product ∧
            LayerFrame.PackHolds ⟨params.rmfe, before, s, claim.point, claim.weights⟩ 0 0
              (polyEval product s)) ≤
        ((params.rmfe.productBits - 1 : ℕ) : ℝ≥0∞) / (params.productPoints.card : ℝ≥0∞)
  /-- A pack or segment round moves a false relation to a true one with probability at most
  `3 / |F|`. -/
  packRound : ∀ (s : F) (point : Fin shape.yVars → F) (weights : Fin 1600 → F)
    (k : Fin shape.yVars) (r : Fin shape.yVars → F) (value : F),
    ¬ LayerFrame.PackHolds ⟨params.rmfe, before, s, point, weights⟩ k.val r value →
      ∀ coefficients : Fin 2 → F,
        uniformProb (Finset.univ : Finset F)
            (fun x => LayerFrame.PackHolds ⟨params.rmfe, before, s, point, weights⟩ (k.val + 1)
              (Function.update r k x) (eqRound (point k) coefficients x value)) ≤
          3 / (Fintype.card F : ℝ≥0∞)
  /-- A position round moves a false relation to a true one with probability at most `3 / |F|`. -/
  positionRound : ∀ (s : F) (point : Fin shape.yVars → F) (weights : Fin 1600 → F)
    (r : Fin shape.yVars → F) (k : Fin localVars) (localPoint : Fin localVars → F) (value : F),
    ¬ LayerFrame.PositionHolds ⟨params.rmfe, before, s, point, weights⟩ r k.val localPoint
        value →
      ∀ coefficients : Fin 3 → F,
        uniformProb (Finset.univ : Finset F)
            (fun x => LayerFrame.PositionHolds ⟨params.rmfe, before, s, point, weights⟩ r
              (k.val + 1) (Function.update localPoint k x) (cubicRound coefficients x value)) ≤
          3 / (Fintype.card F : ℝ≥0∞)
  /-- After a passing terminal check on a false final value, the next claim holds for at most two
  values of `β`. -/
  beta : ∀ (s : F) (point : Fin shape.yVars → F) (weights : Fin 1600 → F)
    (r : Fin shape.yVars → F) (localPoint : Fin localVars → F) (value : F)
    (terminals : Fin 3 → F),
    ¬ LayerFrame.PositionHolds ⟨params.rmfe, before, s, point, weights⟩ r localVars localPoint
        value →
      layerTerm weights (∑ i, instanceWeights params.rmfe s i) terminals localPoint = value →
        uniformProb (Finset.univ : Finset F)
            (fun beta => (nextClaim (shape := shape) (instanceWeights params.rmfe s) r localPoint
              beta terminals).Holds before) ≤
          2 / (Fintype.card F : ℝ≥0∞)

end BinaryJoltQed.Piop.Keccak
