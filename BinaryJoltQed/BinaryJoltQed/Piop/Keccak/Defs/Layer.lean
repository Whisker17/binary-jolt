import BinaryJoltQed.Piop.Keccak.Defs.Claim

/-!
# One layer of the Keccak GKR

A layer reduces a claim about the states after one round to a claim about the states before it.
The verifier reads the coefficients of the packed product polynomial, checks their projection
and draws a product point. It runs the pack and segment rounds and the eleven position rounds.
It checks the three terminal values and combines them with a fresh `β`.

## Main definitions

* `projectProduct`, `instanceWeights`, `iotaTerm`: the product check and its pieces.
* `eqRound`, `cubicRound`, `quadRound`, `foldRounds`: the sum-check round updates.
* `layerTerm`, `chiWeights`, `nextClaim`: the terminal check and the next claim.
* `verifyLayer`: the layer verifier as a function of the messages and challenges.
* `LayerProver`, `layerSpace`, `layerError`: an adaptive prover, the challenge space and the
  soundness error.
-/

namespace BinaryJoltQed.Piop.Keccak

open scoped ENNReal

variable {F : Type} [Field F]

/-- The projection of the packed product polynomial: coefficient `c` weighs the sum of `mu i`
over the instances `i` whose projection reads `c`
(`crates/binary-jolt-keccak-gkr/src/verify.rs::project_product`). -/
def projectProduct (rmfe : Rmfe) (mu : Fin 16 → F) (product : Fin rmfe.productBits → F) : F :=
  ∑ c : Fin rmfe.productBits,
    product c * ∑ i : Fin 16, if (rmfe.project i).testBit c.val then mu i else 0

/-- The value at `s` of a polynomial given by its coefficients, lowest first
(`crates/binary-jolt-keccak-gkr/src/primitives/multilinear.rs::poly_eval`). -/
def polyEval {n : ℕ} (coefficients : Fin n → F) (s : F) : F :=
  ∑ c : Fin n, coefficients c * s ^ c.val

/-- The value at `s` of the embedding of each unit vector
(`crates/binary-jolt-keccak-gkr/src/verify.rs::instance_weights`). -/
def instanceWeights (rmfe : Rmfe) (s : F) (i : Fin 16) : F :=
  ∑ b : Fin rmfe.embedBits, if (rmfe.embed i).testBit b.val then s ^ b.val else 0

/-- The multilinear extension of the position weights `weights` at the local point `local`. The
first six coordinates are the bit and the last five are the lane
(`crates/binary-jolt-keccak-gkr/src/verify/weights.rs::Weights::at_point`). -/
def weightsAt (weights : Fin 1600 → F) (localPoint : Fin localVars → F) : F :=
  ∑ j : Fin 1600, eqAt localPoint j.val * weights j

/-- The contribution of `ι` to a claim at backward step `step`. It pairs the weights with the round
constant of each real segment and weighs each segment by the segment point
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_prologue`). -/
def iotaTerm {shape : Shape} (step : Fin shape.depth) (claim : Claim shape F) : F :=
  ∑ m : Fin shape.segments,
    eqAt (segmentPoint claim.point) m.val *
      ∑ j : Fin 1600, claim.weights j * bitValue (iota (shape.roundIndex m.val step.val) j)

/-- The product check: the projection of the product plus `ι` times the sum of `mu` is the
claimed value (`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_prologue`). -/
abbrev checkProduct {shape : Shape} (rmfe : Rmfe) (step : Fin shape.depth) (claim : Claim shape F)
    (product : Fin rmfe.productBits → F) : Prop :=
  projectProduct rmfe claim.mu product + iotaTerm step claim * ∑ i, claim.mu i = claim.value

/-- A round of the pack and segment sum-check, factored by the equality polynomial at the claim
coordinate `r`. The prover sends the coefficients of `x` and `x ^ 2`
(`crates/binary-jolt-keccak-gkr/src/transcript.rs::Transcript::sumcheck_round`). -/
def eqRound (r : F) (coefficients : Fin 2 → F) (x value : F) : F :=
  (coefficients 0 + coefficients 1 * x) * x + (value + r * (coefficients 0 + coefficients 1))

/-- A plain round of degree three. The prover sends the coefficients of `1`, `x ^ 2` and `x ^ 3`,
and the verifier recovers the coefficient of `x` in characteristic two
(`crates/binary-jolt-keccak-gkr/src/transcript.rs::Transcript::sumcheck_round`). -/
def cubicRound (coefficients : Fin 3 → F) (x value : F) : F :=
  ((coefficients 1 + coefficients 2 * x) * x + (value + coefficients 1 + coefficients 2)) * x +
    coefficients 0

/-- A plain round of degree two. The prover sends the coefficients of `1` and `x ^ 2`
(`crates/binary-jolt-keccak-gkr/src/transcript.rs::Transcript::sumcheck_round`). -/
def quadRound (coefficients : Fin 2 → F) (x value : F) : F :=
  (coefficients 1 * x + (value + coefficients 1)) * x + coefficients 0

/-- Apply `step k` for every round `k` in order, starting from `value`
(`crates/binary-jolt-keccak-gkr/src/transcript.rs::sumcheck`). -/
def foldRounds {n : ℕ} (step : Fin n → F → F) (value : F) : F :=
  (List.finRange n).foldl (fun current k => step k current) value

/-- The terminal expression: the weights at the local point times
`κ · t0 + (κ + t1) · t2`, the packed `χ` of the three terminal values
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_term`). -/
def layerTerm (weights : Fin 1600 → F) (kappa : F) (terminals : Fin 3 → F)
    (localPoint : Fin localVars → F) : F :=
  weightsAt weights localPoint *
    (kappa * terminals 0 + (kappa + terminals 1) * terminals 2)

/-- The weights that combine the three terminal values with `β`. Position `j` weighs
`eq(local, j) + β · eq(local, along j 4) + β ^ 2 · eq(local, along j 3)`
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_draw`). -/
def chiWeights (localPoint : Fin localVars → F) (beta : F) (j : Fin 1600) : F :=
  eqAt localPoint j.val +
    beta * (eqAt localPoint (along j 4).val + beta * eqAt localPoint (along j 3).val)

/-- The claim about the states before the round. Its value combines the terminals with `β`, and
its weights pull `chiWeights` back through the linear part of the round
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_draw`). -/
def nextClaim {shape : Shape} (mu : Fin 16 → F) (packSegment : Fin shape.yVars → F)
    (localPoint : Fin localVars → F) (beta : F) (terminals : Fin 3 → F) : Claim shape F where
  value := terminals 0 + beta * (terminals 1 + beta * terminals 2)
  mu := mu
  point := packSegment
  weights := linearTranspose (chiWeights localPoint beta)

/-- The messages of one layer, in the order the proof sends them
(`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::layer_len`). -/
structure LayerMessages (shape : Shape) (F : Type) (productBits : ℕ) where
  /-- The coefficients of the packed product polynomial. -/
  product : Fin productBits → F
  /-- The coefficients of `x` and `x ^ 2` in each pack and segment round. -/
  packRounds : Fin shape.yVars → Fin 2 → F
  /-- The coefficients of `1`, `x ^ 2` and `x ^ 3` in each position round. -/
  positionRounds : Fin localVars → Fin 3 → F
  /-- The three terminal values. -/
  terminals : Fin 3 → F

/-- The challenges of one layer in the order the verifier draws them. They are the product point
`s`, the pack and segment point, the local point and `β`
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_draw`). -/
abbrev LayerChallenges (shape : Shape) (F : Type) :=
  F × (Fin shape.yVars → F) × (Fin localVars → F) × F

/-- The verifier of one layer at backward step `step`. It returns the claim about the states
before the round, or `none` when a check fails. The type of `step` rules out an exhausted claim,
which Rust rejects with a shape error
(`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::advance_layer`). -/
def verifyLayer [DecidableEq F] (params : Params F) {shape : Shape} (step : Fin shape.depth)
    (claim : Claim shape F) (messages : LayerMessages shape F params.rmfe.productBits)
    (challenges : LayerChallenges shape F) : Option (Claim shape F) :=
  let (s, packSegment, localPoint, beta) := challenges
  if checkProduct params.rmfe step claim messages.product then
    let mu := instanceWeights params.rmfe s
    let kappa := ∑ i, mu i
    let afterPack := foldRounds
      (fun k value => eqRound (claim.point k) (messages.packRounds k) (packSegment k) value)
      (polyEval messages.product s)
    let afterLocal := foldRounds
      (fun k value => cubicRound (messages.positionRounds k) (localPoint k) value) afterPack
    if layerTerm claim.weights kappa messages.terminals localPoint = afterLocal then
      some (nextClaim mu packSegment localPoint beta messages.terminals)
    else
      none
  else
    none

/-- The coordinates of `r` before `k`, with the later ones replaced by zero. A prover message
that reads `prefixOf r k` depends only on the challenges drawn before it
(`crates/binary-jolt-keccak-gkr/src/transcript.rs::Transcript::sumcheck_round`). -/
def prefixOf {n : ℕ} (r : Fin n → F) (k : ℕ) (i : Fin n) : F :=
  if i.val < k then r i else 0

/-- An adaptive prover of one layer. Each message is a function of the challenges drawn before
it, and no message follows `β`
(`crates/binary-jolt-keccak-gkr/src/backend.rs::ProvingClaim::prove_layer`). -/
structure LayerProver (shape : Shape) (F : Type) (productBits : ℕ) where
  /-- The product coefficients, sent before any challenge. -/
  product : Fin productBits → F
  /-- Pack round `k` from `s` and the pack and segment challenges before `k`. -/
  packRound : F → Fin shape.yVars → (Fin shape.yVars → F) → Fin 2 → F
  /-- Position round `k` from `s`, the pack point and the local challenges before `k`. -/
  positionRound :
    F → (Fin shape.yVars → F) → Fin localVars → (Fin localVars → F) → Fin 3 → F
  /-- The terminal values from `s`, the pack point and the local point. -/
  terminals : F → (Fin shape.yVars → F) → (Fin localVars → F) → Fin 3 → F

/-- The messages that `prover` sends against `challenges`
(`crates/binary-jolt-keccak-gkr/src/backend.rs::ProvingClaim::prove_layer`). -/
def LayerProver.messages {shape : Shape} {productBits : ℕ}
    (prover : LayerProver shape F productBits) (challenges : LayerChallenges shape F) :
    LayerMessages shape F productBits :=
  let (s, packSegment, localPoint, _) := challenges
  { product := prover.product
    packRounds := fun k => prover.packRound s k (prefixOf packSegment k.val)
    positionRounds := fun k => prover.positionRound s packSegment k (prefixOf localPoint k.val)
    terminals := prover.terminals s packSegment localPoint }

/-- The challenge space of a layer: `s` uniform on `productPoints`, the rest uniform on `F`
(`crates/binary-jolt-keccak-gkr/src/transcript.rs::product_point`). -/
def layerSpace [Fintype F] [DecidableEq F] (params : Params F) (shape : Shape) :
    Finset (LayerChallenges shape F) :=
  params.productPoints ×ˢ Finset.univ ×ˢ Finset.univ ×ˢ Finset.univ

/-- The soundness error of one layer. The product point gives `(productBits - 1) / |S|`, the
`layerRounds` rounds give `3 / |F|` each and `β` gives `2 / |F|`. These match the degrees in
`crates/binary-jolt-keccak/src/schedule.rs::challenge_policy`. -/
noncomputable def layerError [Fintype F] (params : Params F) (shape : Shape) : ℝ≥0∞ :=
  ((params.rmfe.productBits - 1 : ℕ) : ℝ≥0∞) / (params.productPoints.card : ℝ≥0∞) +
    ((3 * shape.layerRounds + 2 : ℕ) : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞)

end BinaryJoltQed.Piop.Keccak
