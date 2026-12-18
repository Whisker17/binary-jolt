import BinaryJoltQed.Piop.Keccak.Defs.Opening

/-!
# The chain of layers and the whole Keccak GKR reduction

The head turns the output claim into the first layer claim. The chain runs one layer per round of
a segment, and the tail ends in the openings.

## Main definitions

* `firstClaim`: the claim about the segment ends that the head draws.
* `verifyChain`, `ChainProver`, `chainSpace`, `chainError`: the chain of `depth` layers.
* `verifyReduction`, `ReductionProver`, `reductionSpace`, `reductionError`: the whole reduction.
-/

namespace BinaryJoltQed.Piop.Keccak

open scoped ENNReal

variable {F : Type} [Field F]

/-- The first layer claim, about the segment ends. Its value is the committed scalar plus the
output lanes at the last segment. Its instance weights and point come from the caller's instance
point and the head segment point (`crates/binary-jolt-keccak-gkr/src/verify.rs::verify_head`). -/
def firstClaim {shape : Shape} (params : Params F) (output : OutputClaim shape F) (committed : F)
    (head : HeadChallenges shape F) : Claim shape F where
  value :=
    committed +
      eqAt head.1 (shape.segments - 1) * ∑ lane : Fin 25, eqAt head.2 lane.val * output.lanes lane
  mu := fun i => eqAt (lowPart output.point) i.val
  point := Fin.append (packPart output.point) head.1
  weights := outputWeights params.wordBasis head.2

/-- The verifier of the chain: layer `k` runs at backward step `k` on the claim of layer `k - 1`
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
def verifyChain [DecidableEq F] (params : Params F) {shape : Shape} (claim : Claim shape F)
    (messages : Fin shape.depth → LayerMessages shape F params.rmfe.productBits)
    (challenges : Fin shape.depth → LayerChallenges shape F) : Option (Claim shape F) :=
  (List.finRange shape.depth).foldlM
    (fun current k => verifyLayer params k current (messages k) (challenges k)) claim

/-- The challenges of the layers before `k`, with the later ones replaced by zero
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
def layersBefore {shape : Shape} (challenges : Fin shape.depth → LayerChallenges shape F)
    (k : ℕ) (i : Fin shape.depth) : LayerChallenges shape F :=
  if i.val < k then challenges i else 0

/-- An adaptive prover of the chain: the prover of layer `k` is a function of the challenges of
the layers before `k`
(`crates/binary-jolt-keccak-gkr/src/backend.rs::ProvingClaim::prove_layer`). -/
abbrev ChainProver (shape : Shape) (F : Type) (productBits : ℕ) :=
  Fin shape.depth → (Fin shape.depth → LayerChallenges shape F) →
    LayerProver shape F productBits

/-- The messages that `prover` sends against the layer challenges `challenges`
(`crates/binary-jolt-keccak-gkr/src/backend.rs::ProvingClaim::prove_layer`). -/
def ChainProver.messages {shape : Shape} {productBits : ℕ}
    (prover : ChainProver shape F productBits)
    (challenges : Fin shape.depth → LayerChallenges shape F) (k : Fin shape.depth) :
    LayerMessages shape F productBits :=
  (prover k (layersBefore challenges k.val)).messages (challenges k)

/-- The challenge space of the chain: independent layer challenges from `layerSpace`
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_draw`). -/
def chainSpace [Fintype F] [DecidableEq F] (params : Params F) (shape : Shape) :
    Finset (Fin shape.depth → LayerChallenges shape F) :=
  Fintype.piFinset fun _ => layerSpace params shape

/-- The soundness error of the chain: `depth` times the error of one layer, as in
`crates/binary-jolt-keccak/src/schedule.rs::challenge_policy`. -/
noncomputable def chainError [Fintype F] (params : Params F) (shape : Shape) : ℝ≥0∞ :=
  (shape.depth : ℝ≥0∞) * layerError params shape

/-- The messages of the whole reduction
(`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::proof_len`). -/
structure ReductionMessages (shape : Shape) (F : Type) (productBits : ℕ) where
  /-- The committed scalar, sent iff there is more than one segment. -/
  committed : Fin shape.middleCount → F
  /-- The messages of each layer. -/
  layers : Fin shape.depth → LayerMessages shape F productBits
  /-- The messages of the tail. -/
  tail : TailMessages shape F

/-- The challenges of the whole reduction: the head, each layer, then the tail
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
abbrev ReductionChallenges (shape : Shape) (F : Type) :=
  HeadChallenges shape F × (Fin shape.depth → LayerChallenges shape F) × TailChallenges shape F

/-- The committed scalar that the verifier uses: the message for more than one segment, zero
otherwise (`crates/binary-jolt-keccak-gkr/src/verify.rs::verify_head`). -/
def committedScalar (shape : Shape) (committed : Fin shape.middleCount → F) : F :=
  if h : 1 < shape.segments then committed ⟨0, by simp [Shape.middleCount, h]⟩ else 0

/-- The verifier of the whole reduction. It returns the openings, or `none` when a check fails
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
def verifyReduction [DecidableEq F] (params : Params F) {shape : Shape}
    (output : OutputClaim shape F)
    (messages : ReductionMessages shape F params.rmfe.productBits)
    (challenges : ReductionChallenges shape F) : Option (Claims shape F) :=
  let (head, layers, tail) := challenges
  let committed := committedScalar shape messages.committed
  match verifyChain params (firstClaim params output committed head) messages.layers layers with
  | none => none
  | some claim => verifyTail params output head committed claim messages.tail tail

/-- An adaptive prover of the whole reduction. Each part is a function of the challenges drawn
before it (`crates/binary-jolt-keccak-gkr/src/backend.rs::GkrSchedule::prove_head`). -/
structure ReductionProver (shape : Shape) (F : Type) (productBits : ℕ) where
  /-- The committed scalar from the head challenges. -/
  committed : HeadChallenges shape F → Fin shape.middleCount → F
  /-- The chain prover from the head challenges. -/
  chain : HeadChallenges shape F → ChainProver shape F productBits
  /-- The tail prover from the head and layer challenges. -/
  tail : HeadChallenges shape F → (Fin shape.depth → LayerChallenges shape F) → TailProver shape F

/-- The messages that `prover` sends against `challenges`
(`crates/binary-jolt-keccak-gkr/src/backend.rs::GkrSchedule::prove_head`). -/
def ReductionProver.messages {shape : Shape} {productBits : ℕ}
    (prover : ReductionProver shape F productBits) (challenges : ReductionChallenges shape F) :
    ReductionMessages shape F productBits :=
  let (head, layers, tail) := challenges
  { committed := prover.committed head
    layers := (prover.chain head).messages layers
    tail := (prover.tail head layers).messages tail }

/-- The challenge space of the whole reduction: uniform head and tail challenges and layer
challenges from `chainSpace` (`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
def reductionSpace [Fintype F] [DecidableEq F] (params : Params F) (shape : Shape) :
    Finset (ReductionChallenges shape F) :=
  Finset.univ ×ˢ chainSpace params shape ×ˢ tailSpace shape

/-- The soundness error of the whole reduction. The head point gives `(segLog + 5) / |F|`, the
lane point of the output opening gives `5 / |F|`, then the chain and the tail add theirs
(`crates/binary-jolt-keccak/src/schedule.rs::challenge_policy`). -/
noncomputable def reductionError [Fintype F] (params : Params F) (shape : Shape) : ℝ≥0∞ :=
  ((shape.segLog + 10 : ℕ) : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞) + chainError params shape +
    tailError F shape

end BinaryJoltQed.Piop.Keccak
