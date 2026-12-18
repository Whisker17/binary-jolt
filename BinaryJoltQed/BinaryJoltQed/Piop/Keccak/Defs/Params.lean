import BinaryJoltQed.Piop.Keccak.Defs.Permutation
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Basic.ENNReal.Inv
import Mathlib.Data.Nat.Log

/-!
# The parameters of the Keccak GKR

The reduction runs over a field `F` of characteristic two. It takes the batch dimensions and a
packing of sixteen instances into one field element. It also takes the basis of a lane word and
the set of product points.

## Main definitions

* `Shape`: the number of instances and the rounds per segment, with the derived dimensions.
* `Rmfe`: a reverse multiplication-friendly embedding of sixteen bits into binary polynomials.
* `Params`: the packing, the word basis and the product point set.
* `eqAt`, `bitValue`, `uniformProb`: the equality polynomial, bits in the field and uniform
  probabilities.
-/

namespace BinaryJoltQed.Piop.Keccak

open scoped ENNReal

/-- Variables of a position: six for the bit, then five for the lane
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::LOCAL_VARS`). -/
abbrev localVars : ℕ := 11

/-- The batch of a reduction (`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape`). The 24 rounds
split into segments of `depth` rounds, and the states between segments are committed. Rust also
requires `9 ≤ nLog ≤ 32` in `crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::new`. -/
structure Shape where
  /-- The base-two logarithm of the number of instances. -/
  nLog : ℕ
  /-- The rounds in one segment. -/
  depth : ℕ
  /-- A segment has at least one round. -/
  depth_pos : 0 < depth
  /-- The segments cover the 24 rounds exactly. -/
  depth_dvd : depth ∣ 24
  /-- An instance index has at least the four variables of a pack of sixteen. -/
  pack_le : 4 ≤ nLog

namespace Shape

variable (shape : Shape)

/-- The number of segments (`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::segments`). -/
def segments : ℕ := 24 / shape.depth

/-- The variables of a segment index, with padded segments up to a power of two
(`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::seg_log`). -/
def segLog : ℕ := Nat.clog 2 shape.segments

/-- The variables of a pack index: the instance index without its low four bits
(`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::pack_vars`). -/
def packVars : ℕ := shape.nLog - 4

/-- The variables that the layer sum-check binds before the positions: a pack, then a segment
(`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::y_vars`). -/
abbrev yVars : ℕ := shape.packVars + shape.segLog

/-- The rounds of one layer sum-check
(`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::layer_rounds`). -/
abbrev layerRounds : ℕ := shape.yVars + localVars

/-- The variables of a slot of the committed table: five for the lane, then the segment. Rust
computes the logarithm of the padded slot count, which is the same number
(`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::slot_log`). -/
abbrev slotLog : ℕ := 5 + shape.segLog

/-- The middle slot rounds of the tail: `slotLog` for more than one segment and none otherwise
(`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::verify_tail_inner`). -/
def middleRoundCount : ℕ := if 1 < shape.segments then shape.slotLog else 0

/-- The committed scalars, and also the middle words: one for more than one segment and none
otherwise (`crates/binary-jolt-keccak-gkr/src/verify.rs::verify_head`). -/
def middleCount : ℕ := if 1 < shape.segments then 1 else 0

/-- The round, counted from 0, that the layer at backward step `step` undoes in segment `m`
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_prologue`). -/
def roundIndex (m step : ℕ) : ℕ := shape.depth * (m + 1) - step - 1

end Shape

/-- A reverse multiplication-friendly embedding (`crates/binary-jolt-keccak-gkr/src/rmfe.rs::Rmfe`).
It sends sixteen bits to a binary polynomial, and the projection of a product of two embeddings is
the bitwise AND of what they embed. Rust stores both maps as bit masks. -/
structure Rmfe where
  /-- The number of coefficients of an embedding
  (`crates/binary-jolt-keccak-gkr/src/rmfe.rs::EMBED_BITS`). -/
  embedBits : ℕ
  /-- The coefficients of the embedding of each unit vector, as a bit mask. -/
  embed : Fin 16 → ℕ
  /-- For each output bit, the mask of product coefficients whose parity is that bit. -/
  project : Fin 16 → ℕ

namespace Rmfe

variable (rmfe : Rmfe)

/-- The number of coefficients of a product of two embeddings
(`crates/binary-jolt-keccak-gkr/src/rmfe.rs::PROD_BITS`). -/
def productBits : ℕ := 2 * rmfe.embedBits - 1

/-- The embedding of sixteen bits, as the coefficients of a binary polynomial
(`crates/binary-jolt-keccak-gkr/src/rmfe.rs::Rmfe::embed`). -/
def embedding (a : Fin 16 → ZMod 2) (b : ℕ) : ZMod 2 :=
  ∑ i, if (rmfe.embed i).testBit b then a i else 0

/-- The product of two binary polynomials given by their coefficients
(`crates/binary-jolt-keccak-gkr/src/rmfe.rs::PROD_BITS`). -/
def polyMul (p q : ℕ → ZMod 2) (c : ℕ) : ZMod 2 :=
  ∑ t : Fin (c + 1), p t * q (c - t)

/-- Bit `i` of the projection of a product polynomial
(`crates/binary-jolt-keccak-gkr/src/verify.rs::project_product`). -/
def projectBit (i : Fin 16) (p : ℕ → ZMod 2) : ZMod 2 :=
  ∑ c : Fin rmfe.productBits, if (rmfe.project i).testBit c then p c else 0

/-- The embedding has degree below `embedBits`, and the projection of a product of embeddings is
the AND of the embedded bits (`crates/binary-jolt-keccak-gkr/src/rmfe.rs::RMFE`). -/
def Correct : Prop :=
  (∀ i b, (rmfe.embed i).testBit b = true → b < rmfe.embedBits) ∧
    ∀ (a b : Fin 16 → ZMod 2) (i : Fin 16),
      rmfe.projectBit i (polyMul (rmfe.embedding a) (rmfe.embedding b)) = a i * b i

end Rmfe

/-- The parameters of a Keccak GKR over the field `F`. Rust fixes them to the field of order
`2 ^ 128`, the static packing and the polynomial basis
(`crates/binary-jolt-keccak-gkr/src/rmfe.rs::RMFE`). -/
structure Params (F : Type) where
  /-- The packing of the sixteen instances of a pack. -/
  rmfe : Rmfe
  /-- The element `ξ`: bit `z` of a lane word weighs `ξ ^ z`. Rust uses the polynomial basis,
  `ξ = X` (`crates/binary-jolt-keccak-gkr/src/protocol.rs::first_claim`). -/
  wordBasis : F
  /-- The verifier draws the product point uniformly from this set. Rust draws outside the
  subfield of order `2 ^ 64` (`crates/binary-jolt-keccak-gkr/src/transcript.rs::product_point`). -/
  productPoints : Finset F

variable {F : Type} [Field F]

/-- A bit as an element of the field
(`crates/binary-jolt-keccak-gkr/src/primitives/multilinear.rs::multilinear_eval`). -/
def bitValue (b : ZMod 2) : F :=
  if b = 1 then 1 else 0

/-- The equality polynomial at the point `r` and the index `b`, least significant bit first
(`crates/binary-jolt-keccak-gkr/src/primitives/multilinear.rs::eq_table`). -/
def eqAt {n : ℕ} (r : Fin n → F) (b : ℕ) : F :=
  ∏ i : Fin n, if b.testBit i.val then r i else 1 - r i

namespace Params

variable (params : Params F)

/-- The fixed word tail of `crates/binary-jolt-keccak-gkr/src/claims.rs::word_claim` is defined:
no factor $1 + \xi^{2^k}$ vanishes. -/
def WordTailDefined : Prop :=
  ∀ k : Fin 6, 1 + params.wordBasis ^ 2 ^ k.val ≠ 0

/-- Distinct 64-bit words have distinct packed values $\sum_z \xi^z b_z$. Rust's polynomial basis
has this property (`crates/binary-jolt-keccak-gkr/src/protocol.rs::first_claim`). -/
def WordsInjective : Prop :=
  ∀ a b : Fin 64 → ZMod 2,
    ∑ z, params.wordBasis ^ z.val * bitValue (a z) =
        ∑ z, params.wordBasis ^ z.val * bitValue (b z) →
      a = b

end Params

open Classical in
/-- The probability that a uniform element of `space` satisfies `event`. An empty space gives
probability zero. It models a challenge drawn by
`crates/binary-jolt-keccak-gkr/src/transcript.rs::Transcript::sumcheck_round`. -/
noncomputable def uniformProb {Ω : Type} (space : Finset Ω) (event : Ω → Prop) : ℝ≥0∞ :=
  ((space.filter event).card : ℝ≥0∞) / (space.card : ℝ≥0∞)

end BinaryJoltQed.Piop.Keccak
