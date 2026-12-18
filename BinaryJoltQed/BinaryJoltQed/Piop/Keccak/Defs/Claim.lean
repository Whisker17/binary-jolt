import BinaryJoltQed.Piop.Keccak.Defs.Params

/-!
# Claims of the Keccak GKR

A layer claim is a weighted sum of the state bits of every instance and segment at one level of
the round chain. The reduction starts from an output claim at a caller's instance point. It ends
in openings of the committed boundary table and of the output table.

## Main definitions

* `States`, `levelStates`, `layerStates`: the states of every instance and segment at a level.
* `Claim`, `Claim.Holds`: a layer claim and its relation.
* `SegmentChainHolds`: each segment ends where the next one starts.
* `ChainHolds`: the boundary states and outputs follow the round chain.
* `OutputClaim`, `OutputClaim.Holds`: the claim at the caller's instance point. It splits into
  `OutputClaim.SegmentsHold` (the boundary part) and `OutputClaim.OutputsMatch` (the output part).
* `Opening`, `wordClaim`, `boundaryTable`, `outputTable`, `Claims`: the final openings.
-/

namespace BinaryJoltQed.Piop.Keccak

/-- The state of every instance and segment: `start inst seg` is a 1600-bit state
(`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::slot_log`). -/
abbrev States := ℕ → ℕ → BitState

variable {F : Type} [Field F]

/-- The low four coordinates of an instance point: the instance within a pack
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify_head`). -/
def lowPart {shape : Shape} (point : Fin shape.nLog → F) (i : Fin 4) : F :=
  point ⟨i.val, by have := i.isLt; have := shape.pack_le; omega⟩

/-- The coordinates of an instance point above the low four: the pack
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify_head`). -/
def packPart {shape : Shape} (point : Fin shape.nLog → F) (i : Fin shape.packVars) : F :=
  point ⟨i.val + 4, by have := i.isLt; have := shape.pack_le; unfold Shape.packVars at *; omega⟩

/-- The instance point with low coordinates `low` and pack coordinates `pack`
(`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::verify_tail_inner`). -/
def joinInstance {shape : Shape} (low : Fin 4 → F) (pack : Fin shape.packVars → F)
    (i : Fin shape.nLog) : F :=
  if h : i.val < 4 then
    low ⟨i.val, h⟩
  else
    pack ⟨i.val - 4, by have := i.isLt; have := shape.pack_le; unfold Shape.packVars; omega⟩

/-- The pack coordinates of a layer claim point
(`crates/binary-jolt-keccak-gkr/src/protocol.rs::Claim`). -/
def packPoint {shape : Shape} (point : Fin shape.yVars → F) (i : Fin shape.packVars) : F :=
  point (Fin.castAdd shape.segLog i)

/-- The segment coordinates of a layer claim point
(`crates/binary-jolt-keccak-gkr/src/protocol.rs::Claim`). -/
def segmentPoint {shape : Shape} (point : Fin shape.yVars → F) (i : Fin shape.segLog) : F :=
  point (Fin.natAdd shape.packVars i)

/-- A claim about one level of the round chain
(`crates/binary-jolt-keccak-gkr/src/protocol.rs::Claim`). -/
structure Claim (shape : Shape) (F : Type) where
  /-- The claimed weighted sum. -/
  value : F
  /-- The weight of each of the sixteen instances of a pack. -/
  mu : Fin 16 → F
  /-- The point of the pack and segment variables, pack variables first. -/
  point : Fin shape.yVars → F
  /-- The weight of each of the 1600 positions. -/
  weights : Fin 1600 → F

/-- The claim holds on `table`: its value is the sum over instances, segments and positions of
`eq(point, (pack, segment)) · weights · mu · bit`
(`crates/binary-jolt-keccak-gkr/src/protocol.rs::Claim`). -/
def Claim.Holds {shape : Shape} (claim : Claim shape F) (table : States) : Prop :=
  claim.value =
    ∑ inst : Fin (2 ^ shape.nLog), ∑ seg : Fin (2 ^ shape.segLog), ∑ j : Fin 1600,
      eqAt claim.point (inst.val / 16 + 2 ^ shape.packVars * seg.val) * claim.weights j *
        claim.mu ⟨inst.val % 16, Nat.mod_lt _ (by decide)⟩ * bitValue (table inst seg j)

/-- The states at `level` rounds before the end of each segment, given the segment starts.
Level 0 is the segment end and level `depth` is the segment start. Padded segments are zero
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
def levelStates (shape : Shape) (start : States) (level : ℕ) : States :=
  fun inst seg =>
    if seg < shape.segments then
      rounds (shape.depth * seg) (shape.depth - level) (start inst seg)
    else
      0

/-- The states that the layer at backward step `step` computes from the states `before`. It
applies round `roundIndex seg step` in a real segment and the round without `ι` in a padded one
(`crates/binary-jolt-keccak-gkr/src/verify.rs::layer_prologue`). -/
def layerStates (shape : Shape) (step : ℕ) (before : States) : States :=
  fun inst seg =>
    if seg < shape.segments then
      round (shape.roundIndex seg step) (before inst seg)
    else
      roundCore (before inst seg)

/-- Each segment ends where the next one starts, for every instance. This is the permutation
relation on the committed boundary states, without any output table
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
def SegmentChainHolds (shape : Shape) (start : States) : Prop :=
  ∀ inst < 2 ^ shape.nLog,
    ∀ m, m + 1 < shape.segments → levelStates shape start 0 inst m = start inst (m + 1)

/-- The segment starts and outputs follow the round chain. Each segment ends where the next one
starts, and the last segment ends at the output
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
def ChainHolds (shape : Shape) (start : States) (outputs : ℕ → BitState) : Prop :=
  ∀ inst < 2 ^ shape.nLog,
    (∀ m, m + 1 < shape.segments → levelStates shape start 0 inst m = start inst (m + 1)) ∧
      levelStates shape start 0 inst (shape.segments - 1) = outputs inst

/-- The packed value $\sum_z \xi^z b_z$ of the bits of lane `lane`
(`crates/binary-jolt-keccak-gkr/src/lib.rs::OutputClaim`). -/
def word (ξ : F) (state : BitState) (lane : Fin 25) : F :=
  ∑ z : Fin 64, ξ ^ z.val * bitValue (state (position lane z))

/-- The multilinear extension over instances of the words of lane `lane` at `point`
(`crates/binary-jolt-keccak-gkr/src/lib.rs::OutputClaim`). -/
def laneValue {nLog : ℕ} (ξ : F) (point : Fin nLog → F) (states : ℕ → BitState)
    (lane : Fin 25) : F :=
  ∑ inst : Fin (2 ^ nLog), eqAt point inst.val * word ξ (states inst) lane

/-- The weights of the first claim: lane `lane` weighs `eq(lanePoint, lane)` and bit `z` weighs
`ξ ^ z` (`crates/binary-jolt-keccak-gkr/src/verify/weights.rs::Weights::Output`). -/
def outputWeights (ξ : F) (lanePoint : Fin 5 → F) (j : Fin 1600) : F :=
  eqAt lanePoint (j.val / 64) * ξ ^ (j.val % 64)

/-- A claim at the caller's instance point
(`crates/binary-jolt-keccak-gkr/src/lib.rs::OutputClaim`). -/
structure OutputClaim (shape : Shape) (F : Type) where
  /-- The instance point, drawn by the caller. -/
  point : Fin shape.nLog → F
  /-- The claimed lane words of the output at `point`. -/
  lanes : Fin 25 → F

/-- The segment part of an output claim holds at its point. Each segment end matches the next
segment start, and the last segment end matches the claimed lanes. The middle and input openings
establish this part (`crates/binary-jolt-keccak-gkr/src/claims.rs::Claims`). -/
def OutputClaim.SegmentsHold {shape : Shape} (params : Params F) (claim : OutputClaim shape F)
    (start : States) : Prop :=
  (∀ m, m + 1 < shape.segments → ∀ lane,
      laneValue params.wordBasis claim.point (fun inst => levelStates shape start 0 inst m) lane =
        laneValue params.wordBasis claim.point (fun inst => start inst (m + 1)) lane) ∧
    ∀ lane,
      laneValue params.wordBasis claim.point
          (fun inst => levelStates shape start 0 inst (shape.segments - 1)) lane =
        claim.lanes lane

/-- The caller's output table matches the claimed lanes at the claim point. The output opening
establishes this part when the caller checks that opening against the output table
(`crates/binary-jolt-keccak-gkr/src/claims.rs::output_claim`). -/
def OutputClaim.OutputsMatch {shape : Shape} (params : Params F) (claim : OutputClaim shape F)
    (outputs : ℕ → BitState) : Prop :=
  ∀ lane, laneValue params.wordBasis claim.point outputs lane = claim.lanes lane

/-- The output claim holds: its segment part holds and the output table matches its lanes
(`crates/binary-jolt-keccak-gkr/src/lib.rs::OutputClaim`). -/
def OutputClaim.Holds {shape : Shape} (params : Params F) (claim : OutputClaim shape F)
    (start : States) (outputs : ℕ → BitState) : Prop :=
  claim.SegmentsHold params start ∧ claim.OutputsMatch params outputs

/-- A claimed evaluation of the multilinear extension of a bit table
(`crates/binary-jolt-keccak-gkr/src/claims.rs::Opening`). -/
structure Opening (F : Type) (vars : ℕ) where
  /-- The evaluation point, least significant variable first. -/
  point : Fin vars → F
  /-- The claimed evaluation. -/
  value : F

/-- The opening holds on the bit table `table`
(`crates/binary-jolt-keccak-gkr/src/claims.rs::Opening`). -/
def Opening.Holds {vars : ℕ} (opening : Opening F vars) (table : ℕ → ZMod 2) : Prop :=
  opening.value = ∑ b : Fin (2 ^ vars), eqAt opening.point b.val * bitValue (table b)

/-- The six bit coordinates $\xi^{2^k} / (1 + \xi^{2^k})$ of a word opening
(`crates/binary-jolt-keccak-gkr/src/claims.rs::word_claim`). -/
def wordTail (ξ : F) (k : Fin 6) : F :=
  ξ ^ 2 ^ k.val / (1 + ξ ^ 2 ^ k.val)

/-- The product $\prod_k (1 + \xi^{2^k})$, which scales a word to its opening value
(`crates/binary-jolt-keccak-gkr/src/claims.rs::word_claim`). -/
def wordScale (ξ : F) : F :=
  ∏ k : Fin 6, (1 + ξ ^ 2 ^ k.val)

/-- The opening that a claimed word at `point` gives: the point gains the word tail and the
value is the word divided by `wordScale`
(`crates/binary-jolt-keccak-gkr/src/claims.rs::word_claim`). -/
def wordClaim {n : ℕ} (ξ : F) (point : Fin n → F) (word : F) : Opening F (n + 6) :=
  ⟨Fin.append point (wordTail ξ), (wordScale ξ)⁻¹ * word⟩

/-- The committed boundary table. Index `inst + 2^nLog·slot + 2^(nLog+slotLog)·z` holds bit `z`
of lane `slot % 32` of the start of segment `slot / 32`, and padded lanes and segments are zero
(`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::slot_log`). -/
def boundaryTable (shape : Shape) (start : States) (b : ℕ) : ZMod 2 :=
  let inst := b % 2 ^ shape.nLog
  let slot := b / 2 ^ shape.nLog % 2 ^ shape.slotLog
  let z := b / 2 ^ (shape.nLog + shape.slotLog)
  if h : slot % 32 < 25 ∧ slot / 32 < shape.segments ∧ z < 64 then
    start inst (slot / 32) (position ⟨slot % 32, h.1⟩ ⟨z, h.2.2⟩)
  else
    0

/-- The output table. Index `inst + 2^nLog·lane + 2^(nLog+5)·z` holds bit `z` of lane `lane` of
the output, and padded lanes are zero
(`crates/binary-jolt-keccak-gkr/src/claims.rs::output_claim`). -/
def outputTable (nLog : ℕ) (outputs : ℕ → BitState) (b : ℕ) : ZMod 2 :=
  let inst := b % 2 ^ nLog
  let lane := b / 2 ^ nLog % 32
  let z := b / 2 ^ (nLog + 5)
  if h : lane < 25 ∧ z < 64 then outputs inst (position ⟨lane, h.1⟩ ⟨z, h.2⟩) else 0

/-- The openings that the reduction ends in
(`crates/binary-jolt-keccak-gkr/src/claims.rs::Claims`). -/
structure Claims (shape : Shape) (F : Type) where
  /-- An opening of the whole boundary table at a fresh slot point, present iff there is more
  than one segment. It authenticates the weighted sum over the segment starts after the first
  (`crates/binary-jolt-verifier/src/stages/link/keccak.rs::Routing::finish`). -/
  middle : Option (Opening F (shape.nLog + shape.slotLog + 6))
  /-- The opening of the boundary table that the last layer reduces to. -/
  inputs : Opening F (shape.nLog + shape.slotLog + 6)
  /-- The opening of the output table at the caller's instance point. -/
  output : Opening F (shape.nLog + 5 + 6)

/-- The boundary openings hold on `boundaryTable`
(`crates/binary-jolt-keccak-gkr/src/claims.rs::Claims`). -/
def Claims.BoundaryHolds {shape : Shape} (claims : Claims shape F) (start : States) : Prop :=
  (∀ middle ∈ claims.middle, middle.Holds (boundaryTable shape start)) ∧
    claims.inputs.Holds (boundaryTable shape start)

/-- Every opening holds: the boundary openings on `boundaryTable` and the output opening on
`outputTable` (`crates/binary-jolt-keccak-gkr/src/claims.rs::Claims`). -/
def Claims.Holds {shape : Shape} (claims : Claims shape F) (start : States)
    (outputs : ℕ → BitState) : Prop :=
  claims.BoundaryHolds start ∧ claims.output.Holds (outputTable shape.nLog outputs)

end BinaryJoltQed.Piop.Keccak
