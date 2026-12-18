import BinaryJoltQed.Piop.Keccak.Defs.Layer

/-!
# The tail of the Keccak GKR

After the last layer, the verifier turns the first committed scalar and the last layer claim into
openings of the committed boundary table. A slot sum-check checks the middle states when there is
more than one segment. A sum-check over the low instance bits and the slot reduces the last claim
to 64 bit slices. A fresh point batches the slices into one opening.

## Main definitions

* `middleValue`: the value of the first committed scalar on true segment starts.
* `slotSegment`, `atSlices`: the segment factor and the slice contraction of the tail checks.
* `verifyTail`: the tail verifier as a function of the messages and challenges.
* `TailProver`, `tailSpace`, `tailError`: an adaptive prover, the challenge space and the
  soundness error.
-/

namespace BinaryJoltQed.Piop.Keccak

open scoped ENNReal

variable {F : Type} [Field F]

/-- The challenges of the head in the order the verifier draws them: the segment point, then
the lane point (`crates/binary-jolt-keccak-gkr/src/verify.rs::verify_head`). -/
abbrev HeadChallenges (shape : Shape) (F : Type) :=
  (Fin shape.segLog → F) × (Fin 5 → F)

/-- The value of the first committed scalar on true segment starts. It sums the lane words of the
start of segment `m + 1`, weighted by the head point at segment `m` and the lane
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify_head`). -/
def middleValue {shape : Shape} (params : Params F) (output : OutputClaim shape F)
    (start : States) (head : HeadChallenges shape F) : F :=
  ∑ m : Fin (shape.segments - 1),
    eqAt head.1 m.val * ∑ lane : Fin 25,
      eqAt head.2 lane.val *
        laneValue params.wordBasis output.point (fun inst => start inst (m.val + 1)) lane

/-- The lane coordinates of a slot point
(`crates/binary-jolt-keccak-gkr/src/verify.rs::slot_weights`). -/
def slotLane {shape : Shape} (slot : Fin shape.slotLog → F) (i : Fin 5) : F :=
  slot (Fin.castAdd shape.segLog i)

/-- The segment coordinates of a slot point
(`crates/binary-jolt-keccak-gkr/src/verify.rs::slot_weights`). -/
def slotSegmentPart {shape : Shape} (slot : Fin shape.slotLog → F) (i : Fin shape.segLog) : F :=
  slot (Fin.natAdd 5 i)

/-- The segment factor of a slot. Segment `m` of `segment` meets the slot state `first + m`, for
`m < count` (`crates/binary-jolt-keccak-gkr/src/verify.rs::slot_weights`). -/
def slotSegment {shape : Shape} (segment : Fin shape.segLog → F) (slot : Fin shape.slotLog → F)
    (first count : ℕ) : F :=
  ∑ m : Fin count, eqAt segment m.val * eqAt (slotSegmentPart slot) (first + m.val)

/-- The weights at the lane point `lanePoint`, contracted with the 64 bit slices
(`crates/binary-jolt-keccak-gkr/src/verify/weights.rs::Weights::at_slices`). -/
def atSlices (weights : Fin 1600 → F) (lanePoint : Fin 5 → F) (slices : Fin 64 → F) : F :=
  ∑ lane : Fin 25, eqAt lanePoint lane.val * ∑ z : Fin 64, weights (position lane z) * slices z

/-- The multilinear extension of the instance weights at the low point
(`crates/binary-jolt-keccak-gkr/src/primitives/multilinear.rs::multilinear_eval`). -/
def muAt (mu : Fin 16 → F) (low : Fin 4 → F) : F :=
  ∑ i : Fin 16, eqAt low i.val * mu i

/-- The messages of the tail, in the order the proof sends them. The middle messages are present
iff there is more than one segment
(`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::verify_tail_inner`). -/
structure TailMessages (shape : Shape) (F : Type) where
  /-- The coefficients of `1` and `x ^ 2` in each middle slot round. -/
  middleRounds : Fin shape.middleRoundCount → Fin 2 → F
  /-- The claimed middle word at the instance point and the middle slot point. -/
  middleWord : Fin shape.middleCount → F
  /-- The coefficients of `1` and `x ^ 2` in each low instance round. -/
  lowRounds : Fin 4 → Fin 2 → F
  /-- The coefficients of `1` and `x ^ 2` in each input slot round. -/
  slotRounds : Fin shape.slotLog → Fin 2 → F
  /-- The 64 bit slices of the boundary table at the input point. -/
  slices : Fin 64 → F

/-- The challenges of the tail in the order the verifier draws them. They are the middle slot
point, the low instance point, the input slot point and the slice point `ρ`. The middle slot
point is empty for one segment
(`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::verify_tail_inner`). -/
abbrev TailChallenges (shape : Shape) (F : Type) :=
  (Fin shape.middleRoundCount → F) × (Fin 4 → F) × (Fin shape.slotLog → F) × (Fin 6 → F)

/-- The middle check. It returns the middle opening, `none` inside `some` for one segment, or
`none` when the check fails (`crates/binary-jolt-keccak-gkr/src/verify.rs::slot_sumcheck`). -/
def verifyMiddle [DecidableEq F] {shape : Shape} (params : Params F)
    (output : OutputClaim shape F) (head : HeadChallenges shape F) (committed : F)
    (messages : TailMessages shape F) (middleSlot : Fin shape.middleRoundCount → F) :
    Option (Option (Opening F (shape.nLog + shape.slotLog + 6))) :=
  if h : 1 < shape.segments then
    let value := foldRounds
      (fun k value => quadRound (messages.middleRounds k) (middleSlot k) value) committed
    let slot : Fin shape.slotLog → F :=
      fun i => middleSlot ⟨i.val, by simpa [Shape.middleRoundCount, h] using i.isLt⟩
    let word := messages.middleWord ⟨0, by simp [Shape.middleCount, h]⟩
    let lanes := ∑ lane : Fin 25, eqAt (slotLane slot) lane.val * eqAt head.2 lane.val
    if slotSegment head.1 slot 1 (shape.segments - 1) * lanes * word = value then
      some (some (wordClaim params.wordBasis (Fin.append output.point slot) word))
    else
      none
  else
    some none

/-- The verifier of the tail. It reads the middle and input messages and returns the openings
(`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::verify_tail_inner`). -/
def verifyTail [DecidableEq F] {shape : Shape} (params : Params F)
    (output : OutputClaim shape F) (head : HeadChallenges shape F) (committed : F)
    (claim : Claim shape F) (messages : TailMessages shape F)
    (challenges : TailChallenges shape F) : Option (Claims shape F) :=
  let (middleSlot, low, slot, rho) := challenges
  match verifyMiddle params output head committed messages middleSlot with
  | none => none
  | some middle =>
    let afterLow := foldRounds
      (fun k value => quadRound (messages.lowRounds k) (low k) value) claim.value
    let afterSlot := foldRounds
      (fun k value => quadRound (messages.slotRounds k) (slot k) value) afterLow
    let segment := slotSegment (segmentPoint claim.point) slot 0 shape.segments
    if muAt claim.mu low * segment * atSlices claim.weights (slotLane slot) messages.slices =
        afterSlot then
      some
        { middle := middle
          inputs :=
            { point := Fin.append (Fin.append (joinInstance low (packPoint claim.point)) slot) rho
              value := ∑ z : Fin 64, eqAt rho z.val * messages.slices z }
          output :=
            wordClaim params.wordBasis (Fin.append output.point head.2)
              (∑ lane : Fin 25, eqAt head.2 lane.val * output.lanes lane) }
    else
      none

/-- An adaptive prover of the tail. Each message is a function of the tail challenges drawn
before it, and no message follows `ρ`. For one segment the middle point is empty and the middle
messages are absent (`crates/binary-jolt-keccak-gkr/src/backend.rs::ProvingClaim::prove_tail`). -/
structure TailProver (shape : Shape) (F : Type) where
  /-- Middle round `k` from the middle slot challenges before `k`. -/
  middleRound :
    Fin shape.middleRoundCount → (Fin shape.middleRoundCount → F) → Fin 2 → F
  /-- The middle word from the middle slot point. -/
  middleWord : (Fin shape.middleRoundCount → F) → Fin shape.middleCount → F
  /-- Low round `k` from the middle slot point and the low challenges before `k`. -/
  lowRound : (Fin shape.middleRoundCount → F) → Fin 4 → (Fin 4 → F) → Fin 2 → F
  /-- Input slot round `k` from the earlier points and the slot challenges before `k`. -/
  slotRound :
    (Fin shape.middleRoundCount → F) → (Fin 4 → F) → Fin shape.slotLog →
      (Fin shape.slotLog → F) → Fin 2 → F
  /-- The bit slices from the middle slot, low and input slot points. -/
  slices :
    (Fin shape.middleRoundCount → F) → (Fin 4 → F) → (Fin shape.slotLog → F) → Fin 64 → F

/-- The messages that `prover` sends against `challenges`
(`crates/binary-jolt-keccak-gkr/src/backend.rs::ProvingClaim::prove_tail`). -/
def TailProver.messages {shape : Shape} (prover : TailProver shape F)
    (challenges : TailChallenges shape F) : TailMessages shape F :=
  let (middleSlot, low, slot, _) := challenges
  { middleRounds := fun k => prover.middleRound k (prefixOf middleSlot k.val)
    middleWord := prover.middleWord middleSlot
    lowRounds := fun k => prover.lowRound middleSlot k (prefixOf low k.val)
    slotRounds := fun k => prover.slotRound middleSlot low k (prefixOf slot k.val)
    slices := prover.slices middleSlot low slot }

/-- The challenge space of the tail: every challenge uniform on `F`
(`crates/binary-jolt-keccak-gkr/src/transcript.rs::Transcript::sumcheck_round`). -/
def tailSpace [Fintype F] [DecidableEq F] (shape : Shape) : Finset (TailChallenges shape F) :=
  Finset.univ

/-- The soundness error of the tail. The middle rounds give `2 / |F|` each when there is more
than one segment. The low and input slot rounds give `2 / |F|` each, and `ρ` gives `6 / |F|`.
These match `crates/binary-jolt-keccak/src/schedule.rs::challenge_policy`. -/
noncomputable def tailError (F : Type) [Fintype F] (shape : Shape) : ℝ≥0∞ :=
  ((2 * shape.middleRoundCount + 2 * (4 + shape.slotLog) + 6 : ℕ) : ℝ≥0∞) /
    (Fintype.card F : ℝ≥0∞)

end BinaryJoltQed.Piop.Keccak
