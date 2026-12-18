import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Formulas
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Draws
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Lookup

/-!
# WHIR shape predicates

The schedule fixes the rounds, nonce sites, field counts and draws. The standalone decoder
also reads two counts per level. The production verifier derives the number of leaves and
siblings from the positions that it draws before reading the Merkle proof.

## Main definitions

* `NonceOk`: a nonce fits its difficulty.
* `LevelProof.Shaped`, `Opening.Shaped`: a proof has the shape the schedule fixes.
* `Opening.WireShaped`: the standalone decoder's bounds on explicit counts.
* `siblingCount`, `Opening.StreamShaped`: the exact hint sizes for the execution stream.
* `State.WellFormed`: the commit state holds the schedule its parameters select.
* `LevelDraws.Shaped`, `Draws.Shaped`: the draws have the counts the schedule fixes.

## Main results

This module states no theorems. `Commitment/Whir/Draws.lean` proves that shaped draws split
uniquely.
-/

namespace BinaryJoltQed.Verifier.Whir

/-- The nonce fits a proof-of-work step of difficulty `bits`. At difficulty 0 the nonce must be
absent. At a positive difficulty it must be present and below $2^{\mathrm{bits} + 7}$.
`crates/binary-jolt-verifier/src/whir/wire.rs::validate_nonce`,
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::nonce_bound` -/
def NonceOk (bits : Nat) (nonce : Option UInt32) : Prop :=
  match nonce with
  | none => bits = 0
  | some nonce => 0 < bits ∧ nonce.toNat < 2 ^ (bits + 7)

/-- The proof of level `i` has the shape that `schedule` fixes, where `level` is level `i` of
the schedule. The field `roundNonce` reads `level.foldBits[j]!` without a bound proof. A valid
schedule has one difficulty per fold round (`Level.validAt`), and then the read stays in range.
On an invalid schedule a missing difficulty reads as 0, which asks for an absent nonce.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof` -/
structure LevelProof.Shaped (schedule : Schedule) (i : Nat) (level : Level) (proof : LevelProof) :
    Prop where
  /-- One round message per folded variable. -/
  rounds : proof.rounds.size = level.k
  /-- Every round is affine at a Johnson level and scalar at an exact level. -/
  forms : ∀ round ∈ proof.rounds, round.isAffine = level.isJohnson
  /-- One nonce per fold round. -/
  nonces : proof.roundNonces.size = level.k
  /-- Each fold round's nonce fits the round's difficulty. -/
  roundNonce : ∀ j (hRound : j < level.k),
    NonceOk level.foldBits[j]! (proof.roundNonces[j]'(by omega))
  /-- The batching nonce fits the batching difficulty of level `i`. -/
  batchNonce : NonceOk (schedule.batchBits i) proof.batchNonce
  /-- The level sends `Level.overflowLen` overflow coefficients. -/
  overflow : proof.message.overflow.size = level.overflowLen
  /-- A level before the last sends the next root and the next level's sample values. The last
  level sends the $2^{\mathrm{res}}$ final values. -/
  message : match proof.message with
    | .next _ _ samples =>
      i + 1 < schedule.levels.size ∧ samples.size = schedule.samplesBefore (i + 1)
    | .final values _ => i + 1 = schedule.levels.size ∧ values.size = 2 ^ schedule.res
  /-- The position nonce fits the position difficulty. -/
  positionNonce : NonceOk level.positionBits proof.positionNonce
  /-- Nonempty leaves have the level's leaf width. -/
  width : proof.leaves.count ≠ 0 → proof.leaves.width = level.leafBytes

/-- The opening proof has the shape that `schedule` fixes.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof`,
`crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody` -/
structure Opening.Shaped (schedule : Schedule) (proof : Opening) : Prop where
  /-- One level proof per level. -/
  levels : proof.levels.size = schedule.levels.size
  /-- The bridge nonce fits the bridge difficulty. -/
  bridgeNonce : NonceOk schedule.bridgeBits proof.bridgeNonce
  /-- Each level proof has its level's shape. -/
  level : ∀ i (hLevel : i < schedule.levels.size),
    LevelProof.Shaped schedule i schedule.levels[i] (proof.levels[i]'(by omega))
  /-- One closing round per closing difficulty. -/
  closing : proof.closingRounds.size = schedule.res
  /-- Every closing round is scalar. -/
  closingForms : ∀ round ∈ proof.closingRounds, round.isAffine = false
  /-- One nonce per closing round. -/
  closingNonces : proof.closingNonces.size = schedule.res
  /-- Each closing round's nonce fits the round's difficulty. -/
  closingNonce : ∀ j (hRound : j < schedule.res),
    NonceOk schedule.closingBits[j] (proof.closingNonces[j]'(by omega))

/-- The standalone opening has the scheduled shape and explicit leaf and digest counts.
Each count fits in 32 bits. At an exact level the proof opens all $2^d$ leaves and sends
no siblings. At a Johnson level it opens between 1 and $\min(\mathrm{queries}, 2^d)$
leaves. It then sends at most $d$ siblings per leaf.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::write_with_schedule` -/
structure Opening.WireShaped (schedule : Schedule) (proof : Opening) : Prop where
  /-- The proof has its schedule's shape. -/
  shape : proof.Shaped schedule
  /-- Every leaf count and digest count is below $2^{32}$. -/
  fits : ∀ levelProof ∈ proof.levels,
    levelProof.leaves.count < 2 ^ 32 ∧ levelProof.digests.size < 2 ^ 32
  /-- Every level's leaves have the level's leaf width, even when there are none. -/
  width : ∀ i (hLevel : i < schedule.levels.size),
    (proof.levels[i]'(by rw [shape.levels]; exact hLevel)).leaves.width =
      schedule.levels[i].leafBytes
  /-- The leaf and digest counts of each level. -/
  counts : ∀ i (hLevel : i < schedule.levels.size),
    let levelProof := proof.levels[i]'(by rw [shape.levels]; exact hLevel)
    match schedule.levels[i].kind with
    | .exact =>
      levelProof.leaves.count = 2 ^ schedule.levels[i].d ∧ levelProof.digests = #[]
    | .johnson queries _ =>
      1 ≤ levelProof.leaves.count ∧
        levelProof.leaves.count ≤ min queries (2 ^ schedule.levels[i].d) ∧
        levelProof.digests.size ≤ levelProof.leaves.count * schedule.levels[i].d

/-- The commit state is consistent. Its schedule is the public trace schedule of its parameter
set and geometry. It holds as many samples as the schedule asks for.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirVerifierState` -/
structure State.WellFormed (state : State) : Prop where
  /-- The schedule is the one the lookup returns. -/
  lookup : publicTrace state.parameters state.geometry = some state.schedule
  /-- The schedule is valid. -/
  valid : state.schedule.valid
  /-- The schedule's row exponent is the geometry's. -/
  geometry : state.schedule.logRows = state.geometry.logRows
  /-- The state holds one sample per commit sample of the schedule. -/
  samples : state.samples.size = state.schedule.commitSamples

/-- The draws of level `i` have the counts that `schedule` fixes, where `level` is level `i`.
These counts are what make the split of the draws unique (`Draws.flatten_inj`). -/
structure LevelDraws.Shaped (schedule : Schedule) (i : Nat) (level : Level) (draws : LevelDraws) :
    Prop where
  /-- Level 0 has no batching pair. Every later level starts with a batching challenge
  $\lambda$. -/
  lam : draws.seeds.isSome ↔ 0 < i
  /-- At a level after the first, the challenge $\gamma$ is present exactly at a Johnson level.
  Level 0 has no batching pair, and `Draws.Shaped.gamma₀` covers its commit samples. -/
  gam : ∀ seeds ∈ draws.seeds, seeds.2.isSome = level.isJohnson
  /-- One set of challenges per fold round. -/
  rounds : draws.rounds.size = level.k
  /-- Every round's challenges are affine at a Johnson level and scalar at an exact level. -/
  forms : ∀ challenge ∈ draws.rounds, challenge.isAffine = level.isJohnson
  /-- One sample point per sample of the next level. -/
  points : draws.points.size = schedule.samplesBefore (i + 1)
  /-- The number of position elements is `Level.wordDraws`. -/
  words : draws.words.size = level.wordDraws

/-- The draws of an opening have the counts that `schedule` fixes. -/
structure Draws.Shaped (schedule : Schedule) (draws : Draws) : Prop where
  /-- The challenge $\gamma_0$ is present exactly when there are commit samples. -/
  gamma₀ : draws.gamma₀.isSome ↔ 0 < schedule.commitSamples
  /-- One group of draws per level. -/
  levels : draws.levels.size = schedule.levels.size
  /-- Each level's draws have its counts. -/
  level : ∀ i (hLevel : i < schedule.levels.size),
    LevelDraws.Shaped schedule i schedule.levels[i] (draws.levels[i]'(by omega))
  /-- One closing challenge per closing round. -/
  closing : draws.closing.size = schedule.res

/-- The number of missing siblings for nonempty, strictly increasing positions in a tree
of depth `depth`. The first path needs one sibling per layer. Each subsequent path joins
the previous path at the bit width of their XOR. The verifier knows both children there.
`crates/binary-jolt-verifier/src/whir/merkle.rs::sibling_count` -/
def siblingCount (depth : Nat) (positions : Array Nat) : Option Nat := do
  let mut previous ← positions[0]?
  guard (previous < 2 ^ depth)
  let mut count := depth
  for position in positions[1:] do
    guard (previous < position ∧ position < 2 ^ depth)
    let height := (previous ^^^ position).log2 + 1
    guard (2 ≤ count + height)
    count := count + height - 2
    previous := position
  return count

/-- The production opening has exactly the leaves and siblings for the supplied draws.
The verifier derives each size after the position challenge. An exact level opens the
whole tree and needs no siblings. The execution stream carries neither count.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::positions`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::hints` -/
structure Opening.StreamShaped (schedule : Schedule) (draws : Draws) (proof : Opening) : Prop where
  /-- The messages and nonces have the scheduled shape. -/
  shape : proof.Shaped schedule
  /-- The transcript supplies the scheduled number of draws at each step. -/
  drawn : draws.Shaped schedule
  /-- Each distinct position contributes one leaf. Only missing siblings contribute digests. -/
  hints : ∀ i (hLevel : i < schedule.levels.size),
    let level := schedule.levels[i]
    let levelProof := proof.levels[i]'(by rw [shape.levels]; exact hLevel)
    let levelDraws := draws.levels[i]'(by rw [drawn.levels]; exact hLevel)
    let positions := level.positionsSpec levelDraws.words
    levelProof.leaves.width = level.leafBytes ∧
    levelProof.leaves.count = positions.size ∧
    match level.kind with
    | .exact => positions.size = 2 ^ level.d ∧ levelProof.digests = #[]
    | .johnson queries _ =>
      positions.size ≤ min queries (2 ^ level.d) ∧
      siblingCount level.d positions = some levelProof.digests.size

end BinaryJoltQed.Verifier.Whir
