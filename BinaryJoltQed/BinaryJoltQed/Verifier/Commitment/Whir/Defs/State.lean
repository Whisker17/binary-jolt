import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Messages
import BinaryJoltQed.Verifier.Commitment.Interface

/-!
# Retained state, batches and opening results

The commit phase leaves the verifier a state: the root, the commit's out-of-domain samples and
the schedule. The opening phase uses it. At the start of each level the verifier batches the
claims that the previous level produced into the running claim. A batch records those claims
and the challenges that combine them. `Opened` collects the values the opening phase computes.

## Main definitions

* `State`: the state the commit phase leaves.
* `Opened`: the intermediate values of an opening.
* `Batch`: one batch of claims.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The state the WHIR commit phase leaves for the opening phase.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirVerifierState` -/
structure State where
  /-- The hash suite of the Merkle trees. -/
  suite : HashSuite
  /-- The geometry of the committed table. -/
  geometry : BitsGeometry
  /-- The Merkle root of level 0. -/
  root : Digest
  /-- The commit's out-of-domain samples, each a point and its claimed value. -/
  samples : Array (F128 × F128)
  /-- The schedule that the parameter set and the geometry select. -/
  schedule : Schedule
  /-- The identifier of the parameter set. -/
  parameters : UInt8

/-- The values an opening computes, grouped by kind. Each array is indexed in level order. Rust
interleaves them instead: it computes one level's positions and folded values before the next
level's batch. Take `openedOf` with a schedule that has a level, such as any valid schedule.
Then `levelZero` equals the first entry of `batched`.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk` -/
structure Opened where
  /-- The running claim entering level 0, after the commit samples are batched in. -/
  levelZero : F128
  /-- The running claim entering each level, after its batch. -/
  batched : Array F128
  /-- The opened positions of each level, ascending and distinct. -/
  positions : Array (Array Nat)
  /-- The folded leaf value at each opened position of each level. -/
  folded : Array (Array F128)
  /-- The two sides of the closing identity. One is the final claim, and the other is the value the
    final message and weight predict. -/
  closing : F128 × F128

/-- One batch of claims, added to the running claim with powers of two challenges. The claims
are the folded leaf values at the opened positions and the out-of-domain sample values. The
batch's weight polynomial acts on the variables after `offset`.
`crates/binary-jolt-verifier/src/whir/claim_batch.rs::combination` -/
structure Batch where
  /-- The challenge $\lambda$ that combines the folded leaf values. -/
  lam : F128
  /-- The challenge $\gamma$ that combines the out-of-domain sample values. -/
  gam : F128
  /-- The number of variables folded before the batch. -/
  offset : Nat
  /-- The opened positions whose folded values the batch claims. -/
  positions : Array Nat
  /-- The folded leaf values at `positions`. -/
  values : Array F128
  /-- The out-of-domain samples, each a point and its claimed value. -/
  samples : Array (F128 × F128)

end BinaryJoltQed.Verifier.Whir
