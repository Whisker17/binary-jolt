import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Basis
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.State

/-!
# Batched claims and weights

At the start of each level the verifier adds a batch of claims to the running claim. It combines
the folded leaf values with powers of $\lambda$ and the sample values with powers of $\gamma$.
At the closing identity the verifier combines each batch's query weights with the same powers.
This module gives both sums as executable code, with powers computed by Horner's rule.

## Main definitions

* `powerSum`: the sum $\sum_j \gamma^{j+1} x_j$ by Horner's rule.
* `Batch.claim`: the claim a batch adds to the running claim.
* `Batch.eval`: the weight a batch adds to the final weight at the final point.

## Main results

This module states no theorems. `Commitment/Whir/Batch.lean` proves that the three agree with
`powerSpec`, `Batch.claimSpec` and `Batch.weight`.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The combination $\sum_j \gamma^{j+1} x_j$ of `values`, by Horner's rule from the last value:
$\gamma (x_0 + \gamma (x_1 + \cdots))$. Powers start at exponent one, and an empty list gives 0.
`crates/binary-jolt-verifier/src/whir/challenge.rs::ClaimCoefficients::weighted_sum` -/
def powerSum (γ : F128) (values : List F128) : F128 :=
  values.foldr (fun value rest => γ * (value + rest)) 0

/-- The claim a batch adds to the running claim. It combines the folded values with powers of
$\lambda$ and the sample values with powers of $\gamma$.
`crates/binary-jolt-verifier/src/whir/claim_batch.rs::ClaimBatch::combination` -/
def Batch.claim (batch : Batch) : F128 :=
  powerSum batch.lam batch.values.toList + powerSum batch.gam (batch.samples.toList.map (·.2))

/-- The weight a batch adds to the final weight at the final point $q$. Let $q'$ be the
coordinates of $q$ from the batch's offset on. The weight combines the query weights at $q'$ of
the positions with powers of $\lambda$ and those of the sample points with powers of $\gamma$.
Lean computes every query weight with `pointWeight`. Rust uses `sample_weight` for the samples
and the scaled product form `QueryWeights` for the positions. Rust also gives a position weight
0, and fails on any sample, when $|q'|$ differs from the batch's code dimension $c$. Rust's
position form also gives 0 when $|q'| > 32$. In a shaped opening $|q'| = c$ for every batch. A
batch with positions comes from a level with $c \le d \le 32$. Its suffix therefore has at most
32 coordinates. The commit batch at level 0 may have 33 coordinates when `logRows` is 32. Lean and
Rust still agree on it because it has no positions and `sample_weight` accepts 33 coordinates.
`crates/binary-jolt-verifier/src/whir/claim_batch.rs::ClaimBatch::weight` and
`crates/binary-jolt-verifier/src/whir/code.rs::QueryWeights::at` -/
def Batch.eval (batch : Batch) (finalPoint : Array F128) : F128 :=
  let tail := finalPoint.extract batch.offset finalPoint.size
  let weight := fun z => pointWeight (coordinates z tail.size) tail
  powerSum batch.lam (batch.positions.toList.map fun x => weight (ofRaw x)) +
    powerSum batch.gam (batch.samples.toList.map fun sample => weight sample.1)

end BinaryJoltQed.Verifier.Whir
