import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Basis
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Messages

/-!
# Round updates and the leaf fold

Each fold round of a WHIR level updates the running claim from the round message and the
round's challenges. After a level's rounds, the verifier folds each opened leaf by the same
challenges at the leaf's position. This module gives both computations as executable code.

## Main definitions

* `nextClaim`: the running claim after one round, or `none` when the round message and the
  challenges have different forms.
* `foldRound`: one round of the leaf fold on one pair of lanes.
* `foldLeaf`: the fold of one opened leaf through all of a level's rounds.

## Main results

This module states no theorems. `Commitment/Whir/Fold.lean` proves that both kernels agree with
`claimSpec` and `foldSpec`.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The running claim after one round, from the claim $\sigma$, the round message and the
round's challenges. A scalar round gives $((u_2 a + \sigma + u_2)\, a) + u_0$ by Horner's rule.
An affine round adds $b\, (e_0 + a (e_0 + e_1))$. A message and challenges of different forms
give `none`, where Rust reports `Shape` on `Rounds`.
`crates/binary-jolt-verifier/src/whir/fold.rs::FoldChallenges::next_claim` -/
def nextClaim (σ : F128) (round : Round) (challenge : Challenge) : Option F128 :=
  match challenge, round with
  | .scalar a, .scalar u₀ u₂ =>
    some ((u₂ * a + (σ + u₂)) * a + u₀)
  | .affine a b, .affine u₀ u₂ e₀ e₁ =>
    some ((u₂ * a + (σ + u₂)) * a + u₀ + b * (e₀ + a * (e₀ + e₁)))
  | .scalar _, .affine .. => none
  | .affine .., .scalar .. => none

/-- One round of the leaf fold on the even lane $f_0$ and the odd lane $f_1$, at the position
element $y$. A scalar round gives $f_0 + a (f_0 + f_1)$. An affine round gives
$(1 + a) f_0 + (a + b y) f_1$.
`crates/binary-jolt-verifier/src/whir/fold.rs::fold_in_place` -/
def foldRound (challenge : Challenge) (y even odd : F128) : F128 :=
  match challenge with
  | .scalar a => even + a * (even + odd)
  | .affine a b => even * (1 + a) + odd * (a + b * y)

/-- The fold of leaf number `leaf` of `leaves` through `rounds` at the position element `y`. The
lanes are the leaf's 16-byte field elements, as many as its width holds. Each round folds
adjacent lanes with `foldRound`, low lane bit first, and the result is the one lane left. Rust
requires $2^{|\mathrm{rounds}|}$ lanes. It first reports `LengthOverflow` on `LaneValues` when
$2^{|\mathrm{rounds}|}$ does not fit in `usize`. For a representable width it reports `Shape` on
`LaneValues` on any other lane count. Lean checks neither and pads a missing odd lane with 0.
A valid schedule gives each level $k \le \mu \le 33$ rounds, which fit in `usize` on a 64-bit
host. Authentication gives leaves of $16 \cdot 2^k$ bytes.
`crates/binary-jolt-verifier/src/whir/fold.rs::fold_leaf` and
`crates/binary-jolt-verifier/src/whir/fold.rs::LeafFold::folded_leaf_view` -/
def foldLeaf (rounds : Array Challenge) (leaves : Leaves) (leaf : Nat) (y : F128) : F128 :=
  let lanes := (List.range (leaves.width / 16)).map (leaves.elem leaf)
  foldLevels (fun challenge => foldRound challenge y) rounds.toList lanes

end BinaryJoltQed.Verifier.Whir
