import BinaryJoltQed.Verifier.Commitment.Whir.Defs.WHat

/-!
# Coordinates, query weights and low-first folds

The WHIR verifier evaluates the novel polynomial basis at a point $z$ through the coordinates
$\hat W_0(z), \ldots, \hat W_{n-1}(z)$. The query weight of $z$ at a point $q$ is then a product
with one factor per coordinate of $q$. Several kernels also fold a list of values one variable at
a time, low variable first. This module gives these computations as executable code.

## Main definitions

* `coordinates`: the first $n$ values $\hat W_l(z)$, by the recurrence.
* `pointWeight`: the query weight $\prod_l (1 + q_l + q_l \hat W_l(z))$ from the coordinates.
* `foldPairs`, `foldLevels`: one level and all levels of a low-first fold.
* `novelSum`: the value $\sum_j v_j X_j(z)$ of a message in the novel basis.

## Main results

This module states no theorems. `Commitment/Whir/Basis.lean` proves that `coordinates` and
`pointWeight` agree with the reference formulas.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The first `count` coordinates $\hat W_0(z), \ldots, \hat W_{\mathrm{count}-1}(z)$ of `z`.
The first is `z`, and each later one applies $w \mapsto \kappa_l (w^2 + w)$ with the next
constant of `steps`. The result stops at 33 coordinates because the table has 32 constants. Rust
likewise writes at most 33 slots and rejects longer points in `sample_weight`.
`crates/binary-jolt-verifier/src/whir/sample.rs::sample_coordinates` -/
def coordinates (z : F128) (count : Nat) : Array F128 :=
  if count = 0 then
    #[]
  else
    ((steps.toList.take (count - 1)).scanl (fun w κ => κ * (w * w + w)) z).toArray

/-- The query weight $\prod_l (1 + q_l + q_l w_l)$ of a point with coordinates $w$ at the point
$q$. With $w_l = \hat W_l(z)$ it is the multilinear extension at $q$ of $j \mapsto X_j(z)$. The
product runs over the shorter of the two arrays.
`crates/binary-jolt-verifier/src/whir/sample.rs::sample_weight` -/
def pointWeight (coords point : Array F128) : F128 :=
  (point.zip coords).foldl (fun acc (q, w) => acc * (1 + q + q * w)) 1

/-- One level of a low-first fold. It maps each adjacent pair $(v_{2j}, v_{2j+1})$ to
`combine` $v_{2j}$ $v_{2j+1}$. A last value without a partner is paired with 0. On a list of
length $2^n$ with $n > 0$ every value has a partner, and the level is one level of Rust's
`fold_tree`. A single value has no partner, and this function gives `combine` $v_0$ $0$. Rust
never folds a single value: `fold_tree` with zero coordinates returns it unchanged, and
`foldLevels` with no parameters does too. Rust's `fold_tree` rejects lengths other than $2^n$.
Lean's pairing with 0 generalizes two Rust callers.
`fold_multilinear` pads its values with zeros to a power of two. `OverflowScratch::evaluate`
carries an unmatched coefficient unchanged, which `low + w * 0` also gives.
`crates/binary-jolt-verifier/src/whir/code.rs::fold_tree`,
`crates/binary-jolt-verifier/src/whir/verify.rs::fold_multilinear` and
`crates/binary-jolt-verifier/src/whir/projection.rs::OverflowScratch::evaluate` -/
def foldPairs (combine : F128 → F128 → F128) : List F128 → List F128
  | [] => []
  | [low] => [combine low 0]
  | low :: high :: rest => combine low high :: foldPairs combine rest

/-- Folds `values` one level per entry of `parameters`, low variable first, and returns the
first value left. Level $l$ combines pairs with `combine` applied to parameter $l$. On every
call where Rust's `fold_tree` succeeds, the result is Rust's. Such a call has exactly
$2^{|\mathrm{parameters}|}$ values, at most 32 parameters and enough scratch space. In
particular, no parameters and one value give that value unchanged in both. Lean has no limit on
the parameters or the scratch space and accepts any length through `foldPairs`. Empty `values`
give 0, as in Rust's `fold_multilinear`.
`crates/binary-jolt-verifier/src/whir/code.rs::fold_tree` and
`crates/binary-jolt-verifier/src/whir/verify.rs::fold_multilinear` -/
def foldLevels {α : Type} (combine : α → F128 → F128 → F128) (parameters : List α)
    (values : List F128) : F128 :=
  (parameters.foldl (fun level parameter => foldPairs (combine parameter) level) values).headD 0

/-- The value $\sum_j v_j X_j(z)$ of the message `values` in the novel basis, from the
coordinates $\hat W_l(z)$ of `z`. Level $l$ maps $(v_{2j}, v_{2j+1})$ to
$v_{2j} + \hat W_l(z)\, v_{2j+1}$. Once one value is left, later coordinates leave it unchanged.
The result is the sum only when `values` has at most $2^{|\mathrm{coords}|}$ entries. With more
entries the folds stop early, and the result is the first partial sum.
`crates/binary-jolt-verifier/src/whir/code.rs::fold_tree` -/
def novelSum (coords values : List F128) : F128 :=
  foldLevels (fun w low high => low + w * high) coords values

end BinaryJoltQed.Verifier.Whir
