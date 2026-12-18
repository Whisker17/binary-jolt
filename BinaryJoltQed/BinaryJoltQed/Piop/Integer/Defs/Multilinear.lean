import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Ring.Defs

/-!
# Multilinear extensions over a commutative ring, least significant bit first

The integer argument evaluates multilinear extensions of tables over the residues modulo the
sampled prime. This file defines the equality weight of a Boolean index, the multilinear extension
of a table, and the points of a Sum-check round, all least significant bit first: coordinate $k$
of a point matches bit $k$ of an index.

## Main definitions

* `cubeWeight`: the equality weight $\mathrm{eq}(\rho, i)$ of a point and a Boolean index.
* `multilinearAt`: the multilinear extension of a table at a point.
* `roundPoint`: the point of round $j$, with the first $j$ coordinates bound to challenges, the
  coordinate $j$ free and the coordinates above $j$ read from the bits of an index.
* `tailIndices`, `tailWeight`: the indices whose bits up to $j$ are zero, and the equality weight
  of their bits above $j$.

## Main statements

This file states no theorems.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped BigOperators

variable {R : Type} [CommRing R]

/-- The equality weight of the point `point` and the Boolean index `index`:
$\mathrm{eq}(\rho, i) = \prod_k (\rho_k \text{ if bit } k \text{ of } i \text{ is set, else }
1 - \rho_k)$. -/
def cubeWeight {count : ℕ} (point : Fin count → R) (index : ℕ) : R :=
  ∏ k : Fin count, if index.testBit k then point k else 1 - point k

/-- The multilinear extension of the table `table` on $\{0,1\}^{count}$ at the point `point`:
$\tilde t(\rho) = \sum_i \mathrm{eq}(\rho, i) \, t(i)$. -/
def multilinearAt {count : ℕ} (point : Fin count → R) (table : Fin (2 ^ count) → R) : R :=
  ∑ index : Fin (2 ^ count), cubeWeight point index * table index

/-- The point of round `round` of a Sum-check over `count` variables, bound low to high: the
coordinates below `round` are the challenges `bound`, coordinate `round` is `free`, and each
coordinate above `round` is bit $k$ of `tail`, read as $0$ or $1$. -/
def roundPoint {count round : ℕ} (bound : Fin round → R) (free : R) (tail : ℕ) :
    Fin count → R :=
  fun k =>
    if hBelow : k.val < round then bound ⟨k, hBelow⟩
    else if k.val = round then free
    else if tail.testBit k then 1 else 0

/-- The indices of $\{0,1\}^{count}$ whose bits $0, \dots, $ `round` are zero. They enumerate the
Boolean values of the coordinates above `round` in a Sum-check round. -/
def tailIndices (count round : ℕ) : Finset (Fin (2 ^ count)) :=
  Finset.univ.filter fun index => ∀ k : Fin count, k.val ≤ round → index.val.testBit k = false

/-- The equality weight of the coordinates above `round`:
$\prod_{k > j} \mathrm{eq}(\tau_k, \text{bit } k \text{ of } y)$. -/
def tailWeight {count : ℕ} (point : Fin count → R) (round : ℕ) (tail : ℕ) : R :=
  ∏ k : Fin count, if round < k.val then (if tail.testBit k then point k else 1 - point k) else 1

end BinaryJoltQed.Piop.Integer
