import BinaryJoltQed.Records.PublicTiles.Rank
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Ring.Defs

/-!
# Weighted sums over public tiles

A shared table of $2^m$ ranks is weighted at a point $x$ by $\mathrm{eq}(x, g)$. A tile of
$2^k$ ranks fixes the $m - k$ high coordinates of its ranks and spans all low ones. Its part of
a weighted sum is therefore the equality weight of the fixed high coordinates times the sum of
the low-coordinate table restricted to the tile. The coefficients form an arbitrary commutative
ring, so the same statements serve the binary field and the integer proofs.

At a point off the cube, the weighted sum extends the pointwise product of the live selector and
the weight. The product of the two separate extensions is a different polynomial.
-/

namespace BinaryJoltQed.Records.PublicTiles

open scoped BigOperators

variable {α : Type} {R : Type} [CommRing R]

/-- The equality weight $\mathrm{eq}(x, g) = \prod_k (g_k x_k + (1 - g_k)(1 - x_k))$ of rank `g`
at the point `x`, reading the bits of `g` least significant first. -/
def cubeWeight {m : ℕ} (x : Fin m → R) (g : ℕ) : R :=
  ∏ k : Fin m, if g.testBit k then x k else 1 - x k

/-- Coordinates `start` to `start + len - 1` of a point, zero past its end. -/
def subPoint {m : ℕ} (x : Fin m → R) (start len : ℕ) : Fin len → R :=
  fun j => if h : start + j.val < m then x ⟨start + j.val, h⟩ else 0

/-- The weighted sum of the first `n` ranks: $\sum_{g < n} \mathrm{eq}(x, g) W(g)$. -/
def prefixSum {m : ℕ} (x : Fin m → R) (weight : ℕ → R) (n : ℕ) : R :=
  ∑ g ∈ Finset.range n, cubeWeight x g * weight g

/-- The equality weight of the high coordinates that a tile fixes.
`crates/binary-jolt-verifier/src/bitz/piop/query.rs::shared_masses` -/
def Tile.highWeight {m : ℕ} (x : Fin m → R) (t : Tile α) : R :=
  cubeWeight (subPoint x t.logSize (m - t.logSize)) (t.offset / 2 ^ t.logSize)

/-- The low-coordinate table of a tile, weighted at the low coordinates of `x`:
$\sum_{i < 2^k} \mathrm{eq}(x_{<k}, i) W(\text{offset} + i)$. -/
def Tile.lowSum {m : ℕ} (x : Fin m → R) (weight : ℕ → R) (t : Tile α) : R :=
  ∑ i ∈ Finset.range (2 ^ t.logSize),
    cubeWeight (subPoint x 0 t.logSize) i * weight (t.offset + i)

/-- The part of a weighted sum that a tile holds, split into its high and low coordinates. -/
def Tile.weightedMass {m : ℕ} (x : Fin m → R) (weight : ℕ → R) (t : Tile α) : R :=
  t.highWeight x * t.lowSum x weight

/-- The mass of a tile at one point: its weighted part under the weight one, which is its high
weight. `crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::binary_membership` -/
def Tile.mass {m : ℕ} (x : Fin m → R) (t : Tile α) : R :=
  t.highWeight x

/-- The equality polynomial of two points, $\prod_j (x_j y_j + (1 - x_j)(1 - y_j))$. -/
def pointEq {k : ℕ} (x y : Fin k → R) : R :=
  ∏ j, (x j * y j + (1 - x j) * (1 - y j))

/-- The mass of a tile at two points, $\sum_{g \in \text{tile}} \mathrm{eq}(x, g)\,\mathrm{eq}(y, g)$
in split form: both high weights times the equality of the low coordinates.
`crates/binary-jolt-verifier/src/bitz/bridge/weights/tiles.rs::weighted_tile_mass` -/
def Tile.pairMass {m : ℕ} (x y : Fin m → R) (t : Tile α) : R :=
  t.highWeight x * t.highWeight y * pointEq (subPoint x 0 t.logSize) (subPoint y 0 t.logSize)

/-- The mass of the live prefix at one point: the sum of all tile masses. -/
def Census.liveMass {m : ℕ} (c : Census α) (x : Fin m → R) : R :=
  (c.tiles.map (Tile.mass x)).sum

/-- The mass of one class at two points: the sum of the two-point masses of its tiles.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::class_mass` -/
def Census.classMass [DecidableEq α] {m : ℕ} (c : Census α) (x y : Fin m → R) (a : α) : R :=
  ((c.tiles.filter (·.classId == a)).map (Tile.pairMass x y)).sum

/-- The class-code-weighted mass at one point: each tile's mass times the code of its class.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::binary_membership` -/
def Census.codeMass {m : ℕ} (c : Census α) (x : Fin m → R) (code : α → R) : R :=
  (c.tiles.map fun t => code t.classId * t.mass x).sum

end BinaryJoltQed.Records.PublicTiles
