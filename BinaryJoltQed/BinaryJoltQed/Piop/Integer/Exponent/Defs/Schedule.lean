import BinaryJoltQed.Piop.Integer.Defs.Protocol

/-!
# The levels, tensors and tables of the exponent argument

The front modulo $q$ ends with the bit query $(q, r, u)$: the claim that the bits' multilinear
extension modulo $q$ takes the value $u$ at the point $r$. The exponent argument proves this claim
in the binary field $\mathbb{F}_{2^{128}}$. Its public input is the coefficient tensor of the
query: bit $s$ of level 0 has the coefficient $\mathrm{eq}(r, s) \in \mathbb{F}_q$, the product of
the factors $(1 - r_v, r_v)$.

Level $k$ has $n_k$ bits, split into $r_k$ row bits and $c_k = n_k - r_k$ column bits, so bit
$s = i + 2^{r_k} j$ sits in row $i$ and column $j$. The tensor of level $k$ is the product of a row
coefficient $a_i$ (the first $r_k$ factors) and a column coefficient $c_j$ (the other factors).
With $\bar a_i \in [0, q)$ the canonical value of $a_i$, the partial of column $j$ is the integer
$T_j = \sum_i \bar a_i x_{ij}$. The next level has $n_{k+1} = c_k + 7$ bits: the 128 bits of each
partial, bit $b$ of $T_j$ at index $b + 128 j$. Its factors are $(1, 2^{2^v})$ for $v < 7$
followed by the column factors of level $k$, so that $\sum_j c_j T_j$ is the same value modulo $q$.
The last level is terminal: the prover discloses its partials, and the verifier checks
$\sum_j c_j (T_j \bmod q) = u$.

The prover commits the partial bits of the nonterminal levels as auxiliary tables. Table 0 is the
input bits and table $k + 1$ the partial bits of level $k$.

## Main definitions

* `ExponentSchedule`: the planned levels, with the planner's admission conditions.
* `ExponentSchedule.logBits`, `columnLog`, `maxColumnLog`, `maxRowLog`, `slotCount`, `slotLog`,
  `rowLog`, `layerCount`, `parentVars`, `leafRowLog`, `leafColumnLog`: the geometry of the levels
  and of the batched forest.
* `ExponentSchedule.equationCount`, `leftEquation`, `rightEquation`, `parityEquation`: the order
  of the bit equations.
* `ExponentSchedule.AdmitsModulus`: the modulus admission $q < 2^{128 - \max_k r_k}$.
* `ExponentSchedule.levelFactor`, `rowCoefficient`, `columnCoefficient`: the tensors modulo $q$.
* `ExponentSchedule.partialSum`, `honestLevelBit`, `honestTerminalPartials`,
  `honestPayload`: the partials and the honest bits of each level.
* `ExponentSchedule.levelValue`: the value of a level modulo $q$.
* `generator`, `rowBase`, `rowParity`, `partialBase`, `bitValue`: values in
  $\mathbb{F}_{2^{128}}$.
* `AuxiliaryPayload`, `auxiliaryInterface`, `levelBits`: the auxiliary tables, their oracle and
  the bits of each level.
* `auxiliaryOffset`, `payloadLog`, `auxiliaryBit`: the placement of the partial bits.

## Main results

This file states no theorems.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped BigOperators
open BF128Ghash

/-- The base-2 logarithm of the bit count of one partial: 7, for 128-bit partials.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::PARTIAL_ROW_LOG` -/
def partialRowLog : ℕ := 7

/-- The smallest row logarithm of a nonterminal level.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Level::continuation` -/
def nonterminalRowLogMin : ℕ := 8

/-- The bit logarithms of a chain of levels: $n_0$ is `inputLogBits`, and
$n_{k+1} = n_k - r_k + 7$, the column logarithm of level $k$ plus the 7 bits of a partial.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::checked_levels` -/
def chainLogBits (inputLogBits : ℕ) (logRows : ℕ → ℕ) : ℕ → ℕ
  | 0 => inputLogBits
  | level + 1 => chainLogBits inputLogBits logRows level - logRows level + partialRowLog

/-- **The planned levels of the exponent argument** over `inputLogBits` input bits: the levels
$0, \dots, L - 1$ with $L - 1$ = `nonterminalCount`, and the row logarithm $r_k$ of each. The
fields after `logRows` are the planner's admission conditions: every level has
$1 \le r_k \le n_k$, and a nonterminal level has $r_k \ge 8$ and $n_k > r_k$.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels`,
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Level::admitted`
-- NOTE: Rust also bounds $r_k$ by the version's cap `r_log_cap` and the level count by
-- `max_levels`; the protocol does not depend on these caps, so they are not modelled. -/
structure ExponentSchedule (inputLogBits : ℕ) where
  /-- The number $L - 1$ of nonterminal levels. -/
  nonterminalCount : ℕ
  /-- The row logarithm $r_k$ of level $k$; values past the terminal level are unused. -/
  logRows : ℕ → ℕ
  /-- Every level has a row bit. -/
  logRows_pos : ∀ level ≤ nonterminalCount, 1 ≤ logRows level
  /-- Every level has at most as many row bits as bits. -/
  logRows_le : ∀ level ≤ nonterminalCount, logRows level ≤ chainLogBits inputLogBits logRows level
  /-- A nonterminal level has at least 8 row bits and at least one column bit. -/
  nonterminal_admitted : ∀ level < nonterminalCount,
    nonterminalRowLogMin ≤ logRows level ∧ logRows level < chainLogBits inputLogBits logRows level

namespace ExponentSchedule

variable {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)

/-! ### Geometry -/

/-- The number $L$ of levels. -/
def levelCount : ℕ := schedule.nonterminalCount + 1

/-- The index $L - 1$ of the terminal level. -/
def terminal : ℕ := schedule.nonterminalCount

/-- The bit logarithm $n_k$ of level $k$. -/
def logBits (level : ℕ) : ℕ := chainLogBits inputLogBits schedule.logRows level

/-- The column logarithm $c_k = n_k - r_k$ of level $k$.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Level::column_log` -/
def columnLog (level : ℕ) : ℕ := schedule.logBits level - schedule.logRows level

/-- The column logarithm $C = \max_k c_k$ of the batched forest.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::BatchGeometry::new` -/
def maxColumnLog : ℕ := (Finset.range schedule.levelCount).sup schedule.columnLog

/-- The largest row logarithm $\max_k r_k$. -/
def maxRowLog : ℕ := (Finset.range schedule.levelCount).sup schedule.logRows

/-- The number $F = 2L - 1$ of trees in the batched forest: a left tree for every level and a
right tree for every nonterminal level. Level $k$ has its left tree at slot $2k$ and its right
tree at slot $2k + 1$, so the terminal left tree is at slot $F - 1$.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::forest_count` -/
def slotCount : ℕ := 2 * schedule.nonterminalCount + 1

/-- The slot logarithm $s$, the bit width of $F - 1$.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::BatchGeometry::new` -/
def slotLog : ℕ := Nat.size (schedule.slotCount - 1)

/-- The row logarithm $D$ of the batched forest: the largest row logarithm, at least 7 when a
right tree exists, rounded up to an even number for the arity-four layers.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::BatchGeometry::new` -/
def rowLog : ℕ :=
  let rows :=
    if 0 < schedule.nonterminalCount then max schedule.maxRowLog partialRowLog
    else schedule.maxRowLog
  rows + rows % 2

/-- The number $J = D / 2$ of arity-four layers.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::layers` -/
def layerCount : ℕ := schedule.rowLog / 2

/-- The variable count $C + 2j + s$ of the parent nodes of layer $j$, ordered columns, then rows,
then slots. Layer 0 is the root layer.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::layers` -/
def parentVars (layer : ℕ) : ℕ := schedule.maxColumnLog + 2 * layer + schedule.slotLog

/-- The row logarithm of the tree at slot `slot`: $r_k$ for the left tree of level $k$ and 7 for a
right tree. -/
def leafRowLog (slot : ℕ) : ℕ :=
  if slot % 2 = 0 then schedule.logRows (slot / 2) else partialRowLog

/-- The column logarithm $c_k$ of the trees of level $k$, at slots $2k$ and $2k + 1$. -/
def leafColumnLog (slot : ℕ) : ℕ := schedule.columnLog (slot / 2)

/-- The number $3L - 1$ of bit equations: a left and a parity equation for every level and a right
equation for every nonterminal level.
`crates/binary-jolt-verifier/src/bitz/exponent/claims.rs::planned_claim_tables` -/
def equationCount : ℕ := 3 * schedule.nonterminalCount + 2

/-- The position of the left equation of level `level` in the equation order: per level, left,
then right (nonterminal levels only), then parity.
`crates/binary-jolt-verifier/src/bitz/exponent/claims.rs::planned_claim_tables` -/
def leftEquation (level : ℕ) : ℕ := 3 * level

/-- The position of the right equation of the nonterminal level `level`. -/
def rightEquation (level : ℕ) : ℕ := 3 * level + 1

/-- The position of the parity equation of level `level`. -/
def parityEquation (level : ℕ) : ℕ :=
  if level < schedule.nonterminalCount then 3 * level + 2 else 3 * level + 1

/-- **The modulus admission**: $q < 2^{128 - \max_k r_k}$. Each partial is then below
$2^{r_k} q \le 2^{128}$, so it fits in 128 bits, and the exponent and parity obligations determine
it exactly. `crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::admits_modulus` -/
def AdmitsModulus (prime : ℕ) : Prop := prime < 2 ^ (128 - schedule.maxRowLog)

instance (prime : ℕ) : Decidable (schedule.AdmitsModulus prime) :=
  inferInstanceAs (Decidable (_ < _))

/-! ### Tensors modulo $q$ -/

/-- The factor of coordinate `coordinate` of the tensor of level `level`: $(1 - r_v, r_v)$ at
level 0, and at level $k + 1$ the partial-bit factors $(1, 2^{2^v})$ for $v < 7$ followed by the
column factors of level $k$.
`crates/binary-jolt-verifier/src/bitz/tensor.rs::CoefficientTensor::next_level` -/
def levelFactor {prime : ℕ} (schedule : ExponentSchedule inputLogBits)
    (point : Fin inputLogBits → ZMod prime) : ℕ → ℕ → ZMod prime × ZMod prime
  | 0, coordinate =>
    if h : coordinate < inputLogBits then (1 - point ⟨coordinate, h⟩, point ⟨coordinate, h⟩)
    else (1, 0)
  | level + 1, coordinate =>
    if coordinate < partialRowLog then (1, 2 ^ 2 ^ coordinate)
    else levelFactor schedule point level (coordinate - partialRowLog + schedule.logRows level)

/-- The coefficient of index `index` of the tensor of the `count` factors from `offset`: the
product of the second component of each factor whose bit of `index` is set and the first
component of the others. -/
def factorProduct {R : Type} [CommRing R] (factor : ℕ → R × R) (offset count index : ℕ) : R :=
  ∏ coordinate ∈ Finset.range count,
    if index.testBit coordinate then (factor (offset + coordinate)).2
    else (factor (offset + coordinate)).1

/-- The row coefficient $a_i$ of level `level`, the tensor of its first $r_k$ factors.
`crates/binary-jolt-verifier/src/bitz/tensor.rs::CoefficientTensor::table` -/
def rowCoefficient {prime : ℕ} (point : Fin inputLogBits → ZMod prime) (level row : ℕ) :
    ZMod prime :=
  factorProduct (schedule.levelFactor point level) 0 (schedule.logRows level) row

/-- The column coefficient $c_j$ of level `level`, the tensor of its last $c_k$ factors. -/
def columnCoefficient {prime : ℕ} (point : Fin inputLogBits → ZMod prime) (level column : ℕ) :
    ZMod prime :=
  factorProduct (schedule.levelFactor point level) (schedule.logRows level)
    (schedule.columnLog level) column

/-- **The partial** $T_j = \sum_i \bar a_i x_{ij}$ of column `column` of level `level`, for the
level's bits `table` (indexed $i + 2^{r_k} j$), with $\bar a_i \in [0, q)$ the canonical value of
the row coefficient.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::PublicInput::level_tensors` -/
def partialSum {prime : ℕ} (point : Fin inputLogBits → ZMod prime) (level : ℕ)
    (table : ℕ → Bool) (column : ℕ) : ℕ :=
  ∑ row ∈ Finset.range (2 ^ schedule.logRows level),
    if table (row + 2 ^ schedule.logRows level * column) then
      (schedule.rowCoefficient point level row).val
    else 0

/-- **The honest bits of each level**: the input bits at level 0, and at level $k + 1$ bit $b$ of
the partial $T_j$ of level $k$ at index $b + 128 j$. -/
def honestLevelBit {prime : ℕ} (schedule : ExponentSchedule inputLogBits)
    (point : Fin inputLogBits → ZMod prime) (bits : ℕ → Bool) : ℕ → ℕ → Bool
  | 0 => bits
  | level + 1 => fun index =>
    (schedule.partialSum point level (honestLevelBit schedule point bits level)
      (index / 2 ^ partialRowLog)).testBit (index % 2 ^ partialRowLog)

/-- **The value of a level modulo $q$**: $\sum_s \mathit{coefficient}_s \, x_s$ over the $2^{n_k}$
bits of level `level`, with the coefficient the tensor of all the level's factors. At level 0 it
is the query's value $\tilde x(r)$, and the next level keeps it when the partials fit in 128 bits.
-/
def levelValue {prime : ℕ} (point : Fin inputLogBits → ZMod prime) (level : ℕ)
    (table : ℕ → Bool) : ZMod prime :=
  ∑ index ∈ Finset.range (2 ^ schedule.logBits level),
    factorProduct (schedule.levelFactor point level) 0 (schedule.logBits level) index *
      if table index then 1 else 0

/-! ### Values in $\mathbb{F}_{2^{128}}$ -/

end ExponentSchedule

/-- The generator $g = X$ of the multiplicative group of $\mathbb{F}_{2^{128}}$, of order
$2^{128} - 1$. `crates/binary-jolt-verifier/src/bitz/generator.rs::GENERATOR` -/
def generator : ConcreteBF128Ghash := ofBitVec 2

/-- A bit as an element of $\mathbb{F}_{2^{128}}$. -/
def bitValue (bit : Bool) : ConcreteBF128Ghash := if bit then 1 else 0

/-- The base $g^{2^b}$ of bit $b$ of a partial.
`crates/binary-jolt-verifier/src/bitz/generator.rs::partial_bases` -/
def partialBase (bit : ℕ) : ConcreteBF128Ghash := generator ^ 2 ^ bit

/-- A 128-bit word holding the low 128 bits of a natural number. -/
def wordOfNat (value : ℕ) : Word := ⟨value % 2 ^ 128, Nat.mod_lt _ (by positivity)⟩

/-- The coordinate `index` of a point, and zero past its end. -/
def pointAt {R : Type} [Zero R] {count : ℕ} (point : Fin count → R) (index : ℕ) : R :=
  if h : index < count then point ⟨index, h⟩ else 0

/-- The `length` coordinates of a point from `start` on, padded with zeros past its end. -/
def pointSegment {R : Type} [Zero R] {count : ℕ} (point : Fin count → R) (start length : ℕ) :
    Fin length → R :=
  fun coordinate => pointAt point (start + coordinate)

namespace ExponentSchedule

variable {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)

/-- The base $\beta_i = g^{\bar a_i}$ of row `row` of level `level`.
`crates/binary-jolt-verifier/src/bitz/generator.rs::RowBases` -/
def rowBase {prime : ℕ} (point : Fin inputLogBits → ZMod prime) (level row : ℕ) :
    ConcreteBF128Ghash :=
  generator ^ (schedule.rowCoefficient point level row).val

/-- The parity $\bar a_i \bmod 2$ of row `row` of level `level`, as $0$ or $1$.
`crates/binary-jolt-verifier/src/bitz/generator.rs::RowBases` -/
def rowParity {prime : ℕ} (point : Fin inputLogBits → ZMod prime) (level row : ℕ) :
    ConcreteBF128Ghash :=
  bitValue ((schedule.rowCoefficient point level row).val % 2 = 1)

/-! ### Tables -/

/-- The first bit of table $k+1$ is just past the tables of the first $k$ nonterminal levels.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::aux_layout` -/
def auxiliaryOffset (level : ℕ) : ℕ :=
  ∑ previous ∈ Finset.range level, 2 ^ schedule.logBits (previous + 1)

/-- The dimension of the committed payload when present. Each successive table is at most
half as large, so a second table adds one bit to the first table's dimension. The commitment
uses eight column coordinates and at least one row coordinate.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::aux_log_capacity`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::new` -/
def payloadLog : ℕ :=
  max 9 (schedule.logBits 1 + if 1 < schedule.nonterminalCount then 1 else 0)

/-- One Boolean payload, including the tail beyond the last partial. Only the honest prover
has to fill that tail with zeros. -/
abbrev AuxiliaryPayload : Type := Fin (2 ^ schedule.payloadLog) → Bool

/-- A query opens the multilinear extension of the entire payload, including its tail.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::open_in` -/
@[reducible]
def auxiliaryInterface : OracleInterface schedule.AuxiliaryPayload where
  Query := Fin schedule.payloadLog → ConcreteBF128Ghash
  spec := (Fin schedule.payloadLog → ConcreteBF128Ghash) →ₒ ConcreteBF128Ghash
  answer payload point := multilinearAt point fun index => bitValue (payload index)

end ExponentSchedule

/-- A table of $2^n$ bits as a function on all indices, false past its end. -/
def boundedBits {count : ℕ} (table : Fin (2 ^ count) → Bool) (index : ℕ) : Bool :=
  if h : index < 2 ^ count then table ⟨index, h⟩ else false

namespace ExponentSchedule

variable {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)

/-- Bit `index` of the partials of nonterminal level `level`, at its planned offset. -/
def auxiliaryBit (payload : schedule.AuxiliaryPayload) (level : Fin schedule.nonterminalCount)
    (index : Fin (2 ^ schedule.logBits (level.val + 1))) : Bool :=
  boundedBits payload (schedule.auxiliaryOffset level + index)

/-- The input bits at level zero and the preceding level's partials thereafter. -/
def levelBits (bits : Fin (2 ^ inputLogBits) → Bool) (payload : schedule.AuxiliaryPayload) :
    ℕ → ℕ → Bool
  | 0 => boundedBits bits
  | level + 1 =>
    if hLevel : level < schedule.nonterminalCount then
      boundedBits (schedule.auxiliaryBit payload ⟨level, hLevel⟩)
    else fun _ => false

/-- The honest prover places the tables in level order and writes zero outside them. -/
def honestPayload {prime : ℕ} (point : Fin inputLogBits → ZMod prime)
    (bits : Fin (2 ^ inputLogBits) → Bool) : schedule.AuxiliaryPayload :=
  fun index => (List.range schedule.nonterminalCount).any fun level =>
    let start := schedule.auxiliaryOffset level
    decide (start ≤ index.val ∧ index.val < schedule.auxiliaryOffset (level + 1)) &&
      schedule.honestLevelBit point (boundedBits bits) (level + 1) (index.val - start)

/-- The honest terminal partials: the partials $T_j$ of the terminal level, computed from the
level's bits `table`, as 128-bit words. -/
def honestTerminalPartials {prime : ℕ} (point : Fin inputLogBits → ZMod prime)
    (table : ℕ → ℕ → Bool) : Fin (2 ^ schedule.columnLog schedule.terminal) → Word :=
  fun column =>
    wordOfNat (schedule.partialSum point schedule.terminal (table schedule.terminal) column)

/-- **The terminal target**: $\sum_j c_j (T_j \bmod q)$ for the disclosed terminal partials,
which the verifier compares with the bit query's value $u$.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::PublicInput::check_target` -/
def terminalTarget {prime : ℕ} (point : Fin inputLogBits → ZMod prime)
    (partials : Fin (2 ^ schedule.columnLog schedule.terminal) → Word) : ZMod prime :=
  ∑ column : Fin (2 ^ schedule.columnLog schedule.terminal),
    schedule.columnCoefficient point schedule.terminal column *
    ((partials column).val : ZMod prime)

end ExponentSchedule

end BinaryJoltQed.Piop.Integer
