import BinaryJoltQed.Piop.Integer.Exponent.Defs.Schedule

/-!
# The batched product forest of the exponent argument

For each nonterminal level $k$, the exponent argument proves two products in
$\mathbb{F}_{2^{128}}$ for every column $j$:
$$\prod_i \bigl(1 + (\beta_i + 1) x_{ij}\bigr) = g^{T_j}
  = \prod_b \bigl(1 + (g^{2^b} + 1) t_{bj}\bigr),$$
with $\beta_i = g^{\bar a_i}$ and $t_{bj}$ the partial bits of level $k$. Together with a parity
equation, these determine the partial $T_j$ exactly. The terminal level has only the left product,
against its disclosed partials.

All products sit in one batched forest of arity four: $F = 2L - 1$ trees (slots), each over
$2^C$ columns and $2^D$ rows. Short trees are padded: their columns repeat, and rows past
$2^{r_f}$ and unused slots are 1. A parent node is the product of its four children, child $h$ of
node $z$ being node $4z + h$. The verifier reduces the root claim layer by layer, with an
equality-factored Sum-check of degree four per layer, to a claim on the leaves at a point
$(\kappa', \rho, \sigma')$. It then turns the leaf values into bit equations on the level tables
and combines them with fresh coefficients into one claim on the tables.

## Main definitions

* `ExponentSchedule.leafValue`, `forestValue`, `nodeTable`, `childTable`: the padded forest.
* `ExponentSchedule.rootPoint`, `childPoint`: the points of the layers.
* `ExponentSchedule.terminalRoot`, `honestRoot`, `rootClaim`: the claim on the roots.
* `ExponentSchedule.honestLeafValue`, `leafClaim`: the claim on the leaves.
* `ExponentSchedule.tableWeight`, `disclosedParity`, `combinedValue`: the combined claim on the
  level tables.

## Main results

This file states no theorems.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped BigOperators
open BF128Ghash

namespace ExponentSchedule

variable {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits) {prime : ℕ}
  (point : Fin inputLogBits → ZMod prime) (table : ℕ → ℕ → Bool)

/-! ### The padded forest -/

/-- **The leaf** of the tree at slot `slot`, row `row` and column `column`, for the level bits
`table`:
* the left tree of level $k$ (slot $2k$) has $1 + (\beta_i + 1) x_{ij}$ at row $i < 2^{r_k}$;
* the right tree of a nonterminal level $k$ (slot $2k + 1$) has $1 + (g^{2^b} + 1) t_{bj}$ at row
  $b < 128$, where $t$ is the table of level $k + 1$;
* the column $j$ is the column modulo $2^{c_k}$, so the columns repeat;
* every other row and every unused slot is 1.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::leaf_claim` -/
def leafValue (slot row column : ℕ) : ConcreteBF128Ghash :=
  if slot % 2 = 0 then
    if slot / 2 ≤ schedule.nonterminalCount ∧ row < 2 ^ schedule.logRows (slot / 2) then
      1 + (schedule.rowBase point (slot / 2) row + 1) *
        bitValue (table (slot / 2) (row + 2 ^ schedule.logRows (slot / 2) *
          (column % 2 ^ schedule.columnLog (slot / 2))))
    else 1
  else if slot / 2 < schedule.nonterminalCount ∧ row < 2 ^ partialRowLog then
    1 + (partialBase row + 1) *
      bitValue (table (slot / 2 + 1) (row + 2 ^ partialRowLog *
        (column % 2 ^ schedule.columnLog (slot / 2))))
  else 1

/-- The node of height `height` of the forest at column `column`, row `row` and slot `slot`: the
leaf at height 0, and the product of the four children $4 \cdot \mathit{row} + h$ above it.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::product` -/
def forestValue : ℕ → ℕ → ℕ → ℕ → ConcreteBF128Ghash
  | 0, column, row, slot => schedule.leafValue point table slot row column
  | height + 1, column, row, slot =>
    ∏ child : Fin 4, forestValue height column (4 * row + child) slot

/-- The nodes at depth `depth` (the roots at depth 0, the leaves at depth $J$) as a table over
$C + 2d + s$ variables, ordered columns, rows, slots. -/
def nodeTable (depth : ℕ) (index : Fin (2 ^ schedule.parentVars depth)) : ConcreteBF128Ghash :=
  schedule.forestValue point table (schedule.layerCount - depth)
    (index.val % 2 ^ schedule.maxColumnLog)
    (index.val / 2 ^ schedule.maxColumnLog % 2 ^ (2 * depth))
    (index.val / 2 ^ (schedule.maxColumnLog + 2 * depth))

/-- Child `child` of the parents of layer `layer`, as a table over the parents' variables: at the
parent with column $j$, row $z$ and slot $f$, the node $4z + h$ one level down. -/
def childTable (layer : ℕ) (child : Fin 4) (index : Fin (2 ^ schedule.parentVars layer)) :
    ConcreteBF128Ghash :=
  schedule.forestValue point table (schedule.layerCount - layer - 1)
    (index.val % 2 ^ schedule.maxColumnLog)
    (4 * (index.val / 2 ^ schedule.maxColumnLog % 2 ^ (2 * layer)) + child)
    (index.val / 2 ^ (schedule.maxColumnLog + 2 * layer))

/-! ### The layers -/

/-- The point of the roots: the column point $\kappa$, then the slot point $\sigma$. -/
def rootPoint (columnPoint : Fin schedule.maxColumnLog → ConcreteBF128Ghash)
    (slotPoint : Fin schedule.slotLog → ConcreteBF128Ghash) :
    Fin (schedule.parentVars 0) → ConcreteBF128Ghash :=
  fun coordinate =>
    if coordinate.val < schedule.maxColumnLog then pointAt columnPoint coordinate
    else pointAt slotPoint (coordinate - schedule.maxColumnLog)

/-- **The point of the children** of layer `layer`: the columns of the parent point, then the
selector $\lambda$, then the parent's rows and slots.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::child_point` -/
def childPoint (layer : ℕ) (parentPoint : Fin (schedule.parentVars layer) → ConcreteBF128Ghash)
    (selector : Fin 2 → ConcreteBF128Ghash) :
    Fin (schedule.parentVars (layer + 1)) → ConcreteBF128Ghash :=
  fun coordinate =>
    if coordinate.val < schedule.maxColumnLog then pointAt parentPoint coordinate
    else if coordinate.val < schedule.maxColumnLog + 2 then
      pointAt selector (coordinate - schedule.maxColumnLog)
    else pointAt parentPoint (coordinate - 2)

/-! ### Roots -/

/-- **The terminal root** $\sum_j \mathrm{eq}(\kappa_{<c_{L-1}}, j) \, g^{T_j}$ of the disclosed
terminal partials. `crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::terminal_root` -/
def terminalRoot (columnPoint : Fin schedule.maxColumnLog → ConcreteBF128Ghash)
    (partials : Fin (2 ^ schedule.columnLog schedule.terminal) → Word) : ConcreteBF128Ghash :=
  ∑ column : Fin (2 ^ schedule.columnLog schedule.terminal),
    cubeWeight (pointSegment columnPoint 0 (schedule.columnLog schedule.terminal)) column *
      generator ^ (partials column).val

/-- The honest root of the nonterminal level `level`:
$\sum_j \mathrm{eq}(\kappa_{<c_k}, j) \, g^{T_j}$ for the partials of the level's bits. -/
def honestRoot (columnPoint : Fin schedule.maxColumnLog → ConcreteBF128Ghash) (level : ℕ) :
    ConcreteBF128Ghash :=
  ∑ column ∈ Finset.range (2 ^ schedule.columnLog level),
    cubeWeight (pointSegment columnPoint 0 (schedule.columnLog level)) column *
      generator ^ schedule.partialSum point level (table level) column

/-- **The root claim** of the forest at $(\kappa, \sigma)$, from the asserted roots of the
nonterminal levels and the terminal root:
$$1 + \sum_{k < L - 1} \mathrm{eq}(\sigma_{\ge 1}, k)(\mathit{root}_k + 1)
  + \mathrm{eq}(\sigma, 2(L - 1))(\mathit{terminal} + 1).$$
The left and right roots of a level are the same asserted value, so the low slot bit cancels.
With no slot variable the claim is the terminal root.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::root_claim` -/
def rootClaim (columnPoint : Fin schedule.maxColumnLog → ConcreteBF128Ghash)
    (slotPoint : Fin schedule.slotLog → ConcreteBF128Ghash)
    (roots : Fin schedule.nonterminalCount → ConcreteBF128Ghash)
    (partials : Fin (2 ^ schedule.columnLog schedule.terminal) → Word) : ConcreteBF128Ghash :=
  if schedule.slotLog = 0 then schedule.terminalRoot columnPoint partials
  else
    1 + ∑ level : Fin schedule.nonterminalCount,
        cubeWeight (pointSegment slotPoint 1 (schedule.slotLog - 1)) level * (roots level + 1) +
      cubeWeight slotPoint (2 * schedule.nonterminalCount) *
        (schedule.terminalRoot columnPoint partials + 1)

/-! ### Leaves -/

/-- The column coordinates $\kappa'$ of the leaf point. -/
def leafColumns (leafPoint : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash)
    (length : ℕ) : Fin length → ConcreteBF128Ghash :=
  pointSegment leafPoint 0 length

/-- The row coordinates $\rho$ of the leaf point. -/
def leafRows (leafPoint : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash)
    (length : ℕ) : Fin length → ConcreteBF128Ghash :=
  pointSegment leafPoint schedule.maxColumnLog length

/-- The honest leaf value of slot `slot`: the multilinear extension of the tree's leaves at
$(\kappa'_{<c_f}, \rho_{<r_f})$.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::leaf_point` -/
def honestLeafValue (leafPoint : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash)
    (slot : ℕ) : ConcreteBF128Ghash :=
  ∑ row ∈ Finset.range (2 ^ schedule.leafRowLog slot),
    ∑ column ∈ Finset.range (2 ^ schedule.leafColumnLog slot),
      cubeWeight (schedule.leafRows leafPoint (schedule.leafRowLog slot)) row *
        cubeWeight (schedule.leafColumns leafPoint (schedule.leafColumnLog slot)) column *
          schedule.leafValue point table slot row column

/-- **The leaf claim** from the sent leaf values $v_f$:
$$1 + \sum_{f < F} \mathrm{eq}(\sigma', f) \, \mathrm{eq}(\rho_{\ge r_f}, 0) \, (v_f + 1),$$
where the leaf point splits into $\kappa'$ ($C$ coordinates), $\rho$ ($D$) and $\sigma'$ ($s$).
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::leaf_claim` -/
def leafClaim (leafPoint : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash)
    (leaves : Fin schedule.slotCount → ConcreteBF128Ghash) : ConcreteBF128Ghash :=
  1 + ∑ slot : Fin schedule.slotCount,
    cubeWeight (pointSegment leafPoint (schedule.maxColumnLog + schedule.rowLog) schedule.slotLog)
        slot *
      (∏ coordinate ∈ Finset.Ico (schedule.leafRowLog slot) schedule.rowLog,
        (1 - pointAt (schedule.leafRows leafPoint schedule.rowLog) coordinate)) *
      (leaves slot + 1)

/-! ### The combined claim -/

/-- **The weight of the combined claim on table `tableIndex`** at index `index`, for the equation
coefficients `coefficients`. Table $t$ carries two groups of terms:
* as the bits $x_{ij}$ of level $t$, the left and parity equations of level $t$:
  $\mathrm{eq}(\kappa'_{<c_t}, j) \bigl(\mu_{\mathrm{left}} \, \mathrm{eq}(\rho_{<r_t}, i)
  (\beta_i + 1) + \mu_{\mathrm{parity}} (\bar a_i \bmod 2)\bigr)$;
* as the partial bits $t_{bj}$ of level $t - 1$, the right and parity equations of level $t - 1$:
  $\mathrm{eq}(\kappa'_{<c_{t-1}}, j) \bigl(\mu_{\mathrm{right}} \, \mathrm{eq}(\rho_{<7}, b)
  (g^{2^b} + 1) + [b = 0] \, \mu_{\mathrm{parity}}\bigr)$.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::combine_opened`,
`crates/binary-jolt-verifier/src/bitz/exponent/claims.rs::leaf_claim`,
`crates/binary-jolt-verifier/src/bitz/exponent/claims.rs::parity_claim` -/
def tableWeight (leafPoint : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash)
    (coefficients : Fin schedule.equationCount → ConcreteBF128Ghash) (tableIndex index : ℕ) :
    ConcreteBF128Ghash :=
  let coefficient := pointAt coefficients
  let own :=
    if tableIndex ≤ schedule.nonterminalCount then
      let rows := schedule.logRows tableIndex
      cubeWeight (schedule.leafColumns leafPoint (schedule.columnLog tableIndex))
          (index / 2 ^ rows) *
        (coefficient (leftEquation tableIndex) *
            cubeWeight (schedule.leafRows leafPoint rows) (index % 2 ^ rows) *
            (schedule.rowBase point tableIndex (index % 2 ^ rows) + 1) +
          coefficient (schedule.parityEquation tableIndex) *
            schedule.rowParity point tableIndex (index % 2 ^ rows))
    else 0
  let previous :=
    if 0 < tableIndex ∧ tableIndex - 1 < schedule.nonterminalCount then
      cubeWeight (schedule.leafColumns leafPoint (schedule.columnLog (tableIndex - 1)))
          (index / 2 ^ partialRowLog) *
        (coefficient (rightEquation (tableIndex - 1)) *
            cubeWeight (schedule.leafRows leafPoint partialRowLog) (index % 2 ^ partialRowLog) *
            (partialBase (index % 2 ^ partialRowLog) + 1) +
          if index % 2 ^ partialRowLog = 0 then
            coefficient (schedule.parityEquation (tableIndex - 1))
          else 0)
    else 0
  own + previous

/-- **The disclosed parity** $\sum_j \mathrm{eq}(\kappa'_{<c_{L-1}}, j) \, (T_j \bmod 2)$ of the
terminal partials, the value side of the terminal parity equation.
`crates/binary-jolt-verifier/src/bitz/exponent/claims.rs::disclosed_parity` -/
def disclosedParity (leafPoint : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash)
    (partials : Fin (2 ^ schedule.columnLog schedule.terminal) → Word) : ConcreteBF128Ghash :=
  ∑ column : Fin (2 ^ schedule.columnLog schedule.terminal),
    cubeWeight (schedule.leafColumns leafPoint (schedule.columnLog schedule.terminal)) column *
      bitValue ((partials column).val % 2 = 1)

/-- **The combined value**: $\sum_k \mu_{\mathrm{left},k}(v_{2k} + 1) + \sum_{k < L-1}
\mu_{\mathrm{right},k}(v_{2k+1} + 1) + \mu_{\mathrm{parity},L-1} \cdot \mathit{disclosed}$. The
combined claim is that $\sum_t \langle W_t, \mathit{table}_t \rangle$ equals it, with $W_t$ the
`tableWeight` of table $t$.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::combine_opened` -/
def combinedValue (leafPoint : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash)
    (coefficients : Fin schedule.equationCount → ConcreteBF128Ghash)
    (leaves : Fin schedule.slotCount → ConcreteBF128Ghash)
    (partials : Fin (2 ^ schedule.columnLog schedule.terminal) → Word) : ConcreteBF128Ghash :=
  ∑ level ∈ Finset.range schedule.levelCount,
      pointAt coefficients (leftEquation level) * (pointAt leaves (2 * level) + 1) +
    ∑ level ∈ Finset.range schedule.nonterminalCount,
      pointAt coefficients (rightEquation level) * (pointAt leaves (2 * level + 1) + 1) +
    pointAt coefficients (schedule.parityEquation schedule.terminal) *
      schedule.disclosedParity leafPoint partials

end ExponentSchedule

end BinaryJoltQed.Piop.Integer
