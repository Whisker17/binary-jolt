import BinaryJoltQed.Exec.Defs.Routers
import BinaryJoltQed.Verifier.Stages.Router.Lookup
import BinaryJoltQed.Verifier.Stages.Router.Template.Ram

/-!
# The route weights of the `router/slots` stage

`weight T x widths lowestAddress r` is the route weight $W_r(x)$ of router `r`, computed from the
packed route data of `Lookup` and shared tables `T` (`tables`), over any type with the core
arithmetic classes. `Weights/Correct.lean` proves it equal to `Exec.routeWeight` over the canonical
entries (`weight_eq`), and so to the spec's `EvalContext.routeWeight`.

The evaluator rests on two facts about the lane (`Weights/Lane.lean`):
- every router's first six source slots are $x_0, \dots, x_5$, so the `eq` weight of source $s$
  is $L[s \bmod 64] \cdot H_r[\lfloor s / 64 \rfloor]$, with $L$ the `eq` table of
  $x_0, \dots, x_5$ (`Tables.low`) and $H_r$ that of router `r`'s other source slots
  (`highSlots`);
- the weight of column $64b + a$ is $\beta_b \cdot \ell_b[a]$: block 0 has its own vector
  $\ell_0$ (`Tables.ell0`) and scale 1, blocks 1 to 6 share $\mathrm{eq}(\rho_1, \cdot)$
  (`Tables.rows`) with the scales of `blockScale`, and later blocks have scale 0.

The fixed part of router `r`'s weight is
$\sum_{(b, s')} \beta_b H_r[s'] \sum_h S_r[h] \sum_{(a, f)} P_{v(b)}[64a + f]$ over the packed
groups (`fixedSum`), with $S_r$ the `eq` table of the selector slots and $P_v$ the product tables
`Tables.prod0` and `Tables.prod1`. The Variant router adds one term per pattern (`patternSum`):
$\sigma \sum_b \beta_b \sum_\rho \mathrm{val}(\rho) \sum_a \ell_b[a]$, with $\sigma$ the sum of
$S_V$ over the pattern's selectors and $\mathrm{val}$ the weight of a `Ref` (`refValue`), read
from one RAM walk (`ramValues`).

The powers $\theta^k$ are an argument `pw`, so the stage can pass constants and the proofs
`Exec.powNat θ`.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Weights

open BinaryJoltQed.Protocol
open BinaryJoltQed.Exec (eqTable slotPoint laneEntry sourceSlots selectSlots idleSlots)
open Template (Packed PackedPattern PackedPatternGroup Ref)

section Eval

variable {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-! ## Sums over packed data and runs -/

/-- The sum of `g` over the first `n` 12-bit codes of a packed word, added to `acc`: `n` additions
and no multiplication. -/
def sumWord (g : Nat → α) : Nat → Nat → α → α
  | 0, _, acc => acc
  | n + 1, w, acc => sumWord g n (w / 4096) (acc + g (w % 4096))

/-- The sum of `g` over the first `count` codes of packed words, five to a word, added to `acc`:
$\min(\mathit{count}, 5 \cdot |\mathit{words}|)$ codes, one addition each, and no
multiplication. -/
def sumPacked (g : Nat → α) : Nat → List Nat → α → α
  | _, [], acc => acc
  | count, w :: ws, acc =>
    if count ≤ 5 then sumWord g count w acc else sumPacked g (count - 5) ws (sumWord g 5 w acc)

/-- `runSum key wt val xs k acc tot` continues a sum of `wt (key x) * val x` over a list in which
`acc` is the open run's sum of `val` with key `k` and `tot` the closed runs' total: one product per
run of equal keys and `xs.length + 1` additions. -/
def runSum {β κ : Type} [DecidableEq κ] (key : β → κ) (wt : κ → α) (val : β → α) :
    List β → κ → α → α → α
  | [], k, acc, tot => tot + wt k * acc
  | x :: xs, k, acc, tot =>
    if key x = k then runSum key wt val xs k (acc + val x) tot
    else runSum key wt val xs (key x) (val x) (tot + wt k * acc)

/-- $\sum_x \mathrm{wt}(\mathrm{key}(x)) \cdot \mathrm{val}(x)$, with one product per run of equal
keys, one addition per item, and one `wt` and one `val` per run and per item. -/
def runTotal {β κ : Type} [DecidableEq κ] (key : β → κ) (wt : κ → α) (val : β → α) :
    List β → α
  | [] => 0
  | x :: xs => runSum key wt val xs (key x) (val x) 0

/-! ## Shared tables -/

/-- The source slots that every router's first six source variables read: a constant. -/
def lowSlots : List Nat := [0, 1, 2, 3, 4, 5]

/-- The source slots of router `r` after the first six: a list of at most 11 slots. -/
def highSlots (r : Router) : List Nat := (sourceSlots r).drop 6

/-- The coefficient of a lane form: $c_A$, $c_B$ or 1. One match. -/
def formCoef (laneA laneB : α) : Lane.Form → α
  | .A => laneA
  | .B => laneB
  | .C => 1

/-- The lane weight of column `c` with `pw k` for $\theta^k$: `Exec.columnWeight` with the
powers as an argument. Two products for a routed column. -/
def laneWeight (laneA laneB : α) (pw : Nat → α) (rows : Array α) (c : Nat) : α :=
  match laneEntry c with
  | some (f, i, k) => formCoef laneA laneB f * pw k.val * rows.getD i.val 0
  | none => 0

/-- The scale $\beta_b$ of witness block `b`: 1 for block 0, whose weights are `Tables.ell0`;
the form coefficient times $\theta^k$ for blocks 1 to 6 (`LaneA`, `LaneB`, `LaneC` and the three
residual blocks); 0 from block 7 on. One product per block from 1 to 6. -/
def blockScale (laneA laneB : α) (pw : Nat → α) : Nat → α
  | 0 => 1
  | 1 => laneA * pw 0
  | 2 => laneB * pw 0
  | 3 => 1 * pw 0
  | 4 => 1 * pw 1
  | 5 => 1 * pw 2
  | 6 => 1 * pw 3
  | _ => 0

/-- The tables that the five route weights share. -/
structure Tables (α : Type) where
  /-- $\mathrm{eq}(\rho_1, \cdot)$, 64 entries. -/
  rows : Array α
  /-- The lane weights $\ell_0$ of the columns of block 0, 64 entries. -/
  ell0 : Array α
  /-- The block scales $\beta_0, \dots, \beta_6$. -/
  scales : Array α
  /-- $L$, the `eq` table of $x_0, \dots, x_5$, 64 entries. -/
  low : Array α
  /-- $P_0[64a + f] = \ell_0[a] \cdot L[f]$, 4096 entries. -/
  prod0 : Array α
  /-- $P_1[64a + f] = \mathrm{eq}(\rho_1, a) \cdot L[f]$, 4096 entries. -/
  prod1 : Array α

/-- The column weights $\ell_b$ of block `b`: one comparison. -/
def Tables.ell (T : Tables α) (b : Nat) : Array α := if b = 0 then T.ell0 else T.rows

/-- The product table $P_{v(b)}$ of block `b`: one comparison. -/
def Tables.prod (T : Tables α) (b : Nat) : Array α := if b = 0 then T.prod0 else T.prod1

/-- The shared tables at the round point `x`, the row point `ρ₁`, the lane coefficients and the
powers `pw`: 63 products for each of $\mathrm{eq}(\rho_1, \cdot)$ and $L$ (`eqTable`), two per
routed column of block 0 (13 columns), six for the scales and 4096 for each product table, 8,350
in all at six coordinates of `ρ₁`. The `eq` table of `ρ₁` takes $2^{|\rho_1|} - 1$ products, so
the count grows with `ρ₁.size`; the stage passes six. -/
def tables (x ρ₁ : Array α) (laneA laneB : α) (pw : Nat → α) : Tables α :=
  let rows := eqTable ρ₁
  let ell0 := Array.ofFn fun a : Fin 64 => laneWeight laneA laneB pw rows a.val
  let low := eqTable (slotPoint x lowSlots)
  { rows, ell0, low
    scales := Array.ofFn fun b : Fin 7 => blockScale laneA laneB pw b.val
    prod0 := Array.ofFn fun c : Fin 4096 => ell0.getD (c.val / 64) 0 * low.getD (c.val % 64) 0
    prod1 := Array.ofFn fun c : Fin 4096 => rows.getD (c.val / 64) 0 * low.getD (c.val % 64) 0 }

/-! ## The fixed part -/

/-- The fixed part of a route weight over packed groups `ps`, with `high` the table $H_r$ and
`sel` the table $S_r$: per group one product by its selector weight, one addition per cell and
one addition to accumulate the group, and per run of equal (column block, source block) pairs
two products. -/
def fixedSum (T : Tables α) (high sel : Array α) (ps : List Packed) : α :=
  runTotal (fun p : Packed => (p.colBlock, p.srcBlock))
    (fun k => T.scales.getD k.1 0 * high.getD k.2 0)
    (fun p => sel.getD p.selector 0 *
      sumPacked (fun c => (T.prod p.colBlock).getD c 0) p.count p.words 0) ps

/-! ## The layout's references -/

/-- The weights of the RAM address bits from 3 on, entry `i` for bit `3 + i`: per bit the sum of
the `eq` weights of its Variant sources, one product per run of sources in one source block and
one addition per source, after `Template.ramSources`, which scans the RAM indicator columns (at
most 1,225 tests for an admissible layout). -/
def ramValues (T : Tables α) (high : Array α) (widths : Layout.ChunkWidths) : Array α :=
  (Template.ramSources widths).map fun srcs =>
    runTotal (· / 64) (fun blk => high.getD blk 0) (fun s => T.low.getD (s % 64) 0) srcs

/-- The weight of a `Ref`: entry `bit - 3` of `ram` for a RAM bit from 3 on and 0 below,
`one` for a set lowest-address bit and 0 for a clear one. One read or one bit test. -/
def refValue (one : α) (ram : Array α) (lowestAddress : Nat) : Ref → α
  | .ram bit => if bit < 3 then 0 else ram.getD (bit - 3) 0
  | .lowestAddress bit => if lowestAddress.testBit bit then one else 0

/-- A pattern's term, $\sigma \sum_b \beta_b \sum_\rho \mathrm{val}(\rho) \sum_a \ell_b[a]$:
one addition per selector; per (column block, `Ref`) group one `val`, one product and one
addition; one addition per column offset; one product per run of groups in one column block; and
one product for $\sigma$. -/
def patternSum (T : Tables α) (sel : Array α) (val : Ref → α) (p : PackedPattern) : α :=
  p.selectors.foldl (fun acc h => acc + sel.getD h 0) 0 *
    runTotal (fun g : PackedPatternGroup => g.colBlock) (fun b => T.scales.getD b 0)
      (fun g => val (Template.Ref.ofCode g.ref) *
        sumPacked (fun c => (T.ell g.colBlock).getD (c % 64) 0) g.count g.words 0) p.groups

/-! ## The weight -/

/-- The lane router of a router (`Router.toLane`, restated here so that this module does not
import `Protocol.Catalogue.Semantics`, which defines `Router.toLane`; the module still reaches
Mathlib through `Template.Ram` and `Protocol.Tables.Layout`). One match. -/
def laneRouter : Router → Tables.LaneRouter
  | .variant => .variant
  | .shift => .shift
  | .memory => .memory
  | .compare => .compare
  | .branch => .branch

/-- The entry sum of router `r` without its idle factors: the fixed part over
`Lookup.streams`, plus, for the Variant router, the pattern terms over `Lookup.patterns` with the
references of the layout `widths` and the lowest address `lowestAddress`. It builds $H_r$ and $S_r$
(`eqTable`, at most 15 and 511 products), runs `fixedSum` over the router's stream and, for the
Variant router, one product for the constant source's value, `ramValues`, which walks the RAM
chunks once (`Template.ramSources`), and one `patternSum` and one addition per pattern. -/
def routeSum (T : Tables α) (x : Array α) (widths : Layout.ChunkWidths) (lowestAddress : Nat)
    (r : Router) : α :=
  let high := eqTable (slotPoint x (highSlots r))
  let sel := eqTable (slotPoint x (selectSlots r))
  let fixed := fixedSum T high sel (Lookup.streams (laneRouter r))
  match r with
  | .variant =>
    let val := refValue (T.low.getD 0 0 * high.getD 12 0) (ramValues T high widths) lowestAddress
    Lookup.patterns.foldl (fun acc p => acc + patternSum T sel val p) fixed
  | _ => fixed

/-- The route weight $W_r(x)$: `routeSum` times $1 + x_i$ for each idle slot `i`, in the order of
`Exec.routeWeight`. One `routeSum`, then one addition and one product per idle slot. -/
def weight (T : Tables α) (x : Array α) (widths : Layout.ChunkWidths) (lowestAddress : Nat)
    (r : Router) : α :=
  (idleSlots r).foldl (fun acc i => acc * (1 + x.getD i 0)) (routeSum T x widths lowestAddress r)

/-! ## ControlOne -/

/-- The router weight of column 1, the control column:
$\theta^4\,\rho_{1,0}(1 + \rho_{1,1})(1 + \rho_{1,2})(1 + \rho_{1,3})(1 + \rho_{1,4})
(1 + \rho_{1,5})$, with `θ4` for $\theta^4$: six products and five additions. -/
def controlOne (θ4 : α) (ρ₁ : Array α) : α :=
  θ4 * (ρ₁.getD 0 0 * (1 + ρ₁.getD 1 0) * (1 + ρ₁.getD 2 0) * (1 + ρ₁.getD 3 0) *
    (1 + ρ₁.getD 4 0) * (1 + ρ₁.getD 5 0))

end Eval

end BinaryJoltQed.Verifier.Stages.Router.Weights
