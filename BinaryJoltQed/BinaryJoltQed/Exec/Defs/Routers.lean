import BinaryJoltQed.Exec.Defs.Kernels
import BinaryJoltQed.Exec.Defs.Input
import BinaryJoltQed.Lane.Table
import BinaryJoltQed.Protocol.Routes.Entry

/-!
# Route weights

The runtime route weight of a router, over any type with the core arithmetic classes: the lane
entry `laneEntry c` (where witness column `c` enters the lane), restated over `Nat` from the runs
`Lane.routes` of `Lane/Table.lean` as `Lane.entry` of `Lane/Relation.lean`; the column weights
`columnWeight` and `columnWeights`, the lane weight $w(c)$ of each of the 448 witness columns;
the slot maps `sourceSlots`, `selectSlots` and `idleSlots`, restated over `Nat` from
`Protocol/Tables/Lane.lean` and `EvalContext.idle`, which list the slots of the router point $x$
that a router's source, selector and idle variables read; and
`routeWeight pts r es`, which is $\mathrm{Idle}_r \sum_{(c,s,h) \in es} w(c)\,
\mathrm{eq}(x_s, s)\,\mathrm{eq}(x_h, h)$, computed in one pass over a `List Routes.Entry` with
the source and selector `eq` tables. This module imports no Mathlib: the route entries are a
parameter, whose module `Protocol/Routes/Entry.lean` has no imports. `Exec/Routers.lean` proves
each definition equal to the spec.

Every read past the end of an array is zero (`Array.getD _ _ 0`), as the spec's weights are past
their ranges, so the weight of an out-of-range entry is zero.
-/

namespace BinaryJoltQed.Exec

open Protocol

/-! ## The lane entry -/

/-- The half-open column interval of a run (`Geometry.bounds` in `Lane/Relation.lean`). -/
def runBounds : Lane.Geometry → Nat × Nat
  | .block b => (64 * b, 64 * (b + 1))
  | .flag c => (c, c + 1)
  | .window b first limit => (64 * b + first, 64 * b + limit.val)

/-- The row at which a run routes column `c`: full blocks use the in-block bit index, and flags
enter at row zero (`Geometry.rowAt` in `Lane/Relation.lean`). -/
def runRow (g : Lane.Geometry) (c : Nat) : Option (Fin 64) :=
  if (runBounds g).1 ≤ c ∧ c < (runBounds g).2 then
    match g with
    | .flag _ => some 0
    | _ => some ⟨c % 64, Nat.mod_lt _ (by decide)⟩
  else none

/-- Where routed column `c` enters the lane, as its form, row and monomial component; `none`
for unrouted columns. This is `Lane.entry` (`Lane/Relation.lean`), Rust `lane_entry`
(`crates/binary-jolt-arith/src/rows/lane.rs::lane_entry`). -/
def laneEntry (c : Nat) : Option (Lane.Form × Fin 64 × Fin 5) :=
  Lane.routes.findSome? fun ((f, k), g) => (runRow g c).map fun i => (f, i, k)

/-! ## Column weights -/

section Weights

variable {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-- `a ^ n` by `n` multiplications. -/
def powNat (a : α) : Nat → α
  | 0 => 1
  | n + 1 => powNat a n * a

/-- The lane weight $w(c)=\beta_{\mathrm{form}}\,\theta^{\mathrm{component}}\,\mathrm{eq}(\rho_1,
\mathrm{row})$ of column `c`, with $\beta = (\mathrm{LaneA}, \mathrm{LaneB}, 1)$ over the forms
`A`, `B`, `C`, and zero for unrouted columns. `rows` is the `eq` table of $\rho_1$. Rust
`LaneWeights::column` (`crates/binary-jolt-verifier/src/public/routes/lane.rs::scale`,
`crates/binary-jolt-verifier/src/public/routes/lane.rs::column`), which reads $\theta^k$ as the
field's basis monomial (`theta`, `lane.rs::theta`) and $\mathrm{eq}(\rho_1, \mathrm{row})$ by
`eq_index`. -/
def columnWeight (pts : Points α) (rows : Array α) (c : Nat) : α :=
  match laneEntry c with
  | some (f, i, k) =>
    (match f with | .A => pts.laneA | .B => pts.laneB | .C => 1) * powNat pts.θ k.val *
      rows.getD i.val 0
  | none => 0

/-- The lane weights of the 448 witness columns (`LaneWitness::COLUMNS`,
`crates/binary-jolt-arith/src/words/lane.rs::COLUMNS`), from one `eq` table of $\rho_1$. Rust's
`LaneWeights::columns` (`crates/binary-jolt-verifier/src/public/routes/lane.rs::columns`) computes
them over the padded $2^9=512$ columns (`COLUMN_VARIABLES`, `routes/lane.rs::COLUMN_VARIABLES`),
with weight zero from column 448 on (`routes/lane.rs::column`). -/
def columnWeights (pts : Points α) : Array α :=
  let rows := eqTable pts.ρ₁
  Array.ofFn fun c : Fin 448 => columnWeight pts rows c.val

end Weights

/-! ## Router slots -/

/-- The slots of the router point $x$ that the source variables of router `r` read, in order
(`LaneRouter.sourceSlot`; Rust `source_slots_for`,
`crates/binary-jolt-verifier/src/public/routes.rs::source_slots_for`: the bit slots and then the
word slots, which `RouterSlots::new` places first, `public/routes.rs::RouterSlots::new`). -/
def sourceSlots : Router → List Nat
  | .variant => [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  | .shift => [0, 1, 2, 3, 4, 5]
  | .memory => [0, 1, 2, 3, 4, 5, 9]
  | .compare => [0, 1, 2, 3, 4, 5, 12, 13]
  | .branch => [0, 1, 2, 3, 4, 5, 6]

/-- The slots that the selector variables of router `r` read, in order
(`LaneRouter.selectSlot`; Rust `selector_slots_for`,
`crates/binary-jolt-verifier/src/public/routes.rs::selector_slots_for`: the factor slots in factor
order, placed at `public/routes.rs::RouterSlots::new`). -/
def selectSlots : Router → List Nat
  | .variant => [10, 11, 12, 13, 14, 15]
  | .shift => [6, 7, 8, 9, 10, 11, 12, 13, 14]
  | .memory => [6, 7, 8, 11, 12, 13, 14]
  | .compare => [6, 7, 8, 9, 10, 11, 14, 15, 16]
  | .branch => []

/-- The slots of the 17 that router `r` reads neither as a source nor as a selector, ascending
(`EvalContext.idle`; Rust `idle_slots_for`,
`crates/binary-jolt-verifier/src/public/routes.rs::idle_slots_for`, placed at
`public/routes.rs::RouterSlots::new`). -/
def idleSlots : Router → List Nat
  | .variant => [16]
  | .shift => [15, 16]
  | .memory => [10, 15, 16]
  | .compare => []
  | .branch => [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

/-! ## The route weight -/

section Weight

variable {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-- The coordinates of `x` at `slots`, zero past the end of `x`. -/
def slotPoint (x : Array α) (slots : List Nat) : Array α :=
  (slots.map fun i => x.getD i 0).toArray

/-- The sum over the route entries `es` of $w(c)\,\mathrm{eq}(x_s, s)\,\mathrm{eq}(x_h, h)$, from
the column weights `w` and the source and selector `eq` tables. -/
def entrySum (w src sel : Array α) (es : List Routes.Entry) : α :=
  es.foldl (fun acc e => acc + w.getD e.column 0 * src.getD e.source 0 * sel.getD e.selector 0) 0

/-- The route weight of router `r` at the router point `pts.x` over the route entries `es`:
$W_r(x)=\mathrm{Idle}_r(x)\sum_{(c,s,h)\in es}w(c)\,\mathrm{eq}(x_{\rm src},s)\,
\mathrm{eq}(x_{\rm sel},h)$, the entry sum times $1+x_i$ for each idle slot `i`. The caller passes
`Routes.canonical` of the layout and lowest address for `r` (`RoutesAre`).

Rust `RouteTensors::weight` (`crates/binary-jolt-verifier/src/public/routes.rs::weight`)
computes the same value from the runs of the route tensors and precomputed diagonal tables, and
multiplies by the idle factors in the same order. This definition sums over the entries
directly, one pass of three lookups and two multiplications per entry.

The agreement with Rust is for the admitted RV64I path over `F128` with $\theta=X$. The slot
lists above are RV64I's; Rust selects a different Memory slot map when `zicclsm` is on
(`public/routes.rs::RouterSlots::for_configuration`, `public/routes.rs::SLOTS`). `columnWeights`
takes `pts.θ` as an input, and Rust fixes it to the basis element $X$ (`theta`,
`public/routes/lane.rs::theta`). -/
def routeWeight (pts : Points α) (r : Router) (es : List Routes.Entry) : α :=
  let src := eqTable (slotPoint pts.x (sourceSlots r))
  let sel := eqTable (slotPoint pts.x (selectSlots r))
  (idleSlots r).foldl (fun acc i => acc * (1 + pts.x.getD i 0))
    (entrySum (columnWeights pts) src sel es)

end Weight

end BinaryJoltQed.Exec
