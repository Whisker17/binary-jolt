import BinaryJoltQed.Exec.Defs.Routers
import BinaryJoltQed.Exec.Kernels
import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Lane.Relation
import BinaryJoltQed.Protocol.Routes.Correct.Sparse

/-!
# Route weights against the spec

The runtime route weight of `Exec/Defs/Routers.lean` is the spec's `EvalContext.routeWeight`:
`routeWeight_eq` says that under `Inputs.Represents` and `RoutesAre`, the runtime route weight of
every router is `EvalContext.routeWeight`, and `routeWeight_canonical` discharges `RoutesAre`
with the canonical entries of the input's own layout. The steps are `laneEntry_eq` (the restated
lane entry is `Lane.entry`), `columnWeights_getD` (the column weights are
`EvalContext.columnWeight`, zero from column 448), the slot-point lemmas `slotPoint_sourceSlots`
and `slotPoint_selectSlots` (the slot points are `EvalContext.sourcePoint` and
`EvalContext.selectPoint`) and `idle_foldl` (the idle factors are `EvalContext.idle`).

The sum over the entries meets the spec's dense sum through `Routes.sum_laneRoute_canonical`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Exec

open Protocol Tables

/-! ## The lane entry -/

/-- The runtime lane entry is `Lane.entry`. -/
theorem laneEntry_eq (c : Nat) :
    laneEntry c = (Lane.entry c).map fun e => (e.form, e.row, e.component) := by
  rw [laneEntry, Lane.entry, List.map_findSome?]
  congr 1
  funext x
  simp only [Function.comp_apply, Option.map_map]
  rfl

/-! ## Reads -/

section Reads

variable {R : Type} [CommRing R]

/-- Reading an array built from `u` with default zero is `u` extended by zero. -/
theorem getD_ofFn {n : Nat} (u : Fin n → R) (i : Nat) :
    (Array.ofFn u).getD i 0 = Routes.extend u i := by
  unfold Routes.extend
  split
  · rename_i h
    simp [Array.getD_eq_getD_getElem?, h]
  · rename_i h
    simp [Array.getD_eq_getD_getElem?, h]

/-- Reading an array built from `u` with default zero is the spec's coordinate. -/
theorem getD_ofFn_coord {n : Nat} (u : Fin n → R) (i : Nat) :
    (Array.ofFn u).getD i 0 = EvalContext.coord u i := by
  rw [getD_ofFn]
  rfl

/-- `powNat` is the monoid power. -/
theorem powNat_eq (a : R) : ∀ n, powNat a n = a ^ n
  | 0 => (pow_zero a).symm
  | n + 1 => by rw [powNat, powNat_eq a n, pow_succ]

variable [CharP R 2] [Inhabited R]

/-- Reading the `eq` table of `u` with default zero is $\mathrm{eq}(u, k)$, zero from $2^n$ on. -/
theorem eqTable_getD {n : Nat} (hn : 2 ^ n < USize.size) (u : Fin n → R) (k : Nat) :
    (eqTable (Array.ofFn u)).getD k 0 = Routes.extend (fun s => eq u (bits s)) k := by
  unfold Routes.extend
  split
  · rename_i h
    dsimp only
    rw [← eqTable_getElem hn u ⟨k, h⟩, Array.getD_eq_getD_getElem?,
      getElem!_pos (eqTable (Array.ofFn u)) k (by rw [eqTable_size]; exact h)]
    simp [getElem?_pos (eqTable (Array.ofFn u)) k (by rw [eqTable_size]; exact h)]
  · rename_i h
    rw [Array.getD_eq_getD_getElem?, getElem?_neg (eqTable (Array.ofFn u)) k
      (by rw [eqTable_size]; exact h)]
    rfl

end Reads

/-! ## Column weights, slots and idle factors -/

section Context

variable {F : Type} [Field F] [CharP F 2] [Inhabited F]

/-- The router point's tables are below `USize.size`: the largest has $2^{10}$ entries. -/
theorem two_pow_lt_usize {n : Nat} (hn : n ≤ 10) : 2 ^ n < USize.size :=
  Nat.lt_of_lt_of_le (Nat.lt_of_le_of_lt (Nat.pow_le_pow_right (by decide) hn) (by decide))
    USize.le_size

/-- The runtime column weight at the `eq` table of $\rho_1$ is the spec's `laneWeight`. -/
theorem columnWeight_eq (pts : Points F) (ρ₁ : Fin 6 → F) (c : Nat) :
    columnWeight pts (eqTable (Array.ofFn ρ₁)) c =
      EvalContext.laneWeight ρ₁ pts.laneA pts.laneB pts.θ c := by
  unfold columnWeight EvalContext.laneWeight
  rw [laneEntry_eq]
  cases Lane.entry c with
  | none => rfl
  | some e =>
    simp only [Option.map_some]
    rw [powNat_eq, eqTable_getD (two_pow_lt_usize (by decide)) ρ₁, EvalContext.eqAt]
    have hr : e.row.val < 2 ^ 6 := e.row.isLt
    simp only [Routes.extend, hr, ↓reduceDIte]
    congr 3
    exact Fin.ext (Nat.mod_eq_of_lt e.row.isLt).symm

/-- The runtime column weights are `EvalContext.columnWeight`, extended by zero. -/
theorem columnWeights_getD {inp : Inputs F} {ctx : EvalContext F} (h : inp.Represents ctx)
    (c : Nat) :
    (columnWeights inp.points).getD c 0 = Routes.extend ctx.columnWeight c := by
  unfold columnWeights
  simp only [h.ρ₁, columnWeight_eq, h.laneA, h.laneB, h.θ]
  rw [getD_ofFn]
  rfl

/-- The runtime source slots are `LaneRouter.sourceSlot`. -/
theorem sourceSlots_eq (r : Router) :
    sourceSlots r = List.ofFn fun i => (r.toLane.sourceSlot i).val := by
  cases r <;> rfl

/-- The runtime selector slots are `LaneRouter.selectSlot`. -/
theorem selectSlots_eq (r : Router) :
    selectSlots r = List.ofFn fun i => (r.toLane.selectSlot i).val := by
  cases r <;> rfl

omit [Inhabited F] in
/-- The source point of the runtime router point is `EvalContext.sourcePoint`. -/
theorem slotPoint_sourceSlots (ctx : EvalContext F) (r : Router) :
    slotPoint (Array.ofFn ctx.x) (sourceSlots r) = Array.ofFn (ctx.sourcePoint r.toLane) := by
  rw [slotPoint, sourceSlots_eq, List.map_ofFn, List.toArray_ofFn]
  refine congrArg Array.ofFn (funext fun i => ?_)
  have hi := (r.toLane.sourceSlot i).isLt
  simp only [Function.comp_apply, getD_ofFn, Routes.extend, hi, ↓reduceDIte,
    EvalContext.sourcePoint]

omit [Inhabited F] in
/-- The selector point of the runtime router point is `EvalContext.selectPoint`. -/
theorem slotPoint_selectSlots (ctx : EvalContext F) (r : Router) :
    slotPoint (Array.ofFn ctx.x) (selectSlots r) = Array.ofFn (ctx.selectPoint r.toLane) := by
  rw [slotPoint, selectSlots_eq, List.map_ofFn, List.toArray_ofFn]
  refine congrArg Array.ofFn (funext fun i => ?_)
  have hi := (r.toLane.selectSlot i).isLt
  simp only [Function.comp_apply, getD_ofFn, Routes.extend, hi, ↓reduceDIte,
    EvalContext.selectPoint]

omit [Inhabited F] in
/-- Multiplying by the idle factors of router `r` multiplies by `EvalContext.idle`. -/
theorem idle_foldl (ctx : EvalContext F) (r : Router) (s : F) :
    (idleSlots r).foldl (fun acc i => acc * (1 + (Array.ofFn ctx.x).getD i 0)) s =
      ctx.idle r.toLane * s := by
  let factor := fun i => 1 + EvalContext.coord ctx.x i
  have product (slots : List Nat) (initial : F) :
      slots.foldl (fun acc i => acc * factor i) initial = initial * (slots.map factor).prod := by
    induction slots generalizing initial with
    | nil => simp
    | cons slot slots ih => rw [List.foldl_cons, ih, List.map_cons, List.prod_cons, mul_assoc]
  simp only [getD_ofFn_coord]
  rw [product, mul_comm]
  congr 1
  cases r with
  | branch =>
    rw [show idleSlots .branch = List.ofFn (fun i : Fin 10 => 7 + i.val) by rfl,
      List.map_ofFn, Fin.prod_ofFn]
    rfl
  | _ => simp [idleSlots, Router.toLane, EvalContext.idle, factor, mul_assoc]

end Context

/-! ## The route weight -/

/-- The entry sum is the sum over the entries of the product of the three reads. -/
theorem entrySum_eq {R : Type} [CommRing R] (w src sel : Array R) (es : List Routes.Entry) :
    entrySum w src sel es =
      (es.map fun e => w.getD e.column 0 * src.getD e.source 0 * sel.getD e.selector 0).sum := by
  unfold entrySum
  suffices ∀ a : R, es.foldl (fun acc e => acc + w.getD e.column 0 * src.getD e.source 0 *
      sel.getD e.selector 0) a =
        a + (es.map fun e => w.getD e.column 0 * src.getD e.source 0 * sel.getD e.selector 0).sum by
    simpa using this 0
  induction es with
  | nil => simp
  | cons e es ih =>
    intro a
    rw [List.foldl_cons, ih, List.map_cons, List.sum_cons, add_assoc]

variable {F : Type} [Field F] [CharP F 2] [Inhabited F]

/-- **The route weight.** Under `Inputs.Represents` and the route premise `RoutesAre`, the
runtime route weight of every router over its route entries is `EvalContext.routeWeight`. -/
theorem routeWeight_eq {inp : Inputs F} {ctx : EvalContext F} {routes : RouteEntries}
    (h : inp.Represents ctx) (hr : RoutesAre routes ctx) (r : Router) :
    routeWeight inp.points r (routes r.toLane) = ctx.routeWeight r.toLane := by
  have hs : 2 ^ r.toLane.sourceBits < USize.size :=
    two_pow_lt_usize (by cases r <;> decide)
  have hh : 2 ^ r.toLane.selectBits < USize.size :=
    two_pow_lt_usize (by cases r <;> decide)
  unfold routeWeight
  rw [h.x, idle_foldl, slotPoint_sourceSlots, slotPoint_selectSlots, entrySum_eq, hr]
  simp only [columnWeights_getD h, eqTable_getD hs, eqTable_getD hh]
  rw [EvalContext.routeWeight]
  congr 1
  exact (Routes.sum_laneRoute_canonical _ _ _ _ _ _).symm

/-- The route weight over the canonical entries of the input's own layout and lowest address
is `EvalContext.routeWeight`: the call site's `RoutesAre` is `Inputs.Represents.routesAre`. -/
theorem routeWeight_canonical {inp : Inputs F} {ctx : EvalContext F} (h : inp.Represents ctx)
    (r : Router) :
    routeWeight inp.points r
        (Routes.canonical ⟨inp.widths.toChunkWidths, inp.lowestAddress.toNat⟩ r.toLane) =
      ctx.routeWeight r.toLane :=
  routeWeight_eq h h.routesAre r

end BinaryJoltQed.Exec
