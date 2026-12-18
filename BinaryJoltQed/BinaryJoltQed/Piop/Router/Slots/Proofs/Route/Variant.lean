import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Core

/-!
# Bounds for the configured Variant builder

The variant selector isolates the block for the stored row, whose ordinary entries read the
same sources as in RV64I.
-/

namespace BinaryJoltQed.Piop.Router.Slots.Routing

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Rv64i (StraddleRecord)
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

noncomputable section

/-- The ordinary wires of a variant, excluding the crossing correction. -/
def body (cfg : Configuration) (ctx : Context) (v : Variant) (h : Nat) : List Entry :=
  let line := v.lineFor cfg
  ⟨Lane.controlResidualColumn, variantOne, h⟩ :: laneRails ctx h v line.rails ++
    form ctx .variant Lane.controlResidualColumn h v line.control ++
    (List.range 64).flatMap (fun bit =>
      wire ctx .variant (rdResidual + bit) h v ⟨0, .RdWriteValue, bit⟩ ++
      wire ctx .variant (nextPCResidual + bit) h v ⟨0, .NextPC, bit⟩ ++
      if bindsStoreValue v then wire ctx .variant (ramResidual + bit) h v ⟨0, .Inc, bit⟩ else []) ++
    form ctx .variant rdResidual h v line.rdExpected ++
    form ctx .variant nextPCResidual h v line.nextPcExpected

/-- The configured line has routable word forms and an eleven-bit control form. -/
theorem line_checks {cfg : Configuration} (hap : cfg.ap = false) {v : Variant}
    (hv : v ∈ cfg.variants) :
    (routedForms (v.lineFor cfg)).all formWF = true ∧
    (routedForms (v.lineFor cfg)).all (FormRoutable .variant) = true ∧
    (formWires (v.lineFor cfg).control).all (fun w => decide (w.out < 11)) = true := by
  rw [Variant.lineFor_eq_withFlags cfg, hap]
  obtain ⟨h₁, h₂, _⟩ := (cfg.mem_variants_iff v).mp hv
  cases cfg.zicclsm <;> cases v <;> first | contradiction | decide +kernel

/-- All ordinary Variant sources precede both count words. -/
private theorem before_counts (ctx : Context) (v : Variant) (src : Source) {bit : ℕ}
    (hb : bit < 64) : ∀ x ∈ variantSources ctx v src bit, x < 832 := by
  intro x hx
  cases src <;> simp only [variantSources, variantWord] at hx <;> (repeat' split at hx) <;>
    first
    | exact lt_of_lt_of_le (mem_indicatorSources_lt hx) (by norm_num)
    | (simp only [List.mem_cons, List.not_mem_nil, or_false, variantOne,
        committedSource, Layout.keysDifferColumn, Layout.shouldBranchColumn,
        Layout.jalrLowBitColumn] at hx; omega)
    | simp at hx

/-- A Variant wire cannot alias either count. -/
private theorem core_wire {ctx : Context} {v : Variant} {col h : ℕ} {w : Wire}
    (hb : w.bit < 64) : Block 832 h (wire ctx .variant col h v w) := by
  intro e he
  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp he
  exact ⟨before_counts ctx v w.source hb s hs, rfl⟩

/-- Lifting the wire bound to a form only needs the input bit bound. -/
private theorem core_form {ctx : Context} {v : Variant} {col h : ℕ} {f : Form}
    (hf : formWF f = true) : Block 832 h (form ctx .variant col h v f) :=
  blocks fun _ hw => core_wire (formWires_lt hf hw).2

/-- Empty forms add no sources. -/
private theorem empty_block {b h : ℕ} : Block b h [] := by simp [Block]

/-- The constant source at word twelve also precedes the counts. -/
private theorem with_one {h : ℕ} {L : List Entry} (hL : Block 832 h L) :
    Block 832 h (⟨Lane.controlResidualColumn, variantOne, h⟩ :: L) := by
  intro e he
  rcases List.mem_cons.mp he with rfl | he
  · exact ⟨by norm_num [variantOne], rfl⟩
  · exact hL e he

/-- The rail and residual columns all read only the original Variant words. -/
theorem body_bound (ctx : Context) {cfg : Configuration} (hap : cfg.ap = false)
    {v : Variant} (hv : v ∈ cfg.variants) (h : ℕ) : Block 832 h (body cfg ctx v h) := by
  have mem : ∀ f, f ∈ routedForms (v.lineFor cfg) → formWF f = true :=
    fun _ hf => List.all_eq_true.mp (line_checks hap hv).1 _ hf
  simp only [routedForms, Line.forms] at mem
  unfold body
  simp only
  refine Block.append (Block.append (Block.append (Block.append ?_ ?_) ?_) ?_) ?_
  · refine with_one ?_
    · revert mem
      cases (v.lineFor cfg).rails with
      | none => intro _; exact empty_block
      | adder a b c =>
        intro mem
        simp only [List.cons_append, List.mem_cons, List.nil_append] at mem
        have ha := mem a (by simp)
        have hb := mem b (by simp)
        have hc := mem c (by simp)
        simp only [laneRails]
        refine Block.append (Block.append (Block.append ?_ ?_) ?_) ?_
        · refine blocks fun w hw => ?_
          simp only [List.mem_filter, List.flatMap_cons, List.flatMap_nil, List.append_nil,
            List.mem_append] at hw
          have hlt : w.out < 64 ∧ w.bit < 64 := by
            rcases hw.1 with hw | hw
            · exact formWires_lt hb hw
            · exact formWires_lt hc hw
          exact core_wire hlt.2
        · exact core_form ha
        · exact core_form hc
        · simp only [carryStep]
          refine blocks fun w hw => ?_
          simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_append] at hw
          have hlt : w.out < 64 ∧ w.bit < 64 := by
            rcases hw with hw | hw | hw
            · exact formWires_lt ha hw
            · exact formWires_lt hb hw
            · exact formWires_lt hc hw
          refine Block.append (Block.append ?_ ?_) ?_ <;> split <;>
            first
            | exact core_wire hlt.2
            | exact empty_block
      | and a b c =>
        intro mem
        simp only [List.cons_append, List.mem_cons, List.nil_append] at mem
        simp only [laneRails]
        exact Block.append (Block.append (core_form (mem a (by simp)))
          (core_form (mem b (by simp))))
          (core_form (mem c (by simp)))
      | compare k lt =>
        intro mem
        simp only [List.cons_append, List.mem_cons, List.nil_append] at mem
        simp only [laneRails]
        refine Block.append (Block.append (Block.append ?_ ?_) ?_) ?_
        · exact core_form (mem _ (by simp))
        · exact core_form (mem _ (by simp))
        · exact blocks fun _ _ => core_wire (by simp)
        · simp only [lessThan]
          refine blocks fun w hw => core_wire ?_
          exact (formWires_lt (mem lt (by simp)) (List.mem_filter.mp hw).1).2
  · exact core_form (mem _ (by simp))
  · refine blocks fun bit hbit => ?_
    have hb : bit < 64 := List.mem_range.mp hbit
    refine Block.append (Block.append (core_wire hb)
      (core_wire hb)) ?_
    split
    · exact core_wire hb
    · exact empty_block
  · exact core_form (mem _ (by simp))
  · exact core_form (mem _ (by simp))

/-- The correction adds only count words and stored low-position indicators. -/
private theorem crossing_bound (cfg : Configuration) (v : Variant) (q : ℕ) :
    Block 1024 q (Routes.Configured.crossingToggles cfg v q) := by
  unfold Routes.Configured.crossingToggles
  split
  · apply Block.append
    · intro e he
      simp [Routes.Configured.countSources] at he
      rcases he with rfl | rfl <;> exact ⟨by norm_num, rfl⟩
    · split
      · split
        · intro e he
          obtain ⟨d, hd, rfl⟩ := List.mem_map.mp he
          have h := List.mem_range.mp (List.mem_filter.mp hd).1
          exact ⟨by simp only [committedSource, Layout.posChunkStart]; omega, rfl⟩
        · exact empty_block
      · exact empty_block
  · exact empty_block

/-- The configured builder appends the crossing block to the ordinary Variant wires. -/
theorem variant_split (cfg : Configuration) (ctx : Context) (v : Variant) (q : ℕ) :
    Routes.Configured.variantToggles cfg ctx v q =
      body cfg ctx v q ++ Routes.Configured.crossingToggles cfg v q := rfl

/-- A complete Variant block still fits in ten source bits. -/
private theorem variant_block (ctx : Context) {cfg : Configuration} (hap : cfg.ap = false)
    {v : Variant} (hv : v ∈ cfg.variants) (q : ℕ) :
    Block 1024 q (Routes.Configured.variantToggles cfg ctx v q) := by
  rw [variant_split]
  refine Block.append ?_ (crossing_bound _ _ _)
  intro e he
  exact ⟨lt_trans (body_bound ctx hap hv q e he).1 (by decide), (body_bound ctx hap hv q e he).2⟩

/-- The configured catalogue uses fewer than 512 selectors. -/
private theorem variant_fits (ctx : Context) {cfg : Configuration} (hap : cfg.ap = false) :
    Fits (Routes.Configured.laneToggles cfg ctx .variant) := by
  intro e he
  obtain ⟨⟨v, i⟩, hi, he⟩ := List.mem_flatMap.mp he
  obtain ⟨hlt, hv⟩ := List.mem_zipIdx' hi
  have hmem : v ∈ cfg.variants := hv ▸ List.getElem_mem hlt
  have hb := variant_block ctx hap hmem i e he
  exact ⟨hb.1, hb.2.symm ▸ lt_of_lt_of_le hlt (le_trans cfg.variants_length_le (by decide))⟩

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
  (records : List StraddleRecord) (cfg : Configuration) (occupied : Bool)

/-- The Variant selector isolates exactly the stored row's block. -/
theorem variant_selected (hap : cfg.ap = false) (low : BitVec 64) (c : Fin 448)
    {k : Fin (2 ^ logKBytecode widths)}
    (hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
      Tables.fetch widths (boolTable B) f j = f k)
    {q : Fin (2 ^ 6)} {v : Variant} (hq : ∀ q', pub.variant k q' = decide (q' = q))
    (hv : cfg.variants[q.val]? = some v) :
    contribution B widths pub j records cfg occupied low c .variant =
      columnSum (readSource B widths pub j records cfg occupied .variant) c.val
        (Routes.Configured.variantToggles cfg ⟨widths, low.toNat⟩ v q.val) := by
  let ctx : Context := ⟨widths, low.toNat⟩
  let f := readSource B widths pub j records cfg occupied .variant
  let g := selAt widths (boolTable B) pub .variant j
  trans weighted f g c.val (Routes.Configured.laneToggles cfg ctx .variant)
  · simp only [contribution, canonicalRoutes, routeEntries,
      show (LaneRouter.variant == LaneRouter.memory) = false from rfl, Bool.and_false,
      Bool.false_eq_true, ↓reduceIte, Routes.Configured.canonical]
    exact dense (fun s => Constraints.Run.source widths (boolTable B) records pub
      cfg.zicclsm occupied .variant s j) (fun h => Tables.select widths (boolTable B) pub
        .variant h j) c _ (variant_fits ctx hap)
  rw [Routes.Configured.laneToggles, weighted_flatMap]
  let value := fun v i => columnSum f c.val (Routes.Configured.variantToggles cfg ctx v i)
  trans (cfg.variants.zipIdx.map fun p =>
    (if p.2 = q.val then (1 : ZMod 2) else 0) * value p.1 p.2).sum
  · refine congrArg List.sum (List.map_congr_left ?_)
    rintro ⟨v', i⟩ hi
    obtain ⟨hlt, hv'⟩ := List.mem_zipIdx' hi
    have hmem : v' ∈ cfg.variants := hv' ▸ List.getElem_mem hlt
    rw [weighted_block _ _ _ i _ (fun e he => (variant_block ctx hap hmem i e he).2)]
    exact congrArg (· * value v' i) (selAt_variant B widths pub j hf hq i)
  · rw [sum_zipIdx_indicator value q.val _ 0]
    simp [hv, value, f, ctx]

/-- The ordinary part reads exactly the unconfigured source values. -/
theorem ordinary_sources (ctx : Context) (hap : cfg.ap = false)
    {v : Variant} (hv : v ∈ cfg.variants) (q c : ℕ) :
    columnSum (readSource B widths pub j records cfg occupied .variant) c (body cfg ctx v q) =
      srcSum widths (boolTable B) pub .variant j (body cfg ctx v q) c := by
  refine congrArg List.sum (List.map_congr_left fun e he => ?_)
  have h := (body_bound ctx hap hv q e he).1
  have lt : e.source < 2 ^ LaneRouter.sourceBits .variant := lt_trans h (by decide)
  simp only [readSource, srcAt, natExt, Constraints.Run.sourceBits, lt, ↓reduceDIte,
    Constraints.Run.source, show e.source ≠ 64 * 13 by omega, show e.source ≠ 64 * 14 by omega,
    ↓reduceIte, add_zero]

end

end BinaryJoltQed.Piop.Router.Slots.Routing
