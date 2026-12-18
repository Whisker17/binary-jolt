import BinaryJoltQed.Protocol.Routes.Correct.Parity
import BinaryJoltQed.Verifier.Stages.Router.Template.Resolve
import BinaryJoltQed.Verifier.Stages.Router.Weights.Lane

/-!
# The route weights are `Exec.routeWeight`

Over a commutative ring of characteristic 2:
- `entrySum_cancelPairs`: `Exec.entrySum` over the sorted and cancelled entries is the sum over
  the entries, since each cancelled pair adds $u + u = 0$;
- `sum_flatMap_resolve`: a sum over the resolved toggles is the sum over the fixed toggles plus,
  per toggle with a `Ref` source, the sum over the `Ref`'s resolved sources (`refTerm`);
- `refValue_eq`: `refValue` is the sum of the source weights of a `Ref`'s resolved sources;
- `patternSum_eq`: a pattern's term is the sum of `refTerm` over its decoded triples;
- `weight_eq`: the evaluator, with $\theta^k$ as `powNat pts.θ k`, is
  `Exec.routeWeight pts r (canonical ctx r)` for every router `r`.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Weights

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Exec (eqTable slotPoint sourceSlots selectSlots idleSlots columnWeights powNat
  entrySum)
open Template (Packed PackedPattern PackedPatternGroup Ref Toggle patternPairs pairEntries)
open Tables (LaneRouter)

/-! ## Cancellation -/

section Cancel

variable {M : Type} [AddCommMonoid M] (f : Entry → M) (h2 : ∀ m : M, m + m = 0)

include h2 in
/-- In characteristic 2, folding `cancelStep` over `es` keeps the sum of `acc` and `es`. -/
theorem sum_foldl_cancelStep : ∀ (es acc : List Entry),
    ((es.foldl cancelStep acc).map f).sum = (acc.map f).sum + (es.map f).sum
  | [], acc => by simp
  | e :: es, acc => by
    rw [List.foldl_cons, sum_foldl_cancelStep es, List.map_cons, List.sum_cons]
    cases acc with
    | nil => simp [cancelStep]
    | cons a rest =>
      by_cases h : a = e
      · subst h
        simp only [cancelStep, ite_true, List.map_cons, List.sum_cons]
        rw [show f a + (rest.map f).sum + (f a + (es.map f).sum) =
          (f a + f a) + ((rest.map f).sum + (es.map f).sum) by abel, h2, zero_add]
      · simp only [cancelStep, h, ite_false, List.map_cons, List.sum_cons]
        abel

include h2 in
/-- In characteristic 2, a sum over the sorted and cancelled entries is the sum over the
entries. -/
theorem sum_cancelPairs_mergeSort (es : List Entry) :
    ((cancelPairs (es.mergeSort fun a b => a.code ≤ b.code)).map f).sum = (es.map f).sum := by
  rw [cancelPairs_eq, List.map_reverse, List.sum_reverse, sum_foldl_cancelStep f h2]
  simpa using ((List.mergeSort_perm es _).map f).sum_eq

end Cancel

variable {R : Type} [CommRing R] [Inhabited R] [CharP R 2]

omit [Inhabited R] in
/-- `Exec.entrySum` over the sorted and cancelled entries is the sum over the entries. -/
theorem entrySum_cancelPairs (w src sel : Array R) (es : List Entry) :
    entrySum w src sel (cancelPairs (es.mergeSort fun a b => a.code ≤ b.code)) =
      entrySum w src sel es := by
  rw [Exec.entrySum_eq, Exec.entrySum_eq]
  exact sum_cancelPairs_mergeSort _ (fun m => CharTwo.add_self_eq_zero m) es

/-! ## Fixed and `Ref` toggles -/

section Split

variable {M : Type} [AddCommMonoid M] (ctx : Context) (g : Entry → M)

/-- The sum of `g` over the resolved sources of a `Ref` toggle `(selector, column, ref)`. Used only
in proofs. -/
def refTerm (t : Nat × Nat × Ref) : M :=
  ((Template.resolve ctx (.ref t.2.2)).map fun s => g ⟨t.2.1, s, t.1⟩).sum

/-- A sum over resolved toggles is the sum over the fixed toggles plus `refTerm` over the
`Ref` toggles. -/
theorem sum_flatMap_resolve : ∀ ts : List Toggle,
    ((ts.flatMap (Toggle.resolve ctx)).map g).sum =
      ((ts.filterMap Toggle.fixed?).map g).sum +
        ((ts.filterMap Toggle.ref?).map (refTerm ctx g)).sum
  | [] => by simp
  | ⟨c, src, h⟩ :: ts => by
    cases src with
    | fixed s =>
      simp only [List.flatMap_cons, List.map_append, List.sum_append, sum_flatMap_resolve ts,
        Toggle.resolve, Template.resolve, List.filterMap_cons, Toggle.fixed?, Toggle.ref?,
        List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, add_assoc]
    | ref ρ =>
      simp only [List.flatMap_cons, List.map_append, List.sum_append, sum_flatMap_resolve ts,
        Toggle.resolve, List.filterMap_cons, Toggle.fixed?, Toggle.ref?, List.map_cons,
        List.sum_cons, refTerm, List.map_map, Function.comp_def]
      abel

end Split

/-- A toggle of a wire of a router other than Variant has a fixed source. -/
theorem ref?_wire {r : LaneRouter} (hr : r ≠ .variant) {column h : Nat} {v : Variant}
    {w : Wire} {t : Toggle} (ht : t ∈ Template.wire r column h v w) : t.ref? = none := by
  cases r
  · exact absurd rfl hr
  all_goals
    simp only [Template.wire, Template.sources, List.map_map, List.mem_map] at ht
    obtain ⟨_, _, rfl⟩ := ht
    rfl

/-- A toggle of a form of a router other than Variant has a fixed source. -/
theorem ref?_form {r : LaneRouter} (hr : r ≠ .variant) {base h : Nat} {v : Variant} {f : Form}
    {t : Toggle} (ht : t ∈ Template.form r base h v f) : t.ref? = none := by
  simp only [Template.form, List.mem_flatMap] at ht
  obtain ⟨_, _, ht⟩ := ht
  exact ref?_wire hr ht

/-- Only the Variant router has toggles with `Ref` sources. -/
theorem filterMap_ref?_toggles {r : LaneRouter} (hr : r ≠ .variant) :
    (Template.toggles r).filterMap Toggle.ref? = [] := by
  rw [List.filterMap_eq_nil_iff]
  intro t ht
  cases r with
  | variant => exact absurd rfl hr
  | shift =>
    simp only [Template.toggles, Template.shiftToggles, Template.shiftKindToggles,
      List.mem_flatMap] at ht
    obtain ⟨_, _, _, _, ht⟩ := ht
    exact ref?_form (r := .shift) (by decide) ht
  | memory =>
    simp only [Template.toggles, Template.memoryToggles, List.mem_flatMap, List.mem_append] at ht
    obtain ⟨_, _, _, _, ht | ht⟩ := ht <;> exact ref?_form (r := .memory) (by decide) ht
  | compare =>
    simp only [Template.toggles, Template.compareToggles, Template.compareKindToggles,
      Template.compareBlock, List.mem_flatMap, List.mem_append, List.mem_singleton] at ht
    obtain ⟨_, _, _, _, (⟨_, _, ht⟩ | ⟨_, _, ht⟩) | rfl⟩ := ht
    · exact ref?_wire (r := .compare) (by decide) ht
    · exact ref?_wire (r := .compare) (by decide) ht
    · rfl
  | branch => exact ref?_form (r := .branch) (by decide) ht

/-! ## The layout's references -/

/-- Below RAM address bit 3 no chunk holds the bit. -/
theorem ramAddressDigit_go_none (bit : Nat) :
    ∀ (low : Nat) (cs : List (Nat × Nat)), bit < low → ramAddressDigit.go bit low cs = none
  | _, [], _ => rfl
  | low, (s, k) :: cs, h => by
    simp only [ramAddressDigit.go]
    have hc : ¬(low ≤ bit ∧ bit < low + k) := by omega
    simp only [hc, ↓reduceIte]
    exact ramAddressDigit_go_none bit _ cs (by omega)

omit [Inhabited R] [CharP R 2] in
theorem getD_map_list {β : Type} (a : Array (List β)) (F : List β → R) (hF : F [] = 0) (i : Nat) :
    (a.map F).getD i 0 = F (a.getD i []) := by
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_map]
  cases a[i]? <;> simp [hF]

/-- The sum of the source weights of the resolved sources of a `Ref`. Used only in proofs. -/
def refWeight (pts : Exec.Points R) (ctx : Context) (ρ : Ref) : R :=
  ((Template.resolve ctx (.ref ρ)).map fun s => (srcTable pts .variant).getD s 0).sum

/-- The weight of a `Ref` that the evaluator reads is the sum of the source weights of the
`Ref`'s resolved sources. -/
theorem refValue_eq (pts : Exec.Points R) (widths : Layout.ChunkWidths) (lowestAddress : Nat)
    (ρ : Ref) :
    refValue ((ptsTables pts).low.getD 0 0 * (highTable pts .variant).getD 12 0)
        (ramValues (ptsTables pts) (highTable pts .variant) widths) lowestAddress ρ =
      refWeight pts ⟨widths, lowestAddress⟩ ρ := by
  cases ρ with
  | lowestAddress bit =>
    by_cases hb : lowestAddress.testBit bit
    · simp only [refValue, refWeight, Template.resolve, hb, ↓reduceIte, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, add_zero, srcTable_getD, variantOne,
        show 768 % 64 = 0 from rfl, show 768 / 64 = 12 from rfl]
    · simp [refValue, refWeight, Template.resolve, hb]
  | ram bit =>
    by_cases hb : bit < 3
    · simp only [refValue, refWeight, Template.resolve, hb, ↓reduceIte]
      rw [ramAddressDigit, ramAddressDigit_go_none bit 3 _ hb]
      rfl
    · simp only [refValue, refWeight, hb, ↓reduceIte, ramValues]
      rw [getD_map_list _ _ rfl, Template.ramSources_spec widths bit (by omega), runTotal_eq]
      simp only [Template.resolve]
      exact congrArg List.sum (List.map_congr_left fun c _ => by rw [srcTable_getD, mul_comm])

/-! ## Patterns -/

omit [CharP R 2] in
/-- `refTerm` of a Variant `Ref` toggle is the column weight times the selector weight times
`refWeight`. -/
theorem refTerm_eq (pts : Exec.Points R) (ctx : Context) (h c : Nat) (ρ : Ref) :
    refTerm ctx (entryWeight pts .variant) (h, c, ρ) =
      (columnWeights pts).getD c 0 * (selTable pts .variant).getD h 0 * refWeight pts ctx ρ := by
  simp only [refTerm, refWeight, entryWeight, ← List.sum_map_mul_left]
  exact congrArg List.sum (List.map_congr_left fun s _ => by ring)

omit [Inhabited R] [CharP R 2] in
theorem foldl_add {β : Type} (f : β → R) : ∀ (l : List β) (a : R),
    l.foldl (fun acc x => acc + f x) a = a + (l.map f).sum
  | [], a => by simp
  | x :: l, a => by rw [List.foldl_cons, foldl_add f l, List.map_cons, List.sum_cons, add_assoc]

omit [CharP R 2] in
/-- The term of one selector of a pattern is the sum of `refTerm` over its triples. -/
theorem pairEntries_sum (pts : Exec.Points R) (ctx : Context) (val : Ref → R)
    (hval : ∀ ρ, val ρ = refWeight pts ctx ρ) (h : Nat) (gs : List PackedPatternGroup) :
    ((pairEntries (h, gs)).map (refTerm ctx (entryWeight pts .variant))).sum =
      (selTable pts .variant).getD h 0 *
        runTotal (fun g : PackedPatternGroup => g.colBlock)
          (fun b => (ptsTables pts).scales.getD b 0)
          (fun g => val (Ref.ofCode g.ref) *
            sumPacked (fun c => ((ptsTables pts).ell g.colBlock).getD (c % 64) 0) g.count
              g.words 0) gs := by
  rw [runTotal_eq, ← List.sum_map_mul_left, pairEntries, Template.sum_map_flatMap]
  refine congrArg List.sum (List.map_congr_left fun g _ => ?_)
  simp only [Template.PackedPatternGroup.decode, List.map_map, Function.comp_def, refTerm_eq,
    columnWeights_block pts _ _ (Nat.mod_lt _ (by decide : 0 < 64)), sumPacked_eq, zero_add,
    hval, scales_getD, ← List.sum_map_mul_left]
  exact congrArg List.sum (List.map_congr_left fun c _ => by ring)

omit [CharP R 2] in
/-- A pattern's term is the sum of `refTerm` over its triples. -/
theorem patternSum_eq (pts : Exec.Points R) (ctx : Context) (val : Ref → R)
    (hval : ∀ ρ, val ρ = refWeight pts ctx ρ) (p : PackedPattern) :
    patternSum (ptsTables pts) (selTable pts .variant) val p =
      (((patternPairs [p]).flatMap pairEntries).map
        (refTerm ctx (entryWeight pts .variant))).sum := by
  simp only [patternPairs, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.flatMap_map,
    Template.sum_map_flatMap, pairEntries_sum pts ctx val hval, patternSum,
    foldl_add (fun h => (selTable pts .variant).getD h 0), zero_add, ← List.sum_map_mul_right]

/-! ## The weight -/

theorem laneRouter_eq (r : Router) : laneRouter r = r.toLane := by
  cases r <;> rfl

omit [CharP R 2] in
/-- For a router other than Variant, `routeSum` is the fixed part. -/
theorem routeSum_fixed (pts : Exec.Points R) (widths : Layout.ChunkWidths) (lowestAddress : Nat)
    {r : Router} (hr : r ≠ .variant) :
    routeSum (ptsTables pts) pts.x widths lowestAddress r =
      fixedSum (ptsTables pts) (highTable pts r) (selTable pts r) (Lookup.streams r.toLane) := by
  cases r
  · exact absurd rfl hr
  all_goals simp only [routeSum, highTable, selTable, laneRouter_eq]

/-- The sum over the canonical entries splits into the fixed toggles and the `Ref` toggles. -/
theorem sum_canonical (pts : Exec.Points R) (widths : Layout.ChunkWidths) (lowestAddress : Nat)
    (r : Router) :
    ((canonical ⟨widths, lowestAddress⟩ r.toLane).map (entryWeight pts r)).sum =
      fixedSum (ptsTables pts) (highTable pts r) (selTable pts r) (Lookup.streams r.toLane) +
        (((Template.toggles r.toLane).filterMap Toggle.ref?).map
          (refTerm ⟨widths, lowestAddress⟩ (entryWeight pts r))).sum := by
  have h2 : ∀ m : R, m + m = 0 := fun m => CharTwo.add_self_eq_zero m
  rw [canonical, sum_cancelPairs_mergeSort _ h2, ← Template.toggles_resolve, sum_flatMap_resolve,
    evalPacked_eq, Lookup.streams_eq, Template.sum_buildStreams _ h2]

omit [CharP R 2] in
/-- The Variant `routeSum` is the fixed part plus the pattern terms. -/
theorem routeSum_variant (pts : Exec.Points R) (widths : Layout.ChunkWidths) (lowestAddress : Nat) :
    routeSum (ptsTables pts) pts.x widths lowestAddress .variant =
      Lookup.patterns.foldl (fun acc p => acc + patternSum (ptsTables pts) (selTable pts .variant)
          (refValue ((ptsTables pts).low.getD 0 0 * (highTable pts .variant).getD 12 0)
            (ramValues (ptsTables pts) (highTable pts .variant) widths) lowestAddress) p)
        (fixedSum (ptsTables pts) (highTable pts .variant) (selTable pts .variant)
          (Lookup.streams Router.variant.toLane)) := by
  simp only [routeSum, highTable, selTable, laneRouter_eq]

/-- `routeSum` is the sum of `entryWeight` over the canonical entries. -/
theorem routeSum_eq (pts : Exec.Points R) (widths : Layout.ChunkWidths) (lowestAddress : Nat)
    (r : Router) :
    routeSum (ptsTables pts) pts.x widths lowestAddress r =
      ((canonical ⟨widths, lowestAddress⟩ r.toLane).map (entryWeight pts r)).sum := by
  have h2 : ∀ m : R, m + m = 0 := fun m => CharTwo.add_self_eq_zero m
  rw [sum_canonical]
  cases r with
  | variant =>
    rw [routeSum_variant, foldl_add]
    refine congrArg (_ + ·) ?_
    rw [show Router.variant.toLane = .variant from rfl, ← Template.sum_buildPatterns _ h2,
      ← Lookup.patterns_eq, patternPairs, List.flatMap_assoc, Template.sum_map_flatMap]
    refine congrArg List.sum (List.map_congr_left fun p _ => ?_)
    rw [patternSum_eq pts _ _ (refValue_eq pts widths lowestAddress)]
    simp only [patternPairs, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  | shift =>
    rw [filterMap_ref?_toggles (by decide), List.map_nil, List.sum_nil, add_zero,
      routeSum_fixed _ _ _ (by decide)]
  | memory =>
    rw [filterMap_ref?_toggles (by decide), List.map_nil, List.sum_nil, add_zero,
      routeSum_fixed _ _ _ (by decide)]
  | compare =>
    rw [filterMap_ref?_toggles (by decide), List.map_nil, List.sum_nil, add_zero,
      routeSum_fixed _ _ _ (by decide)]
  | branch =>
    rw [filterMap_ref?_toggles (by decide), List.map_nil, List.sum_nil, add_zero,
      routeSum_fixed _ _ _ (by decide)]

/-- **The route weight.** With $\theta^k$ as `powNat pts.θ k`, the evaluator's route weight of
router `r` is `Exec.routeWeight` over the canonical entries of the layout `widths` and lowest
address `lowestAddress`. -/
theorem weight_eq (pts : Exec.Points R) (widths : Layout.ChunkWidths) (lowestAddress : Nat)
    (r : Router) :
    weight (tables pts.x pts.ρ₁ pts.laneA pts.laneB (powNat pts.θ)) pts.x widths lowestAddress r =
      Exec.routeWeight pts r (canonical ⟨widths, lowestAddress⟩ r.toLane) := by
  rw [weight, Exec.routeWeight, Exec.entrySum_eq]
  exact congrArg (fun a => (idleSlots r).foldl (fun acc i => acc * (1 + pts.x.getD i 0)) a)
    (routeSum_eq pts widths lowestAddress r)

end BinaryJoltQed.Verifier.Stages.Router.Weights
