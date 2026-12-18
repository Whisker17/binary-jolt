import BinaryJoltQed.Protocol.Routes.Correct.Bounds

/-!
# Route correctness: from the dense router sum to the sum over toggles

The routed witness sums, for each router, the route tensor against the source and selector
tables over all source and selector indices. With the lane route tensor (`laneRoute`) and over
$\mathbb{F}_2$, this dense sum equals the sum over the router's toggles (`laneToggles`) in the
column, each toggle contributing its source value times its selector value
(`routedWitness_laneRoute`). The step uses the parity of `canonical`
(`ofBool_contains_cancelPairs_mergeSort`) and the injectivity of `Entry.code` on the toggles
(`laneToggles_code_injective`).
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Routes

open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode)

/-- A function on `Fin n`, extended by zero to all natural numbers. -/
def natExt {n : Nat} (f : Fin n → ZMod 2) (x : Nat) : ZMod 2 := if h : x < n then f ⟨x, h⟩ else 0

@[simp] theorem natExt_fin {n : Nat} (f : Fin n → ZMod 2) (x : Fin n) : natExt f x.val = f x := by
  simp [natExt]

theorem natExt_of_le {n : Nat} (f : Fin n → ZMod 2) {x : Nat} (hx : n ≤ x) : natExt f x = 0 := by
  simp [natExt, Nat.not_lt.mpr hx]

/-- Summing a function of the source and selector indices against the indicator of one entry
picks the entry's indices, when it lies in column `c` and in range. -/
theorem sum_indicator_entry {n m : Nat} (G : Nat → Nat → ZMod 2) (c : Nat) (a : Entry) :
    ∑ s : Fin n, ∑ h : Fin m, (if a = ⟨c, s.val, h.val⟩ then (1 : ZMod 2) else 0) * G s.val h.val =
      if a.column = c ∧ a.source < n ∧ a.selector < m then G a.source a.selector else 0 := by
  obtain ⟨ac, as, ah⟩ := a
  simp only [Entry.mk.injEq]
  by_cases hin : ac = c ∧ as < n ∧ ah < m
  · obtain ⟨rfl, hs, hh⟩ := hin
    rw [ite_eq_left ⟨rfl, hs, hh⟩]
    rw [Fintype.sum_eq_single ⟨as, hs⟩]
    · rw [Fintype.sum_eq_single ⟨ah, hh⟩]
      · simp
      · intro h hne
        have : ¬ ah = h.val := fun e => hne (Fin.ext e.symm)
        simp [this]
    · intro s hne
      have : ¬ as = s.val := fun e => hne (Fin.ext e.symm)
      simp [this]
  · rw [ite_eq_right hin]
    refine Finset.sum_eq_zero fun s _ => Finset.sum_eq_zero fun h _ => ?_
    have : ¬ (ac = c ∧ as = s.val ∧ ah = h.val) := by
      rintro ⟨h₁, h₂, h₃⟩
      exact hin ⟨h₁, h₂ ▸ s.isLt, h₃ ▸ h.isLt⟩
    simp [this]

/-- The dense sum over the source and selector indices against the multiplicities of a list of
entries is the sum over the list. -/
theorem sum_count_entries {n m : Nat} (G : Nat → Nat → ZMod 2) (c : Nat) :
    ∀ L : List Entry,
      ∑ s : Fin n, ∑ h : Fin m, (L.count ⟨c, s.val, h.val⟩ : ZMod 2) * G s.val h.val =
        (L.map fun e => if e.column = c ∧ e.source < n ∧ e.selector < m then
          G e.source e.selector else 0).sum
  | [] => by simp
  | a :: L => by
    rw [List.map_cons, List.sum_cons, ← sum_indicator_entry G c a, ← sum_count_entries G c L,
      ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun h _ => ?_
    rw [List.count_cons]
    by_cases ha : a = ⟨c, s.val, h.val⟩
    · simp [ha, add_mul, add_comm]
    · have : (a == ⟨c, s.val, h.val⟩) = false := by simpa using ha
      simp [ha, this]

/-- **Dense to sparse.** Over $\mathbb{F}_2$, the sum of the lane route tensor of router `r` in
column `c` against products of a source function and a selector function is the sum over the
router's toggles in column `c` of their products. Toggles outside the index ranges read zero
through `natExt`, and there are none (`laneToggles_inRange`). -/
theorem sum_laneRoute (widths : ChunkWidths) (lowestAddress : Nat) (r : LaneRouter) (c : Fin 448)
    (f : Fin (2 ^ r.sourceBits) → ZMod 2) (g : Fin (2 ^ r.selectBits) → ZMod 2) :
    ∑ s, ∑ h, Tables.ofBool (laneRoute widths lowestAddress r c s h) * (f s * g h) =
      ((laneToggles ⟨widths, lowestAddress⟩ r).map fun e =>
        if e.column = c.val then natExt f e.source * natExt g e.selector else 0).sum := by
  have hinj := laneToggles_code_injective ⟨widths, lowestAddress⟩ r
  have key := sum_count_entries (n := 2 ^ r.sourceBits) (m := 2 ^ r.selectBits)
    (fun x y => natExt f x * natExt g y) c.val (laneToggles ⟨widths, lowestAddress⟩ r)
  simp only [natExt_fin] at key
  simp only [laneRoute, canonical]
  simp only [ofBool_contains_cancelPairs_mergeSort _ hinj]
  rw [key]
  congr 1
  refine List.map_congr_left fun e _ => ?_
  by_cases hc : e.column = c.val
  · by_cases hs : e.source < 2 ^ r.sourceBits
    · by_cases hh : e.selector < 2 ^ r.selectBits
      · simp [hc, hs, hh]
      · simp [hc, hs, hh, natExt_of_le g (Nat.not_lt.mp hh)]
    · simp [hc, hs, natExt_of_le f (Nat.not_lt.mp hs)]
  · simp [hc]

/-- The source table of router `r` at cycle `j`, extended by zero to all source indices. -/
noncomputable def srcAt {T : Nat} (widths : ChunkWidths) (bits : Fin T → Fin 256 → ZMod 2)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (r : LaneRouter) (j : Fin T) :
    Nat → ZMod 2 :=
  natExt fun s => Tables.source widths bits pub r s j

/-- The selector table of router `r` at cycle `j`, extended by zero to all selector indices. -/
noncomputable def selAt {T : Nat} (widths : ChunkWidths) (bits : Fin T → Fin 256 → ZMod 2)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (r : LaneRouter) (j : Fin T) :
    Nat → ZMod 2 :=
  natExt fun h => Tables.select widths bits pub r h j

/-- The contribution of a list of toggles of router `r` to column `c` at cycle `j`: each toggle
in column `c` adds its source value times its selector value. -/
noncomputable def toggleSum {T : Nat} (widths : ChunkWidths) (bits : Fin T → Fin 256 → ZMod 2)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (r : LaneRouter) (j : Fin T)
    (L : List Entry) (c : Nat) : ZMod 2 :=
  (L.map fun e => if e.column = c then
    srcAt widths bits pub r j e.source * selAt widths bits pub r j e.selector else 0).sum

/-- **The routed witness as a sum over toggles.** Over $\mathbb{F}_2$, the routed witness at the
lane route tensor is the sum over routers of the contributions of their toggles, plus the
correction $[c=1]$. -/
theorem routedWitness_laneRoute {T : Nat} (widths : ChunkWidths)
    (bits : Fin T → Fin 256 → ZMod 2) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (lowestAddress : Nat) (c : Fin 448) (j : Fin T) :
    Tables.routedWitness widths bits pub (laneRoute widths lowestAddress) c j =
      (∑ r, toggleSum widths bits pub r j (laneToggles ⟨widths, lowestAddress⟩ r) c.val) +
        if c.val = Lane.controlResidualColumn then 1 else 0 := by
  simp only [Tables.routedWitness, toggleSum, srcAt, selAt,
    ← sum_laneRoute widths lowestAddress _ c, mul_assoc]

end BinaryJoltQed.Protocol.Routes
