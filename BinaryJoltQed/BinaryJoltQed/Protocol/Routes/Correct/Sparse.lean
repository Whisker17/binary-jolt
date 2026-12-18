import BinaryJoltQed.Protocol.Routes.Correct.Bounds

/-!
# Route correctness: the dense route sum as a sum over the entries

The route weight sums the lane route tensor of a router against a column weight, a source weight
and a selector weight over every column, source index and selector index. Over any commutative
ring this dense sum is the sum over `canonical` of the product of the three weights at the entry
(`sum_laneRoute_canonical`), each weight extended by zero past its range (`extend`). The step uses
only that `canonical` has no duplicates (`canonical_nodup`, from `cancelPairs_mergeSort` and
`laneToggles_code_injective`). An entry out of range would read zero on both sides, so the
bounds of `laneToggles_inRange` are not needed here.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Routes

open Layout (ChunkWidths)
open Tables (LaneRouter)

variable {R : Type*} [CommRing R]

/-- A function on `Fin n`, extended by zero to all natural numbers. -/
def extend {n : Nat} (f : Fin n → R) (x : Nat) : R := if h : x < n then f ⟨x, h⟩ else 0

/-- Summing a function on `Fin n` against the indicator of `a` reads it at `a`. -/
theorem sum_ite_val_eq {n : Nat} (f : Fin n → R) (a : Nat) :
    ∑ i : Fin n, (if a = i.val then f i else 0) = extend f a := by
  unfold extend
  split
  · rename_i ha
    rw [Fintype.sum_eq_single ⟨a, ha⟩ fun i hi =>
      ite_eq_right_iff.mpr fun (e : a = i.val) => absurd (Fin.ext e.symm) hi]
    simp
  · rename_i ha
    exact Finset.sum_eq_zero fun i _ =>
      ite_eq_right_iff.mpr fun (e : a = i.val) => absurd (e ▸ i.isLt) ha

/-- The dense sum against the indicator of one entry is the product of the three weights at the
entry. -/
theorem sum_indicator_weights {n m : Nat} (w : Fin 448 → R) (f : Fin n → R) (g : Fin m → R)
    (a : Entry) :
    ∑ c : Fin 448, ∑ s : Fin n, ∑ h : Fin m,
        (if a = ⟨c.val, s.val, h.val⟩ then (1 : R) else 0) * w c * f s * g h =
      extend w a.column * extend f a.source * extend g a.selector := by
  have split (c : Fin 448) (s : Fin n) (h : Fin m) :
      (if a = ⟨c.val, s.val, h.val⟩ then (1 : R) else 0) * w c * f s * g h =
        (if a.column = c.val then w c else 0) * (if a.source = s.val then f s else 0) *
          (if a.selector = h.val then g h else 0) := by
    obtain ⟨ac, as, ah⟩ := a
    simp only [Entry.mk.injEq]
    by_cases hc : ac = c.val <;> by_cases hs : as = s.val <;> by_cases hh : ah = h.val <;>
      simp [hc, hs, hh]
  simp only [split, ← Finset.mul_sum, ← Finset.sum_mul, sum_ite_val_eq]

/-- The dense sum against the multiplicities of a list of entries is the sum over the list of
the products of the weights. -/
theorem sum_count_weights {n m : Nat} (w : Fin 448 → R) (f : Fin n → R) (g : Fin m → R) :
    ∀ L : List Entry,
      ∑ c : Fin 448, ∑ s : Fin n, ∑ h : Fin m,
          (L.count ⟨c.val, s.val, h.val⟩ : R) * w c * f s * g h =
        (L.map fun e => extend w e.column * extend f e.source * extend g e.selector).sum
  | [] => by simp
  | a :: L => by
    rw [List.map_cons, List.sum_cons, ← sum_indicator_weights w f g a, ← sum_count_weights w f g L,
      ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun h _ => ?_
    rw [List.count_cons]
    by_cases ha : a = ⟨c.val, s.val, h.val⟩
    · simp [ha, add_mul, add_comm]
    · have : (a == ⟨c.val, s.val, h.val⟩) = false := by simpa using ha
      simp [ha, this]

/-- The canonical entries of a router have no duplicates. -/
theorem canonical_nodup (ctx : Context) (r : LaneRouter) : (canonical ctx r).Nodup :=
  (cancelPairs_mergeSort _ (laneToggles_code_injective ctx r)).1

/-- **Dense to sparse, at any weights.** Over any commutative ring, the sum of the lane route
tensor of router `r` against a column weight `w`, a source weight `f` and a selector weight `g`
is the sum over the canonical entries of `w`, `f` and `g` at the entry. -/
theorem sum_laneRoute_canonical (widths : ChunkWidths) (lowestAddress : Nat) (r : LaneRouter)
    (w : Fin 448 → R) (f : Fin (2 ^ r.sourceBits) → R) (g : Fin (2 ^ r.selectBits) → R) :
    ∑ c, ∑ s, ∑ h, Tables.ofBool (laneRoute widths lowestAddress r c s h) * w c * f s * g h =
      ((canonical ⟨widths, lowestAddress⟩ r).map fun e =>
        extend w e.column * extend f e.source * extend g e.selector).sum := by
  rw [← sum_count_weights]
  have hnd := List.nodup_iff_count_le_one.mp (canonical_nodup ⟨widths, lowestAddress⟩ r)
  refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun s _ =>
    Finset.sum_congr rfl fun h _ => ?_
  congr 3
  have := hnd ⟨c.val, s.val, h.val⟩
  simp only [laneRoute, Tables.ofBool]
  by_cases hm : (⟨c.val, s.val, h.val⟩ : Entry) ∈ canonical ⟨widths, lowestAddress⟩ r
  · have h1 : (canonical ⟨widths, lowestAddress⟩ r).count ⟨c.val, s.val, h.val⟩ = 1 := by
      have := List.count_pos_iff.mpr hm
      omega
    simp [hm, h1]
  · simp [hm, List.count_eq_zero.mpr hm]

end BinaryJoltQed.Protocol.Routes
