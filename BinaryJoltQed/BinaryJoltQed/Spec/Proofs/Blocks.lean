import BinaryJoltQed.Spec.Statements.Machine

/-!
# Dyadic spans and pointer reconstruction

The dyadic spans partition a list in order. The indicators of a pointer digit decode to
its value times its place value, with zero encoded by an empty set of true indicators.
-/

namespace BinaryJoltQed.Spec

open Protocol

/-- Discard the low bits below a given boundary. -/
def boundary (n k : ℕ) := n / 2 ^ k * 2 ^ k

/-- Removing one fewer bit advances by its place value exactly when that bit is set. -/
private theorem boundaryStep (n k : ℕ) :
    boundary n k = boundary n (k + 1) + if n.testBit k then 2 ^ k else 0 := by
  unfold boundary
  rw [pow_succ, ← Nat.div_div_eq_div_mul, Nat.testBit_eq_decide_div_mod_eq,
    mul_comm (2 ^ k) 2, ← Nat.mul_assoc]
  simp only [decide_eq_true_eq]
  generalize n / 2 ^ k = m
  split
  · conv_lhs => rw [show m = m / 2 * 2 + 1 by omega, add_mul, one_mul]
  · rw [add_zero, show m / 2 * 2 = m by omega]

/-- The set bits below a boundary cover precisely the suffix after that boundary. -/
private theorem spanSuffix {α : Type} (items : List α) (k : ℕ) :
    (((List.range k).filter items.length.testBit).reverse.flatMap fun e =>
      (items.drop (boundary items.length (e + 1))).take (2 ^ e)) =
        items.drop (boundary items.length k) := by
  induction k with
  | zero => simp [boundary]
  | succ k ih =>
    rw [List.range_succ, List.filter_append, List.reverse_append, List.flatMap_append, ih,
      boundaryStep items.length k]
    cases bit : items.length.testBit k
    · simp [bit]
    · simp only [List.filter_cons, bit, ↓reduceIte, List.filter_nil, List.reverse_singleton,
        List.flatMap_cons, List.flatMap_nil, List.append_nil, ← List.drop_drop,
        List.take_append_drop]

/-- Concatenating all dyadic blocks recovers the original list. -/
theorem flattenSpans {α : Type} (items : List α) : (recordSpans items).flatten = items := by
  have h := spanSuffix items (Nat.size items.length)
  rw [boundary, Nat.div_eq_of_lt (Nat.lt_size_self _), zero_mul, List.drop_zero] at h
  exact h

/-- Each set bit names a full block within the original range. -/
private theorem spanEnd {n k : ℕ} (hk : k ∈ dyadicSpans n) :
    boundary n (k + 1) + 2 ^ k ≤ n := by
  have bit := (List.mem_filter.mp (List.mem_reverse.mp hk)).2
  have h := boundaryStep n k
  rw [ite_eq_left bit] at h
  rw [← h]
  exact Nat.div_mul_le_self _ _

/-- Consecutive offsets within the dyadic tiles enumerate all local indices. -/
theorem spanIndices (n : ℕ) :
    (dyadicSpans n).flatMap (fun k => (List.range (2 ^ k)).map
      (fun i => boundary n (k + 1) + i)) = List.range n := by
  rw [← flattenSpans (List.range n)]
  unfold recordSpans
  rw [List.length_range, ← List.flatMap_def]
  apply List.flatMap_congr
  intro k hk
  have endBound := spanEnd hk
  change _ = ((List.range n).drop (boundary n (k + 1))).take (2 ^ k)
  apply List.ext_getElem
  · simp only [List.length_map, List.length_range, List.length_take, List.length_drop]
    omega
  · intro i h₁ h₂
    simp

/-- A width of w has all w lower bits set in its indicator count. -/
theorem indicatorSpans (width : ℕ) :
    dyadicSpans (Layout.indicators width) = (List.range width).reverse := by
  have size : Nat.size (2 ^ width - 1) = width := by
    apply le_antisymm (Nat.size_le.mpr (by have := Nat.two_pow_pos width; omega))
    cases width with
    | zero => exact Nat.zero_le _
    | succ k =>
      apply Nat.lt_size.mpr
      rw [pow_succ]; have := Nat.two_pow_pos k; omega
  unfold dyadicSpans Layout.indicators
  rw [size, List.filter_eq_self.mpr]
  intro i hi
  rw [Nat.testBit_two_pow_sub_one]
  exact decide_eq_true (List.mem_range.mp hi)

/-- The bonuses for the first remainder digits sum to the remainder. -/
private theorem countInitial (n r : ℕ) :
    ((List.range n).map fun i => if i < r then 1 else 0).sum = min n r := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih, List.map_singleton, List.sum_singleton]
    split <;> omega

/-- Balanced digit widths add up to the requested bit count. -/
theorem balancedSum (bits chunks : ℕ) (positive : 0 < chunks) :
    (Layout.balancedWidths bits chunks).sum = bits := by
  unfold Layout.balancedWidths
  rw [List.sum_map_add, List.map_const', List.sum_replicate_nat, List.length_range,
    countInitial, min_eq_right (Nat.mod_lt _ positive).le, Nat.add_comm, Nat.mod_add_div]

/-- The straddle pointer uses enough chunks even for a partial final digit. -/
theorem straddleSum (bits : ℕ) : (straddleWidths bits).sum = bits := by
  cases bits with
  | zero => rfl
  | succ n => exact balancedSum _ _ (by omega)

/-- All nonzero alternatives of a digit at a given bit offset. -/
def digitChoices (shift width : ℕ) : List PointerIndicator :=
  (List.range (Layout.indicators width)).map fun i => ⟨shift, width, i + 1⟩

/-- Reading one digit reconstructs its contribution to the pointer. -/
private theorem oneDigit (shift width pointer : ℕ) :
    (match (digitChoices shift width).find? (fun d => d.bit pointer) with
      | none => 0
      | some d => d.value * 2 ^ d.shift) = pointer / 2 ^ shift % 2 ^ width * 2 ^ shift := by
  cases h : (digitChoices shift width).find? (fun d => d.bit pointer) with
  | none =>
    have bound := Nat.mod_lt (pointer / 2 ^ shift) (Nat.two_pow_pos width)
    by_cases hz : pointer / 2 ^ shift % 2 ^ width = 0
    · simp [hz]
    · let i := pointer / 2 ^ shift % 2 ^ width - 1
      have hi : i < Layout.indicators width := by unfold i Layout.indicators; omega
      exact False.elim ((List.find?_eq_none.mp h _ (List.mem_map.mpr
        ⟨i, List.mem_range.mpr hi, rfl⟩)) (decide_eq_true (by dsimp [i]; omega)))
  | some d =>
    have hit := List.find?_some h
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp (List.mem_of_find?_eq_some h)
    simp only [PointerIndicator.bit, decide_eq_true_eq] at hit
    rw [hit]

/-- Reading all digits from a shifted origin telescopes between the two boundaries. -/
private theorem digitSum (widths : List ℕ) (pointer shift : ℕ) :
    (widths.zipIdx.map fun wi =>
      let s := shift + (widths.take wi.2).sum
      pointer / 2 ^ s % 2 ^ wi.1 * 2 ^ s).sum + boundary pointer (shift + widths.sum) =
        boundary pointer shift := by
  induction widths generalizing shift with
  | nil => simp
  | cons w ws ih =>
    simp only [List.zipIdx_cons, List.zipIdx_succ, List.map_cons, List.map_map,
      Function.comp_def, List.take_zero, List.sum_nil, List.sum_cons, Nat.add_zero,
      List.take_succ_cons, ← Nat.add_assoc]
    rw [Nat.add_assoc, ih]
    unfold boundary
    rw [pow_add, ← Nat.div_div_eq_div_mul, mul_comm (2 ^ shift) (2 ^ w),
      ← Nat.mul_assoc, ← Nat.add_mul, Nat.add_comm (_ % _), Nat.div_add_mod']

/-- Reading the written nonzero indicators recovers any representable pointer. -/
theorem readDigits (widths : List ℕ) (read : PointerIndicator → Bool) (p : ℕ)
    (bound : p < 2 ^ widths.sum)
    (written : ∀ d ∈ (pointerIndicators widths).flatten, read d = d.bit p) :
    readPointer widths read = p := by
  have digits : ∀ ds ∈ pointerIndicators widths, ds.find? read = ds.find? (fun d => d.bit p) :=
    fun ds hds => List.find?_congr (fun d hd => written d (List.mem_flatten.mpr ⟨ds, hds, hd⟩))
  unfold readPointer
  have h := digitSum widths p 0
  simp only [boundary, Nat.zero_add, Nat.div_eq_of_lt bound, zero_mul, Nat.add_zero,
    pow_zero, Nat.div_one, Nat.mul_one] at h
  refine Eq.trans ?_ h
  congr 1
  unfold pointerIndicators
  rw [List.map_map]
  apply List.map_congr_left
  rintro ⟨w, i⟩ hi
  have hd := digits _ (List.mem_map.mpr ⟨(w, i), hi, rfl⟩)
  simp only [Function.comp_apply]
  rw [hd]
  exact oneDigit _ _ _

/-- Each block may use at most the cells of its corresponding segment. -/
abbrev FitsBlocks {α : Type} (blocks : List (List α)) (sizes : List ℕ) :=
  List.Forall₂ (fun block size => block.length ≤ 2 ^ size) blocks sizes

variable {α β γ : Type}

/-- Concatenating two consecutive sequences preserves their componentwise bounds. -/
theorem fitsAppend {xs ys : List (List α)} {a b : List ℕ}
    (left : FitsBlocks xs a) (right : FitsBlocks ys b) : FitsBlocks (xs ++ ys) (a ++ b) := by
  induction left with
  | nil => exact right
  | cons h _ ih => exact .cons h ih

/-- Concatenate the blocks contributed by each member of a list. -/
theorem fitsFlatMap (l : List α) {f : α → List (List β)} {g : α → List ℕ}
    (each : ∀ x ∈ l, FitsBlocks (f x) (g x)) : FitsBlocks (l.flatMap f) (l.flatMap g) := by
  induction l with
  | nil => exact .nil
  | cons x xs ih =>
    exact fitsAppend (each x List.mem_cons_self) (ih (fun y hy => each y (List.mem_cons_of_mem _ hy)))

/-- Bound a list of equally sized sublists by their common length. -/
theorem flatLength (l : List α) (f : α → List β) {n : ℕ}
    (len : ∀ x, (f x).length = n) : (l.flatMap f).length = l.length * n := by
  simp only [List.length_flatMap, len, List.map_const', List.sum_replicate_nat]

/-- Bound mapped blocks and their corresponding sizes in lockstep. -/
theorem fitsMap (l : List α) {f : α → List β} {g : α → ℕ}
    (each : ∀ x ∈ l, (f x).length ≤ 2 ^ g x) : FitsBlocks (l.map f) (l.map g) := by
  induction l with
  | nil => exact .nil
  | cons x xs ih =>
    exact .cons (each x List.mem_cons_self) (ih (fun y hy => each y (List.mem_cons_of_mem _ hy)))

/-- Bound each output block by the power of two used to cut its input span. -/
theorem fitsSpans (items : List α) (f : List α → List β) (size : ℕ → ℕ)
    (each : ∀ span k, span.length ≤ 2 ^ k → (f span).length ≤ 2 ^ size k) :
    FitsBlocks ((recordSpans items).map f) ((dyadicSpans items.length).map size) := by
  unfold recordSpans
  rw [List.map_map]
  apply fitsMap
  exact fun k _ => each _ _ (List.length_take_le ..)

/-- The number of indicator cells is the sum of the numbers of nonzero alternatives. -/
theorem indicatorLength (widths : List ℕ) :
    (pointerIndicators widths).flatten.length = (widths.map Layout.indicators).sum := by
  unfold pointerIndicators
  rw [List.length_flatten, List.map_map]
  simp only [Function.comp_def, List.length_map, List.length_range]
  conv_rhs => rw [← List.zipIdx_map_fst 0 widths, List.map_map]
  rfl

end BinaryJoltQed.Spec
