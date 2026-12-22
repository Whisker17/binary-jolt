import BinaryJoltQed.Spec.Proofs.Allocation
import BinaryJoltQed.Spec.Proofs.SharedPlan

/-!
# Segment area and resource bounds

The area bound covers the advice, pointer and straddle segments within the available
sheets.
-/

namespace BinaryJoltQed.Spec.Packing

open Protocol Verifier

/-- Total number of cells represented by a list of segment exponents. -/
def area (xs : List ℕ) : ℕ := (xs.map (2 ^ ·)).sum

/-- Appending segments adds their areas. -/
theorem areaAppend (xs ys : List ℕ) : area (xs ++ ys) = area xs + area ys := by
  simp [area]

/-- Increasing every segment exponent by k scales the total area by its dyadic weight. -/
private theorem scale (xs : List ℕ) (k : ℕ) : area (xs.map (k + ·)) = 2 ^ k * area xs := by
  induction xs with
  | nil => simp [area]
  | cons x xs ih =>
    simp only [area, List.map_cons, List.sum_cons, pow_add, Nat.mul_add] at ih ⊢
    rw [ih]

/-- One span per set bit uses at most 29 entries for a canonical rank count. -/
private theorem spans {n : ℕ} (bound : n ≤ 2 ^ 28) : (dyadicSpans n).length ≤ 29 := by
  rw [dyadicSpans, List.length_reverse]
  refine (List.length_filter_le ..).trans ?_
  rw [List.length_range, Nat.size_le]
  omega

/-- Each straddle prefix uses at most 512 cells per reserved record. Each of its at most 100
segments contributes at most 29 rank-span pieces for a capacity within $2^{28}$.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces` -/
private theorem familyCost {t a : ℕ} (ht : t ≤ 28) (ha : a ≤ 31)
    (family : StraddleFamily) (capacity : ℕ) (fits : capacity ≤ 2 ^ t) :
    area (straddleSegments t a family capacity) ≤ 512 * 2 ^ t ∧
      (straddleSegments t a family capacity).length ≤ 2900 := by
  have digits : ∀ i : Fin 32, area (digitSegments 0 i.val) ≤ 120 ∧
      (digitSegments 0 i.val).length ≤ 31 := by decide +kernel
  have cycle := digits ⟨t, by omega⟩
  have ram := digits ⟨a, by omega⟩
  dsimp only at cycle ram
  have flags : family.port.flagCount ≤ 30 := by cases family <;> decide +kernel
  have flagArea (n : ℕ) : area (List.replicate n 0) = n := by simp [area]
  have cons (k : ℕ) (xs : List ℕ) : area (k :: xs) = 2 ^ k + area xs := rfl
  have offsets : area (straddleOffsets t a family) ≤ 512 ∧
      (straddleOffsets t a family).length ≤ 100 := by
    cases family <;> simp only [straddleOffsets, areaAppend, cons, flagArea,
      List.length_append, List.length_cons, List.length_replicate] <;> omega
  have pieces (xs : List ℕ) :
      area (xs.flatMap fun k => (dyadicSpans capacity).map (· + k)) = area xs * capacity := by
    induction xs with
    | nil => simp [area]
    | cons k xs ih =>
      have shift : (dyadicSpans capacity).map (· + k) = (dyadicSpans capacity).map (k + ·) := by
        simp only [Nat.add_comm]
      rw [List.flatMap_cons, areaAppend, ih, shift, scale, cons, Nat.add_mul,
        show area (dyadicSpans capacity) = capacity from dyadicSum _]
  rw [straddleSegments, pieces, flatLength _ _ (fun _ => List.length_map _)]
  exact ⟨Nat.mul_le_mul offsets.1 fits, Nat.mul_le_mul offsets.2
    (spans (fits.trans (Nat.pow_le_pow_right (by decide) ht)))⟩

/-- For placement only the trace and RAM dimensions, ranks and family capacities matter. -/
structure Limits {cfg t} (h : Header cfg t) : Prop where
  trace : 1 ≤ t ∧ t ≤ 28
  ram : 5 ≤ h.logKRam.toNat ∧ h.logKRam.toNat ≤ 31
  family : ∀ f, h.familySlots f ≤ 2 ^ t

/-- The integer placement uses an allowed pointer and reserves at most one rank and one upper
slot per cycle. -/
structure Small (t : ℕ) (l : IntegerPlacement) : Prop where
  chunks : l.pointerChunks ≤ 12
  cells : pointerCells t l.pointerChunks ≤ 512
  ranks : l.ranks ≤ 2 ^ t
  stride : l.adviceWidth ≤ 6
  upper : ∀ p ∈ l.upper, p.1 ≤ 2 ^ t ∧ p.2 = 5

/-- The frontier is nonempty and every member meets the pointer caps. -/
theorem frontierFacts {t : ℕ} (ht : 1 ≤ t ∧ t ≤ 28) :
    pointerFrontier t ≠ [] ∧ ∀ d ∈ pointerFrontier t, d ≤ 12 ∧ pointerCells t d ≤ 512 := by
  have table : ∀ i : Fin 28, pointerFrontier (i.val + 1) ≠ [] := by decide +kernel
  refine ⟨by simpa [Nat.sub_add_cancel ht.1] using table ⟨t - 1, by omega⟩, ?_⟩
  intro d hd
  obtain ⟨mem, valid⟩ := List.mem_filter.mp (List.mem_filter.mp (List.mem_reverse.mp hd)).1
  obtain ⟨_, _, rfl⟩ := List.mem_range'.mp mem
  simp only [Bool.and_eq_true, decide_eq_true_eq] at valid
  exact ⟨by omega, valid.2⟩

/-- Rounding the ranks up to a power of two preserves the trace bound. -/
theorem Small.pad {t : ℕ} {l : IntegerPlacement} (ok : Small t l) :
    Small t {l with ranks := 2 ^ Nat.clog 2 l.ranks} :=
  ⟨ok.chunks, ok.cells, Nat.pow_le_pow_right (by decide) (Nat.clog_le_of_le_pow ok.ranks),
    ok.stride, ok.upper⟩

variable {cfg t} {h : Header cfg t}

/-- Reserved capacities within $2^t$ give a small advice layout. Its ranks count the reserved
capacities, not the header's active counts. Any upper segment reserves fewer slots. -/
theorem adviceFits (trace : 1 ≤ t ∧ t ≤ 28) {capacities : Fin mClassCount → ℕ}
    (total : ∑ i, capacities i ≤ 2 ^ t) (interleave : Bool) {d : ℕ}
    (hd : d ∈ pointerFrontier t) : Small t (adviceLayout capacities interleave d) := by
  obtain ⟨chunks, cells⟩ := (frontierFacts trace).2 d hd
  refine ⟨chunks, cells, total, ?_, ?_⟩
  · simp only [adviceLayout]; split <;> decide
  · unfold adviceLayout
    extract_lets live wide mixed inWord
    change live ≤ 2 ^ t at total
    have upper (n m : ℕ) (inter : Bool) (hm : m ≤ 2 ^ t) :
        ∀ p ∈ (if decide (0 < n ∧ n < m) && !inter then some (n, 5) else none),
          p.1 ≤ 2 ^ t ∧ p.2 = 5 := by
      simp only [Bool.and_eq_true, decide_eq_true_eq]
      split
      · intro p hp
        cases Option.some.inj hp
        exact ⟨by omega, rfl⟩
      · simp
    clear_value inWord wide live
    dsimp only [mixed]
    exact upper wide live inWord total

/-- `adviceFits` at the trace bounds of the header limits. -/
theorem adviceSmall (limits : Limits h) {capacities : Fin mClassCount → ℕ}
    (total : ∑ i, capacities i ≤ 2 ^ t) (interleave : Bool) {d : ℕ}
    (hd : d ∈ pointerFrontier t) : Small t (adviceLayout capacities interleave d) :=
  adviceFits limits.trace total interleave hd

/-- The advice and pointer rectangles are products of dyadic partitions. -/
theorem integerCost {l : IntegerPlacement} (ht : t ≤ 28) (ok : Small t l) :
    area (integerSegments t l) ≤ 672 * 2 ^ t ∧ (integerSegments t l).length ≤ 1000 := by
  have rankArea (k : ℕ) : area ((dyadicSpans l.ranks).map (k + ·)) = 2 ^ k * l.ranks := by
    rw [scale]; unfold area; rw [dyadicSum]
  have pointerArea (xs : List ℕ) :
      area (xs.flatMap fun k => (dyadicSpans l.ranks).map (k + ·)) = area xs * l.ranks := by
    induction xs with
    | nil => simp [area]
    | cons k xs ih =>
      rw [List.flatMap_cons, areaAppend, ih, rankArea]
      change _ = (2 ^ k + area xs) * _
      rw [Nat.add_mul]
  have rankLength := spans (ok.ranks.trans (Nat.pow_le_pow_right (by decide) ht))
  have pointerLength := spans (ok.cells.trans (by decide))
  have count := sumLimit (dyadicSpans (pointerCells t l.pointerChunks))
    (fun k => ((dyadicSpans l.ranks).map (k + ·)).length) (k := 29)
    (fun _ _ => by rw [List.length_map]; exact rankLength)
  simp only [List.length_map] at count
  let stride := l.adviceWidth + if l.inWord then 1 else 0
  have strideLe : stride ≤ 7 := by unfold stride; have := ok.stride; split <;> omega
  have lower : area ((dyadicSpans l.ranks).map (· + stride)) ≤ 128 * 2 ^ t := by
    simp only [Nat.add_comm _ stride, rankArea]
    exact Nat.mul_le_mul (Nat.pow_le_pow_right (by decide) strideLe) ok.ranks
  have upper : area l.upperSegments ≤ 32 * 2 ^ t ∧ l.upperSegments.length ≤ 29 := by
    unfold IntegerPlacement.upperSegments
    rcases hu : l.upper with _ | ⟨slots, width⟩
    · exact ⟨Nat.zero_le _, Nat.zero_le _⟩
    · obtain ⟨hp, hw⟩ := ok.upper _ hu
      dsimp only at hp hw
      subst hw
      simp only [Option.toList_some, List.flatMap_singleton, List.length_map]
      refine ⟨?_, spans (hp.trans (Nat.pow_le_pow_right (by decide) ht))⟩
      have shift : (dyadicSpans slots).map (· + 5) = (dyadicSpans slots).map (5 + ·) := by
        simp only [Nat.add_comm]
      rw [shift, scale]
      unfold area
      rw [dyadicSum]
      exact Nat.mul_le_mul_left _ hp
  have ptr := Nat.mul_le_mul ok.cells ok.ranks
  rw [integerSegments, IntegerPlacement.adviceSegments]
  simp only [areaAppend, pointerArea, List.length_append, List.length_map, List.length_flatMap]
  have a : area (dyadicSpans (pointerCells t l.pointerChunks)) = pointerCells t l.pointerChunks :=
    dyadicSum _
  rw [a]
  dsimp only [stride] at lower
  omega

/-- The segment budget leaves room for all requests in the last eight sheets. -/
theorem segmentBudget (limits : Limits h) (p : Placement) (small : ∀ l ∈ p.integer, Small t l) :
    area (p.segments h) ≤ 2048 * 2 ^ t ∧ (p.segments h).length ≤ 2 ^ 16 := by
  have family (f : StraddleFamily) :
      area (h.straddlePrefix f) ≤ 512 * 2 ^ t ∧ (h.straddlePrefix f).length ≤ 2900 := by
    exact familyCost limits.trace.2 limits.ram.2 f _ (limits.family f)
  have load := family .load
  have store := family .store
  simp only [Placement.segments, StraddleFamily.all, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, areaAppend, List.length_append]
  cases eq : p.integer with
  | none => simp [area] at *; omega
  | some l =>
    have cost := integerCost limits.trace.2 (small l eq)
    simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    omega

end BinaryJoltQed.Spec.Packing
