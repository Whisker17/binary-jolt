import Batteries.Tactic.OpenPrivate
import Mathlib.Data.Nat.BinaryRec
import BinaryJoltQed.Verifier.Commitment.Whir.Merkle
import BinaryJoltQed.Verifier.Commitment.Whir.Bound

/-!
# Counting the siblings in a multiproof

The height of the join between successive leaves decreases by one at each layer until
their paths coalesce. Starting with the index just beyond the domain makes the first
height equal to the depth plus one.
-/

namespace BinaryJoltQed.Verifier.Whir

open private Layer.ordered Layer.source leaf_indices from BinaryJoltQed.Verifier.Commitment.Whir.Merkle

namespace Siblings

private def height (x y : Nat) := (x ^^^ y).log2 + 1

private theorem height_step {x y : Nat} (h : x / 2 ≠ y / 2) :
    height x y = height (x / 2) (y / 2) + 1 := by
  have ne : (x ^^^ y) >>> 1 ≠ 0 := by
    rw [Nat.shiftRight_eq_div_pow, show 2^1 = 2 by rfl, Nat.xor_div_two, ne_eq,
      Nat.xor_eq_zero_iff]
    exact h
  unfold height
  rw [Nat.log2_eq_succ_log2_shiftRight ne, Nat.shiftRight_eq_div_pow, show 2^1 = 2 by rfl,
    Nat.xor_div_two]

private theorem height_pair {x y : Nat} (h : x / 2 = y / 2) :
    height x y = 1 := by
  have he : (x ^^^ y) / 2 = 0 := by rw [Nat.xor_div_two, h, Nat.xor_self]
  unfold height
  generalize x ^^^ y = n at *
  have : n < 2 := by omega
  interval_cases n <;> rfl

private theorem height_first {d x : Nat} (hx : x < 2^d) : height (2^d) x = d + 1 := by
  induction d generalizing x with
  | zero => have : x = 0 := by omega
            subst x
            rfl
  | succ d ih =>
    rw [pow_succ] at hx ⊢
    rw [height_step (by omega), Nat.mul_div_cancel _ (by decide : 0 < 2), ih (by omega)]

private def joins : Nat → List Nat → Nat
  | _, [] => 0
  | x, y :: ys => height x y + joins y ys

private theorem layer {xs s ps t} (h : Layer xs s ps t)
    (order : (xs.map Prod.fst).Pairwise (· < ·)) {prev : Nat}
    (before : ∀ a ∈ xs.head?, prev / 2 ≠ a.1 / 2) :
    joins prev (xs.map Prod.fst) = joins (prev / 2) (ps.map Prod.fst) + xs.length ∧
      s.length + xs.length = t.length + 2 * ps.length := by
  induction h generalizing prev with
  | nil => simp [joins]
  | @pair i l r xs s ps t he tail ih =>
    obtain ⟨lower, sorted⟩ := List.pairwise_cons.mp (List.pairwise_cons.mp order).2
    have next : ∀ a ∈ xs.head?, (i+1) / 2 ≠ a.1 / 2 := by
      intro a ha
      have lt : i + 1 < a.1 := lower _ (List.mem_map.mpr ⟨a, List.mem_of_mem_head? ha, rfl⟩)
      omega
    obtain ⟨h1,h2⟩ := ih sorted next
    have eq : (i+1) / 2 = i / 2 := by omega
    rw [eq] at h1
    simp only [List.map_cons, joins, List.length_cons, height_step (before (i,l) rfl),
      height_pair eq.symm]
    omega
  | @left i l sib xs s ps t he alone tail ih =>
    obtain ⟨lower, sorted⟩ := List.pairwise_cons.mp order
    have next : ∀ a ∈ xs.head?, i / 2 ≠ a.1 / 2 := by
      intro a ha
      have lt : i < a.1 := lower _ (List.mem_map.mpr ⟨a, List.mem_of_mem_head? ha, rfl⟩)
      have := alone a ha
      omega
    obtain ⟨h1,h2⟩ := ih sorted next
    simp only [List.map_cons, joins, List.length_cons, height_step (before (i,l) rfl)]
    omega
  | @right i r sib xs s ps t ho tail ih =>
    obtain ⟨lower, sorted⟩ := List.pairwise_cons.mp order
    have next : ∀ a ∈ xs.head?, i / 2 ≠ a.1 / 2 := by
      intro a ha
      have lt : i < a.1 := lower _ (List.mem_map.mpr ⟨a, List.mem_of_mem_head? ha, rfl⟩)
      omega
    obtain ⟨h1,h2⟩ := ih sorted next
    simp only [List.map_cons, joins, List.length_cons, height_step (before (i,r) rfl)]
    omega

private theorem unused_le {xs s ps t} (h : Layer xs s ps t) : t.length ≤ s.length := by
  induction h <;> simp_all <;> omega

private theorem frontier {suite root d s row rows} (h : Frontier suite root d s (row :: rows))
    (ord : (row.map Prod.fst).Pairwise (· < ·))
    (bound : ∀ i ∈ row.map Prod.fst, i < 2^d) :
    s.length + 2 * row.length = joins (2^d) (row.map Prod.fst) + 1 ∧
      (row.length = 2^d → s.length = 0) := by
  induction d generalizing s row rows with
  | zero => cases h; simp [joins, height]
  | succ d ih =>
    cases h with
    | @step _ _ ps t _ _ step above =>
      let xs := row.map fun (i,b) => (i, suite.digest b)
      have same : xs.map Prod.fst = row.map Prod.fst := by simp [xs, Function.comp_def]
      have len : xs.length = row.length := by simp [xs]
      change Layer xs s ps t at step
      rw [← same] at ord bound ⊢
      rw [pow_succ] at bound ⊢
      have range : ∀ j ∈ ps.map Prod.fst, j < 2^d := by
        intro j hj
        obtain ⟨i, hi, rfl⟩ := Layer.source step j hj
        have := bound i hi
        omega
      have ordered := Layer.ordered step ord
      obtain ⟨aboveCount, full⟩ := ih above ordered range
      obtain ⟨h1, h2⟩ := layer step ord (prev := 2^d * 2) (by
        intro a ha
        have := bound a.1 (List.mem_map.mpr ⟨a, List.mem_of_mem_head? ha, rfl⟩)
        omega)
      rw [Nat.mul_div_cancel _ (by decide : 0 < 2)] at h1
      refine ⟨by omega, fun hfull => ?_⟩
      have nd : (ps.map Prod.fst).Nodup := ordered.imp fun h => Nat.ne_of_lt h
      have cap : ps.length ≤ 2^d := by
        have sub : ps.map Prod.fst ⊆ List.range (2^d) := fun j hj =>
          List.mem_range.mpr (range j hj)
        simpa using nd.length_le_of_subset sub
      have le := unused_le step
      have := full (by omega)
      omega

private def zeros : Nat → Nat → Nat
  | 0, _ => 0
  | d+1, x => zeros d (x/2) + (1 - x%2)

private theorem zeros_le (d x : Nat) : zeros d x ≤ d := by
  induction d generalizing x with
  | zero => exact le_rfl
  | succ d ih => rw [zeros]; have := ih (x/2); omega

private theorem enough {x y d : Nat} (xy : x < y) (hy : y < 2^d) :
    zeros d y + 2 ≤ zeros d x + height x y := by
  induction d generalizing x y with
  | zero => omega
  | succ d ih =>
    rw [pow_succ] at hy
    rw [zeros, zeros]
    by_cases he : x/2 = y/2
    · rw [height_pair he, he]
      omega
    · rw [height_step he]
      have := ih (x := x/2) (y := y/2) (by omega) (by omega)
      omega

private def step (d x : Nat) (state : Nat × Nat) :
    Option (ForInStep (Nat × Nat)) := do
  let (prev, count) := state
  guard (prev < x ∧ x < 2^d)
  guard (2 ≤ count + height prev x)
  pure (.yield (x, count + height prev x - 2))

private theorem scan {d x n : Nat} {xs : List Nat} (hn : zeros d x ≤ n)
    (ord : (x :: xs).Pairwise (· < ·)) (bound : ∀ y ∈ xs, y < 2^d) :
    ∃ r, forIn xs (x, n) (step d) = some r ∧ r.2 + 2 * xs.length = n + joins x xs := by
  induction xs generalizing x n with
  | nil => exact ⟨(x,n), rfl, by simp [joins]⟩
  | cons y ys ih =>
    obtain ⟨lt, sorted⟩ := List.pairwise_cons.mp ord
    have good := And.intro (lt y List.mem_cons_self) (bound y List.mem_cons_self)
    have := enough good.1 good.2
    have ok : 2 ≤ n + height x y := by omega
    obtain ⟨r, run, cost⟩ := ih (n := n + height x y - 2) (by omega) sorted
      (fun a ha => bound a (List.mem_cons_of_mem _ ha))
    refine ⟨r, ?_, ?_⟩
    · rw [List.forIn_cons]
      simp only [step, guard, good, ok, ite_true, pure_bind]
      exact run
    · rw [List.length_cons, joins]
      omega

private theorem count {ps : Array Nat} {d : Nat} (hn : 0 < ps.size)
    (ord : ps.toList.Pairwise (· < ·)) (bound : ∀ i ∈ ps, i < 2^d) :
    ∃ n, siblingCount d ps = some n ∧ n + 2 * ps.size = joins (2^d) ps.toList + 1 := by
  have list : (ps.toSubarray 1).toList = ps.toList.drop 1 := by
    rw [Subarray.toList_eq_drop_take]
    simp [Array.start_toSubarray, Array.stop_toSubarray,
      Nat.min_eq_left (show 1 ≤ ps.size from hn), List.take_of_length_le]
  have first := bound ps[0] (Array.getElem_mem hn)
  have eq : ps.toList = ps[0] :: ps.toList.drop 1 := by
    conv => lhs; rw [← List.take_append_drop 1 ps.toList, List.take_one]
    simp [List.head?_eq_getElem?, Array.getElem?_eq_getElem hn]
  rw [eq] at ord
  obtain ⟨r, run, cost⟩ := scan (zeros_le d ps[0]) ord (by
    intro y hy
    exact bound y (by simpa using List.mem_of_mem_drop hy))
  refine ⟨r.2, ?_, ?_⟩
  · unfold siblingCount
    rw [Array.getElem?_eq_getElem hn]
    apply Option.bind_eq_some_iff.mpr
    refine ⟨ps[0], rfl, ?_⟩
    simp only [guard, first, ite_true, pure_bind, Subarray.forIn_eq_forIn_toList, list]
    exact Option.bind_eq_some_iff.mpr ⟨r, run, rfl⟩
  · rw [eq, joins, height_first first]
    rw [List.length_drop, Array.length_toList] at cost
    omega

/-- Every valid list of positions determines a sibling count. -/
theorem exists_count {ps : Array Nat} {d : Nat} (hn : 0 < ps.size)
    (ord : ps.toList.Pairwise (· < ·)) (bound : ∀ i ∈ ps, i < 2^d) :
    ∃ n, siblingCount d ps = some n := by
  obtain ⟨n, he, _⟩ := count hn ord bound
  exact ⟨n, he⟩

/-- The sibling count equals the number of digests used by the climb. A full tree needs none. -/
theorem digests {suite root d w ps ls ds} (op : Opens suite root d w ps ls ds) :
    siblingCount d ps = some ds.size ∧ (ps.size = 2^d → ds = #[]) := by
  obtain ⟨rows, h⟩ := op.frontier
  have hf := frontier h (by rw [leaf_indices]; exact op.ascending) (by
    rw [leaf_indices]
    simpa using op.bounded)
  rw [leaf_indices, show (leafInputs ps ls).length = ps.size by simp [leafInputs],
    Array.length_toList] at hf
  obtain ⟨n, he, hn⟩ := count op.nonempty op.ascending op.bounded
  refine ⟨by rw [he, show n = ds.size by omega], fun h => ?_⟩
  simpa using hf.2 h

end Siblings

end BinaryJoltQed.Verifier.Whir
