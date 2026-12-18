import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry
import Mathlib.Data.Nat.Bitwise

/-!
# Minimum bit count when each range of M records for one opcode has its own slots (P1)

The primary layout (P1) assigns separate slots to each range of records of one opcode.
Without widening, it splits each width into powers of two and stores exactly the logical
bits of the declared capacities. Widening a class rounds its width up to a power of two.
The default mask adds at most the spare bits below the next power of two. It therefore
preserves the minimum exponent of the bit vector.

## Main results

* `minimal_area` identifies the logical size, its lower bound and the default mask's exponent.
-/

namespace BinaryJoltQed.Piop.Integer.Records.Admission

open private dyadic_ranges from BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry

/-- The dyadic pieces of a dimension have exactly its total length.
`crates/binary-jolt-arith/src/family/capacity.rs::ranges` -/
private theorem lengths (n : ℕ) :
    ((dyadicRanges n).map fun p => (2 : ℕ) ^ p.2).sum = n := by
  have h := congrArg List.length (dyadic_ranges n)
  simpa only [List.length_flatMap, List.length_range, List.length_map, dyadicRanges,
    List.map_map, Function.comp_def] using h

/-- Sum the areas by span or by opcode before sorting the pieces.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
private theorem grouped {α β : Type} (xs : List α) (f : α → List β) (g : β → ℕ) :
    ((xs.flatMap f).map g).sum = (xs.map fun x => ((f x).map g).sum).sum := by
  induction xs <;> simp_all

/-- One class pays the width increase on each of its reserved ranks.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::optimal_widen_mask` -/
private def extra (caps : MOpcode → ℕ) (op : MOpcode) : ℕ :=
  let width := op.integerClass.logicalBits
  (2 ^ Nat.clog 2 width - width) * caps op

/-- Sorting the spans and then sorting their pieces preserves the sum of their areas.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
private theorem area (caps : MOpcode → ℕ) (mask : ℕ) :
    (slotSpansWith caps mask).bits =
      (MOpcode.all.map fun op => op.integerClass.logicalBits * caps op).sum +
      (MOpcode.all.map fun op => if mask &&& widenBit op != 0 then extra caps op else 0).sum := by
  unfold slotSpansWith
  extract_lets ranks sorted spans unplaced ordered pieces
  let width := fun op : MOpcode =>
    let w := op.integerClass.logicalBits
    if isPowerOfTwo w || (mask &&& widenBit op != 0) then 2 ^ Nat.clog 2 w else w
  have original : pieces.map BitPiece.logArea = ordered.map BitPiece.logArea := by
    conv_rhs => rw [← List.zipIdx_map_fst 0 ordered, List.map_map]
    simp only [pieces, List.map_map]
    rfl
  have h₁ : (pieces.map fun p => (2 : ℕ) ^ p.logArea).sum =
      (spans.map fun s => width s.opcode * 2 ^ s.logHeight).sum := by
    have perm : (pieces.map BitPiece.logArea).Perm (unplaced.map BitPiece.logArea) := by
      rw [original]; exact (List.mergeSort_perm _ _).map _
    have equal := (perm.map fun j => (2 : ℕ) ^ j).sum_eq
    simp only [List.map_map, Function.comp_def] at equal
    rw [equal]
    unfold unplaced
    rw [grouped]
    apply congrArg List.sum
    apply List.map_congr_left
    intro s _
    dsimp only [width]
    split
    · simp [BitPiece.logArea, pow_add]
    · simp only [List.map_map, Function.comp_def, BitPiece.logArea, pow_add,
        List.sum_map_mul_right, lengths]
  let size := fun r : MOpcode × ℕ × ℕ => width r.1 * 2 ^ r.2.2
  have h₂ : (spans.map fun s => width s.opcode * 2 ^ s.logHeight) = sorted.map size := by
    conv_rhs => rw [← List.zipIdx_map_fst 0 sorted, List.map_map]
    simp only [spans, List.map_map]
    rfl
  have perm : sorted.Perm ranks := List.mergeSort_perm _ _
  change (pieces.map fun p => (2 : ℕ) ^ p.logArea).sum = _
  rw [h₁, h₂, (perm.map size).sum_eq, ← List.sum_map_add]
  unfold ranks
  rw [grouped]
  apply congrArg List.sum
  apply List.map_congr_left
  intro op _
  simp only [List.map_map, Function.comp_def, size, List.sum_map_mul_left, lengths]
  unfold width extra
  dsimp only
  have le := Nat.le_pow_clog (by decide : 1 < 2) op.integerClass.logicalBits
  by_cases h : (mask &&& widenBit op != 0) = true
  · simp only [h, Bool.or_true, ↓reduceIte, ← add_mul, Nat.add_sub_of_le le]
  · simp only [h, Bool.or_false, isPowerOfTwo, decide_eq_true_eq]
    split <;> congr 1; omega

/-- Distinct record IDs occupy distinct mask bits. Adding the bits of a sublist
cannot carry into another class.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::id`,
`crates/binary-jolt-arith/src/family/capacity/slots.rs::optimal_widen_mask` -/
private theorem mask_bit (xs : List MOpcode)
    (order : xs.Pairwise fun a b => a.index.val < b.index.val) (op : MOpcode) :
    (xs.map widenBit).sum.testBit (6 + op.index.val) = true ↔ op ∈ xs := by
  have inj : Function.Injective MOpcode.index := by
    intro x y
    rcases x with x | x <;> rcases y with y | y <;> cases x <;> cases y <;> decide
  induction xs with
  | nil => simp
  | cons a xs ih =>
    obtain ⟨smaller, sorted⟩ := List.pairwise_cons.mp order
    have div : 2 ^ (6 + a.index.val + 1) ∣ (xs.map widenBit).sum := by
      apply List.dvd_sum
      intro b hb
      obtain ⟨b, mem, rfl⟩ := List.mem_map.mp hb
      exact pow_dvd_pow _ (Nat.succ_le_of_lt (Nat.add_lt_add_left (smaller b mem) _))
    obtain ⟨n, eq⟩ := div
    rw [List.map_cons, List.sum_cons, add_comm, eq, widenBit,
      Nat.testBit_two_pow_mul_add n (Nat.pow_lt_pow_right (by decide : 1 < 2)
        (Nat.lt_succ_self _)), List.mem_cons]
    split
    · rename_i h
      rw [Nat.testBit_two_pow, decide_eq_true_eq]
      have ne : op ∉ xs := fun m => by have := smaller op m; omega
      simp only [ne, or_false, Nat.add_left_cancel_iff]
      exact ⟨fun e => inj (Fin.ext e.symm), by rintro rfl; rfl⟩
    · rename_i h
      have ne : op ≠ a := by rintro rfl; omega
      specialize ih sorted
      rw [eq, Nat.testBit_two_pow_mul, decide_eq_true (by omega), Bool.true_and] at ih
      simpa only [ne, false_or] using ih

/-- The cost stored with a sublist pays exactly for the bits of its mask.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::optimal_widen_mask` -/
private theorem mask_cost (caps : MOpcode → ℕ) (xs : List MOpcode) (sub : xs.Sublist MOpcode.all) :
    (MOpcode.all.map fun op =>
      if (xs.map widenBit).sum &&& widenBit op != 0 then extra caps op else 0).sum =
      (xs.map (extra caps)).sum := by
  have order : MOpcode.all.Pairwise fun a b => a.index.val < b.index.val := by decide
  have unique : MOpcode.all.Nodup := by decide
  have masks (op : MOpcode) :
      ((xs.map widenBit).sum &&& widenBit op != 0) = true ↔ op ∈ xs := by
    rw [← mask_bit xs (order.sublist sub) op, widenBit, Nat.and_two_pow]
    cases (xs.map widenBit).sum.testBit (6 + op.index.val) <;>
      simp
  rw [← List.sum_toFinset _ unique]
  simp only [masks, ← Finset.sum_filter]
  have same : MOpcode.all.toFinset.filter (· ∈ xs) = xs.toFinset := by
    ext op
    simp only [Finset.mem_filter, List.mem_toFinset, LayoutProof.catalog_mem, true_and]
  rw [same, List.sum_toFinset _ (unique.sublist sub)]

/-- Each step of the search keeps a sublist of classes whose extra bits fit the spare area.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::optimal_widen_mask` -/
private theorem feasible_mask (caps : MOpcode → ℕ) :
    let base := (MOpcode.all.map fun op => op.integerClass.logicalBits * caps op).sum
    ∃ xs : List MOpcode, xs.Sublist MOpcode.all ∧ optimalWidenMask caps = (xs.map widenBit).sum ∧
      (xs.map (extra caps)).sum ≤ 2 ^ Nat.clog 2 base - base := by
  intro base
  unfold optimalWidenMask
  extract_lets logical spare candidates key feasible better
  let Good := fun b : ℕ × ℕ × ℕ => ∃ xs : List MOpcode, xs.Sublist MOpcode.all ∧
    b.2.2 = (xs.map widenBit).sum ∧ (xs.map (extra caps)).sum ≤ spare
  have ok (c : List (ℕ × ℕ × ℕ)) (hc : c ∈ feasible) : Good (key c) := by
    obtain ⟨mem,cost⟩ := List.mem_filter.mp hc
    let label (op : MOpcode) := (widenBit op, extra caps op,
      (setBits op.integerClass.logicalBits - 1) * setBits (caps op))
    have sub : candidates.Sublist (MOpcode.all.map label) := by
      unfold candidates
      generalize MOpcode.all = all
      induction all with
      | nil => exact .slnil
      | cons op ops ih =>
        rw [List.filterMap_cons, List.map_cons]
        dsimp only
        split
        · exact ih.cons _
        · rename_i b eq
          split at eq <;> cases eq
          exact ih.cons_cons _
    obtain ⟨xs,hxs,rfl⟩ := List.sublist_map_iff.mp ((List.mem_sublists.mp mem).trans sub)
    refine ⟨xs,hxs,by simp [key,label,Function.comp_def],?_⟩
    have cost' := of_decide_eq_true cost
    simpa only [key,List.map_map,label,Function.comp_def] using cost'
  have go (cs : List (List (ℕ × ℕ × ℕ))) (sub : cs ⊆ feasible) (b : ℕ × ℕ × ℕ) (hb : Good b) :
      Good (cs.foldl (fun best chosen => if better (key chosen) best then key chosen else best) b) := by
    induction cs generalizing b with
    | nil => exact hb
    | cons c cs ih =>
      rw [List.foldl_cons]
      apply ih (fun x hx => sub (List.mem_cons_of_mem _ hx))
      split
      · exact ok c (sub List.mem_cons_self)
      · exact hb
  exact go feasible (by intro x h; exact h) (0,0,0) ⟨[],List.nil_sublist _, rfl, Nat.zero_le _⟩

/-- The P1 layout without widening has exactly the logical bits of the capacities, every widen
mask has at least as many, and the default mask has the same bit-vector exponent as the logical
size.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask`,
`crates/binary-jolt-arith/src/family/capacity/slots.rs::optimal_widen_mask` -/
theorem minimal_area (capacities : MOpcode → ℕ) (widenMask : ℕ) :
    let logical := (MOpcode.all.map fun op => op.integerClass.logicalBits * capacities op).sum
    (slotSpansWith capacities 0).bits = logical ∧
      logical ≤ (slotSpansWith capacities widenMask).bits ∧
      Nat.clog 2 (slotSpansWith capacities (optimalWidenMask capacities)).bits =
        Nat.clog 2 logical := by
  intro logical
  refine ⟨by rw [area]; simp [logical], by rw [area]; exact Nat.le_add_right _ _, ?_⟩
  rw [area]
  apply Nat.le_antisymm _ (Nat.clog_mono_right 2 (Nat.le_add_right _ _))
  apply Nat.clog_le_of_le_pow
  obtain ⟨xs, sub, he, hcost⟩ := feasible_mask capacities
  rw [he, mask_cost _ xs sub]
  have h := Nat.le_pow_clog (by decide : 1 < 2) logical
  change logical + _ ≤ _
  change _ ≤ 2 ^ Nat.clog 2 logical - logical at hcost
  rw [add_comm]
  exact (Nat.le_sub_iff_add_le h).mp hcost

end BinaryJoltQed.Piop.Integer.Records.Admission
