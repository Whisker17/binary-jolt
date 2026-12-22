import BinaryJoltQed.Spec.Proofs.Price
import BinaryJoltQed.Spec.Proofs.SlotBound

/-!
# The shared BitZ layout fits the canonical trace sizes

A nonempty canonical census has a feasible shared layout even when the verifier cannot use
a separate block for each class.
-/

namespace BinaryJoltQed.Spec

open Verifier
open Piop.Integer.Records (MOpcode MLayout Block liveBlocks defectBits dyadicExponents
  SlotSpan BitPiece slotSpansWith dyadicRanges isPowerOfTwo widenBit p1Layout optimalWidenMask)
open private frontProducts sparseCost weightProducts constantForms bestSchedule layoutClasses tileCharge
  from BinaryJoltQed.Spec.Defs.Plan

/-- A uniform bound on each summand bounds the total by the list length times that bound. -/
theorem sumLimit {α : Type} (xs : List α) (f : α → ℕ) {k : ℕ}
    (bound : ∀ x ∈ xs, f x ≤ k) : (xs.map f).sum ≤ xs.length * k := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact Nat.add_le_add (ih fun y hy => bound y (List.mem_cons_of_mem _ hy))
      (bound x List.mem_cons_self)

/-- A common upper bound is preserved by the maximum fold. -/
private theorem maxLimit {α : Type} (xs : List α) (f : α → ℕ) {k : ℕ}
    (bound : ∀ x ∈ xs, f x ≤ k) : (xs.map f).foldr max 0 ≤ k := by
  induction xs with
  | nil => exact Nat.zero_le _
  | cons x xs ih =>
    exact max_le (bound x List.mem_cons_self) (ih fun y hy => bound y (List.mem_cons_of_mem _ hy))

/-- The finite opcode catalogue bounds widths, equation counts and fixed pricing terms. -/
private theorem opcodeBounds (op : MOpcode) :
    2 ^ 6 < op.integerClass.logicalBits ∧ op.integerClass.logicalBits ≤ 2 ^ 9 ∧
    defectBits op ≤ 128 ∧ op.integerClass.equations.length ≤ 4 ∧
    weightProducts op (Nat.clog 2 op.integerClass.logicalBits) + constantForms op ≤ 50 ∧
    Nat.log 2 op.width ≤ 6 := by
  rcases op with op | op <;> cases op <;> decide +kernel

/-- Both comparison and decoder stages use only class capacities and opcode widths.
`crates/binary-jolt-verifier/src/bitz/plan/late.rs::SparseDims::of` -/
private theorem sparseBounds (layout : MLayout) (small : ∀ op, layout.counts op ≤ 2 ^ 27) :
    (sparseCost layout).1 ≤ 300 ∧ (sparseCost layout).2 ≤ 50 := by
  have logs (p : MOpcode → Bool) :
      (((layoutClasses layout).filter p).map fun op => Nat.clog 2 (layout.counts op)).foldr
        max 0 ≤ 27 :=
    maxLimit _ _ fun op _ => Nat.clog_le_of_le_pow (small op)
  have cmp := logs fun op => op.integerClass.comparison.isSome
  have dec := logs fun op => decide (op.shape = .rem)
  have width := maxLimit ((layoutClasses layout).filter fun op => decide (op.shape = .rem))
    (fun op => Nat.log 2 op.width) (k := 6) fun op _ => (opcodeBounds op).2.2.2.2.2
  simp only [sparseCost]
  split_ifs <;> dsimp only <;> omega

/-- A count up to the joint M limit uses at most 28 dyadic tiles per opcode. -/
private theorem tileLimit (counts : Fin mClassCount → ℕ) (total : ∑ i, counts i ≤ 2 ^ 27) :
    (mTiles counts).length ≤ 364 := by
  rw [mTiles, List.length_map, List.length_zipIdx, List.length_mergeSort, List.length_flatMap]
  refine le_trans (sumLimit _ _ (k := 28) ?_) (by decide)
  intro op _
  rw [List.length_map, dyadicSpans, List.length_reverse]
  refine (List.length_filter_le ..).trans ?_
  rw [List.length_range, Nat.size_le]
  have le : counts op.index ≤ 2 ^ 27 :=
    (Finset.single_le_sum (f := counts) (fun _ _ => Nat.zero_le _) (Finset.mem_univ _)).trans total
  omega

/-- A 32-bit capacity incurs a charge of at most 32 tiles for any live count.
`crates/binary-jolt-arith/src/family/capacity.rs::tile_charge` -/
private theorem tileChargeLimit (layout : MLayout) (wire : ∀ op, layout.counts op < 2 ^ 32) :
    ((layoutClasses layout).map fun op => tileCharge (layout.counts op)).sum ≤ 416 := by
  have len : (layoutClasses layout).length ≤ 13 :=
    (List.length_filter_le ..).trans (by decide)
  refine le_trans (sumLimit _ _ (k := 32) ?_) (by omega)
  intro op _
  have log : Nat.log 2 (layout.counts op) < 32 := by
    by_cases zero : layout.counts op = 0
    · simp [zero]
    exact Nat.log_lt_of_lt_pow zero (wire op)
  refine max_le ?_ (by omega)
  rw [dyadicExponents, List.length_reverse]
  refine (List.length_filter_le ..).trans ?_
  rw [List.length_range, Nat.log2_eq_log_two]
  omega

/-- The verifier converts the capacities to 32-bit words and prices both walks from the
sum of their tile charges.
`crates/binary-jolt-verifier/src/bitz/plan/frontend.rs::shared_multiplications`,
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry::new` -/
private theorem productLimit (counts : Fin mClassCount → ℕ) (blocks : List Block)
    (slots width : ℕ) (hs : slots ≤ 27) (hw : width ≤ 9) (len : blocks.length ≤ 13)
    (wire : ∀ op : MOpcode, counts op.index < 2 ^ 32) :
    frontProducts ⟨fun op => counts op.index, blocks, slots, slots + width,
      .shared width (mTiles counts), []⟩ ≤ 4000 := by
  have tiles := tileChargeLimit
    ⟨fun op => counts op.index, blocks, slots, slots + width, .shared width (mTiles counts), []⟩
    wire
  have eqs := maxLimit blocks (fun b => b.opcode.integerClass.equations.length)
    (k := 4) fun b _ => (opcodeBounds b.opcode).2.2.2.1
  have weights := sumLimit blocks (fun b =>
      weightProducts b.opcode (Nat.clog 2 b.opcode.integerClass.logicalBits) +
        (width - Nat.clog 2 b.opcode.integerClass.logicalBits) + constantForms b.opcode + 2)
      (k := 61) fun b _ => by
    have := (opcodeBounds b.opcode).2.2.2.2.1
    omega
  have walks := Nat.mul_le_mul (show 4 + 2 * blocks.length ≤ 30 by omega) hs
  simp only [frontProducts, MLayout.equationCount]
  dsimp only at tiles
  omega

/-- The shared route has a feasible price even when the primary route fails. -/
private theorem sharedPlan (counts : Fin mClassCount → ℕ) (total : ∑ i, counts i ≤ 2 ^ 27)
    (live : List Block) (blocks : live = liveBlocks (fun op => counts op.index))
    (present : live.isEmpty = false) :
    let width := Nat.clog 2 ((live.map fun b => b.opcode.integerClass.logicalBits).foldr max 0)
    let slots := Nat.clog 2 (live.map Block.records).sum
    (slots ≤ 28 ∧ slots + width ≤ 36 ∧ min 12 (slots + width) - width ≤ 5) ∧
    ∃ plan, bestSchedule (.shared width)
      ⟨fun op => counts op.index, live, slots, slots + width, .shared width (mTiles counts), []⟩ =
        some plan := by
  intro width slots
  have hs : slots ≤ 27 := Nat.clog_le_of_le_pow (by rw [blocks, liveTotal]; exact total)
  have hw : width ≤ 9 := Nat.clog_le_of_le_pow
    (maxLimit _ _ fun b _ => (opcodeBounds b.opcode).2.1)
  have low : 7 ≤ width := by
    apply (Nat.lt_clog_iff_pow_lt (by decide : 1 < 2)).mpr
    cases live with
    | nil => cases present
    | cons b bs => exact (opcodeBounds b.opcode).1.trans_le (le_max_left _ _)
  have len : live.length ≤ 13 := by
    rw [blocks, liveBlocks, List.length_map]
    exact (List.length_filter_le ..).trans (by decide)
  have small (op : MOpcode) : counts op.index ≤ 2 ^ 27 :=
    (Finset.single_le_sum (f := counts) (fun _ _ => Nat.zero_le _)
      (Finset.mem_univ _)).trans total
  refine ⟨by omega, scheduleExists ?_ _⟩
  refine ⟨show 7 ≤ slots + width ∧ slots + width ≤ 36 by omega, hs,
    maxLimit live _ (fun b _ => (opcodeBounds b.opcode).2.2.1), ?_,
    productLimit counts live slots width hs hw len (fun op => (small op).trans_lt (by decide)),
    sparseBounds _ small⟩
  refine (sumLimit _ _ (k := 4) fun op _ => (opcodeBounds op).2.2.2.1).trans ?_
  have length : (MOpcode.all.filter fun op => decide (counts op.index ≠ 0)).length ≤ 13 :=
    (List.length_filter_le ..).trans (by decide)
  exact Nat.mul_le_mul_right 4 length

/-- Each P1 span uses at most 512 bits per slot, even when the mask pads its width.
Sorting the pieces and filling their offsets leave the sum of their areas unchanged.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
private theorem primaryArea (counts : MOpcode → ℕ) (mask : ℕ) :
    (slotSpansWith counts mask).bits ≤ 2 ^ 9 * (slotSpansWith counts mask).equations := by
  let chunks := fun span : SlotSpan =>
    let width := span.opcode.integerClass.logicalBits
    if isPowerOfTwo width || (mask &&& widenBit span.opcode != 0) then
      [(⟨span, 0, Nat.clog 2 width, 0⟩ : BitPiece)]
    else (dyadicRanges width).map fun (first, log) => (⟨span, first, log, 0⟩ : BitPiece)
  let area := fun p : BitPiece => 2 ^ p.logArea
  have one (span : SlotSpan) :
      ((chunks span).map area).sum ≤ 2 ^ 9 * 2 ^ span.logHeight := by
    have hw := (opcodeBounds span.opcode).2.1
    dsimp only [chunks]
    split
    · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero,
        area, BitPiece.logArea, pow_add]
      exact Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide)
        (Nat.clog_le_of_le_pow hw))
    · simp only [List.map_map, Function.comp_def, area, BitPiece.logArea, pow_add,
        List.sum_map_mul_right, rangeTotal]
      exact Nat.mul_le_mul_right _ hw
  have allSpans (ss : List SlotSpan) :
      ((ss.flatMap chunks).map area).sum ≤ 2 ^ 9 * (ss.map fun s => 2 ^ s.logHeight).sum := by
    induction ss with
    | nil => simp
    | cons span ss ih =>
      rw [List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons,
        Nat.mul_add]
      exact Nat.add_le_add (one span) ih
  have packed (ss : List SlotSpan) (cmp : BitPiece → BitPiece → Bool) :
      (((ss.flatMap chunks).mergeSort cmp).zipIdx.map (area ∘ Prod.fst)).sum ≤
        2 ^ 9 * (ss.map fun s => 2 ^ s.logHeight).sum := by
    rw [← List.map_map, List.zipIdx_map_fst, ((List.mergeSort_perm _ _).map area).sum_eq]
    exact allSpans ss
  unfold slotSpansWith
  dsimp only
  rw [List.map_map]
  apply packed

/-- Zero capacities need no plan, and every other reservation within the joint M budget has a
selected plan. -/
theorem planAccepted (counts : Fin mClassCount → ℕ) (total : ∑ i, counts i ≤ 2 ^ 27) :
    bitzPlanAdmitted counts (selectedPlan counts) = true := by
  cases selected : selectedPlan counts with
  | some plan => exact decide_eq_true selected
  | none =>
    let live := liveBlocks fun op => counts op.index
    by_cases empty : live = []
    · have zero : ∑ i, counts i = 0 := by
        rw [← liveTotal counts]
        change (live.map Block.records).sum = 0
        rw [empty]
        rfl
      have each (i : Fin mClassCount) : counts i = 0 := Nat.eq_zero_of_le_zero
        ((Finset.single_le_sum (f := counts) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)).trans_eq zero)
      simp [bitzPlanAdmitted, presentClasses, each]
    · have present : live.isEmpty = false := by simpa using empty
      obtain ⟨guardOk, plan, found⟩ := sharedPlan counts total live rfl present
      have positive : 0 < (live.map Block.records).sum := by
        rw [show live = liveBlocks (fun op => counts op.index) from rfl, liveTotal]
        by_contra! zero
        have each (i : Fin mClassCount) : counts i = 0 := Nat.eq_zero_of_le_zero
          ((Finset.single_le_sum (f := counts) (fun _ _ => Nat.zero_le _)
            (Finset.mem_univ i)).trans zero)
        have absent (op : MOpcode) : counts op.index = 0 := each _
        exact empty (by simp only [live, liveBlocks, absent]; simp)
      let byOpcode := fun op : MOpcode => counts op.index
      have primary :
          (p1Layout byOpcode byOpcode (optimalWidenMask byOpcode)).logBits ≤ 36 := by
        apply Nat.clog_le_of_le_pow
        refine (primaryArea byOpcode (optimalWidenMask byOpcode)).trans ?_
        rw [show byOpcode = (fun op : MOpcode => counts op.index) from rfl, primaryTotal]
        exact (Nat.mul_le_mul_left _ total).trans (by decide)
      unfold selectedPlan at selected
      change (guard (!live.isEmpty) >>= _) = none at selected
      dsimp only [byOpcode] at primary
      simp only [guard, present, Bool.not_false, primary, ↓reduceIte, Option.bind_eq_bind,
        Option.pure_def, Option.bind_some] at selected
      split at selected
      · cases selected
      · have ok := And.intro positive guardOk
        dsimp only [live] at ok found
        simp only [ok] at selected
        cases found.symm.trans selected

end BinaryJoltQed.Spec
