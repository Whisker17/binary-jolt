import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Geometry
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Tiles

/-!
# Transposing the logical-bit compiler

The weighted sum of logical bits splits into the contributions of the live source classes and
the public dummy records.
-/

namespace BinaryJoltQed.Piop.Integer

open Records
open BF128Ghash (ConcreteBF128Ghash)

local notation "F" => ConcreteBF128Ghash

/-- Erasing repeated classes leaves an injective enumeration. -/
private theorem distinct_classes (l : List PieceClass) : l.eraseDups.Nodup := by
  match l with
  | [] => simp
  | a :: l =>
    rw [List.eraseDups_cons, List.nodup_cons]
    exact ⟨by simp, distinct_classes _⟩
termination_by l.length
decreasing_by exact Nat.lt_succ_of_le (List.length_filter_le _ _)

/-- Write an indexed list sum as a sum over the corresponding range. -/
private theorem zip_sum {α : Type} (l : List α) (f : α × ℕ → F) (d : α) :
    (l.zipIdx.map f).sum = ∑ i ∈ Finset.range l.length, f (l[i]?.getD d, i) := by
  rw [← Fin.sum_univ_eq_sum_range, ← List.sum_ofFn]
  congr 1
  apply List.ext_getElem
  · simp
  intro i h _
  simp only [List.length_map, List.length_zipIdx] at h
  simp [List.getElem_zipIdx]

variable (s : LeafSources) (d : s.bundle.Data) (w : Fin (2 ^ s.layout.logBits) → F)

/-- A compiled weight vanishes outside the opcode width. -/
theorem source_weight_zero (p : PieceClass) (r b : ℕ) (hb : p.opcode.width ≤ b) :
    s.sourceWeight w p r b = 0 := by
  unfold LeafSources.sourceWeight
  split
  · refine Finset.sum_eq_zero fun slot _ => ?_
    split
    · apply List.sum_eq_zero
      intro x hx
      obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
      apply List.sum_eq_zero
      intro y hy
      obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hy
      have h := read_bound p.opcode (List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.mp he)) hc
      split
      · rename_i heq
        rw [heq] at h
        exact (hb.not_gt h).elim
      · rfl
    · rfl
  · rfl

/-- The contribution to a class from a single slot, before grouping by record. -/
private def classSlot (p : PieceClass) (slot : ℕ) : F :=
  ∑ r ∈ Finset.range (s.layout.counts p.opcode),
    ∑ b ∈ Finset.range 64,
      (if s.layout.slotRecord slot = some (p.opcode, r) then
        ((recordReads p.opcode).zipIdx.map fun e =>
          (e.1.map fun c => if c = (p.source, b) then s.slotWeight w slot e.2 else 0).sum).sum
       else 0) * bitValue (p.read (s.records d p.opcode r) b)

/-- Grouping by slot commutes with grouping by record and bit. -/
private theorem split_slots (k : Fin s.classes.length) :
    s.honestSplit d w k = ∑ slot ∈ Finset.range (2 ^ s.layout.logSlots),
      classSlot s d w (s.classes.get k) slot := by
  unfold LeafSources.honestSplit LeafSources.sourceSum classSlot
  rw [Finset.sum_comm (s := Finset.range (2 ^ s.layout.logSlots))]
  refine Finset.sum_congr rfl fun r hr => ?_
  rw [Finset.sum_comm (s := Finset.range (2 ^ s.layout.logSlots))]
  simp only [LeafSources.sourceWeight, Finset.mem_range.mp hr, ↓reduceIte, Finset.sum_mul]

/-- A live slot supplies a term only to classes of its opcode. -/
private theorem class_slot_live {slot r : ℕ} {op : MOpcode}
    (hs : s.layout.slotRecord slot = some (op, r)) (hr : r < s.layout.counts op)
    (p : PieceClass) :
    classSlot s d w p slot =
      ((recordReads op).zipIdx.map fun e => (e.1.map fun c =>
        if PieceClass.mk op c.1 = p then
          s.slotWeight w slot e.2 * bitValue ((PieceClass.mk op c.1).read (s.records d op r) c.2)
        else 0).sum).sum := by
  rcases p with ⟨op', src⟩
  by_cases hop : op = op'
  · subst op'
    unfold classSlot
    rw [Finset.sum_eq_single r]
    · simp only [hs, ↓reduceIte, ← List.sum_map_mul_right, sum_list_swap]
      apply congrArg List.sum
      refine List.map_congr_left fun e _ => congrArg List.sum ?_
      refine List.map_congr_left fun c hc => ?_
      have hb := read_bound op (List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.mp
        (by assumption : e ∈ (recordReads op).zipIdx))) hc
      have h64 : c.2 < 64 := by rcases width_cases op with h | h <;> omega
      rw [Finset.sum_eq_single c.2]
      · rcases c with ⟨src', b⟩
        by_cases h : src' = src <;> simp [h]
      · intro b _ h
        simp [Prod.ext_iff, Ne.symm h]
      · simp [h64]
    · intro i _ hi
      simp [hs, Ne.symm hi]
    · simp [hr]
  · simp [classSlot, hs, hop]

/-- Summing over the distinct classes selects each occurrence exactly once. -/
private theorem live_slot {slot r : ℕ} {op : MOpcode}
    (hs : s.layout.slotRecord slot = some (op, r)) (hr : r < s.layout.counts op) :
    ∑ k : Fin s.classes.length, classSlot s d w (s.classes.get k) slot =
      ∑ i ∈ Finset.range op.integerClass.logicalBits,
        s.slotWeight w slot i * bitValue ((s.records d op r).logicalBit op i) := by
  simp only [class_slot_live s d w hs hr, sum_list_swap]
  rw [zip_sum _ _ [], reads_length]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← reads_bit, ← List.sum_map_mul_left]
  apply congrArg List.sum
  refine List.map_congr_left fun c hc => ?_
  by_cases hz : s.slotWeight w slot i = 0
  · simp [hz]
  have hp : ∃ p, s.layout.bitPosition slot i = some p := by
    cases h : s.layout.bitPosition slot i
    · simp [LeafSources.slotWeight, h] at hz
    · exact ⟨_, rfl⟩
  obtain ⟨p, hp⟩ := hp
  have hm : PieceClass.mk op c.1 ∈ s.classes := by
    cases h : (recordReads op)[i]? with
    | none => simp [h] at hc
    | some cs => exact placed_class s hs hp h (by simpa [h] using hc)
  obtain ⟨k, hk⟩ := List.mem_iff_get.mp hm
  have hinj : Function.Injective s.classes.get :=
    List.nodup_iff_injective_get.mp (distinct_classes _)
  rw [Finset.sum_eq_single k]
  · simp only [hk, ↓reduceIte]
  · intro j _ hj
    have hne : PieceClass.mk op c.1 ≠ s.classes.get j :=
      fun h => hj (hinj (h.symm.trans hk.symm))
    simp only [hne, ↓reduceIte]
  · simp

/-- The full slot contribution includes the known dummy records. -/
private def slotTotalValue (slot : ℕ) : F :=
  match s.layout.slotRecord slot with
  | none => 0
  | some (op, r) => ∑ i ∈ Finset.range op.integerClass.logicalBits,
    s.slotWeight w slot i * bitValue ((recordAt s.layout.counts (s.records d) op r).logicalBit op i)

/-- Bits above the last view vanish. -/
private theorem logical_low {r : MRecord} {op : MOpcode} {i : ℕ}
    (h : r.logicalBit op i = true) : i < op.integerClass.logicalBits := by
  by_contra! hi
  have he := reads_bit op r i
  rw [List.getElem?_eq_none (by rwa [reads_length]), h] at he
  simp [bitValue] at he

/-- A weighted sum over one logical address has at most one nonzero summand. -/
private theorem address_value (p : Fin (2 ^ s.layout.logBits)) :
    (∑ slot ∈ Finset.range (2 ^ s.layout.logSlots),
      match s.layout.slotRecord slot with
      | none => 0
      | some (op, r) => ∑ i ∈ Finset.range op.integerClass.logicalBits,
        (if s.layout.bitPosition slot i = some p.val then w p else 0) *
          bitValue ((recordAt s.layout.counts (s.records d) op r).logicalBit op i)) =
      w p * bitValue (s.bitsOf d p) := by
  classical
  unfold LeafSources.bitsOf MLayout.logicalVector
  by_cases he : ∃ slot < 2 ^ s.layout.logSlots, ∃ i,
      s.layout.bitPosition slot i = some p.val ∧ s.layout.slotBit (s.records d) slot i = true
  · rw [decide_eq_true he]
    obtain ⟨slot, hslot, hex⟩ := he
    rw [Finset.sum_eq_single_of_mem slot (Finset.mem_range.mpr hslot)]
    · obtain ⟨i, hi, hv⟩ := hex
      unfold MLayout.slotBit at hv
      split at hv
      · contradiction
      rename_i op r hs
      rw [hs]
      dsimp only
      rw [Finset.sum_eq_single_of_mem i (Finset.mem_range.mpr (logical_low hv))]
      · simp [hi, hv, bitValue]
      · intro j _ hj
        have hn : s.layout.bitPosition slot j ≠ some p.val :=
          fun hjp => hj (position_injective _ s.admitted hjp hi).2
        simp [hn]
    · intro t _ ht
      obtain ⟨i, hi, _⟩ := hex
      split
      · rfl
      · refine Finset.sum_eq_zero fun j _ => ?_
        have hn : s.layout.bitPosition t j ≠ some p.val :=
          fun hjp => ht (position_injective _ s.admitted hjp hi).1
        simp [hn]
  · rw [decide_eq_false he]
    simp only [bitValue, Bool.false_eq_true, ↓reduceIte, mul_zero]
    refine Finset.sum_eq_zero fun t ht => ?_
    split
    · rfl
    · rename_i op r hs
      refine Finset.sum_eq_zero fun j _ => ?_
      by_cases hj : s.layout.bitPosition t j = some p.val
      · have hn : s.layout.slotBit (s.records d) t j ≠ true :=
          fun hv => he ⟨t, Finset.mem_range.mp ht, j, hj, hv⟩
        simp only [MLayout.slotBit, hs] at hn
        simp [hn]
      · simp [hj]

/-- Slot weights are the pullback of the logical weights along the partial placement. -/
theorem slot_weight_sum (slot i : ℕ) :
    s.slotWeight w slot i = ∑ p, if s.layout.bitPosition slot i = some p.val then w p else 0 := by
  unfold LeafSources.slotWeight
  cases h : s.layout.bitPosition slot i with
  | none => simp
  | some j =>
    by_cases hj : j < 2 ^ s.layout.logBits
    · rw [Finset.sum_eq_single (⟨j, hj⟩ : Fin (2 ^ s.layout.logBits))]
      · simp [pointAt, hj]
      · intro p _ hp
        simp [show j ≠ p.val from fun he => hp (Fin.ext he.symm)]
      · simp
    · have hn (p : Fin (2 ^ s.layout.logBits)) : j ≠ p.val :=
        ne_of_gt (p.isLt.trans_le (Nat.le_of_not_lt hj))
      simp [pointAt, hj, hn]

/-- Transpose the address sum to express the logical claim in slot order. -/
private theorem all_slots :
    ∑ slot ∈ Finset.range (2 ^ s.layout.logSlots), slotTotalValue s d w slot =
      ∑ p, w p * bitValue (s.bitsOf d p) := by
  simp_rw [← address_value s d w]
  rw [Finset.sum_comm (s := Finset.univ)]
  refine Finset.sum_congr rfl fun slot _ => ?_
  unfold slotTotalValue
  cases h : s.layout.slotRecord slot with
  | none => simp
  | some pair =>
    rcases pair with ⟨op, r⟩
    dsimp only
    simp only [slot_weight_sum, Finset.sum_mul]
    rw [Finset.sum_comm]

/-- Live classes and the public dummy contribution partition the logical sum. -/
theorem split_total :
    ∑ k, s.honestSplit d w k =
      (∑ p, w p * bitValue (s.bitsOf d p)) + s.constant w := by
  simp_rw [split_slots]
  rw [Finset.sum_comm, ← all_slots, LeafSources.constant, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun slot _ => ?_
  unfold slotTotalValue
  cases h : s.layout.slotRecord slot with
  | none => simp [classSlot, h]
  | some pair =>
    rcases pair with ⟨op, r⟩
    by_cases hr : r < s.layout.counts op
    · simp only [live_slot s d w h hr, recordAt, hr, ↓reduceIte, add_zero]
    · simp only [recordAt, hr, ↓reduceIte, BF128Ghash.add_self_cancel]
      refine Finset.sum_eq_zero fun k _ => Finset.sum_eq_zero fun i hi => Finset.sum_eq_zero fun b _ => ?_
      have hn : (op, r) ≠ ((s.classes.get k).opcode, i) := by
        intro he
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
        exact hr (Finset.mem_range.mp hi)
      simp only [h, Option.some.injEq, hn, ↓reduceIte, zero_mul]

end BinaryJoltQed.Piop.Integer
