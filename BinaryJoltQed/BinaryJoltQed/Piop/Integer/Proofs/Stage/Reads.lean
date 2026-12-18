import BinaryJoltQed.Piop.Integer.StageStatements
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout
import BinaryJoltQed.Protocol.Routes.Correct.Sources

/-!
# Recovering primitive reads from logical columns

The inverse column map recovers each primitive source bit. Repeated sign bits
cancel in characteristic two.
-/

namespace BinaryJoltQed.Piop.Integer.StageProof

open Records Verifier.Transcript

/-- A primitive read is identified by the source and the bit within that source. -/
abbrev Read := RecordSource × ℕ

/-- Expand the inverse column map into reads, keeping the order of both lists. -/
private def expand (op : MOpcode) (term : Read) : List Read :=
  (logicalColumns op term.2 term.1).flatMap fun i => (columnReads op)[i]?.getD []

/-- A repeated sign read cancels when the inverse column map is applied. -/
private def cancels (term : Read) : List Read → Bool
  | [x] => decide (x = term)
  | [x, y, z] => decide (x = term ∧ y = z)
  | _ => false

/-- Find a column by skipping whole views. The empty suffix contains only padding. -/
private def readsAt (width : ℕ) : List ViewKind → ℕ → List Read
  | [], _ => []
  | view :: views, col =>
    if col < view.bitWidth width then RecordSource.viewReads width col view
    else readsAt width views (col - view.bitWidth width)

/-- Skipping a view skips exactly its block of consecutive columns. -/
private theorem reads_at_eq (op : MOpcode) (col : ℕ) :
    (columnReads op)[col]?.getD [] = readsAt op.width op.integerClass.views col := by
  unfold columnReads
  generalize op.integerClass.views = views
  induction views generalizing col with
  | nil => rfl
  | cons view views ih =>
    rw [List.flatMap_cons, readsAt]
    split
    · rename_i low
      rw [List.getElem?_append_left (by simpa using low), List.getElem?_map,
        List.getElem?_range low]
      rfl
    · rename_i high
      rw [List.getElem?_append_right (by simpa using Nat.le_of_not_lt high),
        List.length_map, List.length_range]
      exact ih _

/-- Each of the thirteen catalogues recovers its reads, possibly with two equal sign bits. -/
private theorem inverse_catalogue (op : MOpcode) :
    (columnReads op).flatten.all (fun t => cancels t (expand op t) &&
      (logicalColumns op t.2 t.1).all (fun c => decide (c < (columnReads op).length))) = true := by
  simp only [expand, reads_at_eq]
  rcases op with op | op <;> cases op <;> decide +kernel

/-- The packed gap is strictly below the zero-divisor flag. -/
private theorem gap_lt (r : MRecord) (w : ℕ) :
    (splitPacked w r.advice.toNat r.position).2 < 2 ^ (w - 1) := by
  unfold splitPacked
  split
  · exact Nat.two_pow_pos _
  · exact (Nat.mod_lt _ (Nat.two_pow_pos _)).trans_le (Nat.pow_le_pow_right (by decide) (by omega))

/-- A view fits its allotted width even on unchecked advice. -/
private theorem view_lt (r : MRecord) (w : ℕ) (positive : 0 < w) (v : ViewKind) :
    v.value w r < 2 ^ v.bitWidth w := by
  cases v with
  | flag f => cases h : r.flag f <;> simp [ViewKind.value, ViewKind.bitWidth, h]
  | quotient =>
    simp only [ViewKind.value, ViewKind.bitWidth, splitPacked]
    split
    · exact Nat.two_pow_pos _
    · exact lt_of_le_of_lt (Nat.div_le_self _ _) (Nat.mod_lt _ (Nat.two_pow_pos _))
  | gapWithZero =>
    have high : 2 ^ (w - 1) < 2 ^ w := Nat.pow_lt_pow_right (by decide) (by omega)
    apply Nat.or_lt_two_pow ((gap_lt r w).trans high)
    split
    · exact high
    · exact Nat.two_pow_pos _
  | _ => exact Nat.mod_lt _ (Nat.two_pow_pos _)

/-- Embed a primitive read in the binary field. -/
def readValue (r : MRecord) (w : ℕ) (t : Read) := bitValue (t.1.read r w t.2)

/-- Each view bit is the sum of its primitive reads in characteristic two. -/
private theorem view_bit (r : MRecord) (w : ℕ) (size : w ≤ 64)
    (v : ViewKind) (i : ℕ) (hi : i < v.bitWidth w) :
    bitValue ((v.value w r).testBit i) =
      ((RecordSource.viewReads w i v).map (readValue r w)).sum := by
  cases v with
  | word a =>
    change i < w at hi
    simp [ViewKind.value, truncate, Nat.testBit_mod_two_pow, hi, RecordSource.viewReads, readValue, RecordSource.read]
  | flag f =>
    change i < 1 at hi
    obtain rfl : i = 0 := by omega
    cases h : r.flag f <;> simp [ViewKind.value, RecordSource.viewReads, readValue, RecordSource.read, h]
  | complement a b =>
    change i < w at hi
    have small := hi.trans_le size
    cases h : (r.word b).testBit (w - 1) <;> cases x : (r.word a).testBit i <;>
      simp only [ViewKind.value, signOf, h, truncate, Nat.testBit_mod_two_pow, hi, Nat.testBit_xor,
        Nat.testBit_two_pow_sub_one, small, x, RecordSource.viewReads,
        ↓reduceIte, Bool.false_eq_true] <;>
        simp [readValue, RecordSource.read, h, x, bitValue, CharTwo.add_self_eq_zero]
  | tagged a =>
    change i < w at hi
    by_cases top : i = w - 1
    · subst i
      cases h : (r.word a).testBit (w - 1) <;>
        simp [ViewKind.value, signOf, h, truncate, Nat.testBit_mod_two_pow, hi, Nat.testBit_xor,
          Nat.testBit_two_pow_sub_one, RecordSource.viewReads, readValue, RecordSource.read]
    · have low : i < w - 1 := by omega
      cases h : (r.word a).testBit (w - 1) <;> cases x : (r.word a).testBit i <;>
        simp [ViewKind.value, signOf, h, truncate, Nat.testBit_mod_two_pow, hi, Nat.testBit_xor,
          Nat.testBit_two_pow_sub_one, low, top, x, RecordSource.viewReads, readValue, RecordSource.read, bitValue,
          CharTwo.add_self_eq_zero]
  | quotient => simp [ViewKind.value, RecordSource.viewReads, readValue, RecordSource.read]
  | gapWithZero =>
    by_cases top : i = w - 1
    · subst i
      cases h : r.zeroDivisor <;> simp [ViewKind.value, h, Nat.testBit_or,
        Nat.testBit_lt_two_pow (gap_lt r w), RecordSource.viewReads, readValue, RecordSource.read, MRecord.flag]
    · cases h : r.zeroDivisor <;> simp [ViewKind.value, h, Nat.testBit_or,
        Ne.symm top, top, RecordSource.viewReads, readValue, RecordSource.read]

/-- Pack a list of views with the first view in the least significant bits. -/
private def pack (r : MRecord) (w : ℕ) : List ViewKind → ℕ
  | [] => 0
  | v :: vs => v.value w r + 2 ^ v.bitWidth w * pack r w vs

/-- The recursive packing agrees with the offsets in the integer class. -/
private theorem pack_eq (r : MRecord) (cls : IntegerClass) :
    ((List.range cls.views.length).map fun j =>
      cls.viewValues r j * 2 ^ cls.viewOffset j).sum = pack r cls.width cls.views := by
  obtain ⟨w, vs, eqs, cmp, ext⟩ := cls
  induction vs with
  | nil => rfl
  | cons v vs ih =>
    simp only [IntegerClass.viewValues, IntegerClass.viewOffset, List.length_cons,
      List.range_succ_eq_map, List.map_cons, List.map_map, Function.comp_def,
      List.getElem?_cons_zero, List.getElem?_cons_succ, List.take_zero, List.take_succ_cons,
      List.map_nil, List.sum_nil, List.sum_cons, pow_zero, mul_one, pow_add, pack] at ih ⊢
    rw [← ih, ← List.sum_map_mul_left]
    congr 1
    apply congrArg List.sum
    exact List.map_congr_left fun i _ => by rw [mul_left_comm]

/-- Packing and concatenating the primitive read lists commute at every bit, including the tail. -/
private theorem pack_bit (r : MRecord) (w : ℕ) (pos : 0 < w) (size : w ≤ 64)
    (views : List ViewKind) (i : ℕ) :
    bitValue ((pack r w views).testBit i) =
      ((((views.flatMap fun v => (List.range (v.bitWidth w)).map fun b =>
        RecordSource.viewReads w b v)[i]?).getD []).map (readValue r w)).sum := by
  induction views generalizing i with
  | nil => simp [pack, bitValue]
  | cons v vs ih =>
    rw [pack, Protocol.Routes.testBit_add_two_pow_mul _ _ _ _ (view_lt r w pos v), List.flatMap_cons]
    split
    · rename_i low
      rw [List.getElem?_append_left (by simpa using low), List.getElem?_map,
        List.getElem?_range low]
      exact view_bit r w size v i low
    · rename_i high
      rw [List.getElem?_append_right (by simpa using Nat.le_of_not_lt high),
        List.length_map, List.length_range]
      exact ih _

/-- The class width is exactly the opcode width. -/
private theorem width_eq (op : MOpcode) : op.integerClass.width = op.width := by
  unfold MOpcode.integerClass
  cases op.shape <;> rfl

/-- Read lists and logical columns have the same length. -/
theorem column_count (op : MOpcode) : (columnReads op).length = op.integerClass.logicalBits := by
  simp [columnReads, List.length_flatMap, IntegerClass.logicalBits, width_eq]

/-- Logical columns evaluate to the indicated primitive sums, with zero beyond the last view. -/
theorem column_value (r : MRecord) (op : MOpcode) (i : ℕ) :
    bitValue (r.logicalBit op i) =
      (((columnReads op)[i]?.getD []).map (readValue r op.width)).sum := by
  rw [MRecord.logicalBit, MRecord.logicalValue, pack_eq, width_eq]
  exact pack_bit _ _ (by cases op <;> simp [MOpcode.width]) (by cases op <;> simp [MOpcode.width]) _ _

/-- Summing the expanded list of reads recovers the original primitive bit. -/
private theorem cancel_value (f : Read → F128) (t : Read) (xs : List Read)
    (h : cancels t xs = true) : (xs.map f).sum = f t := by
  unfold cancels at h
  split at h
  · simp [of_decide_eq_true h]
  · obtain ⟨rfl, rfl⟩ := of_decide_eq_true h
    simp [CharTwo.add_self_eq_zero]
  · contradiction

/-- Summing over all physical positions implements one logical bit projection. -/
private theorem project_sum (layout : MLayout) (bits : Fin (2 ^ layout.logBits) → Bool)
    (slot c : ℕ) :
    (∑ i : Fin (2 ^ layout.logBits),
      (if layout.bitPosition slot c = some i.val then (1 : F128) else 0) * bitValue (bits i)) =
      bitValue (layout.projectBit bits slot c) := by
  unfold MLayout.projectBit
  cases layout.bitPosition slot c with
  | none => simp [bitValue]
  | some k =>
    by_cases bound : k < 2 ^ layout.logBits
    · have eq (i : Fin (2 ^ layout.logBits)) : k = i.val ↔ (⟨k, bound⟩ : Fin _) = i := by rw [Fin.ext_iff]
      simp [bound, eq, ite_mul]
    · have ne (i : Fin (2 ^ layout.logBits)) : k ≠ i.val := by omega
      simp [ne, bound, bitValue]

/-- A finite sum commutes with the ordered contributions of a list. -/
theorem sum_list {ι α : Type} [Fintype ι] (l : List α) (f : ι → α → F128) :
    (∑ i, (l.map (f i)).sum) = (l.map fun a => ∑ i, f i a).sum := by
  induction l <;> simp [*, Finset.sum_add_distrib]

/-- The inverse read map recovers each primitive from its placed logical columns. -/
private theorem read_project (plan : ConfiguredLayout) (records : MOpcode → ℕ → MRecord)
    (slot : Fin (2 ^ plan.layout.logSlots)) (op : MOpcode) (j : ℕ)
    (found : plan.layout.slotRecord slot = some (op, j)) (live : j < plan.layout.counts op)
    (t : Read) (member : t ∈ (columnReads op).flatten) :
    (∑ i : Fin (2 ^ plan.system.logBits),
      ((logicalColumns op t.2 t.1).map fun c =>
        if plan.layout.bitPosition slot c = some i.val then (1 : F128) else 0).sum *
        bitValue (plan.bitsOf records i)) = readValue (records op j) op.width t := by
  obtain ⟨cancel, valid⟩ := Bool.and_eq_true_iff.mp (List.all_eq_true.mp (inverse_catalogue op) t member)
  rw [← cancel_value (readValue (records op j) op.width) _ _ cancel]
  simp only [← List.sum_map_mul_right, sum_list, expand, List.map_flatten, List.flatMap_def,
    List.sum_flatten, List.map_map, Function.comp_def]
  apply congrArg List.sum
  refine List.map_congr_left fun c hc => ?_
  have low := of_decide_eq_true (List.all_eq_true.mp valid c hc)
  rw [column_count] at low
  have proj := mLayout_projectBit_logicalVector plan.layout plan.admitted records slot op j
    slot.isLt found c low
  rw [recordAt, ite_eq_left live] at proj
  exact (project_sum plan.layout (plan.bitsOf records) slot c).trans
    ((congrArg bitValue proj).trans (column_value _ _ _))

/-- The dot product distributes over live slots and over all reads of each column. -/
theorem primitive : PrimitiveSourceValue := by
  intro stage records weight piece
  dsimp only [SourceCatalogue.binding, sourceWeight, sourceSum]
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun slot _ => ?_
  cases found : stage.plan.layout.slotRecord slot with
  | none => simp
  | some pair =>
    obtain ⟨op, j⟩ := pair
    generalize stage.catalogue.entry piece = entry
    obtain ⟨op', src⟩ := entry
    by_cases active : op = op' ∧ j < stage.plan.layout.counts op
    · obtain ⟨rfl, live⟩ := active
      simp only [live, and_self, ↓reduceIte, ← List.sum_map_mul_right, sum_list, mul_assoc,
        ← Finset.mul_sum, ite_mul, zero_mul]
      apply congrArg List.sum
      refine List.map_congr_left fun col hc => congrArg (_ * ·) ?_
      apply congrArg List.sum
      refine List.map_congr_left fun t ht => ?_
      by_cases same : t.1 = src
      · have member : col.1 ∈ columnReads op := by
          rw [(List.mem_zipIdx hc).2.2]
          exact List.getElem_mem _
        subst src
        simp only [↓reduceIte]
        simpa only [← List.sum_map_mul_right, ite_mul, zero_mul, readValue] using
          read_project _ records _ _ _ found live t (List.mem_flatten.mpr ⟨_, member, ht⟩)
      · simp [same]
    · simp [active]

end BinaryJoltQed.Piop.Integer.StageProof
