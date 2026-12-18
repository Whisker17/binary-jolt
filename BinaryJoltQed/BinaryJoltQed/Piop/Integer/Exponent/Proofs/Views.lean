import BinaryJoltQed.Piop.Integer.Exponent.Defs.Advice

/-!
# Recovering packed logical bits from primitive reads

For each logical bit of a packed record, the compiler lists primitive reads whose evaluation
recovers that bit.
-/

namespace BinaryJoltQed.Piop.Integer

open Records
open BF128Ghash (ConcreteBF128Ghash)

/-- Every class uses the operand width of its opcode. -/
theorem class_width (op : MOpcode) : op.integerClass.width = op.width := by
  unfold MOpcode.integerClass
  cases op.shape <;> rfl

/-- Both opcode families fit a physical word. -/
theorem width_cases (op : MOpcode) : op.width = 32 ∨ op.width = 64 := by
  cases op <;> simp [MOpcode.width]

/-- The gap is below the top bit, even at an out-of-range split. -/
private theorem gap_lt (w a k : ℕ) : (splitPacked w a k).2 < 2 ^ (w - 1) := by
  unfold splitPacked
  split
  · exact Nat.two_pow_pos _
  · exact (Nat.mod_lt _ (Nat.two_pow_pos _)).trans_le (Nat.pow_le_pow_right (by decide) (by omega))

/-- A view cannot carry into the following view. -/
private theorem view_lt (op : MOpcode) (r : MRecord) (v : ViewKind) :
    v.value op.width r < 2 ^ v.bitWidth op.width := by
  have hw : 0 < op.width := by rcases width_cases op with h | h <;> omega
  cases v with
  | word | complement | tagged => exact Nat.mod_lt _ (Nat.two_pow_pos _)
  | flag => simp [ViewKind.value, ViewKind.bitWidth]; split <;> decide
  | quotient =>
    simp only [ViewKind.value, ViewKind.bitWidth, splitPacked, truncate]
    split
    · exact Nat.two_pow_pos _
    · exact (Nat.div_le_self _ _).trans_lt (Nat.mod_lt _ (Nat.two_pow_pos _))
  | gapWithZero =>
    simp only [ViewKind.value, ViewKind.bitWidth]
    apply Nat.or_lt_two_pow
    · exact (gap_lt _ _ _).trans_le (Nat.pow_le_pow_right (by decide) (Nat.sub_le _ _))
    · split
      · exact Nat.pow_lt_pow_right (by decide) (by omega)
      · exact Nat.two_pow_pos _

/-- Exclusive-or of two bits is their field sum. -/
private theorem bit_xor (a b : Bool) : bitValue (a ^^ b) = bitValue a + bitValue b := by
  cases a <;> cases b <;> simp [bitValue, BF128Ghash.add_self_cancel]

/-- The primitive reads implement one bit of each view, including complemented sign bits. -/
private theorem view_read (op : MOpcode) (r : MRecord) (v : ViewKind) (i : ℕ)
    (hi : i < v.bitWidth op.width) :
    ((viewReads op.width i v).map fun c => bitValue ((PieceClass.mk op c.1).read r c.2)).sum =
      bitValue ((v.value op.width r).testBit i) := by
  have hw := width_cases op
  cases v <;> simp only [ViewKind.bitWidth] at hi
  case word => simp [viewReads, PieceClass.read, ViewKind.value, truncate, Nat.testBit_mod_two_pow, hi]
  case complement x s =>
    have hi64 : i < 64 := by omega
    have hm : Nat.testBit 18446744073709551615 i = true := by
      rw [show 18446744073709551615 = (2 ^ 64 - 1 : ℕ) by decide, Nat.testBit_two_pow_sub_one]
      exact decide_eq_true hi64
    simp only [viewReads, PieceClass.read, List.map_cons, List.map_nil, List.sum_cons,
      List.sum_nil, add_zero, ViewKind.value, truncate, Nat.testBit_mod_two_pow, hi,
      decide_true, Bool.true_and, signOf]
    by_cases h : (r.word s).testBit (op.width - 1) = true <;>
      simp [h, Nat.testBit_xor, hm, ← bit_xor]
  case tagged x =>
    simp only [ViewKind.value, truncate, Nat.testBit_mod_two_pow, hi, decide_true, Bool.true_and,
      signOf, viewReads]
    by_cases ht : i = op.width - 1
    · subst i
      by_cases h : (r.word x).testBit (op.width - 1) = true <;>
        simp [PieceClass.read, Nat.testBit_xor, Nat.testBit_two_pow_sub_one, h]
    · have hl : i < op.width - 1 := by omega
      by_cases h : (r.word x).testBit (op.width - 1) = true <;>
        simp [ht, PieceClass.read, Nat.testBit_xor, Nat.testBit_two_pow_sub_one, hl, h, ← bit_xor]
  case flag f =>
    rw [show i = 0 by omega]
    cases h : r.flag f <;> simp [ViewKind.value, PieceClass.read, viewReads, h]
  case quotient => simp [ViewKind.value, PieceClass.read, viewReads]
  case gapWithZero =>
    have hg := Nat.testBit_lt_two_pow (gap_lt op.width r.advice.toNat r.position)
    by_cases ht : i = op.width - 1
    · subst i
      cases h : r.zeroDivisor <;>
        simp [ViewKind.value, PieceClass.read, viewReads, Nat.testBit_or, hg, h, MRecord.flag]
    · cases h : r.zeroDivisor <;>
        simp [ViewKind.value, PieceClass.read, viewReads, Nat.testBit_or, h,
          ht, Ne.symm ht]

/-- Every primitive read is within the opcode width. -/
theorem read_bound (op : MOpcode) {cs : List (LeafSource × ℕ)} (hc : cs ∈ recordReads op)
    {c : LeafSource × ℕ} (hm : c ∈ cs) : c.2 < op.width := by
  obtain ⟨v, _, hv⟩ := List.mem_flatMap.mp hc
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hv
  have hi := List.mem_range.mp hi
  have hw := width_cases op
  cases v <;> simp only [ViewKind.bitWidth] at hi <;>
    simp only [viewReads] at hm <;> (try split_ifs at hm) <;>
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hm <;>
    grind

/-- Pack a list of views with offsets given by the prefix widths. -/
private def packed (w : ℕ) (r : MRecord) (vs : List ViewKind) : ℕ :=
  ((List.range vs.length).map fun i =>
    (match vs[i]? with | some v => v.value w r | none => 0) *
      2 ^ ((vs.take i).map (ViewKind.bitWidth w)).sum).sum

/-- Peeling the first view shifts the remaining packed word. -/
private theorem packed_cons (w : ℕ) (r : MRecord) (v : ViewKind) (vs : List ViewKind) :
    packed w r (v :: vs) = 2 ^ v.bitWidth w * packed w r vs + v.value w r := by
  simp only [packed, List.length_cons, List.range_succ_eq_map, List.map_cons, List.map_map,
    Function.comp_def, List.sum_cons, List.getElem?_cons_zero, List.getElem?_cons_succ,
    List.take_zero, List.take_succ_cons, List.map_nil, List.sum_nil, pow_zero, mul_one,
    pow_add, ← List.sum_map_mul_left]
  rw [Nat.add_comm]
  congr 1
  exact congrArg List.sum (List.map_congr_left fun i _ => by ring)

/-- Each view expands to one primitive-read list per bit. -/
private def expandViews (w : ℕ) (vs : List ViewKind) :=
  vs.flatMap fun v => (List.range (v.bitWidth w)).map fun i => viewReads w i v

/-- An absent read list represents a zero bit above the packed word. -/
private theorem packed_bit (op : MOpcode) (r : MRecord) (vs : List ViewKind) (i : ℕ) :
    (((expandViews op.width vs)[i]?.getD []).map fun c =>
      bitValue ((PieceClass.mk op c.1).read r c.2)).sum = bitValue ((packed op.width r vs).testBit i) := by
  induction vs generalizing i with
  | nil => simp [expandViews, packed, bitValue]
  | cons v vs ih =>
    rw [packed_cons, Nat.testBit_two_pow_mul_add _ (view_lt op r v)]
    simp only [expandViews, List.flatMap_cons] at *
    split
    · rename_i hi
      rw [List.getElem?_append_left (by simpa using hi)]
      simpa [List.getElem?_eq_getElem, hi] using view_read op r v i hi
    · rename_i hi
      rw [List.getElem?_append_right (by simpa using Nat.le_of_not_lt hi)]
      simpa only [List.length_map, List.length_range] using ih (i - v.bitWidth op.width)

/-- The compiler enumerates exactly the logical bits. -/
theorem reads_length (op : MOpcode) : (recordReads op).length = op.integerClass.logicalBits := by
  simp [recordReads, List.length_flatMap, IntegerClass.logicalBits, class_width]

/-- Evaluating the reads at an index recovers the corresponding logical bit. -/
theorem reads_bit (op : MOpcode) (r : MRecord) (i : ℕ) :
    (((recordReads op)[i]?.getD []).map fun c =>
      bitValue ((PieceClass.mk op c.1).read r c.2)).sum = bitValue (r.logicalBit op i) := by
  unfold MRecord.logicalBit MRecord.logicalValue IntegerClass.viewValues IntegerClass.viewOffset
  rw [class_width]
  exact packed_bit op r _ i

end BinaryJoltQed.Piop.Integer
