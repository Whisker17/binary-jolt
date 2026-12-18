import BinaryJoltQed.Piop.Integer.Records.Proofs.Leaf.Claims
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Cube

/-!
# Evaluating the physical reads of a logical bit

The sign contribution of a complemented bit belongs to its native column, and dummy records
contribute zero decoder bits.
-/

namespace BinaryJoltQed.Piop.Integer.Records.LeafProof

open private viewWidth offset_succ value_lt packed_prefix from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Forms

/-- All bits past the last packed view are zero. -/
theorem packed_bits (op : MOpcode) (r : MRecord) :
    r.logicalValue op < 2 ^ op.integerClass.logicalBits ∧
    ∀ v < op.integerClass.views.length, ∀ i < viewWidth op.integerClass v,
      r.logicalBit op (op.integerClass.viewOffset v + i) =
        (op.integerClass.viewValues r v).testBit i := by
  let cls := op.integerClass
  have fits (v : ℕ) : cls.viewValues r v < 2 ^ viewWidth cls v := by
    unfold IntegerClass.viewValues viewWidth
    cases cls.views[v]? with
    | none => exact Nat.two_pow_pos _
    | some kind =>
      have hw : 0 < cls.width := by rcases op with op | op <;> cases op <;> decide
      exact value_lt _ hw _ kind
  have h := packed_prefix cls.viewOffset (cls.viewValues r) (viewWidth cls)
    (offset_succ cls) fits cls.views.length
  have e : cls.viewOffset cls.views.length = cls.logicalBits := by
    simp [IntegerClass.viewOffset, IntegerClass.logicalBits]
  rw [e] at h
  exact h

/-- Both decoder views read the two parts of the truncated advice word. -/
def decoded (op : MOpcode) (r : MRecord) (part : DecoderPart) (bit : ℕ) : SparseField :=
  let pair := splitPacked op.width r.advice.toNat r.position
  boolField ((match part with | .quotient => pair.1 | .gap => pair.2).testBit bit)

/-- The actual source of a logical read on a configured oracle. -/
def raw (o : SparseOracle) (op : MOpcode) (i : ℕ) : LeafSource → ℕ → SparseField
  | .column col, bit => o.bit op i (Fin.ofNat 64 bit) col
  | .decoder part, bit => decoded op (o.records op i) part bit

/-- The gap cannot occupy the flag bit, even for a malformed position. -/
private theorem gap_low (r : MRecord) (w : ℕ) :
    (splitPacked w r.advice.toNat r.position).2 < 2 ^ (w - 1) := by
  unfold splitPacked
  split
  · exact Nat.two_pow_pos _
  · exact (Nat.mod_lt _ (Nat.two_pow_pos _)).trans_le
      (Nat.pow_le_pow_right (by decide) (by omega))

/-- A view's logical bit is the binary-field sum of its prescribed source bits. -/
private theorem view_bit (o : SparseOracle) (op : MOpcode) (i : ℕ)
    (kind : ViewKind) (j : ℕ) (hj : j < kind.bitWidth op.width) :
    boolField ((kind.value op.width (o.records op i)).testBit j) =
      ((kind.sourceReads op.width j).map fun r => raw o op i r.1 r.2).sum := by
  have hw : 0 < op.width ∧ op.width ≤ 64 := by cases op <;> simp [MOpcode.width]
  have top : op.width - 1 < 64 := by omega
  rw [ViewKind.sourceReads, ite_eq_left hj]
  cases kind with
  | word w =>
    change j < op.width at hj
    simp [raw, SparseOracle.bit, ViewKind.value, truncate, hj, Nat.mod_eq_of_lt (by omega : j < 64)]
  | flag f =>
    change j < 1 at hj
    obtain rfl : j = 0 := by omega
    cases h : (o.records op i).flag f <;> simp [raw, SparseOracle.bit, ViewKind.value, h]
  | complement w s =>
    change j < op.width at hj
    have lt : j < 64 := by omega
    cases sign : ((o.records op i).word s).testBit (op.width - 1) <;>
      simp [ViewKind.value, signOf, truncate, hj, raw, SparseOracle.bit, Nat.mod_eq_of_lt top,
        Nat.mod_eq_of_lt lt, Nat.testBit_xor, sign, lt, ← SparseProof.xor_field,
        -Nat.reducePow]
  | tagged w =>
    change j < op.width at hj
    have lt : j < 64 := by omega
    by_cases eq : j = op.width - 1
    · cases sign : signOf op.width ((o.records op i).word w) <;>
        simp [ViewKind.value, eq, truncate, raw, SparseOracle.bit, Nat.mod_eq_of_lt top,
          Nat.testBit_xor, show op.width - 1 < op.width by omega, sign]
    · have low : j < op.width - 1 := by omega
      cases sign : ((o.records op i).word w).testBit (op.width - 1) <;>
        simp [ViewKind.value, signOf, eq, truncate, hj, raw, SparseOracle.bit, Nat.mod_eq_of_lt top,
          Nat.mod_eq_of_lt lt, Nat.testBit_xor, sign, low, ← SparseProof.xor_field]
  | quotient => simp [raw, decoded, ViewKind.value]
  | gapWithZero =>
    by_cases eq : j = op.width - 1
    · subst j
      cases h : (o.records op i).zeroDivisor <;>
        simp [ViewKind.value, Nat.testBit_or, Nat.testBit_lt_two_pow (gap_low _ _), raw,
          SparseOracle.bit, MRecord.flag, h]
    · cases h : (o.records op i).zeroDivisor <;>
        simp [ViewKind.value, Nat.testBit_or, raw, decoded, h, eq, Ne.symm eq]

/-- Each logical column has a view whose reads agree with the flattened scan. -/
private theorem locate_view (op : MOpcode) (col : ℕ) (hc : col < op.integerClass.logicalBits) :
    ∃ v < op.integerClass.views.length, ∃ k, op.integerClass.views[v]? = some k ∧
      ∃ j < k.bitWidth op.width, col = op.integerClass.viewOffset v + j ∧
        op.sourceReads col = k.sourceReads op.width j ∧
        (match k with
          | .complement w s => w = .advice ∧ s = .rs1
          | _ => True) :=
  locate_column op col hc

/-- Only the sign of the first operand can cross a logical class boundary. -/
def cross (o : SparseOracle) (op : MOpcode) (i : ℕ) : List (LeafSource × ℕ) → SparseField
  | [(.column (.word .advice), _), (.column (.word .rs1), top)] =>
    o.bit op i (Fin.ofNat 64 top) (.word .rs1)
  | _ => 0

/-- The two columns participating in the signed-division transfer. -/
def receives : LeafSource → Bool
  | .column (.word .advice) | .column (.word .rs1) => true
  | _ => false

/-- Summing one kind of read by address is the same as selecting it in the read list. -/
private theorem select_reads (rs : List (LeafSource × ℕ)) (src : LeafSource)
    (f : ℕ → SparseField) (nd : rs.Nodup) (fit : ∀ r ∈ rs, r.2 < 64) :
    (∑ b ∈ Finset.range 64, if (src, b) ∈ rs then f b else 0) =
      (rs.map fun r => if r.1 = src then f r.2 else 0).sum := by
  rw [← List.sum_toFinset _ nd]
  calc
    _ = ∑ b ∈ Finset.range 64, ∑ r ∈ rs.toFinset,
          if r = (src, b) then f b else 0 := by simp
    _ = _ := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      rintro ⟨s, b⟩ hm
      have hb : b < 64 := fit _ (List.mem_toFinset.mp hm)
      by_cases he : s = src <;> simp [he, hb]

/-- Reassign the sign read of a complemented bit to its native column. -/
theorem read_transfer (o : SparseOracle) (op : MOpcode) (i col : ℕ)
    (hc : col < op.integerClass.logicalBits) (src : LeafSource) :
    (if (op.sourceReads col).head?.map Prod.fst = some src then
      boolField ((o.records op i).logicalBit op col) else 0) =
      (∑ b ∈ Finset.range 64, if (src, b) ∈ op.sourceReads col then raw o op i src b else 0) +
        (if receives src then cross o op i (op.sourceReads col) else 0) := by
  have facts := read_facts op col hc
  rw [select_reads _ _ _ facts.1 (fun r hr => (facts.2.2 r hr).1)]
  obtain ⟨v, hv, k, get, j, hj, eq, reads, valid⟩ := locate_view op col hc
  have hj' : j < viewWidth op.integerClass v := by
    simpa [viewWidth, get, class_width_eq] using hj
  have bit := (packed_bits op (o.records op i)).2 v hv j hj'
  rw [IntegerClass.viewValues, get] at bit
  rw [reads, eq, bit, class_width_eq, view_bit _ _ _ _ _ hj]
  have one (s : LeafSource) (b : ℕ) :
      (if s = src then raw o op i s b else 0) =
      (if s = src then raw o op i src b else 0) := by split <;> congr 1
  rw [ViewKind.sourceReads, ite_eq_left hj]
  cases k with
  | word | flag | quotient => simp [cross, one]
  | gapWithZero => by_cases h : j = op.width - 1 <;> simp [h, cross, one]
  | tagged w =>
    by_cases hs : LeafSource.column (.word w) = src
    · subst src
      cases w <;> by_cases h : j = op.width - 1 <;> simp [h, cross]
    · cases w <;> by_cases h : j = op.width - 1 <;> simp [h, hs, cross]
  | complement w s =>
    obtain ⟨rfl, rfl⟩ := valid
    rcases src with (_ | _ | _) | _
    · rename_i w
      cases w <;> simp [receives, cross, raw, CharTwo.add_self_eq_zero]
    all_goals simp [receives]

/-- Dummy records have zero packed decoder values, even though the gap flag can be set. -/
theorem dummy_decoded (op : MOpcode) (hd : SparseShape.hasDecoder op) (part : DecoderPart)
    (b : ℕ) : decoded op (dummyRecord op) part b = 0 := by
  have eq : op.shape = .rem := by simpa [SparseShape.hasDecoder] using hd
  cases part <;> simp [decoded, dummyRecord, eq, splitPacked, truncate, boolField]

/-- A decoder-class dummy has no nonzero bit whose primary read is a decoder. -/
theorem dummy_bit (op : MOpcode) (hd : SparseShape.hasDecoder op) (part : DecoderPart)
    (col : ℕ) (hc : col < op.integerClass.logicalBits)
    (head : (op.sourceReads col).head?.map Prod.fst = some (.decoder part)) :
    boolField ((dummyRecord op).logicalBit op col) = 0 := by
  let o : SparseOracle := ⟨fun op _ => dummyRecord op, fun _ _ _ _ => false, fun _ => false⟩
  have eq := read_transfer o op 0 col hc (.decoder part)
  rw [ite_eq_left head] at eq
  simpa [o, raw, dummy_decoded op hd, receives] using eq

end BinaryJoltQed.Piop.Integer.Records.LeafProof
