import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Cube
import BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-!
# Live masks and padding corrections for sparse linear claims

Removing the public dummy suffix turns padded openings into claims on live records. The divisor
sign contributes to each complemented key bit.
-/

namespace BinaryJoltQed.Piop.Integer.Records.SparseProof

open private digit_indicator from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-- Column bits of a record after expanding the two position digits. -/
def columnBit (r : MRecord) (bit : Fin 64) : SparseColumn → SparseField
  | .word w => boolField ((r.word w).testBit bit)
  | .flag f => if bit.val = 0 then boolField (r.flag f) else 0
  | .position d => boolField (decide (r.position.val / 8 ^ d.val % 8 = bit.val))

/-- Agreement on the seven stored indicators also determines the missing zero indicator. -/
private theorem position_bit (stored : ℕ) (hs : stored < 8) (bit : Fin 64) :
    (if bit.val = 0 then 1 + ∑ c : Fin 7, boolField (decide (stored = c.val + 1))
     else if h : bit.val - 1 < 7 then boolField (decide (stored = (⟨bit.val - 1, h⟩ : Fin 7).val + 1))
     else 0) = boolField (decide (stored = bit.val)) := by
  by_cases small : bit.val < 8
  · have ind := digit_indicator hs small (fun v => decide (stored = v)) (fun _ _ _ => rfl)
    rw [Finset.sum_range] at ind
    by_cases z : bit.val = 0
    · simpa only [ite_eq_left z] using ind
    · simp [z, show bit.val - 1 < 7 by omega, Nat.sub_add_cancel (by omega : 1 ≤ bit.val)]
  · simp [show bit.val ≠ 0 by omega, show ¬bit.val - 1 < 7 by omega,
      show stored ≠ bit.val by omega, boolField]

/-- The registered dummy bit is the expanded column of the public padding record. -/
private theorem dummy_column (op : MOpcode) (bit : Fin 64) (col : SparseColumn) :
    col.dummyBit op bit = columnBit (dummyRecord op) bit col := by
  cases col with
  | word | flag => rfl
  | position d =>
    have pos : (dummyRecord op).position = 0 := by
      unfold dummyRecord
      cases op.shape <;> rfl
    simp [SparseColumn.dummyBit, columnBit, pos, boolField, eq_comm]

/-- The block has the prescribed live columns and a constant public suffix. -/
structure BlockRead (oracle : SparseOracle) (b : Block) (r : ℕ → MRecord) : Prop where
  fit : b.records ≤ 2 ^ b.logCapacity
  live : ∀ i < b.records, ∀ bit col, oracle.bit b.opcode i bit col = columnBit (r i) bit col
  padding : ∀ i, b.records ≤ i → r i = dummyRecord b.opcode

variable {o : SparseOracle} {b : Block} {r : ℕ → MRecord}

/-- A block lookup transfers agreement to all of its live and padded columns. -/
theorem read_block {s : SparseShape} {src : SparseSources s} (agree : o.Agrees s src)
    {idx : ℕ} (lookup : s.blocks[idx]? = some b) (fit : b.records ≤ 2 ^ b.logCapacity) :
    BlockRead o b (src.records idx) := by
  refine ⟨fit, ?_, ?_⟩
  · intro i hi bit col
    obtain ⟨recEq, stored⟩ := agree.1 b (List.mem_of_getElem? lookup) i hi
    simp only [SparseSources.records, lookup, ite_eq_left hi]
    cases col with
    | word | flag => simp [SparseOracle.bit, columnBit, recEq]
    | position d =>
      simp only [SparseOracle.bit, columnBit, stored]
      exact position_bit _ (Nat.mod_lt _ (by decide)) bit
  · intro i hi
    simp [SparseSources.records, lookup, not_lt.mpr hi]

/-- Adding the public suffix to a padded evaluation cancels it in characteristic two. -/
private theorem unpad {n count : ℕ} (x : Fin n → SparseField) (fit : count ≤ 2 ^ n)
    (v : ℕ → SparseField) (dummy : SparseField) (pad : ∀ i, count ≤ i → v i = dummy) :
    (∑ i ∈ Finset.range (2 ^ n), cubeWeight x i * v i) +
        (1 + ∑ i ∈ Finset.range count, cubeWeight x i) * dummy =
      ∑ i ∈ Finset.range count, cubeWeight x i * v i := by
  have restrict : (∑ i ∈ Finset.range count, cubeWeight x i * (v i + dummy)) =
      ∑ i ∈ Finset.range (2 ^ n), cubeWeight x i * (v i + dummy) := by
    apply Finset.sum_subset (Finset.range_mono fit)
    intro i _ outside
    rw [pad i (not_lt.mp (mt Finset.mem_range.mpr outside)), CharTwo.add_self_eq_zero, mul_zero]
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, LayoutProof.sum_cubeWeight,
    one_mul] at restrict
  rw [add_mul, one_mul, ← add_assoc, ← restrict, add_assoc, CharTwo.add_self_eq_zero, add_zero]

/-- Masking raw advice beyond the live count gives the same sum as stopping there. -/
private theorem live_mask (read : BlockRead o b r) (x : Fin b.logCapacity → SparseField)
    (col : SparseColumn) (w : Fin 64 → SparseField) :
    (∑ i ∈ Finset.range (if col = .word .advice then 2 ^ b.logCapacity else b.records),
      ∑ bit, (if col = .word .advice ∧ b.records ≤ i then 0 else cubeWeight x i * w bit) *
        o.bit b.opcode i bit col) =
      ∑ i ∈ Finset.range b.records, cubeWeight x i * ∑ bit, w bit * columnBit (r i) bit col := by
  let size := if col = SparseColumn.word .advice then 2 ^ b.logCapacity else b.records
  have le : b.records ≤ size := by unfold size; split; exact read.fit; exact le_rfl
  symm
  refine Eq.trans ?_ (Finset.sum_subset (Finset.range_mono le) ?_)
  · refine Finset.sum_congr rfl fun i hi => ?_
    have lt := Finset.mem_range.mp hi
    simp [not_le.mpr lt, read.live i lt, Finset.mul_sum, mul_assoc]
  · intro i hi out
    have ge := not_lt.mp (mt Finset.mem_range.mpr out)
    have advice : col = .word .advice := by
      by_contra ne
      simp [ne, not_lt.mpr ge] at hi
    simp [advice, ge]

/-- Registration checks a joint evaluation whenever the column weights implement each local row. -/
theorem register_joint (read : BlockRead o b r) (x : Fin b.logCapacity → SparseField)
    {m : ℕ} (y : Fin m → SparseField) (col : SparseColumn) (w : Fin 64 → SparseField)
    (v : SparseField) (table : MRecord → ℕ → SparseField)
    (row : ∀ a, (∑ bit, w bit * columnBit a bit col) =
      ∑ t : Fin (2 ^ m), cubeWeight y t * table a t) :
    (registerColumn b.opcode b.records x col w v).Holds o ↔
      v = jointAt x y (fun i => table (r i)) := by
  let f := fun i => ∑ bit, w bit * columnBit (r i) bit col
  let dummy := ∑ bit, w bit * columnBit (dummyRecord b.opcode) bit col
  have padded : jointAt x y (fun i => table (r i)) =
      ∑ i ∈ Finset.range (2 ^ b.logCapacity), cubeWeight x i * f i := by
    rw [Finset.sum_range]
    simp only [jointAt, f, row, mul_assoc, Finset.mul_sum]
  have pad (i : ℕ) (hi : b.records ≤ i) : f i = dummy := by simp only [f, read.padding i hi, dummy]
  simp only [registerColumn, SparsePending.Holds, dummy_column, live_mask read, padded]
  rw [← unpad x read.fit f dummy pad, add_left_inj]

/-- A masked 64-bit column can be summed at the smaller axis width. -/
theorem masked_sum {m : ℕ} (fit : m ≤ 64) (w v : ℕ → SparseField) :
    (∑ bit : Fin 64, (if bit.val < m then w bit else 0) * v bit) =
    ∑ bit : Fin m, w bit * v bit := by
  rw [← Finset.sum_range (fun i => (if i < m then w i else 0) * v i),
    ← Finset.sum_range (fun i => w i * v i)]
  symm
  refine Eq.trans ?_ (Finset.sum_subset (Finset.range_mono fit) ?_)
  · exact Finset.sum_congr rfl fun i hi => by simp [Finset.mem_range.mp hi]
  · intro i _ out
    simp [mt Finset.mem_range.mpr out]

/-- One digit's eight nonzero weights select precisely its expanded position column. -/
private theorem digit_claim (read : BlockRead o b r) (x : Fin b.logCapacity → SparseField)
    (y : Fin 3 → SparseField) (d : Fin 2) (v : SparseField) :
    (registerColumn b.opcode b.records x (.position d)
      (fun bit => if bit.val < 8 then cubeWeight y bit else 0) v).Holds o ↔
    v = jointAt x y (fun i t => boolField (decide ((r i).position.val / 8 ^ d.val % 8 = t))) := by
  apply register_joint read x y _ _ v
    (fun a t => boolField (decide (a.position.val / 8 ^ d.val % 8 = t)))
  intro a
  exact masked_sum (by decide : 8 ≤ 64) (cubeWeight y)
    (fun t => boolField (decide (a.position.val / 8 ^ d.val % 8 = t)))

/-- The two registered digit claims recover the low and high endpoints, respectively. -/
theorem positions (read : BlockRead o b r) (x : Fin b.logCapacity → SparseField)
    (k : Fin 6 → SparseField) (lo hi : SparseField) :
    (∀ c ∈ registerPositions b.opcode b.records x k lo hi, c.Holds o) ↔
    lo = jointAt x (subPoint k 0 3) (fun i t => boolField (decide ((r i).position.val % 8 = t))) ∧
    hi = jointAt x (subPoint k 3 3) (fun i t => boolField (decide ((r i).position.val / 8 = t))) := by
  have high (i : ℕ) : (r i).position.val / 8 % 8 = (r i).position.val / 8 :=
    Nat.mod_eq_of_lt (by omega)
  simp only [registerPositions, List.mem_ofFn, forall_exists_index, forall_apply_eq_imp_iff]
  rw [Fin.forall_fin_two, digit_claim read, digit_claim read]
  simp [high]

/-- A single unit weight selects the requested bit of a column. -/
theorem single_bit (v : Fin 64 → SparseField) {k : ℕ} (hk : k < 64) (a : SparseField) :
    (∑ j : Fin 64, (if j.val = k then a else 0) * v j) = a * v ⟨k, hk⟩ := by
  rw [Finset.sum_eq_single_of_mem ⟨k, hk⟩ (Finset.mem_univ _)]
  · simp
  · intro j _ ne
    simp [show j.val ≠ k by exact fun e => ne (Fin.ext e)]

/-- Scalar flags and signs are joint evaluations on an empty second axis. -/
theorem scalar_claim (read : BlockRead o b r) (x : Fin b.logCapacity → SparseField)
    (y : Fin 0 → SparseField) (col : SparseColumn) {k : ℕ} (hk : k < 64) (v : SparseField) :
    (registerColumn b.opcode b.records x col (fun bit => if bit.val = k then 1 else 0) v).Holds o ↔
    v = jointAt x y (fun i _ => columnBit (r i) ⟨k, hk⟩ col) := by
  apply register_joint read x y _ _ _ (fun a _ => columnBit a ⟨k, hk⟩ col)
  intro a
  rw [single_bit (fun j => columnBit a j col) hk]
  simp [cubeWeight]

/-- The sign coordinate is always inside the source column. -/
theorem sign_fits (op : MOpcode) : op.width - 1 < 64 := by cases op <;> simp [MOpcode.width]

/-- A truncated word with a uniform XOR bit accounts for both kinds of comparison key. -/
private theorem masked_word (op : MOpcode) (y : Fin 6 → SparseField) (a : ℕ) (flip : Bool) :
    let table := fun j : Fin 64 => if j.val < op.width then cubeWeight y j else 0
    (∑ j, table j * boolField (a.testBit j)) + (∑ j, table j) * boolField flip =
      ∑ j : Fin (2 ^ 6), cubeWeight y j * boolField
        ((truncate op.width (if flip then a ^^^ (2 ^ 64 - 1) else a)).testBit j) := by
  dsimp only
  rw [Finset.sum_mul, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  have lt : j.val < 64 := j.isLt
  by_cases h : j.val < op.width
  · cases flip <;> simp [truncate, h, Nat.testBit_xor, lt, -Nat.reducePow,
      show boolField false = 0 by rfl]
    rw [← mul_add, ← xor_field, Bool.xor_true]
  · simp [truncate, h, boolField]

/-- A catalog complement always uses the sign of the same word. -/
def SameSign : ComparisonKey → Prop
  | .word _ => True
  | .complement a sign => a = sign

/-- Both comparison keys satisfy the catalog's restriction on complemented words. -/
theorem catalog_keys (op : MOpcode) :
    SameSign (comparisonOf op).left ∧ SameSign (comparisonOf op).right := by
  rcases op with op | op <;> cases op <;> exact ⟨by trivial, by trivial⟩

/-- Moving the sum of the masked weights onto the sign implements the complemented key. -/
theorem key_claim (read : BlockRead o b r) (x : Fin b.logCapacity → SparseField)
    (y : Fin 6 → SparseField) (key : ComparisonKey) (valid : SameSign key) (v : SparseField) :
    (registerKey b.opcode b.records x key y v).Holds o ↔
    v = jointAt x y (fun i j => boolField ((key.view.value b.opcode.width (r i)).testBit j)) := by
  cases key with
  | word w =>
    apply register_joint read x y (.word w) _ _ (fun a j =>
      boolField ((truncate b.opcode.width (a.word w)).testBit j))
    intro a
    simpa only [columnBit, show boolField false = 0 by rfl, mul_zero, add_zero, Bool.false_eq_true,
      ite_false] using masked_word b.opcode y (a.word w) false
  | complement w sign =>
    change w = sign at valid
    subst sign
    apply register_joint read x y (.word w) _ _ (fun a j =>
      boolField (((ComparisonKey.complement w w).view.value b.opcode.width a).testBit j))
    intro a
    simp only [add_mul, Finset.sum_add_distrib]
    rw [single_bit (fun j => columnBit a j (.word w)) (sign_fits b.opcode)]
    exact masked_word b.opcode y (a.word w) (signOf b.opcode.width (a.word w))

/-- The decoder reads the advice at its native word width. -/
theorem advice_claim (read : BlockRead o b r) (x : Fin b.logCapacity → SparseField)
    (y : Fin (decoderBitVariables b.opcode) → SparseField) (v : SparseField) :
    (registerColumn b.opcode b.records x (.word .advice)
      (fun bit => if bit.val < b.opcode.width then cubeWeight y bit else 0) v).Holds o ↔
    v = jointAt x y (fun i t => boolField ((truncate b.opcode.width (r i).advice.toNat).testBit t)) := by
  apply register_joint read x y _ _ _ (fun a t => boolField ((truncate b.opcode.width a.advice.toNat).testBit t))
  intro a
  have fit : 2 ^ decoderBitVariables b.opcode ≤ 64 := by
    rw [bit_width]
    cases b.opcode <;> simp [MOpcode.width]
  rw [← masked_sum fit (cubeWeight y) (fun t => boolField ((truncate b.opcode.width a.advice.toNat).testBit t))]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [bit_width]
  by_cases h : j.val < b.opcode.width <;> simp [h, columnBit, MRecord.word, truncate]

end BinaryJoltQed.Piop.Integer.Records.SparseProof
