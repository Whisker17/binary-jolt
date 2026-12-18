import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Front

/-!
# Removing padding and evaluating sparse endpoint weights

Removing the public padding from sparse claims gives the corresponding evaluations on live
records, including the sign-extension check for word operations.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript

namespace Endpoints

/-- The equality weights of all Boolean inputs sum to one. -/
private theorem cubeTotal {R : Type} [CommRing R] {n : ℕ} (x : Fin n → R) :
    (∑ i ∈ Finset.range (2 ^ n), cubeWeight x i) = 1 := by
  let f (j : Fin n) (b : Fin 2) := if b.val = 1 then x j else 1 - x j
  calc
    _ = ∑ i : Fin (2 ^ n), ∏ j, f j (finFunctionFinEquiv.symm i j) := by
      rw [← Fin.sum_univ_eq_sum_range (cubeWeight x)]
      simp [cubeWeight, f, Nat.testBit_eq_decide_div_mod_eq, finFunctionFinEquiv_symm_apply_val]
    _ = ∏ j, ∑ b, f j b := by
      rw [Fintype.prod_sum]
      exact finFunctionFinEquiv.symm.sum_comp (fun b => ∏ j, f j (b j))
    _ = 1 := by simp [Fin.sum_univ_two, f]

/-- Admitted blocks have the census count and enough space for it in either placement.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
theorem dimensions (plan : ConfiguredLayout) (block : Block) (mem : block ∈ plan.layout.classBlocks) :
    block.records = plan.layout.counts block.opcode ∧ block.records ≤ 2 ^ block.logCapacity := by
  obtain ⟨op, _, rfl⟩ := List.mem_map.mp mem
  exact ⟨rfl, (plan.admitted.live_le op).trans (Nat.le_pow_clog (by decide) _)⟩

variable (plan : ConfiguredLayout) (records : MOpcode → ℕ → MRecord) (block : Block)

/-- The padded record sum splits into the true prefix and the known dummy mass. -/
private theorem paddedSum (fits : plan.layout.counts block.opcode ≤ 2 ^ block.logCapacity)
    (point : Fin block.logCapacity → F128) (f : MRecord → F128) :
    (∑ i : Fin (2 ^ block.logCapacity), cubeWeight point i *
      f (recordAt plan.layout.counts records block.opcode i)) =
    (∑ i ∈ Finset.range (plan.layout.counts block.opcode),
      cubeWeight point i * f (records block.opcode i)) +
      (1 + ∑ i ∈ Finset.range (plan.layout.counts block.opcode), cubeWeight point i) *
        f (dummyRecord block.opcode) := by
  let dummy := f (dummyRecord block.opcode)
  have delta := Finset.sum_subset (f := fun i => cubeWeight point i *
      (f (recordAt plan.layout.counts records block.opcode i) + dummy))
    (Finset.range_mono fits) (by
      intro i _ outside
      simp [recordAt, show ¬i < plan.layout.counts block.opcode by simpa using outside,
        dummy, CharTwo.add_self_eq_zero])
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, cubeTotal, one_mul] at delta
  have prefix_eq : (∑ i ∈ Finset.range (plan.layout.counts block.opcode), cubeWeight point i *
      f (recordAt plan.layout.counts records block.opcode i)) =
      ∑ i ∈ Finset.range (plan.layout.counts block.opcode), cubeWeight point i *
        f (records block.opcode i) := by
    exact Finset.sum_congr rfl fun i hi => by rw [recordAt, ite_eq_left (Finset.mem_range.mp hi)]
  rw [prefix_eq] at delta
  rw [Fin.sum_univ_eq_sum_range (fun i => cubeWeight point i *
    f (recordAt plan.layout.counts records block.opcode i)), add_mul, one_mul, add_comm dummy,
    ← add_assoc, delta, add_assoc, CharTwo.add_self_eq_zero, add_zero]

/-- Removing the dummy suffix turns a reported padded value into a live evaluation.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::live_weight` -/
private theorem live_iff (mem : block ∈ plan.layout.classBlocks)
    (source : MSource) (point : Fin block.logCapacity → F128)
    (w : Fin (2 ^ wordBits) → F128) (value : F128) :
    Valid plan records (liveEndpoint block source point w value) ↔
      value = ∑ i : Fin (2 ^ block.logCapacity), cubeWeight point i *
        ∑ b, w b * source.read (recordAt plan.layout.counts records block.opcode i) b := by
  obtain ⟨count, fits⟩ := dimensions plan block mem
  rw [count] at fits
  rw [paddedSum plan records block fits point (fun r => ∑ b, w b * source.read r b)]
  simp only [Valid, MEndpoint.evaluate, liveEndpoint, count]
  have cancel (x y z : F128) : x + z = y ↔ x = y + z := by
    rw [← add_left_inj z, add_assoc x, CharTwo.add_self_eq_zero, add_zero]
  rw [cancel]
  apply iff_of_eq
  congr 2
  refine Finset.sum_congr rfl fun i hi => ?_
  have bound : i < (if source.router.isSome then 2 ^ block.logCapacity
      else plan.layout.counts block.opcode) := by
    split
    · exact lt_of_lt_of_le (Finset.mem_range.mp hi) fits
    · exact Finset.mem_range.mp hi
  simp only [ite_eq_left bound, Finset.mul_sum, mul_assoc]

/-- A one-record weight identity lifts to the member's two-axis evaluation.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::live_weight` -/
theorem joint_iff (mem : block ∈ plan.layout.classBlocks)
    (source : MSource) (point : Fin block.logCapacity → F128)
    (w : Fin (2 ^ wordBits) → F128) (value : F128)
    {n : ℕ} (extra : Fin n → F128) (table : MRecord → ℕ → F128)
    (row : ∀ r, (∑ b, w b * source.read r b) =
      ∑ j : Fin (2 ^ n), cubeWeight extra j * table r j) :
    Valid plan records (liveEndpoint block source point w value) ↔
      value = jointAt point extra (fun i => table (recordAt plan.layout.counts records block.opcode i)) := by
  rw [live_iff plan records block mem]
  simp only [row, jointAt, Finset.mul_sum, mul_assoc]

/-- Cutting off the unused high bits restricts a word sum to a smaller cube. -/
private theorem cutoff {n : ℕ} (bound : 2 ^ n ≤ 2 ^ wordBits)
    (point : Fin n → F128) (f : ℕ → F128) :
    (∑ b : Fin (2 ^ wordBits), (if b.val < 2 ^ n then cubeWeight point b else 0) * f b) =
      ∑ j : Fin (2 ^ n), cubeWeight point j * f j := by
  rw [Fin.sum_univ_eq_sum_range (fun b => (if b < 2 ^ n then cubeWeight point b else 0) * f b),
    Fin.sum_univ_eq_sum_range (fun j => cubeWeight point j * f j)]
  rw [← Finset.sum_subset (Finset.range_mono bound)]
  · exact Finset.sum_congr rfl fun j hj => by rw [ite_eq_left (Finset.mem_range.mp hj)]
  · intro j _ outside
    simp [show ¬j < 2 ^ n by simpa using outside]

/-- A digit reads the low or high three bits of a six-bit position.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::positions` -/
theorem digit_iff (mem : block ∈ plan.layout.classBlocks)
    (point : Fin block.logCapacity → F128) (digit : Fin 3 → F128) (chunk : Fin 2)
    (value : F128) :
    Valid plan records (liveEndpoint block (.digit chunk) point
      (fun b => if b.val < 8 then cubeWeight digit b else 0) value) ↔
    value = jointAt point digit (fun i k =>
      let r := recordAt plan.layout.counts records block.opcode i
      boolField (if chunk.val = 0 then decide (r.position.val % 8 = k)
        else decide (r.position.val / 8 = k))) := by
  apply joint_iff plan records block mem _ _ _ _ digit (fun r k =>
    boolField (if chunk.val = 0 then decide (r.position.val % 8 = k)
      else decide (r.position.val / 8 = k)))
  intro r
  have small : r.position.val / 8 < 8 := by omega
  rw [← cutoff (n := 3) (by decide) digit (fun k =>
    boolField (if chunk.val = 0 then decide (r.position.val % 8 = k)
      else decide (r.position.val / 8 = k)))]
  fin_cases chunk <;> norm_num [MSource.read, boolField, Nat.mod_eq_of_lt small]

/-- Decoder advice uses precisely the low word of its class.
`crates/binary-jolt-verifier/src/bitz/sparse/decoder.rs::DecoderWeights::contract_at` -/
theorem decoder_iff (mem : block ∈ plan.layout.classBlocks)
    (point : Fin block.logCapacity → F128)
    (bits : Fin (decoderBitVariables block.opcode) → F128) (value : F128) :
    Valid plan records (liveEndpoint block (.word .advice) point
      (fun b => if b.val < block.opcode.width then cubeWeight bits b else 0) value) ↔
    value = jointAt point bits (fun i b => boolField
      ((truncate block.opcode.width
        (recordAt plan.layout.counts records block.opcode i).advice.toNat).testBit b)) := by
  apply joint_iff plan records block mem _ _ _ _ bits (fun r b =>
    boolField ((truncate block.opcode.width r.advice.toNat).testBit b))
  intro r
  have width (op : MOpcode) : op.width = 2 ^ decoderBitVariables op ∧ op.width ≤ 2 ^ wordBits := by
    cases op <;> norm_num [MOpcode.width, wordBits, decoderBitVariables]
    · rw [show 64 = 2 ^ 6 by decide, Nat.log_pow (by decide : 1 < 2)]
    · rw [show 32 = 2 ^ 5 by decide, Nat.log_pow (by decide : 1 < 2)]
  obtain ⟨size, bound⟩ := width block.opcode
  rw [size] at bound
  rw [← cutoff bound bits (fun b => boolField ((truncate block.opcode.width r.advice.toNat).testBit b))]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases low : b.val < block.opcode.width <;>
    simp [MSource.read, MRecord.word, truncate, Nat.testBit_mod_two_pow, ← size, low]

/-- A scalar source contributes just its selected bit, with no extra variables.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::scalar` -/
theorem scalar_iff (mem : block ∈ plan.layout.classBlocks)
    (point : Fin block.logCapacity → F128) (empty : Fin 0 → F128)
    (source : MSource) (bit : ℕ) (bound : bit < 2 ^ wordBits) (value : F128) :
    Valid plan records (liveEndpoint block source point
      (fun b => if b.val = bit then 1 else 0) value) ↔
    value = jointAt point empty (fun i _ => source.read
      (recordAt plan.layout.counts records block.opcode i) ⟨bit, bound⟩) := by
  apply joint_iff plan records block mem _ _ _ _ empty (fun r _ => source.read r ⟨bit, bound⟩)
  intro r
  have eq (b : Fin (2 ^ wordBits)) : b.val = bit ↔ b = ⟨bit, bound⟩ := by rw [Fin.ext_iff]
  simp [eq, ite_mul, cubeWeight]

/-- The sign column lies in the word even for a W operation. -/
theorem signBound (op : MOpcode) : op.width - 1 < 2 ^ wordBits := by
  cases op <;> norm_num [MOpcode.width, wordBits]

/-- Comparison complements use the sign of the same word. -/
def SameWord : ComparisonKey → Prop
  | .word _ => True
  | .complement field sign => field = sign

/-- Both keys in the opcode catalogue satisfy the single-word restriction. -/
theorem comparisonKeys (op : MOpcode) :
    SameWord (comparisonOf op).left ∧ SameWord (comparisonOf op).right := by
  unfold comparisonOf MOpcode.integerClass
  cases op.shape <;> exact ⟨by trivial, by trivial⟩

/-- In characteristic two, complementing a bit adds the sign indicator. -/
private theorem complementBit (op : MOpcode) (r : MRecord) (field : RecordWord)
    (b : Fin (2 ^ wordBits)) (low : b.val < op.width) :
    boolField (((ViewKind.complement field field).value op.width r).testBit b) =
      boolField ((r.word field).testBit b) + boolField (signOf op.width (r.word field)) := by
  have bound : b.val < 64 := b.isLt
  cases sign : signOf op.width (r.word field) <;>
    simp only [ViewKind.value, truncate, Nat.testBit_mod_two_pow, low, sign, ↓reduceIte,
      Bool.false_eq_true, Nat.testBit_xor, Nat.testBit_two_pow_sub_one, bound, boolField] <;>
    cases (r.word field).testBit b <;> simp [CharTwo.add_self_eq_zero]

/-- A key evaluation uses the low bits and, for complements, their total mass at the sign.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::key` -/
theorem key_iff (mem : block ∈ plan.layout.classBlocks)
    (point : Fin block.logCapacity → F128) (bits : Fin wordBits → F128)
    (key : ComparisonKey) (same : SameWord key) (value : F128) :
    Valid plan records (keyEndpoint block point bits key value) ↔
    value = jointAt point bits (fun i b => boolField ((key.view.value block.opcode.width
      (recordAt plan.layout.counts records block.opcode i)).testBit b)) := by
  cases key with
  | word field =>
    apply joint_iff plan records block mem _ _ _ _ bits (fun r b =>
      boolField (((ViewKind.word field).value block.opcode.width r).testBit b))
    intro r
    refine Finset.sum_congr rfl fun b _ => ?_
    by_cases low : b.val < block.opcode.width <;>
      simp [ViewKind.value, truncate, Nat.testBit_mod_two_pow, low, MSource.read, boolField]
  | complement field sign =>
    change field = sign at same
    subst sign
    apply joint_iff plan records block mem _ _ _ _ bits (fun r b =>
      boolField (((ViewKind.complement field field).value block.opcode.width r).testBit b))
    intro r
    let s : Fin (2 ^ wordBits) := ⟨block.opcode.width - 1, signBound _⟩
    have eq (b : Fin (2 ^ wordBits)) : b.val = block.opcode.width - 1 ↔ b = s := by
      rw [Fin.ext_iff]
    simp only [eq, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ↓reduceIte]
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun b _ => ?_
    by_cases low : b.val < block.opcode.width
    · rw [complementBit _ _ _ _ low, mul_add]
      simp only [ite_eq_left low, MSource.read, s, signOf]
    · simp [low, ViewKind.value, truncate, Nat.testBit_mod_two_pow, boolField]

/-- The high-bit row of a W claim puts the sum of the high weights at the sign. -/
private theorem signRow (sign : ℕ) (bound : sign < 64) (point : Fin 6 → F128) (r : MRecord) :
    (∑ b : Fin (2 ^ wordBits),
      (if b.val = sign then ∑ j ∈ (Finset.range 64).filter (sign < ·), cubeWeight point j
       else if sign < b.val then cubeWeight point b else 0) * MSource.read r b (.word .rd)) =
    ∑ b ∈ (Finset.range 64).filter (sign < ·), cubeWeight point b *
      (boolField (r.rd.getLsbD b) + boolField (r.rd.getLsbD sign)) := by
  let upper := ∑ j ∈ (Finset.range 64).filter (sign < ·), cubeWeight point j
  change (∑ b : Fin 64, (if b.val = sign then upper
    else if sign < b.val then cubeWeight point b else 0) * boolField (r.rd.getLsbD b)) = _
  rw [Fin.sum_univ_eq_sum_range (fun b => (if b = sign then upper
    else if sign < b then cubeWeight point b else 0) * boolField (r.rd.getLsbD b))]
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul]
  rw [Finset.sum_filter]
  change _ = _ + upper * _
  rw [← Finset.sum_ite_eq' (Finset.range 64) sign (fun b => upper * boolField (r.rd.getLsbD b))
    |>.trans (ite_eq_left (Finset.mem_range.mpr bound)), ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases h : b = sign <;> simp [h, ite_mul]

/-- Public dummy destinations already have the required sign extension. -/
private theorem dummySign (op : MOpcode) (b : ℕ) (hb : b < 64) (s : ℕ) (hs : s < 64) :
    (dummyRecord op).rd.getLsbD b = (dummyRecord op).rd.getLsbD s := by
  unfold dummyRecord
  cases op.shape <;> simp only [BitVec.getLsbD_allOnes, hb, hs] <;> simp

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::sign_extension
-- uses the block's full record point. `dimensions` bounds every live index by this capacity.
/-- The zero endpoint for a W block is its padded sign-extension check.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::sign_extension` -/
theorem sign_iff (mem : block ∈ plan.layout.classBlocks) (sign : ℕ)
    (hs : block.opcode.integerClass.signExtension = some sign)
    (point : Fin block.logCapacity → F128) (bits : Fin 6 → F128) :
    Valid plan records ⟨block.opcode, .word .rd, fun i b =>
      if i < 2 ^ block.logCapacity then cubeWeight point i *
        (if b.val = sign then ∑ j ∈ (Finset.range 64).filter (sign < ·), cubeWeight bits j
         else if sign < b.val then cubeWeight bits b else 0)
      else 0, 0⟩ ↔
    signExtensionClaim sign block.logCapacity
      (recordAt plan.layout.counts records block.opcode) point bits = 0 := by
  have bound : sign < 64 := by
    unfold MOpcode.integerClass at hs
    cases h : block.opcode.shape <;> rw [h] at hs <;>
      simp only [Shape.integerClass] at hs <;> split_ifs at hs <;> simp_all <;> omega
  obtain ⟨count, fits⟩ := dimensions plan block mem
  rw [count] at fits
  let row (r : MRecord) := ∑ b ∈ (Finset.range 64).filter (sign < ·), cubeWeight bits b *
    (boolField (r.rd.getLsbD b) + boolField (r.rd.getLsbD sign))
  have zero : row (dummyRecord block.opcode) = 0 := by
    refine Finset.sum_eq_zero fun b hb => ?_
    rw [dummySign _ _ (Finset.mem_range.mp (Finset.mem_filter.mp hb).1) sign bound,
      CharTwo.add_self_eq_zero, mul_zero]
  rw [signExtensionClaim, paddedSum plan records block fits point row, zero, mul_zero, add_zero,
    eq_comm]
  simp only [Valid, MEndpoint.evaluate]
  apply iff_of_eq
  congr 1
  refine Finset.sum_congr rfl fun index member => ?_
  have inside := lt_of_lt_of_le (Finset.mem_range.mp member) fits
  simp only [ite_eq_left inside, mul_assoc, ← Finset.mul_sum, signRow sign bound]
  rfl

end Endpoints

end BinaryJoltQed.Piop.Integer
