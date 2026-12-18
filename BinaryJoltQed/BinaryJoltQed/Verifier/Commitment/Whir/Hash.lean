import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Hash
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Merkle

/-!
# The range hash equals the reference digest

The verifier hashes leaves in place with the lane-at-a-time sponge of `Defs/Hash`. This module
states that the result equals VCVio's reference digest of the extracted bytes. The leaf and node
kernels then equal the Merkle specification of `Spec/Merkle`.

## Main results

* `HashSuite.digestRange_eq`: the hash of an in-bounds byte range is the reference digest of
  the extracted bytes.
* `Whir.hashLeaf_eq`: the leaf kernel equals `leafSpec` for every existing leaf.
* `Whir.hashNode_eq`: the node kernel equals `nodeSpec`.
-/

namespace BinaryJoltQed.Verifier

open VCVio.Algorithms.Keccak

/-- A range loop with no early exit is a left fold. -/
private theorem range_fold {α : Type} (n : Nat) (s : α) (f : α → Nat → α) :
    (forIn [:n] s fun i x => (pure (.yield (f x i)) : Id (ForInStep α))) =
      (List.range n).foldl f s := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range', List.forIn_pure_yield_eq_foldl]
  simp [Std.Legacy.Range.size, List.range_eq_range']
  rfl

/-- Replacing a lane by its XOR with a word is a pointwise update, even past the end. -/
private theorem xorLane_set (s : Array UInt64) (i : Nat) (w : UInt64) :
    s.set! i (s[i]! ^^^ w) = xorLane s i w := by
  apply Array.ext
  · simp [Array.set!, xorLane]
  intro j hj _
  have hj' : j < s.size := by simpa [Array.set!] using hj
  simp only [Array.set!, Array.getElem_setIfInBounds hj', xorLane, Array.getElem_modify]
  by_cases h : i = j
  · subst i; simp [getElem!_pos s j hj']
  · simp [h]

/-- Two updates to one lane combine by associativity. -/
private theorem xorLane_twice (s : Array UInt64) (i : Nat) (a b : UInt64) :
    xorLane (xorLane s i a) i b = xorLane s i (a ^^^ b) := by
  apply Array.ext
  · simp [xorLane]
  intro j _ _
  simp only [xorLane, Array.getElem_modify]
  split <;> simp [UInt64.xor_assoc]

/-- An empty lane contributes nothing. -/
private theorem xorLane_zero (s : Array UInt64) (i : Nat) : xorLane s i 0 = s := by
  apply Array.ext
  · simp [xorLane]
  intro j _ _
  simp [xorLane, Array.getElem_modify]

/-- The byte shifted into slot `j` occupies just the bits from `8*j` to `8*j+7`. -/
private theorem byte_bit (b : UInt8) (j i : Nat) (hj : j < 8) (hi : i < 64) :
    (b.toUInt64 <<< (8 * j).toUInt64).toBitVec.getLsbD i =
      (!decide (i < 8 * j) && b.toBitVec.getLsbD (i - 8 * j)) := by
  simp [UInt64.toBitVec_shiftLeft, BitVec.shiftLeft_eq', UInt8.toBitVec_toUInt64, hi,
    Nat.mod_eq_of_lt (show 8 * j < 64 by omega)]

/-- A partial lane has no bits above the bytes read so far. -/
private theorem leLane_high (bytes : ByteArray) (off n i : Nat) (hn : n ≤ 8)
    (hi : i < 64) (high : 8 * n ≤ i) : (leLane bytes off n).toBitVec.getLsbD i = false := by
  induction n with
  | zero => simp [leLane]
  | succ n ih =>
    have h := ih (by omega) (by omega)
    unfold leLane at h ⊢
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
      UInt64.toBitVec_or, BitVec.getLsbD_or, h, byte_bit _ _ _ (by omega) hi,
      BitVec.getLsbD_of_ge _ _ (by omega)]
    simp

/-- Inserting a byte into the next vacant slot agrees with XOR. -/
private theorem leLane_succ (bytes : ByteArray) (off j : Nat) (hj : j < 8) :
    leLane bytes off (j + 1) = leLane bytes off j ^^^
      (bytes[off + j]!.toUInt64 <<< (8 * j).toUInt64) := by
  apply UInt64.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have step : leLane bytes off (j + 1) = leLane bytes off j |||
      (bytes[off + j]!.toUInt64 <<< (8 * j).toUInt64) := by
    simp [leLane, List.range_succ]
  rw [step, UInt64.toBitVec_or, UInt64.toBitVec_xor, BitVec.getLsbD_or, BitVec.getLsbD_xor,
    byte_bit _ _ _ hj hi]
  by_cases h : i < 8 * j
  · simp [h]
  · simp [leLane_high bytes off j i (by omega) hi (by omega)]

/-- The reference absorb reads one byte into the corresponding lane of the current block. -/
private def byteStep (p : ByteArray) (base : Nat) (s : Array UInt64) (i : Nat) :=
  xorLane s (i / 8) (p[base + i]!.toUInt64 <<< (8 * (i % 8)).toUInt64)

/-- The first `n` byte updates in a block of the reference computation. -/
private def bytePrefix (p : ByteArray) (base : Nat) (s : Array UInt64) (n : Nat) :=
  (List.range n).foldl (byteStep p base) s

/-- The reference loop over blocks, before separating the final padded block. -/
private def blocksOf (p : ByteArray) (n : Nat) :=
  (List.range n).foldl (fun s b => f1600 (bytePrefix p (136 * b) s 136))
    (Array.replicate 25 0)

/-- VCVio combines the domain and closing bit when only one byte remains. -/
private def paddedInput (input : ByteArray) (pad : UInt8) :=
  let n := 136 - input.size % 136
  input ++ ByteArray.mk (if n = 1 then [pad ||| 128]
    else pad :: (List.replicate (n - 2) 0 ++ [128])).toArray

/-- Express VCVio's nested loops as folds over block and byte numbers. -/
private theorem absorb_blocks (input : ByteArray) (pad : UInt8) :
    absorb input 136 pad = blocksOf (paddedInput input pad) ((paddedInput input pad).size / 136) := by
  simp only [absorb, Id.run, bind]
  have cast (x : UInt8) : x.toNat.toUInt64 = x.toUInt64 := by simp
  simp only [range_fold, xorLane_set, blocksOf, paddedInput, Nat.mul_comm, cast]
  rfl

/-- Expose the next byte at the end of a prefix. -/
private theorem bytePrefix_succ (p : ByteArray) (base : Nat) (s : Array UInt64) (n : Nat) :
    bytePrefix p base s (n + 1) = byteStep p base (bytePrefix p base s n) n := by
  simp [bytePrefix, List.range_succ]

/-- Group up to eight consecutive reference updates into one lane. -/
private theorem bytePrefix_lane (p bytes : ByteArray) (base off : Nat) (s : Array UInt64)
    (k n : Nat) (hn : n ≤ 8)
    (read : ∀ i < 8 * k + n, p[base + i]! = bytes[off + i]!) :
    bytePrefix p base s (8 * k + n) =
      xorLane (bytePrefix p base s (8 * k)) k (leLane bytes (off + 8 * k) n) := by
  induction n with
  | zero => simp [leLane, xorLane_zero]
  | succ n ih =>
    rw [← Nat.add_assoc, bytePrefix_succ, ih (by omega) (fun i hi => read i (by omega)),
      byteStep, read _ (by omega), show (8 * k + n) / 8 = k by omega,
      show (8 * k + n) % 8 = n by omega, xorLane_twice, leLane_succ _ _ _ (by omega),
      Nat.add_assoc off]

/-- A whole number of lanes matches the in-place lane loop. -/
private theorem bytePrefix_lanes (p bytes : ByteArray) (base off : Nat) (s : Array UInt64)
    (k : Nat) (read : ∀ i < 8 * k, p[base + i]! = bytes[off + i]!) :
    bytePrefix p base s (8 * k) = xorLanes s bytes off k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Nat.mul_succ, bytePrefix_lane p bytes base off s k 8 le_rfl (by simpa [Nat.mul_succ] using read),
      ih (fun i hi => read i (by omega))]
    simp [xorLanes, List.range_succ]

/-- Padding extends the message to the next strict multiple of the rate. -/
private theorem padded_size (input : ByteArray) (pad : UInt8) :
    (paddedInput input pad).size = 136 * (input.size / 136) + 136 := by
  simp only [paddedInput, ByteArray.size_append]
  split <;> simp only [ByteArray.size, List.size_toArray, List.length_cons, List.length_nil,
    List.length_append, List.length_replicate] at * <;> omega

/-- A read before the padding agrees with the original range. -/
private theorem padded_read (bytes : ByteArray) (off len : Nat) (pad : UInt8)
    (hr : off + len ≤ bytes.size) (i : Nat) (hi : i < len) :
    (paddedInput (bytes.extract off (off + len)) pad)[i]! = bytes[off + i]! := by
  have he : i < (bytes.extract off (off + len)).size := by
    rw [ByteArray.size_extract]; omega
  unfold paddedInput
  rw [getElem!_pos _ i (by rw [ByteArray.size_append]; omega), ByteArray.getElem_append_left he,
    ByteArray.getElem_extract, getElem!_pos bytes (off + i) (by omega)]

/-- The pad, zero fill and final bit in the last block. -/
private theorem padded_tail (input : ByteArray) (pad : UInt8) (i : Nat)
    (hi : input.size % 136 ≤ i) (hlt : i < 136) :
    (paddedInput input pad)[136 * (input.size / 136) + i]! =
      if i = input.size % 136 then (if i = 135 then pad ||| 128 else pad)
      else if i = 135 then 128 else 0 := by
  rw [getElem!_pos _ _ (by rw [padded_size]; omega)]
  unfold paddedInput
  rw [ByteArray.getElem_append_right (by omega), ByteArray.getElem_eq_getElem_data,
    List.getElem_toArray]
  apply Option.some.inj
  rw [← List.getElem?_eq_getElem]
  by_cases h : i = input.size % 136
  · rw [ite_eq_left h, show 136 * (input.size / 136) + i - input.size = 0 by omega]
    split <;> split <;> first | rfl | omega
  · rw [ite_eq_right h, ite_eq_right (show 136 - input.size % 136 ≠ 1 by omega),
      show 136 * (input.size / 136) + i - input.size = (i - input.size % 136 - 1) + 1 by omega,
      List.getElem?_cons_succ]
    split
    · rw [List.getElem?_append_right (by simp; omega)]
      simp [show i - input.size % 136 - 1 - (136 - input.size % 136 - 2) = 0 by omega]
    · rw [List.getElem?_append_left (by simp; omega)]
      simp [show i - input.size % 136 - 1 < 136 - input.size % 136 - 2 by omega]

/-- Each complete message block gives exactly the same permutation input. -/
private theorem full_blocks (bytes : ByteArray) (off len : Nat) (pad : UInt8)
    (hr : off + len ≤ bytes.size) (n : Nat) (hn : 136 * n ≤ len) :
    blocksOf (paddedInput (bytes.extract off (off + len)) pad) n =
      (List.range n).foldl
        (fun s b => f1600 (xorLanes s bytes (off + 136 * b) 17)) (Array.replicate 25 0) := by
  induction n with
  | zero => simp only [blocksOf, List.range_zero, List.foldl_nil]
  | succ n ih =>
    unfold blocksOf at ih ⊢
    simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ih (by omega)]
    apply congrArg f1600
    apply bytePrefix_lanes _ _ _ _ _ 17
    intro i hi
    rw [Nat.add_assoc off]
    exact padded_read _ _ _ _ hr _ (by omega)

/-- After the last message byte, only the domain pad and bit 63 of lane 16 contribute. -/
private theorem finish_block (input : ByteArray) (suite : HashSuite) (s : Array UInt64) :
    let p := paddedInput input suite.domainPad
    let base := 136 * (input.size / 136)
    let m := input.size % 136
    bytePrefix p base s 136 = xorLane (xorLane (bytePrefix p base s m) (m / 8)
      (suite.domainPad.toUInt64 <<< (8 * (m % 8)).toUInt64)) 16 ((1 : UInt64) <<< 63) := by
  intro p base m
  have tail (i : Nat) (h : m ≤ i) (hi : i < 136) :
      p[base + i]! = (if i = m then (if i = 135 then suite.domainPad ||| 128
        else suite.domainPad) else if i = 135 then 128 else 0) :=
    padded_tail input _ i h hi
  have hm : m < 136 := Nat.mod_lt _ (by decide)
  rw [bytePrefix_succ _ _ _ 135, byteStep, tail 135 (by omega) (by decide)]
  by_cases he : m = 135
  · rw [he, xorLane_twice]
    have hPad : (suite.domainPad ||| 128).toUInt64 <<< 56 =
        (suite.domainPad.toUInt64 <<< 56) ^^^ ((1 : UInt64) <<< 63) := by cases suite <;> decide
    exact congrArg (xorLane _ 16) hPad
  · have fill (n : Nat) (lo : m + 1 ≤ n) (hi : n ≤ 135) :
        bytePrefix p base s n = bytePrefix p base s (m + 1) := by
      induction n, lo using Nat.le_induction with
      | base => rfl
      | succ n hn ih =>
        rw [bytePrefix_succ, byteStep, tail n (by omega) (by omega), ih (by omega)]
        simp [show n ≠ m by omega, show n ≠ 135 by omega, xorLane_zero]
    rw [fill 135 (by omega) le_rfl, bytePrefix_succ, byteStep, tail m le_rfl hm, ite_eq_left rfl,
      ite_eq_right he, ite_eq_right (Ne.symm he)]
    rfl

/-- The complete final block uses the remaining lanes and a single partial lane. -/
private theorem final_block (bytes : ByteArray) (off len : Nat) (suite : HashSuite)
    (hr : off + len ≤ bytes.size) (s : Array UInt64) :
    let tail := off + 136 * (len / 136)
    let words := len % 136 / 8
    let rest := len % 8
    bytePrefix (paddedInput (bytes.extract off (off + len)) suite.domainPad)
      (136 * (len / 136)) s 136 =
      xorLane (xorLane (xorLanes s bytes tail words) words
        (leLane bytes (tail + 8 * words) rest ^^^
          suite.domainPad.toUInt64 <<< (8 * rest).toUInt64)) 16 ((1 : UInt64) <<< 63) := by
  intro tail words rest
  let input := bytes.extract off (off + len)
  let p := paddedInput input suite.domainPad
  let base := 136 * (len / 136)
  have size : input.size = len := by unfold input; rw [ByteArray.size_extract]; omega
  have finish := finish_block input suite s
  dsimp only at finish
  rw [size] at finish
  have read (i : Nat) (hi : i < len % 136) : p[base + i]! = bytes[tail + i]! := by
    unfold tail
    rw [Nat.add_assoc]
    exact padded_read _ _ _ _ hr _ (by omega)
  have splitBytes : len % 136 = 8 * words + rest := by unfold words rest; omega
  have hPartial : bytePrefix p base s (len % 136) =
      xorLane (xorLanes s bytes tail words) words (leLane bytes (tail + 8 * words) rest) := by
    rw [splitBytes, bytePrefix_lane p bytes base tail s words rest (by unfold rest; omega)
      (fun i hi => read i (by omega)), bytePrefix_lanes p bytes base tail s words
      (fun i hi => read i (by omega))]
  rw [finish, show len % 136 % 8 = rest by unfold rest; omega]
  change xorLane (xorLane (bytePrefix p base s (len % 136)) words _) _ _ = _
  rw [hPartial, xorLane_twice]

/-- Separate the padded suffix from all complete blocks of the extracted range. -/
private theorem absorbRange_eq (suite : HashSuite) (bytes : ByteArray) (off len : Nat)
    (hr : off + len ≤ bytes.size) :
    absorbRange suite.domainPad bytes off len =
      absorb (bytes.extract off (off + len)) 136 suite.domainPad := by
  have size : (bytes.extract off (off + len)).size = len := by rw [ByteArray.size_extract]; omega
  rw [absorb_blocks, padded_size, size,
    show (136 * (len / 136) + 136) / 136 = len / 136 + 1 by omega]
  have step (p : ByteArray) (n : Nat) :
      blocksOf p (n + 1) = f1600 (bytePrefix p (136 * n) (blocksOf p n) 136) := by
    simp [blocksOf, List.range_succ]
  simp only [absorbRange, step, full_blocks bytes off len suite.domainPad hr (len / 136)
    (by omega), final_block bytes off len suite hr]

/-- The reference squeeze's low-byte mask is redundant after narrowing. -/
private theorem squeeze_byte (x : UInt64) : (x &&& 255).toUInt8 = x.toUInt8 := by
  rw [UInt64.toUInt8_and]
  change x.toUInt8 &&& 255 = x.toUInt8
  generalize x.toUInt8 = b
  revert b
  decide

/-- The range hash of the `length` bytes from `offset` equals the reference digest of those
bytes, extracted. The range must lie inside `bytes`. Outside it the range hash reads zero bytes,
where `ByteArray.extract` would stop at the end. -/
theorem HashSuite.digestRange_eq (suite : HashSuite) (bytes : ByteArray) (offset length : Nat)
    (hRange : offset + length ≤ bytes.size) :
    suite.digestRange bytes offset length = suite.digest (bytes.extract offset (offset + length)) := by
  unfold HashSuite.digestRange
  rw [absorbRange_eq suite bytes offset length hRange]
  apply Vector.toArray_inj.mp
  cases suite <;>
    simp only [HashSuite.digest, HashSuite.domainPad, Vector.ofFn, sha3Digest256, keccak256,
      squeeze, squeeze_byte, Nat.mul_comm]

namespace Whir

/-- The leaf kernel equals the specification `leafSpec` for every leaf that exists. The bytes
hold `count` leaves of `width` bytes. The leaf's range therefore lies inside them. -/
theorem hashLeaf_eq (suite : HashSuite) (leaves : Leaves) (leaf : Nat)
    (hLeaf : leaf < leaves.count) : hashLeaf suite leaves leaf = leafSpec suite leaves leaf := by
  have hRange : leaf * leaves.width + leaves.width ≤ leaves.bytes.size := by
    rw [leaves.size_eq, ← Nat.succ_mul]
    exact Nat.mul_le_mul_right _ hLeaf
  rw [hashLeaf, HashSuite.digestRange_eq _ _ _ _ hRange, leafSpec, leafInput]

/-- The node kernel equals the specification `nodeSpec` for all children. -/
theorem hashNode_eq (suite : HashSuite) (left right : Digest) :
    hashNode suite left right = nodeSpec suite left right := by
  have hSize : (nodeInput left right).size = 64 := by simp [nodeInput, ByteArray.size]
  unfold hashNode nodeSpec
  rw [show (⟨left.toArray⟩ ++ ⟨right.toArray⟩ : ByteArray) = nodeInput left right from rfl,
    HashSuite.digestRange_eq _ _ _ _ (by omega), Nat.zero_add, ← hSize,
    ByteArray.extract_zero_size]

end Whir

end BinaryJoltQed.Verifier
