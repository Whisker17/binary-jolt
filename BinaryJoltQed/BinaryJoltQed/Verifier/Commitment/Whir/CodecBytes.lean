import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Stream
import BinaryJoltQed.Verifier.Commitment.Whir.Schedule

/-!
# Byte intervals for WHIR

A segment records both endpoints of a complete encoding. Adjacent segments compose, and a
concatenated encoding determines the intermediate endpoint. Fixed-width fields, digests,
counts and nonces use the same intervals in the standalone and execution-stream readers.
-/

namespace BinaryJoltQed.Verifier.Whir.Codec

open Transcript

/-- An encoding occupies exactly the indicated in-bounds interval. -/
structure Segment (b : ByteArray) (i j : Nat) (a : ByteArray) : Prop where
  ordered : i ≤ j
  fits : j ≤ b.size
  bytes : a = b.extract i j

variable {b a c : ByteArray} {i j k : Nat}

/-- A segment's length is the difference of its endpoints. -/
theorem Segment.size (h : Segment b i j a) : i + a.size = j := by
  rw [h.bytes, ByteArray.size_extract, Nat.min_eq_left h.fits]
  exact Nat.add_sub_of_le h.ordered

/-- The empty interval consumes no bytes. -/
theorem Segment.empty (h : i ≤ b.size) : Segment b i i .empty :=
  ⟨le_rfl, h, ByteArray.extract_same.symm⟩

/-- The whole input is a segment starting at zero. -/
theorem Segment.whole (b : ByteArray) : Segment b 0 b.size b :=
  ⟨Nat.zero_le _, le_rfl, ByteArray.extract_zero_size.symm⟩

/-- Adjacent segments concatenate. -/
theorem Segment.append (h : Segment b i j a) (g : Segment b j k c) :
    Segment b i k (a ++ c) :=
  ⟨h.ordered.trans g.ordered, g.fits, by
    rw [h.bytes, g.bytes, ← ByteArray.extract_eq_extract_append_extract j h.ordered g.ordered]⟩

/-- Split a segment at the end of its first encoding. -/
theorem Segment.split (h : Segment b i k (a ++ c)) :
    ∃ j, Segment b i j a ∧ Segment b j k c := by
  have hs := h.size
  rw [ByteArray.size_append] at hs
  refine ⟨i + a.size, ⟨by omega, by have := h.fits; omega, ?_⟩,
    ⟨by omega, h.fits, ?_⟩⟩
  · have he := congrArg (fun x : ByteArray => x.extract 0 a.size) h.bytes
    simpa only [ByteArray.extract_append_eq_left rfl, ByteArray.extract_extract, Nat.add_zero,
      Nat.min_eq_left (show i + a.size ≤ k by omega)] using he
  · have he := congrArg (fun x : ByteArray => x.extract a.size (a.size + c.size)) h.bytes
    simpa only [ByteArray.extract_append_eq_right rfl rfl, ByteArray.extract_extract, hs,
      Nat.min_self] using he

/-- A byte of an encoding is the corresponding byte at its absolute offset. -/
theorem Segment.get (h : Segment b i j a) (t : Nat) (ht : t < a.size) :
    b[i+t]! = a[t] := by
  have := h.size
  have := h.fits
  rw [getElem!_pos _ _ (by omega)]
  obtain ⟨_, _, rfl⟩ := h
  rw [ByteArray.getElem_extract]

/-- The last byte adds one base-256 digit. -/
private theorem read_succ (b : ByteArray) (i n : Nat) :
    readLE b i (n+1) = readLE b i n + 2^(8*n) * b[i+n]!.toNat := by
  simp [readLE, List.range_succ, Nat.shiftLeft_eq, Nat.mul_comm]

/-- A little-endian read fits its bit width. -/
theorem read_lt (b : ByteArray) (i n : Nat) : readLE b i n < 2^(8*n) := by
  induction n with
  | zero => simp [readLE]
  | succ n ih =>
    rw [read_succ, Nat.mul_succ, pow_add]
    have hb : b[i+n]!.toNat + 1 ≤ 2^8 := b[i+n]!.toNat_lt
    have hm := Nat.mul_le_mul_left (2^(8*n)) hb
    rw [Nat.mul_succ] at hm
    omega

/-- Truncating the integer keeps exactly its low bytes. -/
private theorem read_mod (b : ByteArray) (i : Nat) (h : k ≤ j) :
    readLE b i j % 2^(8*k) = readLE b i k := by
  induction j, h using Nat.le_induction with
  | base => exact Nat.mod_eq_of_lt (read_lt ..)
  | succ n hn ih =>
    rw [read_succ]
    have hd : 2^(8*k) ∣ 2^(8*n) := Nat.pow_dvd_pow 2 (by omega)
    obtain ⟨m, hm⟩ := hd
    rw [hm, Nat.mul_assoc, Nat.add_mul_mod_self_left, ih]

/-- Extracting a digit from a read recovers the original byte. -/
private theorem read_digit (b : ByteArray) (i : Nat) (h : k < j) :
    (readLE b i j >>> (8*k)) % 2^8 = b[i+k]!.toNat := by
  have hm := read_mod b i (show k+1 ≤ j from h)
  rw [read_succ, Nat.mul_succ, pow_add] at hm
  rw [Nat.shiftRight_eq_div_pow, ← Nat.mod_mul_right_div_self, hm,
    Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt (read_lt ..), Nat.zero_add]

/-- The specified low bytes reconstruct a bounded integer. -/
private theorem read_digits {n x : Nat} (hx : x < 2^(8*n))
    (hd : ∀ t < n, b[i+t]!.toNat = (x >>> (8*t)) % 2^8) :
    readLE b i n = x := by
  suffices ∀ m ≤ n, readLE b i m = x % 2^(8*m) by
    rw [this n le_rfl, Nat.mod_eq_of_lt hx]
  intro m
  induction m with
  | zero => simp [readLE, Nat.mod_one]
  | succ m ih =>
    intro hm
    rw [read_succ, ih (by omega), hd m hm, Nat.shiftRight_eq_div_pow, Nat.mul_succ,
      pow_add, Nat.mod_mul]

/-- A fixed-width little-endian encoding is canonical on every complete interval. -/
private theorem integer_segment {x n : Nat} (hx : x < 2^(8*n)) (hs : a.size = n)
    (hd : ∀ t (ht : t < a.size), a[t].toNat = (x >>> (8*t)) % 2^8) :
    Segment b i j a ↔ j = i+n ∧ j ≤ b.size ∧ readLE b i n = x := by
  constructor
  · intro h
    refine ⟨by rw [← hs, h.size], h.fits, read_digits hx ?_⟩
    intro t ht
    rw [h.get t (by omega), hd]
  · rintro ⟨rfl, h, rfl⟩
    refine ⟨by omega, h, ByteArray.ext_getElem (by rw [ByteArray.size_extract]; omega) ?_⟩
    intro t ht he
    rw [ByteArray.getElem_extract, ← UInt8.toNat_inj, hd, read_digit b i (show t < n by omega),
      getElem!_pos _ _ (by omega)]

/-- The count word preserves exactly 32 bits. -/
theorem count_segment {x : Nat} (hx : x < 2^32) :
    Segment b i j (le32 x.toUInt32) ↔ j = i+4 ∧ j ≤ b.size ∧ readLE b i 4 = x := by
  have size : (le32 x.toUInt32).size = 4 := by
    exact (Array.size_map ..).trans Array.size_range
  refine integer_segment (n := 4) (x := x) hx size ?_
  intro t ht
  rw [size] at ht
  have small : 8*t < 32 := by omega
  have word : (8*t).toUInt32.toNat = 8*t :=
    UInt32.toNat_ofNat_of_lt' (Nat.lt_trans small (by decide : 32 < 2^32))
  simp only [ByteArray.getElem_eq_getElem_data, le32, Array.getElem_map, Array.getElem_range,
    UInt32.toNat_toUInt8, UInt32.toNat_shiftRight, word, Nat.mod_eq_of_lt small,
    show x.toUInt32.toNat = x from UInt32.toNat_ofNat_of_lt' hx]

/-- Widening a nonce to a word leaves its numeric value unchanged. -/
theorem word_segment {x : UInt32} :
    Segment b i j (le64 x.toUInt64) ↔ j = i+8 ∧ j ≤ b.size ∧ readLE b i 8 = x.toNat := by
  have size : (le64 x.toUInt64).size = 8 := by
    exact (Array.size_map ..).trans Array.size_range
  refine integer_segment (n := 8) (x := x.toNat) (Nat.lt_trans x.toNat_lt (by decide : 2^32 < 2^64)) size ?_
  intro t ht
  rw [size] at ht
  have small : 8*t < 64 := by omega
  have word : (8*t).toUInt64.toNat = 8*t :=
    UInt64.toNat_ofNat_of_lt' (Nat.lt_trans small (by decide : 64 < 2^64))
  simp only [ByteArray.getElem_eq_getElem_data, le64, Array.getElem_map, Array.getElem_range,
    UInt64.toNat_toUInt8, UInt64.toNat_shiftRight, word, Nat.mod_eq_of_lt small,
    UInt32.toNat_toUInt64]

/-- The coefficient-vector isomorphism transfers the integer codec to the field. -/
theorem field_segment {x : F128} :
    Segment b i j (le128 x) ↔ j = i+16 ∧ j ≤ b.size ∧ ofLE128 b i = x := by
  have size : (le128 x).size = 16 := (Array.size_map ..).trans Array.size_range
  have digits : ∀ t (ht : t < (le128 x).size),
      (le128 x)[t].toNat = (x.toBitVec.toNat >>> (8*t)) % 2^8 := by
    intro t ht
    simp only [ByteArray.getElem_eq_getElem_data, le128, Array.getElem_map,
      Array.getElem_range, Nat.toUInt8, UInt8.toNat_ofNat']
  refine (integer_segment (b := b) (i := i) (j := j) (n := 16) (x := x.toBitVec.toNat)
    x.toBitVec.isLt size digits).trans ?_
  refine and_congr_right fun _ => and_congr_right fun _ => ?_
  have hlt : readLE b i 16 < 2^128 := read_lt b i 16
  have raw : (ofLE128 b i).toBitVec.toNat = readLE b i 16 := by
    rw [ofLE128, BF128Ghash.toBitVec_ofBitVec, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
  rw [← raw, BitVec.toNat_inj, BF128Ghash.toBitVec_injective.eq_iff]

/-- The raw digest reader at an absolute offset. -/
def rootAt (b : ByteArray) (i : Nat) : Digest := Vector.ofFn fun t => b[i+t.val]!

/-- A digest occupies exactly the bytes of its vector. -/
theorem root_segment {x : Digest} :
    Segment b i j (Msg.digest x).encode ↔ j = i+32 ∧ j ≤ b.size ∧ rootAt b i = x := by
  have hs : (Msg.digest x).encode.size = 32 := x.size_toArray
  constructor
  · intro h
    refine ⟨by rw [← hs, h.size], h.fits, ?_⟩
    apply Vector.ext
    intro t ht
    rw [rootAt, Vector.getElem_ofFn]
    exact h.get t (by omega)
  · rintro ⟨rfl, hf, rfl⟩
    refine ⟨by omega, hf, ByteArray.ext_getElem (by rw [ByteArray.size_extract]; omega) ?_⟩
    intro t ht he
    rw [ByteArray.getElem_extract]
    change (rootAt b i)[t]'(by omega) = _
    rw [rootAt, Vector.getElem_ofFn, getElem!_pos _ _ (by omega)]

/-- An initial output factors out of a byte-building fold. -/
theorem fold_start {α : Type} (f : α → ByteArray) (xs : List α) (a : ByteArray) :
    xs.foldl (fun out x => out ++ f x) a =
      a ++ xs.foldl (fun out x => out ++ f x) ByteArray.empty := by
  induction xs generalizing a with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, List.foldl_cons, ByteArray.empty_append, ih (a ++ f x), ih (f x),
      ByteArray.append_assoc]

/-- An array of fixed-width blocks decodes pointwise at successive offsets. -/
private theorem blocks {α : Type} (f : α → ByteArray) (read : ByteArray → Nat → α) (w : Nat)
    (spec : ∀ {b i j x}, Segment b i j (f x) ↔ j = i+w ∧ j ≤ b.size ∧ read b i = x)
    (xs : List α) :
    Segment b i j (xs.foldl (fun out x => out ++ f x) .empty) ↔
      j = i + w * xs.length ∧ j ≤ b.size ∧
      ∀ t (ht : t < xs.length), read b (i+w*t) = xs[t] := by
  induction xs generalizing i with
  | nil =>
    simp only [List.foldl_nil, List.length_nil, Nat.mul_zero, Nat.add_zero]
    constructor
    · intro h
      exact ⟨by simpa using h.size.symm, h.fits, by simp⟩
    · rintro ⟨rfl, h, _⟩; exact Segment.empty h
  | cons x xs ih =>
    rw [List.foldl_cons, ByteArray.empty_append, fold_start]
    simp only [List.length_cons, Nat.mul_succ]
    constructor
    · intro h
      obtain ⟨k, head, tail⟩ := h.split
      obtain ⟨rfl, _, hv⟩ := spec.mp head
      obtain ⟨hj, hf, rest⟩ := ih.mp tail
      refine ⟨by omega, hf, ?_⟩
      rintro (_|t) ht
      · simpa using hv
      · rw [List.getElem_cons_succ, Nat.mul_succ, show i + (w*t+w) = i+w+w*t by omega]
        exact rest t (by omega)
    · rintro ⟨hj, hf, h⟩
      have head : Segment b i (i+w) (f x) :=
        spec.mpr ⟨rfl, by omega, by simpa using h 0 (by omega)⟩
      refine head.append (ih.mpr ⟨by omega, hf, ?_⟩)
      intro t ht
      have hv := h (t+1) (by omega)
      rw [List.getElem_cons_succ, Nat.mul_succ, show i + (w*t+w) = i+w+w*t by omega] at hv
      exact hv

/-- A field vector reads back in its original order. -/
theorem fields_segment {xs : Array F128} :
    Segment b i j (Msg.fields xs).encode ↔
      j = i + 16 * xs.size ∧ j ≤ b.size ∧ Stream.fieldsAt b i xs.size = xs := by
  rw [Msg.encode, ← Array.foldl_toList, blocks le128 ofLE128 16 (@field_segment) xs.toList]
  simp only [Array.length_toList, Array.getElem_toList]
  refine and_congr_right fun _ => and_congr_right fun _ => ?_
  constructor
  · intro h
    apply Array.ext (by simp [Stream.fieldsAt])
    intro t _ ht
    simpa [Stream.fieldsAt] using h t ht
  · intro h t ht
    have hv : (Stream.fieldsAt b i xs.size)[t]'(by simp [Stream.fieldsAt, ht]) = xs[t] := by simp only [h]
    simpa only [Stream.fieldsAt, Array.getElem_map, Array.getElem_range] using hv

/-- The sibling vector read at an offset. -/
def rootsAt (b : ByteArray) (i n : Nat) := Array.ofFn fun t : Fin n => rootAt b (i+32*t.val)

/-- Each sibling occupies one consecutive digest block. -/
theorem roots_segment {xs : Array Digest} :
    Segment b i j (xs.foldl (fun out d => out ++ (Msg.digest d).encode) .empty) ↔
      j = i + 32 * xs.size ∧ j ≤ b.size ∧ rootsAt b i xs.size = xs := by
  rw [← Array.foldl_toList, blocks (fun d => (Msg.digest d).encode) rootAt 32 (@root_segment) xs.toList]
  simp only [Array.length_toList, Array.getElem_toList]
  refine and_congr_right fun _ => and_congr_right fun _ => ?_
  constructor
  · intro h
    apply Array.ext (by simp [rootsAt])
    intro t _ ht
    simpa [rootsAt] using h t ht
  · intro h t ht
    have hv : (rootsAt b i xs.size)[t]'(by simp [rootsAt, ht]) = xs[t] := by simp only [h]
    simpa only [rootsAt, Array.getElem_ofFn] using hv

end BinaryJoltQed.Verifier.Whir.Codec
