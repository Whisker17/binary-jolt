import BinaryJoltQed.Piop.Straddle.BitMap

/-!
# The transpose of the crossing bit maps

For every one of the 26 load and 11 store classes, the weighted sum of a record's output
equations equals the transposed weights paired with the trace word and the two old words.

## Main results

* `Family.pairs_bounds`: every class has an offset below 8 and a width of at most 8.
* `resultBit_lt`, `deltaBit_lt`: the maps stay inside $B$ and the source word.
* `transpose`: the transpose identity for all 37 classes.
* `backWord_lw_six`: the sign bit of `LW` at offset 6 collects 33 output weights.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Bytecode
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)

/-- Every class of a family straddles: its offset is below 8, the access ends past byte 8, and
its width is at most 8. -/
theorem Family.pairs_bounds {family : Family} {pair : StraddlePair} (h : pair ∈ family.pairs) :
    pair.offset < 8 ∧ 8 < pair.offset + pair.kind.width ∧ pair.kind.width ≤ 8 := by
  obtain ⟨kind, _, hp⟩ := List.mem_flatMap.mp h
  obtain ⟨offset, ho, rfl⟩ := List.mem_map.mp hp
  have cross := of_decide_eq_true (List.mem_filter.mp ho).2
  have width : kind.width ≤ 8 := by cases kind <;> decide
  exact ⟨cross.1, cross.2, width⟩

/-- A load class copies only bits of the 128-bit old pair. -/
theorem resultBit_lt {pair : StraddlePair} (h : pair ∈ Family.load.pairs) {z j : ℕ}
    (hz : resultBit pair z = some j) : j < 128 := by
  obtain ⟨hoff, _, hw⟩ := Family.pairs_bounds h
  unfold resultBit at hz
  split_ifs at hz <;> simp only [Option.some.injEq] at hz <;> omega

/-- A store reads only source bits below its width. -/
theorem deltaBit_lt {pair : StraddlePair} {lane z v : ℕ} (h : deltaBit pair lane z = some v) :
    v < 8 * pair.kind.width := by
  unfold deltaBit at h
  split at h
  · rename_i mask
    exact Option.some.inj h ▸ mask.2
  · contradiction

/-- The high bit selects the lane and the six low bits select a bit within it. -/
private theorem sum_lanes {F : Type} [AddCommMonoid F] (f : ℕ → ℕ → F) :
    ∑ lane ∈ Finset.range 2, ∑ z ∈ Finset.range 64, f lane z =
      ∑ i ∈ Finset.range 128, f (i / 64) (i % 64) := by
  rw [Finset.sum_range_succ _ 1, Finset.sum_range_one, show 128 = 64 + 64 from rfl,
    Finset.sum_range_add]
  refine congrArg₂ (· + ·) ?_ ?_
  · refine Finset.sum_congr rfl fun z hz => ?_
    have hz := Finset.mem_range.mp hz
    rw [Nat.div_eq_of_lt hz, Nat.mod_eq_of_lt hz]
  · refine Finset.sum_congr rfl fun z hz => ?_
    have hz := Finset.mem_range.mp hz
    rw [show (64 + z) / 64 = 1 by omega, show (64 + z) % 64 = z by omega]

/-- The transpose for a load class: weighting the output equations $O_i + R_h[i]$ by `bits`
equals the transposed weights paired with the output word and the old pair. -/
theorem transpose_load {F : Type} [CommRing F] {pair : StraddlePair} (h : pair ∈ Family.load.pairs)
    (bits S : ℕ → F) (M : ℕ → ℕ → F) :
    ∑ i ∈ Finset.range 64, bits i * forward .load pair S M i =
      ∑ v ∈ Finset.range 64, backTrace .load pair bits v * S v +
        ∑ lane ∈ Finset.range 2, ∑ z ∈ Finset.range 64, backWord .load pair bits lane z * M lane z := by
  rw [sum_lanes]
  simp only [backWord, ite_eq_left (Nat.mod_lt _ (by decide : 0 < 64)), Nat.div_add_mod,
    Finset.sum_mul]
  rw [Finset.sum_comm, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hi := Finset.mem_range.mp hi
  cases hj : resultBit pair i with
  | none => simp [forward, backTrace, hi, hj]
  | some j =>
    simp [forward, backTrace, hi, hj, mul_add, ite_mul, Finset.sum_ite_eq, resultBit_lt h hj]

/-- The transpose for a store class: weighting the masked parts $B(i) + S(v)$ by `bits` equals the
transposed weights paired with the source word and the old pair. -/
theorem transpose_store {F : Type} [CommRing F] {pair : StraddlePair}
    (h : pair ∈ Family.store.pairs) (bits S : ℕ → F) (M : ℕ → ℕ → F) :
    ∑ i ∈ Finset.range 128, bits i * forward .store pair S M i =
      ∑ v ∈ Finset.range 64, backTrace .store pair bits v * S v +
        ∑ lane ∈ Finset.range 2, ∑ z ∈ Finset.range 64, backWord .store pair bits lane z * M lane z := by
  rw [sum_lanes]
  simp only [backTrace, Finset.sum_mul, backWord, ite_eq_left (Nat.mod_lt _ (by decide : 0 < 64)),
    Nat.div_add_mod]
  rw [Finset.sum_comm, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hi := Finset.mem_range.mp hi
  cases hv : deltaBit pair (i / 64) (i % 64) with
  | none => simp [forward, hi, hv]
  | some v =>
    have hw := (Family.pairs_bounds h).2.2
    have lt : v < 64 := (deltaBit_lt hv).trans_le (Nat.mul_le_mul_left 8 hw)
    simp [forward, hi, hv, mul_add, ite_mul, Finset.sum_ite_eq, lt, add_comm]

/-- **The transpose for all 37 classes.** For each class of either family, the weighted output
equations equal the three transposed tables paired with the trace word and the two old words.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::backwards` -/
theorem transpose {F : Type} [CommRing F] {family : Family} {pair : StraddlePair}
    (h : pair ∈ family.pairs) (bits S : ℕ → F) (M : ℕ → ℕ → F) :
    ∑ i ∈ Finset.range family.outputWidth, bits i * forward family pair S M i =
      ∑ v ∈ Finset.range 64, backTrace family pair bits v * S v +
        ∑ lane ∈ Finset.range 2, ∑ z ∈ Finset.range 64, backWord family pair bits lane z * M lane z := by
  cases family
  · exact transpose_load h bits S M
  · exact transpose_store h bits S M

/-- `LW` at offset 6 copies bit 79 of the old pair, bit 15 of the high word, into output bits 31
through 63, so its transposed weight is the sum of those 33 output weights. Rust's
`straddle_lw_at_six_combines_all_sign_copies` checks the same. -/
theorem backWord_lw_six {F : Type} [CommRing F] (bits : ℕ → F) :
    backWord .load ⟨.LW, 6⟩ bits 1 15 = ∑ o ∈ Finset.Ico 31 64, bits o := by
  have sign (o : ℕ) : resultBit ⟨.LW, 6⟩ o = some (64 * 1 + 15) ↔ 31 ≤ o := by
    change (if o < 32 then some (48 + o) else some 79) = some 79 ↔ 31 ≤ o
    split
    · rw [Option.some.injEq]
      omega
    · exact iff_of_true rfl (by omega)
  simp only [backWord, ite_eq_left (by decide : 15 < 64), sign, ← Finset.sum_filter]
  refine Finset.sum_congr ?_ fun _ _ => rfl
  ext o
  simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico, and_comm]

end BinaryJoltQed.Piop.Straddle
