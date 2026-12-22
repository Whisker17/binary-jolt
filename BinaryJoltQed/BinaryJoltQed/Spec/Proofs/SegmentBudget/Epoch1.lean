import BinaryJoltQed.Spec.Proofs.SegmentBudget
import BinaryJoltQed.Spec.Defs.Placement.Epoch1

/-!
# Segment area of the epoch-1 placement

An epoch-1 crossing table holds the store's 128 Delta bits and the committed pointer bits for each
reserved record, at most 512 cells per record. Under the header limits the crossing prefix
therefore stays within `1024 · 2^t` cells and 5400 segments. The M segments add the epoch-5
bound over the physical ranks, which may exceed the declared M reservation after padding.

## Main definitions

* `Limits`: the trace, RAM and crossing-reservation bounds of an epoch-1 header.
* `PrefixBudget`: the room that a prefix leaves for the M records.

## Main results

* `straddleArea`, `straddleCost`: the crossing segments of one family.
* `prefixBudget`: the crossing prefix of a header within its limits.
* `segmentBudget`: the prefixed segments of a placement.
-/

namespace BinaryJoltQed.Spec.Epoch1

open Packing Bytecode Verifier

/-- The bounds of an epoch-1 header that keep its segments small: the trace and RAM exponents, and
each crossing family reserving at most one record per cycle. -/
structure Limits {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) : Prop where
  /-- The trace exponent is between 1 and 28. -/
  trace : 1 ≤ logT ∧ logT ≤ 28
  /-- The RAM exponent is between 5 and 31. -/
  ram : 5 ≤ header.logKRam.toNat ∧ header.logKRam.toNat ≤ 31
  /-- Each crossing family reserves at most `2^t` records. -/
  family : ∀ family : StraddleFamily,
    header.familyReserved (Full.Epoch1.straddleKind (family == .store)) ≤ 2 ^ logT

/-- The prefix leaves room for the M records: at most `1024 · 2^t` cells in at most 5400
segments. -/
def PrefixBudget (logT : ℕ) (pre : Prefix) : Prop :=
  area pre.segments ≤ 1024 * 2 ^ logT ∧ pre.segments.length ≤ 5400

/-- A crossing family holds the offsets of one record for every reserved record. -/
theorem straddleArea (logT logKRam : ℕ) (family : StraddleFamily) (capacity : ℕ) :
    area (straddleSegments logT logKRam family capacity) =
      capacity * area (Full.Epoch1.straddleOffsets (family == .store) logT logKRam) := by
  simp only [straddleSegments, area, List.flatMap_def, List.map_flatten, List.sum_flatten,
    List.map_map, Function.comp_def, pow_add, List.sum_map_mul_right, dyadicSum,
    List.sum_map_mul_left]

/-- Each crossing family uses at most 512 cells per reserved record, and its at most 63 segments
split into at most 29 rank spans. -/
theorem straddleCost {logT logKRam : ℕ} (ht : logT ≤ 28) (ha : logKRam ≤ 31)
    (family : StraddleFamily) {capacity : ℕ} (fits : capacity ≤ 2 ^ logT) :
    area (straddleSegments logT logKRam family capacity) ≤ 512 * 2 ^ logT ∧
      (straddleSegments logT logKRam family capacity).length ≤ 2700 := by
  have digits : ∀ i : Fin 32, area (Full.straddleBlocks (Full.straddleDigits i.val)) ≤ 120 ∧
      (Full.straddleBlocks (Full.straddleDigits i.val)).length ≤ 31 := by decide +kernel
  have cycle := digits ⟨logT, by omega⟩
  have base := digits ⟨logKRam, by omega⟩
  dsimp only at cycle base
  have offsets : area (Full.Epoch1.straddleOffsets (family == .store) logT logKRam) ≤ 512 ∧
      (Full.Epoch1.straddleOffsets (family == .store) logT logKRam).length ≤ 63 := by
    simp only [Full.Epoch1.straddleOffsets, Full.Epoch1.straddleOffsetsOn, areaAppend,
      List.length_append]
    split <;> simp only [show area [7] = 128 from rfl, show area [] = 0 from rfl,
      List.length_cons, List.length_nil] <;> omega
  have spans : (dyadicSpans capacity).length ≤ 29 := by
    rw [dyadicSpans, List.length_reverse]
    refine (List.length_filter_le ..).trans ?_
    rw [List.length_range, Nat.size_le]
    have := fits.trans (Nat.pow_le_pow_right (by decide) ht)
    omega
  constructor
  · rw [straddleArea, Nat.mul_comm capacity]
    exact Nat.mul_le_mul offsets.1 fits
  · rw [straddleSegments, flatLength _ _ (fun _ => List.length_map _)]
    exact (Nat.mul_le_mul offsets.2 spans).trans (by decide)

/-- The crossing prefix of a header within its limits leaves room for the M records. -/
theorem prefixBudget {configuration : Configuration} {logT : ℕ}
    {header : Header configuration logT} (limits : Limits header) :
    PrefixBudget logT header.prefix := by
  have load : area (header.straddlePrefix .load) ≤ 512 * 2 ^ logT ∧
      (header.straddlePrefix .load).length ≤ 2700 :=
    straddleCost limits.trace.2 limits.ram.2 .load (limits.family .load)
  have store : area (header.straddlePrefix .store) ≤ 512 * 2 ^ logT ∧
      (header.straddlePrefix .store).length ≤ 2700 :=
    straddleCost limits.trace.2 limits.ram.2 .store (limits.family .store)
  simp only [PrefixBudget, Header.prefix, StraddleFamily.all, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, areaAppend, List.length_append]
  omega

/-- After a prefix within its budget, the segments of a placement with small M parts leave room in
the last eight sheets. `Small` bounds the physical ranks, so the bound covers padded ranks. -/
theorem segmentBudget {logT : ℕ} (ht : logT ≤ 28) {pre : Prefix} (budget : PrefixBudget logT pre)
    (placement : Placement) (small : ∀ layout ∈ placement.integer, Small logT layout) :
    area (placement.prefixedSegments logT pre.segments) ≤ 2048 * 2 ^ logT ∧
      (placement.prefixedSegments logT pre.segments).length ≤ 2 ^ 16 := by
  obtain ⟨preArea, preLength⟩ := budget
  unfold Placement.prefixedSegments
  cases eq : placement.integer with
  | none => simp [area] at *; omega
  | some layout =>
    have cost := integerCost ht (small layout eq)
    simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      areaAppend, List.length_append]
    omega

end BinaryJoltQed.Spec.Epoch1
