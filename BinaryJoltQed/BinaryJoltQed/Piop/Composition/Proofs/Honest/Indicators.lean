import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DigitLayout
import BinaryJoltQed.Spec.Proofs.Blocks
import Batteries.Tactic.OpenPrivate

/-!
# Pointer indicators in the straddle rectangles

Each digit contributes its nonzero indicators in increasing order. Splitting
the digit into dyadic rectangles preserves this order and determines the local
position that the port verifier reads.
-/

namespace BinaryJoltQed.Piop.Composition

open Reduce.Ports Spec Protocol
open private spanEnd from BinaryJoltQed.Spec.Proofs.Blocks

/-- Each dyadic block has the full length given by its exponent. -/
private theorem block_lengths {α : Type} (items : List α) :
    (recordSpans items).map List.length = (dyadicSpans items.length).map (2 ^ ·) := by
  unfold recordSpans
  rw [List.map_map]
  apply List.map_congr_left
  intro k present
  have bound := spanEnd present
  change ((items.drop (boundary items.length (k + 1))).take (2 ^ k)).length = 2 ^ k
  rw [List.length_take, List.length_drop]
  omega

/-- The allocator and port verifier split each digit into the same sequence of rectangles. -/
theorem indicator_lengths (bits : ℕ) :
    ((pointerIndicators (straddleWidths bits)).flatMap recordSpans).map List.length =
      (digitSegments 0 bits).map (2 ^ ·) := by
  unfold pointerIndicators digitSegments
  rw [List.flatMap_map, List.map_flatMap]
  conv_rhs => rw [← List.zipIdx_map_fst 0 (straddleWidths bits), List.flatMap_map,
    List.map_flatMap]
  apply List.flatMap_congr
  rintro ⟨width, index⟩ _
  simp only [Function.comp_def, block_lengths, List.length_map, List.length_range,
    indicatorSpans, List.map_map, Nat.zero_add]

/-- Flattening consecutive groups adds the lengths of the groups before the chosen one. -/
private theorem flattened_entry {α : Type} (groups : List (List α))
    {group : List α} {i j : ℕ} {item : α} (found : groups[i]? = some group)
    (entry : group[j]? = some item) :
    groups.flatten[(groups.take i).flatten.length + j]? = some item := by
  induction groups generalizing i with
  | nil => simp at found
  | cons head tail ih =>
    cases i with
    | zero =>
      rw [List.getElem?_cons_zero] at found
      have same := Option.some.inj found
      subst head
      have inside := (List.getElem?_eq_some_iff.mp entry).choose
      change (group ++ tail.flatten)[0 + j]? = some item
      rw [Nat.zero_add, List.getElem?_append_left inside]
      exact entry
    | succ i =>
      simp only [List.take_succ_cons, List.flatten_cons, List.length_append, Nat.add_assoc]
      rw [List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left]
      exact ih found

/-- The stored indicator at column j of a digit tests exactly the value j + 1. -/
private theorem indicator_at {bits : ℕ} (i : Fin (pointerChunks bits))
    (j : Fin (2 ^ digitWidth bits i - 1)) :
    (pointerIndicators (pointerWidths bits)).flatten[(digitCell i j).val]? =
      some ⟨digitStart bits i, digitWidth bits i, j.val + 1⟩ := by
  let widths := pointerWidths bits
  let digits := pointerIndicators widths
  have inside : i.val < widths.length := by
    unfold widths
    rw [widths_length]
    exact i.isLt
  have size : digitWidth bits i = widths[i.val] := by
    change widths[i.val]?.getD 0 = _
    rw [List.getElem?_eq_getElem inside]
    rfl
  have found : digits[i.val]? = some (digitChoices (digitStart bits i) (digitWidth bits i)) := by
    simp only [digits, pointerIndicators, List.getElem?_map, List.getElem?_zipIdx,
      List.getElem?_eq_getElem inside, Option.map_some, Nat.zero_add, size]
    rfl
  have entry : (digitChoices (digitStart bits i) (digitWidth bits i))[j.val]? =
      some ⟨digitStart bits i, digitWidth bits i, j.val + 1⟩ := by
    rw [digitChoices, Layout.indicators, List.getElem?_map, List.getElem?_range j.isLt]
    rfl
  have sizes : digits.map List.length = widths.map Layout.indicators := by
    unfold digits pointerIndicators
    rw [List.map_map]
    simp only [Function.comp_def, List.length_map, List.length_range]
    conv_rhs => rw [← List.zipIdx_map_fst 0 widths, List.map_map]
    rfl
  have start : (digits.take i.val).flatten.length = digitColumn bits i := by
    rw [List.length_flatten, List.map_take, sizes, ← List.map_take]
    rfl
  have hit := flattened_entry digits found entry
  rw [start] at hit
  exact hit

/-- Splitting every digit and then flattening all blocks preserves the original numbering. -/
private theorem flatten_digits {α : Type} (groups : List (List α)) :
    (groups.flatMap recordSpans).flatten = groups.flatten := by
  induction groups with
  | nil => rfl
  | cons head tail ih =>
    rw [List.flatMap_cons, List.flatten_append, flattenSpans, ih, List.flatten_cons]

/-- The enumeration of rectangle and local indices locates the same item as flattening. -/
private theorem locate_entry {α : Type} (groups : List (List α)) (sizes : List ℕ)
    (start : ℕ) (sizes_eq : groups.map List.length = sizes.map (2 ^ ·))
    {i : ℕ} {item : α} (found : groups.flatten[i]? = some item) :
    ∃ block offset group,
      ((sizes.zipIdx start).flatMap fun pair =>
        (List.range (2 ^ pair.1)).map fun k => (pair.2, k))[i]? = some (start + block, offset) ∧
      groups[block]? = some group ∧ group[offset]? = some item := by
  induction groups generalizing sizes start i with
  | nil => simp at found
  | cons head tail ih =>
    cases sizes with
    | nil => simp at sizes_eq
    | cons size rest =>
      rw [List.map_cons, List.map_cons] at sizes_eq
      obtain ⟨length_eq, remaining⟩ := List.cons.inj sizes_eq
      rw [List.flatten_cons] at found
      simp only [List.zipIdx_cons, List.flatMap_cons]
      by_cases first : i < head.length
      · rw [List.getElem?_append_left first] at found
        refine ⟨0, i, head, ?_, rfl, found⟩
        rw [length_eq] at first
        rw [List.getElem?_append_left (by simpa using first), List.getElem?_map,
          List.getElem?_range first]
        rfl
      · have later := Nat.le_of_not_lt first
        rw [List.getElem?_append_right later] at found
        obtain ⟨b, offset, group, hit, block, entry⟩ := ih rest (start + 1) remaining found
        refine ⟨b + 1, offset, group, ?_, block, entry⟩
        rw [List.getElem?_append_right (by simpa [length_eq] using later),
          List.length_map, List.length_range, ← length_eq, hit]
        rw [show start + 1 + b = start + (b + 1) by omega]

/-- Every committed pointer column reads the named indicator for that digit and value. -/
theorem pointer_position (bits : ℕ) (i : Fin (pointerWidth bits)) :
    ∃ (block localIndex : ℕ) (names : List PointerIndicator) (indicator : PointerIndicator),
      (pointerPositions bits)[i.val]? = some (block, localIndex) ∧
      ((pointerIndicators (straddleWidths bits)).flatMap recordSpans)[block]? = some names ∧
      names[localIndex]? = some indicator ∧
      ∀ x, indicator.bit x = encodedPointer bits x i := by
  obtain ⟨digit, position, rfl⟩ := cell_cover i
  have hit := indicator_at digit position
  rw [← flatten_digits] at hit
  obtain ⟨block, offset, names, address, assigned, entry⟩ :=
    locate_entry _ _ 0 (indicator_lengths bits) hit
  rw [Nat.zero_add] at address
  refine ⟨block, offset, names, _, address, assigned, entry, fun x => ?_⟩
  rw [encoded_cell]
  rfl

end BinaryJoltQed.Piop.Composition
